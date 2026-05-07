#!/usr/bin/env python3
"""
FP8 post-training quantization for Cosmos-Reason2-2B using NVIDIA TensorRT Model Optimizer.

This is the *public-tool* equivalent of the IntBot `tensorrt-edgellm-quantize-llm`
command referenced in inference.md. It uses `modelopt.torch.quantization` directly
and produces an FP8-quantized HF checkpoint that can be fed to the ONNX exporter.

Run on an x86 GPU host (not Jetson). Requires:
    pip install "nvidia-modelopt[torch,hf]" transformers accelerate datasets

Usage:
    python quantize_fp8_modelopt.py \
        --model_dir nvidia/Cosmos-Reason2-2B \
        --output_dir ./quantized/Cosmos-Reason2-2B-fp8 \
        --calib_dataset cnn_dailymail \
        --calib_size 512 \
        --calib_seq_len 1024
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    level=logging.INFO,
)
log = logging.getLogger("quantize_fp8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_dir", required=True,
                   help="HF model id or local path (e.g. nvidia/Cosmos-Reason2-2B).")
    p.add_argument("--output_dir", required=True,
                   help="Directory to write FP8-quantized checkpoint.")
    p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"],
                   help="Base dtype to load weights in before quantization.")
    p.add_argument("--quantization", default="fp8", choices=["fp8", "int8_sq", "int4_awq"],
                   help="Quantization format. FP8 = E4M3 per-tensor activations + weights.")
    p.add_argument("--calib_dataset", default="cnn_dailymail",
                   help="HF dataset id for calibration (text-only; used for LLM weights).")
    p.add_argument("--calib_size", type=int, default=512,
                   help="Number of calibration samples (512 is the ModelOpt default).")
    p.add_argument("--calib_seq_len", type=int, default=1024,
                   help="Max sequence length per calibration sample.")
    p.add_argument("--batch_size", type=int, default=1,
                   help="Calibration batch size (keep small on single-GPU hosts).")
    p.add_argument("--device", default="cuda",
                   help="Device to place the model on.")
    return p.parse_args()


def build_calib_loader(tokenizer, dataset_id: str, n_samples: int, seq_len: int, batch_size: int):
    """Build a minimal calibration dataloader over a text dataset."""
    from datasets import load_dataset
    from torch.utils.data import DataLoader

    if dataset_id == "cnn_dailymail":
        ds = load_dataset("cnn_dailymail", "3.0.0", split=f"train[:{n_samples}]")
        texts = [ex["article"] for ex in ds]
    elif dataset_id == "pile":
        ds = load_dataset("monology/pile-uncopyrighted", split=f"train[:{n_samples}]")
        texts = [ex["text"] for ex in ds]
    else:
        # Generic: assume a "text" column.
        ds = load_dataset(dataset_id, split=f"train[:{n_samples}]")
        texts = [ex["text"] for ex in ds]

    def collate(batch):
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=seq_len,
        )
        return enc["input_ids"]

    return DataLoader(texts, batch_size=batch_size, collate_fn=collate)


def main() -> int:
    args = parse_args()

    # Imports deferred so the script's help/CLI surface works without deps installed.
    import torch  # noqa: F401
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import modelopt.torch.quantization as mtq
    from modelopt.torch.export import export_hf_checkpoint

    log.info("Loading %s in %s ...", args.model_dir, args.dtype)
    torch_dtype = {"float16": "float16", "bfloat16": "bfloat16"}[args.dtype]
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        torch_dtype=torch_dtype,
        device_map=args.device,
        trust_remote_code=True,
    )
    model.eval()

    log.info("Building calibration loader (%s, %d samples, seq_len=%d) ...",
             args.calib_dataset, args.calib_size, args.calib_seq_len)
    calib_loader = build_calib_loader(
        tok, args.calib_dataset, args.calib_size, args.calib_seq_len, args.batch_size
    )

    # ModelOpt ships named recipes; FP8_DEFAULT_CFG = E4M3 per-tensor activations +
    # per-channel weights, which is the recipe matching the recipe's latency targets.
    cfg_map = {
        "fp8": mtq.FP8_DEFAULT_CFG,
        "int8_sq": mtq.INT8_SMOOTHQUANT_CFG,
        "int4_awq": mtq.INT4_AWQ_CFG,
    }
    qcfg = cfg_map[args.quantization]

    def forward_loop(m):
        with torch.no_grad():
            for step, input_ids in enumerate(calib_loader):
                input_ids = input_ids.to(args.device)
                m(input_ids)
                if step % 32 == 0:
                    log.info("  calib step %d / %d", step, len(calib_loader))

    log.info("Running %s PTQ ...", args.quantization)
    mtq.quantize(model, qcfg, forward_loop=forward_loop)
    log.info("Quantization complete. Exporting HF checkpoint to %s", args.output_dir)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    export_hf_checkpoint(model, export_dir=str(out))
    tok.save_pretrained(str(out))

    log.info("✓ Wrote quantized checkpoint to %s", out)
    log.info("  Next: python export_onnx_llm.py --model_dir %s --output_dir onnx_models/%s",
             out, out.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
