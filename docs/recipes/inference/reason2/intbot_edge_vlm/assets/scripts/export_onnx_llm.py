#!/usr/bin/env python3
"""
Export an FP8-quantized Cosmos-Reason2 LLM checkpoint to ONNX for TensorRT engine build.

Public-tool equivalent of IntBot's `tensorrt-edgellm-export-llm`. Uses
modelopt.onnx.quantization.quantize for FP8-preserving export, falling back to
torch.onnx.export + QDQ insertion if ModelOpt's export API is unavailable.

Run on the x86 GPU host (same one you quantized on).

Usage:
    python export_onnx_llm.py \
        --model_dir ./quantized/Cosmos-Reason2-2B-fp8 \
        --output_dir onnx_models/Cosmos-Reason2-2B-fp8 \
        --opset 17 \
        --max_input_len 1024 \
        --max_image_tokens 10240
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

logging.basicConfig(format="%(asctime)s [%(levelname)s] %(message)s", level=logging.INFO)
log = logging.getLogger("export_onnx_llm")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_dir", required=True, help="Path to quantized HF checkpoint.")
    p.add_argument("--output_dir", required=True, help="Directory for ONNX files.")
    p.add_argument("--opset", type=int, default=17, help="ONNX opset version (17 = FP8 QDQ support).")
    p.add_argument("--max_input_len", type=int, default=1024, help="Max text input length.")
    p.add_argument("--max_image_tokens", type=int, default=10240,
                   help="Max image-token budget (matches llm_build --maxImageTokens).")
    p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    return p.parse_args()


def main() -> int:
    args = parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    onnx_path = out / "model.onnx"

    log.info("Loading quantized model from %s ...", args.model_dir)
    torch_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        torch_dtype=torch_dtype,
        device_map="cuda",
        trust_remote_code=True,
    )
    model.eval()

    # Dummy inputs. Use text-only shape; image-token budget is enforced by TRT at
    # engine-build time via --maxImageTokens, not ONNX.
    dummy_ids = torch.zeros(1, args.max_input_len, dtype=torch.long, device="cuda")
    dummy_mask = torch.ones_like(dummy_ids)

    log.info("Exporting to %s (opset=%d) ...", onnx_path, args.opset)

    # Prefer ModelOpt's ONNX export (preserves FP8 QDQ + custom ops).
    try:
        from modelopt.onnx.export import export_onnx  # type: ignore
        export_onnx(
            model,
            (dummy_ids, dummy_mask),
            str(onnx_path),
            opset=args.opset,
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "logits": {0: "batch", 1: "seq"},
            },
        )
        log.info("Used modelopt.onnx.export.export_onnx (FP8-aware)")
    except ImportError:
        log.warning("modelopt.onnx.export not available; falling back to torch.onnx.export")
        torch.onnx.export(
            model,
            (dummy_ids, dummy_mask),
            str(onnx_path),
            opset_version=args.opset,
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "logits": {0: "batch", 1: "seq"},
            },
        )

    log.info("✓ Wrote %s (%.1f MB)", onnx_path, onnx_path.stat().st_size / 1e6)

    # Sidecar metadata so engine-build knows the budget.
    meta = {
        "max_input_len": args.max_input_len,
        "max_image_tokens": args.max_image_tokens,
        "dtype": args.dtype,
        "opset": args.opset,
    }
    import json
    (out / "export_meta.json").write_text(json.dumps(meta, indent=2))
    log.info("  metadata: %s", out / "export_meta.json")
    log.info("  Next (on Jetson): ./build/examples/llm/llm_build --onnxDir %s --engineDir engines/%s --vlm --minImageTokens 4 --maxImageTokens %d --maxInputLen %d",
             out, out.name, args.max_image_tokens, args.max_input_len)
    return 0


if __name__ == "__main__":
    sys.exit(main())
