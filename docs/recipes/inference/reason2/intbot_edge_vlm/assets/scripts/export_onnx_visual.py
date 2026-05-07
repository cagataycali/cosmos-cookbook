#!/usr/bin/env python3
"""
Export Cosmos-Reason2 visual encoder to ONNX (with optional FP8 QDQ insertion).

Public-tool equivalent of IntBot's `tensorrt-edgellm-export-visual`. Handles
the SigLIP / Qwen2-VL-style vision tower separately from the LLM because the
TRT engine is built from its own `visual_build` binary on Jetson.

Usage:
    python export_onnx_visual.py \
        --model_dir nvidia/Cosmos-Reason2-2B \
        --output_dir onnx_models/Cosmos-Reason2-2B-fp8/visual_enc_onnx \
        --quantization fp8 \
        --dtype float16 \
        --image_size 448
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

logging.basicConfig(format="%(asctime)s [%(levelname)s] %(message)s", level=logging.INFO)
log = logging.getLogger("export_onnx_visual")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_dir", required=True, help="HF model id or local path.")
    p.add_argument("--output_dir", required=True, help="Directory for visual-encoder ONNX.")
    p.add_argument("--quantization", default="fp8", choices=["fp8", "fp16", "int8"],
                   help="Quantization format for the visual tower.")
    p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    p.add_argument("--image_size", type=int, default=448,
                   help="Target image resolution (Cosmos-Reason2 default = 448).")
    p.add_argument("--opset", type=int, default=17)
    return p.parse_args()


def extract_vision_tower(full_model):
    """Cosmos-Reason2 wraps the vision tower under several possible attribute paths.

    We try the known Qwen2-VL / LLaVA-style locations before giving up.
    """
    for path in (
        ("visual",),
        ("model", "visual"),
        ("vision_tower",),
        ("model", "vision_tower"),
        ("vision_model",),
    ):
        obj = full_model
        for a in path:
            obj = getattr(obj, a, None)
            if obj is None:
                break
        if obj is not None:
            log.info("Found vision tower at %s", ".".join(path))
            return obj
    raise RuntimeError(
        "Could not locate vision tower on model. Inspect `model` and adjust "
        "extract_vision_tower() to match the Cosmos-Reason2 architecture."
    )


def main() -> int:
    args = parse_args()

    import torch
    from transformers import AutoModel

    log.info("Loading %s to extract visual encoder ...", args.model_dir)
    torch_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]
    full = AutoModel.from_pretrained(
        args.model_dir,
        torch_dtype=torch_dtype,
        device_map="cuda",
        trust_remote_code=True,
    )
    full.eval()
    vtower = extract_vision_tower(full)
    vtower.eval()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    onnx_path = out / "visual_encoder.onnx"

    # Dummy pixel_values: [B, C, H, W]. Cosmos-Reason2 uses patched RGB @ image_size.
    dummy = torch.zeros(1, 3, args.image_size, args.image_size, dtype=torch_dtype, device="cuda")

    if args.quantization == "fp8":
        log.info("Applying FP8 PTQ to visual tower (ModelOpt) ...")
        try:
            import modelopt.torch.quantization as mtq
            # Visual encoders: use a small synthetic calib (no real images required — the
            # smooth FP8 recipe is activation-stat driven; a handful of dummy forwards is
            # enough for bring-up. Replace with a real ImageNet/COCO loader for prod.)
            def forward_loop(m):
                with torch.no_grad():
                    for _ in range(32):
                        m(dummy)
            mtq.quantize(vtower, mtq.FP8_DEFAULT_CFG, forward_loop=forward_loop)
        except ImportError:
            log.error("modelopt not installed — cannot apply FP8. Install `nvidia-modelopt[torch]`.")
            return 2

    log.info("Exporting visual encoder to %s (opset=%d)", onnx_path, args.opset)
    torch.onnx.export(
        vtower,
        dummy,
        str(onnx_path),
        opset_version=args.opset,
        input_names=["pixel_values"],
        output_names=["image_embeds"],
        dynamic_axes={
            "pixel_values": {0: "batch"},
            "image_embeds": {0: "batch"},
        },
    )
    log.info("✓ Wrote %s (%.1f MB)", onnx_path, onnx_path.stat().st_size / 1e6)
    log.info("  Next (on Jetson): ./build/examples/multimodal/visual_build --onnxDir %s --engineDir visual_engines/%s",
             out, Path(args.model_dir).name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
