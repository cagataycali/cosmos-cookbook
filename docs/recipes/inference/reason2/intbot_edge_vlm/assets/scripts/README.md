# Edge-VLM Quantization & Export Scripts

Public-tool scaffolding for reproducing the FP8 optimization path described in
[`../../inference.md`](../../inference.md), using
[NVIDIA TensorRT Model Optimizer](https://github.com/NVIDIA/TensorRT-Model-Optimizer)
(ModelOpt) in place of the IntBot-internal `tensorrt-edgellm-*` binaries.

## Files

| File | Runs on | Purpose |
|---|---|---|
| `quantize_fp8_modelopt.py` | x86 GPU host | PTQ → FP8 HF checkpoint |
| `export_onnx_llm.py` | x86 GPU host | FP8 checkpoint → LLM ONNX |
| `export_onnx_visual.py` | x86 GPU host | Vision tower → FP8 ONNX |
| `run_pipeline.sh` | x86 GPU host | Drives all three steps |
| `Dockerfile.x86-quantize` | x86 GPU host | CUDA 12.4 + ModelOpt 0.19 + pinned deps |

> TensorRT engine build (`llm_build`, `visual_build`) runs **on Jetson Thor** and is
> not covered by these scripts — see `inference.md` §Step 4.

## Minimum host spec (x86 side)

- CUDA ≥ 12.1 (12.4 recommended for FP8 kernels on sm_89/sm_90)
- GPU with ≥ 24 GB VRAM for Cosmos-Reason2-2B calibration (A10G / L4 / L40S / A100)
- 50 GB free disk (model weights + calibration cache + ONNX)
- HuggingFace token with access to `nvidia/Cosmos-Reason2-2B`

## Quick start (Docker)

```bash
cd docs/recipes/inference/reason2/intbot_edge_vlm/assets/scripts/
docker build -f Dockerfile.x86-quantize -t cosmos-r2-quant:latest .
docker run --gpus all --rm -it \
    -v $PWD:/work \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    -e HF_TOKEN="${HF_TOKEN}" \
    cosmos-r2-quant:latest \
    bash ./run_pipeline.sh
```

Outputs land in `./quantized/Cosmos-Reason2-2B-fp8/` and
`./onnx_models/Cosmos-Reason2-2B-fp8/`. Copy the ONNX tree to your Jetson.

## Tuning knobs

Exposed as env vars to `run_pipeline.sh`:

| Var | Default | Notes |
|---|---|---|
| `MODEL_ID` | `nvidia/Cosmos-Reason2-2B` | Any HF-compatible Cosmos-Reason2 checkpoint |
| `CALIB_SIZE` | `512` | ModelOpt default; 256 is acceptable for bring-up |
| `CALIB_SEQ_LEN` | `1024` | Must be ≥ `MAX_INPUT_LEN` |
| `MAX_INPUT_LEN` | `1024` | Mirrors `llm_build --maxInputLen` |
| `MAX_IMAGE_TOKENS` | `10240` | Mirrors `llm_build --maxImageTokens` |
| `IMAGE_SIZE` | `448` | Cosmos-Reason2 native vision resolution |

## Why ModelOpt (not IntBot CLI)?

The `tensorrt-edgellm-quantize-llm` / `-export-llm` / `-export-visual` commands
referenced in `inference.md` ship with IntBot's internal TensorRT-LLM fork.
`nvidia-modelopt` is the **public** package that implements the same FP8 recipe
(E4M3 per-tensor activations + per-channel weights, SmoothQuant α=0.5) and is
actively maintained by NVIDIA. Outputs are byte-compatible with the
`llm_build` / `visual_build` binaries referenced in Step 4 of the recipe because
the downstream consumer is ONNX + QDQ, which ModelOpt emits natively.

## Validation

All Python scripts pass `python -m py_compile`. The Docker image also runs
`py_compile` as a build-time smoke test so broken scripts fail early.

Unit-level testing requires GPU + model weights and is therefore expected to
run only on the x86 host. Run `bash run_pipeline.sh` end-to-end as the
integration test; success criterion = three directories produced (`quantized/`,
`onnx_models/.../model.onnx`, `onnx_models/.../visual_enc_onnx/visual_encoder.onnx`)
and file sizes within ±10% of the reference numbers in `inference.md`.
