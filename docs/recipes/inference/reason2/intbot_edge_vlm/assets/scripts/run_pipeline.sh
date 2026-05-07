#!/usr/bin/env bash
# End-to-end driver: HF model → FP8 PTQ → LLM ONNX + visual-encoder ONNX.
# Runs on the x86 GPU host. After this finishes, `rsync` the onnx_models/
# tree to the Jetson and run `llm_build` / `visual_build` there.
set -euo pipefail

MODEL_ID="${MODEL_ID:-nvidia/Cosmos-Reason2-2B}"
NAME="${NAME:-Cosmos-Reason2-2B-fp8}"
QUANT_DIR="${QUANT_DIR:-./quantized/${NAME}}"
ONNX_DIR="${ONNX_DIR:-./onnx_models/${NAME}}"
CALIB_SIZE="${CALIB_SIZE:-512}"
CALIB_SEQ_LEN="${CALIB_SEQ_LEN:-1024}"
MAX_INPUT_LEN="${MAX_INPUT_LEN:-1024}"
MAX_IMAGE_TOKENS="${MAX_IMAGE_TOKENS:-10240}"
IMAGE_SIZE="${IMAGE_SIZE:-448}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

say() { printf '\033[1;36m[pipeline]\033[0m %s\n' "$*"; }

say "Step 1/3: FP8 PTQ on ${MODEL_ID} → ${QUANT_DIR}"
python "${SCRIPT_DIR}/quantize_fp8_modelopt.py" \
    --model_dir "${MODEL_ID}" \
    --output_dir "${QUANT_DIR}" \
    --quantization fp8 \
    --dtype float16 \
    --calib_size "${CALIB_SIZE}" \
    --calib_seq_len "${CALIB_SEQ_LEN}"

say "Step 2/3: LLM ONNX export → ${ONNX_DIR}"
python "${SCRIPT_DIR}/export_onnx_llm.py" \
    --model_dir "${QUANT_DIR}" \
    --output_dir "${ONNX_DIR}" \
    --max_input_len "${MAX_INPUT_LEN}" \
    --max_image_tokens "${MAX_IMAGE_TOKENS}"

say "Step 3/3: Visual encoder ONNX export → ${ONNX_DIR}/visual_enc_onnx"
python "${SCRIPT_DIR}/export_onnx_visual.py" \
    --model_dir "${MODEL_ID}" \
    --output_dir "${ONNX_DIR}/visual_enc_onnx" \
    --quantization fp8 \
    --dtype float16 \
    --image_size "${IMAGE_SIZE}"

say "✓ Done. Copy ${ONNX_DIR} to your Jetson, then build engines there:"
cat <<EOF
    rsync -avz ${ONNX_DIR} jetson:~/work/onnx_models/

    # On Jetson:
    ./build/examples/llm/llm_build \\
        --onnxDir onnx_models/${NAME} \\
        --engineDir engines/${NAME} \\
        --vlm --minImageTokens 4 --maxImageTokens ${MAX_IMAGE_TOKENS} --maxInputLen ${MAX_INPUT_LEN}

    ./build/examples/multimodal/visual_build \\
        --onnxDir onnx_models/${NAME}/visual_enc_onnx \\
        --engineDir visual_engines/${NAME}
EOF
