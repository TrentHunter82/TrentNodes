#!/usr/bin/env bash
# Start the Molmo3 vLLM server for the "Molmo3 Ground" node.
#
# The server has its own Python environment (vllm==0.26.0), apart from
# ComfyUI. Install: https://github.com/allenai/molmo3-vllm
#
# Environment variables:
#   MOLMO3_ROOT     folder with venv/ and hf/   (default /mnt/c/molmo3)
#   MOLMO3_MODEL    checkpoint                  (default allenai/Molmo3-4B)
#   MOLMO3_PORT     port                        (default 8000)
#   MOLMO3_GPU_FRAC part of the GPU memory that vLLM takes (default 0.2)
set -euo pipefail
ROOT="${MOLMO3_ROOT:-/mnt/c/molmo3}"
export HF_HOME="${HF_HOME:-$ROOT/hf}"
# The FlashInfer sampler compiles with nvcc at the first request. Use the
# PyTorch sampler so that the server needs no CUDA toolkit.
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

exec "$ROOT/venv/bin/vllm-omni" serve "${MOLMO3_MODEL:-allenai/Molmo3-4B}" --omni \
  --served-model-name molmo3 \
  --host 127.0.0.1 --port "${MOLMO3_PORT:-8000}" \
  --dtype bfloat16 --max-model-len 12800 --max-num-batched-tokens 12800 \
  --gpu-memory-utilization "${MOLMO3_GPU_FRAC:-0.2}" \
  --limit-mm-per-prompt '{"image": 5, "video": 1}' "$@"
