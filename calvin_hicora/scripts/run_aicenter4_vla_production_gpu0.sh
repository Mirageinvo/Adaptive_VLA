#!/usr/bin/env bash
# Host-native (no Docker GPU) VLA production train on aicenter4 GPU0 (seed1).
set -euo pipefail

ROOT="${ROOT:-/datasets/labuser}"
REPO="${REPO:-${ROOT}/repo/Adaptive_VLA}"
VENV="${VENV:-${ROOT}/venvs/vla}"
CONFIG="${CONFIG:-config/train/bar_calvin_production_s1_h100_1gpu.yaml}"
LOG_DIR="${LOG_DIR:-${ROOT}/logs}"
LOG="${LOG:-${LOG_DIR}/vla_production_s1_$(date +%Y%m%d_%H%M%S).log}"
RESUME_CKPT="${RESUME_CKPT:-}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export NVIDIA_VISIBLE_DEVICES="${NVIDIA_VISIBLE_DEVICES:-0}"
export HF_HOME="${HF_HOME:-${ROOT}/hf_cache}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/hub}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH="${REPO}/third_party/actioncodec:${PYTHONPATH:-}"
# Fragmentation + HAMI: smaller splits + earlier GC so reserved does not ride
# the Device OOM …/85520809984 wall while torch still reports free MiB.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,max_split_size_mb:128,garbage_collection_threshold:0.6}"
# Force-overwrite host HAMI defaults (81559m). `${VAR:-default}` would keep the
# injected full-cap limit and the Device OOM …/85520809984 failure mode remains.
export CUDA_DEVICE_MEMORY_LIMIT=73728m
export CUDA_DEVICE_MEMORY_LIMIT_0=73728m
export CUDA_DEVICE_MEMORY_LIMIT_1=73728m
export CUDA_DEVICE_MEMORY_LIMIT_2=73728m
# Cap PyTorch below HAMI (see train_vla set_per_process_memory_fraction).
export CUDA_MEMORY_FRACTION="${CUDA_MEMORY_FRACTION:-0.85}"

mkdir -p "${LOG_DIR}" "${HF_HOME}" \
  "${ROOT}/checkpoints/vla/production_s1"

# shellcheck disable=SC1091
source "${VENV}/bin/activate"

cd "${REPO}/third_party/actioncodec"
echo "=== aicenter4 production GPU0 $(date -Is) ===" | tee -a "${LOG}"
echo "cuda_visible=${CUDA_VISIBLE_DEVICES} config=${CONFIG} resume=${RESUME_CKPT:-none}" | tee -a "${LOG}"
echo "alloc=${PYTORCH_CUDA_ALLOC_CONF} hami_limit=${CUDA_DEVICE_MEMORY_LIMIT_0}" | tee -a "${LOG}"
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv | tee -a "${LOG}"

RESUME_ARGS=()
if [[ -n "${RESUME_CKPT}" ]]; then
  RESUME_ARGS=(--resume "${RESUME_CKPT}")
fi
python scripts/train_vla.py --config "${CONFIG}" "${RESUME_ARGS[@]}" 2>&1 | tee -a "${LOG}"
