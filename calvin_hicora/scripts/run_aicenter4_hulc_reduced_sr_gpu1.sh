#!/usr/bin/env bash
# Reduced SR eval for s0@10k on aicenter4 GPU1 (pause train first). Uses calvin_env py3.10
# (PlayTable/pybullet) + torch installed there — NOT GPU2.
set -euo pipefail
ROOT="${ROOT:-/datasets/labuser}"
REPO="${REPO:-${ROOT}/repo/Adaptive_VLA}"
VENV="${VENV:-${ROOT}/venvs/calvin_env}"
LOG_DIR="${LOG_DIR:-${ROOT}/logs}"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="${LOG:-${LOG_DIR}/hulc_reduced_sr_s0_${STAMP}.log}"
OUT="${OUT:-${REPO}/calvin_hicora/results/hulc/reduced_sr_s0_10k_${STAMP}.json}"
CKPT="${CKPT:-${ROOT}/checkpoints/vla/production_s0/latest/last.ckpt}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export NVIDIA_VISIBLE_DEVICES="${NVIDIA_VISIBLE_DEVICES:-1}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="${REPO}/third_party/actioncodec:${REPO}/calvin_hicora/env/calvin_env:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-${ROOT}/hf_cache}"
export TOKENIZERS_PARALLELISM=false
export CUDA_DEVICE_MEMORY_LIMIT=73728m
export CUDA_DEVICE_MEMORY_LIMIT_0=73728m
export CUDA_DEVICE_MEMORY_LIMIT_1=73728m
export CUDA_DEVICE_MEMORY_LIMIT_2=73728m

mkdir -p "${LOG_DIR}" "$(dirname "${OUT}")"
# shellcheck disable=SC1091
source "${VENV}/bin/activate"
cd "${REPO}/third_party/actioncodec"

echo "=== reduced SR eval $(date -Is) cuda=${CUDA_VISIBLE_DEVICES} ckpt=${CKPT} ===" | tee -a "${LOG}"
nvidia-smi --query-gpu=index,memory.used --format=csv | tee -a "${LOG}"

python "${REPO}/calvin_hicora/scripts/hulc_reduced_sr_eval.py" \
  --ckpt "${CKPT}" \
  --config config/train/bar_calvin_production_s0_h100_1gpu.yaml \
  --n-chains "${N_CHAINS:-0}" \
  --budget-hours "${BUDGET_HOURS:-4.5}" \
  --n-min "${N_MIN:-50}" \
  --n-max "${N_MAX:-100}" \
  --ep-len "${EP_LEN:-360}" \
  --dtype float16 \
  --device cuda:0 \
  --out "${OUT}" \
  ${EXTRA_ARGS:-} \
  2>&1 | tee -a "${LOG}"

echo "EXIT:$?" | tee -a "${LOG}"
