#!/usr/bin/env bash
# Wall-time pilot: s0 latest@10k, 100 chains on GPU2 (leave VLA trains on 0/1).
set -euo pipefail
ROOT="${ROOT:-/datasets/labuser}"
REPO="${REPO:-${ROOT}/repo/Adaptive_VLA}"
VENV="${VENV:-${ROOT}/venvs/vla}"
LOG_DIR="${LOG_DIR:-${ROOT}/logs}"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="${LOG:-${LOG_DIR}/hulc_walltime_pilot_s0_${STAMP}.log}"
OUT="${OUT:-${REPO}/calvin_hicora/results/hulc/walltime_pilot_s0_${STAMP}.json}"
CKPT="${CKPT:-${ROOT}/checkpoints/vla/production_s0/latest/last.ckpt}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export NVIDIA_VISIBLE_DEVICES="${NVIDIA_VISIBLE_DEVICES:-2}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="${REPO}/third_party/actioncodec:${PYTHONPATH:-}"
# Do NOT prepend calvin_hicora — its scripts/ package shadows actioncodec scripts.utils.
export HF_HOME="${HF_HOME:-${ROOT}/hf_cache}"
export TOKENIZERS_PARALLELISM=false

mkdir -p "${LOG_DIR}" "$(dirname "${OUT}")"
# shellcheck disable=SC1091
source "${VENV}/bin/activate"
cd "${REPO}/third_party/actioncodec"

echo "=== walltime pilot $(date -Is) cuda=${CUDA_VISIBLE_DEVICES} ckpt=${CKPT} ===" | tee -a "${LOG}"
nvidia-smi --query-gpu=index,memory.used --format=csv | tee -a "${LOG}"

python "${REPO}/calvin_hicora/scripts/hulc_walltime_pilot.py" \
  --ckpt "${CKPT}" \
  --config config/train/bar_calvin_production_s0_h100_1gpu.yaml \
  --n-chains "${N_CHAINS:-100}" \
  --ep-len "${EP_LEN:-360}" \
  --dtype float16 \
  --device cuda:0 \
  --out "${OUT}" \
  2>&1 | tee -a "${LOG}"

echo "EXIT:$?" | tee -a "${LOG}"
