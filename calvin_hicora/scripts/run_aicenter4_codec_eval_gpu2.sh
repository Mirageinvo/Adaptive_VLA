#!/usr/bin/env bash
# Convert official CALVIN tree → action-chunk dataset with enabled dev split,
# then run eval_codec_recon for RVQ s0/s1 on physical GPU2 (does not touch VLA).
set -euo pipefail

ROOT="${ROOT:-/datasets/labuser}"
REPO="${REPO:-${ROOT}/repo/Adaptive_VLA}"
VENV="${VENV:-${ROOT}/venvs/vla}"
CALVIN_ROOT="${CALVIN_ROOT:-${ROOT}/calvin_full/task_D_D/task_D_D}"
CONVERTED="${CONVERTED:-${ROOT}/calvin_converted/task_D_D_actions_v3}"
LOG_DIR="${LOG_DIR:-${ROOT}/logs}"
RESULTS="${RESULTS:-${REPO}/calvin_hicora/results/codec}"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="${LOG:-${LOG_DIR}/codec_eval_gpu2_${STAMP}.log}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export NVIDIA_VISIBLE_DEVICES="${NVIDIA_VISIBLE_DEVICES:-2}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "${LOG_DIR}" "${RESULTS}" "${CONVERTED}"
# shellcheck disable=SC1091
source "${VENV}/bin/activate"
cd "${REPO}"

{
  echo "=== codec eval GPU2 ${STAMP} ==="
  echo "cuda_visible=${CUDA_VISIBLE_DEVICES}"
  nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv
  echo "calvin_root=${CALVIN_ROOT}"
  echo "converted=${CONVERTED}"
} | tee -a "${LOG}"

if [[ ! -f "${CONVERTED}/data_manifest.json" ]]; then
  echo "=== convert_calvin (CPU) ===" | tee -a "${LOG}"
  python calvin_hicora/scripts/convert_calvin.py \
    --dataset-root "${CALVIN_ROOT}" \
    --output-root "${CONVERTED}" \
    --chunk-length 30 \
    --execution-horizon 12 \
    2>&1 | tee -a "${LOG}"
else
  echo "=== reuse existing converted dataset ===" | tee -a "${LOG}"
  python - <<PY | tee -a "${LOG}"
import json
from pathlib import Path
m=json.loads(Path("${CONVERTED}/data_manifest.json").read_text())
print("format", m.get("format_version"), "dev", m.get("development_split"))
PY
fi

run_eval() {
  local seed="$1"
  local model="${ROOT}/checkpoints/codec/rvq_posttrain_s${seed}/best/model"
  local out="${RESULTS}/recon_rvq_s${seed}_dev_${STAMP}.json"
  echo "=== eval_codec_recon seed=${seed} model=${model} ===" | tee -a "${LOG}"
  python calvin_hicora/scripts/eval_codec_recon.py \
    --model "${model}" \
    --data-root "${CONVERTED}" \
    --output "${out}" \
    --protocol calvin_hicora/protocols/codec_protocol.json \
    --split dev \
    --seed "${seed}" \
    --device cuda:0 \
    --batch-size 128 \
    --num-workers 4 \
    --enforce-gate \
    2>&1 | tee -a "${LOG}"
  echo "wrote ${out}" | tee -a "${LOG}"
}

run_eval 0
run_eval 1
echo "=== DONE codec eval GPU2 ===" | tee -a "${LOG}"
