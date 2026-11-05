#!/usr/bin/env bash
# Fresh CALVIN BAR fit, seed 0, one GPU. Smoke, then 30k steps.
# SR-300 at optimizer steps 10000, 20000, 30000. SIGTERM only this process.
set -euo pipefail

GPU="${GPU:-5}"
ROOT="${ROOT:-/datasets/labuser}"
REPO="${REPO:-${ROOT}/repo/Adaptive_VLA}"
VENV="${VENV:-${ROOT}/venvs/vla}"
DATASET="${DATASET:-${ROOT}/calvin_full/task_D_D}"
CODEC="${CODEC:-}"
SKIP_PROBE="${SKIP_PROBE:-0}"
CONFIG_REL="config/train/bar_calvin_restart_s0_h100_1gpu.yaml"
CKPT="${CKPT:-${ROOT}/checkpoints/vla/calvin_s0}"
SMOKE_CKPT="${SMOKE_CKPT:-${ROOT}/checkpoints/vla/calvin_s0_smoke}"
LOG_DIR="${LOG_DIR:-${ROOT}/logs}"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="${LOG:-${LOG_DIR}/calvin_s0_gpu${GPU}_${STAMP}.log}"
PROBE_OUT="${PROBE_OUT:-${LOG_DIR}/calvin_s0_probe_${STAMP}.json}"
LOCK="/tmp/gpu${GPU}.lock"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GPU}"
export NVIDIA_VISIBLE_DEVICES="${GPU}"
export HF_HOME="${HF_HOME:-${ROOT}/hf_cache}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/hub}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH="${REPO}/third_party/actioncodec${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,max_split_size_mb:128,garbage_collection_threshold:0.6}"
if [[ -n "${CUDA_DEVICE_MEMORY_LIMIT:-}" ]]; then
  export CUDA_DEVICE_MEMORY_LIMIT
  export CUDA_DEVICE_MEMORY_LIMIT_0="${CUDA_DEVICE_MEMORY_LIMIT}"
fi
export CUDA_MEMORY_FRACTION="${CUDA_MEMORY_FRACTION:-0.85}"
PATH_OVERRIDES=()
if [[ -n "${DATASET}" ]]; then
  PATH_OVERRIDES+=("DATASET.root=${DATASET}")
fi
if [[ -n "${CODEC}" ]]; then
  PATH_OVERRIDES+=("MODEL.action_processor.kwargs.pretrained_model_name_or_path=${CODEC}")
fi

mkdir -p "${LOG_DIR}" "${HF_HOME}" "${CKPT}"
exec 9>"${LOCK}"
if ! flock -n 9; then
  echo "gpu${GPU} lock is already held: ${LOCK}" >&2
  exit 1
fi

# shellcheck disable=SC1091
source "${VENV}/bin/activate"
cd "${REPO}/third_party/actioncodec"

log() { echo "[calvin-s0 $(date -Is)] $*" | tee -a "${LOG}"; }

apps="$(nvidia-smi -i "${GPU}" --query-compute-apps=pid,process_name --format=csv,noheader || true)"
if [[ -n "${apps}" ]]; then
  log "GPU ${GPU} is not free. compute-apps:"
  echo "${apps}" | tee -a "${LOG}"
  exit 1
fi

log "gpu=${GPU} ckpt=${CKPT} dataset=${DATASET}"
nvidia-smi -i "${GPU}" --query-gpu=index,name,memory.used,memory.total --format=csv,noheader | tee -a "${LOG}"
df -h "${ROOT}" | tee -a "${LOG}"

find_old_ckpt() {
  local cand
  for cand in \
    "${ROOT}/checkpoints/vla/production_s0/latest/step_17k/last.ckpt" \
    "${ROOT}/checkpoints/vla/production_s0/step_17k/last.ckpt" \
    "${ROOT}/checkpoints/vla/production_s0/latest/last.ckpt"
  do
    if [[ -f "${cand}" ]]; then
      echo "${cand}"
      return 0
    fi
  done
  return 1
}

if [[ "${SKIP_PROBE}" == "1" ]]; then
  log "probe skipped"
elif old="$(find_old_ckpt)"; then
  log "probe ${old}"
  set +e
  python "${REPO}/calvin_hicora/scripts/calvin_preflight_probe.py" \
    --ckpt "${old}" \
    --dataset "${DATASET}" \
    --device cuda:0 \
    --out "${PROBE_OUT}" \
    >>"${LOG}" 2>&1
  probe_rc=$?
  set -e
  log "probe exit=${probe_rc} json=${PROBE_OUT}"
  if [[ "${probe_rc}" -ne 0 ]]; then
    log "probe blocked step 0 (exit ${probe_rc}). Training was not started."
    exit "${probe_rc}"
  fi
  for stale in \
    "${ROOT}/checkpoints/vla/production_s0" \
    "${ROOT}/checkpoints/vla/production_s1"
  do
    if [[ -d "${stale}" ]]; then
      log "old tree left in place: ${stale}"
    fi
  done
else
  log "no production_s0 checkpoint on this host; probe skipped"
fi

free_gb="$(df -BG "${ROOT}" | awk 'NR==2 {gsub(/G/,"",$4); print $4}')"
log "free_gb=${free_gb}"
if [[ "${free_gb}" -lt 40 ]]; then
  log "need at least 40G free under ${ROOT} for one rolling checkpoint"
  exit 1
fi

run_train() {
  local resume="${1:-}"
  shift || true
  local -a resume_args=()
  if [[ -n "${resume}" ]]; then
    resume_args=(--resume "${resume}")
  fi
  python scripts/train_vla.py --config "${CONFIG_REL}" "${PATH_OVERRIDES[@]}" "${resume_args[@]}" "$@" >>"${LOG}" 2>&1 &
  echo $! >"${CKPT}/train.pid"
  log "train pid=$(cat "${CKPT}/train.pid") resume=${resume:-none}"
}

wait_pid() {
  local pid="$1"
  while kill -0 "${pid}" 2>/dev/null; do
    sleep 30
  done
  wait "${pid}"
}

log "smoke 30 optimizer steps, one radar pass, ckpt=${SMOKE_CKPT}"
python scripts/train_vla.py --config "${CONFIG_REL}" "${PATH_OVERRIDES[@]}" \
  "TRAINING.training_steps=30" \
  "TRAINING.radar_every_optimizer_steps=30" \
  "TRAINING.ckpt_dir=${SMOKE_CKPT}" \
  >>"${LOG}" 2>&1
if ! grep -q '\[radar @ step ' "${LOG}"; then
  log "smoke finished without a radar line. Real fit was not started."
  exit 1
fi
if grep -E 'OutOfMemory|CUDA out of memory|non-finite' "${LOG}" | tail -5 | tee -a "${LOG}"; then
  if grep -q -E 'OutOfMemory|CUDA out of memory' "${LOG}"; then
    log "smoke hit OOM. Real fit was not started."
    exit 1
  fi
fi
log "smoke ok; smoke checkpoint left on disk"

log "real fit from step 0"
run_train "" "TRAINING.ckpt_dir=${CKPT}"
train_pid="$(cat "${CKPT}/train.pid")"

pin_and_eval() {
  local step="$1"
  local pin="${CKPT}/pins/step_${step}"
  mkdir -p "${pin}"
  cp -al "${CKPT}/latest/last.ckpt" "${pin}/last.ckpt"
  sha256sum "${pin}/last.ckpt" | awk '{print $1}' >"${pin}/sha256"
  local sr_json="${LOG_DIR}/calvin_s0_sr${step}_${STAMP}.json"
  python "${REPO}/calvin_hicora/scripts/hulc_reduced_sr_eval.py" \
    --ckpt "${pin}/last.ckpt" \
    --config "${CONFIG_REL}" \
    --dataset "${DATASET}" \
    --n-chains 300 \
    --device cuda:0 \
    --seed 0 \
    --out "${sr_json}" \
    >>"${LOG}" 2>&1
  local prev=""
  if [[ "${step}" == "20000" ]]; then
    prev="${LOG_DIR}/calvin_s0_sr10000_${STAMP}.json"
  elif [[ "${step}" == "30000" ]]; then
    prev="${LOG_DIR}/calvin_s0_sr20000_${STAMP}.json"
  fi
  local decision="${LOG_DIR}/calvin_s0_decision_${step}_${STAMP}.json"
  python "${REPO}/calvin_hicora/scripts/calvin_gate_decision.py" \
    --step "${step}" \
    --sr "${sr_json}" \
    --radar "${CKPT}/radar.jsonl" \
    --previous-sr "${prev}" \
    --out "${decision}" \
    >>"${LOG}" 2>&1
  log "gate ${step} decision $(python -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["stop"], d["reasons"])' "${decision}")"
  python -c 'import json,sys; d=json.load(open(sys.argv[1])); raise SystemExit(0 if not d["stop"] else 3)' "${decision}"
}

stop_train() {
  local pid="$1"
  if kill -0 "${pid}" 2>/dev/null; then
    log "SIGTERM ${pid}"
    kill -TERM "${pid}"
    local i
    for i in $(seq 1 60); do
      kill -0 "${pid}" 2>/dev/null || return 0
      sleep 10
    done
    log "process ${pid} still alive after SIGTERM"
    return 1
  fi
}

advance_ok() {
  local after="$1"
  local deadline=$((SECONDS + 1800))
  while (( SECONDS < deadline )); do
    local seen
    seen="$(grep -o '\[calvin\] optimizer_step=[0-9]*' "${LOG}" | tail -1 | grep -o '[0-9]*' || true)"
    if [[ -n "${seen}" && "${seen}" -gt "${after}" ]]; then
      log "resumed, optimizer_step=${seen}"
      return 0
    fi
    sleep 20
  done
  return 1
}

for step in 10000 20000 30000; do
  log "waiting for optimizer step ${step}"
  while true; do
    if grep -q "rotated step=${step} " "${LOG}" && grep -q "\"optimizer_step\": ${step}" "${CKPT}/radar.jsonl" 2>/dev/null; then
      break
    fi
    if ! kill -0 "${train_pid}" 2>/dev/null; then
      if [[ "${step}" == "30000" ]] && grep -q "rotated step=30000 " "${LOG}"; then
        break
      fi
      log "train pid ${train_pid} exited before step ${step}"
      exit 1
    fi
    sleep 60
  done
  stop_train "${train_pid}" || exit 1
  if ! pin_and_eval "${step}"; then
    log "stop rule fired at ${step}. Fit left stopped."
    exit 0
  fi
  if [[ "${step}" == "30000" ]]; then
    final="${LOG_DIR}/calvin_s0_sr1000_${STAMP}.json"
    log "final SR-1000"
    python "${REPO}/calvin_hicora/scripts/hulc_reduced_sr_eval.py" \
      --ckpt "${CKPT}/pins/step_30000/last.ckpt" \
      --config "${CONFIG_REL}" \
      --dataset "${DATASET}" \
      --n-chains 1000 \
      --device cuda:0 \
      --seed 0 \
      --out "${final}" \
      >>"${LOG}" 2>&1
    log "done ${final}"
    exit 0
  fi
  run_train "${CKPT}/pins/step_${step}/last.ckpt" "TRAINING.ckpt_dir=${CKPT}"
  train_pid="$(cat "${CKPT}/train.pid")"
  if ! advance_ok "${step}"; then
    log "resume did not advance past ${step}; one retry"
    stop_train "${train_pid}" || true
    run_train "${CKPT}/pins/step_${step}/last.ckpt" "TRAINING.ckpt_dir=${CKPT}"
    train_pid="$(cat "${CKPT}/train.pid")"
    if ! advance_ok "${step}"; then
      log "retry failed at ${step}. Fit left stopped."
      exit 1
    fi
  fi
done
