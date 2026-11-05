#!/usr/bin/env bash
# Closed-loop gate for the continuous BF16 seed.
# Run in tmux. One instance only. Does not stop training.
# Never deletes latest/last.ckpt or pins/step_5000.

set -u
set -o pipefail

CKPT_ROOT=/home/labuser/checkpoints/vla/calvin_s0_bf16
LATEST="${CKPT_ROOT}/latest/last.ckpt"
PIN_ROOT="${CKPT_ROOT}/pins"
TRAIN_LOG=/home/labuser/logs/calvin_s0_bf16_from0.log
LOG_FILE=/home/labuser/logs/evaluation_gate.log
STATE_DIR=/home/labuser/logs/evaluation_gate
JSON_DIR=/home/labuser/logs

PYTHON=/home/labuser/venvs/vla/bin/python
SR_SCRIPT=/home/labuser/Adaptive_VLA/calvin_hicora/scripts/hulc_reduced_sr_eval.py
CONFIG=/home/labuser/Adaptive_VLA/third_party/actioncodec/config/train/bar_calvin_restart_s0_h100_1gpu.yaml
DATASET=/mnt/aicenter1-datasets/labuser/calvin_full/task_D_D/task_D_D
CODEC=/home/labuser/checkpoints/codec/rvq_posttrain_s0/best/model
ACTIONCODEC=/home/labuser/Adaptive_VLA/third_party/actioncodec

HF_REPO=hackhackhack66666/unknown
HF_HOME=/home/labuser/hf_cache

N_CHAINS=500
POLL_SECONDS=20
MIN_CKPT_BYTES=20000000000
MIN_FREE_BYTES=37000000000
REQUIRED_STEPS="10000 15000 20000 25000 30000"
PROTECTED_STEPS="5000"

mkdir -p "$STATE_DIR" "$PIN_ROOT" "$(dirname "$LOG_FILE")"
exec 9>"${STATE_DIR}/worker.lock"
if ! flock -n 9; then
  echo "worker_gate already running" >&2
  exit 1
fi

log() {
  printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$LOG_FILE"
}

is_word() {
  local word=$1 list=$2
  [[ " ${list} " == *" ${word} "* ]]
}

free_bytes() {
  df -B1 --output=avail "$CKPT_ROOT" | awk 'NR==2 {print $1}'
}

ckpt_step() {
  "$PYTHON" - "$1" <<'PY'
import sys
import torch
path = sys.argv[1]
blob = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
print(int(blob.get("global_step", -1)))
del blob
PY
}

file_stable() {
  local path=$1 size_a size_b
  [[ -f "$path" ]] || return 1
  size_a=$(stat -c %s "$path")
  sleep "$POLL_SECONDS"
  size_b=$(stat -c %s "$path")
  [[ "$size_a" == "$size_b" && "$size_a" -ge "$MIN_CKPT_BYTES" ]]
}

mark() {
  local kind=$1 step=$2
  mkdir -p "${STATE_DIR}/${kind}"
  : > "${STATE_DIR}/${kind}/${step}"
}

marked() {
  [[ -f "${STATE_DIR}/$1/$2" ]]
}

json_path() {
  echo "${JSON_DIR}/calvin_s0_bf16_sr500_step${1}.json"
}

pin_path() {
  echo "${PIN_ROOT}/step_${1}/last.ckpt"
}

ensure_pin() {
  local step=$1 dest pending got
  if is_word "$step" "$PROTECTED_STEPS"; then
    mark seen "$step"
    return 0
  fi
  dest=$(pin_path "$step")
  if [[ -f "$dest" ]]; then
    mark seen "$step"
    return 0
  fi
  if marked seen "$step" || marked lost "$step"; then
    return 0
  fi
  if [[ ! -f "$LATEST" ]]; then
    log "missing latest while looking for step ${step}"
    return 0
  fi
  if [[ "$(free_bytes)" -lt "$MIN_FREE_BYTES" ]]; then
    log "not enough free disk to pin step ${step}; left latest untouched"
    return 0
  fi
  got=$(ckpt_step "$LATEST") || return 0
  if [[ "$got" != "$step" ]]; then
    log "lost step ${step}: latest global_step=${got}"
    mark lost "$step"
    return 0
  fi
  mkdir -p "${PIN_ROOT}/step_${step}"
  pending="${PIN_ROOT}/step_${step}/last.ckpt.pending"
  if [[ -e "$pending" || -e "$dest" ]]; then
    log "refuse to overwrite pin files for step ${step}"
    return 0
  fi
  ln "$LATEST" "$pending" || return 0
  got=$(ckpt_step "$pending") || got=-1
  if [[ "$got" != "$step" ]]; then
    rm -f "$pending"
    log "refusing pin step ${step}: linked global_step=${got}"
    mark lost "$step"
    return 0
  fi
  mv "$pending" "$dest"
  log "pinned step ${step} -> ${dest}"
  mark seen "$step"
}

scan_rotations() {
  local step
  [[ -f "$TRAIN_LOG" ]] || return 0
  while read -r step; do
    [[ "$step" =~ ^[0-9]+$ ]] || continue
    [[ "$step" -ge 6000 ]] || continue
    ensure_pin "$step"
  done < <(grep -oE 'rotated step=[0-9]+' "$TRAIN_LOG" | awk -F= '{print $2}' | sort -n | uniq)
}

run_sr() {
  local step=$1 ckpt=$2 out=$3
  log "start SR-${N_CHAINS} step=${step}"
  CUDA_VISIBLE_DEVICES=5 CUDA_DEVICE_ORDER=PCI_BUS_ID \
    CODEC="$CODEC" \
    HF_HOME="$HF_HOME" \
    HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub" \
    TOKENIZERS_PARALLELISM=false \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH="$ACTIONCODEC" \
    SR_MAX_MEMORY_FRACTION=0.22 \
    "$PYTHON" -u "$SR_SCRIPT" \
      --ckpt "$ckpt" \
      --config "$CONFIG" \
      --dataset "$DATASET" \
      --codec "$CODEC" \
      --n-chains "$N_CHAINS" \
      --seed 0 \
      --dtype bfloat16 \
      --device cuda:0 \
      --ep-len 360 \
      --expect-step "$step" \
      --out "$out" \
      > "${JSON_DIR}/calvin_s0_bf16_sr500_step${step}.log" 2>&1
}

avg_len() {
  "$PYTHON" - "$1" <<'PY'
import json
import sys
report = json.load(open(sys.argv[1]))
keys = ["SR1", "SR2", "SR3", "SR4", "SR5"]
missing = [key for key in keys if key not in report]
if missing:
    raise SystemExit(f"missing {missing}")
print(f"{sum(float(report[key]) for key in keys):.6f}")
PY
}

record_avg() {
  local step=$1 value=$2 history peak
  if is_word "$step" "$REQUIRED_STEPS"; then
    log "step ${step} AvgLen=${value} required pin, not part of the intermediate streak"
    return 0
  fi
  history="${STATE_DIR}/intermediate_avglen.tsv"
  if [[ ! -f "$history" ]] || ! awk -F'\t' -v s="$step" '$1==s {found=1} END {exit !found}' "$history"; then
    printf '%s\t%s\n' "$step" "$value" >> "$history"
  fi
  peak=$(awk -F'\t' '
    {sa=sb; a=b; sb=sc; b=c; sc=$1; c=$2+0; n++}
    END { if (n>=3 && a>b && b>c) print sa }
  ' "$history")
  if [[ -n "${peak}" ]] && ! marked stop "$step"; then
    log "[STOP SUGGESTION] Наблюдается физический оверфиттинг бэкбона. Пик качества пройден на шаге ${peak}."
    mark stop "$step"
  fi
}

upload_pin() {
  local step=$1 ckpt=$2
  "$PYTHON" - "$ckpt" "$step" "$HF_REPO" <<'PY'
import hashlib
import sys
from huggingface_hub import HfApi

path, step, repo = sys.argv[1:]
dest = f"bf16_from0/pins/step_{step}/last.ckpt"
digest = hashlib.sha256()
with open(path, "rb") as handle:
    for chunk in iter(lambda: handle.read(64 << 20), b""):
        digest.update(chunk)
local_sha = digest.hexdigest()
local_size = __import__("os").path.getsize(path)
print(f"local sha256={local_sha} bytes={local_size}", flush=True)
api = HfApi()
api.upload_file(
    path_or_fileobj=path,
    path_in_repo=dest,
    repo_id=repo,
    repo_type="model",
    commit_message=f"Add BF16 from0 step {step} pin",
)
info = api.get_paths_info(repo, [dest], repo_type="model", expand=True)[0]
remote_sha = info.lfs.sha256 if info.lfs is not None else None
print(f"remote sha256={remote_sha} bytes={info.size}", flush=True)
if remote_sha != local_sha or info.size != local_size:
    raise SystemExit("remote checksum mismatch")
PY
}

pin_busy() {
  local path=$1
  if command -v fuser >/dev/null 2>&1; then
    fuser -s "$path" 2>/dev/null
    return $?
  fi
  return 1
}

delete_pin() {
  local step=$1 path dir
  if is_word "$step" "$PROTECTED_STEPS"; then
    log "refuse to delete protected step ${step}"
    return 1
  fi
  path=$(pin_path "$step")
  dir="${PIN_ROOT}/step_${step}"
  case "$dir" in
    "${PIN_ROOT}/step_"[0-9]*) ;;
    *) log "refuse path ${dir}"; return 1 ;;
  esac
  if [[ -f "$path" ]] && pin_busy "$path"; then
    log "step ${step} pin is open by another process; not deleting"
    return 1
  fi
  rm -f "$path"
  rmdir "$dir" 2>/dev/null || true
  log "removed local pin step ${step}"
}

next_step() {
  local step path
  while read -r step; do
    [[ "$step" =~ ^[0-9]+$ ]] || continue
    is_word "$step" "$PROTECTED_STEPS" && continue
    marked bad "$step" && continue
    path=$(pin_path "$step")
    [[ -f "$path" ]] || continue
    if ! marked eval "$step"; then
      echo "$step"
      return 0
    fi
    if is_word "$step" "$REQUIRED_STEPS"; then
      if ! marked uploaded "$step"; then
        echo "$step"
        return 0
      fi
      if [[ -f "$path" ]]; then
        echo "$step"
        return 0
      fi
    else
      if [[ -f "$path" ]]; then
        echo "$step"
        return 0
      fi
    fi
  done < <(find "$PIN_ROOT" -mindepth 1 -maxdepth 1 -type d -name 'step_*' -printf '%f\n' \
    | sed 's/^step_//' | sort -n)
}

process_step() {
  local step=$1 ckpt out value
  ckpt=$(pin_path "$step")
  out=$(json_path "$step")
  [[ -f "$ckpt" ]] || return 0
  if ! marked eval "$step"; then
    if ! file_stable "$ckpt"; then
      log "step ${step} checkpoint is still changing"
      return 0
    fi
    if [[ "$(ckpt_step "$ckpt")" != "$step" ]]; then
      log "step ${step} pin global_step mismatch; leaving the file in place"
      mark bad "$step"
      return 0
    fi
    if [[ ! -s "$out" ]]; then
      run_sr "$step" "$ckpt" "$out" &
      local pid=$!
      while kill -0 "$pid" 2>/dev/null; do
        scan_rotations
        sleep "$POLL_SECONDS"
      done
      wait "$pid" || log "SR failed for step ${step}; pin kept"
    fi
    if [[ -s "$out" ]]; then
      value=$(avg_len "$out") || {
        log "step ${step} JSON has no SR1-SR5; pin kept"
        return 0
      }
      log "step ${step} AvgLen=${value}"
      record_avg "$step" "$value"
      mark eval "$step"
    else
      return 0
    fi
  fi
  if is_word "$step" "$REQUIRED_STEPS"; then
    if ! marked uploaded "$step"; then
      log "upload step ${step}"
      if upload_pin "$step" "$ckpt" >>"$LOG_FILE" 2>&1; then
        mark uploaded "$step"
      else
        log "upload failed for step ${step}; local pin kept"
        return 0
      fi
    fi
    delete_pin "$step" || true
  else
    delete_pin "$step" || true
  fi
}

log "watching ${PIN_ROOT} and ${TRAIN_LOG}"
while true; do
  scan_rotations
  step=$(next_step || true)
  if [[ -z "${step}" ]]; then
    sleep "$POLL_SECONDS"
    continue
  fi
  process_step "$step"
done
