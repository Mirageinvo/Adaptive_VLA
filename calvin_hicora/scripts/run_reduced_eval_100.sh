#!/usr/bin/env bash
# Stage-4 step-matched closed-loop SR-100 launcher (aicenter4, PyBullet PlayTable via
# venvs/calvin_env). Sequentially evaluates step-matched native checkpoints on the FIXED
# pool of 100 chains (official get_sequences(1000) under temp_seed(0), prefix 100 — the
# same pool as the s0@10k run) and produces paired comparisons.
#
# Jobs (default): s0@20k on GPU1, s1@20k on GPU0. s0@10k is the already-measured JSON
# (its checkpoint was rotated away), used as the paired baseline for s0@20k.
#
# Each job on GPU g: optionally stop the train on that GPU (only valid right after the
# step_20k save, so nothing is lost), run the eval, then resume the train from latest.
#
# Usage:
#   JOBS="s0:20k s1:20k" PAUSE_TRAIN=1 bash calvin_hicora/scripts/run_reduced_eval_100.sh
#   JOBS="s1:20k" bash calvin_hicora/scripts/run_reduced_eval_100.sh      # no pause (GPU must be free)
# Never uses best/last.ckpt.
set -euo pipefail
ROOT="${ROOT:-/datasets/labuser}"
REPO="${REPO:-${ROOT}/repo/Adaptive_VLA}"
CK="${CK:-${ROOT}/checkpoints/vla}"
RES="${RES:-${REPO}/calvin_hicora/results/hulc}"
LOG_DIR="${LOG_DIR:-${ROOT}/logs}"
N_CHAINS="${N_CHAINS:-100}"
JOBS="${JOBS:-s0:20k s1:20k}"
PAUSE_TRAIN="${PAUSE_TRAIN:-0}"
S0_10K_JSON="${S0_10K_JSON:-${RES}/reduced_sr_s0_10k_20260928_091907.json}"
PY_VLA="${ROOT}/venvs/vla/bin/python"
STAMP="$(date +%Y%m%d_%H%M%S)"
MASTER_LOG="${LOG_DIR}/reduced_eval_100_${STAMP}.log"
mkdir -p "$LOG_DIR" "$RES"
log() { echo "[$(date -Is)] $*" | tee -a "$MASTER_LOG"; }

gpu_of()    { case "$1" in s0) echo 1;; s1) echo 0;; *) echo "bad seed $1" >&2; exit 2;; esac; }
config_of() { echo "config/train/bar_calvin_production_${1}_h100_1gpu.yaml"; }
resume_launcher_of() { case "$1" in s0) echo run_aicenter4_vla_production_gpu1_s0.sh;; s1) echo run_aicenter4_vla_production_gpu0.sh;; esac; }
tmux_of()   { echo "vla_prod_${1}"; }

ckpt_of() {  # seed tag -> path; refuse best/
  local seed=$1 tag=$2 p
  case "$tag" in
    latest) p="${CK}/production_${seed}/latest/last.ckpt";;
    *) p="${CK}/production_${seed}/step_${tag}.ckpt";;
  esac
  [[ "$p" == *"/best/"* ]] && { echo "best/ forbidden" >&2; exit 2; }
  echo "$p"
}

stop_train() {  # seed
  local seed=$1
  log "$seed: stopping train (PAUSE_TRAIN=1)"
  pkill -9 -u "$USER" -f "train_vla.py.*production_${seed}_" || true
  tmux kill-session -t "$(tmux_of "$seed")" 2>/dev/null || true
  sleep 15
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tee -a "$MASTER_LOG"
}

resume_train() {  # seed
  local seed=$1 gpu launcher
  gpu=$(gpu_of "$seed"); launcher=$(resume_launcher_of "$seed")
  log "$seed: resuming train on GPU${gpu} from latest via ${launcher}"
  tmux new-session -d -s "$(tmux_of "$seed")" \
    "cd '${REPO}' && RESUME_CKPT='${CK}/production_${seed}/latest/last.ckpt' CUDA_VISIBLE_DEVICES=${gpu} NVIDIA_VISIBLE_DEVICES=${gpu} bash calvin_hicora/scripts/${launcher}; echo EXIT:\$?; sleep 86400"
}

verify_step() {  # ckpt expected_step
  "$PY_VLA" - "$1" "$2" <<'PY'
import sys, torch
b = torch.load(sys.argv[1], map_location="cpu", mmap=True, weights_only=False)
gs = int(b.get("global_step", -1)); want = int(sys.argv[2])
print(f"ckpt global_step={gs} expected={want}")
sys.exit(0 if gs == want else 3)
PY
}

log "=== SR-100 step-matched launcher: jobs=[${JOBS}] N=${N_CHAINS} pause=${PAUSE_TRAIN} ==="
declare -A OUT_JSON
for job in $JOBS; do
  seed=${job%%:*}; tag=${job##*:}
  ckpt=$(ckpt_of "$seed" "$tag"); gpu=$(gpu_of "$seed")
  [ -f "$ckpt" ] || { log "$job: checkpoint missing: $ckpt — skip"; continue; }
  step_num=$(( ${tag%k} * 1000 ))
  verify_step "$ckpt" "$step_num" | tee -a "$MASTER_LOG" || { log "$job: step mismatch — skip"; continue; }
  out="${RES}/reduced_sr_${seed}_${tag}_${STAMP}.json"
  [ "$PAUSE_TRAIN" = 1 ] && stop_train "$seed"
  log "$job: eval on GPU${gpu} ckpt=$ckpt -> $out"
  set +e
  CKPT="$ckpt" OUT="$out" N_CHAINS="$N_CHAINS" \
    CUDA_VISIBLE_DEVICES="$gpu" NVIDIA_VISIBLE_DEVICES="$gpu" \
    LOG="${LOG_DIR}/hulc_reduced_sr_${seed}_${tag}_${STAMP}.log" \
    EXTRA_ARGS="--config $(config_of "$seed")" \
    bash "${REPO}/calvin_hicora/scripts/run_aicenter4_hulc_reduced_sr_gpu1.sh"
  rc=$?
  set -e
  log "$job: eval exit=$rc"
  [ "$PAUSE_TRAIN" = 1 ] && resume_train "$seed"
  [ -f "$out" ] && OUT_JSON["$job"]="$out"
done

# ---- paired comparisons on the same 100-chain pool ----
cmp="${REPO}/calvin_hicora/scripts/compare_sr_paired.py"
if [ -n "${OUT_JSON[s0:20k]:-}" ] && [ -f "$S0_10K_JSON" ]; then
  log "paired: s0@10k vs s0@20k (overfit check)"
  "$PY_VLA" "$cmp" --a "$S0_10K_JSON" --b "${OUT_JSON[s0:20k]}" --label-a s0@10k --label-b s0@20k \
    --out "${RES}/paired_s0_10k_vs_20k_${STAMP}.json" | tee -a "$MASTER_LOG"
fi
if [ -n "${OUT_JSON[s0:20k]:-}" ] && [ -n "${OUT_JSON[s1:20k]:-}" ]; then
  log "paired: s0@20k vs s1@20k (seed check)"
  "$PY_VLA" "$cmp" --a "${OUT_JSON[s0:20k]}" --b "${OUT_JSON[s1:20k]}" --label-a s0@20k --label-b s1@20k \
    --out "${RES}/paired_s0_vs_s1_20k_${STAMP}.json" | tee -a "$MASTER_LOG"
fi
log "done; master log: $MASTER_LOG"
