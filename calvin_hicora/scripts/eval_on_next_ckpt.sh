#!/usr/bin/env bash
# Zero-loss step-matched eval for ONE seed: wait for the next RollingDiskCheckpoint save
# (latest/last.ckpt, every 1000 optimizer steps), pin it as step_<N>k.ckpt, stop the train on
# that seed's own GPU (nothing is lost — latest == the pinned step), run SR-100 on the same
# fixed chain pool, then resume the train from latest with the original launch command.
#
#   SEED=s0 bash calvin_hicora/scripts/eval_on_next_ckpt.sh     # GPU1
#   SEED=s1 bash calvin_hicora/scripts/eval_on_next_ckpt.sh     # GPU0
# Never uses best/. Never touches GPU2.
set -uo pipefail
SEED="${SEED:?SEED=s0|s1}"
ROOT="${ROOT:-/datasets/labuser}"
REPO="${REPO:-${ROOT}/repo/Adaptive_VLA}"
CK="${ROOT}/checkpoints/vla/production_${SEED}"
RES="${REPO}/calvin_hicora/results/hulc"
PY="${ROOT}/venvs/vla/bin/python"
POLL="${POLL:-60}"
N_CHAINS="${N_CHAINS:-100}"
S0_10K_JSON="${S0_10K_JSON:-${RES}/reduced_sr_s0_10k_20260928_091907.json}"
case "$SEED" in
  s0) GPU=1; LAUNCHER=run_aicenter4_vla_production_gpu1_s0.sh;;
  s1) GPU=0; LAUNCHER=run_aicenter4_vla_production_gpu0.sh;;
  *) echo "bad SEED"; exit 2;;
esac
TMUX_TRAIN="vla_prod_${SEED}"
LOG="${ROOT}/logs/eval_on_next_ckpt_${SEED}_$(date +%Y%m%d_%H%M%S).log"
log() { echo "[$(date -Is)] $*" | tee -a "$LOG"; }

read_step() {
  "$PY" - "$1" <<'PY' 2>/dev/null || echo -1
import sys, torch
print(int(torch.load(sys.argv[1], map_location="cpu", mmap=True, weights_only=False).get("global_step", -1)))
PY
}

SRC="${CK}/latest/last.ckpt"
BASE_STEP=$(read_step "$SRC"); BASE_MT=$(stat -c %Y "$SRC")
log "$SEED: GPU${GPU}; current latest step=${BASE_STEP}; waiting for next save"

# 1) wait for the next completed save (new mtime, no staging/backup dirs, stable 60s)
while :; do
  sleep "$POLL"
  [ -f "$SRC" ] || continue
  mt=$(stat -c %Y "$SRC")
  [ "$mt" != "$BASE_MT" ] || continue
  [ -e "${CK}/latest_backup" ] || [ -e "${CK}/.latest_staging" ] && continue
  sleep 60
  [ "$(stat -c %Y "$SRC")" = "$mt" ] || continue
  [ -e "${CK}/latest_backup" ] || [ -e "${CK}/.latest_staging" ] && continue
  STEP=$(read_step "$SRC")
  [ "$STEP" -gt "$BASE_STEP" ] 2>/dev/null && break
  log "$SEED: mtime changed but step=${STEP} not > ${BASE_STEP}; keep waiting"; BASE_MT=$mt
done
TAG="$(( STEP / 1000 ))k"
PIN="${CK}/step_${TAG}.ckpt"

# 2) pin (hardlink: survives later rotation; no extra disk until then)
ln -f "$SRC" "$PIN"
log "$SEED: new save step=${STEP} -> pinned ${PIN} (inode $(stat -c %i "$PIN"))"

# 3) stop train on this seed's GPU (right after the save => zero steps lost)
log "$SEED: stopping train (tmux ${TMUX_TRAIN})"
pkill -9 -u "$USER" -f "train_vla.py.*production_${SEED}_" || true
tmux kill-session -t "$TMUX_TRAIN" 2>/dev/null || true
for _ in $(seq 1 30); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" | tr -d " ")
  [ "${used:-99999}" -lt 2000 ] && break; sleep 5
done
log "$SEED: GPU${GPU} mem after stop: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i "$GPU")"

# 4) SR-100 on the fixed pool
OUT="${RES}/reduced_sr_${SEED}_${TAG}_$(date +%Y%m%d_%H%M%S).json"
log "$SEED: SR-${N_CHAINS} eval ckpt=${PIN} -> ${OUT}"
CKPT="$PIN" OUT="$OUT" N_CHAINS="$N_CHAINS" \
  CUDA_VISIBLE_DEVICES="$GPU" NVIDIA_VISIBLE_DEVICES="$GPU" \
  LOG="${ROOT}/logs/hulc_reduced_sr_${SEED}_${TAG}.log" \
  EXTRA_ARGS="--config config/train/bar_calvin_production_${SEED}_h100_1gpu.yaml" \
  bash "${REPO}/calvin_hicora/scripts/run_aicenter4_hulc_reduced_sr_gpu1.sh" >>"$LOG" 2>&1
log "$SEED: eval exit=$?"

# 5) resume train from latest (== pinned step) with the original launch command
log "$SEED: resuming train on GPU${GPU}"
tmux new-session -d -s "$TMUX_TRAIN" \
  "cd ${REPO} && CUDA_VISIBLE_DEVICES=${GPU} NVIDIA_VISIBLE_DEVICES=${GPU} RESUME_CKPT=${CK}/latest/last.ckpt bash calvin_hicora/scripts/${LAUNCHER}; echo EXIT:\$?; sleep 3600"
sleep 5; tmux has-session -t "$TMUX_TRAIN" && log "$SEED: train tmux up"

# 6) summary (+ paired vs s0@10k for s0)
if [ -f "$OUT" ]; then
  "$PY" -c "import json;d=json.load(open('$OUT'));print('RESULT',d['ckpt_step'],d['chain_sr_pct'],'AvgLen',d['avg_seq_len'])" | tee -a "$LOG"
  if [ "$SEED" = s0 ] && [ -f "$S0_10K_JSON" ]; then
    "$PY" "${REPO}/calvin_hicora/scripts/compare_sr_paired.py" --a "$S0_10K_JSON" --b "$OUT" \
      --label-a s0@10k --label-b "s0@${TAG}" --out "${RES}/paired_s0_10k_vs_${TAG}.json" | tee -a "$LOG"
  fi
fi
log "$SEED: done"
