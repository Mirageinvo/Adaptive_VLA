#!/bin/bash
# Wave-1 catch-up SFT: lower new-module LR + denser teacher, with snap_*.pt every val check.
# Usage: launch_sft_recipe_ab.sh [GPU=0] [SLOTS=1]
# Waits until calvin_eval count drops below MAX_EVAL before starting (default 1).
set -u
GPU=${1:-0}
SLOTS=${2:-1}
MAX_EVAL=${MAX_EVAL:-1}
E=/datasets/labuser/eval10k
R=$E/repo/Adaptive_VLA
PREP=$E/calvin_tree/sft/prep
OUT=${SFT_OUT:-/tmp/labuser/calvin_sft_recipe}
LOGS=$E/calvin_tree/sft/logs
HANG_SEC=${HANG_SEC:-3000}
MAX_RESTARTS=${MAX_RESTARTS:-8}
# flat + cond, seed 0, combined recipe
QUEUE=(flat24:0 parents_cond24:0)
NEW_LR=${NEW_LR:-3e-5}
TEACHER_EVERY=${TEACHER_EVERY:-2}
RUN_SUFFIX=${RUN_SUFFIX:-lr3e5_t2}
mkdir -p "$OUT" "$LOGS"
cd $R/calvin_hicora/tree

echo "[recipe] $(date -u +%FT%T) waiting until calvin_eval < $MAX_EVAL (gpu=$GPU slots=$SLOTS)" | tee -a $LOGS/recipe_ab.log
while :; do
  n=$(pgrep -c -f '[c]alvin_eval.py' || echo 0)
  [ "$n" -lt "$MAX_EVAL" ] && break
  sleep 60
done
echo "[recipe] $(date -u +%FT%T) start queue new_lr=$NEW_LR teacher_every=$TEACHER_EVERY" | tee -a $LOGS/recipe_ab.log

run_one() {
  local mode=$1 seed=$2
  local tag=${mode}_s${seed}_${RUN_SUFFIX}
  local log=$LOGS/${tag}.log prog=$OUT/$tag/progress.json
  local n=0
  while [ $n -le $MAX_RESTARTS ]; do
    if [ -f "$OUT/$tag/train.json" ]; then
      echo "[recipe] $tag done" | tee -a $LOGS/recipe_ab.log
      return 0
    fi
    echo "[recipe] $(date -u +%FT%T) start $tag (attempt $n)" | tee -a $LOGS/recipe_ab.log
    CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$R/third_party/actioncodec HF_HOME=/datasets/labuser/hf_cache \
      HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      $E/venv/bin/python -X faulthandler -u calvin_k21_train.py train --mode $mode --seed $seed \
      --micro 32 --eval-micro 32 --prep $PREP --out $OUT \
      --new-lr $NEW_LR --teacher-every $TEACHER_EVERY --run-name $tag >> $log 2>&1 &
    local pid=$!
    while kill -0 $pid 2>/dev/null; do
      sleep 60
      local now=$(date +%s) last=$(stat -c %Y $log)
      [ -f $prog ] && [ $(stat -c %Y $prog) -gt $last ] && last=$(stat -c %Y $prog)
      if [ $((now - last)) -gt $HANG_SEC ]; then
        echo "[recipe] $(date -u +%FT%T) $tag silent -> restart" | tee -a $LOGS/recipe_ab.log
        kill -USR1 $pid 2>/dev/null; sleep 20; kill -9 $pid 2>/dev/null
      fi
    done
    wait $pid; local rc=$?
    echo "[recipe] $(date -u +%FT%T) $tag exit $rc" | tee -a $LOGS/recipe_ab.log
    [ $rc -eq 0 ] && [ -f "$OUT/$tag/train.json" ] && return 0
    [ $rc -eq 3 ] && { echo "[recipe] $tag refused" | tee -a $LOGS/recipe_ab.log; return 3; }
    n=$((n + 1)); sleep 30
  done
}

active=()
for item in "${QUEUE[@]}"; do
  while :; do
    alive=()
    for p in "${active[@]:-}"; do kill -0 $p 2>/dev/null && alive+=($p); done
    active=("${alive[@]}")
    [ ${#active[@]} -lt $SLOTS ] && break
    sleep 60
  done
  run_one ${item%%:*} ${item##*:} &
  active+=($!)
  sleep 90
done
wait
echo "[recipe] $(date -u +%FT%T) queue finished" | tee -a $LOGS/recipe_ab.log
