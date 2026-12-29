#!/bin/bash
# SFT queue on one GPU: SLOTS runs at a time; each run restarts from resume.pt on a crash
# or when its log and progress.json stay unchanged for HANG_SEC (SIGUSR1 stack dump first).
# Usage: calvin_sft_supervisor.sh GPU SLOTS "mode:seed mode:seed ..."
set -u
GPU=$1; SLOTS=$2; QUEUE=($3)
E=/datasets/labuser/eval10k; R=$E/repo/Adaptive_VLA
PREP=$E/calvin_tree/sft/prep
OUT=${SFT_OUT:-/tmp/labuser/calvin_sft}
LOGS=$E/calvin_tree/sft/logs
HANG_SEC=${HANG_SEC:-3000}; MAX_RESTARTS=${MAX_RESTARTS:-8}
mkdir -p "$OUT" "$LOGS"
cd $R/calvin_hicora/tree

run_one() {
  local mode=$1 seed=$2 tag=$1_s$2 n=0
  local log=$LOGS/$tag.log prog=$OUT/$tag/progress.json
  while [ $n -le $MAX_RESTARTS ]; do
    if [ -f "$OUT/$tag/train.json" ]; then echo "[sup] $tag done" >> $LOGS/supervisor.log; return 0; fi
    echo "[sup] $(date -u +%FT%T) start $tag (attempt $n)" >> $LOGS/supervisor.log
    CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$R/third_party/actioncodec HF_HOME=/datasets/labuser/hf_cache \
      HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      $E/venv/bin/python -X faulthandler -u calvin_k21_train.py train --mode $mode --seed $seed \
      --micro 32 --eval-micro 32 --prep $PREP --out $OUT >> $log 2>&1 &
    local pid=$!
    while kill -0 $pid 2>/dev/null; do
      sleep 60
      local now=$(date +%s) last=$(stat -c %Y $log)
      [ -f $prog ] && [ $(stat -c %Y $prog) -gt $last ] && last=$(stat -c %Y $prog)
      if [ $((now - last)) -gt $HANG_SEC ]; then
        echo "[sup] $(date -u +%FT%T) $tag silent $((now - last)) s -> stack dump, restart" >> $LOGS/supervisor.log
        kill -USR1 $pid 2>/dev/null; sleep 20; kill -9 $pid 2>/dev/null
      fi
    done
    wait $pid; local rc=$?
    echo "[sup] $(date -u +%FT%T) $tag exit $rc" >> $LOGS/supervisor.log
    [ $rc -eq 0 ] && [ -f "$OUT/$tag/train.json" ] && return 0
    [ $rc -eq 3 ] && { echo "[sup] $tag refused (contract/data), not restarting" >> $LOGS/supervisor.log; return 3; }
    n=$((n + 1)); sleep 30
  done
}

active=()
for item in "${QUEUE[@]}"; do
  while :; do
    alive=()
    for p in "${active[@]}"; do kill -0 $p 2>/dev/null && alive+=($p); done
    active=("${alive[@]}")
    [ ${#active[@]} -lt $SLOTS ] && break
    sleep 60
  done
  run_one ${item%%:*} ${item##*:} &
  active+=($!)
  sleep 90
done
wait
echo "[sup] $(date -u +%FT%T) queue finished" >> $LOGS/supervisor.log
