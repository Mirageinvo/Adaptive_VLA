#!/usr/bin/env bash
# Supervises CALVIN evaluation shards on one GPU until every chain of each shard is logged.
# A shard that exits is restarted (completed chains are skipped); a shard with no new chain for
# HANG_SECONDS gets SIGUSR1 (stack dump into its log) and is restarted.
#
# Usage: calvin_run_shards.sh GPU OUT_DIR "START:END START:END ..." -- calvin_eval.py args (no --start/--end/--out)
# Environment: PY (python), TREE (calvin_hicora/tree), HANG_SECONDS (default 1800), MAX_RESTARTS (default 8).
set -uo pipefail
GPU=$1; OUT=$2; RANGES=$3; shift 3; [ "$1" = "--" ] && shift
HANG=${HANG_SECONDS:-1800}; MAX_RESTARTS=${MAX_RESTARTS:-8}
mkdir -p "$OUT/logs"
log() { echo "$(date -u '+%F %T') $*" >> "$OUT/logs/supervisor_gpu$GPU.log"; }

run_shard() {  # start end
  local s=$1 e=$2 n file pid restarts=0 age
  shift 2
  file=$OUT/chains_$(printf %04d "$s")_$(printf %04d "$e").jsonl
  while true; do
    n=$(cat "$file" 2>/dev/null | wc -l)
    [ "$n" -ge $((e - s)) ] && { log "shard $s:$e complete ($n chains)"; return 0; }
    [ "$restarts" -gt "$MAX_RESTARTS" ] && { log "shard $s:$e gave up after $restarts restarts"; return 1; }
    log "shard $s:$e start (attempt $restarts, $n done)"
    CUDA_VISIBLE_DEVICES=$GPU "$PY" -u "$TREE/calvin_eval.py" "$@" --start "$s" --end "$e" --out "$OUT" \
      >> "$OUT/logs/shard_$(printf %04d "$s").log" 2>&1 &
    pid=$!
    while kill -0 "$pid" 2> /dev/null; do
      sleep 60
      age=$(( $(date +%s) - $(stat -c %Y "$file" 2>/dev/null || stat -c %Y "$OUT/manifest.json") ))
      up=$(ps -o etimes= -p "$pid" | tr -d ' ')
      [ -n "$up" ] && [ "$up" -lt "$age" ] && age=$up
      if [ "$age" -gt "$HANG" ]; then
        log "shard $s:$e no new chain for ${age}s: stack dump and restart"
        kill -USR1 "$pid"; sleep 5; kill "$pid"; sleep 10; kill -9 "$pid" 2> /dev/null
      fi
    done
    restarts=$((restarts + 1))
  done
}

for r in $RANGES; do
  run_shard "${r%:*}" "${r#*:}" "$@" &
  sleep 20   # stagger model loading
done
wait
log "all shards on GPU $GPU finished"
