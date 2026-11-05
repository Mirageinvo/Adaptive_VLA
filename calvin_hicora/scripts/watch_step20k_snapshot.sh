#!/usr/bin/env bash
# Step-matched weight fixation contract: pin the native Lightning checkpoint written by
# RollingDiskCheckpoint at global_step == TARGET (default 20000) for each seed as
#   checkpoints/vla/production_sX/step_20k.ckpt
# without touching the live trains (hardlink of latest/last.ckpt; rotation later only
# drops the `latest` name, the inode survives). Never uses best/last.ckpt.
#
# Runs on CPU in tmux; polls latest/last.ckpt, reads global_step via mmap (cheap),
# pins on exact match, sha256-logs, and exits when every seed is pinned.
set -uo pipefail
ROOT="${ROOT:-/datasets/labuser}"
CK="${CK:-${ROOT}/checkpoints/vla}"
PY="${PY:-${ROOT}/venvs/vla/bin/python}"
TARGET="${TARGET:-20000}"
NAME="${NAME:-step_20k.ckpt}"
SEEDS="${SEEDS:-s0 s1}"
POLL="${POLL:-120}"
LOG="${LOG:-${ROOT}/logs/watch_step20k_$(date +%Y%m%d_%H%M%S).log}"
mkdir -p "$(dirname "$LOG")"
log() { echo "[$(date -Is)] $*" | tee -a "$LOG"; }

read_step() {  # prints global_step of a Lightning ckpt or -1
  "$PY" - "$1" <<'PY' 2>/dev/null || echo -1
import sys, torch
b = torch.load(sys.argv[1], map_location="cpu", mmap=True, weights_only=False)
print(int(b.get("global_step", -1)))
PY
}

log "watch start target=${TARGET} seeds=[${SEEDS}] poll=${POLL}s"
declare -A LAST_MTIME LAST_STEP
while :; do
  pending=0
  for s in $SEEDS; do
    dst="${CK}/production_${s}/${NAME}"
    [ -f "$dst" ] && continue
    pending=1
    src="${CK}/production_${s}/latest/last.ckpt"
    [ -f "$src" ] || { log "$s: no latest yet"; continue; }
    mt=$(stat -c %Y "$src")
    if [ "${LAST_MTIME[$s]:-}" != "$mt" ]; then
      # new rotation: wait until the file is stable (staging rename is atomic, but be safe)
      sleep 30
      [ "$(stat -c %Y "$src")" = "$mt" ] || continue
      step=$(read_step "$src"); LAST_MTIME[$s]=$mt; LAST_STEP[$s]=$step
      log "$s: latest global_step=${step} mtime=$(date -d @"$mt" +%H:%M)"
    else
      step=${LAST_STEP[$s]:--1}
    fi
    if [ "$step" = "$TARGET" ]; then
      ln -f "$src" "$dst" && log "$s: PINNED $dst (hardlink, inode $(stat -c %i "$dst"))"
      sha=$(sha256sum "$dst" | cut -d' ' -f1); sz=$(stat -c %s "$dst")
      log "$s: sha256=${sha} size=${sz}"
      printf '{"seed":"%s","global_step":%s,"path":"%s","sha256":"%s","size":%s,"pinned_at":"%s"}\n' \
        "$s" "$TARGET" "$dst" "$sha" "$sz" "$(date -Is)" > "${dst}.json"
    elif [ "$step" -gt "$TARGET" ] 2>/dev/null; then
      log "$s: MISSED — latest already at ${step} > ${TARGET} and no ${NAME}; manual action needed"
    fi
  done
  [ "$pending" = 0 ] && { log "all seeds pinned; exit"; df -h "$ROOT" | tail -1 | tee -a "$LOG"; exit 0; }
  sleep "$POLL"
done
