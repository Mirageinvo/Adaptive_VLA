#!/usr/bin/env bash
# Cluster entry points for the Can/PH replay and the separate BAR fitcheck.
set -euo pipefail

project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project"
stage="${1:-}"
case "$stage" in
  replay|fitcheck-v100|fitcheck-a100) shift ;;
  *) echo "Usage: bash experiments/run_robomimic_can.sh replay|fitcheck-v100|fitcheck-a100 [fitcheck options]" >&2
     exit 2 ;;
esac

base=data/robomimic/can_ph_v15
py="$base/venv/bin/python"
logs=logs/robomimic
mkdir -p "$logs"
exec 9>"$logs/.can.lock"
flock -n 9 || { echo "A Can replay or fitcheck is already running" >&2; exit 2; }

if [[ "$stage" == "replay" ]]; then
  if [[ "$#" -ne 0 ]]; then
    echo "Use the Python replay runner directly to choose custom replay paths or settings" >&2
    exit 2
  fi
  "${ROBOMIMIC_PYTHON:-python3}" experiments/robomimic_can_replay.py begin
  bash experiments/setup_robomimic_can.sh 2>&1 | tee "$logs/can_setup.log"
  MUJOCO_GL="${MUJOCO_GL:-egl}" "$py" -u experiments/robomimic_can_replay.py run 2>&1 | tee "$logs/can_replay.log"
else
  if [[ ! -x "$py" ]]; then
    echo "Run the Can replay chain first" >&2
    exit 2
  fi
  "$py" experiments/robomimic_can_replay.py verify 2>&1 | tee "$logs/bar_fitcheck.log"
  "$py" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else f"{sys.executable}: CUDA unavailable (torch {torch.__version__}, wheel CUDA {torch.version.cuda})")' \
    2>&1 | tee -a "$logs/bar_fitcheck.log"
  setup_args=()
  profile=v100
  if [[ "$stage" == "fitcheck-a100" ]]; then
    setup_args=(--flash)
    profile=a100
  fi
  bash experiments/setup_robomimic_bar.sh "${setup_args[@]}" 2>&1 | tee "$logs/bar_setup.log"
  "$py" -u experiments/robomimic_bar_fitcheck.py --dataset "can=$base/mini_image.hdf5" \
    --profile "$profile" "$@" 2>&1 | tee -a "$logs/bar_fitcheck.log"
fi
