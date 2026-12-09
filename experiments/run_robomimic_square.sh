#!/usr/bin/env bash
# Run inside the A100 container with the Can environment and verified VLM already installed.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
if (( $# < 1 || $# > 2 )); then
  printf 'Usage: bash experiments/run_robomimic_square.sh OUTPUT_DIR [BAR_UPDATES]\n' >&2
  exit 2
fi
run=$1
bar_updates=${2:-20000}
if [[ ! "$bar_updates" =~ ^[1-9][0-9]*$ ]]; then
  printf 'BAR_UPDATES must be a positive integer\n' >&2
  exit 2
fi

can=data/robomimic/can_ph_v15
square=data/robomimic/square_ph_v15
reports=reports/robomimic/square_ph_v15
source="$square/source/demo_v15.hdf5"
fitcheck=reports/robomimic/can_ph_v15/bar_fitcheck/fitcheck.json
replay="$reports/replay.json"
python="$can/venv/bin/python"
vlm=${SQUARE_VLM_SNAPSHOT:-"$can/a100_vlm"}
device=${SQUARE_DEVICE:-cuda:0}

export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
test -s "$fitcheck"
test -s "$vlm/config.json"
"$python" - "$device" <<'PY'
import sys

import torch

device = torch.device(sys.argv[1])
if device.type != "cuda" or not torch.cuda.is_available():
    raise SystemExit("Square training requires CUDA")
print("Square device", torch.cuda.get_device_name(device), flush=True)
PY

source_sha=$(PYTHONPATH=experiments "$python" -c 'from robomimic_can_replay import SQUARE_SHA256; print(SQUARE_SHA256)')
mkdir -p "$square/source" "$reports" "$run"
exec 9>"$run/.pipeline.lock"
flock -n 9
(
  flock -n 8
  if [[ ! -f "$source" ]]; then
    curl --fail --location --retry 3 --connect-timeout 15 --output "$source.part" \
      https://huggingface.co/datasets/robomimic/robomimic_datasets/resolve/20c1f55f5feaa08a939c82f4f1f0fbac7a1a8ba4/v1.5/square/ph/demo_v15.hdf5
    printf '%s  %s\n' "$source_sha" "$source.part" | sha256sum --check
    mv "$source.part" "$source"
  fi
  printf '%s  %s\n' "$source_sha" "$source" | sha256sum --check

  if ! "$python" experiments/robomimic_can_replay.py verify --report "$replay" --dataset "$square/mini_image.hdf5"; then
    "$python" -u experiments/robomimic_can_replay.py run --task square
  fi
  "$python" -u experiments/robomimic_can_replay.py convert --task square
) 8>"$square/.prepare.lock"

codec="$run/codec"
if [[ ! -f "$codec/train.json" ]]; then
  "$python" -u experiments/robomimic_can_codec_train.py --task square \
    --device "$device" --steps 6000 --eval-every 500 --out "$codec"
fi
if ! "$python" -c 'import json, sys; sys.exit(json.load(open(sys.argv[1]))["status"] != "completed")' \
     "$codec/replay_valid.json" 2>/dev/null; then
  "$python" -u experiments/robomimic_can_codec_eval.py --task square \
    --codec-run "$codec" --device cpu --count 20 --out "$codec/replay_valid.json"
fi

# The BAR trainer checks the held-out codec replay before starting updates.
"$python" -u experiments/robomimic_can_bar_train.py --task square \
  --base-fitcheck "$fitcheck" --vlm-snapshot "$vlm" --codec-run "$codec" \
  --device "$device" --steps "$bar_updates" --accumulate 4 --val-windows 160 \
  --eval-every 2500 --checkpoint-every 5000 --checkpoint-sr-count 32 --sr-seed-start 54000 \
  --out "$run/bar"
