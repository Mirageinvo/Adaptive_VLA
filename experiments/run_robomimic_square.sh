#!/usr/bin/env bash
# Run inside the A100 container with the Can environment and verified VLM already installed.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
if (( $# < 1 || $# > 2 )); then
  printf 'Usage: bash experiments/run_robomimic_square.sh OUTPUT_DIR [BAR_UPDATES]\n' >&2
  exit 2
fi
run=$1
bar_updates=${2:-300000}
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
vlm_reference=${SQUARE_VLM_REFERENCE:-"$can/bar_uniform_a100_300k.EF7wAq/preserved/step_008000/train.json"}
device=${SQUARE_DEVICE:-cuda:0}

export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
PYTHONPATH=experiments "$python" - "$device" "$fitcheck" "$vlm" "$vlm_reference" <<'PY'
import sys
from pathlib import Path

import torch
from robomimic_can_bar_train import verified_vlm

device = torch.device(sys.argv[1])
if device.type != "cuda" or not torch.cuda.is_available():
    raise SystemExit("Square training requires CUDA")
print("Square device", torch.cuda.get_device_name(device), flush=True)
verified_vlm(*(Path(value) for value in sys.argv[2:]))
print("Frozen VLM files match the Can reference", flush=True)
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

  if ! "$python" experiments/robomimic_can_replay.py verify --task square --report "$replay" --dataset "$square/mini_image.hdf5"; then
    "$python" -u experiments/robomimic_can_replay.py run --task square
  fi
  "$python" -u experiments/robomimic_can_replay.py convert --task square
) 8>"$square/.prepare.lock"

codec="$run/codec"
completed() {
  [[ -s "$1" ]] && "$python" -c 'import json, sys; sys.exit(json.load(open(sys.argv[1]))["status"] != "completed")' "$1"
}

if [[ -f "$codec/train.json" ]] && ! completed "$codec/train.json"; then
  archive=$(mktemp -d "$run/interrupted_codec.XXXXXX")
  mv -- "$codec" "$archive/"
  printf 'Preserved interrupted codec attempt in %s and restarting the codec\n' "$archive/codec"
fi
if [[ ! -f "$codec/train.json" ]]; then
  "$python" -u experiments/robomimic_can_codec_train.py --task square \
    --device "$device" --steps 20000 --eval-every 500 --replay-every 2000 --out "$codec"
fi
"$python" - "$codec/train.json" <<'PY'
import json
from pathlib import Path
import sys

report = json.loads(Path(sys.argv[1]).read_text())
if (report["status"] != "completed" or report["final_step"] != 20000
        or report.get("replay_every") != 2000 or report.get("selection_metric") != "dev_retained_successes_then_rmse_xyz_8"):
    raise SystemExit("The working codec must come from the 20k Square recipe. Use a fresh output directory for a different run.")
PY
if ! completed "$codec/replay_valid.json"; then
  "$python" -u experiments/robomimic_can_codec_eval.py --task square \
    --codec-run "$codec" --device "$device" --seed 101 --count 20 --out "$codec/replay_valid.json"
fi

parent=$("$python" - "$run" <<'PY'
import json
from pathlib import Path
import sys

run = Path(sys.argv[1])
candidates = []
for attempt in [run / "bar", *run.glob("bar_resume.*")]:
    for manifest in attempt.glob("checkpoints/step_*/train.json"):
        checkpoint = json.loads(manifest.read_text())
        if checkpoint["status"] == "completed" and checkpoint.get("task") == "square":
            candidates.append((checkpoint["best"]["step"], manifest.stat().st_mtime_ns, manifest.parent))
if candidates:
    print(max(candidates)[2])
PY
)
initial=0
resume=()
if [[ -n "$parent" ]]; then
  initial=$((10#${parent##*step_}))
  if (( initial > bar_updates )); then
    printf 'Latest BAR checkpoint is at %s, beyond the requested budget of %s\n' "$initial" "$bar_updates" >&2
    exit 2
  fi
  if ! completed "$parent/replay_dev32.json"; then
    "$python" -u experiments/robomimic_can_bar_eval.py --run "$parent" --device "$device" \
      --seed-start 54000 --count 32 --out "$parent/replay_dev32.json"
  fi
  if (( initial == bar_updates )); then
    printf 'BAR and SR completed at %s\n' "$parent"
    exit 0
  fi
  resume=(--init-from-run "$parent")
fi
bar_out="$run/bar"
if [[ -d "$bar_out" ]]; then
  bar_out=$(mktemp -d "$run/bar_resume.XXXXXX")
fi

# The BAR trainer checks the held-out codec replay before starting updates.
"$python" -u experiments/robomimic_can_bar_train.py --task square \
  --base-fitcheck "$fitcheck" --vlm-snapshot "$vlm" --vlm-reference "$vlm_reference" --codec-run "$codec" \
  --device "$device" --steps "$((bar_updates - initial))" --seed "$((101 + initial))" --accumulate 4 --val-windows 160 \
  --eval-every 2500 --checkpoint-every 20000 --checkpoint-sr-count 32 --sr-seed-start 54000 \
  "${resume[@]}" --out "$bar_out"
