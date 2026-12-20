#!/usr/bin/env bash
set -euo pipefail
base=data/robomimic/can_ph_v15
out=$base/can_bar28_tail_compare_32k
parent=$out/padded/checkpoints/step_032000
first=$out/padded_matched_52500
run=$out/padded_tree_seed102
bank=$out/fresh256_s57000/padded.json
device=${DEVICE:-cuda:0}
py=$base/venv/bin/python
export PYTHONPATH="$PWD/experiments" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID:-0} OMP_NUM_THREADS=4
export LD_LIBRARY_PATH="$PWD/$base/glib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$run"
exec 9>"$run/.run.lock"
flock -n 9
call() { "$py" -u "experiments/$1.py" "${@:2}"; }
tree=$run/tree/checkpoints/step_016000
k34=$run/k34
old_tree=$first/tree/checkpoints/step_016000
"$py" - "$parent/train.json" "$old_tree/train.json" "$bank" <<'PY'
import json, sys
from pathlib import Path
from robomimic_can_replay import sha256
parent, old, bank = map(Path, sys.argv[1:])
p, t, b = (json.loads(f.read_text()) for f in (parent, old, bank))
if (p['task'] != 'can' or p['best']['step'] != 32000 or not p['include_tail_windows']
        or p['window_counts'] != {'train': 20883, 'valid': 1944}
        or t['seed'] != 101 or t['step'] != 16000 or t['base_train_sha256'] != sha256(parent)
        or t['base_weights_sha256'] != p['best']['weights_sha256']
        or b['status'] != 'completed' or b['plan']['seeds'] != list(range(57000, 57256))
        or b['plan']['train_sha256'] != sha256(parent)):
    raise ValueError('Can recipe or 256-start bank differs from seed 101')
PY
call robomimic_square_tree train --base-run "$parent" --reference "$parent/replay_dev32.json" \
  --mode parents_attn24 --seed 102 --steps 16000 --checkpoint-every 4000 --device "$device" --out "$run/tree"
call robomimic_square_tree_exits train --source "$tree" --seed 102 --warm-updates 500 \
  --main-updates 4000 --device "$device" --out "$k34"
call robomimic_measurements freeze --seed-start 57000 --count 256 --out "$run/plan.json" \
  --arm "bar32=$parent/train.json" --arm "bar525=$first/bar/checkpoints/step_052500/train.json" \
  --arm "k26=$tree/train.json" --arm "tree8=$k34/train.json" \
  --arm "tree16=$k34/train.json" --arm "tree24=$k34/train.json" \
  --exit-depth tree8=8 --exit-depth tree16=16 --exit-depth tree24=24 \
  --parent k26=bar32 --parent tree8=k26 --parent tree16=k26 --parent tree24=k26 \
  --pair tree24:bar525 --pair tree24:tree16 --pair tree8:k26 --pair tree16:k26 --pair tree24:k26 \
  --pair tree8:bar32 --pair tree16:bar32 --pair tree24:bar32
call robomimic_square_tree evaluate --run "$tree" --reference "$bank" \
  --count 256 --device "$device" --out "$run/k26_fresh256.json"
call robomimic_square_tree_exits evaluate --run "$k34" --reference "$run/k26_fresh256.json" \
  --count 256 --device "$device" --out "$run/k34_fresh256"
call robomimic_measurements analyze --plan "$run/plan.json" --arm "bar32=$bank" \
  --arm "bar525=$first/bar_fresh256.json" --arm "k26=$run/k26_fresh256.json" \
  --arm "tree8=$run/k34_fresh256/depth_08.json" --arm "tree16=$run/k34_fresh256/depth_16.json" \
  --arm "tree24=$run/k34_fresh256/depth_24.json" --out "$run/paired"
