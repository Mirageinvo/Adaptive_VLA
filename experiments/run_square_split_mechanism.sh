#!/usr/bin/env bash
set -euo pipefail
pilot=${1:?pilot directory}
confirm=${2:?confirm directory}
out=${3:?mechanism output}
code=${CODE_DIR:-experiments}
device=${DEVICE:-cuda:0}
py=data/robomimic/can_ph_v15/venv/bin/python
archive=$pilot/code/experiments/tree101_offline.json
dataset=data/robomimic/square_ph_v15/full_image.hdf5
export PYTHONPATH="$PWD/$code" HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=2
export MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID:-0}
mkdir -p "$out"
exec 9>"$out/.queue.lock"
flock -n 9
deadline=$((SECONDS+259200))
until [[ -s "$pilot/gate.json" && -s "$pilot/paired_pilot/paired.csv" ]]; do
    if (( SECONDS >= deadline )); then exit 1; fi
    sleep 60
done
measure() { "$py" -u "$code/robomimic_square_split_geometry.py" --archive "$archive" --dataset "$dataset" \
    --device "$device" --rollout-modes fixed_ratio_mean "$@"; }
completed() {
    [[ -s "$1" ]] && "$py" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["status"] != "completed")' "$1"
}
for mode in none adaptive; do
    if ! completed "$out/dev_$mode/fixed_ratio_mean.json"; then
        measure --run "$pilot/$mode" --reference "$pilot/$mode/dev4k/depth_24.json" \
            --count 32 --out "$out/dev_$mode"
    fi
done
if ! "$py" -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["adaptive_second_seed_eligible"])' "$pilot/gate.json"; then
    echo 'Adaptive failed the pilot gate. Saved the dev mechanism checks.'
    exit
fi
until [[ -s "$confirm/paired/paired.csv" ]]; do
    if (( SECONDS >= deadline )); then exit 1; fi
    sleep 60
done
for seed in 101 102; do
    for mode in none adaptive; do
        label=s${seed}_$mode
        model=$confirm/$label
        if [[ $seed == 101 ]]; then model=$pilot/$mode; fi
        if ! completed "$out/$label/fixed_ratio_mean.json"; then
            measure --run "$model" --reference "$confirm/$label.json" --count 256 --out "$out/$label"
        fi
    done
done
"$py" - "$confirm" "$out" <<'PY'
import numpy as np
import sys
from pathlib import Path
from robomimic_can_replay import sha256, write_json
from robomimic_measurements import episodes, policy_contract, signature, start_keys, summarize_diff
confirm,out=map(Path,sys.argv[1:]); by_seed={}; bank=None
for seed in (101,102):
    effects={}
    for mode in ('adaptive','none'):
        label=f's{seed}_{mode}'; path=confirm/f'{label}.json'
        plan,a=episodes(path); other,b=episodes(out/label/'fixed_ratio_mean.json')
        k=start_keys(a,True)
        if (len(k)!=256 or (bank is not None and bank!=k) or k!=start_keys(b,True)
                or signature(plan)!=signature(other) or policy_contract(plan)!=policy_contract(other)
                or any(plan[key]!=other[key] for key in ('checkpoint_sha256','train_sha256'))
                or other['geometry_report_sha256']!=sha256(out/label/'geometry_eval.json')
                or other['temporal_geometry']!='fixed_ratio_mean' or other['reference_report_sha256']!=sha256(path)):
            raise ValueError(f'{label}: incomparable starts or intervention')
        bank=k; effects[mode]=np.array([int(x['success'])-int(y['success']) for x,y in zip(a,b,strict=True)])
    by_seed[seed]=effects['adaptive']-effects['none']
draws=np.random.default_rng(42).integers(0,256,(20000,256))
write_json(out/'paired_mechanism.json',dict(by_seed={s:summarize_diff(d,draws) for s,d in by_seed.items()},
    two_seed_mean=summarize_diff(np.stack(list(by_seed.values())).mean(0),draws)))
PY
