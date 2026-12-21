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
if ! flock -n 9; then
    echo "Square mechanism queue already holds $out/.queue.lock" >&2
    exit 1
fi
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
        measure --arm "dev_$mode" --run "$pilot/$mode" --reference "$pilot/$mode/dev4k/depth_24.json" \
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
analyze() { "$py" -u "$code/robomimic_square_split_mechanism.py" --archive "$archive" \
    --confirm "$confirm" --out "$out" "$@"; }
analyze --verify-existing
for seed in 101 102; do
    for mode in none adaptive; do
        label=s${seed}_$mode
        model=$confirm/$label
        if [[ $seed == 101 ]]; then model=$pilot/$mode; fi
        if ! completed "$out/$label/fixed_ratio_mean.json"; then
            measure --arm "$label" --run "$model" --reference "$confirm/$label.json" --count 256 --out "$out/$label"
        fi
    done
done
analyze
