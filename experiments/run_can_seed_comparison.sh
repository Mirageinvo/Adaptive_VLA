#!/usr/bin/env bash
set -euo pipefail
base=data/robomimic/can_ph_v15
r=$base/can_bar28_tail_compare_32k
first=$r/padded_matched_52500
second=$r/padded_tree_seed102
py=$base/venv/bin/python
code=${CODE_DIR:-experiments}
export PYTHONPATH="$PWD/$code"
"$py" - "$r" "$first" "$second" <<'PY'
import sys
from pathlib import Path
from robomimic_measurements import episodes, signature, start_keys
r,a,b=map(Path,sys.argv[1:])
plan, rows=episodes(r/"fresh256_s57000/padded.json")
for fp in [a/"bar_fresh256.json", *[p/"k26_fresh256.json" for p in (a,b)],
           *[p/"k34_fresh256"/f"depth_{d:02}.json" for p in (a,b) for d in (8,16,24)]]:
    report, found=episodes(fp)
    if signature(report)!=signature(plan) or start_keys(found,True)!=start_keys(rows,True):
        raise ValueError(f"{fp}: start or rollout protocol differs")
PY
arms=(--arm "bar32=$r/fresh256_s57000/padded.json" --arm "bar525=$first/bar_fresh256.json")
pairs=() averages=()
for seed in 101 102; do
    run=$first
    if [[ $seed == 102 ]]; then run=$second; fi
    arms+=(--arm "s${seed}_k26=$run/k26_fresh256.json")
    pairs+=(--pair "s${seed}_24:s${seed}_16")
    for d in 8 16 24; do
        printf -v padded '%02d' "$d"
        arm=s${seed}_$d
        arms+=(--arm "$arm=$run/k34_fresh256/depth_$padded.json")
        pairs+=(--pair "$arm:bar525" --pair "$arm:bar32" --pair "$arm:s${seed}_k26")
        if [[ $seed == 102 ]]; then pairs+=(--pair "s102_$d:s101_$d"); fi
    done
done
for d in 8 16 24; do averages+=(--named-seed-average "L$d vs BAR 52.5k=s101_$d:bar525,s102_$d:bar525"); done
"$py" -u "$code/robomimic_measurements.py" analyze "${arms[@]}" "${pairs[@]}" "${averages[@]}" --out "$r/paired_seed101_seed102"
