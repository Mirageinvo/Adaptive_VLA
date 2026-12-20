#!/usr/bin/env bash
set -euo pipefail
pilot=${1:?pilot directory}
out=${2:?fresh confirmation directory}
src=${3:?seed 102 K-26}
code=${CODE_DIR:-experiments}
device=${DEVICE:-cuda:0}
py=data/robomimic/can_ph_v15/venv/bin/python
export PYTHONPATH="$PWD/$code" HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=2
export MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID:-0}
base=data/robomimic/square_ph_v15
mkdir -p "$out"
exec 9>"$out/.queue.lock"
flock -n 9
call() { "$py" -u "$code/$1.py" "${@:2}"; }
wait_seconds=${SQUARE_PILOT_WAIT_SECONDS:-259200}
[[ $wait_seconds =~ ^(0|[1-9][0-9]*)$ ]] || { echo 'Invalid SQUARE_PILOT_WAIT_SECONDS' >&2; exit 2; }
deadline=$((SECONDS + wait_seconds))
while [[ ! -s "$pilot/gate.json" || ! -s "$pilot/paired_pilot/paired.csv" ]]; do
    if (( SECONDS >= deadline )); then
        echo 'The Square pilot gate or paired results are still missing' >&2
        exit 1
    fi
    sleep 60
done
"$py" - "$pilot/gate.json" "$src/train.json" "$pilot/none/train.json" <<'PY'
import json, sys
from pathlib import Path
g, source, baseline=(json.loads(Path(p).read_text()) for p in sys.argv[1:])
if not g["adaptive_second_seed_eligible"]:
    print("Adaptive did not meet the preregistered dev32 gate")
    raise SystemExit(10)
p=Path(baseline["source"])/"train.json"
first=json.loads(p.read_text())
assert source["step"] == 16000 and source["seed"] == 102
assert all(first[k] == source[k] for k in ("base_weights_sha256", "dataset_sha256", "window_counts", "mode"))
PY
"$py" - "$pilot" "$out" "$base" <<'PY'
import json, sys
from pathlib import Path
from robomimic_can_replay import write_json
from robomimic_square_split_confirm import freeze_bank

pilot, out, base = map(Path, sys.argv[1:])
reports = {
    "fresh32": (base / "square_bar12k_checks.sRdJpz/replay_fresh32.json", 54100, 32),
    "fresh64": (base / "tree_flat_fresh64.4JCMjc/fullbar.json", 54200, 64),
    "fresh256": (base / "fresh256_v100.47mNKN/fullbar.json", 55000, 256),
    "dev96": (base / "bc_parent24k_dev96.ak3XPL/bc_dev96.json", 54000, 96),
    "confirm256": (base / "square_confirm_two_seeds_60000/bar16.json", 60000, 256),
    "tail_confirm256": (base / "square_tail_compare_36k_s303/confirm256_s60000/complete.json", 60000, 256),
}
for mode in ("none", "asymmetry", "adaptive"):
    reports[f"pilot_{mode}"] = (pilot / mode / "dev4k/depth_24.json", 54000, 32)
frozen = freeze_bank(list(range(68000, 68256)), reports)
path = out / "bank.json"
if path.exists() and json.loads(path.read_text()) != frozen:
    raise ValueError(f"{path}: historical exclusion reports changed")
if not path.exists():
    write_json(path, frozen)
PY
for mode in none adaptive; do
    weight=$("$py" -c 'import json,sys; v=json.load(open(sys.argv[1]))[sys.argv[2]]; print(v if isinstance(v,float) else v["weight"])' "$pilot/coefficients.json" "$mode")
    call robomimic_square_tree_exits train --source "$src" --out "$out/s102_$mode" --device "$device" --seed 102 \
        --warm-updates 500 --main-updates 4000 --accumulate 4 --warm-audit 80 --val-windows 32 \
        --split-reg "$mode" --split-lambda "$weight" --split-log
done
"$py" - "$pilot" "$out" <<'PY'
import json,sys
from pathlib import Path
from robomimic_can_replay import write_json
from robomimic_measurements import freeze_arm
pilot,out=map(Path,sys.argv[1:])
arms={f"s{seed}_{m}":freeze_arm((pilot/m if seed==101 else out/f"s102_{m}")/"train.json",24)
      for seed in (101,102) for m in ("none","adaptive")}
frozen = json.loads((out / "bank.json").read_text())
plan = dict(frozen, arms=arms,bootstrap_seed=42,bootstrap_draws=20000,
            primary_pair=["s101_adaptive:s101_none","s102_adaptive:s102_none"],block_size=32)
path = out / "plan.json"
if path.exists() and json.loads(path.read_text()) != plan:
    raise ValueError(f"{path}: frozen policies or banks changed")
if not path.exists():
    write_json(path, plan)
PY
for seed in 101 102; do
    run=$pilot/none
    if [[ $seed == 102 ]]; then run=$out/s102_none; fi
    for repeat in a b; do
        call robomimic_square_split_confirm --run "$run" --device "$device" --count 16 --seed-start 54000 \
            --record-plans --out "$out/aa_${seed}_$repeat.json"
    done
done
"$py" - "$out" <<'PY'
import sys
from pathlib import Path
from robomimic_measurements import episodes, start_keys
from robomimic_can_replay import write_json
import json
out=Path(sys.argv[1]); results={}
for seed in (101,102):
    a,b=(out/f"aa_{seed}_{x}.json" for x in "ab")
    _,rows=episodes(a); _,other=episodes(b)
    ap,bp=(json.loads(f.with_suffix(".plans.json").read_text())["plans"] for f in (a,b))
    if start_keys(rows,True)!=start_keys(other,True) or any(x[0]!=y[0] for x,y in zip(ap,bp,strict=True)):
        raise ValueError(f"Seed {seed}: A/A input or first plan differs")
    results[seed]=[dict(seed=x["seed"], first_difference=next((i for i,(u,v) in enumerate(zip(p,q),1) if u!=v),None),
                        plan_counts=[len(p),len(q)], same_outcome=x["success"]==y["success"])
                   for x,y,p,q in zip(rows,other,ap,bp,strict=True)]
write_json(out/"aa.json",results)
PY
arms=(s101_none s101_adaptive s102_none s102_adaptive)
for ((block=0; block<8; block++)); do
    for ((i=0; i<4; i++)); do
        name=${arms[$(((i+block)%4))]}
        run=$out/$name
        if [[ $name == s101_* ]]; then run=$pilot/${name#s101_}; fi
        call robomimic_square_split_confirm --freeze "$out/plan.json" --run "$run" --device "$device" \
            --seed-start "$((68000+32*block))" --count 32 --out "$out/blocks/$name/block_$block.json"
    done
done
"$py" - "$out" <<'PY'
import json,sys
from pathlib import Path
from robomimic_square_split_confirm import merge
out=Path(sys.argv[1]); plan=json.loads((out/"plan.json").read_text()); starts=None
for label,entry in plan["arms"].items():
    rows=merge([out/"blocks"/label/f"block_{i}.json" for i in range(8)],out/f"{label}.json",entry,plan)
    if starts is not None and rows!=starts:
        raise ValueError("Policies did not see identical start observations")
    starts=rows
PY
call robomimic_measurements analyze --arm "s101_none=$out/s101_none.json" --arm "s101_adaptive=$out/s101_adaptive.json" \
    --arm "s102_none=$out/s102_none.json" --arm "s102_adaptive=$out/s102_adaptive.json" \
    --pair s101_adaptive:s101_none --pair s102_adaptive:s102_none \
    --named-seed-average 'Adaptive vs baseline=s101_adaptive:s101_none,s102_adaptive:s102_none' --out "$out/paired"
