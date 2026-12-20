#!/usr/bin/env bash
set -euo pipefail
out=${1:?new output directory}
source=${2:?exact K-26 parent}
archive=${3:?geometry observation manifest}
code=${CODE_DIR:-experiments}
device=${DEVICE:-cuda:0}
py=data/robomimic/can_ph_v15/venv/bin/python
dataset=data/robomimic/square_ph_v15/full_image.hdf5
export PYTHONPATH="$PWD/$code" HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=2
export MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID:-0}
mkdir -p "$out"
exec 9>"$out/.queue.lock"
flock -n 9
call() { "$py" -u "$code/$1.py" "${@:2}"; }
reference=$source/replay_dev32.json
"$py" - "$source/train.json" "$reference" "$out/pilot_plan.json" <<'PY'
import json, sys
from pathlib import Path
from robomimic_can_replay import sha256, write_json
source, ref, plan = map(Path, sys.argv[1:])
d, r = (json.loads(p.read_text()) for p in (source, ref))
seeds = list(range(54000, 54032))
if (d["seed"] != 101 or d["step"] != 16000 or d["mode"] != "parents_attn24"
        or d.get("include_tail_windows", False) or d["window_counts"] != {"train":23745, "valid":2609}
        or r["plan"]["train_sha256"] != sha256(source) or r["plan"]["seeds"] != seeds):
    raise ValueError("Expected the original complete-window Square K-26 and dev32")
write_json(plan, dict(seed=101, source=sha256(source), reference=sha256(ref), seeds=seeds,
                      modes=["none", "asymmetry", "adaptive"], primary="adaptive-minus-none-L24-final",
                      minimum_dev_delta_successes=-2, max_near_boundaries=.1,
                      independent_candidate=list(range(68000, 68256))))
PY
fit() { call robomimic_square_tree_exits train --source "$source" --device "$device" --seed 101 \
    --accumulate 4 --split-margin .05 --split-std-min .02 --split-ramp 200 "$@"; }
rollout() { call robomimic_square_tree_exits evaluate --device "$device" --reference "$reference" "$@"; }
for mode in none asymmetry adaptive; do
    weight=.001
    if [[ $mode == none ]]; then weight=0; fi
    fit --out "$out/smoke/$mode" --warm-updates 1 --main-updates 2 --warm-audit 2 --val-windows 2 \
        --split-reg "$mode" --split-lambda "$weight" --split-log
    rollout --run "$out/smoke/$mode" --count 1 --out "$out/smoke/$mode/rollouts"
done
for mode in asymmetry adaptive; do
    fit --out "$out/calibration/$mode" --warm-updates 500 --main-updates 4000 --val-windows 32 \
        --split-reg "$mode" --split-lambda .001 --split-calibrate 32
done
"$py" - "$out" <<'PY'
import json,sys
from pathlib import Path
from robomimic_can_replay import sha256, write_json
out=Path(sys.argv[1]); chosen={"none":0.}
for mode in ("asymmetry","adaptive"):
    path=out/"calibration"/mode/"calibration.json"
    d=json.loads(path.read_text()); w=d["suggested_weight"]
    if not w or d["median_ratio"] <= 0:
        raise ValueError(f"{mode}: no usable gradient signal on the calibration batches")
    chosen[mode]=dict(weight=w, calibrated_ratio=w*d["median_ratio"], sha256=sha256(path))
write_json(out/"coefficients.json",chosen)
PY
for mode in none asymmetry adaptive; do
    weight=$("$py" -c 'import json,sys; v=json.load(open(sys.argv[1]))[sys.argv[2]]; print(v if isinstance(v,float) else v["weight"])' "$out/coefficients.json" "$mode")
    fit --out "$out/$mode" --warm-updates 500 --main-updates 4000 --checkpoint-steps 2000 \
        --warm-audit 80 --val-windows 32 --split-reg "$mode" --split-lambda "$weight" --split-log
    rollout --run "$out/$mode/checkpoints/step_002500" --count 32 --depths 24 --out "$out/$mode/dev2k"
    rollout --run "$out/$mode" --count 32 --out "$out/$mode/dev4k"
    call robomimic_square_split_geometry --run "$out/$mode" --archive "$archive" --dataset "$dataset" \
        --device "$device" --out "$out/$mode"
done
"$py" - "$out" <<'PY'
import json,sys
from pathlib import Path
from robomimic_can_replay import write_json
from robomimic_measurements import episodes, signature, start_keys
out=Path(sys.argv[1]); modes=("none","asymmetry","adaptive")
tr=[json.loads((out/m/"train.json").read_text()) for m in modes]
pins={(d["batch_schedule_sha256"],d["warmup_parity"]["head_weights_sha256"]) for d in tr}
if len(pins)!=1:
    raise ValueError("The calibration arms used different warmup weights or batches")
p, rows=episodes(out/"none/dev4k/depth_24.json")
ref=start_keys(rows,True); successes={}
for m in modes:
    for run, depths in (("dev2k",(24,)),("dev4k",(8,16,24))):
        for depth in depths:
            protocol, found=episodes(out/m/run/f"depth_{depth:02d}.json")
            if signature(p)!=signature(protocol) or ref!=start_keys(found,True) or protocol["exit_depth"]!=depth:
                raise ValueError(f"{m}/{run}/L{depth} did not reproduce dev32")
            successes[f"{m}/{run}/L{depth}"]=sum(e["success"] for e in found)
geometry={m:json.loads((out/m/"geometry_eval.json").read_text()) for m in modes}
spread={m:[sum(x["std"])/len(x["std"]) for x in g["valid"]] for m,g in geometry.items()}
eligible=(successes["adaptive/dev4k/L24"]>=successes["none/dev4k/L24"]-2
          and any(a>b for a,b in zip(spread["adaptive"],spread["none"]))
          and geometry["adaptive"]["valid_saturation"]<=.1)
write_json(out/"gate.json",dict(adaptive_second_seed_eligible=eligible,valid_spread=spread,successes=successes))
PY
arms=()
for mode in none asymmetry adaptive; do arms+=(--arm "$mode=$out/$mode/dev4k/depth_24.json"); done
call robomimic_measurements analyze "${arms[@]}" --pair adaptive:none --pair asymmetry:none \
    --pair adaptive:asymmetry --out "$out/paired_pilot"
