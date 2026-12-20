#!/usr/bin/env bash
set -euo pipefail
root=data/robomimic/lift_ph_v15/lift_padded20_main
out=${1:?new output directory}
code=${CODE_DIR:-experiments}
parent=data/robomimic/lift_ph_v15/bar_ph5_s101.8cdbdX/lift_tail_20k/padded/checkpoints/step_020000
matched=$root/bar_matched_40500/checkpoints/step_040500
device=${DEVICE:-cuda:0}
py=data/robomimic/can_ph_v15/venv/bin/python
export PYTHONPATH="$PWD/$code" HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID:-0} OMP_NUM_THREADS=2
mkdir -p "$out"
exec 9>"$out/.queue.lock"
flock -n 9
call() { "$py" -u "$code/$1.py" "${@:2}"; }

if [[ ! -s $out/second/audit.json ]]; then
    call robomimic_lift_rgb_audit --parent "$parent/train.json" --archive "$root" --out "$out/first" --all
    call robomimic_lift_rgb_audit --parent "$parent/train.json" --archive "$root" --out "$out/second" \
        --all --reuse-process-bank "$out/first/frames.npz"
fi
"$py" - "$out/first/audit.json" "$out/second/audit.json" <<'PY'
import json, sys
from pathlib import Path
a, b = (json.loads(Path(p).read_text()) for p in sys.argv[1:])
keys = ("seed", "state_sha256", "proprio_sha256")
if len(a["episodes"]) != 256 or len(b["episodes"]) != 256:
    raise ValueError("The A/A check requires all 256 starts")
for x, y in zip(a["episodes"], b["episodes"]):
    if any(x[k] != y[k] for k in keys) or x["repeat_state_sha256"] != x["state_sha256"] or y["repeat_state_sha256"] != y["state_sha256"]:
        raise ValueError(f"Physical A/A mismatch at {x['seed']}")
    for row in (x, y):
        for camera in row["cameras"].values():
            for metric in ("reset", "rerender", "forward", "other_process"):
                if metric in camera and (camera[metric]["max_abs"] > 1 or camera[metric]["changed_pixels"] * camera["shape"][0] * camera["shape"][1] > 64.001):
                    raise ValueError(f"Excessive render drift at {x['seed']} in {metric}")
PY
export ROBOMIMIC_START_RGB_BANK="$out/first"
arms=(--arm "bar=$parent/train.json" --arm "bar_budget=$matched/train.json")
reports=(--arm "bar=$out/bar.json" --arm "bar_budget=$out/bar_budget.json")
parents=() depths=() exclusions=(--exclude "$parent/replay_dev32.json")
pairs=(--pair tree24:bar_budget --pair tree8:bar_budget --pair tree16:bar_budget --pair tree24:tree26)
for name in tree flat; do
    k26=$root/$name/checkpoints/step_016000
    arms+=(--arm "${name}26=$k26/train.json")
    reports+=(--arm "${name}26=$out/${name}26.json")
    parents+=(--parent "${name}26=bar")
    exclusions+=(--exclude "$k26/replay_dev32.json")
    for d in 8 16 24; do
        printf -v suffix '%02d' "$d"
        arms+=(--arm "$name$d=$root/$name/k34/train.json")
        reports+=(--arm "$name$d=$out/$name/depth_$suffix.json")
        depths+=(--exit-depth "$name$d=$d")
        parents+=(--parent "$name$d=${name}26")
    done
done
for d in 8 16 24; do pairs+=(--pair "tree$d:flat$d"); done
call robomimic_measurements freeze --seed-start 64000 --count 256 --check-existing --out "$out/plan.json" \
    "${arms[@]}" "${parents[@]}" "${depths[@]}" "${pairs[@]}" "${exclusions[@]}"
call robomimic_can_bar_eval --run "$parent" --seed-start 64000 --count 256 --device "$device" --out "$out/bar.json"
call robomimic_can_bar_eval --run "$matched" --seed-start 64000 --count 256 --device "$device" --out "$out/bar_budget.json"
for name in tree flat; do
    call robomimic_square_tree evaluate --run "$root/$name/checkpoints/step_016000" \
        --reference "$out/bar.json" --count 256 --device "$device" --out "$out/${name}26.json"
    call robomimic_square_tree_exits evaluate --run "$root/$name/k34" --reference "$out/${name}26.json" \
        --count 256 --device "$device" --out "$out/$name"
done
"$py" - "$out" <<'PY'
import sys
from pathlib import Path
from robomimic_measurements import episodes, signature, start_keys
out = Path(sys.argv[1])
p, rows = episodes(out / "bar.json")
for path in [out / "bar_budget.json", *out.glob("*26.json"), *out.glob("*/depth_*.json")]:
    other, found = episodes(path)
    if (signature(p) != signature(other) or start_keys(found, True) != start_keys(rows, True)
            or p["start_rgb_bank_sha256"] != other["start_rgb_bank_sha256"]):
        raise ValueError(f"{path}: archived inputs, fingerprints or execution differ")
PY
call robomimic_measurements analyze --plan "$out/plan.json" "${reports[@]}" --out "$out/paired"
