#!/usr/bin/env bash
set -euo pipefail

root=data/robomimic/lift_ph_v15/lift_padded20_main
export BAR_CHECKPOINT=data/robomimic/lift_ph_v15/bar_ph5_s101.8cdbdX/lift_tail_20k/padded/checkpoints/step_020000
export CODEC_RUN=data/robomimic/lift_ph_v15/ph5_s101_headless.Wgd0kz/codec_8000
export DEVICE=${DEVICE:-cuda:1} MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID:-1}
export PYTHONPATH="$PWD/experiments${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=2

py=data/robomimic/can_ph_v15/venv/bin/python
out=$root/confirm_flat_256
ref=$root/confirm_tree_256
k26=$root/flat/checkpoints/step_016000
k34=$root/flat/k34
matched=$root/bar_matched_40500/checkpoints/step_040500
mkdir -p "$out"
exec 9>"$out/.queue.lock"
flock -n 9

completed() {
  [[ -s $1 ]] && "$py" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["status"]!="completed")' "$1"
}
run() { "$py" -u "experiments/$1.py" "${@:2}"; }

"$py" - "$BAR_CHECKPOINT/train.json" "$root/tree/checkpoints/step_016000/train.json" <<'PY'
import json
import sys
from pathlib import Path
from robomimic_can_replay import sha256

parent_path, tree_path = map(Path, sys.argv[1:])
parent, tree = (json.loads(p.read_text()) for p in (parent_path, tree_path))
if (parent["best"]["step"] != 20000 or not parent["include_tail_windows"]
        or tree["task"] != "lift" or tree["seed"] != 101 or tree["step"] != 16000
        or tree["base_train_sha256"] != sha256(parent_path)
        or tree["base_weights_sha256"] != parent["best"]["weights_sha256"]
        or tree["window_counts"] != parent["window_counts"] or not tree["include_tail_windows"]):
    raise ValueError("The Lift Flat parent differs from the admitted padded Tree parent")
PY

if ! completed "$k26/train.json"; then
  bash experiments/run_robomimic_ph.sh lift heads "$root" flat
fi
if ! completed "$root/flat/dev32/summary.json"; then
  bash experiments/run_robomimic_ph.sh lift exits "$root" flat
fi

deadline=$((SECONDS + 172800))
echo "Waiting for the Lift Tree confirmation reference on the 64000–64255 bank."
until [[ -s $ref/plan.json ]] && completed "$ref/bar.json"; do
  if (( SECONDS >= deadline )); then echo "Lift Tree confirmation bank still unavailable" >&2; exit 1; fi
  sleep 60
done
"$py" - "$ref/plan.json" "$ref/bar.json" "$BAR_CHECKPOINT/train.json" <<'PY'
import json
import sys
from pathlib import Path
from robomimic_can_replay import sha256

plan, ref, parent = map(Path, sys.argv[1:])
frozen, report = (json.loads(p.read_text()) for p in (plan, ref))
if (frozen["seeds"] != list(range(64000, 64256))
        or report["plan"]["seeds"] != frozen["seeds"] or len(report["episodes"]) != 256
        or report["plan"]["train_sha256"] != sha256(parent)):
    raise ValueError("This is not the frozen Lift Tree bank and exact padded BAR parent")
PY
if ! completed "$out/k26.json"; then
  run robomimic_square_tree evaluate --run "$k26" --reference "$ref/bar.json" \
    --count 256 --device "$DEVICE" --out "$out/k26.json"
fi
if ! completed "$out/flat/summary.json"; then
  run robomimic_square_tree_exits evaluate --run "$k34" --reference "$out/k26.json" \
    --depths 8 16 24 --count 256 --device "$DEVICE" --out "$out/flat"
fi

until completed "$ref/tree/summary.json" && completed "$ref/bar_budget.json"; do
  if (( SECONDS >= deadline )); then echo "Lift Tree or matched BAR confirmation incomplete" >&2; exit 1; fi
  sleep 60
done
"$py" - "$ref" "$out" <<'PY'
import sys
from pathlib import Path
from robomimic_measurements import episodes, signature, start_keys

ref, out = map(Path, sys.argv[1:])
plan, rows = episodes(ref / "bar.json")
paths = [ref / "bar_budget.json", ref / "k26.json", out / "k26.json"]
paths += [root / label / f"depth_{depth:02d}.json"
          for root, label in ((ref, "tree"), (out, "flat")) for depth in (8, 16, 24)]
for path in paths:
    other, found = episodes(path)
    if signature(other) != signature(plan) or start_keys(found, True) != start_keys(rows, True):
        raise ValueError(f"{path}: simulator settings or physical and sensor starts do not match")
PY
if [[ ! -s $out/paired/paired.csv ]]; then
  run robomimic_measurements analyze --arm "bar=$ref/bar.json" --arm "bar_budget=$ref/bar_budget.json" \
    --arm "tree_k26=$ref/k26.json" --arm "flat_k26=$out/k26.json" \
    --arm "tree8=$ref/tree/depth_08.json" --arm "tree16=$ref/tree/depth_16.json" --arm "tree24=$ref/tree/depth_24.json" \
    --arm "flat8=$out/flat/depth_08.json" --arm "flat16=$out/flat/depth_16.json" --arm "flat24=$out/flat/depth_24.json" \
    --train "bar=$BAR_CHECKPOINT/train.json" --train "bar_budget=$matched/train.json" \
    --pair tree8:flat8 --pair tree16:flat16 --pair tree24:flat24 --pair tree_k26:flat_k26 \
    --pair flat24:bar_budget --pair tree24:bar_budget --out "$out/paired"
fi
