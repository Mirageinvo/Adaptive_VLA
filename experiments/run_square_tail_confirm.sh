#!/usr/bin/env bash
set -euo pipefail

sq=data/robomimic/square_ph_v15
root=$sq/square_tail_compare_36k_s303
archive=$sq/square_confirm_two_seeds_60000
out=$root/confirm256_s60000
py=data/robomimic/can_ph_v15/venv/bin/python
export PYTHONPATH="$PWD/experiments${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=2

mkdir -p "$out"
exec 9>"$out/.queue.lock"
flock -n 9
complete=$root/complete/checkpoints/step_036000
padded=$root/padded/checkpoints/step_036000
"$py" experiments/robomimic_measurements.py freeze --seed-start 60000 --count 256 \
  --exclude "$complete/replay_dev32.json" --exclude "$padded/replay_dev32.json" \
  --arm "complete=$complete/train.json" --arm "padded=$padded/train.json" \
  --pair padded:complete --out "$out/plan.json" --check-existing

"$py" - "$archive/plan.json" "$out/plan.json" "$complete/train.json" "$padded/train.json" <<'PY'
import json
import sys
from pathlib import Path

archive, plan, complete, padded = (json.loads(Path(p).read_text()) for p in sys.argv[1:])
common = archive["protocol"]
assert plan["seeds"] == archive["seeds"] == list(range(60000, 60256))
for label, model in (("complete", complete), ("padded", padded)):
    assert model["task"] == "square" and model["best"]["step"] == 36000
    assert model["include_tail_windows"] == (label == "padded")
    assert all(model[key] == common[key] for key in ("env_metadata", "dataset_sha256", "image_size"))
assert complete["initial_checkpoint"] == padded["initial_checkpoint"]
assert complete["window_counts"]["valid"] == padded["window_counts"]["valid"]
print("Pinned both exact 36k weights with matching simulator metadata and training parent.", flush=True)
PY

run() {
  local label=$1 gpu=$2 weights=$3
  MUJOCO_EGL_DEVICE_ID=$gpu "$py" -u experiments/robomimic_can_bar_eval.py \
    --run "$weights" --device "cuda:$gpu" --seed-start 60000 --count 256 --out "$out/$label.json"
}
run complete 0 "$complete" >> "$out/complete.log" 2>&1 & a=$!
run padded 1 "$padded" >> "$out/padded.log" 2>&1 & b=$!
printf '%s\n' "$a" > "$out/complete.pid"
printf '%s\n' "$b" > "$out/padded.pid"
failed=0
wait "$a" || failed=1
wait "$b" || failed=1
(( failed == 0 )) || exit 1

"$py" - "$archive" "$out" <<'PY'
import sys
from pathlib import Path
from robomimic_measurements import episodes, signature, start_keys

archive, out = map(Path, sys.argv[1:])
anchor, expected = episodes(archive / "bar16.json")
for path in (out / "complete.json", out / "padded.json", archive / "tree101/depth_24.json", archive / "tree102/depth_24.json"):
    plan, rows = episodes(path)
    if signature(plan) != signature(anchor) or start_keys(rows, True) != start_keys(expected, True):
        raise ValueError(f"{path}: simulator protocol, physical starts or sensor fingerprints differ")
PY
"$py" experiments/robomimic_measurements.py analyze --plan "$out/plan.json" \
  --arm "complete=$out/complete.json" --arm "padded=$out/padded.json" --out "$out/paired"
"$py" experiments/robomimic_measurements.py analyze \
  --arm "complete=$out/complete.json" --arm "padded=$out/padded.json" \
  --arm "tree101=$archive/tree101/depth_24.json" --arm "tree102=$archive/tree102/depth_24.json" \
  --pair padded:complete --pair tree101:padded --pair tree102:padded --pair tree101:complete --pair tree102:complete \
  --named-seed-average "Tree vs Padded=tree101:padded,tree102:padded" \
  --named-seed-average "Tree vs Complete=tree101:complete,tree102:complete" --out "$out/versus_tree"
