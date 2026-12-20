#!/usr/bin/env bash
set -euo pipefail
seed=${1:?training seed}
objective=${2:?joint or root_only}
code=${CODE_DIR:-experiments}
root=data/smolvla/libero_10
old=reports/smolvla/libero_10/svla101_rgbref
data=$root/svla${seed}_rgbref/$objective
out=reports/smolvla/libero_10/svla${seed}_rgbref/$objective
if [[ $seed == 101 ]]; then
  data=$root/svla101_rgbref_reproduction/$objective
  out=reports/smolvla/libero_10/svla101_rgbref_reproduction/$objective
fi
device=${DEVICE:-cuda:1}
py=$root/venv/bin/python
export PYTHONPATH="$PWD/$code" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HOME="$PWD/$root/cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$out" "$data"
exec 9>"$out/.queue.lock"
flock -n 9
fit() { "$py" -u "$code/smolvla_train.py" --root "$root" --prepared "$old" --device "$device" \
    --mode tree --training-objective "$objective" --seed "$seed" --precision fp32 --micro 2 "$@"; }
env_for() { "$py" -c 'import json,sys; e=json.load(open(sys.argv[1]))["plan"]["environment"]; print(e["device"],e["egl_device"])' "$1"; }
read -r dev_gpu dev_egl < <(env_for "$old/fm10.json")
evaluate() { MUJOCO_EGL_DEVICE_ID="$dev_egl" "$py" -u "$code/smolvla_eval.py" --root "$root" --prepared "$old" \
    --device "$dev_gpu" --reference "$old/fm10.json" "$@"; }

fit --warm 1 --steps 3 --stop-at 2 --out "$data/smoke_resumed"
fit --warm 1 --steps 3 --out "$data/smoke_resumed"
fit --warm 1 --steps 3 --out "$data/smoke_continuous"
"$py" - "$data" <<'PY'
from pathlib import Path
import sys
import torch
d = Path(sys.argv[1])
a, b = (torch.load(d / part / "resume.pt", map_location="cpu", weights_only=True)
        for part in ("smoke_resumed", "smoke_continuous"))
for k in ("step", "applied", "skipped", "plan"):
    assert a[k] == b[k], k
for k in ("rng", "cuda_rng", "weights", "optimizer", "scaler"):
    torch.testing.assert_close(a[k], b[k], rtol=1e-4, atol=1e-5)
PY
fit --warm 500 --steps 4000 --out "$data/short"
depths=(6 10 16)
if [[ $objective == root_only ]]; then depths=(6); fi
verify=()
for depth in "${depths[@]}"; do
    report=$out/dev_004000_L$depth.json
    evaluate --checkpoint "$data/short/step_004000.pt" --depth "$depth" --count 100 --out "$report"
    verify+=(--verify-start "$report")
done
frames=$root/svla101_rgbref/frames
fit --continue-from "$data/short/step_004000.pt" --warm 0 --steps 30000 --frames "$frames" \
    "${verify[@]}" --out "$data/long"
for step in 8000 12000 16000 20000 24000 28000 30000; do
    printf -v padded '%06d' "$step"
    eval_depths=(16)
    if [[ $objective == root_only ]]; then eval_depths=(6); fi
    if [[ $step == 12000 || $step == 24000 || $step == 30000 ]]; then eval_depths=("${depths[@]}"); fi
    for depth in "${eval_depths[@]}"; do
        evaluate --checkpoint "$data/long/step_$padded.pt" --depth "$depth" --count 100 --out "$out/dev_${padded}_L$depth.json"
    done
done

reference=$old/confirm_30k/fm10.json
read -r confirm_gpu confirm_egl < <(env_for "$reference")
export MUJOCO_EGL_DEVICE_ID="$confirm_egl"
final=$data/long/step_030000.pt
"$py" - "$root" "$old" "$final" "$confirm_gpu" "$out/confirm_plan.json" "$seed" "${depths[@]}" <<'PY'
import sys
from pathlib import Path
from smolvla_eval import compatible_env, environment
from smolvla_policy import load
from smolvla_prepare import immutable, read, sha
from smolvla_train import restore
root, reports, weights, device, path, seed, *depths = sys.argv[1:]
root, reports, weights, path = map(Path, (root, reports, weights, path))
original = read(reports / "selection_30k.json")
reference = read(reports / "confirm_30k/fm10.json")
env = environment(device)
assert compatible_env(reference["plan"]["environment"], env)
native, _, _ = load(root, device)
direct = restore(native, weights, reports)
assert native.adaptation["seed"] == int(seed) and direct.enabled_depths == list(map(int, depths))
common = reference["plan"]["policy"]
policies = [dict(common, architecture="tree", depth=int(d), steps=None, weights=sha(weights),
                 adaptation=native.adaptation) for d in depths]
immutable(path, dict(environment=env, policies=policies, dev_states=original["dev_states"],
                     reference_sha256=sha(reports / "confirm_30k/fm10.json"), training_seed=int(seed),
                     role="training_seed_replication_on_archived_confirm300", primary_depth=6))
PY
for depth in "${depths[@]}"; do
    "$py" -u "$code/smolvla_eval.py" --root "$root" --prepared "$old" --device "$confirm_gpu" \
        --checkpoint "$final" --depth "$depth" --split confirm --selection "$out/confirm_plan.json" \
        --reference "$reference" --out "$out/confirm/L$depth.json"
done
