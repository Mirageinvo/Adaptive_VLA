#!/usr/bin/env bash
# Run one explicitly selected stage. All heavy files stay under data/.
set -euo pipefail
cd "$(dirname "$0")/.."
stage=${1:?stage}
id=${2:?run id}
[[ $id =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
root=data/smolvla/libero_10
data=$root/$id
out=reports/smolvla/libero_10/$id
device=${DEVICE:-cuda:0}
py=$root/venv/bin/python
mkdir -p "$data" "$out"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HOME="$PWD/$root/cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
args=(--prepared "$out" --device "$device")
evaluate() { "$py" -u experiments/smolvla_eval.py "${args[@]}" "$@"; }
fit() { "$py" -u experiments/smolvla_train.py "${args[@]}" "$@"; }
case "$stage" in
 setup)
    python3.11 -m venv "$root/venv"
    "$py" -m pip install --no-cache-dir 'torch==2.7.1' 'torchvision==0.22.1' 'torchcodec==0.5' \
      'lerobot[smolvla,libero]==0.4.4' 'transformers==4.57.3'
    "$py" -m pip check ;;
 prepare)
    "$py" -m pip freeze > "$out/packages.txt"
    "$py" -u experiments/smolvla_prepare.py --download --out "$out" ;;
 smoke)
    evaluate --smoke --out "$out/smoke/episodes.json" ;;
 baseline)
    "$py" -c 'import json,sys
d=json.load(open(sys.argv[1]))
if d["status"]!="completed" or not d["repeat_verified"]: raise SystemExit("Incomplete smoke")' "$out/smoke/episodes.json"
    evaluate --steps 10 --frames "$data/frames" --out "$out/fm10.json" ;;
 fast)
    for steps in 5 2 1; do
      evaluate --steps "$steps" --out "$out/fm$steps.json" --reference "$out/fm10.json"
    done ;;
 check)
    for mode in tree flat fm; do
      fit --mode "$mode" --warm 1 --steps 3 --stop-at 2 --out "$data/test_$mode"
      fit --mode "$mode" --warm 1 --steps 3 --out "$data/test_$mode"
      fit --mode "$mode" --warm 1 --steps 3 --out "$data/continuous_$mode"
      "$py" - "$data/test_$mode" "$data/continuous_$mode" <<'PY'
import sys,torch
x,y=[torch.load(p+"/step_000003.pt",map_location="cpu",weights_only=True) for p in sys.argv[1:]]
if x["applied"] != y["applied"] or x["weights"].keys()!=y["weights"].keys():
    raise ValueError("Different schedule or parameters")
for k in x["weights"]:
    torch.testing.assert_close(x["weights"][k], y["weights"][k], rtol=1e-4,atol=1e-5)
PY
      evaluate --checkpoint "$data/test_$mode/step_000003.pt" --count 1 --reference "$out/fm10.json" --out "$out/test_$mode.json"
    done ;;
 overfit)
    for mode in tree flat; do
      fit --mode "$mode" --overfit --warm 50 --steps 300 --out "$data/overfit_$mode"
    done ;;
 train)
    mode=${3:?tree, flat or fm}
    fit --mode "$mode" --out "$data/$mode" --precision "${PRECISION:-fp32}" ;;
 dev)
    mode=${3:?tree, flat or fm}
    for step in 001000 002000 004000; do
      count=20
      if [[ $step == 004000 ]]; then count=100; fi
      evaluate --checkpoint "$data/$mode/step_$step.pt" --reference "$out/fm10.json" \
        --count "$count" --out "$out/${mode}_$step.json"
    done
    if [[ $mode != fm ]]; then
      for depth in 6 10; do
        evaluate --checkpoint "$data/$mode/step_004000.pt" --reference "$out/fm10.json" \
          --count 20 --depth "$depth" --out "$out/${mode}_early$depth.json"
      done
    fi ;;
 timing)
    "$py" experiments/smolvla_latency.py "${args[@]}" --frames "$data/frames" --out "$out/timing.json" \
      --reports "$out"/fm{10,5,2,1}.json "$out"/{tree,flat,fm}_004000.json \
      --checkpoint "$data/tree/step_004000.pt" --checkpoint "$data/flat/step_004000.pt" \
      --checkpoint "$data/fm/step_004000.pt" ;;
 freeze)
    "$py" experiments/smolvla_analyze.py --bank "$out/bank.json" --reports "$out"/fm{10,5,2,1}.json \
      "$out"/{tree,flat,fm}_004000.json --timing "$out/timing.json" --freeze --out "$out/selection.json" ;;
 confirm)
    fast=$("$py" -c 'import json,sys;print(json.load(open(sys.argv[1]))["fast"][2:])' "$out/selection.json")
    fixed=(--split confirm --selection "$out/selection.json")
    evaluate "${fixed[@]}" --out "$out/confirm/fm10.json"
    fixed+=(--reference "$out/confirm/fm10.json")
    evaluate "${fixed[@]}" --steps "$fast" --out "$out/confirm/fast.json"
    for mode in tree flat fm; do
      evaluate "${fixed[@]}" --checkpoint "$data/$mode/step_004000.pt" --out "$out/confirm/$mode.json"
    done
    "$py" experiments/smolvla_analyze.py --bank "$out/bank.json" --reports "$out"/confirm/{fm10,fast,tree,flat,fm}.json \
      --selection "$out/selection.json" --out "$out/confirm/summary.json" ;;
 *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
