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
timing_call() {
    local report=$1 extra=()
    shift
    if [[ ${SMOLVLA_WRITE_TIMING_REFERENCE:-0} == 1 ]]; then
      report=${report%.json}.reference.json
      extra=(--write-reference)
    elif [[ -f ${report%.json}.reference.json ]]; then
      extra=(--reference-plans "${report%.json}.reference.json")
    elif [[ -n ${SMOLVLA_TIMING_REFERENCE:-} ]]; then
      extra=(--reference-plans "$SMOLVLA_TIMING_REFERENCE")
    fi
    "$py" -u experiments/smolvla_latency.py "${args[@]}" --frames "$data/frames" --out "$report" "${extra[@]}" "$@"
}
timing_done() {
    local report=$1
    if [[ ${SMOLVLA_WRITE_TIMING_REFERENCE:-0} == 1 ]]; then report=${report%.json}.reference.json; fi
    [[ -f $report ]]
}
dev_grid() {
    local step padded
    grid=()
    for step in 4000 8000 12000 16000 20000 24000 28000 30000; do
      printf -v padded '%06d' "$step"
      grid+=("$out"/{tree,flat,fm}_"$padded".json)
    done
}
continue_fit() {
    local mode=$1
    shift
    local verify=(--frames "$data/frames" --verify-start "$out/${mode}_004000.json")
    if [[ $mode != fm ]]; then
      verify+=(--verify-start "$out/${mode}_early6.json" --verify-start "$out/${mode}_early10.json")
    fi
    fit --mode "$mode" --continue-from "$data/$mode/step_004000.pt" --warm 0 --steps 30000 \
      --precision "${PRECISION:-fp32}" "${verify[@]}" "$@"
}

extend_dev() {
    local mode=$1 step=$2 depth=$3 prefix=$4 report=$5
    evaluate --checkpoint "$data/$mode/step_$step.pt" --count 100 --depth "$depth"       --reference "$out/fm10.json" --prefix "$prefix" --out "$report"
}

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
 expand-dev)
    for mode in tree flat; do
      for depth in 6 10; do
        extend_dev "$mode" 004000 "$depth" "$out/${mode}_early$depth.json" "$out/${mode}_early${depth}_dev100.json"
      done
      if [[ ${EXPAND_2K:-0} == 1 ]]; then
        extend_dev "$mode" 002000 16 "$out/${mode}_002000.json" "$out/${mode}_002000_dev100.json"
      fi
    done ;;
 adapted-fast)
    step=${3:-4000}
    phase=fm_30k
    if [[ $step == 4000 ]]; then phase=fm; fi
    printf -v padded '%06d' "$step"
    evaluate --steps 1 --checkpoint "$data/$phase/step_$padded.pt" --reference "$out/fm10.json" \
      --out "$out/fm1_adapt_$padded.json" ;;
 check30)
    modes=(tree flat fm)
    if [[ $# == 3 ]]; then modes=("$3"); fi
    for mode in "${modes[@]}"; do
      continue_fit "$mode" --stop-at 4005 --out "$data/continue_test_$mode"
      continue_fit "$mode" --stop-at 4010 --out "$data/continue_test_$mode"
      continue_fit "$mode" --stop-at 4010 --out "$data/continue_continuous_$mode"
      "$py" - "$data/continue_test_$mode/resume.pt" "$data/continue_continuous_$mode/resume.pt" <<'PYTHON'
import sys
import torch
x,y=[torch.load(p,map_location="cpu",weights_only=True) for p in sys.argv[1:]]
for key in ("plan", "step", "applied", "skipped"):
    assert x[key] == y[key], key
for key in ("rng", "cuda_rng"):
    torch.testing.assert_close(x[key], y[key], rtol=0, atol=0)
for key in ("weights", "optimizer", "scaler"):
    torch.testing.assert_close(x[key], y[key], rtol=1e-4, atol=1e-5)
assert x["history"][-1]["lr"] == y["history"][-1]["lr"]
PYTHON
    done ;;
 continue30)
    mode=${3:?tree, flat or fm}
    continue_fit "$mode" --out "$data/${mode}_30k" ;;
 dev30)
    mode=${3:?tree, flat or fm}
    steps=(8000 12000 16000 20000 24000 28000 30000)
    if [[ $# -gt 3 ]]; then steps=("${@:4}"); fi
    for step in "${steps[@]}"; do
      printf -v padded '%06d' "$step"
      snapshot=$data/${mode}_30k/step_$padded.pt
      if (( ${SMOLVLA_WAIT_SECONDS:-0} > 0 )); then
        deadline=$((SECONDS + SMOLVLA_WAIT_SECONDS))
        until [[ -s $snapshot && -s ${snapshot%.pt}.json ]]; do
          if (( SECONDS >= deadline )); then printf 'Checkpoint unavailable: %s\n' "$snapshot" >&2; exit 1; fi
          sleep 10
        done
      fi
      evaluate --checkpoint "$snapshot" --reference "$out/fm10.json" \
        --count 100 --out "$out/${mode}_$padded.json"
      if [[ $mode != fm && $step =~ ^(12000|24000|30000)$ ]]; then
        for depth in 6 10; do
          evaluate --checkpoint "$snapshot" --reference "$out/fm10.json" --count 100 \
            --depth "$depth" --out "$out/${mode}_${padded}_early$depth.json"
        done
      fi
    done ;;
 compare-dev)
    reports=("$out"/fm{10,5,2,1}.json)
    steps=(4000 8000 12000 16000 20000 24000 28000 30000)
    if [[ $# -gt 2 ]]; then steps=("${@:3}"); fi
    for step in "${steps[@]}"; do
      printf -v padded '%06d' "$step"
      reports+=("$out"/{tree,flat,fm}_"$padded".json)
    done
    "$py" experiments/smolvla_analyze.py --bank "$out/bank.json" --by-step \
      --reports "${reports[@]}" --out "$out/dev_curve_$padded.json" ;;
 timing-reference)
    "$py" -u experiments/smolvla_latency.py "${args[@]}" --frames "$data/frames" \
      --out "$out/fm10_timing_reference.json" --reports "$out/fm10.json" --write-reference ;;
 timing30)
    anchor=$out/fm10.json
    if ! timing_done "$out/timing30_native.json"; then
      timing_call "$out/timing30_native.json" --reports "$anchor" "$out"/fm{5,2,1}.json
    fi
    for mode in tree flat fm; do
      if timing_done "$out/timing30_${mode}.json"; then continue; fi
      reports=("$anchor" "$out/${mode}_030000.json")
      if [[ $mode != fm ]]; then
        reports+=("$out"/"${mode}_030000_early"{6,10}.json)
      fi
      timing_call "$out/timing30_${mode}.json" --reports "${reports[@]}" \
        --checkpoint "$data/${mode}_30k/step_030000.pt"
    done ;;
 timing-adapted)
    if ! timing_done "$out/timing30_adapted_fast.json"; then
      timing_call "$out/timing30_adapted_fast.json" --reports "$out/fm10.json" "$out/fm1_adapt_030000.json" \
        --checkpoint "$data/fm_30k/step_030000.pt"
    fi ;;
 timing-early12)
    if ! timing_done "$out/timing_early12.json"; then
      timing_call "$out/timing_early12.json" --reports "$out/fm10.json" \
        "$out/tree_012000_early10.json" "$out/tree_012000.json" \
        --checkpoint "$data/tree_30k/step_012000.pt"
    fi ;;
 timing-early24)
    if ! timing_done "$out/timing_early24.json"; then
      timing_call "$out/timing_early24.json" --reports "$out/fm10.json" \
        "$out/tree_024000_early6.json" "$out/tree_024000_early10.json" "$out/tree_024000.json" \
        --checkpoint "$data/tree_30k/step_024000.pt"
    fi ;;
 select-best)
    dev_grid
    "$py" experiments/smolvla_analyze.py --bank "$out/bank.json" --reports "${grid[@]}" \
      --select-best --out "$out/selection_best_dev.json" ;;
 timing-best)
    selected=$("$py" - "$out/selection_best_dev.json" <<'PY'
import json, sys
selection = json.load(open(sys.argv[1]))
for name, mode in (("tree16", "tree"), ("flat16", "flat"), ("fm10_adapt", "fm")):
    row = selection["selected"][name]
    if row["step"] != 30000:
        print(mode, row["step"], row["path"], sep="\t")
PY
)
    if [[ -z $selected ]] || timing_done "$out/timing30_best.json"; then exit 0; fi
    reports=("$out/fm10.json")
    weights=()
    while IFS=$'\t' read -r mode step report; do
      printf -v padded '%06d' "$step"
      phase=${mode}_30k
      if [[ $step == 4000 ]]; then phase=$mode; fi
      reports+=("$report")
      weights+=(--checkpoint "$data/$phase/step_$padded.pt")
    done <<< "$selected"
    timing_call "$out/timing30_best.json" --reports "${reports[@]}" "${weights[@]}" ;;
 timing)
    if ! timing_done "$out/timing4k_native.json"; then
      timing_call "$out/timing4k_native.json" --reports "$out"/fm{10,5,2,1}.json
    fi
    if ! timing_done "$out/timing4k_adapted.json"; then
      timing_call "$out/timing4k_adapted.json" --reports "$out/fm10.json" "$out"/{tree,flat,fm}_004000.json \
        --checkpoint "$data/tree/step_004000.pt" --checkpoint "$data/flat/step_004000.pt" \
        --checkpoint "$data/fm/step_004000.pt"
    fi ;;
 timing-early)
    for mode in tree flat; do
      if timing_done "$out/timing4k_early_${mode}.json"; then continue; fi
      timing_call "$out/timing4k_early_${mode}.json" --reports "$out/fm10.json" "$out"/"${mode}_early"{6,10}_dev100.json \
        --checkpoint "$data/$mode/step_004000.pt"
    done ;;
 freeze)
    budget=${3:-30000}
    extra=()
    selection=$out/selection.json
    case "$budget" in
      30000)
        selection=$out/selection_30k.json
        reports=("$out"/{tree,flat,fm}_030000.json "$out"/{tree,flat}_030000_early{6,10}.json)
        timing=("$out"/timing30_{native,tree,flat,fm}.json)
        if [[ -f $out/timing30_best.json ]]; then timing+=("$out/timing30_best.json"); fi
        dev_grid
        extra+=(--early --best-grid "${grid[@]}")
        reports+=("$out/fm1_adapt_030000.json")
        timing+=("$out/timing30_adapted_fast.json")
        extra+=(--fast-adapt)
        if [[ ${CONFIRM_EARLY12:-0} == 1 ]]; then
          extra+=(--early12 "$out/tree_012000_early10.json" "$out/tree_012000.json")
          timing+=("$out/timing_early12.json")
        fi
        if [[ ${CONFIRM_EARLY24:-1} == 1 ]]; then
          extra+=(--early24 "$out/tree_024000_early6.json" "$out/tree_024000_early10.json" "$out/tree_024000.json")
          timing+=("$out/timing_early24.json")
        fi ;;
      4000)
        reports=("$out"/{tree,flat,fm}_004000.json)
        timing=("$out"/timing4k_{native,adapted}.json)
        if [[ -f $out/timing.json && ( ! -f ${timing[0]} || ! -f ${timing[1]} ) ]]; then timing=("$out/timing.json"); fi ;;
      *) exit 2 ;;
    esac
    "$py" experiments/smolvla_analyze.py --bank "$out/bank.json" --reports "$out"/fm{10,5,2,1}.json \
      "${reports[@]}" --timing "${timing[@]}" --freeze --budget "$budget" "${extra[@]}" --out "$selection" ;;
 confirm)
    case "${3:-30000}" in
      30000) selection=$out/selection_30k.json; confirm_dir=$out/confirm_30k ;;
      4000) selection=$out/selection.json; confirm_dir=$out/confirm ;;
      *) exit 2 ;;
    esac
    "$py" experiments/smolvla_confirm.py --device "$device" --data "$data" --reports "$out" \
      --selection "$selection" --out "$confirm_dir" ;;
 *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
