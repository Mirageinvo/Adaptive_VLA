#!/usr/bin/env bash
# Complete the paired evaluations and training controls for Square and Can.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
stage=${1:?stage}
out=${2:?output directory}
sq=data/robomimic/square_ph_v15
can=data/robomimic/can_ph_v15
py=${ROBOMIMIC_PYTHON:-$can/venv/bin/python}
dev=${DEVICE:-cuda:0}
base=${SQUARE_BAR16:-$sq/bar_square_continue_32k.48VERp/checkpoints/step_016000}
square_bank=${SQUARE_FRESH256:-$sq/fresh256_v100.47mNKN}
square_tree101=${SQUARE_TREE101:-$sq/square_k34_4500_s101.58L6ur/train}
square_flat101=${SQUARE_FLAT101:-$sq/flat_k34_s101/joint}
export HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
call() { "$py" -u "experiments/$1.py" "${@:2}"; }
k26() { call robomimic_square_tree "$@" --device "$dev"; }
k34() { call robomimic_square_tree_exits "$@" --device "$dev"; }
completed() {
  [[ -s "$1" ]] && "$py" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["status"] != "completed")' "$1"
}
mode() {
  case "$1" in
    tree) printf parents_attn24 ;;
    flat) printf flat_attn24 ;;
    *) return 2 ;;
  esac
}

case "$stage" in
  square-flat-early)
    reuse=()
    if [[ ${REUSE_L24:-1} == 1 ]]; then reuse=(--reuse "$(dirname "$square_flat101")/eval_joint"); fi
    k34 evaluate --run "$square_flat101" --out "$out" --reference "$square_bank/flat.json" \
      --count 256 --depths 8 16 24 "${reuse[@]}" ;;
  square-flat40)
    source_run=${SQUARE_FLAT_SOURCE:-$sq/tree_flat_40k_s101.FxD8B5/flat_attn24/checkpoints/step_016000}
    if ! completed "$out/train/train.json"; then
      k34 train --source "$source_run" --seed 101 --warm-updates 500 --main-updates 40000 \
        --checkpoint-steps 4000 8000 12000 16000 20000 24000 28000 32000 36000 --out "$out/train"
    fi
    k34 evaluate --run "$out/train" --reference "$square_bank/flat.json" --count 256 --out "$out/fresh256" ;;
  square-seed)
    arch=${3:?tree or flat}
    seed=${4:-102}
    root=$out/seed$seed/$arch
    parent=$root/k26/checkpoints/step_016000
    if ! completed "$parent/train.json"; then
      k26 train --base-run "$base" --reference "$base/replay_dev32.json" --mode "$(mode "$arch")" \
        --steps 16000 --checkpoint-every 4000 --seed "$seed" --out "$root/k26"
    fi
    if ! completed "$root/k34/train.json"; then
      k34 train --source "$parent" --seed "$seed" --warm-updates 500 --main-updates 4000 --out "$root/k34"
    fi
    k34 evaluate --run "$root/k34" --reference "$parent/replay_dev32.json" --count 32 --depths 24 --out "$root/dev32" ;;
  square-confirm)
    replica=${3:?seed output directory from square-seed}
    seed=${4:-102}
    start=${START_SEED:-60000}
    count=${COUNT:-256}
    if [[ ! $seed =~ ^[0-9]+$ || $seed == 101 ]]; then echo "Use a distinct integer replica seed" >&2; exit 2; fi
    mkdir -p "$out"
    exec 9>"$out/.confirm.lock"
    flock -n 9
    bar_labels=(bar16)
    declare -A run=([bar16]="$base" [tree101]="$square_tree101" [flat101]="$square_flat101"
      ["tree$seed"]="${SQUARE_TREE_REPLICA:-$replica/seed$seed/tree/k34}"
      ["flat$seed"]="${SQUARE_FLAT_REPLICA:-$replica/seed$seed/flat/k34}")
    if [[ -n ${SQUARE_BAR32:-} ]]; then
      bar_labels+=(bar32)
      run[bar32]=$SQUARE_BAR32
    fi
    exclusions=(--exclude "$base/replay_dev32.json" --exclude "$square_bank/fullbar.json"
      --exclude "${SQUARE_FRESH64:?path to the original fresh64 BAR report}"
      --exclude "${SQUARE_FRESH32:?path to the original fresh32 BAR report}")
    for path in "${@:5}"; do exclusions+=(--exclude "$path"); done
    pairs=(--pair tree101:flat101 --pair "tree$seed:flat$seed")
    averages=(--named-seed-average "Tree vs Flat=tree101:flat101,tree$seed:flat$seed")
    arms=()
    reports=()
    exits=()
    parents=()
    for label in "${bar_labels[@]}"; do
      "$py" -c 'import json,sys
r=json.load(open(sys.argv[1]))
if r["task"]!="square" or r["best"]["step"]!=int(sys.argv[2]):
    raise SystemExit("Use the exact Square BAR checkpoint for this reference")
' "${run[$label]}/train.json" "$((${label#bar} * 1000))"
      arms+=(--arm "$label=${run[$label]}/train.json")
      reports+=(--arm "$label=$out/$label.json")
      pairs+=(--pair "tree101:$label" --pair "tree$seed:$label")
      averages+=(--named-seed-average "Tree vs $label=tree101:$label,tree$seed:$label")
    done
    for s in 101 "$seed"; do
      for arch in tree flat; do
        label=$arch$s
        parent=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["source"])' "${run[$label]}/train.json")
        run[${label}_k26]=$parent
        arms+=(--arm "$label=${run[$label]}/train.json" --arm "${label}_k26=$parent/train.json")
        reports+=(--arm "$label=$out/$label/depth_24.json" --arm "${label}_k26=$out/${label}_k26.json")
        exits+=(--exit-depth "$label=24")
        parents+=(--parent "$label=${label}_k26" --parent "${label}_k26=bar16")
        exclusions+=(--exclude "$parent/replay_dev32.json")
      done
      PYTHONPATH="experiments${PYTHONPATH:+:$PYTHONPATH}" "$py" -c '
import sys
from pathlib import Path
from robomimic_measurements import verify_square_recipe
verify_square_recipe(int(sys.argv[1]), *map(Path, sys.argv[2:]))
' "$s" "${run[tree$s]}" "${run[flat$s]}" "${run[tree${s}_k26]}" "${run[flat${s}_k26]}"
    done
    call robomimic_measurements freeze --seed-start "$start" --count "$count" --check-existing \
      "${exclusions[@]}" "${arms[@]}" "${exits[@]}" "${parents[@]}" "${pairs[@]}" --out "$out/plan.json"
    if [[ ${FREEZE_ONLY:-0} == 1 ]]; then exit 0; fi
    for label in "${bar_labels[@]}"; do
      if ! completed "$out/$label.json"; then
        call robomimic_can_bar_eval --run "${run[$label]}" --seed-start "$start" --count "$count" --device "$dev" --out "$out/$label.json"
      fi
      call robomimic_measurements verify --plan "$out/plan.json" --label "$label" --report "$out/$label.json"
    done
    for s in 101 "$seed"; do
      for arch in tree flat; do
        label=$arch$s
        if ! completed "$out/${label}_k26.json"; then
          k26 evaluate --run "${run[${label}_k26]}" --reference "$out/bar16.json" --count "$count" --out "$out/${label}_k26.json"
        fi
        call robomimic_measurements verify --plan "$out/plan.json" --label "${label}_k26" \
          --report "$out/${label}_k26.json" --reference "$out/bar16.json"
        if ! completed "$out/$label/depth_24.json"; then
          k34 evaluate --run "${run[$label]}" --reference "$out/${label}_k26.json" --count "$count" --depths 24 --out "$out/$label"
        fi
        call robomimic_measurements verify --plan "$out/plan.json" --label "$label" \
          --report "$out/$label/depth_24.json" --reference "$out/${label}_k26.json"
      done
    done
    if [[ ! -f "$out/result/results.md" ]]; then
      call robomimic_measurements analyze --plan "$out/plan.json" "${reports[@]}" "${averages[@]}" --out "$out/result"
    fi ;;
  can36|can-best)
    arch=${3:?tree or flat}
    case "$arch" in
      tree) run=${CAN_TREE102_RUN:-$can/can_tree_flat_seed102.G0yEqE/parents_attn24} ;;
      flat) run=${CAN_FLAT102_RUN:-$can/can_flat_seed102_a100.Is1JFo/flat_attn24} ;;
      *) exit 2 ;;
    esac
    selected=$run/checkpoints/step_036000
    if [[ $stage == can-best ]]; then
      selected=$(call robomimic_measurements select --run "$run" --steps 4000 8000 12000 16000 20000 24000 28000 32000 36000 40000)
    fi
    k26 evaluate --run "$selected" --reference "${CAN_BANK102:?exact existing seed 102 fresh256 report}" \
      --count 256 --out "$out/$arch.json" ;;
  can-only)
    can_tree=${CAN_TREE_K34:?joint Can K-34 checkpoint directory}
    reference=${CAN_TREE_K26_FRESH256:-$can/can_tree_36k_fresh256.PSjQli/tree.json}
    parent=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["source"])' "$can_tree/train.json")
    dev_ref=$parent/replay_dev32.json
    if ! completed "$out/train/train.json"; then
      k34 train --source "$parent" --control-of "$can_tree" --seed 101 --warm-updates 500 \
        --main-updates 4000 --warm-audit 80 --out "$out/train"
    fi
    count=${COUNT:-32}
    if [[ "$count" == 32 ]]; then reference=$dev_ref; fi
    k34 evaluate --run "$can_tree" --reference "$reference" --count "$count" --depths 24 --out "$out/joint_$count"
    k34 evaluate --run "$out/train" --reference "$reference" --count "$count" --depths 24 --out "$out/only_$count"
    call robomimic_measurements analyze --arm "k26=$reference" --arm "joint=$out/joint_$count/depth_24.json" \
      --arm "only=$out/only_$count/depth_24.json" --pair only:joint --pair only:k26 --out "$out/result_$count" ;;
  *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac
