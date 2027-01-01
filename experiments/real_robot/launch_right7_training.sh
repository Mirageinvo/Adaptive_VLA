#!/usr/bin/env bash
set -euo pipefail
umask 077
avla=${AVLA_DATA_ROOT:-/home/malinin_aa/Adaptive_VLA}
code="${RIGHT7_PROJECT:-$avla/reports/cobot_right7_2027-01-01}"
out=${RIGHT7_RUNS:-/avla_right7_runs}
cd "${RIGHT7_CODE:-$code/train_code}"
py="$avla/data/robomimic/can_ph_v15/venv/bin/python"
sq="$avla/reports/cobot_square_18k_2026-12-29"
prepared="$avla/reports/cobot_tree_preparation_2026-12-29"
base="$avla/data/robomimic/can_ph_v15/a100_vlm"
export PYTHONPATH="$PWD:$avla:$avla/experiments:$avla/third_party/actioncodec"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
task=$1
model=$2
resume=${3:-}
if [[ -n "$resume" && "$resume" != --resume ]]; then exit 2; fi
case "$task" in
  stack_cans)
    old="$sq/stack_cans"
    root="$old/data/stack_cans_444fe7d/raw"
    inputs="$old/inputs"
    legacy_bar="$old/bar_stack_101"
    export PYTHONPATH="$PYTHONPATH:$old/wandb_sdk"
    ;;
  pick_place_green_beans)
    old="$sq/green_h100_direct"
    root="$old/inputs/green_input_persistent/episodes"
    inputs="$old/inputs/green_small/pick_place_green_beans"
    legacy_bar="$old/bar_green_101"
    export PYTHONPATH="$PYTHONPATH:$sq/stack_cans/wandb_sdk"
    ;;
  *) exit 2 ;;
esac
group=stack_cans
if [[ "$task" == pick_place_green_beans ]]; then group=green_beans; fi
dir="$out/$task"
mkdir -p "$dir"
exec 9>"$dir/$model.lock"
flock -n 9
exec >>"$dir/$model.log" 2>&1
printf 'Started %s %s at %s\n' "$task" "$model" "$(date -Is)"
nvidia-smi --query-gpu=uuid,name,memory.free --format=csv,noheader
printf 'Revision SHA file %s\n' "$code/train_code/source.sha256"
test -d "$root"
test -s "$legacy_bar/train.json"
test -s "$inputs/split.json"
test -s "$inputs/codec_101/best_verified.json"
test -s "$prepared/$group/tree_full/joint.json"
wandb=()
if [[ -s "$inputs/wandb.json" ]]; then wandb+=(--wandb-config "$inputs/wandb.json"); fi
common=("$root" "$inputs/split.json" --device cuda:0 --base "$base" --batch-size 1 "${wandb[@]}")
case "$model" in
  bar)
    args=(--codec-run "$inputs/codec_101" --init-bar-run "$legacy_bar")
    if [[ ! -s "$dir/bar_smoke/train.json" ]]; then
      "$py" -u -m experiments.real_robot.bar "${common[@]}" "${args[@]}" --steps 1 \
        --accumulation 1 --dev-batches 2 --eval-every 1 --out "$dir/bar_smoke" --smoke
      echo "Smoke BAR completed at $(date -Is)"
    fi
    extra=()
    if [[ "$resume" == --resume ]]; then extra+=(--resume); fi
    "$py" -u -m experiments.real_robot.bar "${common[@]}" "${args[@]}" --steps 2400 \
      --accumulation 8 --dev-batches 128 --eval-every 300 --out "$dir/bar" "${extra[@]}"
    ;;
  tree)
    grip_dir="$prepared/$group/reviewed"
    exclusions=()
    if [[ "$task" == stack_cans ]]; then
      grip_dir="$code/stack_cans/corrected_grip"
      test -s "$grip_dir/report.json"
    else
      excl="$prepared/code_tree_resume_30d740c/reports/cobot_grip_audit_2026-12-29/green_beans_tree_train_exclusions.json"
      exclusions+=(--train-exclusions "$excl")
    fi
    args=(--bar-run "$legacy_bar" --legacy-bar-init --init-tree-run "$prepared/$group/tree_full"
          --labels "$grip_dir/labels.json" --grip-report "$grip_dir/report.json" "${exclusions[@]}")
    if [[ ! -s "$dir/tree_smoke/joint.json" ]]; then
      "$py" -u -m experiments.real_robot.tree "${common[@]}" "${args[@]}" --final-steps 1 --warmup 1 \
        --joint-steps 1 --accumulation 1 --dev-count 20 --eval-every 1 --out "$dir/tree_smoke" --smoke
      echo "Smoke Tree completed at $(date -Is)"
    fi
    extra=()
    if [[ "$resume" == --resume ]]; then extra+=(--resume); fi
    "$py" -u -m experiments.real_robot.tree "${common[@]}" "${args[@]}" --final-steps 900 --warmup 250 \
      --joint-steps 2100 --accumulation 8 --dev-count 128 --eval-every 300 --out "$dir/tree" "${extra[@]}"
    ;;
  *) exit 2 ;;
esac
echo "Completed $task $model at $(date -Is)"
