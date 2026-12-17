#!/usr/bin/env bash
# Run stages inside a cluster container with the pinned Robomimic environment.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
task=${1:?tool_hang or lift}
stage=${2:?mini, prepare, codec, codec20, codec40, bar, bar24, heads, exits or confirm}
root=${3:?experiment directory}
arm=${4:-both}
can=data/robomimic/can_ph_v15
py=${ROBOMIMIC_PYTHON:-"$can/venv/bin/python"}
dev=${DEVICE:-cuda:0}
case "$task" in
  tool_hang) dev_seeds=61000; confirm_seeds=62000 ;;
  lift) dev_seeds=63000; confirm_seeds=64000 ;;
  *) exit 2 ;;
esac
data=data/robomimic/${task}_ph_v15
reports=reports/robomimic/${task}_ph_v15
source=$data/source/demo_v15.hdf5
replay=$reports/replay.json
export PYTHONPATH="experiments${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}

call() { "$py" -u "experiments/$1.py" "${@:2}"; }
status() {
  [[ -s "$1" ]] && "$py" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["status"] != "completed")' "$1"
}
raw() {
  local digest revision
  read -r digest revision < <("$py" -c 'import sys; from robomimic_tasks import TASKS; s=TASKS[sys.argv[1]]; print(s.source_sha256,s.revision)' "$task")
  mkdir -p "$data/source" "$reports"
  exec 8>"$data/.prepare.lock"
  flock -n 8
  if [[ ! -f "$source" ]]; then
    curl --fail --location --retry 3 --connect-timeout 15 --continue-at - --output "$source.part" \
      "https://huggingface.co/datasets/robomimic/robomimic_datasets/resolve/$revision/v1.5/$task/ph/demo_v15.hdf5"
    printf '%s  %s\n' "$digest" "$source.part" | sha256sum --check
    mv -- "$source.part" "$source"
  fi
  printf '%s  %s\n' "$digest" "$source" | sha256sum --check
  if ! call robomimic_can_replay verify --task "$task" --report "$replay" --dataset "$data/mini_image.hdf5"; then
    call robomimic_can_replay run --task "$task"
  fi
  call robomimic_ph_parity --task "$task"
  if [[ $stage == prepare ]]; then call robomimic_can_replay convert --task "$task"; fi
}
codec() {
  local budget=$1 run=$root/codec_$1 initial=0
  local extra=()
  if ! status "$run/train.json"; then
    if (( budget > 8000 )); then
      local previous=$root/codec_8000
      if (( budget == 40000 )); then previous=$root/codec_20000; fi
      initial=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["best"]["step"])' "$previous/train.json")
      extra=(--init-from-run "$previous")
    fi
    call robomimic_can_codec_train --task "$task" --steps "$((budget-initial))" --device "$dev" \
      --eval-every 500 --replay-every 2000 --out "$run" "${extra[@]}"
  fi
  if ! status "$run/replay_valid.json"; then
    call robomimic_can_codec_eval --task "$task" --codec-run "$run" --count 20 --device "$dev" --out "$run/replay_valid.json"
  fi
}
bar() {
  local target=$1 initial=$2 lr=$3 folder=$4 seed=101
  local codec_run=${CODEC_RUN:-$root/codec_8000}
  local extra=()
  if [[ -n "$initial" ]]; then
    extra=(--init-from-run "$initial")
    initial=$((10#${initial##*step_}))
    seed=4201
  else
    initial=0
  fi
  call robomimic_can_bar_train --task "$task" --device "$dev" --codec-run "$codec_run" \
    --codec-replay "$codec_run/replay_valid.json" --min-codec-retained-successes 14 \
    --vlm-snapshot "${VLM_SNAPSHOT:-$can/a100_vlm}" \
    --vlm-reference "${VLM_REFERENCE:-$can/bar_uniform_a100_300k.EF7wAq/preserved/step_008000/train.json}" \
    --action-hidden-size "${BAR_WIDTH:-1024}" --accumulate 4 --val-windows 160 --seed "$seed" --lr "$lr" \
    --eval-every 2000 --checkpoint-every 4000 --checkpoint-sr-count 32 --sr-seed-start "$dev_seeds" \
    --steps "$((target-initial))" --out "$folder" "${extra[@]}"
}
head() {
  local label=$1 mode=$2 dest=$root/$1
  local ref=$bar_checkpoint/replay_dev32.json
  "$py" -c 'import json,sys; r=json.load(open(sys.argv[1])); assert r["status"]=="completed" and r["successes"]>=6, "review BAR dev32 before training both heads"' "$ref"
  call robomimic_square_tree train --base-run "$bar_checkpoint" --reference "$ref" --mode "$mode" \
    --seed 101 --steps 16000 --checkpoint-every 4000 --device "$dev" --out "$dest"
}
exits() {
  local dest=$root/$1 source_run=$root/$1/checkpoints/step_016000
  if ! status "$dest/k34/train.json"; then
    call robomimic_square_tree_exits train --source "$source_run" --seed 101 --warm-updates 500 \
      --main-updates 4000 --device "$dev" --out "$dest/k34"
  fi
  call robomimic_square_tree_exits evaluate --run "$dest/k34" --reference "$source_run/replay_dev32.json" \
    --count 32 --device "$dev" --out "$dest/dev32"
}
confirm() {
  local out=$root/confirm256
  mkdir -p "$out"
  if [[ ! -f "$out/plan.json" ]]; then
    call robomimic_measurements freeze --seed-start "$confirm_seeds" --count 256 \
      --exclude "$bar_checkpoint/replay_dev32.json" --pair tree:flat --pair tree:bar \
      --arm "bar=$bar_checkpoint/train.json" --arm "tree=$root/tree/k34/train.json" \
      --arm "flat=$root/flat/k34/train.json" --exit-depth tree=24 --exit-depth flat=24 --out "$out/plan.json"
  fi
  if ! status "$out/bar.json"; then
    call robomimic_can_bar_eval --run "$bar_checkpoint" --seed-start "$confirm_seeds" --count 256 --device "$dev" --out "$out/bar.json"
  fi
  for label in tree flat; do
    if ! status "$out/${label}_k26.json"; then
      call robomimic_square_tree evaluate --run "$root/$label/checkpoints/step_016000" --reference "$out/bar.json" \
        --count 256 --device "$dev" --out "$out/${label}_k26.json"
    fi
    call robomimic_square_tree_exits evaluate --run "$root/$label/k34" --reference "$out/${label}_k26.json" \
      --count 256 --device "$dev" --out "$out/$label"
  done
  call robomimic_measurements analyze --plan "$out/plan.json" --arm "bar=$out/bar.json" \
    --arm "tree=$out/tree/depth_24.json" --arm "flat=$out/flat/depth_24.json" --out "$out/results"
}
bar_checkpoint=${BAR_CHECKPOINT:-$root/bar_16k/checkpoints/step_016000}
case "$stage" in
  mini|prepare) raw ;;
  codec) codec 8000 ;;
  codec20) codec 20000 ;;
  codec40) codec 40000 ;;
  bar)
    previous=$root/bar_12k/checkpoints/step_012000
    if ! status "$previous/train.json"; then bar 12000 "" "${BAR_LR_INITIAL:-1e-4}" "$root/bar_12k"; fi
    bar 16000 "$previous" "${BAR_LR_CONTINUE:-3e-5}" "$root/bar_16k" ;;
  bar24)
    bar 24000 "$bar_checkpoint" "${BAR_LR_CONTINUE:-3e-5}" "$root/bar_24k" ;;
  heads)
    case "$arm" in
      tree) head tree parents_attn24 ;;
      flat) head flat flat_attn24 ;;
      both) head tree parents_attn24; head flat flat_attn24 ;;
      *) exit 2 ;;
    esac ;;
  exits)
    case "$arm" in
      tree|flat) exits "$arm" ;;
      both) exits tree; exits flat ;;
      *) exit 2 ;;
    esac ;;
  confirm) confirm ;;
  *) exit 2 ;;
esac
