#!/usr/bin/env bash
# Run stages inside a cluster container with the pinned Robomimic environment.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
task=${1:?tool_hang, lift or transport}
stage=${2:?mini, prepare, codec, codec20, codec40, bar, bar24, bar-budget, bar-tail, bar-transport-pilot, heads, exits or confirm}
root=${3:?experiment directory}
arm=${4:-both}
can=data/robomimic/can_ph_v15
py=${ROBOMIMIC_PYTHON:-"$can/venv/bin/python"}
dev=${DEVICE:-cuda:0}
case "$task" in
  tool_hang) dev_seeds=61000; confirm_seeds=62000 ;;
  lift) dev_seeds=63000; confirm_seeds=64000 ;;
  transport)
    dev_seeds=65000; confirm_seeds=66000
    if [[ $stage =~ ^(heads|exits|confirm)$ && $arm != tree ]]; then
      echo "Use the tree arm for Transport $stage" >&2
      exit 2
    fi ;;
  *) exit 2 ;;
esac
data=data/robomimic/${task}_ph_v15
reports=reports/robomimic/${task}_ph_v15
source=$data/source/demo_v15.hdf5
replay=$reports/replay.json
export PYTHONPATH="experiments${PYTHONPATH:+:$PYTHONPATH}"
render=egl
case "$stage" in codec|codec20|codec40) render=disable ;; esac
export HF_HUB_OFFLINE=1 MUJOCO_GL=${MUJOCO_GL:-$render}
if [[ $MUJOCO_GL == disable ]]; then
  unset PYOPENGL_PLATFORM
else
  export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-$MUJOCO_GL}
fi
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
  if [[ $task == transport ]]; then
    call robomimic_can_replay verify --task "$task" --report "$replay" --dataset "$data/mini_image.hdf5"
  fi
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
  shift 4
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
    --base-fitcheck "${BAR_FITCHECK:-reports/robomimic/can_ph_v15/bar_fitcheck/fitcheck.json}" \
    --vlm-snapshot "${VLM_SNAPSHOT:-$can/a100_vlm}" \
    --vlm-reference "${VLM_REFERENCE:-$can/bar_uniform_a100_300k.EF7wAq/preserved/step_008000/train.json}" \
    --action-hidden-size "${BAR_WIDTH:-1024}" --accumulate 4 --val-windows 160 --seed "$seed" --lr "$lr" \
    --eval-every 2000 --checkpoint-every 4000 --checkpoint-sr-count 32 --sr-seed-start "$dev_seeds" \
    --steps "$((target-initial))" --out "$folder" "${extra[@]}" "$@"
}
transport_bar_pilot() {
  if [[ $task != transport ]]; then
    echo "The exploratory BAR pilot is defined for Transport" >&2
    return 2
  fi
  local codec_run=$root/codec_20000/diagnostic_step_020000
  local prefix=$root/codec20k_prefix_valid.json out=$root/bar_exploratory_padded_4k
  local fitcheck=${BAR_FITCHECK:-reports/robomimic/can_ph_v15/bar_fitcheck/fitcheck.json}
  local vlm=${VLM_SNAPSHOT:-$can/a100_vlm}
  local reference=${VLM_REFERENCE:-$can/bar_uniform_a100_300k.EF7wAq/preserved/step_008000/train.json}
  local path
  for path in "$fitcheck" "$reference" "$vlm/config.json"; do
    if [[ ! -s $path ]]; then
      echo "Missing Transport BAR input: $path" >&2
      return 2
    fi
  done
  mkdir -p "$out"
  exec 9>"$out/.pilot.lock"
  flock -n 9
  "$py" - "$codec_run" "$prefix" "$out/plan.json" "$fitcheck" "$reference" <<'PY'
import json
import os
from pathlib import Path
import sys

from robomimic_can_bar_train import approved_codec
from robomimic_can_replay import sha256, write_json
from robomimic_tasks import TASKS

codec_run, prefix, output, fitcheck, reference = map(Path, sys.argv[1:])
source = TASKS["transport"].source_sha256
replay = codec_run / "replay_valid.json"
fit, _, weights, replay_validation = approved_codec(codec_run, replay, source, min_retained=3)
audit = json.loads(prefix.read_bytes())
if (fit["codec"]["step"] != 20000 or audit["status"] != "completed"
        or audit["diagnostic"] != "transport_prefix_segments" or audit["reference"] != "continuous_raw"
        or audit["split"] != "valid" or audit["source_sha256"] != source
        or audit["selection"] != fit["validation"] or [row["demo"] for row in audit["episodes"]] != fit["validation"]
        or audit["codec"]["train_report_sha256"] != fit["codec"]["train_report_sha256"]
        or audit["weights_sha256"] != weights):
    raise SystemExit("The pilot requires the completed prefix validation for the exact Transport 20k codec")
paired = audit["summary"]["8"]
raw, decoded = (paired["variants"][mode] for mode in ("raw", "decoded"))
if (paired["planned_endpoints"] <= 0
        or raw["exact_state_endpoints"] != paired["planned_endpoints"]
        or decoded["endpoints"] != paired["planned_endpoints"]
        or decoded["grasp_lost"] != 0 or decoded["reference_stable_grasps"] <= 0):
    raise SystemExit("The prefix validation does not establish the audited eight-command replay result")
plan = dict(role="exploratory_closed_loop", task="transport", codec_step=20000, codec_weights_sha256=weights,
            full_replay_sha256=sha256(replay), prefix_validation_sha256=sha256(prefix),
            fitcheck_sha256=sha256(fitcheck), vlm_reference_sha256=sha256(reference),
            mujoco_gl=os.environ["MUJOCO_GL"],
            standard_codec_minimum_retained_successes=14, pilot_codec_replay=replay_validation,
            include_tail_windows=True, seed=101, action_hidden_size=1024, accumulation=4, lr=1e-4,
            checkpoints=[2000, 4000], dev_seed_start=65000, dev_count=32)
if output.exists() and json.loads(output.read_bytes()) != plan:
    raise SystemExit(f"{output}: existing pilot uses a different protocol")
if not output.exists():
    write_json(output, plan)
PY
  local common=(--task transport --device "$dev" --codec-run "$codec_run"
    --min-codec-retained-successes 3 --base-fitcheck "$fitcheck" --vlm-snapshot "$vlm"
    --vlm-reference "$reference" --action-hidden-size 1024 --accumulate 4 --seed 101
    --lr 1e-4 --include-tail-windows)
  if ! status "$out/smoke/train.json"; then
    call robomimic_can_bar_train "${common[@]}" --steps 4 --eval-every 4 --val-windows 4 --out "$out/smoke"
  fi
  if ! status "$out/smoke_replay.json"; then
    call robomimic_can_bar_eval --run "$out/smoke" --device "$dev" --seed-start "$dev_seeds" \
      --count 1 --max-steps 16 --out "$out/smoke_replay.json"
  fi
  if ! status "$out/train.json"; then
    call robomimic_can_bar_train "${common[@]}" --steps 4000 --val-windows 160 \
      --eval-every 2000 --checkpoint-every 2000 --checkpoint-sr-count 32 \
      --sr-seed-start "$dev_seeds" --out "$out"
  fi
}
admitted_bar() {
  "$py" -c 'import hashlib,json,sys
from pathlib import Path
replay, manifest = map(Path, sys.argv[1:])
r = json.loads(replay.read_bytes())
train = manifest.read_bytes()
if (r["status"] != "completed" or len(r["episodes"]) != 32 or r["successes"] < 6
        or r["plan"]["train_sha256"] != hashlib.sha256(train).hexdigest()
        or r["plan"]["checkpoint_sha256"] != json.loads(train)["best"]["weights_sha256"]):
    raise SystemExit("Review BAR dev32 before training the heads or the matched-budget control")
' "$bar_checkpoint/replay_dev32.json" "$bar_checkpoint/train.json"
}
head() {
  local label=$1 mode=$2 dest=$root/$1
  local ref=$bar_checkpoint/replay_dev32.json
  admitted_bar
  call robomimic_square_tree train --base-run "$bar_checkpoint" --reference "$ref" --mode "$mode" \
    --seed 101 --steps 16000 --checkpoint-every 4000 --device "$dev" --out "$dest"
}
matched_bar_step() {
  "$py" -c 'import json,sys
r=json.load(open(sys.argv[1]))
if r["status"]!="completed" or r["task"]!="lift" or r["final_step"]!=r["best"]["step"]:
    raise SystemExit("Use the exact admitted Lift BAR checkpoint")
print(r["final_step"]+16000+500+4000)
' "$bar_checkpoint/train.json"
}
check_matched_bar() {
  "$py" - "$bar_checkpoint/train.json" "$1/train.json" "$(matched_bar_step)" <<'PY'
import sys
from pathlib import Path
from robomimic_can_replay import sha256
from robomimic_measurements import read

parent_path, control_path = map(Path, sys.argv[1:3])
target = int(sys.argv[3])
parent, control = map(read, (parent_path, control_path))
initial = control.get("initial_checkpoint") or {}
if (control["status"] != "completed" or control["task"] != "lift"
        or control["best"]["step"] != target or control["final_step"] != target
        or control["initial_step"] != parent["final_step"] or control["steps"] != target - parent["final_step"]
        or initial.get("train_sha256") != sha256(parent_path)
        or initial.get("weights_sha256") != parent["best"]["weights_sha256"]):
    raise SystemExit("Matched-budget BAR must continue the exact admitted Lift BAR to the tree budget")
PY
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
confirm_both() {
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
confirm_tree() {
  local out=$root/confirm_tree_256 count=${COUNT:-256}
  local k26=$root/tree/checkpoints/step_016000 k34=$root/tree/k34
  local depth label
  local arms=(--arm "bar=$bar_checkpoint/train.json" --arm "k26=$k26/train.json")
  local reports=(--arm "bar=$out/bar.json" --arm "k26=$out/k26.json")
  local exits=() parents=(--parent k26=bar)
  local pairs=(--pair t24:bar --pair t24:k26 --pair t16:t24 --pair t08:t24 --pair t16:bar --pair t08:bar)
  local exclusions=(--exclude "$bar_checkpoint/replay_dev32.json")
  local matched=${BAR_BUDGET_CHECKPOINT:-}
  if [[ -n $matched ]]; then
    check_matched_bar "$matched"
    arms+=(--arm "bar_budget=$matched/train.json")
    reports+=(--arm "bar_budget=$out/bar_budget.json")
    pairs+=(--pair t24:bar_budget)
    exclusions+=(--exclude "$matched/replay_dev32.json")
  fi
  for path in "$k26/replay_dev32.json" "$root/tree/dev32"/depth_*.json "$@"; do
    if [[ -f $path ]]; then exclusions+=(--exclude "$path");
    elif [[ $path != "$root/tree/dev32/depth_*.json" ]]; then
      echo "Missing exclusion $path" >&2; return 1
    fi
  done
  for depth in 08 16 24; do
    label=t$depth
    arms+=(--arm "$label=$k34/train.json")
    reports+=(--arm "$label=$out/tree/depth_$depth.json")
    exits+=(--exit-depth "$label=$((10#$depth))")
    parents+=(--parent "$label=k26")
  done
  mkdir -p "$out"
  exec 9>"$out/.confirm.lock"
  flock -n 9
  call robomimic_measurements freeze --seed-start "$confirm_seeds" --count "$count" --check-existing \
    "${exclusions[@]}" "${arms[@]}" "${exits[@]}" "${parents[@]}" "${pairs[@]}" --out "$out/plan.json"
  if [[ ${FREEZE_ONLY:-0} == 1 ]]; then return; fi
  if ! status "$out/bar.json"; then
    call robomimic_can_bar_eval --run "$bar_checkpoint" --seed-start "$confirm_seeds" --count "$count" --device "$dev" --out "$out/bar.json"
  fi
  verify_confirm "$out" bar "$out/bar.json"
  if [[ -n $matched ]]; then
    if ! status "$out/bar_budget.json"; then
      call robomimic_can_bar_eval --run "$matched" --seed-start "$confirm_seeds" --count "$count" --device "$dev" --out "$out/bar_budget.json"
    fi
    verify_confirm "$out" bar_budget "$out/bar_budget.json"
  fi
  if ! status "$out/k26.json"; then
    call robomimic_square_tree evaluate --run "$k26" --reference "$out/bar.json" --count "$count" --device "$dev" --out "$out/k26.json"
  fi
  verify_confirm "$out" k26 "$out/k26.json" --reference "$out/bar.json"
  local pending=(24)
  local needs_rollout=0
  for depth in 08 16 24; do
    if status "$out/tree/depth_$depth.json"; then
      verify_confirm "$out" "t$depth" "$out/tree/depth_$depth.json" --reference "$out/k26.json"
    else
      needs_rollout=1
      if [[ $depth != 24 ]]; then pending+=("$((10#$depth))"); fi
    fi
  done
  if (( needs_rollout )); then
    call robomimic_square_tree_exits evaluate --run "$k34" --reference "$out/k26.json" \
      --count "$count" --depths "${pending[@]}" --device "$dev" --out "$out/tree"
  fi
  if [[ ! -f "$out/results/results.md" ]]; then
    call robomimic_measurements analyze --plan "$out/plan.json" "${reports[@]}" --out "$out/results"
  fi
}
verify_confirm() {
  local out=$1 label=$2 report=$3
  shift 3
  call robomimic_measurements verify --plan "$out/plan.json" --label "$label" --report "$report" "$@"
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
  bar-transport-pilot) transport_bar_pilot ;;
  bar-budget)
    admitted_bar
    target=$(matched_bar_step)
    dest=$root/bar_matched_$target
    match=$dest/checkpoints/step_$(printf '%06d' "$target")
    if ! status "$dest/train.json"; then
      bar "$target" "$bar_checkpoint" "${BAR_LR_CONTINUE:-3e-5}" "$dest"
    fi
    check_matched_bar "$match" ;;
  bar-tail)
    if [[ $task != lift || ${bar_checkpoint##*/} != step_016000 ]]; then
      echo "The Lift tail ablation starts both arms from the exact BAR step_016000" >&2
      exit 2
    fi
    base=$root/lift_tail_20k
    for mode in complete padded; do
      extra=()
      if [[ $mode == padded ]]; then extra+=(--include-tail-windows); fi
      if ! status "$base/$mode/train.json"; then
        bar 20000 "$bar_checkpoint" "${BAR_LR_CONTINUE:-3e-5}" "$base/$mode" "${extra[@]}"
      fi
    done
    complete=$base/complete/checkpoints/step_020000
    padded=$base/padded/checkpoints/step_020000
    if [[ ! -e $base/result ]]; then
      call robomimic_measurements analyze --arm "complete=$complete/replay_dev32.json" \
        --arm "padded=$padded/replay_dev32.json" --train "complete=$complete/train.json" \
        --train "padded=$padded/train.json" --pair padded:complete --out "$base/result"
    fi ;;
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
  confirm)
    case "$arm" in
      both) confirm_both ;;
      tree) confirm_tree "${@:5}" ;;
      *) exit 2 ;;
    esac ;;
  *) exit 2 ;;
esac
