#!/usr/bin/env bash
# Finalize the task on the frozen dev split only. No ROS or physical output.
set -euo pipefail
umask 077
avla=${AVLA_DATA_ROOT:-/home/malinin_aa/Adaptive_VLA}
code=${RIGHT7_CODE:-"$avla/reports/cobot_right7_2027-01-01/release_code"}
runs=${RIGHT7_RUNS:-/avla_right7_runs}
py=${PIPER_V3_PYTHON:-"$avla/data/robomimic/can_ph_v15/venv/bin/python"}
cd "$code"
task=$1
phase=$2
sq="$avla/reports/cobot_square_18k_2026-12-29"
prepared="$avla/reports/cobot_tree_preparation_2026-12-29"
base="$avla/data/robomimic/can_ph_v15/a100_vlm"
dir="$runs/$task"
export PYTHONPATH="$PWD:$PWD/generated:$avla:$avla/experiments:$avla/third_party/actioncodec:$sq/stack_cans/wandb_sdk"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case "$task" in
  stack_cans)
    old="$sq/stack_cans"
    root="$old/data/stack_cans_444fe7d/raw"
    inputs="$old/inputs"
    legacy_bar="$old/bar_stack_101"
    reviewed="$prepared/stack_cans/reviewed"
    extras=(--detection "$avla/reports/cobot_intent_stack_2027-01-01/all_changes.json")
    ;;
  pick_place_green_beans)
    old="$sq/green_h100_direct"
    root="$old/inputs/green_input_persistent/episodes"
    inputs="$old/inputs/green_small/pick_place_green_beans"
    legacy_bar="$old/bar_green_101"
    reviewed="$prepared/green_beans/reviewed"
    extras=(--train-exclusions reports/cobot_grip_audit_2026-12-29/green_beans_tree_train_exclusions.json
            --label-report "$reviewed/report.json")
    ;;
  *) exit 2 ;;
esac
mkdir -p "$dir"
exec 9>"$dir/dev-$phase.lock"
flock -n 9
exec >>"$dir/dev-$phase.log" 2>&1
echo "Starting $task $phase at $(date -Is)"
split="$inputs/split.json"
events="$reviewed/dev_events_with_hold.json"
common=(--root "$root" --split "$split" --base "$base" --tree-run "$dir/tree"
        --events "$events" --device cuda:0)
audit=(--bar-run "$dir/bar" --tree-bar-run "$legacy_bar" --codec-run "$inputs/codec_101")
case "$phase" in
  bar)
    test -s "$dir/bar/train.json"
    "$py" -u -m experiments.real_robot.right7_dev_audit "${common[@]}" "${audit[@]}" \
      --exit bar --out "$dir/audit_BAR.json"
    ;;
  tree)
    test -s "$dir/tree/joint.json"
    "$py" -u -m experiments.real_robot.grip_refit_cache "${common[@]}" --bar-run "$legacy_bar" \
      --review reports/cobot_grip_audit_2026-12-29/audit_manifest.json --labels "$reviewed/labels.json" \
      "${extras[@]}" --out "$dir/grip_features"
    wb=()
    if [[ -s "$inputs/wandb.json" ]]; then wb+=(--wandb "$inputs/wandb.json"); fi
    "$py" -u -m experiments.real_robot.grip_refit "$dir/grip_features" "$dir/grip_fit" "${wb[@]}"
    "$py" -u -m experiments.real_robot.grip_refit_smoke --base "$base" --bar-run "$legacy_bar" \
      --tree-run "$dir/tree" --root "$root" --split "$split" --fit "$dir/grip_fit" \
      --events "$events" --out "$dir/grip_rpc_smoke.json"
    for exit_name in L8 L16 L24; do
      "$py" -u -m experiments.real_robot.right7_dev_audit "${common[@]}" "${audit[@]}" \
        --grip-fit "$dir/grip_fit" --exit "$exit_name" --out "$dir/audit_$exit_name.json"
    done
    mkdir "$dir/artifacts"
    for model in L8-right7 L16-right7; do
      "$py" -m experiments.real_robot.stack_policy "$model" "$dir/grip_fit" "$dir/tree" \
        "$dir/artifacts/$model.safetensors" >"$dir/artifacts/.$model.json"
      mv "$dir/artifacts/.$model.json" "$dir/artifacts/$model.json"
    done
    if [[ "$task" == stack_cans ]]; then
      rpc_tmp=$(mktemp -d "$dir/.sequential-rpc.XXXXXX")
      export PIPER_TOKEN_FILE="$rpc_tmp/token" PIPER_PORT=50236
      export PIPER_V3_PYTHON="$py" PIPER_V3_PROTO_DIR="$PWD/generated"
      export ARTIFACT_DIR="$dir/artifacts" TREE_RUN="$dir/tree" BAR_RUN="$legacy_bar"
      export SPLIT="$split" BASE="$base" ROBOT_TASK="$task"
      "$py" -c 'import secrets; print(secrets.token_urlsafe(48))' >"$PIPER_TOKEN_FILE"
      bash experiments/real_robot/run_stack_cans.sh server L8-right7 >"$dir/sequential_server.log" 2>&1 &
      rpc_pid=$!
      cleanup_rpc() {
        kill "$rpc_pid" 2>/dev/null || true
        wait "$rpc_pid" 2>/dev/null || true
        unlink "$PIPER_TOKEN_FILE"
        rmdir "$rpc_tmp"
      }
      trap cleanup_rpc EXIT
      for ((i=0; i<240; i++)); do
        kill -0 "$rpc_pid"
        if grep -q 'ready on' "$dir/sequential_server.log"; then break; fi
        sleep 1
      done
      "$py" -u -m experiments.real_robot.stack_sequential_replay --root "$root" --split "$split" \
        --candidate "$ARTIFACT_DIR/L8-right7.json" --port "$PIPER_PORT" --token-file "$PIPER_TOKEN_FILE" \
        --out "$dir/sequential_dev"
    fi
    ;;
  *) exit 2 ;;
esac

if [[ -s "$dir/audit_BAR.json" && -s "$dir/audit_L8.json" && -s "$dir/audit_L16.json" && -s "$dir/audit_L24.json" ]]; then
    flock "$dir/.audit-summary.lock" "$py" -m experiments.real_robot.right7_summary "$dir"
fi
echo "Finished $task $phase at $(date -Is)"
