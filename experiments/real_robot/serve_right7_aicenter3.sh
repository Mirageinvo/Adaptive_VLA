#!/usr/bin/env bash
# Run inside the model container with the existing data and final-run volume mounted.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
data_root=${AVLA_DATA_ROOT:-/home/malinin_aa/Adaptive_VLA}
runs=${RIGHT7_RUNS:-/avla_right7_runs}
export PIPER_V3_PYTHON=${PIPER_V3_PYTHON:-"$data_root/data/robomimic/can_ph_v15/venv/bin/python"}
export PYTHONPATH="$data_root/experiments:$data_root/third_party/actioncodec${PYTHONPATH:+:$PYTHONPATH}"
task=${ROBOT_TASK:-stack_cans}
inputs="$data_root/reports/cobot_square_18k_2026-12-29"
case "$task" in
    stack_cans)
        export SPLIT="$inputs/stack_cans/inputs/split.json" BAR_RUN="$inputs/stack_cans/bar_stack_101"
        ;;
    pick_place_green_beans)
        export SPLIT="$inputs/green_h100_direct/inputs/green_small/pick_place_green_beans/split.json"
        export BAR_RUN="$inputs/green_h100_direct/bar_green_101"
        ;;
    *) echo "Unsupported task $task" >&2; exit 2 ;;
esac
export ROBOT_TASK="$task"
export BASE="$data_root/data/robomimic/can_ph_v15/a100_vlm"
export TREE_RUN="$runs/$task/tree" ARTIFACT_DIR="$runs/$task/artifacts"
bash experiments/real_robot/run_piper_v3.sh proto
exec bash experiments/real_robot/run_stack_cans.sh server "${1:-L8-right7}"
