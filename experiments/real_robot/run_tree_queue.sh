#!/usr/bin/env bash
# Queue each stage against the exact BAR checkpoint selected for that stage.
set -euo pipefail

if [[ $# -lt 9 || $# -gt 10 ]]; then
    echo "Usage: $0 PYTHON EPISODES SPLIT BASE CODEC_RUN BAR_RUN REVIEWED OUT W&B_CONFIG [TRAIN_EXCLUSIONS]" >&2
    exit 2
fi
python=$1
episodes=$2
split=$3
base=$4
codec=$5
bar=$6
reviewed=$7
out=$8
wandb=$9
exclusions=${10:-}

section=$(printenv TREE_QUEUE_STAGE || printf diagnostics)
case "$section" in diagnostics|full) ;; *) exit 2 ;; esac
mkdir -p "$out"
exec 9>"$out/.tree-queue-$section.lock"
flock -n 9
exec >>"$out/queue_$section.log" 2>&1
trap 'printf "%s failed at line %s\n" "$(date -Is)" "$LINENO"' ERR
deadline=$((SECONDS + 7 * 24 * 3600))

wait_file() {
    while [[ ! -s "$1" ]]; do
        if (( SECONDS >= deadline )); then
            echo "Timed out waiting for $1" >&2
            return 1
        fi
        sleep 45
    done
}

wait_gpu() {
    local gpu free
    while (( SECONDS < deadline )); do
        gpu=$(nvidia-smi --id="${TREE_GPU_INDEX:-0}" --query-gpu=memory.free --format=csv,noheader,nounits)
        read -r _ _ _ free _ _ < <(df -PB1 "$out" | tail -1)
        if (( gpu >= 35000 && free >= 38000000000 )); then
            return 0
        fi
        sleep 45
    done
    echo "Timed out waiting for GPU or checkpoint storage" >&2
    return 1
}

seal() {
    local directory=$1
    wait_file "$directory/capture.json"
    if [[ ! -s "$directory/train.json" ]]; then
        (
            flock 8
            wait_gpu
            "$python" -u -m experiments.real_robot.bar_milestones verify \
                "$episodes" "$split" "$base" "$codec" "$directory"
        ) 8>"$out/.evaluation-gpu.lock"
    fi
}

train_tree() {
    local source=$1 target=$2
    shift 2
    [[ ! -s "$target/joint.json" ]] || return 0
    local -a extra=()
    if [[ -n "$exclusions" ]]; then
        extra+=(--train-exclusions "$exclusions")
    fi
    if [[ -d "$target" ]]; then
        extra+=(--resume)
    fi
    (
        flock 8
        wait_gpu
        "$python" -u -m experiments.real_robot.tree "$episodes" "$split" \
            --bar-run "$source" --base "$base" --labels "$reviewed/labels.json" \
            --grip-report "$reviewed/report.json" --out "$target" --wandb-config "$wandb" \
            --batch-size 1 --accumulation 8 --dev-count 128 "${extra[@]}" "$@"
    ) 8>"$out/.evaluation-gpu.lock"
}

test -s "$split"
test -d "$episodes"
test -s "$reviewed/labels.json"
test -s "$reviewed/report.json"
test -s "$reviewed/dev_events_with_hold.json"
test -s "$out/full_schedule.json"
if [[ -n "$exclusions" ]]; then test -s "$exclusions"; fi
if [[ "$section" == full ]]; then
    printf '%s waiting for selected BAR\n' "$(date -Is)"
    wait_file "$bar/train.json"
    train_tree "$bar" "$out/tree_full" --schedule "$out/full_schedule.json" \
        --final-steps 48000 --warmup 1000 --joint-steps 24000
    printf '%s selected BAR and full Tree completed\n' "$(date -Is)"
    exit 0
fi

printf '%s waiting for BAR 5000 / 10000 / 20000\n' "$(date -Is)"

wait_file "$out/bar_milestones/step_005000/capture.json"
"$python" - "$out/bar_milestones/step_005000/capture.json" "$out/bar_5000_errors.json" <<'PY'
import json
from pathlib import Path
import sys
from experiments.real_robot.resume import atomic_json
path, out = map(Path, sys.argv[1:])
capture = json.loads(path.read_text())
atomic_json(out, capture["evaluation"])
PY

bar10="$out/bar_milestones/step_010000"
seal "$bar10"
if [[ ! -s "$out/bar_10000_offline.json" ]]; then
    (
        flock 8
        wait_gpu
        "$python" -u -m experiments.real_robot.offline "$episodes" "$split" --policy bar \
            --bar-run "$bar10" --base "$base" --codec-run "$codec" \
            --grip-events "$reviewed/dev_events_with_hold.json" --out "$out/bar_10000_offline.json"
    ) 8>"$out/.evaluation-gpu.lock"
fi

bar20="$out/bar_milestones/step_020000"
seal "$bar20"
pilot="$out/tree_integration_20000"
if [[ ! -d "$pilot" ]]; then
    train_tree "$bar20" "$pilot" --pilot --pause-after-validation 100 \
        --final-steps 500 --warmup 100 --joint-steps 400 --eval-every 100
    test -s "$pilot/final_only_eval_000100.json"
    test -s "$pilot/training_state.pt"
fi
train_tree "$bar20" "$pilot" --pilot \
    --final-steps 500 --warmup 100 --joint-steps 400 --eval-every 100
printf '%s BAR diagnostics and integration pilot completed\n' "$(date -Is)"
