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
gpu_uuid=$(nvidia-smi --id="${TREE_GPU_INDEX:-0}" --query-gpu=uuid --format=csv,noheader)
[[ "$gpu_uuid" =~ ^GPU-[a-f0-9-]+$ ]]
export CUDA_VISIBLE_DEVICES="$gpu_uuid"
printf 'Queue maps CUDA cuda:0 to %s\n' "$gpu_uuid"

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
        gpu=$(nvidia-smi --id="$gpu_uuid" --query-gpu=memory.free --format=csv,noheader,nounits)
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
                "$episodes" "$split" "$base" "$codec" "$directory" --device cuda:0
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
            --batch-size 1 --accumulation 8 --dev-count 128 --device cuda:0 "${extra[@]}" "$@"
    ) 8>"$out/.evaluation-gpu.lock"
}

replay_gpu() {
    local target=$1
    shift
    [[ ! -s "$target" ]] || return 0
    (
        flock 8
        wait_gpu
        "$python" -u -m experiments.real_robot.offline "$episodes" "$split" --partition dev \
            --device cuda:0 --base "$base" --codec-run "$codec" \
            --grip-events "$reviewed/dev_events_with_hold.json" --out "$target" "$@"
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
    wait_file "$out/tree_integration_20000/joint.json"
    train_tree "$bar" "$out/tree_full" --schedule "$out/full_schedule.json" \
        --final-steps 48000 --warmup 1000 --joint-steps 24000
    replay_dir="$out/full_dev"
    mkdir -p "$replay_dir"
    if [[ ! -s "$replay_dir/hold.json" ]]; then
        "$python" -u -m experiments.real_robot.offline "$episodes" "$split" --partition dev \
            --policy hold --device cpu --out "$replay_dir/hold.json"
    fi
    replay_gpu "$replay_dir/bar.json" --policy bar --bar-run "$bar"
    replay_gpu "$replay_dir/tree_final_only_L24.json" --policy tree --bar-run "$bar" \
        --tree-run "$out/tree_full" --stage final_only --depth 24 --labels "$reviewed/labels.json"
    for depth in 8 16 24; do
        replay_gpu "$replay_dir/tree_L$depth.json" --policy tree --bar-run "$bar" \
            --tree-run "$out/tree_full" --stage joint --depth "$depth" --labels "$reviewed/labels.json"
    done
    "$python" - "$replay_dir" <<'PY'
import json
from pathlib import Path
import sys
from experiments.real_robot.resume import atomic_json
root = Path(sys.argv[1])
names = ("hold", "bar", "tree_final_only_L24", "tree_L8", "tree_L16", "tree_L24")
reports = {name: json.loads((root / f"{name}.json").read_text()) for name in names}
for name, stage, depth in (("tree_final_only_L24", "final_only", 24), ("tree_L8", "joint", 8),
                           ("tree_L16", "joint", 16), ("tree_L24", "joint", 24)):
    report = reports[name]
    if report["policy"] != "tree" or (report["paths_verified"]["stage"], report["paths_verified"]["depth"]) != (stage, depth):
        raise ValueError(f"Unexpected stage or depth in {name}")
fields = ("evaluation_bank_sha256", "split_sha256", "windows", "partition", "horizon", "execute",
          "motion_rad_per_command")
values = {tuple(row[key] for key in fields) for row in reports.values()}
if len(values) != 1:
    raise ValueError("Full dev replay used different observations or movement masks")
atomic_json(root / "summary.json", dict(zip(fields, next(iter(values)), strict=True),
                                        policies={name: row["metrics"] for name, row in reports.items()}))
PY
    printf '%s selected BAR, full Tree and paired dev completed\n' "$(date -Is)"
    exit 0
fi

printf '%s waiting for BAR 5000 / 10000 / 20000\n' "$(date -Is)"

if [[ ! -s "$out/bar_5000_errors.json" ]]; then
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
fi

if [[ ! -s "$out/bar_10000_offline.json" ]]; then
    bar10="$out/bar_milestones/step_010000"
    seal "$bar10"
    replay_gpu "$out/bar_10000_offline.json" --policy bar --bar-run "$bar10"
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
