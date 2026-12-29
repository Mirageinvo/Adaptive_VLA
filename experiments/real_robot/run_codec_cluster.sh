#!/usr/bin/env bash
# Download, audit and train the right-arm codec on one cluster.
set -euo pipefail

if [[ $# != 4 ]]; then
    echo "Usage: bash run_codec_cluster.sh PROJECT RUN_DIR PYTHON GPU_INDEX" >&2
    exit 2
fi
project=$1
run=$2
python=$3
gpu=$4
mkdir -p "$run"
exec 9>"$run/queue.lock"
flock -n 9
trap 'result=$?; printf "%s exit=%s\n" "$(date -Is)" "$result" > "$run/status.txt"' EXIT
printf "%s running\n" "$(date -Is)" > "$run/status.txt"

cd "$project"
export PYTHONPATH="$run/code:$project:$project/experiments:$project/third_party/actioncodec"
export HF_HOME="$run/hf_cache" HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE CUDA_VISIBLE_DEVICES

prepare_cobot_dataset() {
    local task=$1 revision=$2 dataset_dir=$3 folder=$4 validation_count=$5
    local work="$run/$task" root="$run/data/$dataset_dir"
    mkdir -p "$work"
    if [[ ! -s "$work/audit.json" ]]; then
        "$python" -u -m experiments.real_robot.download "$task" --dest "$run/data" --revision "$revision" --workers 8
        "$python" -u -m experiments.real_robot.data audit "$root/$folder" --task "$task" \
            --hub-tree "$root/hub-tree.json" --revision "$revision" --all-frames --workers 3 \
            --out "$work/audit.json"
    fi
    if [[ ! -s "$work/split.json" ]]; then
        "$python" -u -m experiments.real_robot.data split "$work/audit.json" \
            --dev "$validation_count" --test "$validation_count" --seed 101 --out "$work/split.json"
    fi
}

train_cobot_codec() {
    local task=$1 dataset_dir=$2 folder=$3
    local work="$run/$task" root="$run/data/$dataset_dir"
    if [[ -s "$work/codec_101/train.json" ]]; then
        return
    fi
    if [[ -d "$work/codec_101" ]]; then
        echo "An incomplete codec run requires inspection: $work/codec_101" >&2
        return 1
    fi
    if [[ ! -e "$work/codec_schedule.json" ]]; then
        printf '%s\n' '{"steps":16000,"min_steps":8000,"eval_every":500,"patience":8,"min_delta":0.0005}' \
            > "$work/codec_schedule.json"
    fi
    echo "Waiting for GPU $gpu before $task"
    until memory_free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) \
        && (( memory_free >= 20000 )); do
        sleep 30
    done
    echo "$(date -Is) Training $task on GPU $gpu"
    CUDA_VISIBLE_DEVICES="$gpu" "$python" -u -m experiments.real_robot.codec "$root/$folder" "$work/split.json" \
        --steps 16000 --eval-every 500 --batch-size 16 --seed 101 --device cuda:0 --out "$work/codec_101" \
        > "$work/codec.log" 2>&1
}

green=pick_place_green_beans
cans=stack_cans
mkdir -p "$run/$green" "$run/$cans"

prepare_cobot_dataset "$green" 2bd6fc39d1687ecd85b84139c07a787128c42bd4 homasim_2bd6fc3 "$green" 20 \
    > "$run/$green/prepare.log" 2>&1 &
green_pid=$!
prepare_cobot_dataset "$cans" 444fe7d75b491de0a6e288340bf49e1bc75aad6b stack_cans_444fe7d raw 8 \
    > "$run/$cans/prepare.log" 2>&1 &
cans_pid=$!

result=0
if wait "$green_pid"; then
    train_cobot_codec "$green" homasim_2bd6fc3 "$green" || result=1
else
    echo "$green preparation failed. See $run/$green/prepare.log" >&2
    result=1
fi
if wait "$cans_pid"; then
    train_cobot_codec "$cans" stack_cans_444fe7d raw || result=1
else
    echo "$cans preparation failed. See $run/$cans/prepare.log" >&2
    result=1
fi
exit "$result"
