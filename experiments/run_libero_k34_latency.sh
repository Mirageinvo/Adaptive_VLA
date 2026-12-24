#!/usr/bin/env bash
# Run from the GPU host so pmon can see workloads outside the container.
set -euo pipefail

here=$(cd -- "$(dirname -- "$0")" && pwd)
main=${ADAPTIVE_VLA_MAIN:-$HOME/Adaptive_VLA}
archive=${LIBERO_MODEL_CHECKOUT:-$HOME/.avla_k34_bank_9e3274f}
container=${AVLA_CONTAINER:-avla_malinin_aa}
out=$main/reports/k34_k33_confirm500_run
device=${DEVICE:-cuda:1}
seed=${TIMING_SEED:-0}
idle_pid=${1:-}
[[ $device =~ ^cuda:[0-9]+$ && $# -le 1 ]] || { echo 'Expected an explicit CUDA device and at most one host PID' >&2; exit 2; }
if [[ -n $idle_pid && ! $idle_pid =~ ^[1-9][0-9]*$ ]]; then
    echo 'Expected the positive host PID of an idle CUDA context' >&2
    exit 2
fi
if [[ ${EXCLUSIVE_TIMING_REPEAT:-0} == 1 && -n $idle_pid ]]; then
    echo 'An exclusive repeat requires a GPU with no other CUDA contexts' >&2
    exit 2
fi
if [[ ${SHARED_TIMING:-0} == 1 && ( ${EXCLUSIVE_TIMING_REPEAT:-0} == 1 || -n $idle_pid ) ]]; then
    echo 'Shared timing cannot use exclusive or idle-PID admission' >&2
    exit 2
fi
test -s "$out/plan.json"
test -s "$out/summary.json"

args=()
if [[ -n $idle_pid ]]; then
    pmon_log=$(mktemp "$out/latency_pmon.XXXXXX.log")
    stdbuf -oL nvidia-smi pmon -i "${device#cuda:}" -s u -d 1 -o T > "$pmon_log" 2>&1 &
    profiler=$!
    stop_profiler() {
        kill "$profiler" 2>/dev/null || true
        wait "$profiler" 2>/dev/null || true
    }
    trap stop_profiler EXIT
    args=(--allow-idle-pid "$idle_pid" --idle-profiler-log "$pmon_log")
fi
if [[ ${EXCLUSIVE_TIMING_REPEAT:-0} == 1 ]]; then
    args+=(--exclusive-repeat)
fi
if [[ ${SHARED_TIMING:-0} == 1 ]]; then
    args+=(--shared-gpu)
fi

docker exec -w "$archive" -e PYTHONDONTWRITEBYTECODE=1 \
    -e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 \
    "$container" sh -c 'export PYTHONPATH="$HOME/LIBERO${PYTHONPATH:+:$PYTHONPATH}"; exec python3 -u "$@"' sh \
    "$here/run_libero_k34_latency.py" --model-checkout "$archive" \
    --out "$out" --device "$device" --timing-seed "$seed" "${args[@]}"
