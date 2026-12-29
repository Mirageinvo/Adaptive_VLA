#!/usr/bin/env bash
# Evaluate each published matched checkpoint on the same registered dev bank.
set -euo pipefail

if [[ $# -lt 8 ]]; then
    echo "Usage: $0 PYTHON EXPERIMENTS BASE BANK PILOT4500 CONTINUATION OUT DEVICE [04500 09000 13500 18000]" >&2
    exit 2
fi
python=$1
experiments=$2
base=$3
bank=$4
pilot4500=$5
continuation=$6
out=$7
device=$8
shift 8
if [[ $# -eq 0 ]]; then
    set -- 04500 09000 13500 18000
fi
mkdir -p "$out"
exec 9>"$out/.queue.lock"
flock -n 9

for budget in "$@"; do
    case "$budget" in
        04500|09000|13500|18000) ;;
        *) echo "Unknown checkpoint budget: $budget" >&2; exit 2 ;;
    esac
    pilot="$continuation/step_$budget"
    if [[ "$budget" == 04500 ]]; then
        pilot=$pilot4500
    fi
    while [[ ! -s "$pilot/pilot.json" ]]; do sleep 45; done
    mark="$out/step_$budget"
    args=(--pilot "$pilot" --base "$base" --bank "$bank" --device "$device" --depths 16 24)
    if [[ ! -s "$mark/aa/aa.json" ]]; then
        "$python" -u "$experiments/square_progressive_flat_eval.py" "${args[@]}" --audit --count 16 --out "$mark/aa"
    fi
    if [[ ! -s "$mark/dev64/summary.json" ]]; then
        "$python" -u "$experiments/square_progressive_flat_eval.py" "${args[@]}" \
            --aa "$mark/aa/aa.json" --count 64 --out "$mark/dev64"
    fi
done
