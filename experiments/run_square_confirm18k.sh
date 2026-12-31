#!/usr/bin/env bash
# Run on a single visible H100, after sourcing the dev64 renderer and Python environment.
set -euo pipefail
if [[ $# -ne 5 ]]; then
    echo "Usage: $0 PYTHON EXPERIMENTS BASE EXTENSION_ROOT FROZEN_BANK_DIR" >&2
    exit 2
fi
python=$1
experiments=$2
base=$3
extension=$4
out=$5
bank=$out/bank.json
exec 9>"$out/.confirm.lock"
flock -n 9
"$python" -u - "$out" "$base" "$extension" <<'PY'
import json
from pathlib import Path
import sys
from robomimic_can_replay import sha256
from tree_ablation_square import require_renderer
from robomimic_measurements import start_keys

out, base, extension = map(Path, sys.argv[1:])
plan = json.loads((out / "analysis_plan.json").read_text())
bank = json.loads((out / "bank.json").read_text())
if (sha256(out / "bank.json") != plan["bank_sha256"] or plan["budget_updates"] != 18000
        or plan["training_seeds"] != [101, 102, 103] or plan["common_physical_starts"] != 1024
        or (plan["primary_exit_depth"], plan["secondary_exit_depth"]) != (24, 16)
        or plan["bootstrap_draws"] != 20000 or len(bank["rows"]) != 1024
        or len({row["state_sha256"] for row in bank["rows"]}) != 1024
        or len({row["seed"] for row in bank["rows"]}) != 1024
        or sha256(base / "train.json") != bank["bar"]["train_sha256"]
        or sha256(base / "bar_weights.pt") != bank["bar"]["weights_sha256"]):
    raise ValueError("Unexpected bank, base BAR or independent analysis plan")
require_renderer(bank)
start_keys(bank["rows"], True)
for seed in plan["training_seeds"]:
    path = extension / f"seed_{seed}" / "step_18000"
    pilot = json.loads((path / "pilot.json").read_text())
    if (pilot["seed"], pilot["updates"], pilot["status"], pilot["matched_readout"]) != (seed, 18000, "completed", True):
        raise ValueError(f"Invalid continuation at {path}")
    for arm in ("parents_attn24", "progressive_flat_attn24"):
        if sha256(path / (arm + ".pt")) != pilot[arm]["weights_sha256"]:
            raise ValueError(f"Invalid weights for seed {seed} and arm {arm}")
    print("Verified", seed, sha256(path / "pilot.json"))
print("Frozen confirm bank verified", plan["bank_sha256"])
PY
evaluate_seed() {
    local seed=$1 depth run pilot
    run="$out/seed_$seed"
    pilot="$extension/seed_$seed/step_18000"
    mkdir -p "$run"
    exec >>"$run/worker.log" 2>&1
    trap 'echo "$(date -Iseconds) failed line $LINENO"' ERR
    for depth in 24 16; do
        local d="$run/L$depth"
        local args=(--pilot "$pilot" --base "$base" --bank "$bank" --device cuda:0 --depths "$depth")
        echo "$(date -Iseconds) start seed $seed L$depth"
        if [[ ! -s "$d/aa/aa.json" ]]; then
            "$python" -u "$experiments/square_progressive_flat_eval.py" "${args[@]}" --audit --count 16 --out "$d/aa"
        fi
        if [[ ! -s "$d/sr/summary.json" ]]; then
            "$python" -u "$experiments/square_progressive_flat_eval.py" "${args[@]}" --aa "$d/aa/aa.json" --count 1024 --out "$d/sr"
        fi
        echo "$(date -Iseconds) finished seed $seed L$depth"
    done
}
workers=()
for seed in 101 102 103; do
    evaluate_seed "$seed" &
    workers+=("$!")
done
status=0
for pid in "${workers[@]}"; do
    wait "$pid" || status=1
done
if (( status != 0 )); then exit 1; fi
interaction=()
for depth in 24 16; do
    tree=("$out"/seed_{101,102,103}/L"$depth"/sr/parents_attn24_L"${depth}"_sr.json)
    flat=("$out"/seed_{101,102,103}/L"$depth"/sr/progressive_flat_attn24_L"${depth}"_sr.json)
    "$python" "$experiments/square_final_summary.py" matched-depth --count 1024 --tree "${tree[@]}" \
        --flat "${flat[@]}" --out "$out/three_seed_L$depth.json"
    interaction+=("--tree$depth" "${tree[@]}" "--flat$depth" "${flat[@]}")
done
"$python" "$experiments/square_final_summary.py" depth-interaction --count 1024 "${interaction[@]}" \
    --out "$out/exploratory_depth_interaction.json"
echo "$(date -Iseconds) finished all seeds"
