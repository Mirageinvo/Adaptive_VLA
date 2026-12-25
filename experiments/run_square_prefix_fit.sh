#!/usr/bin/env bash
# One independent fit. Run from the checkout root after review.
set -euo pipefail

if [[ $# != 5 ]]; then
    printf 'Usage: %s VARIANT SEED K26_CHECKPOINT OUT CUDA_DEVICE\n' "$0" >&2
    exit 2
fi
variant=$1
seed=$2
source_run=$3
output=$4
device=$5
if [[ "$seed" != 101 && "$seed" != 102 ]]; then
    printf 'Use training seed 101 or 102.\n' >&2
    exit 2
fi

mean=(--parent-feature level_mean)
uniform=(--temporal-geometry uniform)
prefix=(--prefix50)
weighted=(--prefix-weight 0.7)
case "$variant" in
    mean_prior05) options=("${mean[@]}" --visual-parent 0.5) ;;
    mean_prior00) options=("${mean[@]}" --visual-parent 0.0) ;;
    own_prior00) options=(--visual-parent 0.0) ;;
    mean_uniform) options=("${mean[@]}" "${uniform[@]}") ;;
    mean_prefix50) options=("${mean[@]}" "${prefix[@]}") ;;
    mean_prefix50_weighted) options=("${mean[@]}" "${prefix[@]}" "${weighted[@]}") ;;
    mean_prefix50_weighted_prior05) options=("${mean[@]}" "${prefix[@]}" "${weighted[@]}" --visual-parent 0.5) ;;
    flat_uniform) options=() ;;
    flat_prefix50) options=("${prefix[@]}") ;;
    flat_prefix50_weighted) options=("${prefix[@]}" "${weighted[@]}") ;;
    mix025) options=(--parent-mix 0.25 0.25) ;;
    mix025_learned) options=(--parent-mix 0.25 0.25 --learn-parent-mix) ;;
    mix00_05) options=(--parent-mix 0.0 0.5) ;;
    gated24) options=(--gated24) ;;
    residual24) options=(--residual24) ;;
    *)
        printf 'Unknown variant %s\n' "$variant" >&2
        exit 2
        ;;
esac

runner_python=${SQUARE_PYTHON:-python3}
"$runner_python" - "$source_run/train.json" "$variant" "$seed" <<'PY'
import json
from pathlib import Path
import sys

manifest, variant, seed = sys.argv[1:]
source = json.loads(Path(manifest).read_text())
mode = "flat_attn24" if variant.startswith("flat_") else "parents_attn24"
if (source["mode"], source["seed"], source["step"], source["status"]) != (mode, int(seed), 16000, "completed"):
    raise SystemExit("Expected a completed K-26 step 16000 checkpoint of the matching architecture and seed")
PY
runner=experiments/robomimic_square_tree_exits.py
common=(--source "$source_run" --seed "$seed" --out "$output" --device "$device")
settings=(--warm-updates 500 --main-updates 4000 --checkpoint-steps 2000 --val-windows 32)
if [[ "${SQUARE_SMOKE:-0}" == 1 ]]; then
    settings=(--warm-updates 2 --main-updates 2 --eval-every 2 --val-windows 2 --smoke-parity)
    "$runner_python" "$runner" train "${common[@]}" "${settings[@]}"         --accumulate 4 --warm-audit 1 --segment-metrics "${options[@]}"
    exec "$runner_python" "$runner" verify-smoke --run "$output"         --device "$device" --out "$output/reload_parity.json"
fi
exec "$runner_python" "$runner" train "${common[@]}" "${settings[@]}"     --accumulate 4 --warm-audit 1 --segment-metrics "${options[@]}"
