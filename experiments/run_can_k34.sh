#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
can=data/robomimic/can_ph_v15
py=$can/venv/bin/python
mode=${1:?tree or flat}
out=${2:?fresh output folder}
case "$mode" in
 tree) head=parents_attn24; ref=$can/can_tree_36k_fresh256.PSjQli/tree.json ;;
 flat) head=flat_attn24; ref=$can/can_flat_24k_36k_fresh256.aDfKAR/flat_036000.json ;;
 *) exit 2 ;;
esac
source_run=$can/bar_can_tree_flat_night.pfNtQX/long/$head/checkpoints/step_036000
dev=${DEVICE:-cuda:0}
export HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
runner=experiments/robomimic_square_tree_exits.py
"$py" -u "$runner" train --source "$source_run" --out "$out/train" --device "$dev" \
    --warm-updates 500 --main-updates 4000 --checkpoint-steps 1000 2000
"$py" -u "$runner" evaluate --run "$out/train" --out "$out/eval" --device "$dev" --reference "$ref" --count 256
