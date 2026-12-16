#!/usr/bin/env bash
# Same short recipe as Tree. Each phase is independently invocable.
set -euo pipefail
cd "$(dirname "$0")/.."
stage=${1:?stage}
sq=data/robomimic/square_ph_v15
py=data/robomimic/can_ph_v15/venv/bin/python
root=${2:?output folder}
base=$sq/tree_flat_40k_s101.FxD8B5/flat_attn24/checkpoints/step_016000
ref=$sq/fresh256_v100.47mNKN
dev=${DEVICE:-cuda:0}
export HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
exits() { "$py" -u experiments/robomimic_square_tree_exits.py "$@" --device "$dev"; }
case "$stage" in
 smoke)
    exits train --source "$base" --out "$root/smoke" --warm-updates 1 --main-updates 1 --val-windows 1
    exits evaluate --run "$root/smoke" --out "$root/smoke_eval" --reference "$ref/flat.json" --count 1 ;;
 joint|only)
    extra=()
    if [[ $stage == only ]]; then extra=(--control-of "$root/joint"); fi
    exits train --source "$base" --out "$root/$stage" --seed 101 --warm-updates 500 --main-updates 4000 \
      --eval-every 500 --val-windows 32 --accumulate 4 "${extra[@]}" ;;
 evaluate)
    for mode in joint only; do
      exits evaluate --run "$root/$mode" --out "$root/eval_$mode" --reference "$ref/flat.json" --count 256 --depths 24
    done ;;
 analyze)
    "$py" experiments/robomimic_square_factorial.py \
      --tree-joint "$sq/square_k34_4500_s101.58L6ur/train/train.json" "$sq/square_k34_4k_fresh256.Ja02Ax/depth_24.json" \
      --tree-only "$sq/square_k34_24only.5BHDFl/train/train.json" "$sq/square_k34_24only.5BHDFl/eval/depth_24.json" \
      --flat-joint "$root/joint/train.json" "$root/eval_joint/depth_24.json" \
      --flat-only "$root/only/train.json" "$root/eval_only/depth_24.json" --out "$root/factorial.json" ;;
 extend40)
    long=$sq/square_k34_40500_s101.bXKXBp
    exits evaluate --run "$long/train" --out "$root/long256" --reference "$ref/tree.json" --count 256 --prefix "$long/eval" ;;
 *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
