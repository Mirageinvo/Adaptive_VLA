#!/usr/bin/env bash
set -euo pipefail
task=${1:?can or lift}
out=${2:?fresh timing or reference report}
shift 2
device=${DEVICE:-cuda:0}
code=${CODE_DIR:-experiments}
py=data/robomimic/can_ph_v15/venv/bin/python
export PYTHONPATH="$PWD/$code" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=2
case "$task" in
  can)
    dir=data/robomimic/can_ph_v15/can_bar28_tail_compare_32k/padded_matched_52500
    bar=$dir/bar/checkpoints/step_052500
    tree=$dir/tree/checkpoints/step_016000
    bar_report=$dir/bar_fresh256.json
    tree_report=$dir/k26_fresh256.json
    exits=$dir/k34_fresh256
    ;;
  lift)
    dir=data/robomimic/lift_ph_v15/lift_padded20_main
    reports=$dir/confirm_rgb_shared_20261221
    test -s "$reports/paired/paired.csv"
    bar=$dir/bar_matched_40500/checkpoints/step_040500
    tree=$dir/tree/checkpoints/step_016000
    bar_report=$reports/bar_budget.json
    tree_report=$reports/tree26.json
    exits=$reports/tree
    dir=$dir/tree
    ;;
  *) exit 2 ;;
esac
"$py" -u "$code/robomimic_policy_latency.py" \
    --arm bar "$bar" "$bar_report" --arm tree26 "$tree" "$tree_report" \
    --arm tree8 "$dir/k34" "$exits/depth_08.json" --arm tree16 "$dir/k34" "$exits/depth_16.json" \
    --arm tree24 "$dir/k34" "$exits/depth_24.json" --device "$device" --rounds 3 --warmup 8 --seed 101 \
    --out "$out" "$@"
