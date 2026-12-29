#!/bin/bash
# After recipe SFT: pilot 0-100 on selected snap_*.pt (rollout selection).
# Usage: launch_snap_pilots.sh RUN_DIR UPDATES...
# Example: launch_snap_pilots.sh /tmp/.../flat24_s0_lr3e5_t2 500 2000 4000 8000
set -u
RUN_DIR=$1; shift
UPDATES=("$@")
E=/datasets/labuser/eval10k; R=$E/repo/Adaptive_VLA
EVAL=/tmp/labuser/calvin_eval; LOG=$E/calvin_tree/sft/logs
CKPT=$E/pin/bf16_from0/pins/step_10000/last.ckpt
CFG=$R/third_party/actioncodec/config/train/bar_calvin_restart_s0_h100_1gpu.yaml
DS=/datasets/labuser/calvin_full/task_D_D/task_D_D
CODEC=/datasets/labuser/checkpoints/codec/rvq_posttrain_s0/best/model
BANK=$E/calvin_tree/bank/bank.json
PREP=$E/calvin_tree/sft/prep
SHA=0a4b00251207dae2ae7474ced6385820123e727eeebfdc7265dd2257563eed44
tag=$(basename "$RUN_DIR")
mode=${tag%%_s*}
mkdir -p "$LOG"
cd $R/calvin_hicora/tree
for u in "${UPDATES[@]}"; do
  w=$RUN_DIR/snap_${u}.pt
  [ -f "$w" ] || { echo "missing $w"; continue; }
  o=$EVAL/${tag}_snap${u}_pilot100
  mkdir -p "$o"
  echo "[snap] $(date -u +%FT%T) $tag snap_$u" | tee -a $LOG/eval_snap_pilots.log
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$R/third_party/actioncodec HF_HOME=/datasets/labuser/hf_cache HF_HUB_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    $E/venv/bin/python -X faulthandler -u calvin_eval.py --bank $BANK --policy k_sft --k-mode $mode \
    --k-weights $w --k-prep $PREP --ckpt $CKPT --ckpt-sha256 $SHA --config $CFG --dataset $DS --codec $CODEC \
    --start 0 --end 100 --out $o > $LOG/eval_${tag}_snap${u}_pilot100.log 2>&1
  echo "[snap] $(date -u +%FT%T) done snap_$u exit $?" | tee -a $LOG/eval_snap_pilots.log
done
