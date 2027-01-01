#!/usr/bin/env bash
set -euo pipefail
avla=/home/malinin_aa/Adaptive_VLA
out=/avla_right7_runs
code="$avla/reports/cobot_right7_2027-01-01"
role=$1
case "$role" in bar) selected=train.json;; tree) selected=joint.json;; *) exit 2;; esac
exec >>"$out/queue-$role.log" 2>&1
printf 'Waiting for Stack Cans %s validation and release at %s\n' "$role" "$(date -Is)"
until [[ -s "$out/stack_cans/$role/$selected" ]]; do
  if (( SECONDS >= 86400 )); then echo "Stack Cans selection not published after 24h"; exit 1; fi
  sleep 45
done
bash "$code/release_code/experiments/real_robot/finish_right7_dev.sh" stack_cans "$role"
printf 'Starting Green Beans %s at %s\n' "$role" "$(date -Is)"
bash "$code/train_code/launch_nvme1.sh" pick_place_green_beans "$role"
bash "$code/release_code/experiments/real_robot/finish_right7_dev.sh" pick_place_green_beans "$role"
