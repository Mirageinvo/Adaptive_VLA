#!/usr/bin/env bash
# Optional second stage, after Can replay. Use the same isolated environment.
set -euo pipefail
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project"
py=data/robomimic/can_ph_v15/venv/bin/python
if [[ "${1:-}" != "" && "${1:-}" != "--flash" ]] || [[ "$#" -gt 1 ]]; then
  echo "Usage: bash experiments/setup_robomimic_bar.sh [--flash]" >&2
  exit 2
fi
if [[ ! -x "$py" ]]; then
  echo "Run experiments/setup_robomimic_can.sh in this container first" >&2
  exit 2
fi
"$py" -m pip install \
  'torch==2.5.1' 'torchvision==0.20.1' 'numpy==1.26.4' \
  'transformers==4.55.4' 'peft==0.17.1' 'einops' 'vector-quantize-pytorch==1.27.15' 'num2words' scipy pillow
if [[ "${1:-}" == "--flash" ]]; then
  "$py" -m pip install packaging setuptools wheel ninja
  MAX_JOBS="${MAX_JOBS:-4}" "$py" -m pip install --no-build-isolation 'flash-attn==2.7.4.post1'
fi
"$py" -m pip check
mkdir -p reports/robomimic/can_ph_v15/bar_fitcheck
"$py" -m pip freeze > reports/robomimic/can_ph_v15/bar_fitcheck/requirements.freeze.txt
