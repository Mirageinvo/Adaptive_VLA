#!/usr/bin/env bash
# Run inside the cluster container, with this repository mounted.
set -euo pipefail

project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project"
base="data/robomimic/can_ph_v15"
python_bin="${ROBOMIMIC_PYTHON:-python3}"
torch_channel="${ROBOMIMIC_TORCH_CHANNEL:-cu121}"
expected_sha=86961df85af1b9c6b9d4182a3755a8a4db6d0660cd550e45cca1f7accdb6d73d
source_url=https://huggingface.co/datasets/robomimic/robomimic_datasets/resolve/941a36d895a49f847804566c3a24be1ff46546cb/v1.5/can/ph/demo_v15.hdf5
source_file="$base/source/demo_v15.hdf5"
venv="$base/venv"
py="$venv/bin/python"

case "$torch_channel" in
  cpu|cu121) ;;
  *) echo "ROBOMIMIC_TORCH_CHANNEL must be cpu or cu121" >&2; exit 2 ;;
esac
mkdir -p "$base/source" reports/robomimic/can_ph_v15
if [[ ! -f "$source_file" ]]; then
  curl --fail --location --show-error --retry 3 --connect-timeout 30 \
    --output "$source_file.part" "$source_url"
  printf '%s  %s\n' "$expected_sha" "$source_file.part" | sha256sum --check
  mv "$source_file.part" "$source_file"
fi
printf '%s  %s\n' "$expected_sha" "$source_file" | sha256sum --check

if [[ ! -x "$py" ]]; then
  "$python_bin" -m venv --without-pip "$venv"
fi
if ! "$py" -m pip --version >/dev/null 2>&1; then
  if ! "$py" -m ensurepip --upgrade; then
    # Ubuntu containers may have base pip but omit python3-venv / ensurepip.
    "$python_bin" -m pip --python "$py" install pip
  fi
fi

"$py" -m pip install 'numpy==1.26.4' 'h5py==3.12.1'
suite_version="$("$py" experiments/robomimic_can_replay.py metadata --source "$source_file" --version-only)"
printf 'Source env_args, requested robosuite %s\n' "$suite_version"
"$py" experiments/robomimic_can_replay.py metadata --source "$source_file"

"$py" -m pip install --index-url "https://download.pytorch.org/whl/$torch_channel" \
  'torch==2.5.1' 'torchvision==0.20.1'
"$py" -m pip install \
  'numpy==1.26.4' 'h5py==3.12.1' 'mujoco==3.2.3' "robosuite==$suite_version" \
  'robomimic @ git+https://github.com/ARISE-Initiative/robomimic.git@v0.4'
"$py" -m pip check
"$py" -m pip freeze > reports/robomimic/can_ph_v15/requirements.freeze.txt
printf '\nEnvironment: %s/%s\n' "$project" "$py"
printf 'Run: MUJOCO_GL=egl %s experiments/robomimic_can_replay.py run\n' "$py"
