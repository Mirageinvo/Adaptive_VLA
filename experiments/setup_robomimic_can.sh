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
venv="$project/$base/venv"
py="$venv/bin/python"

check_python() {
  "$1" -c 'import sys; sys.version_info >= (3, 11) or sys.exit(f"Python 3.11+ required, found {sys.version.split()[0]}")'
}

case "$torch_channel" in
  cpu|cu121) ;;
  *) echo "ROBOMIMIC_TORCH_CHANNEL must be cpu or cu121" >&2; exit 2 ;;
esac
check_python "$python_bin"
if [[ -x "$py" ]]; then
  check_python "$py"
fi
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

export PATH="$venv/bin:$PATH"
if ! "$py" -m pip show egl-probe >/dev/null 2>&1; then
  read -r -a compiler <<< "${CXX:-c++}"
  if ! command -v "${compiler[0]}" >/dev/null; then
    echo "egl-probe needs a C++ compiler in the container (for example g++ from build-essential)" >&2
    exit 2
  fi
  if ! command -v cmake >/dev/null || [[ "$(cmake --version | sed -n '1p')" != "cmake version 3."* ]]; then
    "$py" -m pip install 'cmake>=3.18,<4'
    hash -r
  fi
fi

"$py" -m pip install 'numpy==1.26.4' 'h5py==3.12.1'
suite_version="$("$py" experiments/robomimic_can_replay.py metadata --source "$source_file" --version-only)"
printf 'Source env_args, requested robosuite %s\n' "$suite_version"
"$py" experiments/robomimic_can_replay.py metadata --source "$source_file"

"$py" -m pip install --index-url "https://download.pytorch.org/whl/$torch_channel" \
  "torch==2.5.1+$torch_channel" "torchvision==0.20.1+$torch_channel"
"$py" -m pip install \
  'numpy==1.26.4' 'h5py==3.12.1' 'mujoco==3.2.3' "robosuite==$suite_version" \
  'robomimic @ git+https://github.com/ARISE-Initiative/robomimic.git@v0.4.0'
"$py" -m pip check
MUJOCO_GL="${MUJOCO_GL:-egl}" "$py" - <<'PY'
try:
    import cv2
except ImportError as exc:
    if "libgthread-2.0.so.0" not in str(exc):
        raise
    raise SystemExit(
        "OpenCV could not load libgthread-2.0.so.0. "
        "Install libglib2.0-0 inside the cluster container and retry."
    ) from None
print(f"OpenCV {cv2.__version__} imported successfully")
PY
"$py" -m pip freeze > reports/robomimic/can_ph_v15/requirements.freeze.txt
printf '\nEnvironment: %s\n' "$py"
printf 'Run: MUJOCO_GL=egl %s experiments/robomimic_can_replay.py run\n' "$py"
