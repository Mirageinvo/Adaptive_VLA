#!/usr/bin/env bash
# Offline install and launch inside the installed, sourced ROS 2 Humble environment.
set -euo pipefail
umask 077
root=$(cd "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$root"
venv=${PIPER_V3_CLIENT_VENV:-"$root/.robot-venv"}
if [[ "${1:-}" == install ]]; then
    [[ $# -eq 1 ]] || exit 2
    [[ -r SHA256SUMS && -d wheels && -d generated ]] || { echo "Run install from the offline client bundle" >&2; exit 2; }
    sha256sum -c --quiet SHA256SUMS
    python=${PIPER_V3_SYSTEM_PYTHON:-python3}
    "$python" - <<'PY'
import os
import platform
import sys

if (platform.python_implementation() != "CPython" or sys.version_info[:2] != (3, 10)
        or platform.machine() != "x86_64" or sys.platform != "linux"
        or os.environ.get("ROS_DISTRO") != "humble"):
    raise SystemExit("Use the sourced Linux x86_64 ROS 2 Humble environment with CPython 3.10")
import rclpy
from piper_msgs.msg import PiperStatusMsg
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Bool
PY
    if [[ -e "$venv" ]]; then
        echo "Environment already exists: $venv" >&2
        exit 2
    fi
    "$python" -m venv --system-site-packages "$venv"
    "$venv/bin/python" -m pip install --disable-pip-version-check --no-index --find-links "$root/wheels" \
        --only-binary=:all: --require-hashes --no-deps --ignore-installed \
        -r "$root/experiments/real_robot/robot_client_cp310_x86_64.lock"
    PYTHONPATH="$root/generated:$root${PYTHONPATH:+:$PYTHONPATH}" "$venv/bin/python" - <<'PY'
import grpc, h5py, numpy, scipy, PIL, rclpy
from google.protobuf import __version__ as protobuf
from piper_msgs.msg import PiperStatusMsg
from piper_v3_pb2_grpc import PolicyStub
from experiments.real_robot.piper_execution_optimizer import optimized_prefix
from experiments.real_robot.stack_policy import check_descriptor

print("Client installed", grpc.__version__, protobuf, scipy.__version__)
PY
    exit
fi

if [[ ! -x "$venv/bin/python" ]]; then
    echo "Prepare the offline environment with: bash experiments/real_robot/robot_client.sh install" >&2
    exit 2
fi
export PIPER_V3_PYTHON="$venv/bin/python"
export PIPER_V3_PROTO_DIR="$root/generated"
export ARTIFACT_DIR=${ARTIFACT_DIR:-"$root/manifests"}
case "${1:-}" in
    interlock)
        shift
        exec "$PIPER_V3_PYTHON" -m experiments.real_robot.operator_interlock "$@"
        ;;
    preflight) exec bash experiments/real_robot/prepare_robot_v3.sh "$@" ;;
    observe|pilot|scored|trials) exec bash experiments/real_robot/run_stack_cans.sh "$@" ;;
    *) echo "Usage: $0 {install|interlock|preflight|observe|pilot|scored|trials} [args]" >&2; exit 2 ;;
esac
