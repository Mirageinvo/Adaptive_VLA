#!/usr/bin/env bash
# Read-only environment checks and generated protobuf files. No robot commands.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
runner=experiments/real_robot/run_piper_v3.sh
python=${PIPER_V3_PYTHON:-python3}

case "${1:-}" in
    check)
        "$python" - <<'PY'
import sys
import grpc, numpy, scipy, PIL
import rclpy
from google.protobuf import __version__ as protobuf
from sensor_msgs.msg import Image, JointState
from piper_msgs.msg import PiperStatusMsg
from std_msgs.msg import Bool
if sys.version_info < (3, 10):
    raise SystemExit("Run with Python >=3.10 in the ROS 2 environment")
print(sys.executable, sys.version)
print("grpcio", grpc.__version__, "protobuf", protobuf, "numpy", numpy.__version__,
      "scipy", scipy.__version__, "Pillow", PIL.__version__)
PY
        generated=${PIPER_V3_PROTO_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/adaptive-vla-piper-v3}
        if [[ ! -s "$generated/piper_v3_pb2.py" || ! -s "$generated/piper_v3_pb2_grpc.py" ]]; then
            bash "$runner" proto
        fi
        PYTHONPATH="$generated${PYTHONPATH:+:$PYTHONPATH}" "$python" -c 'from piper_v3_pb2_grpc import PolicyStub'
        bash "$runner" probe-driver
        ;;
    preflight)
        [[ $# -eq 2 ]] || { echo "Supply L8-right7 or L16-right7" >&2; exit 2; }
        bash "$0" check
        exec bash experiments/real_robot/run_stack_cans.sh diagnose "$2"
        ;;
    *) echo "Usage: $0 check | preflight MODEL" >&2; exit 2 ;;
esac
