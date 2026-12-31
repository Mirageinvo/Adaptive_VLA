#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
root=$PWD
python=${PIPER_V2_PYTHON:-python3}
generated=${PIPER_V2_PROTO_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/adaptive-vla-piper-v2}
mode=${1:-}
case "$mode" in
    proto|server|observe|execute|audit-start|audit-feasibility|audit-execution|probe-driver) shift ;;
    *) echo "Usage: $0 {proto|server|observe|execute|audit-start|audit-feasibility|audit-execution|probe-driver} [options]" >&2; exit 2 ;;
esac

export PYTHONPATH="$generated:$root:$root/experiments:$root/third_party/actioncodec${PYTHONPATH:+:$PYTHONPATH}"
if [[ "$mode" == proto ]]; then
    mkdir -p "$generated"
    exec "$python" -m grpc_tools.protoc -I experiments/real_robot --python_out="$generated" \
        --grpc_python_out="$generated" experiments/real_robot/piper_v2.proto
fi
if [[ "$mode" == audit-start ]]; then
    exec "$python" -m experiments.real_robot.piper_audit "$@"
fi
if [[ "$mode" == audit-feasibility ]]; then
    export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
    exec "$python" -m experiments.real_robot.piper_feasibility "$@"
fi
if [[ "$mode" == audit-execution ]]; then
    exec "$python" -m experiments.real_robot.piper_execution_audit "$@"
fi
if [[ "$mode" == probe-driver ]]; then
    exec "$python" -m experiments.real_robot.piper_robot "$mode" "$@"
fi
if [[ ! -s "$generated/piper_v2_pb2.py" || ! -s "$generated/piper_v2_pb2_grpc.py" ]]; then
    echo "Generate the V2 bindings first with $0 proto" >&2
    exit 2
fi
if [[ "$mode" == server ]]; then
    export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
    exec "$python" -m experiments.real_robot.piper_rpc "$@"
fi
exec "$python" -m experiments.real_robot.piper_robot "$mode" "$@"
