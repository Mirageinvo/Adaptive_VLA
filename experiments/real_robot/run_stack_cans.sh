#!/usr/bin/env bash
# Right-only V3 launcher for Stack Cans and Green Beans.
set -euo pipefail
umask 077
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
runner=experiments/real_robot/run_piper_v3.sh
piper_python=${PIPER_V3_PYTHON:-python3}

case "${1:-}" in
  trials)
    shift
    exec "$piper_python" -m experiments.real_robot.stack_trials "${TRIAL_ROOT:?Set TRIAL_ROOT}" "$@"
    ;;
  server|observe|diagnose|pilot|scored)
    mode=$1
    model=${2:-}
    ;;
  *) echo "Usage: $0 {server|observe|diagnose|pilot|scored} MODEL [SETUP], or $0 trials COMMAND" >&2; exit 2 ;;
esac

case "$model" in
  L8-right7) depth=8 ;;
  L16-right7) depth=16 ;;
  *) echo "Choose L8-right7 or L16-right7" >&2; exit 2 ;;
esac

if [[ "$mode" == scored ]]; then
  [[ $# -eq 3 && $3 =~ ^[1-9][0-9]*$ ]] || { echo "Supply the scheduled setup number" >&2; exit 2; }
else
  [[ $# -eq 2 ]] || exit 2
fi
task=${ROBOT_TASK:-stack_cans}
manifest="${ARTIFACT_DIR:?Set ARTIFACT_DIR}/$model.json"
digest=$("$piper_python" - "$manifest" "$task" "$model" <<'PY'
import json
from pathlib import Path
import sys
from experiments.real_robot.stack_policy import check_descriptor
path, task, model = sys.argv[1:]
meta = json.loads(Path(path).read_text())
digest = meta["candidate_sha256"]
check_descriptor(meta, task=task, name=model, checkpoint=digest)
print(digest)
PY
)
token=${PIPER_TOKEN_FILE:-"$HOME/.config/adaptive-vla/piper-v3.token"}
common=(--task "$task" --policy tree --stage joint --depth "$depth" --candidate "$model"
        --token-file "$token" --port "${PIPER_PORT:-50073}")
if [[ "$mode" == server ]]; then
  exec bash "$runner" server "${common[@]}" --artifact "$ARTIFACT_DIR/$model.safetensors" \
    --artifact-sha256 "$digest" --split "${SPLIT:?Set SPLIT}" --base "${BASE:?Set BASE}" \
    --bar-run "${BAR_RUN:?Set BAR_RUN to the Tree initializer}" --tree-run "${TREE_RUN:?Set TREE_RUN}" \
    --device "${DEVICE:-cuda:0}"
fi

profile=${PIPER_LIMITS:-experiments/real_robot/piper_dry_run_limits.json}
default_cycles=100
default_session_seconds=90
if [[ "$task" == stack_cans && "$mode" == pilot ]]; then
  default_cycles=480
  default_session_seconds=210
fi
if [[ "$mode" == diagnose ]]; then
  : "${PIPER_LIMITS:?Provide the locally reviewed PiPER profile}"
  default_cycles=12
fi
args=(--limits "$profile" --checkpoint "$digest" --timing projected --plan-age-ms 500
      --trial-dir "${TRIAL_ROOT:?Set TRIAL_ROOT}" --cycles "${CYCLES:-$default_cycles}"
      --session-timeout-s "${SESSION_SECONDS:-$default_session_seconds}")
if [[ "$mode" == diagnose ]]; then
  exec bash "$runner" observe "${common[@]}" "${args[@]}" --diagnose \
      --interlock-topic "${PIPER_INTERLOCK:-/piper/operator_interlock}" \
      --interlock-node "${PIPER_INTERLOCK_NODE:-/piper_operator_interlock}" \
      --command-route "${PIPER_COMMAND_ROUTE:-direct}"
fi
if [[ "$mode" == observe ]]; then
  exec bash "$runner" observe "${common[@]}" "${args[@]}"
fi

: "${PIPER_LIMITS:?Provide the locally reviewed PiPER profile}"
args+=(--trial-mode "$mode" --interlock-topic "${PIPER_INTERLOCK:-/piper/operator_interlock}"
       --interlock-node "${PIPER_INTERLOCK_NODE:-/piper_operator_interlock}"
       --command-route "${PIPER_COMMAND_ROUTE:-direct}")
if [[ "$mode" == scored ]]; then
  args+=(--setup "$3")
fi
exec bash "$runner" execute "${common[@]}" "${args[@]}"
