#!/usr/bin/env bash
set -euo pipefail
umask 077

cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
runner=experiments/real_robot/run_piper_v2.sh
piper_python=${PIPER_V2_PYTHON:-python3}

case "${1:-}" in
  trials)
    shift
    exec "$piper_python" -m experiments.real_robot.stack_trials "${TRIAL_ROOT:?Set TRIAL_ROOT}" "$@"
    ;;
  server|observe|diagnose|pilot|scored)
    mode=$1
    model=${2:-}
    ;;
  *)
    echo "Usage: $0 {server|observe|diagnose|pilot|scored} MODEL [SETUP], or $0 trials COMMAND" >&2
    exit 2
    ;;
esac

case "$model" in
  L8-v1)
    depth=8
    digest=3c13ece410b78cb61ffa5c8f3af717ec45a619d85ed8473c62e00f8ea474bef8
    ;;
  L16-v4)
    depth=16
    digest=227af83041268ba831fffa2bb605f75da8fa107fa8eb52dced103bba425c2ef5
    ;;
  *) echo "Choose L8-v1 or L16-v4" >&2; exit 2 ;;
esac

if [[ "$mode" == scored ]]; then
  [[ $# -eq 3 && $3 =~ ^[1-9][0-9]*$ ]] || { echo "Supply the scheduled setup number" >&2; exit 2; }
else
  [[ $# -eq 2 ]] || exit 2
fi
token=${PIPER_TOKEN_FILE:-"$HOME/.config/adaptive-vla/piper-v2.token"}
common=(--task stack_cans --policy tree --stage joint --depth "$depth"
        --candidate "$model" --token-file "$token" --port "${PIPER_PORT:-50072}")
if [[ "$mode" == server ]]; then
  exec bash "$runner" server "${common[@]}" --artifact "${ARTIFACT_DIR:?Set ARTIFACT_DIR}/$model.safetensors" \
    --artifact-sha256 "$digest" --split "${SPLIT:?Set SPLIT}" --base "${BASE:?Set BASE}" \
    --bar-run "${BAR_RUN:?Set BAR_RUN}" --tree-run "${TREE_RUN:?Set TREE_RUN}" --device "${DEVICE:-cuda:0}"
fi

profile=${PIPER_LIMITS:-experiments/real_robot/piper_dry_run_limits.json}
default_cycles=100
if [[ "$mode" == diagnose ]]; then
  : "${PIPER_LIMITS:?Provide the locally reviewed PiPER profile}"
  default_cycles=12
fi
args=(--limits "$profile" --checkpoint "$digest" --timing projected --plan-age-ms 500
      --trial-dir "${TRIAL_ROOT:?Set TRIAL_ROOT}" --cycles "${CYCLES:-$default_cycles}"
      --session-timeout-s "${SESSION_SECONDS:-90}")
if [[ "$mode" == diagnose ]]; then
    exec bash "$runner" observe "${common[@]}" "${args[@]}" --diagnose \
      --interlock-topic "${PIPER_INTERLOCK:?Set the installed operator interlock topic}"
fi
if [[ "$mode" == observe ]]; then
  exec bash "$runner" observe "${common[@]}" "${args[@]}"
fi

: "${PIPER_LIMITS:?Provide the locally reviewed PiPER profile}"
args+=(--trial-mode "$mode" --interlock-topic "${PIPER_INTERLOCK:?Set the installed operator interlock topic}")
if [[ "$mode" == scored ]]; then
  args+=(--setup "$3")
fi
exec bash "$runner" execute "${common[@]}" "${args[@]}"
