#!/usr/bin/env bash
# Dedicated observation wrapper. Neither mode starts a command publisher.
set -euo pipefail
umask 077
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
token=${PIPER_TOKEN_FILE:-"$HOME/.config/adaptive-vla/piper-v2.token"}
port=${PIPER_PORT:-50072}
sha=e0136a7a62e230c1883be2972b31fb0531baa1955ddd4abe3f7cbda150bda83c
common=(--task stack_cans --policy tree --stage joint --depth 8 --port "$port" --token-file "$token")
runner=experiments/real_robot/run_piper_v2.sh
if [[ $# -ne 1 ]]; then
    echo "Usage: bash $0 {server|observe}" >&2
    exit 2
fi
case "$1" in
    server)
        exec bash "$runner" server "${common[@]}" --split "${SPLIT:?set SPLIT}" \
          --base "${BASE:?set BASE}" --bar-run "${BAR_RUN:?set BAR_RUN}" \
          --tree-run "${TREE_RUN:?set TREE_RUN}" --device "${DEVICE:-cuda:0}" \
          --observe-grip-head "${GRIP_HEAD:?set GRIP_HEAD}" --grip-sha256 "$sha"
        ;;
    observe)
        exec bash "$runner" observe "${common[@]}" --checkpoint "$sha" \
          --limits experiments/real_robot/piper_dry_run_limits.json --cycles "${CYCLES:-50}" \
          --session-timeout-s "${SESSION_SECONDS:-90}"
        ;;
    *) echo "Only server and observe are supported" >&2; exit 2 ;;
esac
