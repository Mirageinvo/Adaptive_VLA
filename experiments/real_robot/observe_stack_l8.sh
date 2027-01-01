#!/usr/bin/env bash
# Convenience wrapper around the V3 launcher; preserves read-only client mode.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
case "${1:-}" in
    server|observe) exec bash experiments/real_robot/run_stack_cans.sh "$1" L8-right7 ;;
    *) echo "Usage: $0 {server|observe}" >&2; exit 2 ;;
esac
