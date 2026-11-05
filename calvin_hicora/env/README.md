# CALVIN / HULC environment lock (B4)

This directory pins versions for closed-loop evaluation. It does **not** block
VLA offline training on GPU0/1.

## Target stack (register before changing)

| Component | Pin | Notes |
|-----------|-----|-------|
| `calvin` | TBD — lock to a git SHA after first successful smoke | Official repo |
| `calvin_env` | TBD — same | Depends on MuJoCo |
| MuJoCo | `mujoco>=2.3` (pip free) or legacy `mujoco-py` if calvin_env requires it | Prefer pip `mujoco` |
| Python | 3.10–3.12 | Match cluster venv |

Fill SHA rows in `pins.json` after the first episode smoke succeeds; do not
change pins after scientific closed-loop numbers are observed.

## Smoke checklist (GPU2 / spare GPU)

1. Create dedicated venv (do **not** overload the VLA `venvs/vla` with MuJoCo).
2. Install MuJoCo + `calvin_env` per upstream README.
3. One-episode smoke: reset → random / zero actions → terminate without crash.
4. Archive log + `pins.json` checksums under `results/evaluator/`.

## Status on aicenter4 (2026-09-26)

- GPU2 historically unused by our jobs (VLA only on GPU0/1).
- `calvin_hicora/env/` created; install + episode smoke **in progress / pending**.
- Offline contract tests (`evaluator/test_receding_horizon.py`) can run without sim.
