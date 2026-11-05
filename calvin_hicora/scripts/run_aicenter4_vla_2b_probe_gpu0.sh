#!/usr/bin/env bash
set -euo pipefail
ROOT="${ROOT:-/datasets/labuser}"
REPO="${REPO:-${ROOT}/repo/Adaptive_VLA}"
STEPS="${STEPS:-100}"
IMAGE_SIZE="${IMAGE_SIZE:-384}"
LOG="${LOG:-${ROOT}/logs/vla_2b_probe_gpu0_$(date +%Y%m%d_%H%M%S).log}"
VRAM="${VRAM:-${ROOT}/logs/vla_2b_probe_gpu0_vram.log}"
OUT="${OUT:-${ROOT}/logs/vla_2b_memory_probe_gpu0.json}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export NVIDIA_VISIBLE_DEVICES="${NVIDIA_VISIBLE_DEVICES:-0}"
export HF_HOME="${HF_HOME:-${ROOT}/hf_cache}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH="${REPO}/third_party/actioncodec:${PYTHONPATH:-}"

# shellcheck disable=SC1091
source "${ROOT}/venvs/vla/bin/activate"
cd "${REPO}"

: > "${VRAM}"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv -l 1 > "${VRAM}" &
SMI_PID=$!
cleanup() { kill "${SMI_PID}" 2>/dev/null || true; }
trap cleanup EXIT

echo "=== PROBE START $(date -Is) image=${IMAGE_SIZE} steps=${STEPS} ===" | tee "${LOG}"
START=$(date +%s)
set +e
torchrun --standalone --nproc_per_node=1 \
  calvin_hicora/scripts/vla_memory_probe.py \
  --model-id HuggingFaceTB/SmolVLM2-2.2B-Instruct \
  --steps "${STEPS}" \
  --micro-batch-size 1 \
  --image-size "${IMAGE_SIZE}" \
  --require-exclusive-gpus \
  --activation-checkpointing \
  --nvidia-smi-every 10 \
  --output-json "${OUT}" 2>&1 | tee -a "${LOG}"
RC=${PIPESTATUS[0]}
set -e
END=$(date +%s)
WALL=$((END - START))
echo "WALL_SEC=${WALL}" | tee -a "${LOG}"
cleanup
trap - EXIT

python3 - <<PY | tee -a "${LOG}"
from pathlib import Path
import json
rows = {}
for line in Path("${VRAM}").read_text().splitlines():
    if not line.strip() or line.lower().startswith("index"):
        continue
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 2:
        continue
    try:
        idx = int(parts[0])
        mem = float(parts[1].replace("MiB", "").strip())
    except ValueError:
        continue
    rows.setdefault(idx, []).append(mem)
for idx, vals in sorted(rows.items()):
    print(f"GPU{idx}: peak={max(vals):.1f} min={min(vals):.1f} delta={max(vals)-min(vals):.1f} MiB")
out = Path("${OUT}")
sec = None
if out.exists():
    data = json.loads(out.read_text())
    print("JSON_KEYS", sorted(data.keys()))
    for key, value in data.items():
        if any(token in key.lower() for token in ("peak", "step", "second", "hour", "status", "oom", "vram", "success")):
            print(f"  {key}={value}")
    sps = data.get("micro_steps_per_second") or data.get("steps_per_second")
    sec = data.get("optimizer_seconds_per_step")
    if sec is None and sps:
        sec = 1.0 / float(sps)
wall = float("${WALL}")
steps = float("${STEPS}")
if sec is None and wall > 0:
    sec = wall / steps
if sec:
    print(f"sec_per_opt_step={float(sec):.4f}")
    print(f"ESTIMATE_30k_gpu_hours_single={30000 * float(sec) / 3600:.2f}")
    print(f"ESTIMATE_30k_x2seeds_gpu_hours={2 * 30000 * float(sec) / 3600:.2f}")
PY
echo "=== PROBE DONE rc=${RC} $(date -Is) ===" | tee -a "${LOG}"
exit "${RC}"
