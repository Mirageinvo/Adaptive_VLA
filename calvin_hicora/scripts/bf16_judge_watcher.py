#!/usr/bin/env python3
"""Pin and score the from-scratch BF16 seed at pre-specified steps.

The live run is one continuous BF16 trajectory from step 0. This watcher does
not resume it and does not mix it with the stopped FP16 branch. Rolling
checkpoints keep only ``latest``; judge steps are hardlinked out before the
next rotation deletes them.

Pre-specified continuation rule, fixed before looking at later scores.
On the paired chain ids, stop only if the point AvgLen falls and the paired
bootstrap 95% CI for that difference lies entirely below zero. A CI that
includes zero is not a stop: at N=50 that is expected noise. Radar is not a
stop or selection criterion.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

LOG = Path("/home/labuser/logs/calvin_s0_bf16_from0.log")
CKPT_ROOT = Path("/home/labuser/checkpoints/vla/calvin_s0_bf16")
LATEST = CKPT_ROOT / "latest" / "last.ckpt"
REPO = Path("/home/labuser/Adaptive_VLA")
CODEC = "/home/labuser/checkpoints/codec/rvq_posttrain_s0/best/model"
DATASET = "/mnt/aicenter1-datasets/labuser/calvin_full/task_D_D/task_D_D"
CONFIG = REPO / "third_party/actioncodec/config/train/bar_calvin_restart_s0_h100_1gpu.yaml"
PYTHON = "/home/labuser/venvs/vla/bin/python"
SR_SCRIPT = REPO / "calvin_hicora/scripts/hulc_reduced_sr_eval.py"
COMPARE = REPO / "calvin_hicora/scripts/compare_sr_paired.py"
LOG_DIR = Path("/home/labuser/logs")

SR50_STEPS = (5000, 10000, 15000, 20000, 25000)
SR300_STEPS = (10000, 20000, 30000)
GATE_PAIRS = ((10000, 5000), (20000, 10000))
# Report only. The step-3000 SR-50 is diagnostic and cannot stop training.
REPORT_PAIRS = ((5000, 3000),)
FIXED_CHAINS = LOG_DIR / "calvin_s0_sr50_step3000.json"
DTYPE = "bfloat16"
POLL_SECONDS = 30


def log(msg: str) -> None:
    line = f"[judge] {msg}"
    print(line, flush=True)


def rotated_steps(text: str) -> list[int]:
    steps = []
    needle = "rotated step="
    start = 0
    while True:
        i = text.find(needle, start)
        if i < 0:
            return steps
        j = i + len(needle)
        k = j
        while k < len(text) and text[k].isdigit():
            k += 1
        if k > j:
            steps.append(int(text[j:k]))
        start = k


def read_global_step(path: Path) -> int:
    import torch

    blob = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    step = int(blob.get("global_step", -1))
    del blob
    return step


def pin(step: int) -> Path:
    dest_dir = CKPT_ROOT / "pins" / f"step_{step}"
    dest = dest_dir / "last.ckpt"
    dest_dir.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        existing = read_global_step(dest)
        if existing != step:
            raise RuntimeError(f"existing pin step={step} has global_step={existing}")
        log(f"pin step={step} already exists")
        return dest
    if not LATEST.is_file():
        raise RuntimeError(f"missing {LATEST} at step {step}")
    latest_step = read_global_step(LATEST)
    if latest_step != step:
        raise RuntimeError(f"refusing hardlink: latest global_step={latest_step}, expected {step}")
    pending = dest.with_name("last.ckpt.pending")
    if pending.exists():
        raise RuntimeError(f"refusing to overwrite {pending}")
    os.link(LATEST, pending)
    pending_step = read_global_step(pending)
    if pending_step != step:
        os.unlink(pending)
        raise RuntimeError(f"refusing hardlink: linked global_step={pending_step}, expected {step}")
    os.rename(pending, dest)
    if read_global_step(dest) != step:
        raise RuntimeError(f"pin step={step} global_step changed after link")
    log(f"pinned step={step} bytes={dest.stat().st_size} -> {dest}")
    return dest


def train_pids() -> list[int]:
    out = subprocess.check_output(["ps", "-eo", "pid,args"], text=True)
    pids = []
    for line in out.splitlines():
        pid_text, _, args = line.strip().partition(" ")
        if not args.startswith("python "):
            continue
        if "scripts/train_vla.py" not in args:
            continue
        if "checkpoints/vla/calvin_s0_bf16 " not in args and not args.rstrip().endswith(
            "checkpoints/vla/calvin_s0_bf16"
        ):
            continue
        if "calvin_s0_bf16_5k" in args or "calvin_s0_bf16_smoke" in args:
            continue
        pids.append(int(pid_text))
    return pids


def run_sr(step: int, n_chains: int, ckpt: Path) -> Path:
    out = LOG_DIR / f"calvin_s0_bf16_sr{n_chains}_step{step}.json"
    err = LOG_DIR / f"calvin_s0_bf16_sr{n_chains}_step{step}.log"
    if out.is_file() and out.stat().st_size > 1000:
        log(f"sr{n_chains} step={step} already written")
        return out
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": "5",
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CODEC": CODEC,
            "HF_HOME": "/home/labuser/hf_cache",
            "HUGGINGFACE_HUB_CACHE": "/home/labuser/hf_cache/hub",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": str(REPO / "third_party/actioncodec"),
            "SR_MAX_MEMORY_FRACTION": "0.22",
        }
    )
    env.pop("CUDA_DEVICE_MEMORY_LIMIT", None)
    cmd = [
        PYTHON,
        str(SR_SCRIPT),
        "--ckpt",
        str(ckpt),
        "--config",
        str(CONFIG),
        "--dataset",
        DATASET,
        "--codec",
        CODEC,
        "--n-chains",
        str(n_chains),
        "--seed",
        "0",
        "--dtype",
        DTYPE,
        "--device",
        "cuda:0",
        "--ep-len",
        "360",
        "--expect-step",
        str(step),
        "--out",
        str(out),
    ]
    if n_chains == 50:
        cmd.extend(["--fixed-chains", str(FIXED_CHAINS)])
    log(f"start sr{n_chains} step={step}")
    with err.open("w") as handle:
        proc = subprocess.run(cmd, cwd=str(REPO), env=env, stdout=handle, stderr=subprocess.STDOUT)
    if proc.returncode != 0 and not (out.is_file() and out.stat().st_size > 1000):
        raise RuntimeError(f"sr{n_chains} step={step} failed rc={proc.returncode}")
    if "PlayTableSimEnv.__del__" in err.read_text(errors="replace") and out.is_file():
        log(f"sr{n_chains} step={step} wrote {out}; destructor disconnect ignored")
    else:
        log(f"sr{n_chains} step={step} rc={proc.returncode} out={out}")
    return out


def paired(prev_step: int, step: int) -> dict:
    a = LOG_DIR / f"calvin_s0_bf16_sr50_step{prev_step}.json"
    b = LOG_DIR / f"calvin_s0_bf16_sr50_step{step}.json"
    out = LOG_DIR / f"calvin_s0_bf16_paired_{prev_step}_vs_{step}.json"
    cmd = [
        PYTHON,
        str(COMPARE),
        "--a",
        str(a),
        "--b",
        str(b),
        "--label-a",
        f"bf16@{prev_step}",
        "--label-b",
        f"bf16@{step}",
        "--branch-a",
        "bf16_from0",
        "--branch-b",
        "bf16_from0",
        "--n-boot",
        "10000",
        "--seed",
        "0",
        "--out",
        str(out),
    ]
    subprocess.check_call(cmd)
    return json.loads(out.read_text())


def continues(prev_step: int, step: int) -> bool:
    """Hard stop only when the point AvgLen drop is paired-significant.

    A positive point estimate whose CI includes zero continues. So does a
    noisy non-positive estimate whose CI is not entirely below zero.
    """
    report = paired(prev_step, step)
    delta = float(report["delta_avg_len"])
    lo, hi = report["delta_avg_len_ci95"]
    nonnegative = sum(1 for row in report["per_chain_delta"] if row["delta_score"] >= 0)
    n = int(report["n_chains"])
    stop = delta < 0 and float(hi) < 0
    log(
        f"gate {step} vs {prev_step}: avg {report['avg_len_a']:.3f}->{report['avg_len_b']:.3f} "
        f"delta={delta:.3f} CI95=[{lo:.3f},{hi:.3f}] "
        f"SR1 {report['sr_a'][0]:.3f}->{report['sr_b'][0]:.3f} "
        f"nonnegative_deltas={nonnegative}/{n} stop={stop}"
    )
    return not stop


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(step: int, n_chains: int, ckpt: Path, sr_json: Path) -> None:
    report = json.loads(sr_json.read_text())
    protocol = {
        "dataset": DATASET,
        "dtype": DTYPE,
        "ep_len": 360,
        "execution_horizon": 12,
        "n_chains": n_chains,
        "seed": 0,
        "per_chain_seed": "base_seed + 100003 * chain_id, mod 2**31-1",
        "sequences": "SR-50 reuses saved chain ids 0-49; SR-300 uses get_sequences(1000) prefix",
        "bootstrap_n": 10000,
        "bootstrap_seed": 0,
        "gate": "stop only if delta AvgLen < 0 and paired 95% CI is entirely below 0",
    }
    protocol_sha = hashlib.sha256(
        json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    chains = [
        {
            "chain_id": row["chain_id"],
            "chain_seed": row.get("chain_seed"),
            "score": row["score"],
            "sequence": row["sequence"],
        }
        for row in report["chains"]
    ]
    manifest = {
        "branch": "bf16_from0",
        "optimizer_step": step,
        "ckpt": str(ckpt),
        "ckpt_sha256": sha256_file(ckpt),
        "ckpt_bytes": ckpt.stat().st_size,
        "protocol": protocol,
        "protocol_sha256": protocol_sha,
        "sr_json": str(sr_json),
        "SR1": report.get("SR1"),
        "SR2": report.get("SR2"),
        "SR3": report.get("SR3"),
        "SR4": report.get("SR4"),
        "SR5": report.get("SR5"),
        "avg_seq_len": report.get("avg_seq_len"),
        "chains": chains,
    }
    dest = LOG_DIR / f"calvin_s0_bf16_sr{n_chains}_step{step}_manifest.json"
    dest.write_text(json.dumps(manifest, indent=2))
    log(f"manifest {dest.name} ckpt_sha256={manifest['ckpt_sha256'][:12]} protocol={protocol_sha[:12]}")


def stop_training() -> None:
    pids = train_pids()
    if not pids:
        log("gate failed and no training pid found")
        return
    for pid in pids:
        log(f"SIGTERM training pid={pid}")
        os.kill(pid, 15)


def main() -> None:
    seen: set[int] = set()
    log(f"watching {LOG}")
    while True:
        text = LOG.read_text(errors="replace") if LOG.is_file() else ""
        for step in rotated_steps(text):
            if step not in set(SR50_STEPS) | set(SR300_STEPS):
                continue
            if step in seen:
                continue
            seen.add(step)
            ckpt = pin(step)
            if step in SR50_STEPS:
                write_manifest(step, 50, ckpt, run_sr(step, 50, ckpt))
            for cur, prev in REPORT_PAIRS:
                if step == cur:
                    report = paired(prev, step)
                    lo, hi = report["delta_avg_len_ci95"]
                    log(
                        f"report {step} vs {prev}: avg {report['avg_len_a']:.3f}->{report['avg_len_b']:.3f} "
                        f"delta={float(report['delta_avg_len']):.3f} CI95=[{float(lo):.3f},{float(hi):.3f}] "
                        f"SR1 {report['sr_a'][0]:.3f}->{report['sr_b'][0]:.3f} gate=false"
                    )
            gated_off = False
            for cur, prev in GATE_PAIRS:
                if step == cur and not continues(prev, step):
                    stop_training()
                    gated_off = True
            if step in SR300_STEPS:
                write_manifest(step, 300, ckpt, run_sr(step, 300, ckpt))
            if gated_off or step == 30000:
                log(f"watcher done at step={step} gated_off={gated_off}")
                return
        if "max_steps=30000" in text and 30000 in seen:
            log("training reached 30k")
            return
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
