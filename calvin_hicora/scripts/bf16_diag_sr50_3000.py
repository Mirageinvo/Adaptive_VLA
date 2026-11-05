#!/usr/bin/env python3
"""Diagnostic SR-50 for the continuous BF16 seed at optimizer step 3000.

Does not stop training and does not choose a checkpoint. Chains are the saved
ids 0-49 from the FP16 step-3000 SR-50. The eval starts only after the rolling
checkpoint is pinned and its internal global_step is 3000. The pin path is
separate from the stopped FP16 step-3000 checkpoint.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

STEP = 3000
LOG = Path("/home/labuser/logs/calvin_s0_bf16_from0.log")
LOG_SNAPSHOT = Path("/home/labuser/logs/calvin_s0_bf16_from0_step3000.log")
RADAR = Path("/home/labuser/checkpoints/vla/calvin_s0_bf16/radar.jsonl")
NONFINITE = Path("/home/labuser/checkpoints/vla/calvin_s0_bf16/nonfinite.jsonl")
LATEST = Path("/home/labuser/checkpoints/vla/calvin_s0_bf16/latest/last.ckpt")
PIN = Path("/home/labuser/checkpoints/vla/calvin_s0_bf16/pins/step_3000_bf16_from0/last.ckpt")
FP16_PIN = Path("/home/labuser/checkpoints/vla/calvin_s0/pins/step_3000/last.ckpt")
BASE_3K = Path("/home/labuser/logs/calvin_s0_sr50_step3000.json")
BASE_5K = Path("/home/labuser/logs/calvin_s0_sr50_bf16_step5000.json")
OUT = Path("/home/labuser/logs/calvin_s0_bf16_sr50_step3000.json")
RAW = Path("/home/labuser/logs/calvin_s0_bf16_sr50_step3000_raw.json")
SR_LOG = Path("/home/labuser/logs/calvin_s0_bf16_sr50_step3000.log")
REPO = Path("/home/labuser/Adaptive_VLA")
PYTHON = "/home/labuser/venvs/vla/bin/python"
SR_SCRIPT = REPO / "calvin_hicora/scripts/hulc_reduced_sr_eval.py"
COMPARE = REPO / "calvin_hicora/scripts/compare_sr_paired.py"
CODEC = Path("/home/labuser/checkpoints/codec/rvq_posttrain_s0/best/model")
DATASET = "/mnt/aicenter1-datasets/labuser/calvin_full/task_D_D/task_D_D"
CONFIG = REPO / "third_party/actioncodec/config/train/bar_calvin_restart_s0_h100_1gpu.yaml"
PINNED = {
    "config.json": "eb9eae824a561eccb5f915f2bb4008f9a54211554cfebd745525fedfe27a73c9",
    "model.safetensors": "07099e1e43bcbcffe29620128f0036c8479cbd4ac3b7d3a7d2f1987d6038f0a7",
}


def log(msg: str) -> None:
    print(f"[diag3000] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_state_hash(state: dict) -> str:
    payload = json.dumps(state, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def codec_ok() -> dict:
    files = {}
    for name, pinned in PINNED.items():
        path = (CODEC / name).resolve()
        digest = sha256_file(path)
        files[name] = {"path": str(CODEC / name), "resolved": str(path), "sha256": digest}
        if digest != pinned:
            raise SystemExit(f"codec hash mismatch {name}: {digest} != {pinned}")
    prior = json.loads(BASE_3K.read_text())["codec"]["files"]
    for name in PINNED:
        if prior[name]["sha256"] != PINNED[name]:
            raise SystemExit(f"codec differs from FP16 3k SR-50: {name}")
    resume = json.loads(BASE_5K.read_text())["codec"]["files"]
    for name in PINNED:
        if resume[name]["sha256"] != PINNED[name]:
            raise SystemExit(f"codec differs from BF16 resume 5k SR-50: {name}")
    log(f"codec_ok path={CODEC}")
    return files


def file_contains(path: Path, needle: str) -> bool:
    data = needle.encode()
    with path.open("rb") as handle:
        overlap = b""
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                return False
            window = overlap + chunk
            if data in window:
                return True
            overlap = window[-len(data) :]


def count_substr(path: Path, needle: str) -> int:
    if not path.is_file():
        return 0
    data = needle.encode()
    total = 0
    prev = b""
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                return total
            window = prev + chunk
            total += window.count(data)
            if prev:
                total -= prev.count(data)
            prev = window[:0] if len(data) < 2 else window[-(len(data) - 1) :]


def live_train_pids() -> list[int]:
    pids = []
    proc = Path("/proc")
    if not proc.is_dir():
        return pids
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmd = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode(errors="replace")
        except OSError:
            continue
        if "train_vla.py" not in cmd or "calvin_s0_bf16" not in cmd:
            continue
        if "calvin_s0_bf16_5k" in cmd or "calvin_s0_bf16_smoke" in cmd:
            continue
        try:
            parent = (entry / "stat").read_text().rsplit(")", 1)[-1].split()[1]
            parent_cmd = Path(f"/proc/{parent}/cmdline").read_bytes().replace(b"\x00", b" ").decode(errors="replace")
        except OSError:
            parent_cmd = ""
        if "train_vla.py" in parent_cmd:
            continue
        pids.append(int(entry.name))
    return pids


def assert_training_alive() -> list[int]:
    if LOG.is_file() and file_contains(LOG, "Traceback"):
        raise SystemExit(f"training log contains Traceback; refusing to wait for step {STEP}")
    pids = live_train_pids()
    if not pids:
        raise SystemExit(f"training process is not alive; refusing to wait for step {STEP}")
    return pids


def read_global_step(path: Path) -> int:
    import torch

    blob = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    step = int(blob.get("global_step", -1))
    del blob
    return step


def wait_for_rotation() -> None:
    while True:
        assert_training_alive()
        if LOG.is_file() and file_contains(LOG, f"rotated step={STEP}"):
            log(f"saw rotated step={STEP}")
            return
        time.sleep(20)


def pin_and_check_step() -> str:
    if PIN.resolve() == FP16_PIN.resolve():
        raise SystemExit(f"refusing to use the FP16 pin {FP16_PIN}")
    if not LATEST.is_file():
        raise SystemExit(f"missing {LATEST}")
    latest_step = read_global_step(LATEST)
    if latest_step != STEP:
        raise SystemExit(f"refusing hardlink: latest global_step={latest_step}, expected {STEP}")
    PIN.parent.mkdir(parents=True, exist_ok=True)
    if PIN.exists():
        existing = read_global_step(PIN)
        if existing != STEP:
            raise SystemExit(f"existing pin global_step={existing}; refusing to overwrite")
        log(f"pin already exists with global_step={STEP}")
    else:
        pending = PIN.with_name("last.ckpt.pending")
        if pending.exists():
            raise SystemExit(f"refusing to overwrite {pending}")
        os.link(LATEST, pending)
        pending_step = read_global_step(pending)
        if pending_step != STEP:
            os.unlink(pending)
            raise SystemExit(f"refusing hardlink: linked global_step={pending_step}, expected {STEP}")
        os.rename(pending, PIN)
        log(f"pinned {PIN}")
    pin_step = read_global_step(PIN)
    if pin_step != STEP:
        raise SystemExit(f"refusing eval: pinned global_step={pin_step}, expected {STEP}")
    digest = sha256_file(PIN)
    log(f"global_step={STEP} sha256={digest}")
    return digest


def last_radar_row(max_step: int) -> dict | None:
    if not RADAR.is_file():
        return None
    chosen = None
    for line in RADAR.read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if int(row.get("optimizer_step", -1)) <= max_step:
            chosen = row
    return chosen


def snapshot_training_status() -> dict:
    deadline = time.time() + 1200
    radar = last_radar_row(STEP)
    note = ""
    while (radar is None or int(radar.get("optimizer_step", -1)) != STEP) and time.time() < deadline:
        if LOG.is_file() and file_contains(LOG, "Traceback"):
            note = "training log contains Traceback after the pin; diagnostic eval still runs"
            log(note)
            break
        if not live_train_pids():
            note = "training process exited after the pin; diagnostic eval still runs"
            log(note)
            break
        time.sleep(15)
        radar = last_radar_row(STEP)
    shutil.copyfile(LOG, LOG_SNAPSHOT)
    status = {
        "log_snapshot": str(LOG_SNAPSHOT),
        "log_snapshot_sha256": sha256_file(LOG_SNAPSHOT),
        "nan_loss_step_lines": count_substr(LOG_SNAPSHOT, "loss_step=nan"),
        "nonfinite_records": 0,
        "scaler_skipped_lines": count_substr(LOG_SNAPSHOT, "scaler_skipped"),
        "train_pids": live_train_pids(),
        "note": note,
    }
    if NONFINITE.is_file():
        status["nonfinite_records"] = sum(
            1 for line in NONFINITE.read_text(errors="replace").splitlines() if line.strip()
        )
    status["nan_microbatches"] = int(status["nan_loss_step_lines"]) + int(status["nonfinite_records"])
    if radar is None:
        status["radar"] = None
        status["scaler_scale"] = None
        status["skipped_optimizer_steps"] = None
    else:
        status["radar"] = {
            "optimizer_step": radar.get("optimizer_step"),
            "train_ce": radar.get("train/token_ce"),
            "train_acc": radar.get("train/token_acc1"),
            "dev_ce": radar.get("dev/token_ce"),
            "dev_acc": radar.get("dev/token_acc1"),
            "finite_loss": radar.get("finite_loss"),
            "finite_logits": radar.get("finite_logits"),
            "finite_parameters": radar.get("finite_parameters"),
            "scaler_scale": radar.get("scaler_scale"),
            "skipped_optimizer_steps": radar.get("skipped_optimizer_steps"),
        }
        status["scaler_scale"] = radar.get("scaler_scale")
        status["skipped_optimizer_steps"] = radar.get("skipped_optimizer_steps")
    log(
        f"log snapshot {LOG_SNAPSHOT} nan_microbatches={status['nan_microbatches']} "
        f"scaler_scale={status['scaler_scale']} skipped={status['skipped_optimizer_steps']}"
    )
    return status


def run_eval() -> None:
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": "5",
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CODEC": str(CODEC),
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
        str(PIN),
        "--config",
        str(CONFIG),
        "--dataset",
        DATASET,
        "--codec",
        str(CODEC),
        "--n-chains",
        "50",
        "--seed",
        "0",
        "--dtype",
        "bfloat16",
        "--device",
        "cuda:0",
        "--ep-len",
        "360",
        "--expect-step",
        str(STEP),
        "--fixed-chains",
        str(BASE_3K),
        "--out",
        str(RAW),
    ]
    log("starting SR-50")
    with SR_LOG.open("w") as handle:
        proc = subprocess.run(cmd, cwd=str(REPO), env=env, stdout=handle, stderr=subprocess.STDOUT)
    if not RAW.is_file():
        raise SystemExit(f"SR-50 failed rc={proc.returncode}; see {SR_LOG}")
    log(f"SR-50 rc={proc.returncode} raw={RAW}")


def chains_match(report: dict, baseline: dict, label: str) -> None:
    got = {int(row["chain_id"]): row for row in report["chains"]}
    base = {int(row["chain_id"]): row for row in baseline["chains"]}
    if sorted(got) != list(range(50)) or sorted(base) != list(range(50)):
        raise SystemExit(f"{label}: chain ids are not 0-49")
    for i in range(50):
        if list(got[i]["sequence"]) != list(base[i]["sequence"]):
            raise SystemExit(f"{label}: sequence mismatch at chain {i}")
        if canonical_state_hash(got[i]["initial_state"]) != canonical_state_hash(base[i]["initial_state"]):
            raise SystemExit(f"{label}: initial_state mismatch at chain {i}")
        expect = (0 + 100003 * i) % (2**31 - 1)
        if int(got[i]["chain_seed"]) != expect:
            raise SystemExit(f"chain_seed {got[i]['chain_seed']} != {expect} at {i}")


def assemble(ckpt_sha: str, codec_files: dict, train_status: dict) -> None:
    report = json.loads(RAW.read_text())
    if int(report.get("ckpt_step", -1)) != STEP:
        raise SystemExit(f"report global_step={report.get('ckpt_step')}")
    if report.get("dtype") != "bfloat16":
        raise SystemExit(f"dtype {report.get('dtype')} is not bfloat16")
    base3 = json.loads(BASE_3K.read_text())
    base5 = json.loads(BASE_5K.read_text())
    chains_match(report, base3, "fp16_3k")
    chains_match(report, base5, "bf16_resume_5k")
    paired_3k = Path("/tmp/bf16_from0_3k_vs_fp16_3k.json")
    paired_5k = Path("/tmp/bf16_from0_3k_vs_bf16_resume_5k.json")
    for baseline, dest, label_a, branch_a in (
        (BASE_3K, paired_3k, "fp16@3000", "fp16_stopped"),
        (BASE_5K, paired_5k, "bf16_resume@5000", "bf16_resume_not_this_curve"),
    ):
        subprocess.check_call(
            [
                PYTHON,
                str(COMPARE),
                "--a",
                str(baseline),
                "--b",
                str(RAW),
                "--label-a",
                label_a,
                "--label-b",
                "bf16_from0@3000",
                "--branch-a",
                branch_a,
                "--branch-b",
                "bf16_from0_diagnostic",
                "--n-boot",
                "10000",
                "--seed",
                "0",
                "--out",
                str(dest),
            ]
        )
    vs3 = json.loads(paired_3k.read_text())
    vs5 = json.loads(paired_5k.read_text())
    protocol = {
        "dataset": DATASET,
        "split": "validation",
        "n_chains": 50,
        "chain_ids": "0-49",
        "fixed_chains": str(BASE_3K),
        "seed_base": 0,
        "per_chain_seed": "base + 100003 * chain_id, mod 2**31-1",
        "dtype": "bfloat16",
        "do_sample": False,
        "position_offset": 3,
        "chunk_len": 30,
        "execution_horizon": 12,
        "ep_len": 360,
        "bootstrap_replicates": 10000,
        "bootstrap_seed": 0,
        "diagnostic_only": True,
    }
    protocol_sha = hashlib.sha256(
        json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    code_sha = sha256_file(SR_SCRIPT)
    scores = [int(row["score"]) for row in report["chains"]]
    for row in report["chains"]:
        row["initial_state_sha256"] = canonical_state_hash(row["initial_state"])
        row["subtasks_completed"] = int(row["score"])
    report.update(
        {
            "diagnostic_only": True,
            "selects_checkpoint": False,
            "replaces_preregistered_judges": False,
            "global_step": STEP,
            "ckpt_sha256": ckpt_sha,
            "ckpt_path": str(PIN),
            "fp16_pin_not_used": str(FP16_PIN),
            "codec_files": codec_files,
            "protocol": protocol,
            "protocol_sha256": protocol_sha,
            "eval_script_sha256": code_sha,
            "config": str(CONFIG),
            "training_at_step3000": train_status,
            "scores": scores,
            "avg_len": report["avg_seq_len"],
            "paired_vs_fp16_3k": {
                "delta_score": [row["delta_score"] for row in vs3["per_chain_delta"]],
                "chains_improved": vs3["chains_improved"],
                "chains_worsened": vs3["chains_worsened"],
                "chains_unchanged": vs3["chains_unchanged"],
                "delta_avg_len": vs3["delta_avg_len"],
                "delta_avg_len_ci95": vs3["delta_avg_len_ci95"],
                "delta_sr1_ci95": vs3["delta_sr_ci95"][0],
                "delta_sr_ci95": vs3["delta_sr_ci95"],
                "note": "Different branch and precision. Not one training curve.",
            },
            "paired_vs_bf16_resume_5k": {
                "delta_avg_len": vs5["delta_avg_len"],
                "delta_avg_len_ci95": vs5["delta_avg_len_ci95"],
                "delta_sr1_ci95": vs5["delta_sr_ci95"][0],
                "chains_improved": vs5["chains_improved"],
                "chains_worsened": vs5["chains_worsened"],
                "chains_unchanged": vs5["chains_unchanged"],
                "note": "Descriptive only. The resume run is not this continuous seed.",
            },
        }
    )
    OUT.write_text(json.dumps(report, indent=2))
    log(
        f"wrote {OUT} SR1={report['SR1']:.3f} AvgLen={report['avg_seq_len']:.3f} "
        f"delta_vs_fp16_3k={vs3['delta_avg_len']:.3f} CI={vs3['delta_avg_len_ci95']}"
    )


def main() -> None:
    codec_files = codec_ok()
    wait_for_rotation()
    ckpt_sha = pin_and_check_step()
    train_status = snapshot_training_status()
    run_eval()
    assemble(ckpt_sha, codec_files, train_status)


if __name__ == "__main__":
    main()
