#!/usr/bin/env python3
"""Reduced closed-loop SR eval for BAR VLA on CALVIN HULC chains (GPU1).

Loads Lightning ckpt, runs official get_sequences + Tasks oracle with BAR
receding-horizon control (plan 30 / execute 12). Reports SR1–SR5, AvgLen,
wall time, and extrapolates to 1000 chains. Does NOT launch full-1000.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

EP_LEN = 360
CALVIN_DT = 1.0 / 30.0
EXEC_HORIZON = 12
CHUNK_LEN = 30
POSITION_OFFSET = 3
# Snapshot the live train process loads via CODEC / the CLI override.
# SR refuses any other bytes. sha256sum of the resolved files, 2026-10-07.
PINNED_CODEC_SHA256 = {
    "config.json": "eb9eae824a561eccb5f915f2bb4008f9a54211554cfebd745525fedfe27a73c9",
    "model.safetensors": "07099e1e43bcbcffe29620128f0036c8479cbd4ac3b7d3a7d2f1987d6038f0a7",
}


def _repo_paths() -> tuple[Path, Path]:
    hicora = Path(__file__).resolve().parents[1]
    actioncodec = hicora.parent / "third_party" / "actioncodec"
    return hicora, actioncodec


def _discretize_gripper(chunk: np.ndarray) -> np.ndarray:
    out = np.asarray(chunk, dtype=np.float32).copy()
    out = np.clip(out, -1.0, 1.0)
    out[:, 6] = np.where(out[:, 6] >= 0.0, 1.0, -1.0)
    return out


def _flatten_obs(obs: dict) -> dict:
    """Map calvin_env nested obs → BAR flat keys."""
    rgb = obs["rgb_obs"] if "rgb_obs" in obs else obs
    return {
        "rgb_static": rgb["rgb_static"],
        "rgb_gripper": rgb["rgb_gripper"],
        "robot_obs": np.asarray(obs["robot_obs"], dtype=np.float32),
    }


def _build_env(hicora: Path, dataset: Path):
    env_pkg = hicora / "env" / "calvin_env"
    if str(env_pkg) not in sys.path:
        sys.path.insert(0, str(env_pkg))
    import hydra
    from hydra import initialize_config_dir
    from omegaconf import OmegaConf as OC

    merged = dataset / "validation" / ".hydra" / "merged_config.yaml"
    render_conf = OC.load(merged)
    render_conf.env.show_gui = False
    render_conf.env.use_egl = False
    render_conf.env.use_vr = False
    if "use_vr" in render_conf:
        render_conf.use_vr = False
    if "tactile" in render_conf.cameras:
        del render_conf.cameras["tactile"]
    conf_dir = str((env_pkg / "conf").resolve())
    with initialize_config_dir(config_dir=conf_dir, version_base="1.1"):
        env = hydra.utils.instantiate(
            render_conf.env, show_gui=False, use_vr=False, use_scene_info=True, use_egl=False
        )
    return env


def _build_task_oracle(hicora: Path):
    import hydra
    from hydra import initialize_config_dir

    conf = (
        hicora
        / "env"
        / "calvin"
        / "calvin_models"
        / "conf"
        / "callbacks"
        / "rollout"
        / "tasks"
        / "new_playtable_tasks.yaml"
    )
    task_cfg = OmegaConf.load(conf)
    # Tasks lives in calvin_env
    env_pkg = hicora / "env" / "calvin_env"
    if str(env_pkg) not in sys.path:
        sys.path.insert(0, str(env_pkg))
    return hydra.utils.instantiate(task_cfg)


def _load_annotations(hicora: Path):
    path = (
        hicora
        / "env"
        / "calvin"
        / "calvin_models"
        / "conf"
        / "annotations"
        / "new_playtable_validation.yaml"
    )
    return OmegaConf.load(path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_train_codec(cfg, cli_codec: str = "") -> dict:
    """Prefer the train process env/CLI path. Refuse the stale yaml path and any other hash."""
    yaml_path = str(cfg.MODEL.action_processor.kwargs.pretrained_model_name_or_path)
    env_path = os.environ.get("CODEC", "").strip()
    cli_codec = (cli_codec or "").strip()
    if cli_codec:
        source, chosen = "cli", cli_codec
    elif env_path:
        source, chosen = "CODEC", env_path
    else:
        source, chosen = "yaml", yaml_path
    path = Path(chosen).expanduser().resolve()
    if not path.is_dir():
        raise SystemExit(
            f"[sr] codec path does not exist: {path} (source={source}, yaml={yaml_path}). "
            "Refusing SR. The train override is CODEC / "
            "MODEL.action_processor.kwargs.pretrained_model_name_or_path."
        )
    files = {}
    for name, pinned in PINNED_CODEC_SHA256.items():
        file_path = path / name
        if not file_path.is_file():
            raise SystemExit(f"[sr] codec file missing: {file_path}")
        digest = _sha256_file(file_path)
        files[name] = {
            "path": str(file_path),
            "resolved": str(file_path.resolve()),
            "sha256": digest,
            "bytes": file_path.stat().st_size,
        }
        if digest != pinned:
            raise SystemExit(
                f"[sr] codec {name} sha256 {digest} != train pin {pinned}. Refusing SR."
            )
    manifest = {
        "source": source,
        "yaml_path": yaml_path,
        "resolved_dir": str(path),
        "matches_train_pin": True,
        "files": files,
    }
    print(
        f"[sr] codec_resolved={path} source={source} yaml={yaml_path} "
        f"config_sha256={files['config.json']['sha256']} "
        f"weights_sha256={files['model.safetensors']['sha256']}",
        flush=True,
    )
    return manifest


def _load_bar_from_lightning(
    *,
    cfg_path: Path,
    ckpt_path: Path,
    device: torch.device,
    dtype: torch.dtype,
    vla_processor_cls,
    codec_manifest: dict,
):
    from transformers import AutoModel, AutoProcessor

    import actioncodec  # noqa: F401
    from smolvla.bar import SmolVLABlockwiseAR

    cfg = OmegaConf.load(cfg_path)
    codec_path = codec_manifest["resolved_dir"]
    model_name = cfg.MODEL.model_name

    print(f"[sr] loading BAR backbone={model_name}", flush=True)
    model = (
        SmolVLABlockwiseAR.from_pretrained(
            pretrained_model_name_or_path=model_name,
            trust_remote_code=True,
            torch_dtype=torch.float32,
            token_budget=int(cfg.MODEL.action_processor.token_len),
            num_blocks=3,
            action_vocab_size=int(cfg.MODEL.action_processor.vocab_size),
            _attn_implementation="sdpa",
        )
        .to(device)
        .eval()
    )

    print(f"[sr] loading lightning ckpt={ckpt_path}", flush=True)
    blob = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state = blob.get("state_dict", blob)
    filtered = {}
    for key, val in state.items():
        if key.startswith("model."):
            filtered[key[len("model.") :]] = val
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    print(
        f"[sr] load_state_dict missing={len(missing)} unexpected={len(unexpected)} "
        f"global_step={blob.get('global_step')}",
        flush=True,
    )
    model = model.to(device=device, dtype=dtype).eval()

    print(
        f"[sr] codec_before_load path={codec_path} "
        f"weights={codec_manifest['files']['model.safetensors']['resolved']}",
        flush=True,
    )
    action_processor = AutoModel.from_pretrained(codec_path, trust_remote_code=True)
    action_processor = action_processor.to(device).eval()
    vl_processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    vl_processor.image_processor.do_image_splitting = False
    vl_processor.image_processor.do_resize = False
    processor = vla_processor_cls(
        action_processor, vl_processor, **OmegaConf.to_container(cfg.MODEL.vla_processor.kwargs)
    )
    return model, processor, int(blob.get("global_step") or -1)


class BarCalvinPolicy:
    """CalvinBaseModel-like: step(obs, lang) with 30→12 receding horizon."""

    def __init__(self, model, processor, device, dtype, prompt_template):
        self.model = model
        self.processor = processor
        self.device = device
        self.dtype = dtype
        self.prompt_template = prompt_template
        self._buf: list[np.ndarray] = []
        self.lang = ""
        self.infer_seconds = 0.0
        self.infer_calls = 0
        self.action_chunks = 0
        self.env_steps = 0
        self.chain_id = None
        self._printed_codec_decode_path = False

    def reset(self):
        self._buf = []

    def _predict_chunk(self, obs: dict) -> np.ndarray:
        flat = _flatten_obs(obs)
        images = [
            Image.fromarray(np.asarray(flat["rgb_static"]).astype(np.uint8, copy=False)),
            Image.fromarray(np.asarray(flat["rgb_gripper"]).astype(np.uint8, copy=False)),
        ]
        messages = self.prompt_template(
            flat["robot_obs"],
            None,
            self.lang,
            mode="discrete",
            action_vocab_size=2048,
            action_token_len=48,
        )
        texts = self.processor.apply_chat_template([messages], add_generation_prompt=True)
        batch = self.processor(
            text=texts,
            images=[images],
            return_tensors="pt",
            padding=True,
            padding_side="left",
        )
        batch = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}
        for k, v in list(batch.items()):
            if torch.is_tensor(v) and v.is_floating_point():
                batch[k] = v.to(dtype=self.dtype)

        t0 = time.perf_counter()
        with torch.inference_mode():
            tokens = self.model.generate(
                **batch, return_dict=True, position_offset=POSITION_OFFSET, do_sample=False
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.infer_seconds += time.perf_counter() - t0
        self.infer_calls += 1
        self.action_chunks += 1

        codec = self.processor.action_processor
        codec_path = str(getattr(codec, "name_or_path", "") or "")
        if not self._printed_codec_decode_path:
            print(f"[sr] codec_before_decode path={codec_path}", flush=True)
            self._printed_codec_decode_path = True
        codec.to(self.device, torch.float32)
        decoded = codec.decode(tokens.tolist())[0]
        chunk = np.asarray(decoded, dtype=np.float32)
        if chunk.ndim == 3 and chunk.shape[0] == 1:
            chunk = chunk[0]
        if chunk.ndim != 2 or chunk.shape[-1] != 7:
            raise RuntimeError(f"decoded action shape {chunk.shape}, expected (T,7)")
        if not np.isfinite(chunk).all():
            raise RuntimeError(
                "non-finite decoded action "
                f"chain_id={getattr(self, 'chain_id', None)} lang={self.lang!r} "
                f"shape={tuple(chunk.shape)}"
            )
        if chunk.shape[0] > CHUNK_LEN:
            chunk = chunk[:CHUNK_LEN]
        elif chunk.shape[0] < CHUNK_LEN:
            pad = np.zeros((CHUNK_LEN - chunk.shape[0], 7), dtype=np.float32)
            pad[:, 6] = -1.0
            chunk = np.concatenate([chunk, pad], axis=0)
        return _discretize_gripper(chunk)

    def step(self, obs: dict, lang: str) -> np.ndarray:
        self.lang = lang
        if not self._buf:
            chunk = self._predict_chunk(obs)
            self._buf = [chunk[i].copy() for i in range(EXEC_HORIZON)]
        self.env_steps += 1
        action = self._buf.pop(0)
        if not np.isfinite(action).all():
            raise RuntimeError(
                "non-finite environment action "
                f"chain_id={self.chain_id} lang={lang!r}"
            )
        return action


def _rollout_subtask(env, policy: BarCalvinPolicy, task_oracle, subtask: str, lang: str, ep_len: int) -> bool:
    """Official evaluate_policy.rollout semantics with BAR chunk policy."""
    obs = env.get_obs()
    policy.reset()
    start_info = env.get_info()
    for _ in range(ep_len):
        action = policy.step(obs, lang)
        step_out = env.step(np.asarray(action, dtype=np.float64))
        if len(step_out) == 4:
            obs, _r, _done, current_info = step_out
        else:
            obs, _r, _term, _trunc, current_info = step_out
        hit = task_oracle.get_task_info_for_set(start_info, current_info, {subtask})
        if len(hit) > 0:
            return True
    return False


def _evaluate_sequence(env, policy, task_oracle, initial_state, eval_sequence, val_annotations, ep_len):
    import calvin_hicora_helpers_ns as helpers

    robot_obs, scene_obs = helpers.get_env_state_for_initial_condition(initial_state)
    env.reset(robot_obs=robot_obs, scene_obs=scene_obs)
    success_counter = 0
    for subtask in eval_sequence:
        lang = val_annotations[subtask][0]
        ok = _rollout_subtask(env, policy, task_oracle, subtask, str(lang), ep_len)
        if ok:
            success_counter += 1
        else:
            return success_counter
    return success_counter


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt",
        default="/datasets/labuser/checkpoints/vla/production_s0/latest/last.ckpt",
    )
    parser.add_argument(
        "--config",
        default="config/train/bar_calvin_production_s0_h100_1gpu.yaml",
    )
    parser.add_argument(
        "--dataset",
        default="/datasets/labuser/calvin_full/task_D_D/task_D_D",
    )
    parser.add_argument("--n-chains", type=int, default=0, help="0 = calibrate then auto-pick")
    parser.add_argument("--budget-hours", type=float, default=4.5)
    parser.add_argument("--n-min", type=int, default=50)
    parser.add_argument("--n-max", type=int, default=100)
    parser.add_argument("--calibrate-only", action="store_true")
    parser.add_argument("--ep-len", type=int, default=EP_LEN)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"))
    parser.add_argument("--out", default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--expect-step", type=int, default=-1)
    parser.add_argument(
        "--fixed-chains",
        default="",
        help="Use sequence and initial_state from a previous SR JSON. Does not call get_sequences.",
    )
    parser.add_argument(
        "--codec",
        default="",
        help="RVQ directory. Overrides CODEC and the yaml path. Empty uses CODEC, then yaml.",
    )
    args = parser.parse_args()

    hicora, actioncodec = _repo_paths()
    # Only actioncodec on path for utils package; load helpers via importlib.
    sys.path.insert(0, str(actioncodec))

    import importlib.util

    helpers_path = hicora / "evaluator" / "calvin_hulc_helpers.py"
    hs = importlib.util.spec_from_file_location("calvin_hicora_helpers_ns", helpers_path)
    helpers = importlib.util.module_from_spec(hs)
    sys.modules["calvin_hicora_helpers_ns"] = helpers
    assert hs.loader is not None
    hs.loader.exec_module(helpers)

    from utils import prompt_template
    from utils.vla_tokenizer import VisionLanguageActionProcessor

    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    dtype = dtype_map[args.dtype]
    device = torch.device(args.device)
    mem_frac = os.environ.get("SR_MAX_MEMORY_FRACTION", "").strip()
    if mem_frac and device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(mem_frac), device.index or 0)
        print(f"[sr] memory_fraction={mem_frac}", flush=True)
    # Greedy argmax does not sample. These flags do not make PyBullet bitwise deterministic.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        cfg_path = actioncodec / args.config
    cfg = OmegaConf.load(cfg_path)
    codec_manifest = resolve_train_codec(cfg, args.codec)
    ckpt_path = Path(args.ckpt)
    dataset = Path(args.dataset)

    model, processor, ckpt_step = _load_bar_from_lightning(
        cfg_path=cfg_path,
        ckpt_path=ckpt_path,
        device=device,
        dtype=dtype,
        vla_processor_cls=VisionLanguageActionProcessor,
        codec_manifest=codec_manifest,
    )
    if int(args.expect_step) >= 0 and int(ckpt_step) != int(args.expect_step):
        raise SystemExit(f"global_step {ckpt_step} != expect-step {args.expect_step}")
    policy = BarCalvinPolicy(model, processor, device, dtype, prompt_template)

    get_sequences = helpers.ensure_get_sequences()
    task_oracle = _build_task_oracle(hicora)
    val_annotations = _load_annotations(hicora)
    env = _build_env(hicora, dataset)

    if args.fixed_chains:
        locked = json.loads(Path(args.fixed_chains).read_text())
        by_id = {int(row["chain_id"]): row for row in locked["chains"]}
        missing_ids = [i for i in range(1000) if i not in by_id]
        if missing_ids and missing_ids[0] < 50:
            raise SystemExit(f"fixed chains missing ids starting at {missing_ids[0]}")
        all_sequences = [(by_id[i]["initial_state"], by_id[i]["sequence"]) for i in range(len(by_id))]
        print(
            f"[sr] locked sequences from {args.fixed_chains} n={len(all_sequences)} ckpt_step={ckpt_step}",
            flush=True,
        )
    else:
        # Always generate full 1000 order then take prefix (deterministic with temp_seed(0) inside).
        print("[sr] generating official sequences…", flush=True)
        all_sequences = get_sequences(1000, num_workers=4)
        print(f"[sr] got {len(all_sequences)} sequences, ckpt_step={ckpt_step}", flush=True)

    def run_n(n: int, label: str) -> tuple[list[int], list[dict], float]:
        seqs = all_sequences[:n]
        results: list[int] = []
        details: list[dict] = []
        wall0 = time.perf_counter()
        for i, (initial_state, eval_sequence) in enumerate(seqs):
            eval_sequence = list(eval_sequence)
            chain_seed = (int(args.seed) + 100003 * int(i)) % (2**31 - 1)
            np.random.seed(chain_seed)
            torch.manual_seed(chain_seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(chain_seed)
            policy.chain_id = int(i)
            t0 = time.perf_counter()
            infer0, calls0 = policy.infer_seconds, policy.infer_calls
            chunks0, steps0 = policy.action_chunks, policy.env_steps
            score = _evaluate_sequence(
                env,
                policy,
                task_oracle,
                initial_state,
                eval_sequence,
                val_annotations,
                int(args.ep_len),
            )
            wall = time.perf_counter() - t0
            results.append(int(score))
            details.append(
                {
                    "chain_id": i,
                    "chain_seed": chain_seed,
                    "score": int(score),
                    "sequence": eval_sequence,
                    "initial_state": dict(initial_state),
                    "wall_seconds": round(wall, 3),
                    "infer_seconds": round(policy.infer_seconds - infer0, 3),
                    "infer_calls": int(policy.infer_calls - calls0),
                    "decoder_calls": int(policy.infer_calls - calls0),
                    "action_chunks": int(policy.action_chunks - chunks0),
                    "env_steps": int(policy.env_steps - steps0),
                }
            )
            srs = helpers.count_success(results)
            print(
                f"[sr:{label}] {i + 1}/{n} score={score}/5 wall={wall:.1f}s "
                + " ".join(f"SR{k}={srs[k - 1] * 100:.1f}%" for k in range(1, 6)),
                flush=True,
            )
        return results, details, time.perf_counter() - wall0

    # A fixed --n-chains does not roll chain 0 twice. The old calibrate pass
    # advanced PyBullet and then threw the score away, so chain 0 was not
    # drawn from the same fresh state as the other chains.
    calibrate_rollout = "skipped_n_chains_fixed"
    per_chain = None
    if args.n_chains > 0 and not args.calibrate_only:
        n = int(args.n_chains)
        budget_limited = False
        print(
            f"[sr] calibrate skipped; scored chains use per-chain seeds from {args.seed}",
            flush=True,
        )
    else:
        print("[sr] calibrate N=1…", flush=True)
        cal_results, cal_details, cal_wall = run_n(1, "cal")
        per_chain = cal_details[0]["wall_seconds"]
        calibrate_rollout = "ran_then_discarded"
        print(f"[sr] calibrate wall_s/chain={per_chain:.1f} score={cal_results[0]}", flush=True)

    if args.calibrate_only:
        out = {
            "mode": "calibrate",
            "ckpt": str(ckpt_path),
            "ckpt_step": ckpt_step,
            "wall_seconds_per_chain": per_chain,
            "calibrate_score": cal_results[0],
            "calibrate_detail": cal_details[0],
            "codec": codec_manifest,
            "calibrate_rollout": calibrate_rollout,
        }
        out_path = Path(args.out) if args.out else hicora / "results" / "hulc" / "calibrate_sr.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2))
        print(f"[sr] wrote {out_path}", flush=True)
        env.close()
        return 0

    if args.n_chains > 0:
        n = int(args.n_chains)
        budget_limited = False
    else:
        n = int(args.budget_hours * 3600 / max(per_chain, 1e-3))
        budget_limited = False
        if n < args.n_min:
            # still run what fits; mark limited
            n = max(1, n)
            budget_limited = True
        n = min(max(n, 1), args.n_max)
        # if even n_min exceeds budget, clamp further
        if per_chain * args.n_min > args.budget_hours * 3600:
            n = max(1, int(args.budget_hours * 3600 / max(per_chain, 1e-3)))
            budget_limited = True
            n = min(n, args.n_max)

    print(f"[sr] running N={n} (budget_h={args.budget_hours}, limited={budget_limited})", flush=True)
    results, details, wall_total = run_n(n, "eval")
    srs = helpers.count_success(results)
    avg_len = float(np.mean(results)) if results else 0.0
    mean_chain = wall_total / max(len(results), 1)
    extrap_1000_h = (mean_chain * 1000) / 3600.0
    recommend_full = extrap_1000_h <= 7.0

    report = {
        "mode": "reduced_sr",
        "ckpt": str(ckpt_path),
        "ckpt_step": ckpt_step,
        "dataset": str(dataset),
        "n_chains": len(results),
        "ep_len": int(args.ep_len),
        "execution_horizon": EXEC_HORIZON,
        "chunk_length": CHUNK_LEN,
        "budget_hours": args.budget_hours,
        "budget_limited": budget_limited,
        "oracle_status": "calvin_env.envs.tasks.Tasks + new_playtable_tasks.yaml (vendored helpers; no pyhash)",
        "avg_seq_len": avg_len,
        "SR1": srs[0],
        "SR2": srs[1],
        "SR3": srs[2],
        "SR4": srs[3],
        "SR5": srs[4],
        "chain_sr_pct": {f"SR{i+1}": round(srs[i] * 100, 2) for i in range(5)},
        "wall_seconds_total": round(wall_total, 3),
        "wall_seconds_per_chain_mean": round(mean_chain, 3),
        "calibrate_wall_seconds_per_chain": per_chain,
        "calibrate_rollout": calibrate_rollout,
        "codec": codec_manifest,
        "determinism": {
            "base_seed": int(args.seed),
            "per_chain_seed": "base_seed + 100003 * chain_id, mod 2**31-1",
            "do_sample": False,
            "position_offset": POSITION_OFFSET,
            "cudnn_deterministic": True,
            "cudnn_benchmark": False,
            "torch_deterministic_algorithms": False,
            "physics_note": (
                "PyBullet is not bitwise deterministic. The paired interval "
                "includes rollout noise as well as the policy change. "
                "Chain 0 is not pre-rolled when --n-chains is set."
            ),
        },
        "infer_seconds_total": round(policy.infer_seconds, 3),
        "infer_calls_total": int(policy.infer_calls),
        "extrapolated_wall_hours_1000": round(extrap_1000_h, 3),
        "recommend_full_1000": recommend_full,
        "score_histogram": dict(Counter(results)),
        "chains": details,
        "device": str(device),
        "dtype": args.dtype,
    }

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = Path(args.out) if args.out else (
        hicora / "results" / "hulc" / f"reduced_sr_s0_10k_{stamp}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in report if k != "chains"}, indent=2), flush=True)
    print(f"[sr] wrote {out_path}", flush=True)
    try:
        env.close()
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
