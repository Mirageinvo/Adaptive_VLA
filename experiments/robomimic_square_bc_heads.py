#!/usr/bin/env python3
"""Fit paired continuous Square heads on a frozen visual BC-RNN/GMM."""

import argparse
from collections import deque
import hashlib
from importlib import metadata
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

import k21_tree
from k21_model import loss_fn
from robomimic_actions import DIM, EXECUTE, HORIZON, codec_actions, simulator_actions
from robomimic_can_bar_eval import evaluation_plan, restore_trainable
from robomimic_can_bar_train import checkpoint_sr, save_trainable
from robomimic_can_bc import RGB_KEYS, RGB_SIZE, verify_dataset
from robomimic_can_bc_eval import reference_starts, resized_observation
from robomimic_can_replay import (
    PROPRIO, SQUARE_REPORTS, SQUARE_ROOT, lock_output, read_masks, sha256, source_metadata, write_json,
)


MODES = ("bc_tree", "bc_flat")
DEV96_SEEDS = list(range(54000, 54096))
PARITY_STEPS = 24
OBS_KEYS = (*PROPRIO, *RGB_KEYS)
SIMULATOR_PACKAGES = ("robomimic", "robosuite", "mujoco")
MODEL_SOURCES = ("k21_tree.py", "k21_model.py", "robomimic_can_bc.py", "robomimic_can_bc_eval.py")
# The original dev32 runner has the same model and observation processing.
DEV32_RUNNER_SHA256 = "c62a7c1327f8c47377ab6e87b131f3aace275049c6eb35fbbafc23accc610f34"


def model_sources():
    script = Path(__file__)
    return {name: sha256(script.with_name(name)) for name in (script.name, *MODEL_SOURCES)}


class RecurrentFeatures:
    """Use the observation encoder and LSTM of the stock policy, before its GMM decoder."""

    def __init__(self, policy):
        self.policy = policy
        algo = policy.policy
        actor = algo.nets["policy"]
        self.encoder = actor.nets["encoder"]
        self.lstm = actor.nets["rnn"].nets
        self.horizon = algo._rnn_horizon
        self.device = algo.device
        if (not isinstance(self.lstm, nn.LSTM) or self.lstm.bidirectional or algo._rnn_is_open_loop
                or actor._is_goal_conditioned or self.horizon != 10):
            raise SystemExit("Expected the closed-loop visual BC-RNN with an LSTM reset every 10 calls")
        self.encoder.requires_grad_(False)
        self.lstm.requires_grad_(False)
        self.start_episode()

    def start_episode(self):
        self.policy.start_episode()
        self.step = 0
        self.hidden = None

    @torch.no_grad()
    def __call__(self, ob):
        inputs = self.policy._prepare_observation(resized_observation(ob))
        encoded = self.encoder(obs=inputs)
        if self.step % self.horizon == 0:
            self.hidden = None
        _, self.hidden = self.lstm(encoded[:, None], self.hidden)
        self.step += 1
        return self.hidden[0][-1]

    @torch.no_grad()
    def verify_parity(self, observations):
        self.start_episode()
        error = 0.0
        for i, ob in enumerate(observations[:PARITY_STEPS], 1):
            self(ob)
            self.policy(ob=resized_observation(ob))
            stock = self.policy.policy
            if stock._rnn_counter != self.step or self.step != i:
                raise RuntimeError("The cached and stock policies advanced the LSTM at different steps")
            for actual, expected in zip(self.hidden, stock._rnn_hidden_state):
                error = max(error, float((actual - expected).abs().max()))
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6, msg=f"LSTM state at observation {i}")
        if self.step != PARITY_STEPS:
            raise RuntimeError(f"LSTM parity requires at least {PARITY_STEPS} observations")
        self.start_episode()
        return error


class ActionHead(nn.Module):
    def __init__(self, mode, input_size, width, seed):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown BC head mode: {mode}")
        self.mode = mode
        geom = k21_tree.build(torch)
        self.geom = geom
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.project = nn.Linear(input_size, width)
            self.slots = nn.Parameter(torch.randn(1, 16, width) * 0.02)
            self.refine = nn.Sequential(nn.Linear(width, width), nn.GELU())
            self.readout = geom["Readout"](width, -np.ones(6), np.ones(6))
            if mode == "bc_tree":
                self.durations = geom["Head"](width)
                self.splits = nn.ModuleList(geom["Head"](width) for _ in range(2))
                self.expansions = nn.ModuleList(geom["Expand"](width, init=0) for _ in range(2))
        intervals, weights = k21_tree.fixed_leaves(torch)
        self.register_buffer("fixed_intervals", intervals)
        self.register_buffer("fixed_weights", weights)

    def forward(self, feature):
        leaves = self.project(feature)[:, None] + self.slots
        if self.mode == "bc_tree":
            roots = leaves.reshape(len(leaves), 4, 4, -1).mean(dim=2)
            node = roots
            intervals = self.geom["root"](self.durations(node))
            weights = self.geom["root_weights"](intervals)
            for split, expand in zip(self.splits, self.expansions):
                children, boundary = self.geom["split"](intervals, split(node))
                weights = self.geom["split_weights"](weights, intervals, boundary)
                intervals, node = children, expand(node, children)
            leaves = leaves + (node - roots.repeat_interleave(4, dim=1))
        else:
            intervals = self.fixed_intervals.expand(len(leaves), -1, -1)
            weights = self.fixed_weights.expand(len(leaves), -1, -1)
        return self.readout(leaves + self.refine(leaves), intervals, weights)


class BCChunkPolicy:
    temporal_ensemble = False

    def __init__(self, backbone, head, execute):
        self.backbone, self.head, self.execute = backbone, head, execute
        self.device = backbone.device

    def start_episode(self):
        self.backbone.start_episode()
        self.pending = deque()
        self.chunk_ms = []

    def rollout_metadata(self):
        return dict(policy_mode=self.head.mode, action_output="continuous_actions", plan_horizon=HORIZON,
                    rnn_horizon=self.backbone.horizon, recurrent_calls_per_step=1)

    @torch.no_grad()
    def __call__(self, ob):
        started = perf_counter() if not self.pending else None
        feature = self.backbone(ob)
        if started is not None:
            output = self.head(feature)
            if not torch.isfinite(output["grip_logit"]).all():
                raise FloatingPointError("Nonfinite BC head gripper logits")
            grip = torch.where(output["grip_logit"] > 0, 1.0, -1.0)
            actions = torch.cat((output["arm"], grip[..., None]), dim=-1)[0].cpu().numpy()
            self.pending.extend(simulator_actions(actions[:self.execute]))
            self.chunk_ms.append(1000 * (perf_counter() - started))
        return self.pending.popleft()


def load_backbone(checkpoint, device):
    from robomimic.algo import BC_RNN_GMM
    from robomimic.utils.file_utils import policy_from_checkpoint

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = json.loads(saved["config"])
    env = saved["env_metadata"]
    shapes = saved["shape_metadata"]["all_shapes"]
    if (env["env_name"] != "NutAssemblySquare" or saved["algo_name"] != "bc"
            or cfg["experiment"]["name"] not in ("square_bc_rnn_gmm", "square_bc_rnn_gmm_smoke")
            or any(tuple(shapes[key]) != (3, RGB_SIZE, RGB_SIZE) for key in RGB_KEYS)):
        raise SystemExit(f"{checkpoint}: expected a visual Square BC-RNN/GMM checkpoint")
    policy, _ = policy_from_checkpoint(ckpt_dict=saved, device=device)
    if not isinstance(policy.policy, BC_RNN_GMM):
        raise SystemExit(f"{checkpoint}: expected a Square BC-RNN/GMM policy")
    return RecurrentFeatures(policy), env


def episode_observations(episode, count):
    series = {key: episode["obs"][key][:count] for key in OBS_KEYS}
    return [{key: value[i] for key, value in series.items()} for i in range(count)]


def verify_dataset_parity(backbone, dataset):
    import h5py

    with h5py.File(dataset, "r") as source:
        source_metadata(source, "square")
        masks, _ = read_masks(source, sorted(source["data"]), seed=0)
        errors = {}
        for split, demos in masks.items():
            demo = next(name for name in demos if len(source["data"][name]["actions"]) >= PARITY_STEPS)
            observations = episode_observations(source["data"][demo], PARITY_STEPS)
            errors[split] = backbone.verify_parity(observations)
            print(f"{split}/{demo}: matched stock LSTM through 24 calls, max difference {errors[split]:.3g}", flush=True)
    return errors


def feature_cache(backbone, dataset, path, identity):
    import h5py

    manifest = path.with_suffix(".json")
    with lock_output(path):
        if path.exists() and manifest.exists():
            saved = json.loads(manifest.read_text(encoding="utf-8"))
            if saved["identity"] != identity or saved["cache_sha256"] != sha256(path):
                raise SystemExit(f"{path}: cache belongs to another backbone, dataset or feature implementation")
        else:
            arrays = {}
            with h5py.File(dataset, "r") as source:
                source_metadata(source, "square")
                masks, split_source = read_masks(source, sorted(source["data"]), seed=0)
                if split_source != "source" or tuple(map(len, masks.values())) != (180, 20):
                    raise SystemExit("Expected the official Square/PH 180/20 demonstration split")
                for split, demos in masks.items():
                    features, targets = [], []
                    for index, name in enumerate(demos, 1):
                        episode = source["data"][name]
                        actions = codec_actions(episode["actions"][:])
                        count = len(actions) - HORIZON + 1
                        if count <= 0:
                            continue
                        backbone.start_episode()
                        for t, ob in enumerate(episode_observations(episode, count)):
                            features.append(backbone(ob)[0].cpu().numpy())
                            targets.append(actions[t:t + HORIZON])
                        if index % 20 == 0 or index == len(demos):
                            print(f"Cached {split}: {index}/{len(demos)} demos, {len(features)} windows", flush=True)
                    arrays[f"{split}_features"] = np.stack(features)
                    arrays[f"{split}_actions"] = np.stack(targets)
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as handle:
                np.savez(handle, **arrays)
            digest = sha256(tmp)
            tmp.replace(path)
            write_json(manifest, dict(identity=identity, cache_sha256=digest))
        with np.load(path, allow_pickle=False) as archive:
            return {split: tuple(torch.from_numpy(archive[f"{split}_{key}"]).to(backbone.device)
                                 for key in ("features", "actions")) for split in ("train", "valid")}


def load_parent(args):
    candidates = []
    folder = args.bc_run.resolve()
    visited = set()
    source_sha = parent_sha = parent_final_updates = None
    while folder is not None:
        manifest = folder / "square_bc_rnn_gmm.json"
        if folder in visited or not manifest.exists():
            raise SystemExit(f"{manifest}: invalid Square BC training lineage")
        visited.add(folder)
        if parent_sha is not None and sha256(manifest) != parent_sha:
            raise SystemExit(f"{manifest}: a parent BC manifest changed")
        run = json.loads(manifest.read_text(encoding="utf-8"))
        if (run["status"] != "completed" or run["task"] != "square"
                or parent_final_updates is not None and run["updates"] != parent_final_updates):
            raise SystemExit("Finish and evaluate the Square BC-RNN before starting the heads")
        source_sha = source_sha or run["source_sha256"]
        if run["source_sha256"] != source_sha:
            raise SystemExit("BC stages must share the same source dataset")
        initial, per_epoch = run.get("initial_updates", 0), run["updates_per_epoch"]
        if "evaluation_steps" in run:
            steps = run["evaluation_steps"]
        else:
            interval = run["checkpoint_every_epochs"]
            epochs = sorted({*range(interval, run["epochs"] + 1, interval), run["epochs"]})
            steps = [epoch * per_epoch for epoch in epochs]
        for step in steps:
            path = folder / f"dev32_step_{step}.json"
            if not path.exists():
                raise SystemExit(f"{path}: BC dev32 evaluation has not finished")
            report = json.loads(path.read_text(encoding="utf-8"))
            plan = report["plan"]
            episodes = report["episodes"]
            if (report["status"] != "completed" or len(episodes) != 32 or plan["horizon"] != 400
                    or plan["seeds"] != [row["seed"] for row in episodes]):
                raise SystemExit(f"{path}: expected completed Square BC dev32 evaluation")
            paired_bank(args.reference, args.reference_train, report, report["env_metadata"], 32)
            checkpoint = Path(plan["checkpoint"])
            epoch = (step - initial) // per_epoch
            if not checkpoint.resolve().is_relative_to(folder) or checkpoint.name != f"model_epoch_{epoch}.pth":
                raise SystemExit(f"{path}: expected weights for BC update {step}")
            candidates.append((-sum(row["success"] for row in episodes), step, path, checkpoint, report))
        folder = Path(run["parent_run"]).resolve() if "parent_run" in run else None
        parent_sha, parent_final_updates = run.get("parent_run_sha256"), initial
    _, step, path, checkpoint, report = min(candidates, key=lambda row: row[:2])
    digest = sha256(checkpoint)
    if report["plan"]["checkpoint_sha256"] != digest:
        raise SystemExit(f"{checkpoint}: BC checkpoint changed after dev32")
    print(f"BC parent: {step} updates, {report['successes']}/32 on dev32, {checkpoint}", flush=True)
    return checkpoint, digest, path, report, source_sha


def paired_bank(reference, reference_train, bc, env, count):
    versions = {name: metadata.version(name) for name in SIMULATOR_PACKAGES}
    states, ref_sha, train_sha = reference_starts(reference, reference_train, 32, 400, versions, env)
    plan = bc["plan"]
    if (bc["env_metadata"] != env or plan.get("reference_report_sha256") != ref_sha
            or plan.get("reference_train_sha256", train_sha) != train_sha
            or any(plan["packages"].get(name) != version for name, version in versions.items())
            or states != {row["seed"]: row["state_sha256"] for row in bc["episodes"]}):
        raise SystemExit("Square BC dev32 and BAR must share the same simulator and initial states")
    return bc["episodes"][:count], versions


def evaluation_bank(reference, reference_train, bc, env, count, extended_path=None, *, expected_sha=None):
    anchor, versions = paired_bank(reference, reference_train, bc, env, 32)
    if extended_path is None:
        if count > len(anchor):
            raise SystemExit("Use --validation-bc-report with a completed Square BC dev96 report")
        return anchor[:count], versions, None

    payload = extended_path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if expected_sha is not None and digest != expected_sha:
        raise SystemExit(f"{extended_path}: the saved development bank changed")
    extended = json.loads(payload)
    plan, episodes = extended["plan"], extended["episodes"]
    starts = [(row["seed"], row["state_sha256"]) for row in episodes]
    anchored_starts = [(row["seed"], row["state_sha256"]) for row in anchor]
    same_policy = ("checkpoint_sha256", "horizon", "packages", "rgb_resize")
    if (extended["status"] != "completed" or extended["env_metadata"] != env
            or any(plan.get(field) != bc["plan"].get(field) for field in same_policy)
            or plan["seeds"] != DEV96_SEEDS or [seed for seed, _ in starts] != DEV96_SEEDS
            or len({state for _, state in starts}) != len(DEV96_SEEDS)
            or starts[:len(anchor)] != anchored_starts or count > len(starts)):
        raise SystemExit(f"{extended_path}: expected the same BC checkpoint and simulator on the anchored Square dev96 bank")
    return episodes[:count], versions, digest


def replay(policy, env, bank, versions, path, weights, parent_sha, parent_report_sha):
    manifest = weights.parent / "train.json"
    plan = evaluation_plan(bank, 400, policy.device, torch.cuda.get_device_name(policy.device),
                           sha256(weights), manifest, parent_report_sha, versions)
    plan["backbone_checkpoint_sha256"] = parent_sha
    with lock_output(path):
        return checkpoint_sr(policy, env, bank, plan, path, compare_bc=True)


def fit(args, mode, backbone, bank, versions, env, data, identity, bc_report_sha):
    out = args.out / mode
    report_path = out / "train.json"
    train_x, train_y = data["train"]
    valid_x, valid_y = data["valid"]
    head = ActionHead(mode, train_x.shape[1], args.width, args.seed).to(backbone.device)
    settings = dict(identity, mode=mode, seed=args.seed, execute=EXECUTE, width=args.width,
                    input_size=train_x.shape[1], steps=args.steps, batch_size=args.batch_size, lr=args.lr,
                    checkpoint_every=args.checkpoint_every, val_windows=args.val_windows, scenes=len(bank),
                    trainable_parameters=sum(p.numel() for p in head.parameters()))
    if report_path.exists():
        prior = json.loads(report_path.read_text(encoding="utf-8"))
        if prior["status"] == "completed" and all(prior.get(key) == value for key, value in settings.items()):
            print(f"Reusing completed {mode} pilot in {out}", flush=True)
            return
        raise SystemExit(f"{out}: choose a fresh head training directory")
    report = dict(settings, status="incomplete", evaluations=[])
    write_json(report_path, report)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed)
    valid = np.linspace(0, len(valid_x) - 1, min(args.val_windows, len(valid_x)), dtype=int)
    for step in range(1, args.steps + 1):
        head.train()
        batch = rng.integers(len(train_x), size=args.batch_size)
        loss = loss_fn(torch, head(train_x[batch]), train_y[batch])[0].mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite Square BC head loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step <= 4 or step % 100 == 0:
            print(f"{mode} train {step}/{args.steps}: loss={loss.item():.5f}", flush=True)
        if step % args.checkpoint_every != 0 and step != args.steps:
            continue
        head.eval()
        with torch.no_grad():
            valid_loss = loss_fn(torch, head(valid_x[valid]), valid_y[valid])[0].mean().item()
        checkpoint = out / "checkpoints" / f"step_{step:06d}"
        checkpoint.mkdir(parents=True)
        weights = checkpoint / "head_weights.pt"
        save_trainable(head, weights)
        write_json(checkpoint / "train.json", dict(report, status="completed", step=step, valid_loss=valid_loss,
                                                   weights_sha256=sha256(weights)))
        path = checkpoint / f"replay_dev{len(bank)}.json"
        result = replay(BCChunkPolicy(backbone, head, EXECUTE), env, bank, versions, path, weights,
                        identity["parent_sha256"], bc_report_sha)
        row = dict(step=step, valid_loss=valid_loss, successes=result["successes"], scenes=len(bank),
                   wins=result["wins"], losses=result["losses"], checkpoint=str(checkpoint.relative_to(out)))
        report["evaluations"].append(row)
        report["best"] = min(report["evaluations"], key=lambda r: (-r["successes"], r["valid_loss"], r["step"]))
        write_json(report_path, report)
        print(f"{mode} checkpoint {step}: {row}", flush=True)
    report["status"] = "completed"
    write_json(report_path, report)


def pilot(args):
    checkpoint, digest, bc_path, bc, source_sha = load_parent(args)
    dataset_sha = verify_dataset(args.dataset, args.dataset_manifest)
    if source_sha != dataset_sha:
        raise SystemExit("The feature cache must use the source dataset of the selected BC run")
    backbone, env = load_backbone(checkpoint, torch.device(args.device))
    bank, versions, extended_sha = evaluation_bank(
        args.reference, args.reference_train, bc, env, args.count, args.validation_bc_report,
    )
    parity = verify_dataset_parity(backbone, args.dataset)
    identity = dict(parent=str(checkpoint), parent_sha256=digest, dataset_sha256=dataset_sha,
                    model_sources=model_sources(), versions=versions,
                    torch_version=torch.__version__, pillow_version=metadata.version("pillow"),
                    device_type=backbone.device.type, rnn_horizon=backbone.horizon)
    data = feature_cache(backbone, args.dataset, args.out / "features.npz", identity)
    identity.update(parity_max_abs=parity, bc_report=str(bc_path), bc_report_sha256=sha256(bc_path),
                    reference=str(args.reference.resolve()), reference_train=str(args.reference_train.resolve()))
    if extended_sha is not None:
        identity.update(validation_bc_report=str(args.validation_bc_report.resolve()),
                        validation_bc_report_sha256=extended_sha)
    for mode in MODES:
        fit(args, mode, backbone, bank, versions, env, data, identity, extended_sha or identity["bc_report_sha256"])


def evaluate(args):
    run = args.run
    snapshot = json.loads((run / "train.json").read_text(encoding="utf-8"))
    parent, bc_path, weights = Path(snapshot["parent"]), Path(snapshot["bc_report"]), run / "head_weights.pt"
    sources = model_sources()
    dev32_sources = {**sources, Path(__file__).name: DEV32_RUNNER_SHA256}
    if (snapshot["status"] != "completed" or snapshot["model_sources"] not in (sources, dev32_sources)
            or sha256(parent) != snapshot["parent_sha256"] or sha256(weights) != snapshot["weights_sha256"]
            or sha256(bc_path) != snapshot["bc_report_sha256"]):
        raise SystemExit("BC head checkpoint, code or backbone changed")
    reference, reference_train = Path(snapshot["reference"]), Path(snapshot["reference_train"])
    saved_bank = Path(snapshot["validation_bc_report"]) if "validation_bc_report" in snapshot else None
    extended = args.validation_bc_report.resolve() if args.validation_bc_report is not None else saved_bank
    protected = {p.resolve() for p in (weights, parent, bc_path, run / "train.json", reference, reference_train,
                                        extended, saved_bank) if p is not None}
    if args.out.resolve() in protected:
        raise SystemExit("Use a separate path for the evaluation report")
    backbone, env = load_backbone(parent, torch.device(args.device))
    bc = json.loads(bc_path.read_text(encoding="utf-8"))
    expected_sha = snapshot.get("validation_bc_report_sha256") if extended == saved_bank else None
    bank, versions, extended_sha = evaluation_bank(
        reference, reference_train, bc, env, args.count, extended, expected_sha=expected_sha,
    )
    head = ActionHead(snapshot["mode"], snapshot["input_size"], snapshot["width"], snapshot["seed"]).to(backbone.device)
    restore_trainable(head, weights)
    head.eval()
    result = replay(BCChunkPolicy(backbone, head, args.execute), env, bank, versions, args.out,
                    weights, snapshot["parent_sha256"], extended_sha or snapshot["bc_report_sha256"])
    print(f"{head.mode}: {result['successes']}/{len(bank)}; W/L {result['wins']}/{result['losses']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    parity = sub.add_parser("parity", help="Compare recurrent features with stock BC on recorded sequences")
    parity.add_argument("--checkpoint", required=True, type=Path)
    fit_parser = sub.add_parser("pilot", help="Select a verified BC checkpoint and fit the two matched heads")
    fit_parser.add_argument("--bc-run", required=True, type=Path)
    fit_parser.add_argument("--reference", required=True, type=Path)
    fit_parser.add_argument("--reference-train", type=Path)
    fit_parser.add_argument("--dataset-manifest", type=Path, default=SQUARE_REPORTS / "full_dataset.json")
    fit_parser.add_argument("--steps", type=int, default=2000)
    fit_parser.add_argument("--checkpoint-every", type=int, default=1000)
    fit_parser.add_argument("--width", type=int, default=128)
    fit_parser.add_argument("--batch-size", type=int, default=64)
    fit_parser.add_argument("--val-windows", type=int, default=32)
    fit_parser.add_argument("--seed", type=int, default=101)
    fit_parser.add_argument("--lr", type=float, default=3e-4)
    rollout = sub.add_parser("evaluate", help="Reload a saved head and use a verified development bank")
    rollout.add_argument("--run", required=True, type=Path)
    rollout.add_argument("--execute", type=int, choices=(1, EXECUTE), default=EXECUTE)
    for command in (parity, fit_parser):
        command.add_argument("--dataset", type=Path, default=SQUARE_ROOT / "full_image.hdf5")
    for command in (fit_parser, rollout):
        command.add_argument("--out", required=True, type=Path)
        command.add_argument("--count", type=int, default=32)
        command.add_argument("--validation-bc-report", type=Path,
                             help="Completed BC report on Square seeds 54000–54095 for dev96")
    for command in (parity, fit_parser, rollout):
        command.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.command == "parity":
        backbone, _ = load_backbone(args.checkpoint, torch.device(args.device))
        verify_dataset_parity(backbone, args.dataset)
        return
    if not args.device.startswith("cuda:") or not 1 <= args.count <= len(DEV96_SEEDS):
        parser.error("Expected an explicit CUDA device and 1 to 96 development starts")
    torch.cuda.set_device(args.device)
    if args.command == "pilot":
        if min(args.steps, args.checkpoint_every, args.width, args.batch_size, args.val_windows) < 1 or not np.isfinite(args.lr) or args.lr <= 0:
            parser.error("Invalid head training settings")
        args.reference_train = args.reference_train or args.reference.with_name("train.json")
        with lock_output(args.out / "pilot.json"):
            pilot(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
