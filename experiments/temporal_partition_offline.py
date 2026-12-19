"""Measure normalized early-plan coverage on frozen LIBERO and Robomimic policies."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def sha(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


class Collector:
    def __init__(self, horizon, execute):
        self.horizon, self.execute = horizon, execute
        self.rows = []

    def add(self, key, leaves, weights):
        iv = leaves.detach().cpu().numpy().reshape(-1, 2)
        w = weights.detach().cpu().numpy().reshape(self.horizon, -1)
        if (iv.shape != (16, 2) or w.shape[1] != 16 or iv[0, 0] != 0 or iv[-1, 1] != self.horizon
                or not np.array_equal(iv[1:, 0], iv[:-1, 1]) or np.any(iv[:, 1] <= iv[:, 0])
                or not np.isfinite(w).all()):
            raise ValueError("Invalid 16-leaf partition or readout weights")
        np.testing.assert_allclose(w.sum(1), 1, atol=1e-6, rtol=0)
        self.rows.append(dict(observation=key, intervals=iv.tolist(), weights=w.tolist()))

    def summary(self):
        iv = np.asarray([r["intervals"] for r in self.rows])
        w = np.asarray([r["weights"] for r in self.rows])
        width = iv[..., 1] - iv[..., 0]
        early = np.clip(self.execute - iv[..., 0], 0, width) / width
        equivalent = float(early.sum(1).mean())
        uniform = 16 * self.execute / self.horizon
        boundaries = iv[:, :-1, 1]
        effective = 1 / np.square(w).sum(-1)
        return dict(frames=len(iv), early_leaf_equivalents=equivalent, uniform_leaf_equivalents=uniform,
                    early_density_relative_pct=100 * (equivalent / uniform - 1),
                    mean_boundary_std_steps=float(boundaries.std(0).mean()),
                    mean_boundary_std_fraction=float(boundaries.std(0).mean() / self.horizon),
                    mean_leaf_width_steps=width.mean(0).tolist(), effective_leaves_per_command=effective.mean(0).tolist(),
                    leaves_at_least_5pct_per_command=(w >= .05).mean(0).sum(-1).tolist())


def robomimic(args):
    import h5py

    from robomimic_square_tree_exits import load_trained
    from robomimic_tasks import camera_keys, proprio_keys

    policy, parent, snapshot = load_trained(args)
    if parent["task"] not in ("can", "lift") or not policy.model.hierarchical or policy.model.exit_depth != 24:
        raise ValueError("Expected a full K-34 Tree on Can or Lift")
    if sha(args.dataset) != parent["dataset_sha256"]:
        raise ValueError("The HDF5 dataset differs from the checkpoint")
    result = Collector(20, policy.execute)
    keys = (*proprio_keys(parent["task"]), *camera_keys(parent["task"]))
    saved = []
    hook = policy.model.register_forward_hook(lambda _m, _i, out: saved.append((out["leaves"], out["weights"])))
    try:
        with h5py.File(args.dataset, "r") as dataset:
            for demo in parent["episode_splits"]["valid"]:
                group = dataset["data"][demo]
                last = len(group["actions"]) - result.horizon
                if last < 0:
                    continue
                for step in np.linspace(0, last, min(3, last + 1), dtype=int):
                    policy.start_episode()
                    policy(ob={k: group["obs"][k][step] for k in keys})
                    result.add([demo, int(step)], *saved.pop())
    finally:
        hook.remove()
    return {f"{parent['task']}_L24": (result, dict(checkpoint=snapshot["weights_sha256"], dataset=parent["dataset_sha256"]))}


@torch.inference_mode()
def libero(args):
    import k20_data
    import k21_data
    import k21_model
    import k34_policy
    from libero.libero import benchmark

    plan = read(args.plan)
    data = k21_data.load_prepared(require_teacher=False)
    suite = benchmark.get_benchmark_dict()["libero_10"]()
    instructions = [suite.get_task(i).language for i in range(10)]
    groups = {name: [] for name in instructions}
    for i in data["val_rows"]:
        name = str(data["task"][i])
        if name in groups:
            groups[name].append(int(i))
    if len(groups) != 10 or not any(len(group) >= 6 for group in groups.values()):
        raise ValueError("The cache has no usable LIBERO-Long validation tasks")
    missing = [name for name, group in groups.items() if len(group) < 6]
    rng = np.random.default_rng(101)
    rows = [(task, int(i)) for task, group in groups.items() if len(group) >= 6
            for i in rng.choice(group, size=6, replace=False)]
    bar = k21_data.load_bar(torch.device(args.device), data["prep_report"]["bar_pin"])
    results = {}
    for seed in (0, 1):
        result = Collector(20, 8)
        spec = plan["arms"][k34_policy.label("parents_attn24", seed, 24)]["spec"]
        tree, _, _, _ = k34_policy.load_trained(torch, "parents_attn24", seed, 24, spec, args.device)
        tree.collect = False
        tree.checkpoint = False
        for task, i in rows:
            state = data["state8"][[i]]
            batch = k20_data.prompt_batch(bar, [np.asarray(data["IMG"][i])], k20_data.norm_states(state), data["task"][[i]].tolist())
            with torch.autocast("cuda", dtype=torch.float16):
                out = tree(batch, int(data["pos_offset"][i]), torch.as_tensor(k21_model.state11(state), device=args.device))
            result.add([task, i], out["leaves"], out["weights"])
        results[f"libero_BAR_s{seed}_L24"] = result, dict(checkpoint_sha1=spec["ckpt_sha1"], plan=sha(args.plan),
                                                       excluded_tasks_without_validation_windows=missing)
        del tree
    return results


@torch.inference_mode()
def smolvla(args):
    from smolvla_latency import frames
    from smolvla_policy import Policy, load
    from smolvla_prepare import H, R, sources
    from smolvla_train import restore

    expected = read(args.prepared / "sources.json")
    if any(expected[k] != v for k, v in sources(args.root, dataset=False).items()):
        raise ValueError("SmolVLA base model or processors changed")
    native, pre, post = load(args.root, args.device)
    tree = restore(native, args.checkpoint, args.prepared)
    if tree is None or tree.mode != "tree":
        raise ValueError("Expected a SmolVLA Tree checkpoint")
    policy = Policy(native, pre, post, tree, depth=16)
    bank = read(args.prepared / "bank.json")["dev"]
    result, saved = Collector(H, R), []
    hook = tree.heads["16"].register_forward_pre_hook(lambda _m, inputs: saved.append(inputs[1:]))
    try:
        for meta_path in sorted(args.frames.glob("*.json")):
            if not meta_path.stem.isdecimal():
                continue
            i = int(meta_path.stem)
            row, observation, meta = frames(args.frames, i, bank[i])
            policy.reset(row)
            policy.plan(observation[0])
            result.add([row["task_id"], row["init_id"], meta["sha"]], *saved.pop())
    finally:
        hook.remove()
    return {"smolvla_tree_L16": (result, dict(checkpoint=sha(args.checkpoint), prepared=sha(args.prepared / "sources.json")))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", required=True, type=Path)
    sub = p.add_subparsers(dest="family", required=True)
    r = sub.add_parser("robomimic")
    r.add_argument("--run", required=True, type=Path)
    r.add_argument("--dataset", required=True, type=Path)
    l = sub.add_parser("libero")
    l.add_argument("--plan", required=True, type=Path)
    s = sub.add_parser("smolvla")
    for name in ("prepared", "checkpoint", "frames", "root"):
        s.add_argument(f"--{name}", required=True, type=Path)
    args = p.parse_args()
    args.profile = "v100"
    if args.out.exists():
        p.error("Choose a fresh output path")
    results = {"robomimic": robomimic, "libero": libero, "smolvla": smolvla}[args.family](args)
    report = {}
    for label, (collector, provenance) in results.items():
        summary = collector.summary()
        print(label, {k: v for k, v in summary.items() if k in ("frames", "early_leaf_equivalents", "early_density_relative_pct")}, flush=True)
        report[label] = dict(horizon=collector.horizon, execute=collector.execute, provenance=provenance,
                             summary=summary, observations=collector.rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(runner_sha256=sha(__file__), results=report), allow_nan=False) + "\n")
    tmp.replace(args.out)


if __name__ == "__main__":
    main()
