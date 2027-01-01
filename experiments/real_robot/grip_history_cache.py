"""Train-only augmentation. The original L8, arm outputs and all dev inputs remain frozen."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import Windows, sha256_file, write_new_json
from .grip_refit_cache import attach_features, pool
from .offline import ReplayPolicy
from .tree import model_inputs


def masked_sample(sample, neutral):
    # model_inputs builds BOTH the text prompt and numerical projection from this copy.
    state = sample["state"].copy()
    state[13] = neutral
    return dict(sample, state=state)


@torch.no_grad()
def cache(args):
    split = json.loads(args.split.read_text())
    meta = json.loads((args.bank/"manifest.json").read_text())
    if split["task"] != "stack_cans" or meta["split"] != sha256_file(args.split):
        raise ValueError("Stack Cans split mismatch")
    args.policy, args.stage, args.depth, args.device = "tree", "joint", 8, "cuda:0"
    policy = ReplayPolicy(args, split)
    if policy.digest != meta["parent"]:
        raise ValueError("Wrong L8 checkpoint")
    policy.model.requires_grad_(False)
    features, hooks = attach_features(policy.model, [8])
    cfg = policy.bar_config
    neutral = float(cfg["state_center"][13])
    args.out.mkdir()
    windows = Windows(args.root, split, "train")
    rng = np.random.default_rng(101)
    info = dict(source=sha256_file(Path(__file__)), parent=policy.digest, split=meta["split"],
                bank=sha256_file(args.bank/"manifest.json"), neutral_m=neutral, episodes={})
    for i, ep in enumerate(windows.episodes):
        name = ep["file"]
        entry = meta["episodes"][name]
        src = args.bank / (Path(name).stem + ".pt")
        if entry["partition"] != "train" or entry["episode_hash"] != ep["sha256"] or sha256_file(src) != entry["file_hash"]:
            raise ValueError("Bank episode mismatch")
        starts = torch.load(src, weights_only=True, map_location="cpu")["starts"]
        ids = sorted(rng.choice(len(starts), size=len(starts)//3, replace=False).tolist())
        outputs = []
        for b in range(0, len(ids), 4):
            samples = [masked_sample(windows[windows.bounds[i]-ep["rows"]+starts[j]], neutral) for j in ids[b:b+4]]
            batch, state = model_inputs(policy.processor, samples, cfg, policy.device, policy.dtype)
            with torch.autocast("cuda", dtype=policy.dtype):
                output = policy.model(batch, policy.offset, state, exit_depth=8)
            outputs.append((pool(features.pop(8), output["weights"]), output["grip_logit"].float()))
        x, logits = [torch.cat(rows).cpu() for rows in zip(*outputs)]
        dest = args.out/src.name
        torch.save(dict(ids=ids, x=x, logits=logits), dest)
        info["episodes"][name] = dict(count=len(ids), sha256=sha256_file(dest))
        print(i+1, name, len(ids), torch.cuda.max_memory_allocated()//2**20, flush=True)
    for hook in hooks:
        hook.remove()
    write_new_json(args.out/"manifest.json", info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("split", "root", "base", "bar-run", "tree-run", "bank", "out"):
        parser.add_argument("--"+flag, required=True, type=Path)
    cache(parser.parse_args())
