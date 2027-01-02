"""Cache fixed 7D Tree features for delta heads on the strict retimed bank."""
from argparse import ArgumentParser
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .data import sha256_file, write_new_json
from .grip_refit_cache import DEPTHS, attach_features, pool
from .offline import ReplayPolicy
from .piper_control import Limits
from .policy import decode_tree
from .stack_cans_retime import RetimedEpisode
from .tree import model_inputs


def anchors(record, windows):
    if record["partition"] == "dev":
        return range(windows)
    regular = set(np.linspace(0, windows-1, 36).astype(int).tolist())
    for event in record["events"].values():
        at = event["tick"] // 8
        regular.update(n for n in range(at-3, at+4) if 0 <= n < windows)
    return sorted(regular)


@torch.inference_mode()
def cache(args):
    manifest_path = args.bank / "manifest.json"
    spec = json.loads(manifest_path.read_text())
    loaders = [r for r in spec["episodes"] if r["status"] == "verified"]
    if (spec["audit_zero_width"] if "audit_zero_width" in spec else False) or [
            sum(r["partition"] == k for r in loaders) for k in ("train", "dev")] != [33, 4]:
        raise ValueError("Expected the strict 33 train / 4 dev bank")
    split_hash = sha256_file(args.split)
    if spec["source"]["split_sha256"] != split_hash or spec["profile_sha256"] != sha256_file(args.profile):
        raise ValueError("Bank split or profile changed")
    limits = Limits.from_mapping(json.loads(args.profile.read_text()))
    split = json.loads(args.split.read_text())
    args.policy, args.stage, args.depth = "tree", "joint", 24
    policy = ReplayPolicy(args, split)
    features, hooks = attach_features(policy.model.requires_grad_(False))
    manifest = dict(task=split["task"], split=split_hash, parent=policy.digest,
                    bank=sha256_file(manifest_path), retimed_labels=spec["source"]["labels_sha256"],
                    profile=spec["profile_sha256"], source=sha256_file(Path(__file__)),
                    state_center=policy.bar_config["state_center"], state_scale=policy.bar_config["state_scale"],
                    episodes={})
    args.out.mkdir(parents=True, exist_ok=True)
    for record in loaders:
        file = args.out / (Path(record["file"]).stem + ".pt")
        provenance = dict(bank=manifest["bank"], parent=manifest["parent"], source=manifest["source"],
                          arrays=record["arrays_sha256"])
        if file.exists():
            row = torch.load(file, map_location="cpu", weights_only=True)
            if row["provenance"] != provenance:
                raise ValueError("Incompatible existing feature block")
            count = len(row["starts"])
        else:
            ds = RetimedEpisode(args.root / record["file"], args.bank, record)
            selected = list(anchors(record, len(ds)))
            collected = []
            times = []
            for offset in range(0, len(selected), args.batch):
                samples = [ds[i] for i in selected[offset:offset+args.batch]]
                batch, state = model_inputs(policy.processor, samples, policy.bar_config, policy.device, policy.dtype)
                features.clear()
                with torch.autocast("cuda", dtype=policy.dtype):
                    result = policy.model.forward_all(batch, policy.offset, state)["exits"]
                f, prior, arm = [], [], []
                for d in DEPTHS:
                    raw = result[d]
                    view = decode_tree(raw, policy.bar_config["action_center"][:6],
                                       policy.bar_config["action_scale"][:6])
                    f.append(pool(features[d], raw["weights"]).cpu())
                    prior.append(raw["grip_logit"].float().cpu())
                    arm.append(view["joints_rad"].float().cpu())
                pack = [torch.stack(v, dim=1) for v in (f, prior, arm)]
                for name in ("state", "target", "delta", "valid", "intent"):
                    pack.append(torch.from_numpy(np.stack([s[name] for s in samples])))
                okay = [bool(np.all(np.abs(s["state"] - s["recorded_state"]) <= limits.tracking_tolerance))
                        for s in samples]
                pack.append(torch.tensor(okay))
                times.extend(s["start"] for s in samples)
                collected.append(pack)
            fields = ("x", "prior", "arm_prior", "state", "target", "delta", "valid", "intent", "paired")
            block = dict(zip(fields, (torch.cat(v) for v in zip(*collected, strict=True)), strict=True))
            stage = file.with_suffix(".pending")
            torch.save(dict(block, provenance=provenance, starts=times), stage)
            stage.replace(file)
            count = len(times)
        manifest["episodes"][record["file"]] = dict(partition=record["partition"], samples=count,
            file_hash=sha256_file(file), events=record["events"])
        print(record["partition"], record["file"], count, flush=True)
    for hook in hooks:
        hook.remove()
    write_new_json(args.out / "manifest.json", manifest)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "bank", "split", "base", "bar-run", "tree-run", "profile", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int, default=6)
    cache(parser.parse_args())
