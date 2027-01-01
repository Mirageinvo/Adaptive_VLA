"""Cache frozen joint Tree features and labels for offline Stack Cans gripper refitting."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import Windows, sha256_file, write_new_json
from .offline import ReplayPolicy
from .policy import decode_tree
from .tree import model_inputs

DEPTHS = (8, 16, 24)


def patch_train(split, labels, reviews, detection):
    updated, edits, marks = dict(labels), [], {}
    for ep in split["partitions"]["train"]:
        name, key = ep["file"], ep["sha256"]
        if name in reviews:
            if reviews[name]["episode_sha256"] != key or reviews[name]["partition"] != "train":
                raise ValueError("Incorrect manual review")
            marks[key] = reviews[name]["accepted_events"]
            continue
        found = detection["episodes"][name]
        if found["sha256"] != key:
            raise ValueError("Candidate episode mismatch")
        y = list(labels[key])
        marks[key] = []
        for direction, sign in (("close", -1), ("open", 1)):
            t, = found["candidates"][direction]
            if t < 8 or t+8 >= len(y) or y[t] != 0:
                raise ValueError("Expected an unknown transition in a complete neighborhood")
            end = t
            while end < t+8 and y[end] == 0:
                y[end] = sign
                end += 1
            if y[end] == -sign:
                raise ValueError("Conflict with a known state")
            edits.append(dict(file=name, sha256=key, start=t, stop=end, label=sign))
            marks[key].append(dict(direction=direction, action_index=t))
        if marks[key][0]["action_index"] + 8 >= marks[key][1]["action_index"]:
            raise ValueError("Check grip phase order")
        updated[key] = y
    return updated, edits, marks


def attach_features(tree, depths=DEPTHS):
    """Observe normalized node features. Do not change the shared readout or its outputs."""
    features = {}
    handles = []
    for depth in depths:
        module = getattr(tree, "readout" if depth == 24 else f"readout{depth}")

        def capture(layer, inputs, output, d=depth):
            features[d] = output.detach()

        handles.append(module.ln.register_forward_hook(capture))
    return features, handles


def pool(nodes, weights):
    with torch.autocast(device_type=nodes.device.type, enabled=False):
        return torch.bmm(weights.float(), nodes.float()).to(torch.bfloat16)


def indices(n, events, group):
    if group == "dev":
        return sorted(set(range(0, n, 8)) | {e["action_index"] + j for e in events for j in range(-20, 21)})
    return sorted(set(range(0, n, 20)) | {e["action_index"] + j for e in events
                                          for j in (-18, -14, -10, -8, -6, -4, -2, -1, 0, 2, 6, 12)})


@torch.no_grad()
def cache(args):
    read = lambda path: json.loads(path.read_text())
    split, reviews, detection = read(args.split), read(args.review)["stack_cans"], read(args.detection)
    for obj in (reviews, detection, read(args.events)):
        if obj["split_sha256"] != sha256_file(args.split):
            raise ValueError("Wrong split")
    if (split["task"] != "stack_cans" or reviews["reviewed_labels_sha256"] != sha256_file(args.labels)
            or detection["labels_sha256"] != sha256_file(args.labels)):
        raise ValueError("Wrong parent labels")
    labels, edits, marks = patch_train(split, read(args.labels), reviews["reviewed_episodes"], detection)
    if len(edits) != 100:
        raise ValueError("Expected 100 train transitions")
    args.out.mkdir(parents=True)
    write_new_json(args.out / "labels.json", labels)
    write_new_json(args.out / "edits.json", edits)
    args.policy, args.stage, args.depth, args.device = "tree", "joint", 24, "cuda:0"
    policy = ReplayPolicy(args, split)
    cfg = policy.bar_config
    policy.model.requires_grad_(False)
    features, handles = attach_features(policy.model)
    dev = read(args.events)
    cached = {d: read(args.cache / f"tree_L{d}.json") for d in DEPTHS}
    for d, bank in cached.items():
        if (bank["checkpoint_id"] != policy.digest or bank["checkpoint_provenance"] != dict(policy.manifest, depth=d)
                or bank["partition"] != "dev" or bank["split_sha256"] != sha256_file(args.split)):
            raise ValueError("Wrong parent prediction cache")
    doc = dict(parent=policy.digest, manifest=policy.manifest, split=sha256_file(args.split),
               labels=sha256_file(args.out / "labels.json"), edits=sha256_file(args.out / "edits.json"),
               events=sha256_file(args.events), detector=sha256_file(args.detection), source=sha256_file(Path(__file__)),
               episodes={})
    print("Corrected", len(edits), "events,", sum(x["stop"]-x["start"] for x in edits), "commands", flush=True)
    for group in ("dev", "train"):
        windows = Windows(args.root, split, group)
        batch_size = 1 if group == "dev" else 4
        for i, ep in enumerate(windows.episodes):
            name, key, n = ep["file"], ep["sha256"], ep["rows"]
            events = (dev["episodes"] if group == "dev" else marks)[key]
            starts = indices(n, events, group)
            if not 0 <= starts[0] <= starts[-1] < n:
                raise ValueError("Out-of-episode observation")
            collected = []
            for b in range(0, len(starts), batch_size):
                samples = [windows[windows.bounds[i]-n+s] for s in starts[b:b+batch_size]]
                batch, state = model_inputs(policy.processor, samples, cfg, policy.device, policy.dtype)
                features.clear()
                with torch.autocast("cuda", dtype=policy.dtype):
                    outputs = policy.model.forward_all(batch, policy.offset, state)["exits"]
                rows = []
                for d in DEPTHS:
                    val = outputs[d]
                    plan = decode_tree(val, cfg["action_center"][:6], cfg["action_scale"][:6])
                    rows.append((pool(features[d], val["weights"]), val["grip_logit"].float(), plan["joints_rad"]))
                collected.append([torch.stack(x, dim=1).cpu() for x in zip(*rows)])
            x, logits, joints = [torch.cat(items) for items in zip(*collected)]
            if group == "dev":
                ids = [j for j, s in enumerate(starts) if s % 8 == 0 and s+20 <= n]
                for j, d in enumerate(DEPTHS):
                    ref = np.asarray(cached[d]["episodes"][name], dtype=np.float32)
                    if not np.array_equal(joints[ids, j].numpy(), ref[:, :, :6]):
                        raise ValueError("Original arm prediction drift")
                    np.testing.assert_allclose(logits[ids, j].sigmoid().numpy(), ref[:, :, 6], atol=2e-7)
            path = args.out / (Path(name).stem + ".pt")
            torch.save(dict(x=x, logits=logits, joints=joints, starts=starts, events=events, rows=n,
                            hold=dev["hold_intervals"][key] if group == "dev" else None), path)
            doc["episodes"][name] = dict(partition=group, file_hash=sha256_file(path), episode_hash=key,
                                         windows=len(starts))
            print(group, i+1, name, len(starts), x.shape, flush=True)
    for handle in handles:
        handle.remove()
    write_new_json(args.out / "manifest.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("split", "root", "review", "detection", "base", "bar-run", "tree-run", "labels", "events", "cache", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    cache(parser.parse_args())
