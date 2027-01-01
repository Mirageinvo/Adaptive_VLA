"""Cache frozen right-arm Tree features and reviewed labels on train and dev."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .data import MODEL_CONTRACT, MODEL_SCHEMA, Windows, sha256_file, write_new_json
from .offline import ReplayPolicy
from .policy import decode_tree
from .tree import model_inputs, tree_training_indices

DEPTHS = (8, 16, 24)
FEATURE_SCHEMA = "right7_grip_feature_bank_v1"
STATE_CONTRACT = {key: value for key, value in MODEL_CONTRACT.items() if key != "schema"}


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


def label_sources(args, split, split_hash):
    review = json.loads(args.review.read_text())
    key = "stack_cans" if split["task"] == "stack_cans" else "green_beans"
    reviewed = review[key]
    labels_digest = sha256_file(args.labels)
    approved_digest = reviewed["reviewed_labels_sha256"]
    if (reviewed["task"], reviewed["split_sha256"]) != (split["task"], split_hash):
        raise ValueError("Reviewed source labels do not match the requested task and split")
    label_report = getattr(args, "label_report", None)
    if key == "green_beans" and label_report is not None:
        overlay = json.loads(label_report.read_text())
        if (overlay.get("split_sha256"), overlay.get("source_reviewed_labels_sha256"),
                overlay.get("labels_sha256")) != (split_hash, approved_digest, labels_digest):
            raise ValueError("Green Beans verified holds are not bound to the reviewed labels")
        approved_digest = labels_digest
    if labels_digest != approved_digest:
        raise ValueError("Wrong reviewed label artifact")
    labels = json.loads(args.labels.read_text())
    records = reviewed["reviewed_episodes"]
    if key == "stack_cans":
        if not args.detection:
            raise ValueError("Stack Cans requires its validated transition corrections")
        detection = json.loads(args.detection.read_text())
        if (detection["split_sha256"], detection["labels_sha256"]) != (split_hash, sha256_file(args.labels)):
            raise ValueError("Transition corrections refer to different data")
        labels, edits, marks = patch_train(split, labels, records, detection)
        if len(edits) != 100:
            raise ValueError("Expected the 100 validated Stack Cans transition corrections")
        return labels, edits, marks
    if args.detection is not None:
        raise ValueError("This Green Beans bank uses its reviewed intervals without additional detections")
    marks = {}
    for row in split["partitions"]["train"]:
        item = records.get(row["file"])
        if item is not None:
            if item["partition"] != "train" or item["episode_sha256"] != row["sha256"]:
                raise ValueError("Invalid Green Beans train event provenance")
            marks[row["sha256"]] = item["accepted_events"]
    return labels, [], marks


@torch.no_grad()
def cache(args):
    read = lambda path: json.loads(path.read_text())
    split, split_hash = read(args.split), sha256_file(args.split)
    dev = read(args.events)
    if (dev["task"], dev["partition"], dev["split_sha256"]) != (split["task"], "dev", split_hash):
        raise ValueError("Grip events must use the original dev split")
    dev_ids = {ep["sha256"] for ep in split["partitions"]["dev"]}
    if not set(dev.get("hold_intervals", {})) <= set(dev["episodes"]) <= dev_ids:
        raise ValueError("Reviewed events and holds must refer only to dev")
    labels, edits, marks = label_sources(args, split, split_hash)
    args.policy, args.stage, args.depth = "tree", "joint", 24
    report = read(args.tree_run / "joint.json")
    excluded = sha256_file(args.train_exclusions) if args.train_exclusions else None
    if report.get("train_exclusions_sha256") != excluded:
        raise ValueError("Use the same Tree training exclusions for grip refitting")
    # The source labels are needed to reproduce the corrections, but the
    # Tree loader must verify the corrected label file used during training.
    label_bytes = ((json.dumps(labels, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")
                   if edits else args.labels.read_bytes())
    from hashlib import sha256

    if report["labels_sha256"] != sha256(label_bytes).hexdigest():
        raise ValueError("Reproduced labels do not match the adapted Tree's training labels")
    args.out.mkdir(parents=True)
    correct_path = args.out / "labels.json"
    with correct_path.open("xb") as destination:
        destination.write(label_bytes)
    args_for_model = SimpleNamespace(**(vars(args) | {"labels": correct_path}))
    policy = ReplayPolicy(args_for_model, split)
    cfg = policy.bar_config
    policy.model.requires_grad_(False)
    features, handles = attach_features(policy.model)
    cached = {d: read(args.cache / f"tree_L{d}.json") for d in DEPTHS} if args.cache else {}
    for d, bank in cached.items():
        if (bank["checkpoint_id"] != policy.digest or bank["checkpoint_provenance"] != dict(policy.manifest, depth=d)
                or bank["partition"] != "dev" or bank["split_sha256"] != sha256_file(args.split)):
            raise ValueError("Wrong parent prediction cache")
    write_new_json(args.out / "edits.json", edits)
    doc = dict(schema=FEATURE_SCHEMA, model_schema=MODEL_SCHEMA, **STATE_CONTRACT,
               task=split["task"], parent=policy.digest, manifest=policy.manifest, split=split_hash,
               labels=sha256_file(args.out / "labels.json"), edits=sha256_file(args.out / "edits.json"),
               events=sha256_file(args.events), detector=sha256_file(args.detection) if args.detection else None,
               source=sha256_file(Path(__file__)), train_exclusions_sha256=excluded, expected_episode_counts={},
               episodes={})
    print("Corrected", len(edits), "events,", sum(x["stop"]-x["start"] for x in edits), "commands", flush=True)
    for group in ("dev", "train"):
        windows = Windows(args.root, split, group)
        training_indices = set(tree_training_indices(windows, args.split, args.train_exclusions).tolist()) if group == "train" else None
        batch_size = 1 if group == "dev" else args.batch_size
        doc["expected_episode_counts"][group] = 0
        for i, ep in enumerate(windows.episodes):
            name, key, n = ep["file"], ep["sha256"], ep["rows"]
            events = (dev["episodes"] if group == "dev" else marks).get(key, [])
            starts = indices(n, events, group)
            starts = [s for s in starts if 0 <= s < n]
            first = windows.bounds[i] - n
            if training_indices is not None:
                starts = [s for s in starts if first + s in training_indices]
            if not starts:
                continue
            collected = []
            for b in range(0, len(starts), batch_size):
                samples = [windows[first+s] for s in starts[b:b+batch_size]]
                batch, state = model_inputs(policy.processor, samples, cfg, policy.device, policy.dtype)
                features.clear()
                with torch.autocast("cuda", dtype=policy.dtype) if policy.device.type == "cuda" else nullcontext():
                    outputs = policy.model.forward_all(batch, policy.offset, state)["exits"]
                rows = []
                for d in DEPTHS:
                    val = outputs[d]
                    plan = decode_tree(val, cfg["action_center"][:6], cfg["action_scale"][:6])
                    rows.append((pool(features[d], val["weights"]), val["grip_logit"].float(), plan["joints_rad"]))
                collected.append([torch.stack(x, dim=1).cpu() for x in zip(*rows)])
            x, logits, joints = [torch.cat(items) for items in zip(*collected)]
            if group == "dev" and cached:
                ids = [j for j, s in enumerate(starts) if s % 8 == 0 and s+20 <= n]
                for j, d in enumerate(DEPTHS):
                    ref = np.asarray(cached[d]["episodes"][name], dtype=np.float32)
                    if not np.array_equal(joints[ids, j].numpy(), ref[:, :, :6]):
                        raise ValueError("Original arm prediction drift")
                    np.testing.assert_allclose(logits[ids, j].sigmoid().numpy(), ref[:, :, 6], atol=2e-7)
            path = args.out / (Path(name).stem + ".pt")
            torch.save(dict(x=x, logits=logits, joints=joints, starts=starts, events=events, rows=n,
                            hold=dev.get("hold_intervals", {}).get(key) if group == "dev" else None), path)
            doc["episodes"][name] = dict(partition=group, file_hash=sha256_file(path), episode_hash=key,
                                         windows=len(starts))
            doc["expected_episode_counts"][group] += 1
            print(group, i+1, name, len(starts), x.shape, flush=True)
    for handle in handles:
        handle.remove()
    write_new_json(args.out / "manifest.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("split", "root", "review", "base", "bar-run", "tree-run", "labels", "events", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    for flag in ("cache", "detection", "train-exclusions", "label-report"):
        parser.add_argument("--" + flag, type=Path)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("Positive batch size required")
    cache(args)
