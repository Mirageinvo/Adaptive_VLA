"""Refit an observe-only Stack Cans grip sidecar on fixed 7D Tree features."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import sha256_file, write_new_json
from .grip_refit import restore, targets
from .grip_refit_cache import DEPTHS


def onset_labels(original, event):
    start, plateau, close = (event[k] for k in ("onset", "plateau", "close"))
    if event["status"] != "detected_closed_to_open" or not 0 <= start < plateau < close < len(original):
        raise ValueError("Invalid first-opening interval")
    if original[start] != 0:
        raise ValueError("First opening overlaps an existing label")
    stop = min(plateau + 8, close)
    if -1 in original[start:stop]:
        raise ValueError("First opening overlaps a known closed command")
    edited = list(original)
    edited[start:stop] = [1] * (stop - start)
    return edited, stop


def make_banks(args):
    bank, split, source = (json.loads(p.read_text()) for p in (
        args.bank / "manifest.json", args.split, args.source / "fit.json"))
    source_labels = args.bank / "labels.json"
    labels = json.loads(source_labels.read_text())
    events_path = args.events
    header, *events = map(json.loads, events_path.read_text().splitlines())
    supplement = json.loads((args.supplement / "manifest.json").read_text())
    if ((header["tree"], header["split"], header["labels"], header["head"]) !=
            (bank["parent"], sha256_file(args.split), sha256_file(source_labels), source["best"])
            or any(bank[k] != supplement[k] for k in ("parent", "split", "labels"))):
        raise ValueError("First-opening evidence does not match the frozen model and split")
    by_file = {r["file"]: r for r in events}
    data, changes, metadata = {"train": [], "dev": []}, dict(labels), []
    for group in data:
        for episode in split["partitions"][group]:
            name, digest, count = (episode[k] for k in ("file", "sha256", "rows"))
            event = by_file[name]
            if (event["partition"], event["sha256"]) != (group, digest):
                raise ValueError("Invalid event partition or episode checksum")
            old = labels[digest]
            edited, stop = onset_labels(old, event)
            original_path = args.bank / (Path(name).stem + ".pt")
            if sha256_file(original_path) != bank["episodes"][name]["file_hash"]:
                raise ValueError("Wrong source features")
            row = torch.load(original_path, weights_only=True, map_location="cpu")
            starts = torch.tensor(row["starts"])
            if group == "train":
                changes[digest] = edited
                mask = (torch.arange(len(starts)) % 3 == 0)
                for mark in (event["onset"], *[e["action_index"] for e in row["events"]]):
                    mask |= (starts >= mark - 20) & (starts < mark + 20)
                new_path = args.supplement / original_path.name
                spec = supplement["episodes"][name]
                if (spec["episode_sha256"], spec["sha256"]) != (digest, sha256_file(new_path)):
                    raise ValueError("Wrong additional first-opening windows")
                added = torch.load(new_path, weights_only=True, map_location="cpu")
                starts = torch.cat((starts[mask], torch.tensor(added["starts"])))
                x = torch.cat((row["x"][mask], added["x"]))
                logits = torch.cat((row["logits"][mask], added["logits"]))
            else:
                x, logits = row["x"], row["logits"]
            original = dict(starts=starts.tolist(), events=row["events"], rows=count)
            opening = dict(direction="open", action_index=event["onset"])
            _, open_weights = targets(dict(original, events=[opening]), edited, anticipatory=group == "train")
            y, w = targets(original, old, anticipatory=group == "train")
            times = starts[:, None] + torch.arange(20)
            first = (times >= event["onset"]) & (times < stop)
            data[group].append((x, logits, y, w, first, open_weights * first))
            metadata.append(dict(file=name, sha256=digest, partition=group, onset=event["onset"],
                                 stop=stop, newly_labeled=old[event["onset"]:stop].count(0),
                                 starts=starts.tolist() if group == "dev" else None))
    return bank, source, changes, metadata, {
        group: tuple(torch.cat(values) for values in zip(*rows, strict=True)) for group, rows in data.items()
    }


def weighted_mean(value, weight):
    return (value * weight).sum() / weight.sum().clamp_min(1)


def losses(output, teacher, original, known, first, opened):
    first_loss = weighted_mean(F.softplus(-output), opened)
    old_loss = weighted_mean(F.binary_cross_entropy_with_logits(output, original, reduction="none"),
                             known * ~first)
    keep = weighted_mean((output - teacher).square(), ~first)
    return first_loss, old_loss, keep


@torch.no_grad()
def evaluate(heads, references, dev):
    x, prior, old, w, first, opened = dev
    results, probs = [], []
    for i, (head, teacher) in enumerate(zip(heads, references, strict=True)):
        baseline = teacher(x[:, i], prior[:, i])
        pred = head.eval()(x[:, i], prior[:, i])
        vals = [float(v) for v in losses(pred, baseline, old, w, first, opened)]
        results.append(dict(first_bce=vals[0], original_bce=vals[1], outside_logit_mse=vals[2]))
        probs.append(pred.sigmoid())
    return results, torch.stack(probs, dim=1).tolist()


def fit(args):
    if args.out.exists():
        raise ValueError("Use a new directory for the first-opening refit")
    torch.set_num_threads(args.threads)
    torch.manual_seed(101)
    manifest, source, labels, episodes, data = make_banks(args)
    heads_before = [restore(args.source / "best.pt", source["best"], manifest["parent"], depth, "cpu",
                            task="stack_cans", split=manifest["split"]) for depth in DEPTHS]
    source_package = torch.load(args.source / "best.pt", weights_only=True, map_location="cpu")
    del source_package["heads"]
    heads = [deepcopy(head).requires_grad_(True) for head in heads_before]
    optimizer = torch.optim.AdamW([p for head in heads for p in head.parameters()], lr=8e-4)
    x, prior, old, w, first, opened = data["train"]
    with torch.no_grad():
        keep = [head(x[:, i], prior[:, i]) for i, head in enumerate(heads_before)]
    history = []
    best = None
    for epoch in range(13):
        if epoch:
            for head in heads:
                head.train()
            for ids in torch.randperm(len(x)).split(64):
                optimizer.zero_grad(set_to_none=True)
                total = []
                for i, head in enumerate(heads):
                    pred = head(x[ids, i], prior[ids, i])
                    onset, preserved, distill = losses(pred, keep[i][ids], old[ids], w[ids], first[ids], opened[ids])
                    total.append(onset + 0.6 * preserved + 0.05 * distill)
                torch.stack(total).mean().backward()
                torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 1.)
                optimizer.step()
        scores, probs = evaluate(heads, heads_before, data["dev"])
        score = sum(r["first_bce"] + 0.6 * r["original_bce"] + 0.05 * r["outside_logit_mse"] for r in scores)
        history.append(dict(epoch=epoch, score=score, dev=dict(zip(DEPTHS, scores, strict=True))))
        print(history[-1], flush=True)
        if best is None or score < best[0]:
            best = score, epoch, {d: deepcopy(h.state_dict()) for d, h in zip(DEPTHS, heads, strict=True)}, probs
    args.out.mkdir()
    write_new_json(args.out / "train_labels.json", labels)
    _, epoch, states, probabilities = best
    package = dict(source_package, mode="observe", epoch=epoch, weighting="first_open_frozen_tree_v1",
                   labels=sha256_file(args.out / "train_labels.json"))
    path = args.out / "first_open_observe.pt"
    torch.save(dict(package, heads=states), path)
    digest = sha256_file(path)
    reloaded = [restore(path, digest, manifest["parent"], d, "cpu",
                        task="stack_cans", split=manifest["split"]) for d in DEPTHS]
    checked, _ = evaluate(reloaded, heads_before, data["dev"])
    if checked != list(history[epoch]["dev"].values()):
        raise RuntimeError("First-opening validation changed after reload")
    write_new_json(args.out / "first_open_report.json", dict(
        parent=manifest["parent"], previous_head=source["best"], split=manifest["split"],
        events_sha256=sha256_file(args.events), head_sha256=digest, labels_sha256=package["labels"],
        depth=list(DEPTHS), epoch=epoch, mode="observe", history=history, episodes=episodes,
        dev_probabilities=probabilities, reload_verified=True))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("bank", "source", "supplement", "events", "split", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    fit(parser.parse_args())
