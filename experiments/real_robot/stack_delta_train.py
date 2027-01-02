"""Fit only delta and gripper readouts with resumable matched batches."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import sha256_file
from .grip_refit import restore
from .grip_refit_cache import DEPTHS
from .protocol import EXECUTE, HORIZON
from .stack_delta_policy import SCHEMA, DeltaReadout


def train_affine(bank, episodes):
    total, square = np.zeros((HORIZON, 6)), np.zeros((HORIZON, 6))
    count = np.zeros((HORIZON, 1))
    for r in episodes:
        if r["partition"] != "train" or r["status"] != "verified":
            continue
        with np.load(bank / (Path(r["file"]).stem + ".npz"), allow_pickle=False) as f:
            q = f["states"]
        starts = np.arange(0, len(q)-1, EXECUTE)
        indices = starts[:, None]+np.arange(1, HORIZON+1)
        valid = (indices < len(q))[..., None]
        delta = q[np.minimum(indices, len(q)-1), :6]-q[starts, None, :6]
        total += (delta * valid).sum(axis=0)
        square += (delta**2 * valid).sum(axis=0)
        count += valid.sum(axis=0)
    if np.any(count == 0):
        raise ValueError("Incomplete train-only delta normalization")
    center = total/count
    scale = (square/count - center**2).clip(min=0).clip(min=1e-6)**.5
    return center.tolist(), scale.tolist()


def load_split(args, feature, partition):
    names = ("x", "prior", "arm_prior", "state", "target", "delta", "valid", "intent", "weights")
    blocks = []
    for name, entry in feature["episodes"].items():
        if entry["partition"] != partition:
            continue
        fp = args.features / (Path(name).stem + ".pt")
        if sha256_file(fp) != entry["file_hash"]:
            raise ValueError("Feature checksum mismatch")
        row = torch.load(fp, map_location="cpu", weights_only=True)
        times = torch.tensor(row["starts"])[:, None]+torch.arange(HORIZON)
        known = row["valid"] & (row["intent"] != 0)
        weights = known.float()
        for event in entry["events"].values():
            distance = times - event["tick"]
            weights[(distance >= 0) & (distance < 8)] *= 4
        picked = row["paired"] if partition == "train" else torch.ones_like(row["paired"])
        row["weights"] = weights
        blocks.append(tuple(row[key][picked] for key in names))
    return dict(zip(names, (torch.cat(v).to(args.device) for v in zip(*blocks, strict=True)), strict=True))


def select(datum, ids, j):
    x, p, a = (datum[k][ids, j] for k in ("x", "prior", "arm_prior"))
    return x, datum["state"][ids], a, p


def wmean(loss, weight):
    return (loss * weight).sum() / weight.sum().clamp_min(1)


def objective(head, datum, j, ids):
    predicted, grip = head(*select(datum, ids, j))
    delta, valid = datum["delta"][ids], datum["valid"][ids]
    desired = (delta - head.delta_center)/head.delta_scale
    moving = delta[:, EXECUTE-1].abs().amax(1) >= .001
    influence = torch.ones_like(valid, dtype=torch.float32)
    influence[:, :EXECUTE] *= 3
    influence *= 1 + moving[:, None].float()
    arm = F.smooth_l1_loss(predicted, desired, reduction="none").mean(-1)
    p = (predicted*head.delta_scale + head.delta_center)[:, EXECUTE-1]
    direction = 1 - F.cosine_similarity(p, delta[:, EXECUTE-1], eps=.0001)
    grip_bce = F.binary_cross_entropy_with_logits(grip, (datum["intent"][ids] > 0).float(), reduction="none")
    return (wmean(arm, influence*valid) + .20*wmean(direction, moving)
            + .40*wmean(grip_bce, datum["weights"][ids]))


@torch.no_grad()
def evaluate(heads, data):
    x = data["state"]
    desired = data["delta"][:, :EXECUTE]
    moving = desired[:, -1].abs().amax(1) >= .001
    hold = desired.abs().mean((1, 2))[moving]
    metrics = {}
    for j, (d, head) in enumerate(zip(DEPTHS, heads, strict=True)):
        norms, probs = [], []
        for ids in torch.arange(len(x), device=x.device).split(128):
            n, g = head.eval()(*select(data, ids, j))
            norms.append(n)
            probs.append(g)
        norms, grip = torch.cat(norms), torch.cat(probs)
        delta = norms*head.delta_scale + head.delta_center
        e = (delta[:, :EXECUTE]-desired).abs().mean((1, 2))[moving]
        direction = (delta[:, EXECUTE-1]*desired[:, -1]).sum(1)[moving]
        grip_bce = F.binary_cross_entropy_with_logits(grip, (data["intent"]>0).float(), reduction="none")
        metrics[d] = dict(moving=int(moving.sum()), mean_mae=float(e.mean()), hold_mae=float(hold.mean()),
            beat_hold=float((e < hold).float().mean()), direction=float((direction>0).float().mean()),
            grip_bce=float(wmean(grip_bce, data["weights"])))
    return metrics


def atomic_save(value, file):
    plan = file.with_suffix(".pending")
    torch.save(value, plan)
    plan.replace(file)


def train(args):
    torch.manual_seed(101)
    feature_path = args.features / "manifest.json"
    feature = json.loads(feature_path.read_text())
    bank_path = args.bank / "manifest.json"
    bank = json.loads(bank_path.read_text())
    if feature["bank"] != sha256_file(bank_path) or args.steps not in (600, 1200):
        raise ValueError("Expected one approved budget on the frozen strict bank")
    first = json.loads((args.grip / "first_open_report.json").read_text())
    if (first["parent"], first["split"]) != (feature["parent"], feature["split"]):
        raise ValueError("Incorrect grip initializer")
    center, scale = train_affine(args.bank, bank["episodes"])
    manifest = dict(schema=SCHEMA, observe_only=True, task="stack_cans", parent=feature["parent"],
        split=feature["split"], profile=feature["profile"], features=sha256_file(feature_path),
        bank=feature["bank"], labels=feature["retimed_labels"], grip_initializer=first["head_sha256"],
        state_center=feature["state_center"], state_scale=feature["state_scale"], delta_center=center,
        delta_scale=scale, runner_sha256=sha256_file(Path(__file__)))
    heads = nn.ModuleList([DeltaReadout(manifest["state_center"], manifest["state_scale"], center, scale)
                           for _ in DEPTHS]).to(args.device)
    for d, head in zip(DEPTHS, heads, strict=True):
        grip = restore(args.grip / "first_open_observe.pt", first["head_sha256"], feature["parent"], d,
                       "cpu", task="stack_cans", split=feature["split"])
        head.grip.load_state_dict(grip.state_dict())
    adam = torch.optim.AdamW(heads.parameters(), lr=.0005)
    batch_generator = torch.Generator().manual_seed(101)
    latest = args.out / "latest.pt"
    start, best_score, history = 0, float("inf"), []
    if args.resume:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["manifest"] != manifest or state["step"] >= args.steps:
            raise ValueError("Resume state differs from this requested budget or model")
        start, best_score, history = (state[k] for k in ("step", "best_score", "history"))
        for d, h in zip(DEPTHS, heads, strict=True):
            h.load_state_dict(state["heads"][d])
        adam.load_state_dict(state["optimizer"])
        batch_generator.set_state(state["batches"])
        torch.random.set_rng_state(state["cpu_rng"])
        if args.device.startswith("cuda"):
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    else:
        args.out.mkdir()
    training = load_split(args, feature, "train")
    dev = load_split(args, feature, "dev")
    curs = len(training["state"])
    print(f"train_windows={curs} dev_windows={len(dev['state'])} start={start}", flush=True)
    for step in range(start if not args.resume else start+1, args.steps+1):
        if step:
            heads.train()
            ids = torch.randint(curs, (48,), generator=batch_generator).to(args.device)
            adam.zero_grad(set_to_none=True)
            loss = torch.stack([objective(h, training, j, ids) for j, h in enumerate(heads)]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(heads.parameters(), 1., error_if_nonfinite=True)
            adam.step()
        if step % 100 == 0:
            metrics = evaluate(heads, dev)
            score = sum(v["mean_mae"]/v["hold_mae"] + .20*v["grip_bce"] for v in metrics.values())/len(DEPTHS)
            history.append(dict(step=step, score=score, dev=metrics))
            print(history[-1], flush=True)
            heads_snapshot = dict(zip(DEPTHS, (deepcopy(h.state_dict()) for h in heads), strict=True))
            record = dict(manifest=manifest, step=step, heads=heads_snapshot)
            if score < best_score:
                best_score = score
                atomic_save(record, args.out / "best.pt")
            atomic_save(dict(record, optimizer=adam.state_dict(), cpu_rng=torch.random.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if args.device.startswith("cuda") else [],
                batches=batch_generator.get_state(), best_score=best_score, history=history), latest)
            progress = args.out / ".progress.tmp"
            progress.write_text(json.dumps(dict(history=history, best=sha256_file(args.out / "best.pt")), indent=2)+"\n")
            progress.replace(args.out / "progress.json")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("bank", "features", "grip", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    train(parser.parse_args())
