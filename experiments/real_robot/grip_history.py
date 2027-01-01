"""Offline-only Stack Cans L8 history experiment on top of the frozen v1 grip head."""
from argparse import ArgumentParser
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import sha256_file, write_new_json
from .grip_refit import load_bank, restore, targets
from .offline import grip_changes, timing_summary
from .piper_control import Limits
from .piper_grip_audit import grip_crossing, tree_width_references
from .tracking import TrainingCurves

SPACINGS = (8, 10, 12)
SEED = 101


def read(path):
    return json.loads(path.read_text())


def histories(q, timestamps, starts, spacing, center, scale):
    """Causal right-arm state histories, reset for each episode. Include timestamps and missing flags."""
    if (spacing < 8 or q.shape != (len(timestamps), 7) or timestamps.shape != (len(q), 2)
            or not np.isfinite(q).all() or not np.isfinite(timestamps).all()
            or (np.diff(timestamps, axis=0) <= 0).any()):
        raise ValueError("Invalid arm history")
    starts = np.asarray(starts)
    if starts.min() < 0 or starts.max() >= len(q):
        raise ValueError("Start outside the episode")
    ids = starts[:, None] - np.arange(4)[None] * spacing
    valid = ids >= 0
    ids = ids.clip(min=0)
    age = timestamps[starts, None] - timestamps[ids]
    state = np.clip((q[ids] - center) / scale, -6, 6)
    return torch.tensor(np.concatenate([state*valid[..., None], age*valid[..., None], valid[..., None]], -1),
                        dtype=torch.float32)


class HistoryHead(nn.Module):
    """Residual correction from the v1 logit sequence and current + three preceding robot states."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(60, 64), nn.GELU(), nn.Dropout(.15), nn.Linear(64, 20))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, logit, history):
        prior = logit.detach()
        x = torch.cat([prior/5, history.detach().flatten(1)], 1)
        return prior + self.net(x)


@torch.no_grad()
def records(args):
    source = read(args.bank/"manifest.json")
    fit = read(args.fit/"fit.json")
    config = read(args.bar_run/"train.json")
    mask = read(args.masked/"manifest.json")
    if (fit["cache"] != mask["bank"] or mask["bank"] != sha256_file(args.bank/"manifest.json")
            or fit["parent"] != source["parent"] or mask["parent"] != source["parent"]
            or fit["split"] != source["split"] or mask["split"] != source["split"]
            or config["split_sha256"] != source["split"] or source["labels"] != fit["labels"]
            or source["manifest"]["bar_report_sha256"] != sha256_file(args.bar_run/"train.json")
            or fit["best"] != "e0136a7a62e230c1883be2972b31fb0531baa1955ddd4abe3f7cbda150bda83c"):
        raise ValueError("Expected frozen v1 and matching bank")
    center, scale = [np.array(config["state_"+field][7:]) for field in ("center", "scale")]
    if mask["neutral_m"] != center[6] or (scale <= 0).any():
        raise ValueError("Unexpected normalization")
    labels = read(args.bank/"labels.json")
    baseline = restore(args.fit/"best.pt", fit["best"], fit["parent"], 8, "cpu")
    train, dev = [], {}
    for name, meta, row in load_bank(args.bank):
        if sha256_file(args.root/name) != meta["episode_hash"]:
            raise ValueError("Episode SHA mismatch")
        with h5py.File(args.root/name) as ep:
            q = ep["observations/qpos"][:, 7:]
            timestamps = ep["timestamps"][:, 5:]
        starts = row["starts"]
        y, w = targets(row, labels[meta["episode_hash"]])
        base = baseline(row["x"][:, 0], row["logits"][:, 0])
        history = torch.stack([histories(q, timestamps, starts, s, center, scale) for s in SPACINGS], dim=1)
        if meta["partition"] == "train":
            path = args.masked/(Path(name).stem + ".pt")
            if sha256_file(path) != mask["episodes"][name]["sha256"]:
                raise ValueError("Masked feature mismatch")
            aug = torch.load(path, weights_only=True, map_location="cpu")
            ids = aug["ids"]
            if len(set(ids)) != len(starts)//3 or min(ids) < 0 or max(ids) >= len(starts):
                raise ValueError("Bad augmentation indices")
            masked = base.clone()
            masked[ids] = baseline(aug["x"], aug["logits"])
            masked_history = history.clone()
            masked_history[ids, :, :, 6] = 0
            train.append((base, history, y, w, masked, masked_history))
        else:
            dev[name] = dict(prior=base, history=history, y=y, w=w, events=row["events"],
                             hold=row["hold"], q=q, starts=starts)
    if len(train) != 64 or len(dev) != 8 or set(mask["episodes"]) & set(dev):
        raise ValueError("Expected original train/dev only")
    return tuple(torch.cat(values) for values in zip(*train)), dev


def loss(logits, y, w):
    return (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * w).sum() / w.sum().clamp_min(1)


def train_head(train, dev, masked, args, provenance):
    torch.manual_seed(SEED)
    head = HistoryHead()
    name = "masked_history" if masked else "history"
    prior, history, y, w = (torch.cat([d[k] for d in dev.values()]) for k in ("prior", "history", "y", "w"))
    tr_prior, tr_history = train[4:6] if masked else train[:2]
    optim = torch.optim.AdamW(head.parameters(), lr=.001)
    best = float("inf")
    log = []
    with TrainingCurves(args.out/name, name, "stack_cans", SEED, config_path=args.wandb) as curves:
        for epoch in range(31):
            batch_loss = []
            if epoch:
                head.train()
                for idx in torch.randperm(len(tr_prior)).split(64):
                    optim.zero_grad(set_to_none=True)
                    spacing = torch.randint(len(SPACINGS), (len(idx),))
                    out = head(tr_prior[idx], tr_history[idx, spacing])
                    objective = loss(out, train[2][idx], train[3][idx])
                    objective.backward()
                    nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
                    optim.step()
                    batch_loss.append(objective.item())
            with torch.no_grad():
                score = loss(head.eval()(prior, history[:, 0]), y, w).item()
                metrics = dict(dev=score)
                if batch_loss:
                    metrics["train"] = float(np.mean(batch_loss))
                curves.log(epoch, metrics)
                log.append(dict(epoch=epoch, **metrics))
                if score < best:
                    best, at = score, epoch
                    state = {k: v.clone() for k, v in head.state_dict().items()}
    path = args.out/(name+".pt")
    torch.save(dict(schema="grip_history_offline_v1", mode="offline", provenance=provenance,
                    epoch=at, variant=name, state=state), path)
    reloaded = HistoryHead().eval()
    reloaded.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state"])
    with torch.no_grad():
        if loss(reloaded(prior, history[:, 0]), y, w).item() != best:
            raise ValueError("Head reload mismatch")
    print(name, at, best, flush=True)
    return reloaded, dict(sha256=sha256_file(path), epoch=at, history=log)


def false_runs(signal, start, stop):
    """Half-open false-open intervals in the reviewed hold, including momentary spikes."""
    flags = np.asarray(signal[start:stop]) >= .5
    borders = np.flatnonzero(np.diff(np.r_[False, flags, False])) + start
    return borders.reshape(-1, 2).tolist()


def release_leads(plans, index, onset):
    return [float(plans[index[onset-k], k]) for k in range(1, 8)]


@torch.no_grad()
def audit(dev, head, reference, limits, spacing=8, baseline=False):
    details, replay, events, holds = {}, {}, {}, {}
    for name, d in dev.items():
        prior = d["prior"]
        logits = prior if head is None else head(prior, d["history"][:, SPACINGS.index(spacing)])
        if not torch.isfinite(logits).all():
            raise ValueError("Invalid history probabilities")
        plans = logits.sigmoid().numpy()
        index = {t: i for i, t in enumerate(d["starts"])}
        r8 = [index[t] for t in range(0, len(d["q"]), 8)]
        trace = plans[r8, :8].flatten()[:len(d["q"])]
        replay[name] = [dict(grip=trace)]
        events[name], holds[name] = d["events"], d["hold"]
        close, release = [e["action_index"] for e in d["events"]]
        runs = false_runs(trace, *d["hold"])
        changes = grip_changes(trace, "open_probability")
        near_close = [i-close for i, direction in changes if direction == "close" and abs(i-close) <= 40]
        early = [i for i, direction in changes if direction == "open" and close <= i < d["hold"][1]]
        ticks = {}
        for e in d["events"]:
            k, at = e["direction"], e["action_index"]
            t = at - at % 8
            ref = reference["episodes"][k][name]
            if ref["event"] != at or ref["start"] != t or t+20 > len(d["q"]):
                raise ValueError("Incompatible paired plan")
            if baseline:
                np.testing.assert_allclose(plans[index[t]], ref["p_open"], atol=2e-6, rtol=0)
            # Only the width channel is recomputed. Arm acceptance is fixed to
            # the paired offline audit, not a measured hardware or QP8 result.
            width = float(d["q"][t, 6])
            widths = tree_width_references(plans[index[t], :8], width, limits, 8)["legacy_slew_hold"]
            tick = grip_crossing(np.r_[width, widths], e)
            ticks[k] = tick if ref["status"] == "accepted" else None
            if baseline:
                old = ref["accepted_tick"]
                if ticks[k] != (old if old is not None and old < 8 else None):
                    raise ValueError("Reference grip crossing mismatch")
        details[name] = dict(p_at_release_lead_1_to_7=release_leads(plans, index, release),
                             false_hold_runs=runs, premature_open=early,
                             close_offsets_within_40=near_close, width_tick_8=ticks,
                             release_0_to_2=[float(plans[index[release+j], 0]) for j in range(3)])
    stable = timing_summary(replay, events, hold_intervals=holds)
    if baseline and stable != reference["stable"]:
        raise ValueError("Failed to reproduce the original v1 replay")
    rows = list(details.values())
    leads = np.asarray([r["p_at_release_lead_1_to_7"] for r in rows])
    width_hits = {k: sum(r["width_tick_8"][k] is not None for r in rows) for k in ("open", "close")}
    width_hits["both"] = sum(None not in r["width_tick_8"].values() for r in rows)
    lengths = [b-a for r in rows for a, b in r["false_hold_runs"]]
    return dict(history_spacing=spacing, release_hits_1_to_7=(leads >= limits.open_probability).sum(axis=0).tolist(),
                release_hit_pairs=int((leads >= limits.open_probability).sum()),
                release_episodes_any=int((leads >= limits.open_probability).any(axis=1).sum()),
                width_hits_8=width_hits, false_hold_commands=sum(lengths), longest_false_hold=max(lengths, default=0),
                premature_opens=sum(len(r["premature_open"]) for r in rows),
                repeated_close_episodes=sum(len(r["close_offsets_within_40"]) > 1 for r in rows),
                repeated_closes=sum(max(0, len(r["close_offsets_within_40"])-1) for r in rows),
                stable=stable, details=details)


def main(args):
    args.out.mkdir()
    limits_path = Path(__file__).with_name("piper_dry_run_limits.json")
    ref, fit, mask = read(args.reference), read(args.fit/"fit.json"), read(args.masked/"manifest.json")
    if (fit["best"] != ref["head"] or fit["parent"] != ref["parent"]
            or sha256_file(limits_path) != ref["limits_sha256"]):
        raise ValueError("Unexpected paired control")
    limits = Limits.from_mapping(read(limits_path))
    provenance = dict(parent=fit["parent"], v1=fit["best"], bank=fit["cache"], split=fit["split"],
                      mask=sha256_file(args.masked/"manifest.json"), mask_source=mask["source"],
                      limits=sha256_file(limits_path), reference=sha256_file(args.reference),
                      script=sha256_file(Path(__file__)))
    train, dev = records(args)
    reports = {}
    baseline = ref["depths"]["8"]["refit"]
    reports["v1"] = audit(dev, None, baseline, limits, baseline=True)
    fits = {}
    for name in ("history", "masked_history"):
        head, fits[name] = train_head(train, dev, name == "masked_history", args, provenance)
        reports[name] = audit(dev, head, baseline, limits)
        for spacing in SPACINGS[1:]:
            reports[f"{name}_spacing{spacing}"] = audit(dev, head, baseline, limits, spacing)
    output = dict(provenance=provenance, seed=SEED, train_windows=len(train[0]), dev_windows=sum(
        len(d["starts"]) for d in dev.values()), train_masked=sum(d["count"] for d in mask["episodes"].values()),
        r8_windows=sum((len(d["q"])+7)//8 for d in dev.values()), fits=fits, reports=reports)
    write_new_json(args.out/"results.json", output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("root", "bank", "fit", "bar-run", "masked", "reference", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--wandb", type=Path)
    main(parser.parse_args())
