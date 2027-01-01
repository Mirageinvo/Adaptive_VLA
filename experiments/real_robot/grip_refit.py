"""Fit only gripper logits on cached frozen features. Produces an observe-only sidecar."""
from argparse import ArgumentParser
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .data import MODEL_SCHEMA, sha256_file, write_new_json
from .grip_refit_cache import DEPTHS, FEATURE_SCHEMA, STATE_CONTRACT, attach_features, pool
from .tracking import TrainingCurves


class GripHead(nn.Module):
    def __init__(self, *, transition=False, direct=False):
        super().__init__()
        self.direct = direct
        self.register_buffer("center", torch.zeros(1024))
        self.register_buffer("scale", torch.ones(1024))
        self.encoder = nn.Sequential(nn.Linear(1024, 64), nn.GELU(), nn.Dropout(.15))
        self.net = nn.Sequential(nn.Linear(64*2+2, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.slope = None
        if transition:
            self.slope = nn.Linear(64, 1)
            nn.init.zeros_(self.slope.weight)
            nn.init.zeros_(self.slope.bias)

    def forward(self, x, prior):
        x = self.encoder(((x.detach().float() - self.center) / self.scale).clamp(-6, 6))
        context = x.mean(1, keepdim=True).expand_as(x)
        time = torch.linspace(-1, 1, 20, device=x.device).expand_as(prior)
        logits = prior.detach().float()
        z = torch.cat((x, context, time[..., None], logits[..., None] / 5), -1)
        out = self.net(z).squeeze(-1)
        if not self.direct:
            out = logits + out
        if self.slope is not None:
            # Predict change over time from the current observation only.
            phase = (torch.arange(20, device=x.device) - 3.5) / 4
            out = out + self.slope(context[:, 0]) * phase
        return out


GRIP_SCHEMA = "right7_grip_v1"


def verify_contract(value, schema):
    if value.get("schema") != schema or value.get("model_schema") != MODEL_SCHEMA or any(
            value.get(key) != expected for key, expected in STATE_CONTRACT.items()):
        raise ValueError("Expected native right-arm 7D grip provenance")


def restore(path, digest, parent, depth, device, *, task, split):
    if depth not in DEPTHS or sha256_file(path) != digest:
        raise ValueError("Invalid sidecar checksum or depth")
    package = torch.load(path, map_location="cpu", weights_only=True)
    verify_contract(package, GRIP_SCHEMA)
    if (package["parent"], package["mode"], package["task"], package["split"]) != (parent, "observe", task, split):
        raise ValueError("Grip weights do not match the task, frozen split or joint checkpoint")
    head = GripHead()
    head.load_state_dict(package["heads"][depth], strict=True)
    if any(not torch.isfinite(p).all() for p in head.state_dict().values()) or (head.scale <= 0).any():
        raise ValueError("Invalid gripper weights")
    return head.eval().requires_grad_(False).to(device)


def install_observer(policy, path, digest):
    depth = policy.depth
    if policy.mode != "tree" or policy.manifest.get("stage") != "joint" or depth not in DEPTHS:
        raise ValueError("Grip observation requires a joint 7D Tree checkpoint")
    head = restore(path, digest, policy.digest, depth, policy.device, task=policy.bar_config["task"],
                   split=policy.bar_config["split_sha256"])
    tree = policy.model.requires_grad_(False)
    features, handles = attach_features(tree, [depth])

    def update(layer, inputs, output):
        with torch.no_grad(), torch.autocast(device_type=policy.device.type, enabled=False):
            x = pool(features.pop(depth), inputs[2])
            return dict(output, grip_logit=head(x, output["grip_logit"]))

    readout = getattr(tree, "readout" if depth == 24 else f"readout{depth}")
    handles.append(readout.register_forward_hook(update))
    policy.digest = digest
    policy.manifest.update(grip_head_sha256=digest, observe_only=True)
    return handles


def load_bank(root):
    info = json.loads((root / "manifest.json").read_text())
    verify_contract(info, FEATURE_SCHEMA)
    for field in ("labels", "edits"):
        if sha256_file(root / (field + ".json")) != info[field]:
            raise ValueError("Cache label mismatch")
    names = set()
    for name, meta in info["episodes"].items():
        if meta["episode_hash"] in names or meta["partition"] not in ("train", "dev"):
            raise ValueError("Duplicate episode or invalid partition")
        names.add(meta["episode_hash"])
        path = root / (Path(name).stem + ".pt")
        if sha256_file(path) != meta["file_hash"]:
            raise ValueError("Cache payload mismatch")
        yield name, meta, torch.load(path, weights_only=True, map_location="cpu")


def targets(row, labels, *, timing=False, approach_weight=5, anticipatory=False):
    # Unknown commands and right padding must have exactly zero weight.
    starts = torch.tensor(row["starts"])[:, None]
    times = starts + torch.arange(20)
    if len(labels) != row["rows"] or not set(labels) <= {-1, 0, 1}:
        raise ValueError("Invalid intent labels")
    value = torch.tensor(labels + [0]*19)[times]
    weight = (value != 0).float()
    for e in row["events"]:
        gap = times - e["action_index"]
        weight[(gap >= 0) & (gap < 8)] *= 4
        if anticipatory and e["direction"] == "open":
            lead = e["action_index"] - starts
            weight[(lead >= 1) & (lead <= 8) & (gap >= 0) & (gap < 4) & (value == 1)] *= 2
    if timing:
        # Emphasize staying open on approach and retaining the object during transport.
        # Onset supervision comes from plans made before observing the release.
        last_close = None
        for e in sorted(row["events"], key=lambda item: item["action_index"]):
            t = e["action_index"]
            if e["direction"] == "close":
                weight[(value == 1) & (times >= t-24) & (times < t)] *= approach_weight
                last_close = t
            elif e["direction"] == "open":
                if last_close is not None:
                    weight[(value == -1) & (times >= last_close+8) & (times < t-8)] *= 3
                anticipatory = (starts >= t-8) & (starts < t)
                weight[anticipatory & (value == 1) & (times >= t) & (times < t+4)] *= 4
                last_close = None
            else:
                raise ValueError("Unknown grip event")
    return (value == 1).float(), weight


def dataset(root, device):
    meta = json.loads((root / "manifest.json").read_text())
    labels = json.loads((root / "labels.json").read_text())
    banks = {"train": [], "dev": []}
    for _, meta, row in load_bank(root):
        y, w = targets(row, labels[meta["episode_hash"]], anticipatory=meta["partition"] == "train")
        banks[meta["partition"]].append((row["x"], row["logits"], y, w))
    manifest = json.loads((root / "manifest.json").read_text())
    if not all(banks.values()) or {part: len(rows) for part, rows in banks.items()} != manifest["expected_episode_counts"]:
        raise ValueError("Expected the original training and validation splits")
    return [tuple(torch.cat(t).to(device) for t in zip(*records)) for records in banks.values()]


def switch_loss(out, y, w):
    # Within-plan order of open and closed states, at most one R8 apart.
    known = w > 0
    delta = y[:, :, None] - y[:, None, :]
    pair = torch.triu(torch.ones_like(delta, dtype=torch.bool), diagonal=1).tril(8)
    valid = pair & (delta != 0) & known[:, :, None] & known[:, None, :]
    margin = (out[:, :, None] - out[:, None, :]) * delta
    return (F.softplus(2 - margin) * valid).sum() / valid.sum().clamp_min(1)


def objective(head, batch, j, ids):
    x, logits, y, w = batch
    out = head(x[ids, j], logits[ids, j])
    per_command = F.binary_cross_entropy_with_logits(out, y[ids], reduction="none")
    loss = (per_command*w[ids]).sum() / w[ids].sum().clamp_min(1)
    if head.training and head.slope is not None:
        loss = loss + .15 * switch_loss(out, y[ids], w[ids])
    return loss


def fit(args):
    meta = json.loads((args.bank / "manifest.json").read_text())
    torch.manual_seed(101)
    verify_contract(meta, FEATURE_SCHEMA)
    train, dev = dataset(args.bank, args.device)
    weighting = "right7_anticipatory_onset_v1"
    heads = [GripHead().to(args.device) for _ in DEPTHS]
    for i, head in enumerate(heads):
        std, center = torch.std_mean(train[0][:, i].float(), dim=(0, 1))
        head.center.copy_(center)
        head.scale.copy_(std.clamp_min(.02))
    args.out.mkdir()
    optim = torch.optim.AdamW([p for h in heads for p in h.parameters()], lr=.001)
    best, history = float("inf"), []
    with TrainingCurves(args.out, "grip_refit", meta["task"], 101, config_path=args.wandb) as curves:
        for epoch in range(31):
            if epoch:
                for h in heads:
                    h.train()
                total = []
                for ids in torch.randperm(len(train[0]), device=args.device).split(64):
                    optim.zero_grad(set_to_none=True)
                    loss = torch.stack([objective(h, train, i, ids) for i, h in enumerate(heads)]).mean()
                    loss.backward()
                    nn.utils.clip_grad_norm_(optim.param_groups[0]["params"], 1., error_if_nonfinite=True)
                    optim.step()
                    total.append(loss.item())
            with torch.no_grad():
                values = [objective(h.eval(), dev, i, slice(None)).item() for i, h in enumerate(heads)]
                score = sum(values) / len(values)
                metrics = dict(dev_mean=score, **{f"dev_L{d}": v for d, v in zip(DEPTHS, values)})
                if epoch:
                    metrics["train_mean"] = sum(total)/len(total)
                curves.log(epoch, metrics)
                history.append(dict(epoch=epoch, **metrics))
                print(history[-1], flush=True)
                if score < best:
                    best, best_epoch = score, epoch
                    states = {d: {k: v.cpu().clone() for k, v in h.state_dict().items()} for d, h in zip(DEPTHS, heads)}
    package = dict(schema=GRIP_SCHEMA, model_schema=MODEL_SCHEMA, **STATE_CONTRACT,
                   task=meta["task"], mode="observe", parent=meta["parent"],
                   labels=meta["labels"], split=meta["split"], epoch=epoch, weighting=weighting)
    torch.save(dict(package, heads={d: h.cpu().state_dict() for d, h in zip(DEPTHS, heads)}),
               args.out / "last.pt")
    path = args.out / "best.pt"
    torch.save(dict(package, epoch=best_epoch, heads=states), path)
    digest = sha256_file(path)
    with torch.no_grad():
        for i, d in enumerate(DEPTHS):
            h = restore(path, digest, meta["parent"], d, args.device, task=meta["task"], split=meta["split"])
            if abs(objective(h, dev, i, slice(None)).item() - history[best_epoch][f"dev_L{d}"]) > 1e-6:
                raise RuntimeError("Validation mismatch after reload")
    write_new_json(args.out / "fit.json", dict(schema=GRIP_SCHEMA, model_schema=MODEL_SCHEMA, **STATE_CONTRACT,
                   task=meta["task"], parent=meta["parent"], split=meta["split"], labels=meta["labels"],
                   cache=sha256_file(args.bank / "manifest.json"), edits=meta["edits"], source=sha256_file(Path(__file__)),
                   best=digest, last=sha256_file(args.out / "last.pt"), epoch=best_epoch, history=history,
                   train_windows=len(train[0]), dev_windows=len(dev[0]), reload_verified=True,
                   train_weighting=weighting, dev_weighting="onset_v1",
                   parameters_per_depth=sum(p.numel() for p in heads[0].parameters())))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--wandb", type=Path)
    parser.add_argument("--device", default="cuda:0")
    fit(parser.parse_args())
