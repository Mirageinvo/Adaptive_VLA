"""Fit only gripper logits on cached frozen features. Produces an observe-only sidecar."""
from argparse import ArgumentParser
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .data import sha256_file, write_new_json
from .grip_refit_cache import DEPTHS, attach_features, pool
from .tracking import TrainingCurves


class GripHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(1024))
        self.register_buffer("scale", torch.ones(1024))
        self.encoder = nn.Sequential(nn.Linear(1024, 64), nn.GELU(), nn.Dropout(.15))
        self.net = nn.Sequential(nn.Linear(64*2+2, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, prior):
        x = self.encoder(((x.detach().float() - self.center) / self.scale).clamp(-6, 6))
        context = x.mean(1, keepdim=True).expand_as(x)
        time = torch.linspace(-1, 1, 20, device=x.device).expand_as(prior)
        logits = prior.detach().float()
        z = torch.cat((x, context, time[..., None], logits[..., None] / 5), -1)
        return logits + self.net(z).squeeze(-1)


def restore(path, digest, parent, depth, device):
    if depth not in DEPTHS or sha256_file(path) != digest:
        raise ValueError("Invalid sidecar checksum or depth")
    package = torch.load(path, map_location="cpu", weights_only=True)
    if (package["schema"], package["parent"], package["mode"]) != ("stack_grip_v1", parent, "observe"):
        raise ValueError("Expected observe-only grip weights for this joint checkpoint")
    head = GripHead()
    head.load_state_dict(package["heads"][depth], strict=True)
    if any(not torch.isfinite(p).all() for p in head.state_dict().values()) or (head.scale <= 0).any():
        raise ValueError("Invalid gripper weights")
    return head.eval().requires_grad_(False).to(device)


def install_observer(policy, path, digest):
    if (policy.mode, policy.manifest.get("stage"), policy.bar_config["task"], policy.depth) != (
            "tree", "joint", "stack_cans", 8):
        raise ValueError("Only joint L8 Stack Cans observations are supported")
    head = restore(path, digest, policy.digest, 8, policy.device)
    tree = policy.model.requires_grad_(False)
    features, handles = attach_features(tree, [8])

    def update(layer, inputs, output):
        with torch.no_grad(), torch.autocast(device_type=policy.device.type, enabled=False):
            x = pool(features.pop(8), inputs[2])
            return dict(output, grip_logit=head(x, output["grip_logit"]))

    handles.append(tree.readout8.register_forward_hook(update))
    policy.digest = digest
    policy.manifest.update(grip_head_sha256=digest, observe_only=True)
    return handles


def load_bank(root):
    info = json.loads((root / "manifest.json").read_text())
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


def targets(row, labels):
    # Unknown commands and right padding must have exactly zero weight.
    times = torch.tensor(row["starts"])[:, None] + torch.arange(20)
    if len(labels) != row["rows"] or not set(labels) <= {-1, 0, 1}:
        raise ValueError("Invalid intent labels")
    value = torch.tensor(labels + [0]*19)[times]
    weight = (value != 0).float()
    for e in row["events"]:
        gap = times - e["action_index"]
        weight[(gap >= 0) & (gap < 8)] *= 4
    return (value == 1).float(), weight


def dataset(root, device):
    labels = json.loads((root / "labels.json").read_text())
    banks = {"train": [], "dev": []}
    for _, meta, row in load_bank(root):
        y, w = targets(row, labels[meta["episode_hash"]])
        banks[meta["partition"]].append((row["x"], row["logits"], y, w))
    if (len(banks["train"]), len(banks["dev"])) != (64, 8):
        raise ValueError("Expected the original training and validation splits")
    return [tuple(torch.cat(t).to(device) for t in zip(*records)) for records in banks.values()]


def objective(head, batch, j, ids):
    x, logits, y, w = batch
    out = head(x[ids, j], logits[ids, j])
    per_command = F.binary_cross_entropy_with_logits(out, y[ids], reduction="none")
    return (per_command*w[ids]).sum() / w[ids].sum().clamp_min(1)


def fit(args):
    meta = json.loads((args.bank / "manifest.json").read_text())
    torch.manual_seed(101)
    train, dev = dataset(args.bank, args.device)
    heads = [GripHead().to(args.device) for d in DEPTHS]
    for i, head in enumerate(heads):
        std, center = torch.std_mean(train[0][:, i].float(), dim=(0, 1))
        head.center.copy_(center)
        head.scale.copy_(std.clamp_min(.02))
    args.out.mkdir()
    optim = torch.optim.AdamW([p for h in heads for p in h.parameters()], lr=.001)
    best, history = float("inf"), []
    with TrainingCurves(args.out, "grip_refit", "stack_cans", 101, config_path=args.wandb) as curves:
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
    package = dict(schema="stack_grip_v1", mode="observe", parent=meta["parent"],
                   labels=meta["labels"], split=meta["split"], epoch=epoch)
    torch.save(dict(package, heads={d: h.cpu().state_dict() for d, h in zip(DEPTHS, heads)}),
               args.out / "last.pt")
    path = args.out / "best.pt"
    torch.save(dict(package, epoch=best_epoch, heads=states), path)
    digest = sha256_file(path)
    with torch.no_grad():
        for i, d in enumerate(DEPTHS):
            h = restore(path, digest, meta["parent"], d, args.device)
            if abs(objective(h, dev, i, slice(None)).item() - history[best_epoch][f"dev_L{d}"]) > 1e-6:
                raise RuntimeError("Validation mismatch after reload")
    write_new_json(args.out / "fit.json", dict(parent=meta["parent"], split=meta["split"], labels=meta["labels"],
                   cache=sha256_file(args.bank / "manifest.json"), edits=meta["edits"], source=sha256_file(Path(__file__)),
                   best=digest, last=sha256_file(args.out / "last.pt"), epoch=best_epoch, history=history,
                   train_windows=len(train[0]), dev_windows=len(dev[0]), reload_verified=True,
                   parameters_per_depth=sum(p.numel() for p in heads[0].parameters())))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--wandb", type=Path)
    parser.add_argument("--device", default="cuda:0")
    fit(parser.parse_args())
