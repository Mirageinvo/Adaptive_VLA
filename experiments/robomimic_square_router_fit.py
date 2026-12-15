#!/usr/bin/env python3
"""Fine-tune Square K-26 visual routing with a fixed budget per child."""

import argparse
import json
import math
from pathlib import Path
from types import MethodType

import numpy as np
import torch

import k26_attention
from robomimic_can_bar_eval import restore_trainable
from robomimic_can_bar_train import save_trainable
from robomimic_can_replay import lock_output, sha256, write_json
from robomimic_square_tree import batch_loss, checked_tree_run, load_tree_policy, matched_windows, replay, rollout_bank


MODES = ("parent", "independent")
WEIGHTS = "router_weights.pt"


def top_tokens(scores, valid, count):
    indices = scores.masked_fill(~valid, -torch.inf).topk(min(count, scores.shape[-1]), dim=-1).indices
    return torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, indices, True) & valid


def visual_maps(scores, valid, sizes, mode, mid_tokens, leaf_tokens):
    valid = valid[:, None, None, :]
    roots = scores[:, :, :sizes[0]].masked_fill(~valid, -torch.inf).softmax(-1)
    maps = [roots]
    offset = sizes[0]
    for size, budget in zip(sizes[1:], (mid_tokens, leaf_tokens)):
        child = scores[:, :, offset:offset + size]
        ranking = maps[-1].repeat_interleave(2, dim=2) if mode == "parent" else child
        keep = top_tokens(ranking, valid, budget)
        maps.append(child.masked_fill(~keep, -torch.inf).softmax(-1))
        offset += size
    return torch.cat(maps, dim=2)


def install_budget(router, mode, mid_tokens, leaf_tokens):
    weighted_context = k26_attention.build(torch)["weighted_context"]

    def forward(self, ha, keys, values, valid, sizes, hierarchical, collect=False, keep_maps=False):
        if not hierarchical or collect or keep_maps:
            raise RuntimeError("Budgeted routing requires the K-26 tree without map capture")
        with torch.autocast(ha.device.type, enabled=False):
            normalized = torch.nn.functional.layer_norm(ha.float(), (self.H,), eps=k26_attention.LN_EPS)
        query = self._heads(self.Wq(normalized))
        with torch.autocast(ha.device.type, enabled=False):
            scores = torch.matmul(query.float(), keys.float().transpose(-1, -2)) / math.sqrt(self.dh)
            maps = visual_maps(scores, valid, sizes, mode, mid_tokens, leaf_tokens)
            context = weighted_context(maps, values)
        return ha + self.gamma * self.Wo(context).to(ha.dtype), None

    router.forward = MethodType(forward, router)


def load_source(args, source, mode, mid_tokens, leaf_tokens):
    snapshot, base, weights = checked_tree_run(source)
    if snapshot.get("task", "square") != "square" or snapshot["mode"] != "parents_attn24":
        raise SystemExit("Expected a completed Square K-26 tree checkpoint")
    policy, parent = load_tree_policy(args, snapshot, base, weights)
    if parent["task"] != "square":
        raise SystemExit("Expected a Square BAR parent")
    policy.model.requires_grad_(False)
    policy.model.router.requires_grad_(True)
    install_budget(policy.model.router, mode, mid_tokens, leaf_tokens)
    return policy, parent, snapshot


def train(args):
    manifest = args.out / "train.json"
    if manifest.exists():
        raise SystemExit(f"{manifest}: use a fresh output directory")
    torch.manual_seed(args.seed)
    policy, parent, source = load_source(args, args.source, args.routing, args.mid_tokens, args.leaf_tokens)
    windows, counts = matched_windows(parent, args.dataset)
    model = policy.model.train()
    model.bar.eval()
    params = list(model.router.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", init_scale=256, enabled=policy.dtype == torch.float16)
    rng = np.random.default_rng(args.seed)
    valid = np.linspace(0, counts["valid"] - 1, min(args.val_windows, counts["valid"]), dtype=int)
    report = dict(status="incomplete", task="square", routing=args.routing, source=str(args.source.resolve()),
                  source_weights_sha256=source["weights_sha256"], source_train_sha256=sha256(args.source / "train.json"),
                  runner_sha256=sha256(Path(__file__)), dataset_sha256=parent["dataset_sha256"],
                  mid_tokens=args.mid_tokens, leaf_tokens=args.leaf_tokens, seed=args.seed, lr=args.lr,
                  steps=args.steps, accumulation=args.accumulate, trainable_parameters=sum(p.numel() for p in params),
                  valid_windows=[windows.splits["valid"][i] for i in valid])
    write_json(manifest, report)
    print(f"{args.routing} visual router, {report['trainable_parameters']:,} trainable parameters", flush=True)

    for step in range(1, args.steps + 1):
        batch = rng.integers(counts["train"], size=args.accumulate)
        for attempt in range(13):
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for index in batch:
                loss = batch_loss(policy, windows, "train", index)
                scaler.scale(loss / len(batch)).backward()
                losses.append(loss.detach())
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if torch.isfinite(norm):
                scaler.step(optimizer)
                scaler.update()
                break
            if not scaler.is_enabled() or attempt == 12:
                raise FloatingPointError("Nonfinite visual router gradients")
            scaler.update(scaler.get_scale() / 2)
        if step <= 4 or step % 20 == 0 or step == args.steps:
            print(f"train {step}/{args.steps}: loss={torch.stack(losses).mean():.5f}, grad={norm:.4f}", flush=True)

    model.eval()
    with torch.no_grad():
        valid_loss = float(torch.stack([batch_loss(policy, windows, "valid", i) for i in valid]).mean())
    weights = args.out / WEIGHTS
    save_trainable(model.router, weights)
    write_json(manifest, dict(report, status="completed", valid_loss=valid_loss, weights_sha256=sha256(weights)))
    print(f"Saved {weights}, validation loss {valid_loss:.5f}", flush=True)


def evaluate(args):
    manifest = args.run / "train.json"
    report = json.loads(manifest.read_text(encoding="utf-8"))
    weights = args.run / WEIGHTS
    source = Path(report["source"])
    if (report["status"] != "completed" or report["runner_sha256"] != sha256(Path(__file__))
            or report["source_train_sha256"] != sha256(source / "train.json")
            or report["weights_sha256"] != sha256(weights)):
        raise SystemExit("Router weights, source manifest or runner changed")
    protected = {manifest.resolve(), weights.resolve(), args.reference.resolve()}
    if args.out.resolve() in protected:
        raise SystemExit("Use a separate path for the rollout report")
    policy, parent, snapshot = load_source(args, source, report["routing"], report["mid_tokens"], report["leaf_tokens"])
    if snapshot["weights_sha256"] != report["source_weights_sha256"]:
        raise SystemExit("The source tree weights changed")
    restore_trainable(policy.model.router, weights)
    bank = rollout_bank(parent, args.reference, None, args.count)
    reference = bank[3]["plan"]
    if (reference["checkpoint_sha256"] != report["source_weights_sha256"]
            or reference["train_sha256"] != report["source_train_sha256"]):
        raise SystemExit("Use a rollout report for the exact source tree checkpoint")
    print(replay(policy, parent, dict(report, manifest=manifest), bank, args.out), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--source", required=True, type=Path)
    fit.add_argument("--routing", required=True, choices=MODES)
    fit.add_argument("--dataset", type=Path)
    fit.add_argument("--steps", type=int, default=2000)
    fit.add_argument("--lr", type=float, default=3e-5)
    fit.add_argument("--accumulate", type=int, default=4)
    fit.add_argument("--seed", type=int, default=101)
    fit.add_argument("--val-windows", type=int, default=32)
    fit.add_argument("--mid-tokens", type=int, default=32)
    fit.add_argument("--leaf-tokens", type=int, default=16)
    rollout = commands.add_parser("evaluate")
    rollout.add_argument("--run", required=True, type=Path)
    rollout.add_argument("--reference", required=True, type=Path)
    rollout.add_argument("--count", type=int, default=96)
    for command in (fit, rollout):
        command.add_argument("--out", required=True, type=Path)
        command.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    args.profile = "v100"
    if not args.device.startswith("cuda:"):
        parser.error("Expected an explicit CUDA device")
    if args.command == "train":
        if (min(args.steps, args.accumulate, args.val_windows, args.leaf_tokens) < 1
                or args.leaf_tokens >= args.mid_tokens or not math.isfinite(args.lr) or args.lr <= 0):
            parser.error("Expected positive settings and fewer tokens at the leaves than at the intermediate nodes")
        with lock_output(args.out / "train.json"):
            train(args)
    else:
        if args.count < 1:
            parser.error("Expected a positive rollout count")
        evaluate(args)


if __name__ == "__main__":
    main()
