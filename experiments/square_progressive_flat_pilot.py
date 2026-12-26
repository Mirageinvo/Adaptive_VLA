"""Matched Square training from one BAR checkpoint for Tree and Progressive Flat."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import k21_model
import k34_model
import k34_progressive_flat
import k34_train
from robomimic_can_bar_eval import restore_trainable
from robomimic_can_bar_train import save_trainable
from robomimic_can_replay import sha256, write_json
from robomimic_square_tree import build_policy, matched_windows, window_inputs
from robomimic_square_tree_exits import (
    POSITION_OFFSET, exit_losses, joint_lr, parameter_groups, source_hashes, train_update, warmup_fingerprint,
)
from square_tree_variants import configure, contract as tree_contract


def new_policy(args, mode, builder, *, policy_type=None):
    torch.manual_seed(args.seed)
    policy, parent = build_policy(args, args.base, mode, args.seed, model_builder=builder, policy_type=policy_type)
    if parent["task"] != "square":
        raise ValueError("The paired pilot requires a Square BAR source")
    model = policy.model
    model.attach_exits()
    if args.matched_readout and mode == "parents_attn24":
        configure(model, tree_contract("own", "uniform"))
        model.router.eps = 1.
    return policy, parent


def run_arm(args, mode, builder):
    policy, parent = new_policy(args, mode, builder)
    model = policy.model
    windows, counts = matched_windows(parent, args.dataset)
    if counts["valid"] < args.val_windows:
        raise ValueError("Not enough validation windows for the registered pilot budget")
    valid = np.linspace(0, counts["valid"] - 1, args.val_windows, dtype=int).tolist()
    rng = np.random.default_rng(args.seed)
    batches = rng.integers(counts["train"], size=(args.updates, args.accumulate))
    groups = parameter_groups(model)
    result = dict(
        bar_weights_sha256=sha256(args.base / "bar_weights.pt"), dataset_sha256=parent["dataset_sha256"],
        batch_schedule_sha256=hashlib.sha256(batches.astype("<i8").tobytes()).hexdigest(),
        trainable_parameters={key: sum(p.numel() for p in values) for key, values in groups.items()},
        validation_windows=valid, updates=[],
    )
    model.eval()
    inputs, states, _ = window_inputs(policy, windows, "valid", valid[0])
    state = k21_model.state11(states)
    with torch.inference_mode(), torch.autocast(policy.device.type, dtype=policy.dtype):
        joint = model.forward_all(inputs, POSITION_OFFSET, state)["exits"]
        geometry = hashlib.sha256()
        for depth, query_layers in zip(k34_model.EXITS, (32, 128, 352), strict=True):
            separate = model(inputs, POSITION_OFFSET, state, exit_depth=depth)
            if (sum(model.counters["active"]) != query_layers
                    or model.counters["heads"] != [depth]
                    or any(not torch.equal(separate[key], joint[depth][key]) for key in ("arm", "grip_logit"))):
                raise RuntimeError(f"{mode} has an inconsistent L{depth} exit")
            for key in ("leaves" if depth == 24 else "nodes", "weights"):
                geometry.update(joint[depth][key].float().cpu().numpy().tobytes())
    result["joint_exit_parity"] = True
    result["readout_geometry_sha256"] = geometry.hexdigest()
    del inputs, states, state, joint, separate

    @torch.inference_mode()
    def validate():
        model.eval()
        values = torch.stack([exit_losses(policy, windows, "valid", i)[1] for i in valid])
        return values.mean(dim=0).tolist()

    result["initial_validation"] = validate()
    result["query_layers"] = sum(model.counters["active"])
    model.train()
    model.bar.vlm.vision_model.eval()
    scaler = torch.amp.GradScaler("cuda", init_scale=256, enabled=policy.dtype == torch.float16)
    for step, batch in enumerate(batches):
        if step in (0, args.warm_updates):
            phase = "warmup" if step < args.warm_updates else "main"
            k34_train.set_phase(groups, phase)
            model.zero_grad(set_to_none=True)
            optimizer = k34_train.make_opt(torch, groups, phase)
            params = [p for group in optimizer.param_groups for p in group["params"]]
        if step >= args.warm_updates:
            for group in optimizer.param_groups:
                group["lr"] = joint_lr(step - args.warm_updates, group["base"], args.updates - args.warm_updates)
        losses, norm = train_update(policy, windows, batch, optimizer, scaler, params)
        result["updates"].append(dict(step=step + 1, loss=losses, gradient_norm=norm,
                                      lr={g["name"]: g["lr"] for g in optimizer.param_groups}))
        if step == 0 or (step + 1) % 20 == 0 or step + 1 == args.updates:
            print(f"{mode} {step + 1}/{args.updates} {losses}", flush=True)
    result["final_validation"] = validate()
    checkpoint = args.out / f"{mode}.pt"
    before = [warmup_fingerprint(policy, windows, valid, depth=d) for d in k34_model.EXITS]
    save_trainable(model, checkpoint)
    del validate, model, policy, optimizer, params, groups, group
    torch.cuda.empty_cache()
    restored, _ = new_policy(args, mode, builder)
    restore_trainable(restored.model, checkpoint)
    restored.model.eval()
    after = [warmup_fingerprint(restored, windows, valid, depth=d) for d in k34_model.EXITS]
    if before != after:
        raise RuntimeError(f"Restoring {mode} changed its predictions")
    result["weights_sha256"] = sha256(checkpoint)
    result["reload_parity"] = True
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--profile", default="v100")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--updates", type=int, default=16)
    parser.add_argument("--warm-updates", type=int, default=2)
    parser.add_argument("--accumulate", type=int, default=1)
    parser.add_argument("--val-windows", type=int, default=4)
    parser.add_argument("--matched-readout", action="store_true")
    parser.add_argument("--full", action="store_true", help="Use the complete matched K-34 budget from BAR")
    parser.add_argument("--source-revision")
    args = parser.parse_args()
    if args.full:
        if not args.matched_readout:
            parser.error("The full comparison requires matched readout")
        args.warm_updates = k34_train.WARM_UPDATES
        args.updates = args.warm_updates + k34_train.MAIN_UPDATES
        args.accumulate = 4
    if (not 0 <= args.warm_updates < args.updates or (not args.full and args.updates > 1000)
            or min(args.accumulate, args.val_windows) < 1):
        parser.error("Use positive sampling budgets and up to 1000 updates for a pilot")
    if args.updates > 32 and args.val_windows < 32:
        parser.error("Use at least 32 validation windows for an extended pilot")
    args.out.mkdir(parents=True, exist_ok=False)
    contract = dict(status="incomplete", seed=args.seed, updates=args.updates,
                    warm_updates=args.warm_updates, accumulation=args.accumulate,
                    matched_readout=args.matched_readout, full=args.full, source_revision=args.source_revision,
                    implementation_sha256={**source_hashes(), **{Path(p).name: sha256(Path(p))
                                           for p in (__file__, k34_progressive_flat.__file__)}},
                    comparison="same BAR, Square windows, update schedule and K-34 objective")
    path = args.out / "pilot.json"
    write_json(path, contract)
    modes = ("parents_attn24", k34_progressive_flat.MODE)
    builders = (k34_model.build, lambda torch: {
        "make": lambda _mode, *a, **kw: k34_progressive_flat.build(torch)(
            *a, matched_readout=args.matched_readout, **kw)
    })
    for mode, builder in zip(modes, builders, strict=True):
        contract[mode] = run_arm(args, mode, builder)
        write_json(path, contract)
        torch.cuda.empty_cache()
    fields = ("bar_weights_sha256", "dataset_sha256", "batch_schedule_sha256",
              "validation_windows", "query_layers")
    if args.matched_readout:
        fields += ("readout_geometry_sha256",)
    for field in fields:
        if contract[modes[0]][field] != contract[modes[1]][field]:
            raise ValueError(f"Different {field} in the paired pilot")
    contract["status"] = "completed"
    write_json(path, contract)
    print(json.dumps(contract, indent=2))


if __name__ == "__main__":
    main()
