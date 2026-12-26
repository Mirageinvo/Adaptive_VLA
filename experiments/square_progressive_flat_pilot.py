"""Short, matched Square fit from one BAR checkpoint for Tree and Progressive Flat."""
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
from robomimic_square_tree_exits import POSITION_OFFSET, exit_losses, parameter_groups, train_update, warmup_fingerprint


def run_arm(args, mode, builder):
    torch.manual_seed(args.seed)
    policy, parent = build_policy(args, args.base, mode, args.seed, model_builder=builder)
    if parent["task"] != "square":
        raise ValueError("The paired pilot requires a Square BAR source")
    model = policy.model
    model.attach_exits()
    windows, counts = matched_windows(parent, args.dataset)
    valid = np.linspace(0, counts["valid"] - 1, min(4, counts["valid"]), dtype=int).tolist()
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
        for depth, query_layers in zip(k34_model.EXITS, (32, 128, 352), strict=True):
            separate = model(inputs, POSITION_OFFSET, state, exit_depth=depth)
            if (sum(model.counters["active"]) != query_layers
                    or model.counters["heads"] != [depth]
                    or any(not torch.equal(separate[key], joint[depth][key]) for key in ("arm", "grip_logit"))):
                raise RuntimeError(f"{mode} has an inconsistent L{depth} exit")
    result["joint_exit_parity"] = True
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
        losses, norm = train_update(policy, windows, batch, optimizer, scaler, params)
        result["updates"].append(dict(step=step + 1, loss=losses, gradient_norm=norm))
        print(f"{mode} {step + 1}/{args.updates} {losses}", flush=True)
    result["final_validation"] = validate()
    checkpoint = args.out / f"{mode}.pt"
    before = [warmup_fingerprint(policy, windows, valid, depth=d) for d in k34_model.EXITS]
    save_trainable(model, checkpoint)
    restore_trainable(model, checkpoint)
    after = [warmup_fingerprint(policy, windows, valid, depth=d) for d in k34_model.EXITS]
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
    args = parser.parse_args()
    if not 0 <= args.warm_updates < args.updates <= 32 or args.accumulate < 1:
        parser.error("Use at most 32 updates, including at least one joint update")
    args.out.mkdir(parents=True, exist_ok=False)
    contract = dict(status="incomplete", seed=args.seed, updates=args.updates,
                    warm_updates=args.warm_updates, accumulation=args.accumulate,
                    implementation_sha256={Path(p).name: sha256(Path(p))
                                           for p in (__file__, k34_progressive_flat.__file__)},
                    comparison="same BAR, Square windows, update schedule and K-34 objective")
    path = args.out / "pilot.json"
    write_json(path, contract)
    modes = ("parents_attn24", k34_progressive_flat.MODE)
    builders = (k34_model.build, lambda torch: {
        "make": lambda _mode, *a, **kw: k34_progressive_flat.build(torch)(*a, **kw)
    })
    for mode, builder in zip(modes, builders, strict=True):
        contract[mode] = run_arm(args, mode, builder)
        write_json(path, contract)
        torch.cuda.empty_cache()
    for field in ("bar_weights_sha256", "dataset_sha256", "batch_schedule_sha256",
                  "validation_windows", "query_layers"):
        if contract[modes[0]][field] != contract[modes[1]][field]:
            raise ValueError(f"Different {field} in the paired pilot")
    contract["status"] = "completed"
    write_json(path, contract)
    print(json.dumps(contract, indent=2))


if __name__ == "__main__":
    main()
