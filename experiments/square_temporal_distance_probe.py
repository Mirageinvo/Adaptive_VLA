"""Compare temporal permutation sensitivity on matched offline Square windows."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import k21_model
import k34_model
import k34_progressive_flat
from robomimic_can_bar_eval import restore_trainable
from robomimic_can_replay import sha256, write_json
from robomimic_square_tree import DATASETS, matched_windows, window_inputs
from robomimic_square_tree_exits import POSITION_OFFSET, load_trained
from square_geometry_statistics import summarize
from square_parent_permutation import install
from square_progressive_flat_pilot import new_policy
from tree_mechanisms_cache import sampled_rows


def partial_order(first, count):
    order = list(range(8))
    for i in range(first, first + count, 2):
        order[i], order[i + 1] = order[i + 1], order[i]
    return order


def load_policy(args):
    if args.pilot is None:
        policy, parent, report = load_trained(args)
        return policy, parent, report, sha256(args.run / "train.json")
    path = args.pilot / "pilot.json"
    contract = json.loads(path.read_text())
    mode = args.pilot_arm
    report = contract[mode]
    weights = args.pilot / f"{mode}.pt"
    if (contract["status"] != "completed" or not contract["matched_readout"]
            or sha256(weights) != report["weights_sha256"]
            or sha256(args.base / "bar_weights.pt") != report["bar_weights_sha256"]):
        raise ValueError("Use a completed matched Progressive Flat pilot and its exact BAR source")
    args.seed, args.matched_readout = contract["seed"], True
    builder = k34_model.build
    if mode == k34_progressive_flat.MODE:
        model_type = k34_progressive_flat.build(torch)
        builder = lambda _: {"make": lambda _mode, *a, **kw: model_type(*a, matched_readout=True, **kw)}
    policy, parent = new_policy(args, mode, builder)
    if report["dataset_sha256"] != parent["dataset_sha256"]:
        raise ValueError("The BAR data contract differs from the pilot")
    restore_trainable(policy.model, weights)
    policy.model.eval()
    return policy, parent, report, sha256(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    weights = parser.add_mutually_exclusive_group(required=True)
    weights.add_argument("--run", type=Path)
    weights.add_argument("--pilot", type=Path)
    parser.add_argument("--pilot-arm", choices=("parents_attn24", k34_progressive_flat.MODE),
                        default=k34_progressive_flat.MODE)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--sample-seed", type=int, default=101)
    args = parser.parse_args()
    args.profile = "v100"
    if args.count < 1 or args.out.exists() or (args.pilot is not None and args.base is None):
        parser.error("Use a fresh report, a positive sample count and the BAR source for pilot weights")
    policy, parent, report, manifest = load_policy(args)
    if parent["task"] != "square":
        raise ValueError("Use a Square policy")
    dataset = args.dataset or DATASETS["square"]
    windows, _ = matched_windows(parent, dataset)
    samples = sampled_rows(windows, dataset, "valid", args.count, args.sample_seed)
    model = policy.model
    original = model.forward
    probes = {f"shift{i}": ("distance", i, None) for i in range(5)}
    probes["local_all"] = ("local", 0, None)
    for first, count in ((0, 2), (0, 4), (0, 6), (3, 2), (6, 2)):
        probes[f"partial_{first}_{count}"] = ("custom", 0, partial_order(first, count))
    output = dict(status="incomplete", model_mode=model.mode, dataset_sha256=parent["dataset_sha256"],
                  source_manifest_sha256=manifest, weights_sha256=report["weights_sha256"],
                  sample_seed=args.sample_seed, count=args.count, rows=[], arms={})
    output["implementation_sha256"] = {
        p.name: sha256(p) for p in (Path(__file__), Path(__file__).with_name("square_parent_permutation.py"))
    }
    with torch.inference_mode(), torch.autocast(policy.device.type, dtype=policy.dtype):
        for index in samples:
            _, demo, start = windows.splits["valid"][index]
            inputs, states, target = window_inputs(policy, windows, "valid", index)
            state = k21_model.state11(states)
            base = original(inputs, POSITION_OFFSET, state, exit_depth=24)["arm"][0].float()
            reference = target[0, :, :6].float()
            arms = {}
            for label, spec in probes.items():
                output["arms"][label] = install(model, *spec)
                try:
                    arm = model(inputs, POSITION_OFFSET, state, exit_depth=24)["arm"][0].float()
                finally:
                    model.forward = original
                delta = (arm - base).abs().mean(dim=-1)
                excess = (arm - reference).abs().mean(dim=-1) - (base - reference).abs().mean(dim=-1)
                arms[label] = dict(action_change=delta.cpu().tolist(), action_error_delta=excess.cpu().tolist(),
                                   prefix_mae_delta=float(excess[:policy.execute].mean()),
                                   tail_mae_delta=float(excess[policy.execute:].mean()))
            output["rows"].append(dict(index=index, demo=demo, start=start, arms=arms))
            if len(output["rows"]) % 8 == 0:
                write_json(args.out, output)
                print(f"{len(output['rows'])}/{args.count}", flush=True)
    demos = np.asarray([r["demo"] for r in output["rows"]])
    output["summary"] = {
        arm: {key: summarize(np.asarray([row["arms"][arm][key] for row in output["rows"]]), demos, args.sample_seed)
              for key in ("prefix_mae_delta", "tail_mae_delta")}
        for arm in probes
    }
    output["status"] = "completed"
    write_json(args.out, output)


if __name__ == "__main__":
    main()
