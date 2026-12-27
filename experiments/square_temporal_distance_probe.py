"""Compare temporal permutation sensitivity on matched offline Square windows."""
import argparse
from pathlib import Path

import numpy as np
import torch

import k21_model
import k34_progressive_flat
from robomimic_can_replay import sha256, write_json
from robomimic_square_tree import DATASETS, matched_windows, window_inputs
from robomimic_square_tree_exits import POSITION_OFFSET, load_trained
from square_parent_permutation import install
from square_progressive_flat_eval import load_matched_policy
from square_temporal_distance_statistics import ACTION_ARMS, analyze_report, far_exchange_order
from tree_mechanisms_cache import sampled_rows


def partial_order(first, count):
    order = list(range(8))
    for i in range(first, first + count, 2):
        order[i], order[i + 1] = order[i + 1], order[i]
    return order


def distance_probe_patterns(far_subsets, after_expand):
    probes = {f"shift{i}": ("distance", i, None) for i in range(8)}
    probes["local_all"] = ("local", 0, None)
    if after_expand:
        probes.update({f"query_{k}": v for k, v in list(probes.items())})
    for first, count in ((0, 2), (0, 4), (0, 6), (3, 2), (6, 2)):
        probes[f"partial_{first}_{count}"] = ("custom", 0, partial_order(first, count))
    if far_subsets:
        for mask in range(16):
            probes[f"far_{mask:02d}"] = ("custom", 0, far_exchange_order(mask))
    return probes


def temporal_distance(exits, plan, execute):
    query_order = plan["flat_query_order"]
    level = 24 if query_order is not None else 16
    order = query_order if query_order is not None else plan["parent_order"]
    output = exits[level]
    centers = output["leaves" if level == 24 else "nodes"][0].float().mean(dim=-1)
    offsets = (centers - centers[order]).abs()
    prefix_weights = output["weights"][0, :execute].float().mean(dim=0)
    return dict(mean_distance_steps=float(offsets.mean()), prefix_distance_steps=float(offsets @ prefix_weights))


def load_policy(args):
    if args.pilot is None:
        policy, parent, report = load_trained(args)
        return policy, parent, report, sha256(args.run / "train.json"), report["seed"]
    policy, parent, report, manifest, contract = load_matched_policy(args, args.pilot_arm)
    return policy, parent, report, sha256(manifest), contract["seed"]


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
    parser.add_argument("--after-expand", action="store_true", help="Add the Tree query-swap control")
    parser.add_argument("--far-subsets", action="store_true")
    parser.add_argument("--far-only", action="store_true", help="Run only the 16 distant partial swaps")
    parser.add_argument("--far-at-layer17", action="store_true",
                        help="Swap complete child queries before layer 17 in the distant-exchange series")
    parser.add_argument("--record-far-actions", action="store_true",
                        help="Save predicted movement for identity, each single exchange and the full exchange")
    args = parser.parse_args()
    args.profile = "v100"
    if args.count < 1 or args.out.exists() or (args.pilot is not None and args.base is None):
        parser.error("Use a fresh report, a positive sample count and the BAR source for pilot weights")
    policy, parent, report, manifest, training_seed = load_policy(args)
    if parent["task"] != "square":
        raise ValueError("Use a Square policy")
    dataset = args.dataset or DATASETS["square"]
    windows, _ = matched_windows(parent, dataset)
    samples = sampled_rows(windows, dataset, "valid", args.count, args.sample_seed)
    model = policy.model
    original = model.forward
    if (args.record_far_actions or args.far_at_layer17) and not args.far_only:
        parser.error("Action recording and matched query exchanges require --far-only")
    if args.after_expand and not model.hierarchical:
        parser.error("Flat controls already swap complete queries before layer 17")
    probes = distance_probe_patterns(args.far_subsets or args.far_only, args.after_expand)
    if args.far_only:
        probes = {label: spec for label, spec in probes.items() if label.startswith("far_")}
    output = dict(status="incomplete", model_mode=model.mode, dataset_sha256=parent["dataset_sha256"],
                  source_manifest_sha256=manifest, weights_sha256=report["weights_sha256"],
                  training_seed=training_seed, matched_pair=args.pilot is not None,
                  sample_seed=args.sample_seed, count=args.count, rows=[], arms={})
    output["implementation_sha256"] = {
        p.name: sha256(p) for p in (Path(__file__), Path(__file__).with_name("square_parent_permutation.py"))
    }
    if args.record_far_actions:
        output["action_additivity"] = dict(executed_steps=policy.execute)
    with torch.inference_mode(), torch.autocast(policy.device.type, dtype=policy.dtype):
        for index in samples:
            _, demo, start = windows.splits["valid"][index]
            inputs, states, target = window_inputs(policy, windows, "valid", index)
            state = k21_model.state11(states)
            exits = original(inputs, POSITION_OFFSET, state, all_exits=True)["exits"]
            base = exits[24]["arm"][0].float()
            reference = target[0, :, :6].float()
            arms = {}
            for label, spec in probes.items():
                plan = install(model, *spec, after_expand=label.startswith("query_")
                               or (args.far_at_layer17 and label.startswith("far_")))
                output["arms"][label] = plan
                try:
                    arm = model(inputs, POSITION_OFFSET, state, exit_depth=24)["arm"][0].float()
                finally:
                    model.forward = original
                delta = (arm - base).abs().mean(dim=-1)
                excess = (arm - reference).abs().mean(dim=-1) - (base - reference).abs().mean(dim=-1)
                arms[label] = dict(action_change=delta.cpu().tolist(), action_error_delta=excess.cpu().tolist(),
                                   prefix_mae_delta=float(excess[:policy.execute].mean()),
                                   tail_mae_delta=float(excess[policy.execute:].mean()),
                                   **temporal_distance(exits, plan, policy.execute))
                if args.record_far_actions and label in ACTION_ARMS:
                    if label == "far_00" and not torch.equal(arm, base):
                        raise ValueError("The zero-exchange movement plan must match the baseline")
                    arms[label]["predicted_movement"] = arm.cpu().tolist()
            output["rows"].append(dict(index=index, demo=demo, start=start, arms=arms))
            if len(output["rows"]) % 8 == 0:
                write_json(args.out, output)
                print(f"{len(output['rows'])}/{args.count}", flush=True)
    output["summary"] = analyze_report(output)
    output["status"] = "completed"
    write_json(args.out, output)


if __name__ == "__main__":
    main()
