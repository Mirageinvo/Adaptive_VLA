"""Replay Square A/A inputs and swap one camera at a time without stepping MuJoCo."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from robomimic_can_replay import sha256
from robomimic_measurements import freeze_arm
from robomimic_tasks import camera_keys, proprio_keys
from smolvla_prepare import array_hash, read
from tree_ablation_manifest import freeze_json


REPEATS = 5


def select_observations(archive, cameras, proprio, execute):
    sides = ("closed_a", "closed_b")
    left, right = (archive[f"{side}_commands"] for side in sides)
    command = next((i for i, (a, b) in enumerate(zip(left, right)) if not np.array_equal(a, b)), None)
    if command is None:
        return None
    states = [archive[f"{side}_states"] for side in sides]
    if any(len(s) <= command for s in states) or not np.array_equal(states[0][:command + 1], states[1][:command + 1]):
        raise ValueError("Physics already differs at the first command divergence")
    replans = [archive[f"{side}_plan_steps"] for side in sides]
    earlier = [steps[steps <= command] for steps in replans]
    if not len(earlier[0]) or not np.array_equal(*earlier):
        raise ValueError("The two rollouts did not replan together before the command divergence")
    step, index = int(earlier[0][-1]), len(earlier[0]) - 1
    if not 0 <= command - step < execute:
        raise ValueError("The divergent command is outside the current execution prefix")

    obs = [{key: archive[f"{side}_{key}"][index].copy() for key in (*cameras, *proprio)} for side in sides]
    if any(not np.array_equal(obs[0][key], obs[1][key]) for key in proprio):
        raise ValueError("Proprioception already differs at the selected replan")
    plans = [archive[f"{side}_plans"][index][:execute] for side in sides]
    for plan, commands in zip(plans, (left, right), strict=True):
        executed = commands[step:step + execute]
        if len(plan) != execute or not np.array_equal(plan[:len(executed)], executed):
            raise ValueError("Saved plan does not match its executed prefix")

    cases = {
        name: {**obs[0], cameras[0]: obs[int(name[0] == "B")][cameras[0]],
               cameras[1]: obs[int(name[1] == "B")][cameras[1]]}
        for name in ("AA", "AB", "BA", "BB")
    }
    return dict(replan_step=step, command_step=command, cases=cases, archived_prefixes=plans)


def signatures(fields):
    result = {}
    for key, tensor in fields.items():
        data = tensor.detach().contiguous().reshape(-1).cpu().view(torch.uint8).numpy()
        result[key] = dict(dtype=str(tensor.dtype), shape=list(tensor.shape), sha256=array_hash(data))
    return result


def infer(policy, observation):
    plan_chunk, forward = policy.plan_chunk, policy.forward
    vlm = policy.model.bar.vlm
    get_image_features = vlm.get_image_features
    captured = {}

    def record_plan(inputs, state):
        captured["preprocessed"] = signatures(inputs)
        captured["state_sha256"] = array_hash(state)
        actions = plan_chunk(inputs, state)
        captured["prefix"] = actions[:policy.execute].copy()
        captured["plan_sha256"] = array_hash(actions)
        return actions

    def record_forward(*args, **kwargs):
        output = forward(*args, **kwargs)
        captured["raw_heads"] = signatures({key: output[key] for key in ("arm", "grip_logit")})
        return output

    def record_vision(*args, **kwargs):
        features = get_image_features(*args, **kwargs)
        captured["vision"] = signatures({"image_features": features})
        return features

    with (patch.object(policy, "plan_chunk", record_plan), patch.object(policy, "forward", record_forward),
          patch.object(vlm, "get_image_features", record_vision), torch.no_grad()):
        policy.start_episode()
        first = policy(ob=observation)
    captured["prefix_sha256"] = array_hash(captured["prefix"])
    if not np.array_equal(first, captured["prefix"][0]):
        raise ValueError("Policy did not execute the first action of the captured plan")
    return captured


def compare_prefixes(a, b):
    difference = np.abs(np.subtract(a, b, dtype=np.float64))
    return dict(first_different_command=next((i for i, row in enumerate(difference) if row.any()), None),
                max_abs=float(difference.max()))


def compare_observations(policy, example):
    cases = example["cases"]
    records = {key: [] for key in cases}
    for _ in range(REPEATS):
        for key, obs in cases.items():
            records[key].append(infer(policy, obs))
    first = {key: values[0]["prefix"] for key, values in records.items()}
    pairs = {}
    for a, b in (("AA", "BB"), ("AA", "BA"), ("AA", "AB"), ("AB", "BB"), ("BA", "BB")):
        pairs[f"{a}-{b}"] = compare_prefixes(first[a], first[b])
    matches = [np.array_equal(first[key], prefix)
               for key, prefix in zip(("AA", "BB"), example["archived_prefixes"], strict=True)]
    for samples in records.values():
        for sample in samples:
            sample.pop("prefix")
    return dict(replan_step=example["replan_step"], command_step=example["command_step"], samples=records,
                repeat_stability={key: {field: all(row[field] == samples[0][field] for row in samples)
                                        for field in samples[0]} for key, samples in records.items()},
                prefix_comparisons=pairs, matches_archived_prefix=dict(zip(("AA", "BB"), matches, strict=True)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device")
    parser.add_argument("--prepare-only", action="store_true", help="Verify and select archived cases without loading a model")
    args = parser.parse_args()
    if not args.prepare_only and not args.device:
        parser.error("An explicit --device is required for inference")
    path = args.traces / "summary.json"
    summary = read(path)
    cameras, proprio = camera_keys("square"), proprio_keys("square")
    if (summary["status"] != "completed" or len(summary["rows"]) != 16
            or len({row["seed"] for row in summary["rows"]}) != 16
            or summary["observations"] != dict(rgb=list(cameras), proprio=list(proprio))):
        raise ValueError("Expected the 16-start Square A/A archive")
    entry = summary["policy"]
    if entry["task"] != "square" or entry["policy"]["temporal_ensemble"] or entry["policy"]["execute"] != 8:
        raise ValueError("Expected the eight-command Square policy used in the trace")
    examples = {}
    for row in summary["rows"]:
        archive = args.traces / row["archive"]
        if sha256(archive) != row["archive_sha256"]:
            raise ValueError(f"Square trace archive changed: {archive}")
        with np.load(archive, allow_pickle=False) as data:
            example = select_observations(data, cameras, proprio, entry["policy"]["execute"])
        if example is not None:
            examples[row["seed"]] = example
    if not examples:
        raise ValueError("The archive has no executed-command divergence")
    report = dict(status="completed", source_summary_sha256=sha256(path), policy=entry,
                  camera_order=list(cameras), skipped_seeds=[r["seed"] for r in summary["rows"] if r["seed"] not in examples])
    if args.prepare_only:
        report.update(selected=[dict(seed=seed, replan_step=e["replan_step"], command_step=e["command_step"])
                                for seed, e in examples.items()])
    else:
        from robomimic_square_tree_exits import load_trained

        manifest = Path(entry["manifest"])
        if freeze_arm(manifest, entry["policy"]["exit_depth"]) != entry:
            raise ValueError("Loaded checkpoint does not match the archived policy")
        policy, _, _ = load_trained(SimpleNamespace(run=manifest.parent, device=args.device, profile="v100"))
        policy.model.exit_depth = entry["policy"]["exit_depth"]
        report.update(device=args.device, repeats=REPEATS,
                      rows=[dict(seed=seed, **compare_observations(policy, e)) for seed, e in examples.items()])
        if policy.device.type == "cuda":
            report["gpu_uuid"] = str(torch.cuda.get_device_properties(policy.device).uuid)
    freeze_json(args.out, report)


if __name__ == "__main__":
    main()
