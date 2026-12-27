"""Compare paired Square validation plans under fixed visual and proprioceptive stress."""
import argparse
from pathlib import Path

import numpy as np
import torch

import k21_model
from robomimic_can_replay import sha256, write_json
from robomimic_square_tree import DATASETS, matched_windows, window_inputs
from robomimic_square_tree_exits import POSITION_OFFSET
from square_progressive_flat_eval import ARMS, load_matched_policy
from square_temporal_distance_statistics import by_demo, estimate, window_keys
from square_parent_permutation import record_visual_maps
from tree_mechanisms_cache import sampled_rows


def inputs_under_stress(batch, state, index):
    pixels = batch["pixel_values"]
    rng = np.random.default_rng([710, index])
    noise = torch.as_tensor(rng.normal(0, .05, pixels.shape), device=pixels.device, dtype=pixels.dtype)
    # Use normalized model inputs. Replicate the boundary when shifting the image right.
    width = pixels.shape[-1]
    coordinates = (torch.arange(width, device=pixels.device) - 4).clamp_min(0)
    noisy_state = np.array(state, copy=True)
    noisy_state[..., :3] += rng.normal(0, .005, noisy_state[..., :3].shape)
    return dict(clean=(batch, state), rgb_noise=(dict(batch, pixel_values=pixels + noise), state),
                camera_shift=(dict(batch, pixel_values=pixels.index_select(-1, coordinates)), state),
                position_noise=(batch, noisy_state))


def compare(observations):
    tree, flat = [dict(rows=observations[name]) for name in ARMS]
    if window_keys(tree) != window_keys(flat):
        raise ValueError("The robustness comparison requires common validation windows")
    count = len({row["demo"] for row in tree["rows"]})
    draws = np.random.default_rng(710).integers(count, size=(10000, count))
    return {
        condition: {depth: {
            region: estimate(
                by_demo(tree, np.asarray([row["errors"][condition][depth][region]
                                          - row["errors"]["clean"][depth][region] for row in tree["rows"]]))
                - by_demo(flat, np.asarray([row["errors"][condition][depth][region]
                                            - row["errors"]["clean"][depth][region] for row in flat["rows"]])),
                draws,
            ) for region in ("prefix", "tail")
        } for depth in (8, 16, 24)}
        for condition in ("rgb_noise", "camera_shift", "position_noise")
    }


def plot(example, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (geometry, actions, attention) = plt.subplots(3, figsize=(8, 8), layout="constrained")
    for depth, data in example["exits"].items():
        for start, end in data["intervals"]:
            geometry.barh(f"L{depth}", end - start, left=start, edgecolor="white", color="#286985")
    geometry.set(xlabel="Action step", title="Tree query intervals")
    commands = np.asarray(example["exits"][24]["commands"])
    actions.plot(commands)
    actions.axvline(7.5, color="#444444", linestyle="--")
    actions.set(xlabel="Action step", ylabel="Normalized command", title="Predicted movement (L24)")
    maps = np.asarray(example["visual_attention"][-1])
    maps = maps.reshape(-1, *maps.shape[-2:]).mean(axis=0)
    attention.imshow(maps, aspect="auto", interpolation="nearest", cmap="viridis")
    attention.set(xlabel="Visual token", ylabel="Action query", title="Final visual router weights")
    fig.savefig(path)
    plt.close(fig)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "base", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--figure", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.profile = "v100"
    if args.out.exists():
        parser.error("Use a fresh output path")
    result = dict(status="incomplete", resolution="offline_plan_error",
                  conditions=dict(rgb_noise_normalized_sd=.05, camera_shift_px=4, position_noise_m_sd=.005),
                  pilot_sha256=sha256(args.pilot / "pilot.json"), observations={}, example=None)
    for mode in ARMS:
        policy, parent, _, _, contract = load_matched_policy(args, mode)
        dataset = DATASETS["square"]
        windows, _ = matched_windows(parent, dataset)
        rows = result["observations"][mode] = []
        for index in sampled_rows(windows, dataset, "valid", args.count, 101):
            _, demo, start = windows.splits["valid"][index]
            batch, state, target = window_inputs(policy, windows, "valid", index)
            values = {}
            for name, (observation, position) in inputs_under_stress(batch, state, index).items():
                example = not rows and name == "clean" and mode == ARMS[0]
                with torch.autocast(policy.device.type, dtype=policy.dtype):
                    if example:
                        with record_visual_maps(policy.model) as maps:
                            output = policy.model(observation, POSITION_OFFSET, k21_model.state11(position), all_exits=True)
                    else:
                        output = policy.model(observation, POSITION_OFFSET, k21_model.state11(position), all_exits=True)
                errors = {}
                for depth, prediction in output["exits"].items():
                    commands = prediction["arm"].float()
                    error = (commands - target[..., :6].float()).abs()
                    errors[depth] = dict(prefix=float(error[:, :policy.execute].mean()),
                                         tail=float(error[:, policy.execute:].mean()))
                values[name] = errors
                if example:
                    result["example"] = dict(demo=demo, start=start, seed=contract["seed"],
                                             visual_attention=[m[0].float().cpu().tolist() for m in maps],
                                             exits={d: dict(intervals=p["leaves" if d == 24 else "nodes"][0].cpu().tolist(),
                                                            readout_weights=p["weights"][0].cpu().tolist(),
                                                            commands=p["arm"][0].cpu().tolist())
                                                    for d, p in output["exits"].items()})
            rows.append(dict(index=index, demo=demo, start=start, errors=values))
        del policy
        torch.cuda.empty_cache()
        write_json(args.out, result)
    result["paired_tree_minus_progressive_flat_stress_effect"] = compare(result["observations"])
    if args.figure is not None:
        plot(result["example"], args.figure)
    result["status"] = "completed"
    write_json(args.out, result)


if __name__ == "__main__":
    main()
