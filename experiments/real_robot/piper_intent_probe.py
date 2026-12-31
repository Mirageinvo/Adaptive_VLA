"""Capture frozen joint gripper probabilities and paired interventions on recorded dev observations."""
import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .data import Windows, sha256_file, write_new_json
from .offline import ReplayPolicy
from .piper_control import Limits
from .policy import decode_tree
from .protocol import EXECUTE, HORIZON
from .tree import model_inputs


DEPTHS = (8, 16, 24)
SHIFTS = (-5, -2, -1, 1, 2, 5)
PATHS = ("both", "prompt", "projection")


def modified_inputs(sample, width, path, *, frozen_state=None):
    """The final coordinate is the right jaw width in metres."""
    if path not in PATHS:
        raise ValueError("Unknown proprioception path")
    state = sample["state"] if frozen_state is None else frozen_state
    changed = state.copy()
    changed[-1] = width
    return dict(sample, state=changed if path != "projection" else state), changed if path != "prompt" else state


@torch.no_grad()
def predict(policy, sample, projection=None):
    config = policy.bar_config
    inputs, state = model_inputs(policy.processor, [sample], config, policy.device, policy.dtype)
    if projection is not None:
        state = torch.as_tensor(projection[None], device=policy.device)
    with torch.autocast("cuda", dtype=policy.dtype):
        outputs = policy.model.forward_all(inputs, policy.offset, state)["exits"]
    values = [decode_tree(outputs[d], config["action_center"][:6], config["action_scale"][:6])
              ["gripper_open_probability"][0] for d in DEPTHS]
    return torch.stack(values).cpu().numpy()


def validate_sources(args):
    split = json.loads(args.split.read_text())
    events = json.loads(args.events.read_text())
    summary = json.loads((args.cache / "verified_summary.json").read_text())
    selected = {e["sha256"] for e in split["partitions"]["dev"]}
    if (split["task"] != "stack_cans" or events["task"] != split["task"]
            or set(events["episodes"]) != selected or events["partition"] != "dev"
            or events["split_sha256"] != sha256_file(args.split) or summary["split_sha256"] != events["split_sha256"]
            or summary["partition"] != "dev" or summary["execute"] != EXECUTE or summary["horizon"] != HORIZON):
        raise ValueError("Expected the complete reviewed Stack Cans dev set")
    bank = Windows(args.root, split, "dev", stride=1)
    args.policy, args.stage, args.depth, args.device = "tree", "joint", 24, "cuda:0"
    policy = ReplayPolicy(args, split)
    cached, hashes = {}, {}
    for d in DEPTHS:
        path = args.cache / f"tree_L{d}.json"
        capture = json.loads(path.read_text())
        expected = dict(policy.manifest, depth=d)
        if (capture["checkpoint_id"] != policy.digest or capture["checkpoint_provenance"] != expected
                or summary["checkpoints"][f"tree_L{d}"] != dict(expected, checkpoint_id=policy.digest)
                or capture["limits_sha256"] != sha256_file(args.limits)
                or capture["split_sha256"] != events["split_sha256"]
                or (capture["partition"], capture["stage"], capture["depth"], capture["stride"], capture["horizon"])
                != ("dev", "joint", d, EXECUTE, HORIZON)):
            raise ValueError("Reference H20 predictions do not match the selected model or split")
        cached[d] = capture["episodes"]
        hashes[d] = sha256_file(path)
    meta = dict(task=split["task"], partition="dev", stage="joint", depths=list(DEPTHS), checkpoint=policy.digest,
                source_cache_sha256=hashes, split_sha256=events["split_sha256"], labels_sha256=sha256_file(args.labels),
                events_sha256=sha256_file(args.events), limits_sha256=sha256_file(args.limits),
                model_manifest=policy.manifest, code_sha256=sha256_file(Path(__file__)),
                gpu=torch.cuda.get_device_name(0), dtype=str(policy.dtype))
    return bank, policy, cached, events, meta


def baseline(policy, sample, count, cache, file):
    plans = []
    for t in range(count):
        if t % EXECUTE == 0 and t + HORIZON <= count:
            p = np.asarray([cache[d][file][t // EXECUTE] for d in DEPTHS], dtype=np.float32)[:, :, 6]
            if t == 0:
                replay = predict(policy, sample(t))
                if not np.array_equal(replay, p):
                    raise ValueError(f"Joint outputs differ from separate replay at {file}: {np.max(abs(replay - p))}")
        else:
            p = predict(policy, sample(t))
        plans.append(p)
        if (t + 1) % 100 == 0:
            print(file, t + 1, count, flush=True)
    return np.stack(plans)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    for flag in ("split", "base", "bar-run", "tree-run", "labels", "events", "limits", "cache", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--interventions", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("Invalid shard")
    bank, policy, cached, events, meta = validate_sources(args)
    mode = "intervention" if args.interventions else "baseline"
    limits = Limits.from_mapping(json.loads(args.limits.read_text()))
    args.out.mkdir(exist_ok=True, parents=True)
    for i, entry in enumerate(bank.episodes):
        if i % args.shards != args.shard:
            continue
        first, count = bank.bounds[i] - entry["rows"], entry["rows"]
        file = entry["file"]
        start = monotonic()

        def sample(t):
            if not 0 <= t < count:
                raise IndexError("Cannot cross a demonstration boundary")
            return bank[first + t]

        dst = args.out / (mode + "_" + Path(file).stem)
        if dst.with_suffix(".json").exists():
            raise FileExistsError(dst)
        if args.interventions:
            from .piper_width_probe import intervene
            arrays = intervene(policy, sample, events["episodes"][entry["sha256"]], limits)
        else:
            arrays = dict(plans=baseline(policy, sample, count, cached, file))
        path = dst.with_suffix(".npz")
        with path.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        write_new_json(dst.with_suffix(".json"), dict(meta, file=file, sha256=entry["sha256"], mode=mode,
                                                       rows=count, payload_sha256=sha256_file(path)))
        print("finished", mode, file, round(monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    main()
