"""Capture the same signed Square features for the conditional, pose and gate probes."""
from itertools import zip_longest
from pathlib import Path
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from robomimic_can_replay import lock_output, sha256
from robomimic_square_tree import window_inputs
from smolvla_prepare import read
from tree_ablation_manifest import freeze_json


@torch.inference_mode()
def capture(policy, batch, state):
    import k21_model
    from robomimic_square_tree_exits import POSITION_OFFSET

    model = policy.model
    features, latent = {}, []
    original = model._head

    def head(depth, features_in, intervals, weights, counts):
        features[depth] = (features_in.detach().float(), intervals.detach().float(), weights.detach().float())
        return original(depth, features_in, intervals, weights, counts)

    handle = model.readout.mlp[-1].register_forward_pre_hook(lambda _, args: latent.append(args[0].detach().float()))
    try:
        with patch.object(model, "_head", head), torch.autocast(policy.device.type, dtype=policy.dtype,
                                                              enabled=policy.device.type == "cuda"):
            result = model(batch, POSITION_OFFSET, k21_model.state11(state), all_exits=True)
    finally:
        handle.remove()
    if set(features) != {8, 16, 24} or len(latent) != 1:
        raise RuntimeError("Square feature capture missed a registered head")
    cached = {f"{name}{depth}": value for depth, values in features.items()
              for name, value in zip(("h", "iv", "w"), values, strict=True)}
    cached.update(leaf_hidden=latent[0], dense_y=result["y"].float(), dense_arm=result["arm"].float())
    return cached


def sampled_rows(windows, dataset, split, count, seed):
    """Take round-robin, shuffled windows from whole demonstrations with 21 observed states."""
    import h5py

    groups = {}
    with h5py.File(dataset, "r") as source:
        lengths = {name: len(demo["obs/robot0_eef_pos"]) for name, demo in source["data"].items()}
    for index, (_, demo, step) in enumerate(windows.splits[split]):
        if step + 20 < lengths[demo]:
            groups.setdefault(demo, []).append(index)
    rng = np.random.default_rng([28, seed, int(split == "valid")])
    groups = [rng.permutation(groups[demo]).tolist() for demo in rng.permutation(sorted(groups))]
    selected = []
    for round_rows in zip_longest(*groups):
        selected.extend(index for index in round_rows if index is not None)
        if len(selected) >= count:
            break
    if len(selected) != count:
        raise ValueError(f"Only {len(selected)} cached rows available for {split}")
    return selected[:count]


def demonstration_poses(dataset, demo, step):
    import h5py
    from scipy.spatial.transform import Rotation

    with h5py.File(dataset, "r") as source:
        obs = source["data"][demo]["obs"]
        p = obs["robot0_eef_pos"][step:step + 21]
        q = obs["robot0_eef_quat"][step:step + 21]
    if p.shape != (21, 3) or q.shape != (21, 4) or not np.isfinite(p).all() or not np.isfinite(q).all():
        raise ValueError(f"{demo}/{step}: expected future xyz and xyzw quaternions at state times 0..20")
    return p.astype(np.float32), Rotation.from_quat(q).as_matrix().astype(np.float32)


def build_cache(policy, windows, provenance, dataset, output, *, train, valid):
    policy.model.eval()
    bank = {split: sampled_rows(windows, dataset, split, count, provenance["k34"]["seed"])
            for split, count in (("train", train), ("valid", valid))}
    if {windows.splits["train"][i][1] for i in bank["train"]} & {windows.splits["valid"][i][1] for i in bank["valid"]}:
        raise ValueError("Cache train and validation demonstrations overlap")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "cache_manifest.json"
    contract = dict(source=provenance, bank=bank, dataset=str(Path(dataset).resolve()), builder_sha256=sha256(Path(__file__)),
                    head_features="at_corresponding_exits", times="states_0_through_20", pose="world_meters_xyzw_to_SO3")
    with lock_output(path):
        if path.is_file():
            manifest = read(path)
            if manifest["contract"] != contract:
                raise ValueError("Existing feature cache has a different contract")
            for key in manifest["shards"]:
                load_cache(path, key)
            return manifest
        shards = {}
        for split, indices in bank.items():
            packed = {}
            demos, starts = [], []
            for i in indices:
                batch, state, target, mask = window_inputs(policy, windows, split, i, include_valid=True)
                captured = capture(policy, batch, state)
                _, demo, start = windows.splits[split][i]
                pos, rotation = demonstration_poses(dataset, demo, start)
                np.testing.assert_allclose(pos[0], state[0, :3], atol=1e-6, rtol=0)
                row = {name: value[0].cpu().numpy() for name, value in captured.items()}
                row.update(actions=target[0].cpu().numpy(), valid=mask[0].cpu().numpy(), state=state[0],
                           position=pos, rotation=rotation)
                for name, value in row.items():
                    packed.setdefault(name, []).append(value)
                demos.append(demo)
                starts.append(start)
            shard = output / f"{split}.npz"
            tmp = shard.with_suffix(".tmp")
            with tmp.open("wb") as sink:
                np.savez_compressed(sink, demo=np.asarray(demos), start=np.asarray(starts),
                                    **{name: np.stack(values) for name, values in packed.items()})
            tmp.replace(shard)
            shards[split] = dict(path=shard.name, sha256=sha256(shard), count=len(indices), bytes=shard.stat().st_size)
        manifest = dict(status="completed", contract=contract, shards=shards)
        freeze_json(path, manifest)
    return manifest


def load_cache(path, split):
    entry = read(path)["shards"][split]
    shard = path.parent / entry["path"]
    if sha256(shard) != entry["sha256"]:
        raise ValueError("Feature cache shard differs from the manifest")
    with np.load(shard, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}
