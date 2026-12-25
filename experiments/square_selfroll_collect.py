"""Collect matched Square KEEP, placebo and four edited continuations for K-53."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from robomimic_can_bar_eval import observation_fingerprint, seeded_bank
from robomimic_can_bc_eval import seeded_scene
from robomimic_can_replay import lock_output, sha256, write_json
from robomimic_measurements import episodes, freeze_arm, start_keys, verify_rollout_contract
from robomimic_square_aa_trace import save_trace
from robomimic_square_tree_exits import load_trained
from robomimic_tasks import camera_keys, proprio_keys
from smolvla_prepare import array_hash, digest, read
from square_selfroll_operator import CLIP, N8, RMS_CAP, bounded_prefix
from square_selfroll_parity import checked_readout
from tree_ablation_square import require_renderer


BRANCHES = ("placebo", "edit0", "edit1", "edit2", "edit3")
CAMERAS, PROPRIO = camera_keys("square"), proprio_keys("square")


NOISE_BRANCHES = ("placebo", "leaf", "flat_profile", "uniform_time", "permuted_leaf")
LEGACY_COLLECTOR_SHA256 = "586d3b8492d6e989ff43a14dfc92959e1a8b03d40c6ec03a2cd87e1fb0eedf76"


def noise_shifts(features, seed, fork, *, candidates=32, diagnostics=None):
    """Choose a shared feasible direction using command bounds alone."""
    import k21_tree

    if candidates < 1:
        raise ValueError("Noise controls require at least one direction")
    base = features["base"][:, :N8, :6].float()
    weights = features["weights"][:, :N8].float()
    rng = np.random.default_rng([seed, fork, 53])
    directions = [rng.normal(size=6)]
    leaf = weights[0, :, weights[0].sum(0).argmax()]
    _, flat_weights = k21_tree.fixed_leaves(torch)
    flat = flat_weights[0, :N8].to(base)
    flat = flat[:, flat.sum(0).argmax()]
    profiles = torch.stack((leaf, flat, torch.ones_like(leaf), leaf[rng.permutation(N8).tolist()]))
    directions.extend(rng.normal(size=(candidates - 1, 6)))
    if candidates > 1:
        # Axis directions also allow movement when some coordinates have no shared headroom.
        directions.extend(np.eye(6))
        directions.extend(-np.eye(6))
    shape = profiles[None, :, :, None] * base.new_tensor(np.asarray(directions))[:, None, None, :]
    shape = shape / shape.square().mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-12)
    absolute = shape.abs()
    room = torch.where(shape > 0, 1 - base, base + 1).clamp(min=0, max=CLIP)
    feasible = torch.where(absolute > 0, room / absolute.clamp_min(1e-12), torch.inf)
    profile_limits = feasible.flatten(2).amin(2)
    bounds, limiting = profile_limits.min(1)
    rms = bounds.clamp(max=RMS_CAP)
    chosen = int(rms.argmax())
    if diagnostics is not None:
        diagnostics.update(direction_index=chosen, shared_rms=float(rms[chosen]),
                           limiting_profile=(NOISE_BRANCHES[1 + int(limiting[chosen])]
                                             if bounds[chosen] < RMS_CAP else "rms_cap"))
    return {name: (shape[chosen, index] * rms[chosen])[None]
            for index, name in enumerate(NOISE_BRANCHES[1:])}


def edit_plan(features, seed, fork, branch):
    base, weights = features["base"], features["weights"][:, :N8]
    valid = torch.ones_like(weights[:, :, 0], dtype=torch.bool)
    shift = torch.zeros_like(base[:, :N8, :6])
    if branch in NOISE_BRANCHES[1:]:
        shift = noise_shifts(features, seed, fork)[branch]
    elif branch != "placebo":
        index = BRANCHES.index(branch) - 1
        rng = np.random.default_rng([seed, fork, index // 2])
        direction = rng.normal(size=6)
        direction *= (1 if index % 2 == 0 else -1) / np.linalg.norm(direction)
        leaf = int(weights[0].sum(dim=0).argmax())
        shift = CLIP * weights[:, :, leaf, None] * base.new_tensor(direction)
    return bounded_prefix(base, shift, valid)[0].cpu().numpy()


def bank_prefix(bank, exclusions, count):
    rows = bank["rows"]
    if len(rows) != 256:
        raise ValueError("K-53 requires a frozen pool of 256 physical starts")
    for key in ("seed", "state_sha256"):
        values = {row[key] for row in rows}
        if len(values) != len(rows) or any(values & {row[key] for row in old["rows"]} for old in exclusions):
            raise ValueError(f"K-53 pool repeats {key} within or across banks")
    return rows[:count]


def state_identity(env, obs):
    physics = np.ascontiguousarray(env.get_state()["states"], dtype="<f8")
    return dict(physics=array_hash(physics), **observation_fingerprint(obs, CAMERAS, PROPRIO))


def check_fork_evidence(actual, expected):
    if actual.keys() != expected.keys() or any(
            actual[key].shape != expected[key].shape or actual[key].dtype != expected[key].dtype
            or array_hash(actual[key]) != array_hash(expected[key]) for key in actual
    ):
        raise ValueError("Common fork produced different K-34 readout features")


@torch.inference_mode()
def rollout(policy, make_env, row, horizon, fork, *, anchor=None, branch=None):
    actions, identity, evidence = [], None, None
    with seeded_scene(make_env, row["seed"]) as (env, obs, initial):
        if initial != row["state_sha256"] or any(
            value != row[key] for key, value in observation_fingerprint(obs, CAMERAS, PROPRIO).items()
        ):
            raise ValueError(f"{row['seed']}: physical or sensor start differs from the frozen bank")
        policy.start_episode()
        if anchor is not None:
            for action in anchor["actions"][:fork]:
                obs, _, done, _ = env.step(action.copy())
                if done or env.is_success()["task"]:
                    raise ValueError(f"{row['seed']}: common prefix ended before the fork")
                actions.append(action.copy())
            policy.step = fork
        for step in range(len(actions), horizon):
            if step == fork:
                identity = state_identity(env, obs)
                if anchor is not None and identity != anchor["fork_identity"]:
                    raise ValueError(f"{row['seed']}: reconstructed prefix differs at the fork")
                plan_chunk = policy.plan_chunk

                def forked_plan(inputs, state):
                    nonlocal evidence
                    command = plan_chunk(inputs, state)
                    features = checked_readout(policy, inputs, state, command)
                    evidence = {name: value[0].cpu().numpy().copy() for name, value in features.items()}
                    evidence.update(state=state.copy())
                    if anchor is None:
                        return command
                    check_fork_evidence(evidence, anchor["evidence"])
                    return edit_plan(features, row["seed"], fork, branch)

                with patch.object(policy, "plan_chunk", forked_plan):
                    action = policy(ob=obs)
            else:
                action = policy(ob=obs)
            actions.append(action.copy())
            obs, _, done, _ = env.step(action)
            success = bool(env.is_success()["task"])
            if success or done:
                break
    return dict(success=success, actions=np.stack(actions), evidence=evidence, fork_identity=identity)


def collect_scene(policy, make_env, row, horizon, fork, path, *, branches=BRANCHES):
    keep = rollout(policy, make_env, row, horizon, fork)
    arrays = {"keep_actions": keep["actions"]}
    result = dict(seed=row["seed"], state_sha256=row["state_sha256"], keep=keep["success"],
                  eligible=keep["evidence"] is not None, branches={})
    if result["eligible"]:
        if branches == NOISE_BRANCHES:
            result["noise_dose"] = {}
            features = {key: torch.as_tensor(keep["evidence"][key])[None] for key in ("base", "weights")}
            # Log the dose computed on the rollout device to match its tie-breaking.
            features = {key: value.to(policy.device) for key, value in features.items()}
            noise_shifts(features, row["seed"], fork, diagnostics=result["noise_dose"])
        arrays.update(keep["evidence"])
        arrays["prefix_actions"] = keep["actions"][:fork]
        result["fork"] = keep["fork_identity"]
        for branch in branches:
            candidate = rollout(policy, make_env, row, horizon, fork, anchor=keep, branch=branch)
            actions = candidate["actions"]
            if branch == "placebo" and (candidate["success"] != keep["success"]
                                       or array_hash(actions) != array_hash(keep["actions"])):
                raise ValueError(f"{row['seed']}: placebo changed the reference rollout")
            arrays[f"{branch}_actions"] = actions
            result["branches"][branch] = dict(success=candidate["success"], steps=len(actions))
            if branches == NOISE_BRANCHES:
                applied = actions[fork:fork + N8, :6] - keep["evidence"]["base"][:len(actions[fork:fork + N8]), :6]
                result["branches"][branch].update(commands_edited=len(applied),
                                                  applied_rms=float(np.sqrt(np.mean(applied ** 2))),
                                                  applied_peak=float(np.max(np.abs(applied))))
    save_trace(path, arrays)
    return dict(result, file=path.name, sha256=sha256(path))


def verify_c01(parity_path, bank_path, entry, renderer):
    parity = read(parity_path)
    audit_path = parity_path.with_name("aa.json")
    rollout_path = parity_path.with_name("rollouts.json")
    audit = read(audit_path)
    aa_bank = read(bank_path)
    plan, rows = episodes(rollout_path)
    reference = audit["rollout_plan"]
    verify_rollout_contract(rollout_path, plan, entry)
    verify_rollout_contract(audit_path, reference, entry)
    if (parity["status"] != "completed" or len(rows) != parity["starts"] or len(rows) != audit["count"]
            or len(rows) != 16 or parity["checked_chunks"] != sum(row["replans"] for row in rows)
            or parity["checked_chunks"] <= 0 or len(set(audit["run_ids"])) != 2
            or parity["aa_sha256"] != sha256(audit_path) or plan["aa_sha256"] != parity["aa_sha256"]
            or audit["bank_sha256"] != sha256(bank_path) or parity["rollout_sha256"] != sha256(rollout_path)
            or renderer is None or require_renderer(aa_bank) != renderer
            or any(p.get("study_renderer") != renderer for p in (plan, reference))
            or any(plan[k] != reference[k] for k in ("gpu", "simulator_versions"))
            or start_keys(rows, True) != start_keys(aa_bank["rows"][:16], True)):
        raise ValueError("K-53 requires the verified C01 and the same rollout checkpoint and renderer")
    return aa_bank, reference


def validate_prefix(report, contract, rows, out, count):
    saved = report["episodes"]
    target = report["target"]
    branches = set(contract.get("branches", BRANCHES))
    if (report["contract"] != contract or report["status"] not in ("incomplete", "completed")
            or target not in (64, 128, 256) or target > count or len(saved) > target
            or (report["status"] == "completed" and len(saved) != target)
            or start_keys(saved, False) != start_keys(rows[:len(saved)], False)):
        raise ValueError("K-53 collection is not a valid prefix of the requested bank")
    for episode in saved:
        filename = f"scene_{episode['seed']}.npz"
        expected = branches if episode["eligible"] else set()
        path = out / filename
        if (episode["file"] != filename or set(episode["branches"]) != expected
                or not path.is_file() or path.is_symlink() or episode["sha256"] != sha256(path)):
            raise ValueError(f"K-53 episode archive is invalid for seed {episode['seed']}")


def collect(args):
    from robomimic.utils import env_utils, obs_utils

    bank = read(args.bank)
    entry = freeze_arm(args.run / "train.json", 24)
    aa_bank, reference = verify_c01(args.parity, args.aa_bank, entry, require_renderer(bank))
    exclusions = [aa_bank, *(read(path) for path in args.exclude_bank)]
    rows = bank_prefix(bank, exclusions, args.count)
    policy, parent, _ = load_trained(SimpleNamespace(run=args.run, device=args.device, profile="v100"))
    if (policy.execute != N8 or policy.temporal_ensemble
            or torch.cuda.get_device_name(policy.device) != reference["gpu"]):
        raise ValueError("K-53 policy execution or GPU model differs from the C01 contract")
    _, horizon, versions = seeded_bank(rows[0]["seed"], 1, parent["env_metadata"])
    if (not 0 < args.fork_step <= horizon - N8 or args.fork_step % N8
            or (horizon, versions, digest(parent["env_metadata"]))
            != (bank["horizon"], bank["simulator_versions"], bank["environment_sha256"])):
        raise ValueError("K-53 requires a full chunk at a registered planning boundary")
    policy.model.exit_depth = 24
    obs_utils.initialize_obs_modality_mapping_from_dict({"rgb": list(CAMERAS), "low_dim": list(PROPRIO)})

    def make_env():
        env = env_utils.create_env_from_metadata(env_meta=parent["env_metadata"], render=False,
                                                render_offscreen=False, use_image_obs=True)
        env.postprocess_visual_obs = False
        return env

    source = Path(__file__)
    sources = {name: sha256(source.with_name(name)) for name in (source.name, "square_selfroll_operator.py",
               "square_selfroll_parity.py", "tree_mechanisms_cache.py", "robomimic_can_bc_eval.py", "k32_operator.py")}
    branches = NOISE_BRANCHES if args.noise_controls else BRANCHES
    protocol = "square_noise_controls_v1" if args.noise_controls else "square_single_chunk_antithetic_v1"
    contract = dict(protocol=protocol, policy=entry, bank_sha256=sha256(args.bank),
                    parity_sha256=sha256(args.parity), excluded_banks=[sha256(path) for path in args.exclude_bank],
                    sources_sha256=sources, fork_step=args.fork_step, branches=list(branches),
                    gpu_uuid=str(torch.cuda.get_device_properties(policy.device).uuid))
    output = args.out / "rescues.json"
    with lock_output(output):
        if output.is_file():
            report = read(output)
            expected = contract
            if not args.noise_controls and report["contract"]["sources_sha256"].get(source.name) == LEGACY_COLLECTOR_SHA256:
                expected = dict(contract, sources_sha256={**sources, source.name: LEGACY_COLLECTOR_SHA256})
            validate_prefix(report, expected, rows, args.out, args.count)
            report["contract"] = contract
            if report["status"] == "completed" and report["target"] == args.count:
                return
        else:
            report = dict(contract=contract, target=args.count, episodes=[])
        episodes = report["episodes"]
        report.pop("eligible", None)
        report.pop("rescued", None)
        report.update(status="incomplete", target=args.count)
        write_json(output, report)
        for row in rows[len(episodes):]:
            path = args.out / f"scene_{row['seed']}.npz"
            episode = collect_scene(policy, make_env, row, horizon, args.fork_step, path, branches=branches)
            episodes.append(episode)
            write_json(output, report)
            print(f"{len(episodes)}/{args.count} seed={row['seed']} KEEP={int(episode['keep'])}", flush=True)
        report.update(status="completed", eligible=sum(row["eligible"] for row in episodes),
                      rescued=sum(not row["keep"] and any(row["branches"].get(arm, {}).get("success", False)
                                                         for arm in branches[1:]) for row in episodes))
        write_json(output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "bank", "aa-bank", "parity", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--exclude-bank", type=Path, action="append", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--count", type=int, choices=(64, 128, 256), default=128)
    parser.add_argument("--noise-controls", action="store_true")
    parser.add_argument("--fork-step", type=int, required=True, help="Number of commands before the edited chunk")
    collect(parser.parse_args())


if __name__ == "__main__":
    main()
