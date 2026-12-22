"""K-28 D03: paired Square simulator pilot with bounded in-chunk pose feedback."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from k28_control import KAPPA_FRAC
from robomimic_actions import simulator_actions
from robomimic_can_bar_eval import observation_fingerprint, seeded_bank
from robomimic_can_bc_eval import rollout, seeded_scene
from robomimic_can_replay import lock_output, sha256, write_json
from robomimic_measurements import freeze_arm, start_keys
from robomimic_square_tree_exits import load_trained
from robomimic_tasks import camera_keys, proprio_keys
from smolvla_prepare import digest, read
from tree_mechanisms_cache import capture
from tree_mechanisms_k35_panel import check_stages
from tree_mechanisms_probes import PoseProbe
from tree_ablation_square import verify_aa


ARMS = ("base", "direct", "nested", "stale", "replan4")
DISTURBANCE_STEP = 35
DISTURBANCE = 0.2


def osc_scale(parent):
    config = parent["env_metadata"]["env_kwargs"]["controller_configs"]["body_parts"]["right"]
    upper = np.asarray(config["output_max"], np.float32)
    if (config["type"] != "OSC_POSE" or config["input_ref_frame"] != "world" or not config["control_delta"]
            or not np.all(np.asarray(config["input_max"]) == 1) or not np.all(np.asarray(config["input_min"]) == -1)
            or upper.shape != (6,) or not np.isfinite(upper).all() or np.any(upper <= 0)
            or not np.array_equal(np.asarray(config["output_min"], np.float32), -upper)):
        raise ValueError("Expected the recorded symmetric, normalized, world-frame Square OSC controller")
    return upper


def pose(observation):
    position = np.array(observation["robot0_eef_pos"], dtype=np.float32, copy=True)
    rotation = Rotation.from_quat(observation["robot0_eef_quat"]).as_matrix().astype(np.float32)
    return position, rotation


def corrected_action(action, reference, measured, scale):
    ref_pos, ref_rot = reference
    pos, rot = measured
    rotation = Rotation.from_matrix(ref_rot @ rot.T).as_rotvec()
    correction = np.concatenate((ref_pos - pos, rotation)) / scale
    bounded = np.clip(correction, -KAPPA_FRAC, KAPPA_FRAC).astype(np.float32)
    result = action.copy()
    result[:6] = simulator_actions(np.r_[action[:6] + bounded, action[6]])[:6]
    return result


class FeedbackPolicy:
    def __init__(self, policy, arm, models, scale, disturbance):
        self.policy, self.arm, self.models = policy, arm, models
        self.scale, self.disturbance = scale, disturbance
        self.policy.execute = 4 if arm == "replan4" else 8

    def start_episode(self):
        self.policy.start_episode()
        self.step = 0
        self.perturbation = 0.0
        self.max_correction = 0.0

    @torch.no_grad()
    def plan(self, inputs, state):
        tensors = capture(self.policy, inputs, state[None])
        p, r = self.current
        tensors.update(position=torch.as_tensor(p[None, None], device=self.policy.device),
                       rotation=torch.as_tensor(r[None, None], device=self.policy.device))
        name = "nested" if self.arm == "stale" else self.arm
        predicted_p, predicted_r = self.models[name](tensors, nested=name == "nested")
        self.ref_positions = np.concatenate((p[None], predicted_p[0].cpu().numpy()))
        self.ref_rotations = np.concatenate((r[None], predicted_r[0].cpu().numpy()))
        self.stale = self.current
        self.plan_step = self.step
        arm = tensors["dense_arm"][0].cpu().numpy()
        grip = np.where(tensors["dense_y"][0, :, 6].cpu().numpy() > 0, 1.0, -1.0).astype(np.float32)
        return simulator_actions(np.column_stack((arm, grip)))

    def __call__(self, ob):
        if self.arm in ("direct", "nested", "stale"):
            self.current = pose(ob)
            with patch.object(self.policy, "plan_chunk", self.plan):
                base = self.policy(ob=ob)
            j = self.step - self.plan_step
            reference = (self.ref_positions[j], self.ref_rotations[j])
            measured = self.stale if self.arm == "stale" else self.current
            action = corrected_action(base, reference, measured, self.scale)
            self.max_correction = max(self.max_correction, float(np.abs(action[:6] - base[:6]).max()))
        else:
            action = self.policy(ob=ob)
        if self.disturbance and self.step == DISTURBANCE_STEP:
            action = action.copy()
            before = float(action[0])
            action[0] = np.clip(before + self.disturbance, -1, 1)
            self.perturbation = float(action[0]) - before
        self.step += 1
        return action


def load_probes(plan_path, run, device):
    root = plan_path.parent
    contract = freeze_arm(run / "train.json", 24)
    inputs = check_stages(root, sha256(plan_path), "D02")
    cache = read(root / "X07" / "cache_manifest.json")
    report = read(root / "D02" / "pose_probe.json")
    if cache["contract"]["source"]["k34"] != contract or report["cache_sha256"] != inputs["X07"]:
        raise ValueError("Pose probes must come from the exact Square rollout checkpoint")
    models = {}
    for name, entry in report["models"].items():
        path = root / "D02" / entry["checkpoint"]
        if sha256(path) != entry["sha256"]:
            raise ValueError("K-28 probe weights changed")
        state = torch.load(path, map_location="cpu", weights_only=True)
        widths = [state[f"heads.{i}.0.weight"].shape[1] - 13 for i in range(3)]
        model = PoseProbe(widths)
        model.load_state_dict(state, strict=True)
        models[name] = model.to(device).eval()
    if set(models) != {"direct", "nested"}:
        raise ValueError("Expected the two matched D02 probes")
    return models, contract, inputs["D02"]


def main():
    from robomimic.utils import env_utils, obs_utils

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "run", "pilot-bank", "aa-bank", "aa-left", "aa-right", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    aa_bank, pilot_bank = read(args.aa_bank), read(args.pilot_bank)
    aa_ids = {row["state_sha256"] for row in aa_bank["rows"]}
    rows = pilot_bank["rows"][:64]
    pilot_ids = {row["state_sha256"] for row in rows}
    if len(pilot_ids) != 64 or aa_ids & pilot_ids:
        raise ValueError("D03 requires a separate frozen bank with 64 distinct pilot starts")
    args.out.mkdir(parents=True, exist_ok=True)
    aa = verify_aa(args.aa_bank, args.aa_left, args.aa_right, args.out / "aa.json")
    models, entry, probe_hash = load_probes(args.plan, args.run, args.device)
    policy, parent, _ = load_trained(SimpleNamespace(run=args.run, device=args.device, profile="v100"))
    plan = aa["rollout_plan"]
    if (plan["checkpoint_sha256"] != entry["weights_sha256"] or plan["train_sha256"] != entry["train_sha256"]
            or plan["gpu"] != torch.cuda.get_device_name(policy.device)):
        raise ValueError("D03 requires A/A for the same policy weights and GPU model")
    _, horizon, versions = seeded_bank(rows[0]["seed"], 1, parent["env_metadata"])
    if any((bank["horizon"], bank["simulator_versions"], bank["environment_sha256"])
           != (horizon, versions, digest(parent["env_metadata"])) for bank in (aa_bank, pilot_bank)):
        raise ValueError("D03 environment differs from the frozen banks")
    policy.model.exit_depth = 24
    scales = osc_scale(parent)
    cameras, proprio = camera_keys("square"), proprio_keys("square")
    obs_utils.initialize_obs_modality_mapping_from_dict(dict(rgb=list(cameras), low_dim=list(proprio)))

    def environment():
        env = env_utils.create_env_from_metadata(env_meta=parent["env_metadata"], render=False,
                                                render_offscreen=False, use_image_obs=True)
        env.postprocess_visual_obs = False
        return env

    contract = dict(arms=list(ARMS), policy=entry, probes_sha256=probe_hash, pilot_bank_sha256=sha256(args.pilot_bank),
                    aa_sha256=sha256(args.out / "aa.json"), gpu_uuid=str(torch.cuda.get_device_properties(policy.device).uuid),
                    disturbance=dict(step=DISTURBANCE_STEP, normalized_x=DISTURBANCE, sign="positive on even seeds"),
                    correction=dict(normalization=scales.tolist(), clip=KAPPA_FRAC, grip="base"))
    output = args.out / "pilot.json"
    with lock_output(output):
        result = read(output) if output.is_file() else dict(status="incomplete", contract=contract, episodes=[])
        if result["contract"] != contract:
            raise ValueError("The pilot configuration changed")
        ordered = [(condition, arm, row) for row in rows for condition in ("normal", "perturbed") for arm in ARMS]
        expected = [(condition, arm, row["seed"]) for condition, arm, row in ordered]
        existing = [(e["condition"], e["arm"], e["seed"]) for e in result["episodes"]]
        if existing != expected[:len(existing)]:
            raise ValueError("The saved pilot is not a prefix of the frozen rollout order")
        for condition, arm, row in ordered[len(existing):]:
            seed = row["seed"]
            sign = 1 if seed % 2 == 0 else -1
            wrapper = FeedbackPolicy(policy, arm, models, scales, sign * DISTURBANCE if condition == "perturbed" else 0)
            with seeded_scene(environment, seed) as (env, obs, state):
                actual = dict(seed=seed, state_sha256=state, **observation_fingerprint(obs, cameras, proprio))
                if start_keys([actual], True) != start_keys([row], True):
                    raise ValueError(f"Different physical state or sensors for seed {seed}")
                outcome = rollout(wrapper, env, obs, horizon, record_termination=True)
            result["episodes"].append(dict(condition=condition, arm=arm, **actual, **outcome,
                                           perturbation=wrapper.perturbation, max_correction=wrapper.max_correction,
                                           replans=len(policy.chunk_ms)))
            write_json(output, result)
        result["status"] = "completed"
        result["sr"] = {
            condition: {arm: float(np.mean([e["success"] for e in result["episodes"]
                                            if (e["arm"], e["condition"]) == (arm, condition)])) for arm in ARMS}
            for condition in ("normal", "perturbed")
        }
        write_json(output, result)


if __name__ == "__main__":
    main()
