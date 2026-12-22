"""K-28 D03: paired Square simulator pilot with bounded in-chunk pose feedback."""
import argparse
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from k28_control import KAPPA_FRAC
from k28_square_feedback_fit import learned_action, load_shared
from robomimic_actions import simulator_actions
from robomimic_can_bar_eval import observation_fingerprint, seeded_bank
from robomimic_can_bc_eval import rollout, seeded_scene
from robomimic_can_replay import lock_output, sha256, write_json
from robomimic_measurements import freeze_arm, start_keys
from robomimic_square_tree_exits import load_trained
from robomimic_tasks import camera_keys, proprio_keys
from smolvla_prepare import array_hash, digest, read
from tree_mechanisms_cache import capture
from tree_mechanisms_k35_panel import check_stages
from tree_mechanisms_probes import PoseProbe
from tree_ablation_square import require_renderer, verify_aa


ARMS = ("base", "direct", "nested", "stale", "replan4")
DISTURBANCE_STEP = 35
DISTURBANCE = 0.2
RECOVERY_STEPS = (1, 4, 8)


def osc_scale(parent):
    config = parent["env_metadata"]["env_kwargs"]["controller_configs"]["body_parts"]["right"]
    upper = np.asarray(config["output_max"], np.float32)
    # robosuite 1.5 uses input_type. Some historical metadata retains control_delta.
    delta = (config.get("input_type") == "delta" if "input_type" in config
             else config.get("control_delta") is True)
    if (not delta or config.get("control_delta", True) is not True
            or config["type"] != "OSC_POSE" or config["input_ref_frame"] != "world"
            or not np.all(np.asarray(config["input_max"]) == 1) or not np.all(np.asarray(config["input_min"]) == -1)
            or upper.shape != (6,) or not np.isfinite(upper).all() or np.any(upper <= 0)
            or not np.array_equal(np.asarray(config["output_min"], np.float32), -upper)):
        raise ValueError("Expected the recorded symmetric, normalized, world-frame Square OSC controller")
    return upper


def check_runtime_osc(env, scale):
    osc = env.base_env.robots[0].part_controllers["right"]
    if (osc.name != "OSC_POSE" or osc.control_dim != 6
            or osc.input_type != "delta" or osc.input_ref_frame != "world"
            or not np.all(np.asarray(osc.input_max) == 1) or not np.all(np.asarray(osc.input_min) == -1)
            or not np.array_equal(np.asarray(osc.output_max, np.float32), scale)
            or not np.array_equal(np.asarray(osc.output_min, np.float32), -scale)):
        raise ValueError("The live Square OSC action convention differs from the recorded configuration")


def pilot_rows(aa, pilot):
    rows = pilot["rows"][:64]
    for field in ("seed", "state_sha256"):
        values = {r[field] for r in rows}
        if len(values) != 64 or values.intersection(r[field] for r in aa["rows"]):
            raise ValueError(f"Pilot requires 64 distinct starts separate from the A/A bank by {field}")
    return rows


def paired_results(episodes, seeds):
    # The bootstrap unit is the physical start, with all arms and conditions kept together.
    by_key = {(e["condition"], e["arm"], e["seed"]): e for e in episodes}
    if len(by_key) != len(episodes) or len(by_key) != 2 * len(ARMS) * len(seeds):
        raise ValueError("Missing or duplicate D03 results")
    idx = np.random.default_rng(28).integers(len(seeds), size=(10000, len(seeds)))
    pairs = {}
    for condition in ("normal", "perturbed"):
        y = {arm: np.array([int(by_key[condition, arm, seed]["success"]) for seed in seeds])
             for arm in ARMS}
        pairs[condition] = {}
        for control in ARMS:
            if control == "nested":
                continue
            diff = y["nested"] - y[control]
            pairs[condition][f"nested_minus_{control}"] = dict(
                wins=int((diff > 0).sum()), losses=int((diff < 0).sum()),
                delta_pp=float(100 * diff.mean()),
                ci95_pp=np.percentile(100 * diff[idx].mean(1), [2.5, 97.5]).tolist())
    return pairs


def sr_interaction(episodes, seeds):
    """Positive when the Nested advantage over Direct increases under the impulse."""
    targets = {(e["condition"], e["arm"], e["seed"]): int(e["success"]) for e in episodes}
    if not seeds or len(targets) != len(episodes) or len(set(seeds)) != len(seeds):
        raise ValueError("Invalid D03 pairs for the interaction")
    effect = {}
    for name in ("nested", "direct"):
        effect[name] = np.asarray([targets["perturbed", name, seed] - targets["normal", name, seed]
                                   for seed in seeds])
    diff = effect["nested"] - effect["direct"]
    idx = np.random.default_rng(28).integers(len(seeds), size=(10000, len(seeds)))
    return dict(contrast="(nested perturbed - normal) - (direct perturbed - normal)",
                starts=len(seeds), delta_pp=float(100 * diff.mean()),
                ci95_pp=np.percentile(100 * diff[idx].mean(1), [2.5, 97.5]).tolist(),
                change_pp={k: float(100 * a.mean()) for k, a in effect.items()})


def paired_recovery(normal, perturbed):
    """Offset 0 is pre-pulse. Offset 1 is immediately after the disturbed command."""
    def indexed(rows):
        idx = {row["offset"]: row for row in rows}
        if len(idx) != len(rows) or any(i < 0 or i > max(RECOVERY_STEPS) for i in idx):
            raise ValueError("Invalid D03 recovery offsets")
        return idx

    baseline, changed = indexed(normal), indexed(perturbed)
    observed = sorted((baseline.keys() & changed.keys()) - {0})
    compared, losses, differences, at_risk = [], [], [], []
    for i in observed:
        control, row = baseline[i], changed[i]
        if i in RECOVERY_STEPS:
            distance = np.linalg.norm(np.subtract(row["position"], control["position"], dtype=np.float64))
            rotation = Rotation.from_matrix(row["rotation"]) * Rotation.from_matrix(control["rotation"]).inv()
            compared.append(dict(offset=i, position_mm=float(1000 * distance),
                                 orientation_deg=float(np.rad2deg(rotation.magnitude()))))
        if control["grasp"] and not row["grasp"]:
            differences.append(i)
        # Only a held -> released transition while the normal branch retains the object counts.
        if (i - 1 in baseline and i - 1 in changed and baseline[i - 1]["grasp"]
                and changed[i - 1]["grasp"] and control["grasp"]):
            at_risk.append(i)
            if not row["grasp"]:
                losses.append(i)
    return dict(trajectory=compared, grasp_loss_offsets=losses, normal_only_grasp_offsets=differences,
                at_risk_offsets=at_risk, observed_offsets=observed)


def recovery_summary(episodes):
    result = {}
    for arm in ARMS:
        rows = [e for e in episodes if e["arm"] == arm and e["condition"] == "perturbed"]
        exposed = [e for e in rows if e["reached_disturbance"] and e["perturbation"] != 0]
        rec = [e["paired_recovery"] for e in exposed]
        result[arm] = dict(total=len(rows), reached=sum(e["reached_disturbance"] for e in rows),
                           nonzero=len(exposed), full_amplitude=sum(abs(abs(e["perturbation"]) - DISTURBANCE)
                                                                   <= 1e-6 for e in exposed),
                           observed_pairs={str(i): sum(i in r["observed_offsets"] for r in rec)
                                           for i in RECOVERY_STEPS},
                           episodes_at_risk=sum(bool(r["at_risk_offsets"]) for r in rec),
                           episodes_with_loss=sum(bool(r["grasp_loss_offsets"]) for r in rec))
    return result


def pose(observation):
    position = np.array(observation["robot0_eef_pos"], dtype=np.float32, copy=True)
    rotation = Rotation.from_quat(observation["robot0_eef_quat"]).as_matrix().astype(np.float32)
    return position, rotation


def corrected_action(action, reference, measured, scale, *, with_limits=False):
    ref_pos, ref_rot = reference
    pos, rot = measured
    rotation = Rotation.from_matrix(ref_rot @ rot.T).as_rotvec()
    correction = np.concatenate((ref_pos - pos, rotation)) / scale
    bounded = np.clip(correction, -KAPPA_FRAC, KAPPA_FRAC).astype(np.float32)
    result = action.copy()
    result[:6] = simulator_actions(np.r_[action[:6] + bounded, action[6]])[:6]
    if with_limits:
        return result, int(np.count_nonzero(np.abs(correction) >= KAPPA_FRAC))
    return result


class FeedbackPolicy:
    def __init__(self, policy, arm, models, scale, disturbance, shared=None):
        self.shared = shared
        self.policy, self.arm, self.models = policy, arm, models
        self.scale, self.disturbance = scale, disturbance
        self.policy.execute = 4 if arm == "replan4" else 8

    def start_episode(self):
        self.policy.start_episode()
        self.step = 0
        self.perturbation = 0.0
        self.max_correction = 0.0
        self.prefix = []
        self.first_plan_hash = None
        self.pose_before = None
        self.correction_channels = self.limited_channels = 0
        self.correction_ns = []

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
        feedback = self.arm in ("direct", "nested", "stale")
        if feedback:
            self.current = pose(ob)
        planner = self.plan if feedback else self.policy.plan_chunk

        def record(inputs, state):
            commands = planner(inputs, state)
            if self.step == 0:
                self.first_plan_hash = array_hash(commands)
            return commands

        with patch.object(self.policy, "plan_chunk", record):
            base = self.policy(ob=ob)
        action = base
        if feedback:
            j = self.step - self.plan_step
            if not 0 <= j < 8:
                raise ValueError("Feedback used outside the current execution prefix")
            if j:
                reference = (self.ref_positions[j], self.ref_rotations[j])
                measured = self.stale if self.arm == "stale" else self.current
                started = perf_counter_ns()
                if self.shared is None:
                    action, limited = corrected_action(base, reference, measured, self.scale, with_limits=True)
                else:
                    action, limited = learned_action(self.shared, base, reference, measured, self.stale, j, self.scale)
                self.correction_ns.append(perf_counter_ns() - started)
                self.limited_channels += limited
                self.correction_channels += 6
                self.max_correction = max(self.max_correction, float(np.abs(action[:6] - base[:6]).max()))
        if self.step <= DISTURBANCE_STEP:
            self.prefix.append(action.copy())
        if self.step == DISTURBANCE_STEP:
            self.pose_before = array_hash(np.concatenate([ob[k].ravel() for k in proprio_keys("square")]))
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
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "run", "pilot-bank", "aa-bank", "aa-left", "aa-right", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--shared-feedback", type=Path,
                        help="Use a verified shared D03-B feedback_fit.json. Omit for proportional D03-A.")
    args = parser.parse_args()
    aa_bank, pilot_bank = read(args.aa_bank), read(args.pilot_bank)
    if require_renderer(aa_bank) != require_renderer(pilot_bank):
        raise ValueError("D03 pilot and A/A must use the same renderer")
    if pilot_bank.get("pilot_against_sha256") != sha256(args.aa_bank):
        raise ValueError("D03 requires the pilot bank frozen against this confirmation bank")
    rows = pilot_rows(aa_bank, pilot_bank)
    from robomimic.utils import env_utils, obs_utils
    from robomimic_square_routing_phases import square_entities
    args.out.mkdir(parents=True, exist_ok=True)
    aa = verify_aa(args.aa_bank, args.aa_left, args.aa_right, args.out / "aa.json")
    models, entry, probe_hash = load_probes(args.plan, args.run, args.device)
    policy, parent, _ = load_trained(SimpleNamespace(run=args.run, device=args.device, profile="v100"))
    plan = aa["rollout_plan"]
    if (plan["simulator_versions"] != aa_bank["simulator_versions"]
            or plan["checkpoint_sha256"] != entry["weights_sha256"] or plan["train_sha256"] != entry["train_sha256"]
            or plan["gpu"] != torch.cuda.get_device_name(policy.device)):
        raise ValueError("D03 requires A/A for the same policy weights and GPU model")
    _, horizon, versions = seeded_bank(rows[0]["seed"], 1, parent["env_metadata"])
    if any((bank["horizon"], bank["simulator_versions"], bank["environment_sha256"])
           != (horizon, versions, digest(parent["env_metadata"])) for bank in (aa_bank, pilot_bank)):
        raise ValueError("D03 environment differs from the frozen banks")
    policy.model.exit_depth = 24
    scales = osc_scale(parent)
    shared = None
    if args.shared_feedback:
        shared = load_shared(args.shared_feedback, args.plan, entry, probe_hash, scales)
    cameras, proprio = camera_keys("square"), proprio_keys("square")
    obs_utils.initialize_obs_modality_mapping_from_dict(dict(rgb=list(cameras), low_dim=list(proprio)))

    def environment():
        env = env_utils.create_env_from_metadata(env_meta=parent["env_metadata"], render=False,
                                                render_offscreen=False, use_image_obs=True)
        env.postprocess_visual_obs = False
        return env

    contract = dict(arms=list(ARMS), policy=entry, probes_sha256=probe_hash, pilot_bank_sha256=sha256(args.pilot_bank),
                    aa_sha256=sha256(args.out / "aa.json"), gpu_uuid=str(torch.cuda.get_device_properties(policy.device).uuid),
                    renderer=pilot_bank.get("renderer"),
                    runner_sha256=sha256(Path(__file__)),
                    disturbance=dict(zero_based_step=DISTURBANCE_STEP, action_number=DISTURBANCE_STEP + 1,
                                     normalized_x=DISTURBANCE, sign="positive on even seeds"),
                    recovery_offsets=list(RECOVERY_STEPS),
                    correction=dict(kind="bounded_proportional" if shared is None else "learned_shared_cpu",
                                    fit_sha256=sha256(args.shared_feedback) if shared is not None else None,
                                    normalization=scales.tolist(), clip=KAPPA_FRAC, grip="base",
                                    time_scope="correction only, excluding pose extraction and planning"))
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
        starts = {row["seed"]: row for row in rows}
        evidence, normal_recovery = {}, {}

        def register(episode):
            seed, arm = episode["seed"], episode["arm"]
            if start_keys([episode], True) != start_keys([starts[seed]], True):
                raise ValueError("D03 episode has different start fingerprints")
            if not episode["first_plan_sha256"]:
                raise ValueError("D03 first plan missing")
            if episode["condition"] == "normal" and arm == "base":
                evidence[seed] = episode["first_plan_sha256"]
            if episode["first_plan_sha256"] != evidence[seed]:
                raise ValueError(f"Uncorrected first plan differs on seed {seed}, arm {arm}")
            marker = (episode["prefix_sha256"], episode["pre_perturbation_proprio_sha256"],
                      episode["pre_perturbation_state_sha256"])
            if episode["condition"] == "normal":
                evidence[seed, arm] = marker
                normal_recovery[seed, arm] = episode["recovery"]
            elif marker != evidence[seed, arm]:
                raise ValueError(f"Normal and perturbed prefixes differ on seed {seed}, arm {arm}")
            elif episode["paired_recovery"] != paired_recovery(normal_recovery[seed, arm], episode["recovery"]):
                raise ValueError(f"Saved D03 recovery comparison changed on seed {seed}, arm {arm}")

        for episode in result["episodes"]:
            register(episode)
        for condition, arm, row in ordered[len(existing):]:
            seed = row["seed"]
            sign = 1 if seed % 2 == 0 else -1
            wrapper = FeedbackPolicy(policy, arm, models, scales,
                                     sign * DISTURBANCE if condition == "perturbed" else 0, shared=shared)
            with seeded_scene(environment, seed) as (env, obs, state):
                check_runtime_osc(env, scales)
                actual = dict(seed=seed, state_sha256=state, **observation_fingerprint(obs, cameras, proprio))
                if start_keys([actual], True) != start_keys([row], True):
                    raise ValueError(f"Different physical state or sensors for seed {seed}")
                # rollout's callback counts executed commands from one. The policy clock starts at zero.
                before, recovery = {}, []
                task, nut, gripper = square_entities(env)
                step_env = env.step

                def record_state(action):
                    result = step_env(action)
                    completed = wrapper.step
                    if completed == DISTURBANCE_STEP:
                        before["state"] = array_hash(env.base_env.sim.get_state().flatten())
                    offset = completed - DISTURBANCE_STEP
                    if 0 <= offset <= max(RECOVERY_STEPS):
                        pos, rot = pose(result[0])
                        held = task._check_grasp(gripper=gripper, object_geoms=nut.contact_geoms)
                        recovery.append(dict(offset=offset, position=pos.tolist(), rotation=rot.tolist(), grasp=bool(held)))
                    return result

                with patch.object(env, "step", record_state):
                    outcome = rollout(wrapper, env, obs, horizon, record_termination=True)
            episode = dict(condition=condition, arm=arm, **actual, **outcome,
                           first_plan_sha256=wrapper.first_plan_hash,
                           prefix_sha256=array_hash(np.stack(wrapper.prefix)),
                           pre_perturbation_proprio_sha256=wrapper.pose_before,
                           pre_perturbation_state_sha256=before.get("state"),
                           reached_disturbance=wrapper.step > DISTURBANCE_STEP,
                           requested_perturbation=wrapper.disturbance, perturbation=wrapper.perturbation,
                           limited_channels=wrapper.limited_channels, correction_channels=wrapper.correction_channels,
                           correction_ms=((np.percentile(wrapper.correction_ns, [50, 95]) / 1e6).tolist()
                                          if wrapper.correction_ns else None),
                           correction_call_ns=wrapper.correction_ns, chunk_ms=list(policy.chunk_ms),
                           recovery=recovery,
                           max_correction=wrapper.max_correction, replans=len(policy.chunk_ms))
            if condition == "perturbed":
                episode["paired_recovery"] = paired_recovery(normal_recovery[seed, arm], recovery)
            register(episode)
            result["episodes"].append(episode)
            write_json(output, result)
        result["status"] = "completed"
        result["paired"] = paired_results(result["episodes"], list(starts))
        result["exposure"] = recovery_summary(result["episodes"])
        result["sr_interaction"] = sr_interaction(result["episodes"], list(starts))
        result["sr"] = {
            condition: {arm: float(np.mean([e["success"] for e in result["episodes"]
                                            if (e["arm"], e["condition"]) == (arm, condition)])) for arm in ARMS}
            for condition in ("normal", "perturbed")
        }
        write_json(output, result)


if __name__ == "__main__":
    main()
