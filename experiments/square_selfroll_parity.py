"""Verify Square K-53 readout capture and zero correction on the frozen A/A starts."""
import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from robomimic_actions import simulator_actions
from robomimic_can_bar_eval import seeded_bank
from robomimic_can_replay import lock_output, sha256
from robomimic_measurements import episodes, freeze_arm, start_keys
from robomimic_square_tree import replay
from robomimic_square_tree_exits import load_trained
from smolvla_prepare import digest, read
from square_selfroll_operator import LocalResidual, N8
from tree_ablation_manifest import freeze_json
from tree_ablation_square import require_renderer, verify_aa
from tree_mechanisms_cache import capture


def checked_readout(policy, inputs, state, commands, *, all_levels=False):
    captured = capture(policy, inputs, state[None])
    arm = captured["dense_arm"]
    grip = captured["dense_y"][..., 6:].gt(0)
    packed = torch.cat((arm, torch.where(grip, 1., -1.)), dim=-1)
    observed = simulator_actions(packed[0].cpu().numpy())
    if observed.shape != commands.shape or observed.dtype != commands.dtype or observed.tobytes() != commands.tobytes():
        raise ValueError("K-53 captured readout differs from the executed K-34 plan")
    result = dict(base=torch.as_tensor(commands, device=arm.device)[None], latent=captured["dense_y"][..., :6],
                  hidden=captured["leaf_hidden"], weights=captured["w24"], intervals=captured["iv24"])
    if all_levels:
        result.update({f"w{depth}": captured[f"w{depth}"] for depth in (8, 16, 24)})
    return result


class ParityPlans:
    def __init__(self, policy):
        self.policy = policy
        self.original_plan = policy.plan_chunk
        self.reset = policy.start_episode
        self.operator = None
        self.policy.record_mechanism_plans = True
        self.policy.start_episode = self.start
        self.policy.plan_chunk = self.plan

    def start(self):
        self.reset()
        self.policy.first_plan_sha256 = None

    @torch.inference_mode()
    def plan(self, inputs, state):
        commands = self.original_plan(inputs, state)
        evidence = checked_readout(self.policy, inputs, state, commands)
        evidence.pop("intervals")
        hidden = evidence["hidden"]
        if self.operator is None:
            # The deterministic nonzero test projection makes the gate-one comparison meaningful.
            with torch.random.fork_rng(devices=[]):
                self.operator = LocalResidual(hidden.shape[-1]).to(hidden.device)
            self.operator.projection.weight[:, 0] = .02
        valid = torch.ones((1, N8), dtype=torch.bool, device=hidden.device)
        gate = hidden.new_ones((1, 1, hidden.shape[1]))
        reference = self.operator(**evidence, valid=valid)
        one = self.operator(**evidence, valid=valid, gates=gate)
        zero = self.operator(**evidence, valid=valid, gates=torch.zeros_like(gate))
        if (zero[0].cpu().numpy().tobytes() != commands.tobytes()
                or reference.cpu().numpy().tobytes() != one.cpu().numpy().tobytes()):
            raise ValueError("K-53 zero or gate-one parity failed")
        result = zero[0].cpu().numpy()
        if self.policy.first_plan_sha256 is None:
            self.policy.first_plan_sha256 = hashlib.sha256(result.tobytes()).hexdigest()
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "bank", "aa-left", "aa-right", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    output = args.out / "parity.json"
    with lock_output(output):
        bank = read(args.bank)
        renderer = require_renderer(bank)
        aa_path = args.out / "aa.json"
        audit = verify_aa(args.bank, args.aa_left, args.aa_right, aa_path)
        plan = audit["rollout_plan"]
        manifest_path = args.run / "train.json"
        entry = freeze_arm(manifest_path, 24)
        if (entry["weights_sha256"], entry["train_sha256"]) != (plan["checkpoint_sha256"], plan["train_sha256"]):
            raise ValueError("K-53 parity needs the checkpoint in the Square A/A reports")
        policy, parent, _ = load_trained(SimpleNamespace(run=args.run, device=args.device, profile="v100"))
        rows = bank["rows"][:audit["count"]]
        _, horizon, versions = seeded_bank(rows[0]["seed"], 1, parent["env_metadata"])
        if (horizon, versions, digest(parent["env_metadata"]), torch.cuda.get_device_name(policy.device)) != (
                bank["horizon"], bank["simulator_versions"], bank["environment_sha256"], plan["gpu"]):
            raise ValueError("K-53 parity needs the frozen Square simulator and A/A GPU model")
        policy.model.exit_depth = 24
        parity = ParityPlans(policy)
        runner_sha = sha256(Path(__file__))
        operator_sha = sha256(Path(__file__).with_name("square_selfroll_operator.py"))
        metadata = policy.rollout_metadata
        policy.rollout_metadata = lambda: dict(metadata(), selfroll_parity_sha256=runner_sha,
                                               selfroll_operator_sha256=operator_sha,
                                               study_renderer=renderer, aa_sha256=sha256(aa_path))
        report = args.out / "rollouts.json"
        replay(parity.policy, parent, dict(manifest=manifest_path, weights_sha256=entry["weights_sha256"]),
               (rows, horizon, versions, None), report)
        _, actual = episodes(report)
        _, original = episodes(args.aa_left)
        fields = ("success", "first_success_step", "replans", "termination", "first_plan_sha256")
        if (start_keys(actual, True) != start_keys(original, True)
                or any(a[key] != b[key] for a, b in zip(actual, original, strict=True) for key in fields)):
            raise ValueError("K-53 no-op rollout did not reproduce the paired Square A/A")
        freeze_json(output, dict(status="completed", starts=len(actual),
                                 checked_chunks=sum(row["replans"] for row in actual),
                                 aa_sha256=sha256(aa_path), rollout_sha256=sha256(report)))


if __name__ == "__main__":
    main()
