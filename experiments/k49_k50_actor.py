#!/usr/bin/env python3
"""Штатный актор T32 и команды на фиксированном наблюдении для K-49 и K-50."""

import numpy as np
import torch

import k31_readout as readout
import k32_dist as dist
import k32_operator as op
from k32_policy import Arm
from k32_ppo import tensor_hash
import k36_harness as kh
import k37_confirm as kcf
from k48_train import code_shas as base_code, save_torch, source_ids


TASK, SEED = 8, 0


class ObservationArm(Arm):
    """Запоминает признаки дерева и вход выходного слоя исходного актора."""

    def __init__(self, base, *, stochastic=False, space=0):
        super().__init__(base.torch, base.mod, base.dec, base.M, kind="T", seed=base.seed,
                         actor=base.actor, stochastic=stochastic, space=space)

    def forward(self, batch, po, state8):
        self.features, state, self.ref = super().forward(batch, po, state8)
        return self.features, state, self.ref

    def decide(self, batch, po, state8, elapsed):
        def capture(_layer, inputs, output):
            self.hidden = inputs[0][0].detach()
            self.raw = output[0].detach()

        hook = self.actor.out.register_forward_hook(capture)
        try:
            return super().decide(batch, po, state8, elapsed)
        finally:
            hook.remove()

    @torch.no_grad()
    def command(self, route, eta, grip):
        rc = dict(Z0=self.ref["Z"][0].float().cpu(),
                  arm=self.ref["arm"][0, :op.N8].float().cpu(), half=self.half, mid=self.mid)
        path = op.path_info(self.features)

        def edited(level, vector):
            result = self.E["edited"](self.dec, self.features, self.ref,
                                      [readout.LEVELS[level]], [path["path"][level]], vector[None])
            return result["Zhat"][0].float().cpu()

        arm, _ = op.command(torch, "T", route, eta, rc, path, edited)
        command = np.column_stack((arm.numpy(), grip)).astype(np.float32)
        if (not np.isfinite(command).all() or (command[:, :6] < self.L - 1e-4).any()
                or (command[:, :6] > self.U + 1e-4).any()):
            raise SystemExit("команда поправки выходит за контракт T32")
        return command


def code_shas():
    from pathlib import Path

    files = ("k49_k50_actor.py", "k32_dist.py", "k32_model.py", "k32_ppo.py",
             "k36_harness.py", "k40b_eval_base.py")
    return base_code() | {f: kcf.sha256(Path(__file__).with_name(f)) for f in files}


def freeze_checkpoint(path, method, source, actor, width, report):
    state = actor.state_dict()
    save_torch(path, dict(method=method, source=source, hidden_width=width, actor=state,
                          actor_hash=tensor_hash(state), report=report))


def load_checkpoint(path, method, prep, base=None):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["method"] != method or saved["source"] != source_ids(prep)
            or tensor_hash(saved["actor"]) != saved["actor_hash"]):
        raise SystemExit(f"{path}: чекпойнт актора отличается от плана или T32_s0")
    if base is not None and saved["hidden_width"] != base.H:
        raise SystemExit(f"{path}: размер входа актора отличается от T32_s0")
    actor = kh.load_actor(torch, prep, "T", SEED, saved["hidden_width"])[0]
    original = actor.state_dict()
    if (saved["actor"].keys() != original.keys()
            or any(not v.isfinite().all() for v in saved["actor"].values())
            or any(not torch.equal(v, saved["actor"][k]) for k, v in original.items()
                   if k not in {"out.weight", "out.bias"})
            or method == "K50" and any(not torch.equal(original[k][0], saved["actor"][k][0])
                                       for k in ("out.weight", "out.bias"))):
        raise SystemExit(f"{path}: изменены замороженные параметры актора")
    actor.load_state_dict(saved["actor"])
    return saved, actor.eval().requires_grad_(False)


def changed_command(arm, actor, keep, rec, fixed_route=False):
    with torch.no_grad(), torch.autocast("cpu", enabled=False):
        raw = actor.out(arm.hidden)
        logits = raw[:, 0].numpy()
        mu = dist.mu_of(torch, raw[:, 1:]).numpy()
    r0, eta0 = dist.deterministic(rec["logits"], rec["mu"])
    route, eta = dist.deterministic(logits, mu)
    if fixed_route and (route != r0 or logits.tobytes() != rec["logits"].tobytes()):
        raise SystemExit("K-50 изменил логиты или детерминированный уровень")
    unchanged = route == r0 and np.array_equal(eta, eta0)
    return (keep if unchanged else arm.command(route, eta, keep[:, 6])), route, eta
