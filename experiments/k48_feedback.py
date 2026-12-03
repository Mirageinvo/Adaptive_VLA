#!/usr/bin/env python3
"""K-48: дополнительная поправка к T32 с историей исполнения."""

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn

import k31_collect as col
import k32_operator as op
from k32_policy import Arm


N8 = col.N8
COMMAND_DIM = N8 * 7
RESPONSE_DIM = 7
HISTORY_DIM = COMMAND_DIM + RESPONSE_DIM + 1
VARIANTS = ("T_cmd", "T_response", "P_cmd", "P_response")
CONTEXT = ("features", "keep", "latent", "parent", "static", "time", "weights", "gates")


def history(actions, previous, current):
    """Исполненные команды и реакция между границами одного чанка."""
    if previous is None:
        if actions is not None:
            raise ValueError("команды истории без начальной позы")
        return np.zeros(HISTORY_DIM, np.float32)
    if (actions.shape != (N8, 7) or previous.shape != (9,) or current.shape != (9,)
            or not all(np.isfinite(x).all() for x in (actions, previous, current))):
        raise ValueError("повреждена история чанка")
    previous, current = (v.astype(np.float64, copy=False) for v in (previous, current))
    # LIBERO хранит xyzw. Разность ориентаций выражена в мировой системе.
    before, after = Rotation.from_quat(np.stack((previous[5:9], current[5:9])))
    xyz = current[2:5] - previous[2:5]
    rot = (after * before.inv()).as_rotvec()
    fingers = current[:2] - previous[:2]
    return np.concatenate((actions.ravel(), xyz, rot, [fingers[0] - fingers[1], 1])).astype(np.float32)


def trajectory_history(arrays, prefix_state=None):
    states, actions, elapsed = (arrays[k] for k in ("state", "actions", "elapsed"))
    if (states.shape != (len(elapsed), 9) or not np.isfinite(states).all()
            or not len(elapsed) or np.any(np.diff(elapsed) != N8)
            or elapsed[0] % N8 or bool(elapsed[0]) != (prefix_state is not None)):
        raise ValueError("история не соответствует границам чанков")
    result = []
    for i, t in enumerate(elapsed):
        previous = states[i - 1] if i else prefix_state
        past = actions[t - N8:t] if t else None
        result.append(history(past, previous, states[i]))
    return np.stack(result)


class ContextArm(Arm):
    """Сохраняет вход readout и состояние дерева после штатной поправки."""

    def __init__(self, base):
        super().__init__(base.torch, base.mod, base.dec, base.M, kind="T",
                         seed=base.seed, actor=base.actor)
        edit = self.E["edited"]

        def capture_edit(*args):
            self.edited = edit(*args)
            return self.edited

        self.E["edited"] = capture_edit

    def forward(self, batch, po, state8):
        F, s, ref = super().forward(batch, po, state8)
        self.F, self.state, self.ref, self.edited = F, s, ref, ref
        return F, s, ref

    @torch.no_grad()
    def context(self, keep, rec):
        F, ref = self.F, self.ref
        parent = rec["path"][1]
        child = slice(2 * parent, 2 * parent + 2)
        dev = F["x1"].device
        half, mid = self.half.to(dev), self.mid.to(dev)
        latent = ref["Z"][0, :N8] / half + torch.as_tensor(rec["Du"], device=dev)
        hidden = F["x1"][0, parent].float()
        keep = torch.as_tensor(keep, device=dev)
        features = torch.cat((hidden, self.state[0].float(),
                              hidden.new_tensor([rec["elapsed"] / col.ENV["max_steps"]]),
                              ((keep[:, :6] - mid) / half).flatten()))
        rd, cm = self.dec.readout, self.dec.cond
        parent_hidden = rd.ln(hidden)
        static = rd.ln(F["x2"][0, child].float()) + cm.A_h(parent_hidden)[None]
        local, global_ = self.E["R"]["time_feats"](F["iv2"][:, child])
        time = torch.cat((local[0, :, :N8], global_[None, :N8].expand(2, -1, -1)), dim=-1)
        return dict(features=features, keep=keep, latent=latent,
                    parent=self.edited["z1"][0, parent, :N8] / half,
                    static=static, time=time,
                    weights=F["W2"][0, :N8, child].float(),
                    gates=ref["g2"][0, child])


class Head(nn.Module):
    def __init__(self, features):
        super().__init__()
        dim = features + HISTORY_DIM
        self.register_buffer("mean", torch.zeros(dim - 1))
        self.register_buffer("std", torch.ones(dim - 1))
        self.net = nn.Sequential(nn.Linear(dim, 64), nn.GELU(),
                                 nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 6))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features, past, response):
        x = (torch.cat((features, past[:, :-1]), dim=-1) - self.mean) / self.std
        n = features.shape[-1]
        valid = past[:, -1:]
        command = x[:, n:n + COMMAND_DIM] * valid
        measured = x[:, n + COMMAND_DIM:]
        measured = measured * valid if response else torch.zeros_like(measured)
        return op.ALPHA * torch.tanh(self.net(torch.cat((x[:, :n], command, measured, valid), dim=-1)))


def compose(dec, context, correction, operator, half, lower, upper):
    """T/P на базе текущей команды T32. P использует профиль тех же листьев."""
    w = context["weights"]
    profile = w.sum(dim=-1)
    scale = profile.square().mean(dim=-1).sqrt().clamp_min(op.C_FLOOR)
    node = correction / scale[:, None]
    latent_delta = profile[..., None] * node[:, None]
    if operator == "T":
        parent = context["parent"]
        static, time = context["static"], context["time"]
        # У обоих вычислений один и тот же замороженный readout. Разность
        # сохраняет вклад исходной поправки актора, в том числе у листа.
        pair = torch.stack((parent + node[:, None], parent))
        act = dec.cond.A_a(torch.tanh(pair))[:, :, None]
        leaf = static[None, :, :, None] + act
        inputs = torch.cat((leaf, time[None].expand(2, -1, -1, -1, -1)), dim=-1)
        y = dec.readout.mlp(inputs)[..., :6]
        child_delta = (y[0] - y[1]) * context["gates"][:, :, None, None] / half
        latent_delta = latent_delta + (child_delta * w.transpose(1, 2)[..., None]).sum(dim=1)
    elif operator != "P":
        raise ValueError(f"неизвестный оператор {operator}")
    latent = context["latent"]
    shift = torch.tanh(latent + latent_delta) - torch.tanh(latent)
    shift = shift.clamp(-op.CLIP, op.CLIP)
    limit = (op.RMS_CAP / shift.square().mean(dim=(1, 2)).clamp_min(1e-12).sqrt()).clamp(max=1)
    keep = context["keep"]
    arm = (keep[..., :6] + half * shift * limit[:, None, None]).clamp(lower, upper)
    return torch.cat((arm, keep[..., 6:]), dim=-1)


def bounds(arm):
    dev = arm.dev
    return (arm.half.to(dev), torch.as_tensor(arm.L, dtype=torch.float32, device=dev),
            torch.as_tensor(arm.U, dtype=torch.float32, device=dev))


class HistoryIO:
    """Связывает реальные наблюдения и команды штатного run_episode."""

    def __init__(self, io):
        self.io = io

    def __getattr__(self, key):
        return getattr(self.io, key)

    def reset_history(self):
        self.previous = self.actions = None

    def prep(self, obs, desc, task):
        self.current = np.array(obs["state"][0], copy=True)
        self.past = history(self.actions, self.previous, self.current)
        return self.io.prep(obs, desc, task)

    def scale(self, commands):
        self.scaled = self.io.scale(commands)
        return self.scaled

    def executed(self, k):
        self.previous = self.current
        self.actions = self.scaled[0, :k].copy()


class FeedbackArm:
    def __init__(self, base, io, head, variant, probe=False):
        self.base, self.io, self.head, self.variant = base, io, head, variant
        self.bounds = bounds(base)
        self.probe = probe

    def begin(self, task, init):
        self.base.begin(task, init)
        self.io.reset_history()

    @torch.no_grad()
    def decide(self, batch, po, state8, elapsed):
        self.base.call = self.call
        keep, rec = self.base.decide(batch, po, state8, elapsed)
        context = self.base.context(keep, rec)
        context = {k: v[None] for k, v in context.items()}
        past = torch.as_tensor(self.io.past[None], device=self.base.dev)
        correction = self.head(context["features"], past, self.variant.endswith("_response"))
        if torch.count_nonzero(correction):
            command = compose(self.base.dec, context, correction, self.variant[0], *self.bounds)[0].cpu().numpy()
        else:
            command = keep
        if not np.isfinite(command).all() or command[:, 6].tobytes() != keep[:, 6].tobytes():
            raise SystemExit("адаптер изменил схват или выдал нечисловую команду")
        self.record = dict(rec, keep=keep, a_codec=command)
        if self.probe:
            p = keep if command is keep else compose(
                self.base.dec, context, correction, "P", *self.bounds)[0].cpu().numpy()
            self.probe_commands = self.io.io.scale(np.stack((keep, command, p)))[..., :6]
        return command, self.record

    def executed(self, k):
        self.io.executed(k)
        if self.probe:
            keep, t, p = self.probe_commands[:, :k].astype(np.float64)
            self.record["probe"] = dict(T_keep=float(np.square(t - keep).sum()),
                                        P_keep=float(np.square(p - keep).sum()),
                                        T_P=float(np.square(t - p).sum()), scalars=k * 6)
