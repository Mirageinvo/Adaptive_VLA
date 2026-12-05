#!/usr/bin/env python3
"""K-53: побитовое сравнение g=0/1 через штатный исполнитель batch=1."""

import argparse
from pathlib import Path
import socket

import torch

import k31_collect as col
import k36_harness as kh
import k36_protocol as pc
import k37_confirm as kcf
from k40b_eval_base import Card
import k46_selfroll_eval as pilot
import k46_selfroll_fit as fit
import k53_leaf_gates as gates


class EndpointArm(fit.LeafArm):
    """Та же полистовая агрегация и compose, что при офлайн-обучении."""

    def __init__(self, base, frozen, value):
        super().__init__(base)
        self.frozen, self.value = frozen, value

    @torch.no_grad()
    def decide(self, batch, po, state8, elapsed):
        original, rec = super().decide(batch, po, state8, elapsed)
        capture = []
        h = self.dec.readout.mlp[-2].register_forward_hook(lambda _m, _i, x: capture.append(x.detach()))
        try:
            leaf, latent = self.leaf_features(rec)
        finally:
            h.remove()
        if len(capture) != 1 or capture[0].shape[0] != 16:
            raise SystemExit("не удалось получить скрытые признаки 16 листьев")
        weights = self.F["W2"][0, :col.N8].float() * self.ref["g2"][0]
        a = dict(hidden=capture[0], weights=weights, leaf=leaf, latent=latent,
                 keep=torch.as_tensor(original, device=self.dev))
        g = torch.full((16,), self.value, dtype=weights.dtype, device=self.dev)
        cmd = gates.command(a, g, self.frozen, self.action_bounds).cpu().numpy()
        rec = dict(rec, keep=original, a_codec=cmd)
        self.last = dict(rec=rec)
        return cmd, rec


def compare(reference, gated, case_id, value):
    if (reference["actions"].tobytes() != gated["actions"].tobytes()
            or any(reference[k] != gated[k] for k in kh.SUMMARY)
            or [c["hash"] for c in reference["calls"]] != [c["hash"] for c in gated["calls"]]
            or [c["a_codec"].tobytes() for c in reference["calls"]]
            != [c["a_codec"].tobytes() for c in gated["calls"]]):
        raise col.Mismatch(f"{case_id}: команды или исход g={value} отличаются от эталона")


def smoke(args):
    card = Card(args.device)
    try:
        plan = pilot.load_plan()
        pin = dict(plan=plan["sha256"], readout_sha256=kcf.sha256(fit.CHECKPOINT),
                   code=gates.code_shas() | {Path(__file__).name: kcf.sha256(__file__)})
        path = gates.OUT / "smoke" / f"{socket.gethostname()}__{card.g['uuid']}.json"
        pc.save_json(str(path), dict(pin, admitted=False))
        sim, io, agents, _ = pilot.resources(card, plan)
        base, rescue = (agents[name] for name in ("T32", "KEEP_rescue"))
        pairs = [(base, EndpointArm(base, rescue.projection, 0.0)),
                 (rescue, EndpointArm(base, rescue.projection, 1.0))]
        rows = []
        for scene in (s for s in plan["scenes"] if s["dev"]):
            for value, (reference, gated) in enumerate(pairs):
                a, _ = pilot.run(sim, io, reference, scene)
                b, _ = pilot.run(sim, io, gated, scene)
                compare(a, b, scene["case_id"], value)
                rows.append(dict(case_id=scene["case_id"], g=value, actions_sha1=b["actions_sha1"],
                                 steps=b["steps"], seconds=b["seconds"]))
                print(f"{scene['case_id']}: g={value}, {b['steps']} шагов побитово", flush=True)
        if len(rows) != 2 * pilot.DEV:
            raise SystemExit("неполный GPU smoke K-53")
        pc.save_json(str(path), dict(pin, admitted=True, env=card.kcf.env_versions(), rows=rows))
        print(f"Допуск {path}")
    finally:
        card.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", required=True)
    smoke(p.parse_args())


if __name__ == "__main__":
    main()
