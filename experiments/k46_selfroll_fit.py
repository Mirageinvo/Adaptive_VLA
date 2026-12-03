#!/usr/bin/env python3
"""K-46: дообучение выходной проекции листьев T32 на KEEP и спасениях."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import k29_model
import k31_collect as col
import k32_operator as op
import k36_protocol as pc
import k37_confirm as kcf
from k40b_eval_base import Card
from k46_selfroll import OBS
from k48_feedback import ContextArm, bounds
import k48_train as shared


PROTOCOL = "k46-leaf-readout-v1"
TASK, SEED = 8, 0
DATA = Path("data/k46/selfroll/fit_v1")
OUT = Path("reports/k46/selfroll/fit_v1")
CHECKPOINT = DATA / "readout.pt"
REPORT = OUT / "train.json"
POLICIES = ("KEEP_only", "KEEP_rescue")
KEYS = ("leaf", "latent", "keep", "target", "k")
STEPS = 400
LR = 3e-4


def code_shas():
    return shared.code_shas() | {Path(__file__).name: kcf.sha256(__file__)}


class LeafArm(ContextArm):
    """Штатная T32 с дополнительной проекцией руки после выбора актора."""

    def __init__(self, base, projection=None):
        super().__init__(base)
        self.projection = projection
        self.action_bounds = bounds(self)

    @torch.no_grad()
    def leaf_features(self, rec):
        f, ref = self.F, self.ref
        half = self.action_bounds[0]
        readout, cond = self.dec.readout, self.dec.cond
        parents = self.E["R"]["LEAF_PARENT"].to(self.dev)
        mid = readout.ln(f["x1"][0, parents].float())
        leaf = readout.ln(f["x2"][0].float())
        parent_cmd = self.edited["z1"][0, parents, :col.N8]
        u = (leaf + cond.A_h(mid))[:, None] + cond.A_a(torch.tanh(parent_cmd / half))
        local, global_ = self.E["R"]["time_feats"](f["iv2"])
        h = readout.mlp[:-1](torch.cat((u, local[0, :, :col.N8],
                                      global_[None, :col.N8].expand(len(parents), -1, -1)), dim=-1))
        # Линейную проекцию можно выполнить после взвешивания листьев.
        weights = f["W2"][0, :col.N8].float() * ref["g2"][0]
        leaf_features = torch.cat((weights.sum(dim=-1, keepdim=True),
                                   torch.einsum("tl,lth->th", weights, h)), dim=-1)
        latent = ref["Z"][0, :col.N8] / half + torch.as_tensor(rec["Du"], device=self.dev)
        return leaf_features, latent

    @torch.no_grad()
    def decide(self, batch, po, state8, elapsed):
        keep, rec = super().decide(batch, po, state8, elapsed)
        if self.projection is None:
            return keep, rec
        features, latent = self.leaf_features(rec)
        keep_tensor = torch.as_tensor(keep, device=self.dev)
        command = compose(keep=keep_tensor,
                          latent=latent, leaf=features, projection=self.projection,
                          action_bounds=self.action_bounds)
        command = torch.where(command == keep_tensor, keep_tensor, command).cpu().numpy()
        rec = dict(rec, keep=keep, a_codec=command)
        self.last = dict(rec=rec)
        return command, rec


def compose(keep, latent, leaf, projection, action_bounds):
    half, lower, upper = action_bounds
    change = torch.tanh(latent + F.linear(leaf, projection) / half) - torch.tanh(latent)
    change = change.clamp(-op.CLIP, op.CLIP)
    rms = change.square().mean(dim=(-1, -2), keepdim=True).clamp_min(1e-12).sqrt()
    base = keep[..., :6]
    arm = base + half * change * (op.RMS_CAP / rms).clamp_max(1)
    arm = torch.minimum(torch.maximum(arm, torch.minimum(lower, base)),
                        torch.maximum(upper, base))
    return torch.cat((arm, keep[..., 6:]), dim=-1)


def read_cache(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        arrays = {key: z[key] for key in KEYS}
    sha = meta.pop("payload_sha256", None)
    if sha != shared.context_digest(meta, arrays):
        raise SystemExit(f"{path}: контрольная сумма кэша K-46 не совпала")
    n = len(arrays["k"])
    shapes = dict(leaf=(n, col.N8, arrays["leaf"].shape[-1]), latent=(n, col.N8, 6),
                  keep=(n, col.N8, 7), target=(n, col.N8, 7), k=(n,))
    if (not n or not all(a.shape == shapes[k] and np.isfinite(a).all() for k, a in arrays.items())
            or arrays["k"].dtype.kind not in "iu" or np.any((arrays["k"] < 1) | (arrays["k"] > col.N8))):
        raise SystemExit(f"{path}: повреждены массивы кэша K-46")
    return meta, arrays


def cache_example(arm, io, row, a):
    arm.begin(TASK, 0)
    desc = io.task_desc(TASK)
    commands, leaves, latents = [], [], []
    for i, t in enumerate(a["elapsed"]):
        obs = {k: a[k][i:i + 1] for k in OBS}
        arm.call = int(t) // col.N8
        keep, rec = arm.decide(*io.prep(obs, desc, TASK), int(t))
        leaf, latent = arm.leaf_features(rec)
        commands.append(keep)
        leaves.append(leaf.cpu().numpy())
        latents.append(latent.cpu().numpy())
    return dict(keep=np.stack(commands), leaf=np.stack(leaves), latent=np.stack(latents),
                target=a["a_codec"], k=a["k"])


def cache(args):
    bundle = shared.checked_json(args.bundle / "manifest.json")
    prep = pc.load_prepare()
    if bundle["source"] != shared.source_ids(prep):
        raise SystemExit("источник T32_s0 отличается от пакета K-46")
    identity = dict(protocol=PROTOCOL, source=bundle["source"], bundle=bundle["sha256"],
                    code=code_shas())
    path = DATA / "context.npz"
    lock = kcf.Lock(str(DATA / ".cache.lock"), "кэш K-46", kcf.Busy)
    try:
        if path.exists():
            saved, _ = read_cache(path)
            if saved["input"] != identity:
                raise SystemExit("кэш K-46 относится к другому пакету или коду")
            print(f"{path}: кэш уже собран")
            return
        card = Card(args.device)
        try:
            card.kcf.bind_device(torch, card.idx, card.g)
            source, base = card.source(prep, SEED)
            io, arm = source["io"], LeafArm(base)
            if not np.array_equal(io.inp.max_act_q, bundle["source"]["scale_q"]):
                raise SystemExit("масштабирование T32 не совпало с архивом K-46")
            offset, parts, examples = 0, [], []
            for i, row in enumerate(bundle["examples"], 1):
                work = DATA / "work" / row["file"]
                shard = args.bundle / row["file"]
                key = dict(input=identity, shard=row["sha256"])
                if work.exists():
                    saved, arrays = read_cache(work)
                    if saved != key or kcf.sha256(shard) != row["sha256"]:
                        raise SystemExit(f"{work}: кэш или исходный шард K-46 изменился")
                else:
                    _, a = shared.read_example(shard, row, bundle["source"]["scale_q"])
                    arrays = cache_example(arm, io, row, a)
                    shared.save_context(work, key, arrays)
                n = len(arrays["k"])
                if n != row["chunks"]:
                    raise SystemExit(f"{work}: число чанков отличается от манифеста")
                parts.append(arrays)
                examples.append({k: row[k] for k in ("case_id", "role", "split", "file")} |
                                dict(start=offset, stop=offset + n))
                offset += n
                print(f"{i}/{len(bundle['examples'])} {row['file']}: {n} чанков", flush=True)
            meta = dict(input=identity, examples=examples, excluded_c2=bundle["excluded_c2"],
                        bounds=[v.tolist() for v in arm.action_bounds])
            shared.save_context(path, meta, {k: np.concatenate([a[k] for a in parts]) for k in KEYS})
            print(f"{path}: {offset} чанков")
        finally:
            card.close()
    finally:
        lock.release()


def fit(meta, arrays):
    a = {k: torch.as_tensor(v) for k, v in arrays.items()}
    action_bounds = tuple(torch.as_tensor(v, dtype=torch.float32) for v in meta["bounds"])
    mask = torch.arange(col.N8)[None] < a["k"][:, None]
    train_cases, val_cases = (shared.groups(meta, s) for s in ("train", "val"))
    roles = {e["case_id"]: e["role"] for e in meta["examples"]}
    if set(train_cases) & set(val_cases) or any(set(roles[c] for c in group) != {"keep", "rescue"}
                                               for group in (train_cases, val_cases)):
        raise SystemExit("разбиение K-46 по сценам повреждено")
    keep_cases = {case: paths for case, paths in train_cases.items() if roles[case] == "keep"}

    def error(projection, rows):
        hand = compose(a["keep"][rows], a["latent"][rows], a["leaf"][rows],
                       projection, action_bounds)[..., :6]
        return (hand - a["target"][rows, :, :6]) / action_bounds[0]

    def metrics(projection):
        with torch.no_grad():
            rows = torch.arange(len(mask))
            mse = (error(projection, rows).square().mean(dim=-1) * mask).sum(dim=-1) / a["k"]
            values = {case: np.mean([float(mse[path].mean()) for path in paths])
                      for case, paths in val_cases.items()}
        return {r: float(np.sqrt(np.mean([v for c, v in values.items() if roles[c] == r])))
                for r in ("keep", "rescue")}

    zero = torch.zeros((6, a["leaf"].shape[-1]), dtype=torch.float32)
    result = dict(T32=metrics(zero))
    projections = {}
    for policy, cases in zip(POLICIES, (keep_cases, train_cases)):
        rng = np.random.default_rng(4600)
        projection = zero.clone().requires_grad_()
        opt = torch.optim.AdamW([projection], lr=LR)
        for _ in range(STEPS):
            rows = torch.as_tensor([rng.choice(paths[rng.integers(len(paths))]) for paths in cases.values()])
            diff = error(projection, rows)
            loss = F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=0.05, reduction="none")
            opt.zero_grad(set_to_none=True)
            loss = ((loss.mean(dim=-1) * mask[rows]).sum(dim=-1) / a["k"][rows]).mean()
            loss.backward()
            opt.step()
        projections[policy] = projection.detach()
        if not torch.isfinite(projection).all():
            raise SystemExit(f"{policy}: проекция K-46 неконечна")
        result[policy] = metrics(projections[policy])
        print(f"{policy}: val RMSE в долях half {result[policy]}", flush=True)
    return projections, result


def train(_args):
    path = DATA / "context.npz"
    lock = kcf.Lock(str(OUT / ".train.lock"), "обучение K-46", kcf.Busy)
    try:
        meta, arrays = read_cache(path)
        if meta["input"]["code"] != code_shas() or meta["input"]["protocol"] != PROTOCOL:
            raise SystemExit("кэш K-46 относится к другому коду")
        identity = dict(meta["input"], cache_sha256=kcf.sha256(path), steps=STEPS, lr=LR,
                        bounds=meta["bounds"], excluded_c2=meta["excluded_c2"])
        if REPORT.exists():
            old = pc.load_json(REPORT)
            if old["input"] != identity or old["checkpoint_sha256"] != kcf.sha256(CHECKPOINT):
                raise SystemExit("чекпойнт K-46 относится к другому кэшу")
            print(f"{CHECKPOINT}: обучение уже завершено")
            return
        projections, result = fit(meta, arrays)
        shared.save_torch(CHECKPOINT, dict(input=identity, projections=projections))
        pc.save_json(str(REPORT), dict(input=identity, validation=result,
                                     checkpoint_sha256=kcf.sha256(CHECKPOINT)))
        print(f"T32: {result['T32']}. Сохранены {CHECKPOINT} и {REPORT}")
    finally:
        lock.release()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("cache")
    cmd.add_argument("--device", required=True)
    cmd.add_argument("--bundle", type=Path, default=shared.BUNDLE)
    cmd.set_defaults(handler=cache)
    sub.add_parser("train").set_defaults(handler=train)
    args = p.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
