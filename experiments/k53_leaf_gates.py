#!/usr/bin/env python3
"""K-53: один коэффициент и коэффициенты листьев для замороженной поправки K-46."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import k29_policy as k29
import k36_protocol as pc
import k37_confirm as kcf
from k40b_eval_base import Card
from k46_selfroll import OBS
import k46_selfroll_eval as pilot
import k46_selfroll_fit as fit
import k48_train as shared


PROTOCOL = "k53-leaf-gates-v1"
DATA, OUT = Path("data/k53/v1"), Path("reports/k53/v1")
CACHE, WEIGHTS = DATA / "context.npz", DATA / "gates.pt"
EXTRA = ("hidden", "weights")
MODES = ("scalar", "leaves")
STEPS, LR, SEED = 400, 3e-4, 5300


def code_shas():
    return fit.code_shas() | {Path(__file__).name: kcf.sha256(__file__)}


def aggregate(hidden, weights):
    return torch.cat((weights.sum(dim=-1, keepdim=True),
                      torch.einsum("...tl,...lth->...th", weights, hidden)), dim=-1)


def gated_features(a, gates):
    return aggregate(a["hidden"], a["weights"] * gates.unsqueeze(-2))


def command(a, gates, projection, bounds):
    features = gated_features(a, gates)
    # Сохраняем исходный порядок редукции в точном тождестве g=1.
    features = torch.where((gates == 1).all(dim=-1)[..., None, None], a["leaf"], features)
    codec = fit.compose(a["keep"], a["latent"], features, projection, bounds)
    return torch.where(codec == a["keep"], a["keep"], codec)


class Gate(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, 2.0)

    def forward(self, hidden, weights, mode):
        profile = weights.transpose(-1, -2)
        h = torch.cat((hidden.mean(dim=-2), profile), dim=-1)
        logits = self.net(h).squeeze(-1)
        if mode == "scalar":
            mass = profile.sum(dim=-1)
            logits = (logits * mass).sum(dim=-1, keepdim=True) / mass.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return logits.sigmoid()


def cache_example(arm, io, a):
    desc = io.task_desc(fit.TASK)
    arm.begin(fit.TASK, 0)
    keep, leaf, latent, hidden, weights = [], [], [], [], []
    capture = []
    for i, elapsed in enumerate(a["elapsed"]):
        obs = {k: a[k][i:i + 1] for k in OBS}
        arm.call = int(elapsed) // fit.col.N8
        codec, rec = arm.decide(*io.prep(obs, desc, fit.TASK), int(elapsed))
        # Этот слой завершает mlp[:-1], который уже вызывается штатным K-46.
        hook = arm.dec.readout.mlp[-2].register_forward_hook(lambda _m, _inp, out: capture.append(out.detach()))
        try:
            f, z = arm.leaf_features(rec)
        finally:
            hook.remove()
        if len(capture) != 1:
            raise SystemExit("не удалось получить признаки листьев до суммы")
        w = arm.F["W2"][0, :fit.col.N8].float() * arm.ref["g2"][0]
        h = capture.pop()
        if h.shape[0] != 16 or not torch.allclose(aggregate(h, w), f, rtol=0, atol=1e-6):
            raise SystemExit("несогласованная агрегация листьев в K-46")
        keep.append(codec)
        leaf.append(f.cpu().numpy())
        latent.append(z.cpu().numpy())
        hidden.append(h.cpu().numpy())
        weights.append(w.cpu().numpy())
    return dict(keep=np.stack(keep), leaf=np.stack(leaf), latent=np.stack(latent),
                hidden=np.stack(hidden), weights=np.stack(weights), target=a["a_codec"], k=a["k"])


def read_context(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        arrays = {k: z[k] for k in (*fit.KEYS, *EXTRA)}
    h, w = arrays["hidden"], arrays["weights"]
    if (meta.pop("payload_sha256", None) != shared.context_digest(meta, arrays)
            or h.ndim != 4 or h.shape[1:3] != (16, fit.col.N8)
            or w.shape != (len(h), fit.col.N8, 16) or not np.isfinite(h).all() or not np.isfinite(w).all()
            or any(len(a) != len(h) for a in arrays.values())):
        raise SystemExit(f"{path}: повреждены признаки K-53")
    return meta, arrays


def cache(args):
    lock = kcf.Lock(str(DATA / ".cache.lock"), "кэш K-53", kcf.Busy)
    try:
        prep = pc.load_prepare()
        identity, weights = pilot.projections(prep)
        bundle = shared.checked_json(shared.BUNDLE / "manifest.json")
        source = fit.DATA / "context.npz"
        if kcf.sha256(source) != identity["cache_sha256"] or bundle["sha256"] != identity["bundle"]:
            raise SystemExit("исходный кэш или пакет K-46 изменился")
        meta, ref = fit.read_cache(source)
        pin = dict(protocol=PROTOCOL, code=code_shas(), source=identity["source"],
                   bundle=bundle["sha256"], checkpoint=kcf.sha256(fit.CHECKPOINT), cache=kcf.sha256(source))
        if CACHE.exists():
            if read_context(CACHE)[0]["input"] != pin:
                raise SystemExit("кэш K-53 относится к другому источнику")
            print(f"{CACHE}: кэш уже готов")
            return
        card = Card(args.device)
        try:
            card.kcf.bind_device(torch, card.idx, card.g)
            src, base = card.source(prep, fit.SEED)
            io, arm = src["io"], fit.LeafArm(base)
            if (not np.array_equal(io.inp.max_act_q, identity["source"]["scale_q"])
                    or [v.tolist() for v in arm.action_bounds] != meta["bounds"]
                    or len(meta["examples"]) != len(bundle["examples"])):
                raise SystemExit("границы или состав исходных данных изменились")
            parts = []
            for i, (row, old) in enumerate(zip(bundle["examples"], meta["examples"]), 1):
                if any(row[k] != old[k] for k in ("case_id", "file", "role", "split")):
                    raise SystemExit("порядок траекторий не совпал с кэшем K-46")
                work = DATA / "work" / row["file"]
                k = dict(input=pin, shard=row["sha256"])
                if work.exists():
                    stored, arrays = read_context(work)
                    if stored != k or kcf.sha256(shared.BUNDLE / row["file"]) != row["sha256"]:
                        raise SystemExit(f"{work}: шард или кэш изменился")
                else:
                    _, raw = shared.read_example(shared.BUNDLE / row["file"], row, identity["source"]["scale_q"])
                    arrays = cache_example(arm, io, raw)
                    shared.save_context(work, k, arrays)
                for name in ("keep", "target", "k"):
                    if arrays[name].tobytes() != ref[name][old["start"]:old["stop"]].tobytes():
                        raise SystemExit(f"{row['file']}: {name} отличается от записи K-46")
                t = {key: torch.as_tensor(arrays[key]) for key in arrays}
                bounds = tuple(torch.as_tensor(x, dtype=torch.float32) for x in meta["bounds"])
                fixed = weights["KEEP_rescue"]
                want = fit.compose(t["keep"], t["latent"], t["leaf"], fixed, bounds)
                want = torch.where(want == t["keep"], t["keep"], want)
                original = {key: torch.as_tensor(ref[key][old["start"]:old["stop"]]) for key in ("keep", "latent", "leaf")}
                orig = fit.compose(original["keep"], original["latent"], original["leaf"], fixed, bounds)
                orig = torch.where(orig == original["keep"], original["keep"], orig)
                scale = lambda v: io.scale(v.cpu().numpy()).tobytes()
                if (scale(command(t, torch.ones((len(t["k"]), 16)), fixed, bounds)) != scale(want)
                        or scale(want) != scale(orig)
                        or scale(command(t, torch.zeros((len(t["k"]), 16)), fixed, bounds)) != scale(t["keep"])):
                    raise SystemExit(f"{row['file']}: команды g=0/1 не воспроизводят T32 и K-46")
                parts.append(arrays)
                print(f"{i}/{len(bundle['examples'])} {row['file']}: g=0/1 побитово", flush=True)
            doc = dict(input=pin, examples=meta["examples"], bounds=meta["bounds"])
            shared.save_context(CACHE, doc, {k: np.concatenate([a[k] for a in parts]) for k in (*fit.KEYS, *EXTRA)})
        finally:
            card.close()
    finally:
        lock.release()


def take(arrays, rows):
    return {k: a[rows] for k, a in arrays.items()}


def fit_gates(meta, arrays, projection, scale_q):
    a = {k: torch.as_tensor(v) for k, v in arrays.items()}
    bounds = tuple(torch.as_tensor(x, dtype=torch.float32) for x in meta["bounds"])
    train, val = (shared.groups(meta, split) for split in ("train", "val"))
    mask = torch.arange(fit.col.N8)[None] < a["k"][:, None]

    def loss(codec, rows):
        err = (codec[..., :6] - a["target"][rows, :, :6]) / bounds[0]
        huber = F.smooth_l1_loss(err, torch.zeros_like(err), beta=0.05, reduction="none").mean(-1)
        return (huber * mask[rows]).sum(-1) / a["k"][rows]

    def weighted(error, groups):
        return float(np.mean([np.mean([float(error[p].mean()) for p in paths]) for paths in groups.values()]))

    with torch.no_grad():
        all_rows = torch.arange(len(a["k"]))
        constant = min((0.0, 0.25, 0.5, 0.75, 1.0),
                       key=lambda g: weighted(loss(command(a, torch.full((len(all_rows), 1), g),
                                                          projection, bounds), all_rows), train))
    heads, executed = {}, {}
    for mode in MODES:
        torch.manual_seed(SEED)
        head = Gate(a["hidden"].shape[-1] + fit.col.N8)
        opt = torch.optim.AdamW(head.parameters(), lr=LR)
        rng = np.random.default_rng(SEED)
        for _ in range(STEPS):
            rows = torch.as_tensor([rng.choice(paths[rng.integers(len(paths))]) for paths in train.values()])
            batch = take(a, rows)
            g = head(batch["hidden"], batch["weights"], mode)
            # Побитовая подстановка KEEP затеняет градиент при отмене поправок листьев.
            pred = fit.compose(batch["keep"], batch["latent"], gated_features(batch, g), projection, bounds)
            opt.zero_grad(set_to_none=True)
            loss(pred, rows).mean().backward()
            opt.step()
        heads[mode] = head.state_dict()
        with torch.no_grad():
            executed[mode] = command(a, head(a["hidden"], a["weights"], mode), projection, bounds)
    with torch.no_grad():
        executed["K46"] = command(a, torch.ones((len(all_rows), 1)), projection, bounds)
        executed["constant"] = command(a, torch.full((len(all_rows), 1), constant), projection, bounds)
        val_rows = np.concatenate([p for paths in val.values() for p in paths])
        valid = mask[val_rows].numpy()
        scaled = {k: k29.scale_exec(v[val_rows].numpy(), np.asarray(scale_q))[..., :6].astype(np.float64)
                  for k, v in executed.items()}
        roles = {e["case_id"]: e["role"] for e in meta["examples"]}
        rmse = {}
        for name, codec in executed.items():
            err = ((codec[..., :6] - a["target"][..., :6]) / bounds[0]).square().mean(-1)
            err = (err * mask).sum(-1) / a["k"]
            rmse[name] = {role: weighted(err, {c: v for c, v in val.items() if roles[c] == role}) ** 0.5
                          for role in ("keep", "rescue")}
        pairs = {}
        for x, y in (("leaves", "scalar"), ("leaves", "K46"), ("scalar", "K46"), ("constant", "K46")):
            d = scaled[x] - scaled[y]
            pairs[f"{x} − {y}"] = dict(rms=float(np.sqrt(np.square(d[valid]).mean())),
                                      changed_chunks=int(np.any((d != 0) & valid[..., None], axis=(1, 2)).sum()),
                                      chunks=len(valid),
                                      rms_by_step=[float(np.sqrt(np.square(d[m, j]).mean())) if m.any() else None
                                                   for j, m in enumerate(valid.T)])
    return heads, dict(constant=constant, val_rmse=rmse, executed_val=pairs)


def train(_args):
    lock = kcf.Lock(str(OUT / ".train.lock"), "обучение коэффициентов K-53", kcf.Busy)
    try:
        meta, a = read_context(CACHE)
        identity, base_weights = pilot.projections(pc.load_prepare())
        if (meta["input"]["source"] != identity["source"] or meta["input"]["checkpoint"] != kcf.sha256(fit.CHECKPOINT)
                or meta["input"]["code"] != code_shas()):
            raise SystemExit("кэш K-53 относится к другому K-46")
        pin = dict(meta["input"], context=kcf.sha256(CACHE), steps=STEPS, lr=LR, seed=SEED)
        path = OUT / "train.json"
        if path.exists():
            old = pc.load_json(path)
            if old["input"] != pin or kcf.sha256(WEIGHTS) != old["checkpoint_sha256"]:
                raise SystemExit("чекпойнт K-53 уже закреплён с другим источником")
            print(f"{path}: обучение уже завершено")
            return
        heads, result = fit_gates(meta, a, base_weights["KEEP_rescue"], identity["source"]["scale_q"])
        shared.save_torch(WEIGHTS, dict(input=pin, heads=heads, constant=result["constant"]))
        pc.save_json(str(path), dict(input=pin, checkpoint_sha256=kcf.sha256(WEIGHTS), **result))
        for name, s in result["executed_val"].items():
            print(f"{name}: RMS {s['rms']:.7g}, изменено {s['changed_chunks']}/{s['chunks']}")
        print(f"Сохранено {path}")
    finally:
        lock.release()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("cache")
    cmd.add_argument("--device", required=True)
    cmd.set_defaults(handler=cache)
    sub.add_parser("train").set_defaults(handler=train)
    args = p.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
