#!/usr/bin/env python3
"""K-52: замороженная parents_attn24 и адаптер на KEEP и продолжениях."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import k31_collect as col
import k32_operator as op
import k36_harness as kh
import k36_protocol as pc
import k37_confirm as kcf
from k46_selfroll import OBS
from k48_train import context_digest, groups, save_context, save_torch
import k52_selfroll_probe as probe
import k55_baselines as base

PROTOCOL = "k52-parents-selfroll-fit-v1"
DATA, OUT = Path("data/k52/fit_v1"), Path("reports/k52/fit_v1")
PLAN, CACHE, WEIGHTS = OUT / "plan.json", DATA / "context.npz", DATA / "readout.pt"
REPORT = OUT / "train.json"
POLICIES = ("parents_rescue", "parents_random")
KEEP_COUNT, KEEP_VAL = 16, 4
STEPS, LR, SEED = 400, 3e-4, 5200
FIELDS = ("features", "keep", "target", "k")


@contextmanager
def locked(path, label):
    lock = kcf.Lock(str(path), label, kcf.Busy)
    try:
        yield
    finally:
        lock.release()


def code_shas():
    return probe.code_shas() | {
        name: kcf.sha256(Path(__file__).with_name(name))
        for name in (Path(__file__).name, "k21_tree.py", "k26_model.py", "k48_train.py")
    }


def select_replicas(case_id, successful):
    priority = sorted(probe.REPLICAS, key=lambda r: probe.key(PROTOCOL, "random", case_id, r))
    return dict(parents_rescue=sorted(successful), parents_random=sorted(priority[:len(successful)]))


def select_scenes(probe_plan, analysis):
    candidates = {s["case_id"]: s for s in probe_plan["scenes"]}
    results = {s["case_id"]: s for s in analysis["rows"]}
    if len(results) != len(analysis["rows"]) or results.keys() != candidates.keys():
        raise SystemExit("анализ K-52 не охватывает все сцены сбора")
    keep, rescues = [], []
    for case_id, scene in candidates.items():
        row = results[case_id]
        replicas = row["replicas"]
        if (any(row[k] != scene[k] for k in ("task", "tau", "keep", "archive_sha256"))
                or tuple(r["replica"] for r in replicas) != probe.REPLICAS
                or any(r["case_id"] != case_id or r["plan"] != probe_plan["sha256"]
                       or r["generator"] != analysis["generator"]
                       or type(r["summary"]["success"]) is not bool for r in replicas)):
            raise SystemExit(f"{case_id}: анализ не соответствует плану или репликам K-52")
        if scene["keep"]:
            keep.append(scene)
            continue
        successful = [r["replica"] for r in replicas if r["summary"]["success"]]
        if successful:
            rescues.append(dict(scene, successful=successful, selected=select_replicas(case_id, successful)))

    def order(scene, purpose):
        return probe.key(PROTOCOL, purpose, scene["case_id"])

    ranked = sorted(keep, key=lambda s: order(s, "keep"))
    by_task = {}
    for s in ranked:
        by_task.setdefault(s["task"], s)
    first = {s["case_id"] for s in by_task.values()}
    keep = (list(by_task.values()) + [s for s in ranked if s["case_id"] not in first])[:KEEP_COUNT]
    keep_val = {s["case_id"] for s in sorted(keep, key=lambda s: order(s, "keep-val"))[:KEEP_VAL]}
    groups_by_success = [[s for s in rescues if len(s["successful"]) == len(probe.REPLICAS)],
                         [s for s in rescues if len(s["successful"]) < len(probe.REPLICAS)]]
    rescue_val = {min(group, key=lambda s: order(s, "rescue-val"))["case_id"]
                  for group in groups_by_success if len(group) > 1}
    if not rescue_val and len(rescues) > 1:
        rescue_val = {min(rescues, key=lambda s: order(s, "rescue-val"))["case_id"]}
    if len(keep) <= KEEP_VAL or not 0 < len(rescue_val) < len(rescues):
        raise SystemExit("недостаточно независимых KEEP и спасённых сцен для train и val")
    scenes = [dict(s, split="val" if s["case_id"] in keep_val | rescue_val else "train")
              for s in keep + rescues]
    if len({s["sig"] for s in scenes}) != len(scenes):
        raise SystemExit("физическая сцена K-52 повторяется")
    return scenes


def load_plan():
    diagnostic, parent = probe.load_plan()
    gen = probe.generator(diagnostic)
    plan = base.read_plan(PLAN, PROTOCOL, code_shas(),
                          dict(probe=diagnostic["sha256"], generator=gen["sha256"],
                               parent=parent["sha256"]))
    return plan, diagnostic, gen, parent


def prepare(_args):
    with locked(OUT / ".prepare.lock", "план обучения K-52"):
        if PLAN.is_file():
            load_plan()
            print(f"{PLAN}: уже закреплён")
            return
        diagnostic, parent = probe.load_plan()
        gen = probe.generator(diagnostic)
        path = probe.OUT / "analysis.json"
        analysis = pc.load_json(path)
        if analysis["plan"] != diagnostic["sha256"] or analysis["generator"] != gen["sha256"]:
            raise SystemExit("анализ относится к другому сбору K-52")
        scenes = select_scenes(diagnostic, analysis)
        results = {s["case_id"]: s["replicas"] for s in analysis["rows"]}
        for scene in scenes:
            if scene["keep"]:
                continue
            selected = set().union(*scene["selected"].values()) if scene["split"] == "train" else set(scene["successful"])
            scene["files"] = {}
            for r in sorted(selected):
                target = probe.path_of(scene, r)
                meta = results[scene["case_id"]][r]
                with np.load(target, allow_pickle=False) as z:
                    if json.loads(str(z["meta"])) != meta:
                        raise SystemExit(f"{target}: метаданные отличаются от анализа")
                scene["files"][str(r)] = dict(sha256=kcf.sha256(target), success=meta["summary"]["success"])
        plan = base.seal(dict(protocol=PROTOCOL, code=code_shas(), parent=parent["sha256"],
                              probe=diagnostic["sha256"], generator=gen["sha256"],
                              analysis=kcf.sha256(path), scenes=scenes))
        pc.save_json(str(PLAN), plan)
        for split in ("train", "val"):
            chosen = [s for s in scenes if s["split"] == split]
            print(f"{split}: KEEP {sum(s['keep'] for s in chosen)}, "
                  f"спасённых сцен {sum(not s['keep'] for s in chosen)}")
        print(f"Сохранено {PLAN}")


def compose(keep, features, projection, lower, upper):
    half = (upper - lower) * 0.5
    change = F.linear(features, projection).clamp(-op.CLIP, op.CLIP)
    rms = change.square().mean(dim=(-2, -1), keepdim=True).clamp_min(1e-12).sqrt()
    change = change * (op.RMS_CAP / rms).clamp_max(1.0)
    old = keep[..., :6]
    hand = torch.minimum(torch.maximum(old + half * change, torch.minimum(lower, old)),
                         torch.maximum(upper, old))
    return torch.cat((hand, keep[..., 6:]), dim=-1)


class LeafArm:
    def __init__(self, stock):
        self.stock = stock
        readout = stock.native.k21.readout
        self.lower, self.upper = readout.L.float(), readout.U.float()
        self.width = readout.mlp[-1].in_features + 1
        self.projection = None
        self.record = False
        self.features = []
        readout.mlp[-1].register_forward_pre_hook(self.capture)

    def capture(self, _module, inputs):
        self.hidden = inputs[0]

    def begin(self, *args):
        self.stock.begin(*args)
        self.features.clear()

    def executed(self, k):
        self.stock.executed(k)

    @torch.no_grad()
    def projected_command(self, keep, features, projection):
        old = torch.as_tensor(keep, device=self.lower.device)
        features = torch.as_tensor(features, device=old.device)
        command = compose(old, features, projection, self.lower, self.upper)
        return torch.where(command == old, old, command).cpu().numpy()

    @torch.no_grad()
    def decide(self, batch, po, state, elapsed):
        self.stock.call = self.call
        self.hidden = None
        keep, rec = self.stock.decide(batch, po, state, elapsed)
        if not self.record and self.projection is None:
            return keep, rec
        if self.hidden is None or self.stock.features is None:
            raise col.Mismatch("отсутствуют признаки листьев parents_attn24")
        _, _, w = self.stock.features
        weights = w[0, :col.N8].float()
        hidden = self.hidden[0, :, :col.N8].float()
        feature = torch.cat((weights.sum(-1, keepdim=True),
                             torch.einsum("tl,lth->th", weights, hidden)), dim=-1)
        if self.record:
            self.features.append(feature.cpu().numpy())
        if self.projection is None:
            return keep, rec
        return self.projected_command(keep, feature, self.projection), dict(rec, keep=keep)


def read_context(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        a = {key: z[key] for key in FIELDS}
    if meta.pop("payload_sha256", None) != context_digest(meta, a):
        raise SystemExit(f"{path}: повреждён кэш признаков")
    n = len(a["k"])
    if (not n or a["k"].dtype.kind not in "iu" or np.any((a["k"] < 1) | (a["k"] > col.N8))
            or a["features"].ndim != 3 or a["features"].shape[:2] != (n, col.N8)
            or any(a[key].shape != (n, col.N8, 7) for key in ("keep", "target"))
            or not all(np.isfinite(value).all() for value in a.values())):
        raise SystemExit(f"{path}: формы или значения кэша повреждены")
    return meta, a


def keep_example(sim, io, arm, parent, scene):
    ref, original = base.read_result(parent, scene, base.ARMS[0])
    ep, replay = base.run(sim, io, arm, scene)
    if (not ref["summary"]["success"] or any(ep[k] != ref["summary"][k] for k in kh.SUMMARY)
            or any(replay[k].tobytes() != original[k].tobytes()
                   for k in ("actions", "obs_hash", "a_codec", "k"))):
        raise col.Mismatch(f"{scene['case_id']}: KEEP отличается от архива K-55")
    return dict(features=np.stack(arm.features), keep=original["a_codec"],
                target=original["a_codec"], k=original["k"])


def rescue_example(io, arm, diagnostic, gen, scene, replica, original):
    path = probe.path_of(scene, replica)
    meta = probe.read_result(diagnostic, gen, scene, replica, original)
    if meta["summary"]["success"] != scene["files"][str(replica)]["success"]:
        raise col.Mismatch(f"{path}: исход реплики отличается от обучающего плана")
    with np.load(path, allow_pickle=False) as z:
        n = min(probe.INJECTIONS, len(z["k"]))
        a = {k: z[k][:n] for k in ("elapsed", "k", "a_codec", "leaf", *OBS)}
    io.seed(col.ENV["seed"])
    arm.begin(scene["task"], scene["pos"])
    desc = io.task_desc(scene["task"])
    commands = []
    for i, t in enumerate(a["elapsed"]):
        arm.call = int(t) // col.N8
        obs = {k: a[k][i:i + 1] for k in OBS}
        keep, _ = arm.decide(*io.prep(obs, desc, scene["task"]), int(t))
        _, _, weights = arm.stock.features
        rng = np.random.default_rng(probe.key(scene["case_id"], replica, int(t)))
        recorded, leaf, _ = probe.perturb(keep, weights[0, :col.N8].float().cpu().numpy(),
                                          arm.stock.bounds, gen["selected"]["scale"], rng)
        k = a["k"][i]
        if leaf != a["leaf"][i] or recorded[:k].tobytes() != a["a_codec"][i, :k].tobytes():
            raise col.Mismatch(f"{path}: изменённый чанк в {t} не воспроизведён")
        commands.append(keep)
    return dict(features=np.stack(arm.features), keep=np.stack(commands),
                target=a["a_codec"], k=a["k"])


def cache(args):
    plan, diagnostic, gen, parent = load_plan()
    with locked(DATA / ".cache.lock", "кэш K-52"):
        if CACHE.is_file():
            meta, _ = read_context(CACHE)
            if meta["plan"] != plan["sha256"]:
                raise SystemExit("кэш относится к другому плану K-52")
            print(f"{CACHE}: уже собран")
            return
        card = base.open_card(args.device)
        try:
            io, stock = base.parents_source(card, parent, capture=True)
            arm = LeafArm(stock)
            arm.record = True
            sim = card.sim(base.SPACE, base.BANK)
            examples, parts, start = [], [], 0
            for i, scene in enumerate(plan["scenes"], 1):
                case_id = scene["case_id"]
                original = probe.read_original(parent, scene)
                files = scene.get("files", {"keep": {"sha256": scene["archive_sha256"]}})
                for replica, spec in files.items():
                    path = (base.result_path(scene, base.ARMS[0]) if replica == "keep"
                            else probe.path_of(scene, int(replica)))
                    if kcf.sha256(path) != spec["sha256"]:
                        raise SystemExit(f"{path}: исходный шард изменился")
                    work = DATA / "work" / case_id / f"{replica}.npz"
                    identity = dict(plan=plan["sha256"], source=spec["sha256"])
                    if work.is_file():
                        saved, a = read_context(work)
                        if saved != identity:
                            raise SystemExit(f"{work}: другой план или шард")
                    else:
                        a = (keep_example(sim, io, arm, parent, scene) if scene["keep"] else
                             rescue_example(io, arm, diagnostic, gen, scene, int(replica), original))
                        save_context(work, identity, a)
                    stop = start + len(a["k"])
                    examples.append(dict(case_id=case_id, split=scene["split"], replica=replica,
                                         start=start, stop=stop))
                    parts.append(a)
                    start = stop
                print(f"{i}/{len(plan['scenes'])} {case_id}: {len(files)} траекторий", flush=True)
            save_context(CACHE, dict(plan=plan["sha256"], examples=examples,
                                     bounds=[arm.lower.tolist(), arm.upper.tolist()]),
                         {k: np.concatenate([a[k] for a in parts]) for k in FIELDS})
            print(f"{CACHE}: {start} чанков")
        finally:
            card.close()


def fit(plan, meta, arrays):
    a = {k: torch.as_tensor(v) for k, v in arrays.items()}
    lower, upper = map(torch.as_tensor, meta["bounds"])
    mask = torch.arange(col.N8)[None] < a["k"][:, None]
    keep_ids = {s["case_id"] for s in plan["scenes"] if s["keep"]}
    wanted = {s["case_id"]: {name: {str(r) for r in replicas}
                            for name, replicas in s.get("selected", {}).items()}
              for s in plan["scenes"]}
    val = groups(meta, "val")
    if set(val) & set(groups(meta, "train")):
        raise SystemExit("физическая сцена попала в оба сплита K-52")
    zero = torch.zeros((6, a["features"].shape[-1]), dtype=torch.float32)

    def errors(projection, rows):
        cmd = compose(a["keep"][rows], a["features"][rows], projection, lower, upper)
        return (cmd[..., :6] - a["target"][rows, :, :6]) / (0.5 * (upper - lower))

    @torch.no_grad()
    def metrics(projection):
        mse = (errors(projection, slice(None)).square().mean(-1) * mask).sum(-1) / a["k"]
        scene_mse = {case: np.mean([float(mse[p].mean()) for p in paths])
                     for case, paths in val.items()}
        return {name: float(np.sqrt(np.mean([v for c, v in scene_mse.items() if (c in keep_ids) == keep])))
                for name, keep in (("keep", True), ("rescue", False))}

    projections, scores = {}, {"parents_base": metrics(zero)}
    for name in POLICIES:
        train_meta = {"examples": [e for e in meta["examples"] if e["split"] == "train"
                                    and (e["case_id"] in keep_ids
                                         or e["replica"] in wanted[e["case_id"]][name])]}
        cases = groups(train_meta, "train")
        if set(cases) != set(groups(meta, "train")):
            raise SystemExit(f"{name}: потеряна обучающая сцена")
        projection = zero.clone().requires_grad_()
        rng = np.random.default_rng(SEED)
        optimizer = torch.optim.AdamW([projection], lr=LR)
        for _ in range(STEPS):
            rows = torch.as_tensor([rng.choice(paths[rng.integers(len(paths))]) for paths in cases.values()])
            error = errors(projection, rows)
            loss = F.smooth_l1_loss(error, torch.zeros_like(error), beta=0.05, reduction="none")
            optimizer.zero_grad(set_to_none=True)
            ((loss.mean(-1) * mask[rows]).sum(-1) / a["k"][rows]).mean().backward()
            optimizer.step()
        if not torch.isfinite(projection).all():
            raise SystemExit(f"{name}: проекция неконечна")
        projections[name], scores[name] = projection.detach(), metrics(projection)
    return projections, scores


def train(_args):
    plan, _, _, _ = load_plan()
    with locked(OUT / ".train.lock", "обучение K-52"):
        meta, a = read_context(CACHE)
        if meta["plan"] != plan["sha256"]:
            raise SystemExit("кэш относится к другому обучающему плану K-52")
        identity = dict(plan=plan["sha256"], cache=kcf.sha256(CACHE),
                        bounds=meta["bounds"], steps=STEPS, lr=LR, seed=SEED)
        if REPORT.is_file():
            old = pc.load_json(REPORT)
            if old["input"] != identity or old["checkpoint"] != kcf.sha256(WEIGHTS):
                raise SystemExit("зафиксирован другой чекпойнт K-52")
            print(f"{WEIGHTS}: уже обучен")
            return
        weights, scores = fit(plan, meta, a)
        training = [s for s in plan["scenes"] if s["split"] == "train" and not s["keep"]]
        random = dict(total=sum(len(s["selected"]["parents_random"]) for s in training),
                      overlap=sum(len(set(s["selected"]["parents_random"]) & set(s["successful"]))
                                  for s in training))
        save_torch(WEIGHTS, dict(input=identity, projections=weights))
        pc.save_json(str(REPORT), dict(input=identity, checkpoint=kcf.sha256(WEIGHTS),
                                      validation=scores, random=random))
        print(f"val RMSE в долях half {scores}. Сохранено {REPORT}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare").set_defaults(handler=prepare)
    build = sub.add_parser("cache")
    build.add_argument("--device", required=True)
    build.set_defaults(handler=cache)
    sub.add_parser("train").set_defaults(handler=train)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
