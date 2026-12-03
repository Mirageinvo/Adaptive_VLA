#!/usr/bin/env python3
"""K-49: один шаг актора T32_s0 по исходам всех реплик K-46."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import k31_collect as col
import k32_dist as dist
import k36_harness as kh
import k36_protocol as pc
import k37_confirm as kcf
from k40b_eval_base import Card
import k46_selfroll as pilot
import k46_selfroll_data as data46
import k46_selfroll_expand as expand
from k48_train import context_digest, save_context, source_ids
import k49_k50_actor as common


PROTOCOL = "k49-return-actor-v1"
DATA = Path("data/k49/actor/v1")
OUT = Path("reports/k49/actor/v1")
CHECKPOINT = DATA / "actor.pt"
FIT_REPORT = OUT / "train.json"
KL_CAP = 0.01
KEYS = ("hidden", "raw", "r", "eta", "old_logp")
N_SCENES = 51
N_REPLICA = 4
VAL_ZERO = 4


def code_shas():
    files = ("k49_actor_fit.py", "k46_selfroll.py", "k46_selfroll_data.py", "k46_selfroll_expand.py")
    return common.code_shas() | {f: kcf.sha256(Path(__file__).with_name(f)) for f in files}


def fixed_splits(plan46, cases):
    pairs = [(r["case_id"], r["split"]) for r in (*plan46["rescue"], *plan46["keep"])]
    split = {}
    for case, part in pairs:
        if case in split and split[case] != part:
            raise SystemExit(f"{case}: реплики K-46 расходятся по сплиту")
        split[case] = part
    unknown = sorted(set(cases) - split.keys(), key=lambda c: hashlib.sha256(
        f"{PROTOCOL}|zero|{c}".encode()).hexdigest())
    if len(unknown) != 20 or not split.keys() <= set(cases) or set(split.values()) != {"train", "val"}:
        raise SystemExit("состав известных и неспасённых сцен отличается от K-46")
    split.update({c: "val" if i < VAL_ZERO else "train" for i, c in enumerate(unknown)})
    return split


def outcome_counts(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["split"], row["keep"], row["case_id"]), []).append(row["success"])
    counts = Counter((split, keep) for (split, keep, _), y in groups.items() if 0 < sum(y) < N_REPLICA)
    return {f"{split}/{label}": counts[split, keep] for split in ("train", "val")
            for label, keep in (("fail", False), ("keep", True))}


def prepare(_args):
    ext, parent, pilot_report = expand.load_plans()
    plan46, _ = data46.load_plan()
    prep = pilot.load_inputs(parent)
    report = pc.load_json(expand.OUT / "analysis.json")
    if plan46["expansion_plan"] != ext["sha256"] or report["plan"] != ext["sha256"]:
        raise SystemExit("разбиение и анализ расширения K-46 расходятся")
    cases = [(parent, scene, pilot.pilot_dir(scene)) for scene in parent["pilot"]]
    cases += [(ext, scene, expand.DATA / scene["case_id"]) for scene in ext["scenes"]]
    case_ids = [s["case_id"] for _, s, _ in cases]
    if len(case_ids) != N_SCENES or len(set(case_ids)) != N_SCENES:
        raise SystemExit(f"ожидались {N_SCENES} разных физических сцен")
    split = fixed_splits(plan46, case_ids)
    outcomes = {r["case_id"]: {v["replica"]: v for v in r["replicas"]}
                for r in (*pilot_report["rows"], *report["rows"])}
    split46 = {s["case_id"] for s in (*plan46["rescue"], *plan46["keep"])}
    rows = []
    for plan, scene, root in cases:
        case = scene["case_id"]
        fork_path = pilot.fork_file(root)
        fork = pilot.load_fork(plan, scene, fork_path)
        labels = outcomes[case]
        if set(labels) != set(range(N_REPLICA)) or (case not in split46 and any(v["success"] for v in labels.values())):
            raise SystemExit(f"{case}: не все исходы учтены в анализе и сплите K-46")
        for replica in range(N_REPLICA):
            path = root / f"r{replica}.npz"
            row = labels[replica]
            rows.append(dict(case_id=case, keep=scene["keep"], split=split[case], replica=replica,
                             subset="pilot" if plan is parent else "expand", path=str(path),
                             sha256=kcf.sha256(path), fork_sha256=kcf.sha256(fork_path),
                             fork_hash=fork["hash"], success=row["success"], suffix_sha1=row["suffix_sha1"]))
    mixed = outcome_counts(rows)
    plan = dict(protocol=PROTOCOL, source=source_ids(prep), code=code_shas(),
                parent=parent["sha256"], expansion=ext["sha256"], split=plan46["sha256"],
                sigma=dist.SIGMA, rows=rows, mixed=mixed, kl_cap=KL_CAP)
    plan["sha256"] = kcf.canon_sha(plan)
    path = OUT / "plan.json"
    lock = kcf.Lock(str(OUT / ".prepare.lock"), "реплики K-49", kcf.Busy)
    try:
        if path.exists() and pc.load_json(path) != plan:
            raise SystemExit("план K-49 уже закреплён с другими данными")
        if not path.exists():
            pc.save_json(str(path), plan)
    finally:
        lock.release()
    print(f"{path}: {len(cases)} сцен, {len(rows)} реплик. Смешанных сцен {sum(mixed.values())}, {mixed}")


def load_plan():
    plan = pc.load_json(OUT / "plan.json")
    if (plan["sha256"] != kcf.canon_sha({k: v for k, v in plan.items() if k != "sha256"})
            or plan["protocol"] != PROTOCOL or plan["code"] != code_shas()
            or plan["sigma"] != dist.SIGMA or plan["kl_cap"] != KL_CAP or len(plan["rows"]) != N_SCENES * N_REPLICA):
        raise SystemExit("план K-49 или закреплённый код изменился")
    return plan


class Shards:
    def __init__(self, plan):
        ext, parent, _ = expand.load_plans()
        train, _ = data46.load_plan()
        if (parent["sha256"], ext["sha256"], train["sha256"]) != (plan["parent"], plan["expansion"], plan["split"]):
            raise SystemExit("планы K-46 изменились")
        self.plans = dict(pilot=parent, expand=ext)
        self.scenes = {s["case_id"]: s for s in (*parent["pilot"], *ext["scenes"])}

    def read(self, row):
        path = Path(row["path"])
        fork_path = pilot.fork_file(path.parent)
        if kcf.sha256(path) != row["sha256"] or kcf.sha256(fork_path) != row["fork_sha256"]:
            raise SystemExit(f"{path}: изменился шард или эталон развилки")
        plan = self.plans[row["subset"]]
        scene = self.scenes[row["case_id"]]
        fork = pilot.load_fork(plan, scene, fork_path)
        meta, a = pilot.read_shard(path, plan, scene, row["replica"], fork, load_inputs=True)
        data46.check_actor(path, a, meta["chunks"])
        if ((meta["summary"]["success"], meta["suffix_sha1"], fork["hash"]) !=
                (row["success"], row["suffix_sha1"], row["fork_hash"])):
            raise SystemExit(f"{path}: исход, суффикс или развилка расходятся с анализом")
        return scene, a


def replay_rows(arm, io, scene, row, a):
    arm.begin(pilot.TASK, scene["reset_id"], scene["rng"][row["replica"]])
    desc = io.task_desc(pilot.TASK)
    for i, (t, k) in enumerate(zip(a["elapsed"], a["k"])):
        obs = {name: a[name][i:i + 1] for name in pilot.OBS}
        arm.call = int(t) // col.N8
        command, rec = arm.decide(*io.prep(obs, desc, pilot.TASK), int(t))
        route = int(rec["r"])
        if (route != a["r"][i] or not np.array_equal(rec["mu"][route], a["mu_r"][i])
                or not np.array_equal(rec["eta"], a["eta"][i])
                or command.tobytes() != a["a_codec"][i].tobytes()
                or io.scale(command[None])[0, :k].tobytes() != a["actions"][t:t + k].tobytes()):
            raise SystemExit(f"{row['path']} t={t}: исходная T32 не повторила записанное решение K-46")
        yield i, command, rec


def cache_example(arm, io, scene, row, a):
    hidden, raw, logps = [], [], []
    for i, _, rec in replay_rows(arm, io, scene, row, a):
        logits = torch.as_tensor(rec["logits"][None])
        mu = torch.as_tensor(rec["mu"][None])
        r = torch.as_tensor(a["r"][i:i + 1], dtype=torch.long)
        eta = torch.as_tensor(a["eta"][i:i + 1])
        logp = dist.log_prob(torch, logits, mu, r, eta).item()
        if logp != rec["logpi"]:
            raise SystemExit(f"{row['path']}: log π не воспроизводится")
        hidden.append(arm.hidden.numpy().copy())
        raw.append(arm.raw.numpy().copy())
        logps.append(logp)
    return dict(hidden=np.stack(hidden), raw=np.stack(raw), old_logp=np.asarray(logps, np.float32),
                r=a["r"].astype(np.int64), eta=a["eta"])


def read_cache(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        arrays = {k: z[k] for k in KEYS}
    if meta.pop("payload_sha256", None) != context_digest(meta, arrays):
        raise SystemExit(f"{path}: контрольная сумма кэша K-49 не совпала")
    n = len(arrays["r"])
    expected = dict(hidden=(n, 3, arrays["hidden"].shape[-1]), raw=(n, 3, 7),
                    r=(n,), eta=(n, 6), old_logp=(n,))
    if (not n or any(v.shape != expected[k] or not np.isfinite(v).all() for k, v in arrays.items())
            or arrays["r"].dtype != np.int64 or np.any((arrays["r"] < 0) | (arrays["r"] >= 3))):
        raise SystemExit(f"{path}: повреждены массивы решений")
    return meta, arrays


def cache(args):
    plan = load_plan()
    prep = pc.load_prepare()
    if plan["source"] != source_ids(prep):
        raise SystemExit("источник T32_s0 изменился")
    path = DATA / "context.npz"
    lock = kcf.Lock(str(DATA / ".cache.lock"), "кэш K-49", kcf.Busy)
    try:
        if path.exists():
            meta, _ = read_cache(path)
            if meta["plan"] != plan["sha256"]:
                raise SystemExit("кэш относится к другому плану K-49")
            print(f"{path}: кэш уже готов")
            return
        shards = Shards(plan)
        card = Card(args.device)
        try:
            card.kcf.bind_device(torch, card.idx, card.g)
            source, base = card.source(prep, pilot.SEED)
            io = source["io"]
            if not np.array_equal(io.inp.max_act_q, plan["source"]["scale_q"]):
                raise SystemExit("масштабирование отличается от K-46")
            arm = common.ObservationArm(base, stochastic=True, space=pilot.SPACE)
            pieces, spans, offset = [], [], 0
            for j, row in enumerate(plan["rows"], 1):
                work = DATA / "work" / row["case_id"] / f"r{row['replica']}.npz"
                key = dict(plan=plan["sha256"], shard=row["sha256"], fork=row["fork_sha256"])
                if work.exists():
                    saved, a = read_cache(work)
                    if saved != key or kcf.sha256(row["path"]) != row["sha256"] or kcf.sha256(
                            pilot.fork_file(Path(row["path"]).parent)) != row["fork_sha256"]:
                        raise SystemExit(f"{work}: кэш или исходные данные изменились")
                else:
                    scene, arrays = shards.read(row)
                    a = cache_example(arm, io, scene, row, arrays)
                    save_context(work, key, a)
                n = len(a["r"])
                spans.append([offset, offset + n])
                pieces.append(a)
                offset += n
                print(f"{j}/{len(plan['rows'])} {row['case_id']} r{row['replica']}: {n} решений", flush=True)
            save_context(path, dict(plan=plan["sha256"], spans=spans, width=arm.H),
                         {k: np.concatenate([a[k] for a in pieces]) for k in KEYS})
            print(f"{path}: {offset} решений")
        finally:
            card.close()
    finally:
        lock.release()


def weights_for_rows(rows, spans, n):
    groups = {}
    for row, span in zip(rows, spans):
        if row["split"] == "train":
            groups.setdefault(row["case_id"], []).append((row, span))
    if not groups:
        raise SystemExit("в train нет сцен K-49")
    weights = np.zeros(n, dtype=np.float64)
    train_mask = np.zeros(n, dtype=bool)
    for group in groups.values():
        if len(group) != N_REPLICA:
            raise SystemExit("не все реплики сцены попали в train")
        total = sum(row["success"] for row, _ in group)
        for row, (lo, hi) in group:
            advantage = (N_REPLICA * int(row["success"]) - total) / (N_REPLICA - 1)
            weights[lo:hi] = advantage / (N_REPLICA * len(groups))
            train_mask[lo:hi] = True
    return weights, train_mask


def fit_step(actor, a, weights, train_mask, *, keep_mask=None):
    h, raw, r, eta, old_lp = (torch.as_tensor(a[k][train_mask]) for k in KEYS)
    advantage = torch.as_tensor(weights[train_mask])
    if not torch.count_nonzero(advantage):
        raise SystemExit("в train нет сравнительного сигнала")
    # Якорь берётся из фактической исходной политики на тех же входах.
    # Вычисление в float64 стабилизирует малые KL в поиске величины шага.
    old_logits = raw[..., 0].double()
    old_mu = dist.mu_of(torch, raw[..., 1:]).double()
    if not torch.allclose(dist.log_prob(torch, old_logits, old_mu, r, eta.double()), old_lp.double(),
                          rtol=0, atol=1e-4):
        raise SystemExit("сохранённый log π расходится с распределением исходной T32")
    start_w, start_b = actor.out.weight.detach().clone(), actor.out.bias.detach().clone()
    dw, db = (torch.zeros_like(x, dtype=torch.float64, requires_grad=True) for x in (start_w, start_b))
    delta = F.linear(h.double(), dw, db)
    logp = dist.log_prob(torch, old_logits + delta[..., 0],
                         dist.mu_of(torch, raw[..., 1:].double() + delta[..., 1:]), r, eta.double())
    grad_w, grad_b = torch.autograd.grad((advantage * logp).sum(), (dw, db))
    norm = float(torch.sqrt(grad_w.square().sum() + grad_b.square().sum()))
    if not np.isfinite(norm) or norm == 0:
        raise SystemExit("градиент K-49 нулевой или нечисловой")
    with torch.no_grad():
        # Сравниваем исходные и кандидатные FP32-веса в одном батче.
        # Если при записи шага веса округлились к исходным, улучшение будет равно нулю.
        reference = actor.out(h)
        reference_logits = reference[..., 0].double()
        reference_mu = dist.mu_of(torch, reference[..., 1:]).double()
        reference_logp = dist.log_prob(torch, reference_logits, reference_mu, r, eta.double())
        if not torch.allclose(reference_logp, old_lp.double(), rtol=0, atol=1e-4):
            raise SystemExit("выход исходных FP32-весов расходится с сохранённым log π")
        keep = None if keep_mask is None else torch.as_tensor(keep_mask[train_mask])
        for tries in range(32):
            step = 0.5 ** tries
            actor.out.weight.copy_(start_w + step * grad_w)
            actor.out.bias.copy_(start_b + step * grad_b)
            output = actor.out(h)
            logits = output[..., 0].double()
            mu = dist.mu_of(torch, output[..., 1:]).double()
            kl = dist.kl_joint(torch, reference_logits, reference_mu, logits, mu).mean().item()
            if not np.isfinite(kl) or kl > KL_CAP:
                continue
            change = advantage * (dist.log_prob(torch, logits, mu, r, eta.double()) - reference_logp)
            improvement = change.sum().item()
            if not np.isfinite(improvement) or improvement <= 0:
                continue
            stats = dict(step=step, mean_kl=kl, gradient_norm=norm,
                         weighted_logp_change=improvement, decisions=len(h))
            if keep is not None:
                stats["weighted_change_by_group"] = dict(keep=change[keep].sum().item(),
                                                         fail=change[~keep].sum().item())
            return stats
        actor.out.weight.copy_(start_w)
        actor.out.bias.copy_(start_b)
    raise SystemExit("не найден шаг в пределах KL, улучшающий взвешенный log π на FP32-весах")


def train(_args):
    plan = load_plan()
    path = DATA / "context.npz"
    meta, arrays = read_cache(path)
    n = len(arrays["r"])
    spans = meta["spans"]
    if (meta["plan"] != plan["sha256"] or len(spans) != len(plan["rows"])
            or not spans or spans[0][0] != 0 or spans[-1][1] != n
            or any(lo >= hi for lo, hi in spans)
            or any(a[1] != b[0] for a, b in zip(spans, spans[1:]))):
        raise SystemExit("план или границы реплик K-49 изменились")
    weight, train_mask = weights_for_rows(plan["rows"], spans, n)
    prep = pc.load_prepare()
    if plan["source"] != source_ids(prep):
        raise SystemExit("источник T32_s0 изменился")
    lock = kcf.Lock(str(OUT / ".train.lock"), "шаг актора K-49", kcf.Busy)
    try:
        identity = dict(plan=plan["sha256"], cache_sha256=kcf.sha256(path), code=code_shas())
        if FIT_REPORT.exists():
            old = pc.load_json(FIT_REPORT)
            if old["input"] != identity or old["checkpoint_sha256"] != kcf.sha256(CHECKPOINT):
                raise SystemExit("отчёт K-49 относится к другому кэшу или актору")
            print(f"{CHECKPOINT}: шаг уже сохранён")
            return
        actor = kh.load_actor(torch, prep, "T", pilot.SEED, meta["width"])[0].requires_grad_(False)
        keep = np.zeros(n, dtype=bool)
        for row, (lo, hi) in zip(plan["rows"], spans):
            keep[lo:hi] = row["keep"]
        stats = fit_step(actor, arrays, weight, train_mask, keep_mask=keep)
        stats["mixed"] = plan["mixed"]
        common.freeze_checkpoint(CHECKPOINT, "K49", plan["source"], actor, meta["width"], identity)
        pc.save_json(str(FIT_REPORT), dict(input=identity, checkpoint_sha256=kcf.sha256(CHECKPOINT), metrics=stats))
        print(f"Шаг {stats['step']:g}, средний KL {stats['mean_kl']:.6g}. Сохранён {CHECKPOINT}")
    finally:
        lock.release()


def validate(args):
    plan = load_plan()
    prep = pc.load_prepare()
    saved, actor = common.load_checkpoint(CHECKPOINT, "K49", prep)
    if saved["report"]["plan"] != plan["sha256"]:
        raise SystemExit("актор K-49 обучен на другом сплите")
    shards = Shards(plan)
    stats = {g: Counter() for g in ("keep", "fail")}
    card = Card(args.device)
    try:
        card.kcf.bind_device(torch, card.idx, card.g)
        source, base = card.source(prep, pilot.SEED)
        arm = common.ObservationArm(base, stochastic=True, space=pilot.SPACE)
        io = source["io"]
        if not np.array_equal(io.inp.max_act_q, plan["source"]["scale_q"]):
            raise SystemExit("масштабирование отличается от K-46")
        for row in (r for r in plan["rows"] if r["split"] == "val"):
            scene, a = shards.read(row)
            group = stats["keep" if row["keep"] else "fail"]
            for i, _, rec in replay_rows(arm, io, scene, row, a):
                r0, eta0 = dist.deterministic(rec["logits"], rec["mu"])
                old = arm.command(r0, eta0, a["a_codec"][i, :, 6])
                new, route, eta = common.changed_command(arm, actor, old, rec)
                k = a["k"][i]
                delta = (io.scale(new[None])[0, :k, :6] - io.scale(old[None])[0, :k, :6]).astype(np.float64)
                group["decisions"] += 1
                group["changed_route"] += int(route != r0)
                group["changed_command"] += int(np.any(delta != 0))
                group["squared_mu_change"] += float(np.square(eta - eta0, dtype=np.float64).sum())
                group["squared_command_change"] += float(np.square(delta).sum())
                group["scalars"] += int(delta.size)
            print(f"{row['case_id']} r{row['replica']}: проверено", flush=True)
    finally:
        card.close()
    result = {}
    for name, g in stats.items():
        result[name] = dict(decisions=g["decisions"], changed_route=g["changed_route"],
                            changed_command=g["changed_command"],
                            mu_rms=(g["squared_mu_change"] / (6 * g["decisions"])) ** 0.5,
                            executed_rms=(g["squared_command_change"] / g["scalars"]) ** 0.5)
    pc.save_json(str(OUT / "validate.json"), dict(plan=plan["sha256"], actor_hash=saved["actor_hash"], groups=result))
    print(result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name, handler in (("prepare", prepare), ("cache", cache), ("train", train), ("validate", validate)):
        cmd = sub.add_parser(name)
        if name in {"cache", "validate"}:
            cmd.add_argument("--device", required=True)
        cmd.set_defaults(handler=handler)
    args = p.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
