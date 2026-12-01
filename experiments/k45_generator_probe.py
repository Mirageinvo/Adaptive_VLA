#!/usr/bin/env python3
"""Технический прогон рангового обновления декодера T32 на архиве c2."""

import argparse
import copy
from pathlib import Path
import socket

import numpy as np

import k32_operator as operator
import k44_level as k44


OUT = Path("reports/k45/generator/probe")
EXP = "k45-generator-probe-v1"
PREVIEW_PER_TASK = 8
# Версия, записавшая техническую пробу и первые 24 сцены до добавления --extend-train.
PREVIEW_CODE_SHA256 = "ec72fd5850c89a1feaeecb829cf745e68ea799cd5449d946ad6d7787acdccb98"


def train_scenes(episodes, parent):
    """Хеш закрепляет сцены и чанки до обращения к исходам."""
    excluded = {s["case_id"] for s in parent["pilot"] + parent["smoke"]}
    selected = []
    for task in k44.TASKS:
        rows = [e for e in episodes if e["want"]["task"] == task
                and e["want"]["case_id"] not in excluded]
        rows.sort(key=lambda e: k44.h256(f"{EXP}|train|{e['want']['case_id']}"))
        if len(rows) < k44.PER_TASK:
            raise SystemExit(f"t{task}: для train только {len(rows)} сцен")
        for r in rows[:k44.PER_TASK]:
            w = r["want"]
            bound = int(parent["bounds"][str(task)])
            j = int(k44.h256(f"{EXP}|tau|{w['case_id']}"), 16) % (bound + 1)
            tau = k44.H8 * j
            selected.append(dict(eid=w["eid"], case_id=w["case_id"], task=task,
                                 reset_id=w["reset_id"], tau=tau, active=tau in r["calls"],
                                 npz_sha1=r["npz_sha1"]))
    return selected


class FirstComponent:
    def __init__(self, width):
        self.n = 0
        self.total = np.zeros(width, dtype=np.float64)
        self.gram = np.zeros((width, width), dtype=np.float64)

    def capture(self, _module, args):
        x = args[0].detach().cpu().numpy().reshape(-1, self.total.size).astype(np.float64)
        self.n += len(x)
        self.total += x.sum(axis=0)
        self.gram += x.T @ x

    def direction(self):
        mean = self.total / self.n
        eig, basis = np.linalg.eigh(self.gram / self.n - np.outer(mean, mean))
        if not np.isfinite(eig).all() or eig[-1] <= 0:
            raise SystemExit("активации train не дают направления PCA")
        u = basis[:, -1]
        return (u * np.sign(u[np.argmax(np.abs(u))])).astype(np.float32), float(eig[-1])


class ForkDecoder:
    """Переиспользует F и решение штатного T32 на одной развилке."""

    def __init__(self, arm):
        self.arm = arm
        self.dec = copy.deepcopy(arm.dec).freeze()
        self.layer = self.dec.readout.mlp[-1]
        self.weight = self.layer.weight.detach().clone()
        self.original = copy.copy(arm)
        self.original.forward = self.capture_forward

    def capture_forward(self, batch, po, state):
        self.features, state_normalized, ref = self.arm.forward(batch, po, state)
        return self.features, state_normalized, ref

    def capture(self, batch, po, state, task, reset_id, ep_no, tau):
        self.original.begin(task, reset_id, ep_no)
        self.original.call = tau // k44.H8
        self.keep, rec = self.original.decide(batch, po, state, tau)
        self.r, self.eta = rec["r"], np.asarray(rec["eta"], np.float32).copy()
        self.path = operator.path_info(self.features)
        if list(self.path["path"]) != rec["path"] or not np.array_equal(
                self.eta, rec["mu"][self.r]):
            raise SystemExit("захваченные путь или поправка ≠ решению T32")
        return self.keep

    def command(self, u, v):
        """Пересчитывает базовый и уточнённый readout, используя прежние r и eta."""
        import k31_readout as readout

        torch = self.arm.torch
        with torch.no_grad():
            u_t = torch.as_tensor(u, dtype=self.weight.dtype, device=self.weight.device)
            v_t = torch.as_tensor(v, dtype=self.weight.dtype, device=self.weight.device)
            w = self.weight[:6]
            self.layer.weight[:6].copy_(w + torch.outer(v_t, u_t) if np.any(v) else w)
            ref = self.dec(self.features)
        rc = dict(Z0=ref["Z"][0].detach().float().cpu(),
                  arm=ref["arm"][0, :k44.H8].detach().float().cpu(),
                  half=self.arm.half, mid=self.arm.mid)

        def edited(r, e):
            out = self.arm.E["edited"](self.dec, self.features, ref, [readout.LEVELS[r]],
                                       [self.path["path"][r]], np.asarray(e)[None])
            return out["Zhat"][0].detach().float().cpu()

        hand, _ = operator.command(torch, "T", self.r, self.eta, rc, self.path, edited)
        cmd = np.concatenate((hand.numpy(), self.keep[:, 6:7]), axis=1)
        if (not np.isfinite(cmd).all() or (cmd[:, :6] < self.arm.L - 1e-4).any()
                or (cmd[:, :6] > self.arm.U + 1e-4).any()):
            raise SystemExit("команда декодера выходит за границы")
        return cmd


def bind_scene(sim, io, decoder, archive, scene, entry):
    import k31_collect as collect
    from k36_harness import episode_number
    from k39_cache import Replay
    from k39_failure_probe import reference

    q, z = reference(archive, entry["part"], entry["want"])
    if q["npz_sha1"] != scene["npz_sha1"]:
        raise SystemExit(f"{scene['eid']}: архив изменился")
    task, reset_id, tau = (scene[k] for k in ("task", "reset_id", "tau"))
    ep_no = episode_number(scene["eid"])
    rp = Replay(sim, io, task, reset_id)
    if [rp.ih[0][0], rp.ih[1][0]] != [q["summary"][k] for k in ("init_hash", "init_hash_full")]:
        raise SystemExit(f"{scene['eid']}: начальные хеши ≠ архиву")
    actions = np.asarray(z["actions"], np.float32)
    for action in actions[:tau]:
        rp.step(action)
    idx = np.flatnonzero(z["j_elapsed"] == tau)
    if len(idx) != 1 or rp.done_step >= 0:
        raise SystemExit(f"{scene['eid']}: нет активной развилки tau={tau}")
    batch, po, state = io.prep(rp.obs, io.task_desc(task), task)
    cmd = decoder.capture(batch, po, state, task, reset_id, ep_no, tau)
    k = int(z["j_k"][idx[0]])
    if (cmd.tobytes() != z["j_a_codec"][idx[0]].tobytes()
            or io.scale(cmd[None])[0, :k].tobytes() != actions[tau:tau + k].tobytes()):
        raise SystemExit(f"{scene['eid']}: KEEP на развилке ≠ архиву")
    return actions, q["summary"], collect.obs_hash(rp.obs), ep_no


def rms(a, b):
    d = a[:, :6].astype(np.float64) - b[:, :6]
    return float(np.sqrt(np.mean(d ** 2)))


def perturbation(case_id, index=0):
    seed = int(k44.h256(f"{EXP}|direction|{case_id}|{index}"), 16)
    e = np.random.Generator(np.random.PCG64(seed)).normal(size=6)
    return (e / np.linalg.norm(e)).astype(np.float32)


def zero_command(decoder, u, scene):
    zero = decoder.command(u, np.zeros(6, np.float32))
    if zero.tobytes() != decoder.keep.tobytes():
        raise SystemExit(f"{scene['eid']}: v=0 не воспроизводит KEEP побитово")
    return zero


def matched_pair(decoder, u, sigma, e, io, keep):
    pair = np.stack([decoder.command(u, sign * sigma * e) for sign in (1, -1)])
    scaled = io.scale(pair)
    if not all(np.array_equal(c[:, 6], keep[:, 6]) for c in scaled):
        raise SystemExit("после масштабирования схват ≠ KEEP")
    return pair, scaled


def summary(values):
    return dict(n=len(values), min=float(np.min(values)),
                median=float(np.median(values)), p90=float(np.percentile(values, 90)),
                max=float(np.max(values)))


def reference_rms(parent):
    from k36_protocol import load_json

    values = []
    for s in parent["pilot"]:
        if not s["active"]:
            continue
        jpath, zpath = k44.scene_paths(s)
        row = load_json(jpath)
        if problems := k44.scene_problems(row, s, parent):
            raise SystemExit(f"{s['eid']}: {problems}")
        with np.load(zpath, allow_pickle=False) as f:
            scaled = f["scaled"]
        r0 = row["r0"]
        values.extend(rms(scaled[r0], c) for r, c in enumerate(scaled) if r != r0)
    return summary(values)


def run_probe(a):
    import k31_collect as collect
    import k36_protocol as pc
    import k37_bank as c2bank
    from k40b_eval_base import Card

    parent = k44.load_plan()
    archive = Path(parent["archive"])
    episodes, c2, k36 = k44.archive_eps(archive)
    if parent["archive_plan"] != c2["sha256"] or parent["k36_prepare_sha1"] != k36["sha1"]:
        raise SystemExit("источник T32 или архив c2 ≠ плану K-44")
    train = train_scenes(episodes, parent)
    by_id = {e["want"]["eid"]: e for e in episodes}
    if a.sigma is not None:
        k44_rms = reference_rms(parent)
    card = Card(a.device)
    try:
        # K-45 пишет только JSON. Порог Card.start рассчитан на запись шардов.
        card.kcf.check_gpu(card.idx, card.kcf.RES["min_free_gb"])
        card.kcf.bind_device(card.torch, card.idx, card.g)
        sim = card.sim(c2bank.SPACE, c2bank.BANK_DIR)
        source, arm = card.source(k36, k44.SEED)
        io = source["io"]
        decoder = ForkDecoder(arm)
        out = OUT / f"{card.g['uuid']}.json"
        binding = dict(protocol=EXP, host=socket.gethostname(),
                       device_uuid=card.g["uuid"], k44_plan=parent["sha256"],
                       archive_plan=c2["sha256"], k36_prepare_sha1=k36["sha1"],
                       env=card.kcf.env_versions(),
                       code_sha256=k44.sha256(__file__), train=train)
        if a.pairs_sigma is not None:
            probe = pc.load_json(out)
            code = probe.get("code_sha256")
            stored_binding = dict(binding, code_sha256=code)
            if (code not in (binding["code_sha256"], PREVIEW_CODE_SHA256)
                    or any(probe.get(key) != value for key, value in stored_binding.items())):
                raise SystemExit("отчёт пробы относится к другой среде, коду или выборке")
            run_pairs(a.pairs_sigma, probe, out, sim, io, decoder, archive, by_id,
                      extend=a.extend_train)
            return
        pca = FirstComponent(decoder.layer.in_features)
        active = [s for s in train if s["active"]]
        if not active:
            raise SystemExit("train без активных развилок")
        print(f"PCA: {len(active)}/{len(train)} train-развилок", flush=True)
        with arm.dec.readout.mlp[-1].register_forward_pre_hook(pca.capture):
            for scene in active:
                bind_scene(sim, io, decoder, archive, scene, by_id[scene["eid"]])
        u, eigenvalue = pca.direction()
        rows = []
        for scene in parent["smoke"]:
            actions, baseline, obs_hash, ep_no = bind_scene(
                sim, io, decoder, archive, scene, by_id[scene["eid"]])
            zero = zero_command(decoder, u, scene)
            tau = scene["tau"]
            arm.episode = ep_no
            ep = collect.run_episode(sim, io, arm, scene["task"], scene["reset_id"],
                                     prefix=actions[:tau],
                                     fork=dict(tau=tau, hash=obs_hash, a_codec=zero))
            keys = ("init_hash", "init_hash_full", "success", "steps", "done_step", "success_step")
            if ep["actions"].tobytes() != actions.tobytes() or any(
                    ep[k] != baseline[k] for k in keys):
                raise SystemExit(f"{scene['eid']}: эпизод v=0 ≠ архиву")
            print(f"{scene['case_id']}: v=0, команда и эпизод совпали побитово", flush=True)
            keep = io.scale(zero[None])[0]
            for sigma in a.sigma:
                for index in range(6):
                    e = perturbation(scene["case_id"], index)
                    _, (plus, minus) = matched_pair(decoder, u, sigma, e, io, keep)
                    rows.append(dict(case_id=scene["case_id"], task=scene["task"], tau=tau,
                                     direction=index, sigma=sigma, plus_keep=rms(plus, keep),
                                     minus_keep=rms(minus, keep), plus_minus=rms(plus, minus)))
        scales = {}
        for sigma in a.sigma:
            rr = [r for r in rows if r["sigma"] == sigma]
            vs_keep = [r[k] for r in rr for k in ("plus_keep", "minus_keep")]
            scales[str(sigma)] = dict(vs_keep=summary(vs_keep),
                                      plus_minus=summary([r["plus_minus"] for r in rr]),
                                      duplicate_keep=vs_keep.count(0.0),
                                      duplicate_pair=sum(r["plus_minus"] == 0 for r in rr))
            print(f"sigma {sigma:g}: {scales[str(sigma)]}")
        pc.save_json(str(out), dict(binding,
                                    pca=dict(u=u.tolist(), eigenvalue=eigenvalue, n=pca.n),
                                    zero_replay=[s["case_id"] for s in parent["smoke"]],
                                    k44_rms=k44_rms, scales=scales, rows=rows))
        print(f"RMS K-44 в тех же координатах: {k44_rms}\nСохранено {out}")
    finally:
        card.close()


def run_pairs(sigma, probe, path, sim, io, decoder, archive, by_id, *, extend=False):
    """Дозаписывает по сцене, при досборе переиспользует готовые первые 24."""
    import k36_protocol as pc

    if str(sigma) not in probe["scales"]:
        raise SystemExit("сначала проверь этот sigma в техническом прогоне")
    header = dict(probe_sha256=k44.sha256(path), sigma=sigma, n_per_task=PREVIEW_PER_TASK)
    preview_path = path.with_name(f"pairs_{path.stem}.json")
    cohorts = {t: [s for s in probe["train"] if s["task"] == t] for t in k44.TASKS}
    preview_jobs = [s for cohort in cohorts.values() for s in cohort[:PREVIEW_PER_TASK]]
    preview_rows = {}
    if extend:
        preview = pc.load_json(preview_path)
        if (any(preview.get(k) != v for k, v in header.items())
                or set(preview["rows"]) != {s["eid"] for s in preview_jobs}):
            raise SystemExit(f"{preview_path}: нужны все первые 24 сцены этой пробы и sigma")
        preview_rows = preview["rows"]
        header.update(n_per_task=k44.PER_TASK, preview_sha256=k44.sha256(preview_path))
        jobs, path = probe["train"], path.with_name(f"train_{path.stem}.json")
    else:
        jobs, path = preview_jobs, preview_path
    report = pc.load_json(path) if path.exists() else dict(header, rows=preview_rows.copy())
    if any(report.get(k) != v for k, v in header.items()):
        raise SystemExit(f"{path}: уже закреплены другая проба или sigma")
    planned = {s["eid"]: s for s in jobs}
    for eid, row in report["rows"].items():
        s = planned.get(eid)
        if (s is None or any(row.get(k) != s[k] for k in ("task", "tau", "active"))
                or row.get("keep") is not by_id[eid]["success"]
                or any(not isinstance(row.get(k), bool) for k in ("plus", "minus"))
                or (eid in preview_rows and row != preview_rows[eid])):
            raise SystemExit(f"{path}: данные {eid} ≠ закреплённой сцене или первым 24")
    if not preview_rows.keys() <= report["rows"].keys():
        raise SystemExit(f"{path}: отсутствует часть первых 24 сцен")
    print(f"Готово {len(report['rows'])}/{len(jobs)} сцен, sigma {sigma:g}", flush=True)
    u = np.asarray(probe["pca"]["u"], dtype=np.float32)
    for scene in jobs:
        eid = scene["eid"]
        if eid in report["rows"]:
            continue
        entry = by_id[eid]
        result = dict(task=scene["task"], tau=scene["tau"], active=scene["active"],
                      keep=entry["success"], plus=entry["success"], minus=entry["success"])
        if scene["active"]:
            result.update(roll_pair(sigma, u, sim, io, decoder, archive, scene, entry))
        report["rows"][eid] = result
        pc.save_json(str(path), report)
        print(f"{scene['case_id']}: KEEP {int(result['keep'])}, "
              f"+ {int(result['plus'])}, − {int(result['minus'])}", flush=True)
    rr = list(report["rows"].values())
    active = [r for r in rr if r["active"]]
    print(f"Активных {len(active)}/{len(jobs)}. Y+ ≠ Y−: "
          f"{sum(r['plus'] != r['minus'] for r in active)}. Дубли +/−: "
          f"{sum(r['duplicate_pair'] for r in active)}.")
    for branch in ("plus", "minus"):
        print(f"{branch} − KEEP: W {sum(r[branch] and not r['keep'] for r in rr)}, "
              f"L {sum(r['keep'] and not r[branch] for r in rr)}")
    if extend:
        for t in k44.TASKS:
            ar = [r for r in active if r["task"] == t]
            print(f"t{t}: активных {len(ar)}, провалов KEEP {sum(not r['keep'] for r in ar)}, "
                  f"Y+ ≠ Y− {sum(r['plus'] != r['minus'] for r in ar)}")
    print(f"Сохранено {path}")


def roll_pair(sigma, u, sim, io, decoder, archive, scene, entry):
    import k31_collect as collect

    actions, baseline, obs_hash, ep_no = bind_scene(sim, io, decoder, archive, scene, entry)
    keep = io.scale(zero_command(decoder, u, scene)[None])[0]
    e = perturbation(scene["case_id"])
    pair, (plus, minus) = matched_pair(decoder, u, sigma, e, io, keep)
    result = dict(e=e.tolist(), plus_keep=rms(plus, keep), minus_keep=rms(minus, keep),
                  plus_minus=rms(plus, minus), duplicate_pair=np.array_equal(plus, minus),
                  rollouts={})
    seen = [(keep, baseline["success"])]
    tau = scene["tau"]
    for name, codec, scaled in zip(("plus", "minus"), pair, (plus, minus)):
        same = next((y for cmd, y in seen if np.array_equal(cmd, scaled)), None)
        if same is not None:
            result[name] = same
            continue
        decoder.arm.episode = ep_no
        ep = collect.run_episode(sim, io, decoder.arm, scene["task"], scene["reset_id"],
                                 prefix=actions[:tau],
                                 fork=dict(tau=tau, hash=obs_hash, a_codec=codec))
        k = ep["calls"][0]["k"]
        if (any(ep[key] != baseline[key] for key in ("init_hash", "init_hash_full"))
                or not np.array_equal(ep["actions"][:tau], actions[:tau])
                or not np.array_equal(ep["actions"][tau:tau + k], scaled[:k])):
            raise SystemExit(f"{scene['eid']} {name}: раскатка не воспроизвела протокол")
        result[name] = ep["success"]
        result["rollouts"][name] = dict(physical=ep["physical"],
                                        heavy=sum(not c["forced"] for c in ep["calls"]),
                                        action_sha1=ep["actions_sha1"])
        seen.append((scaled, ep["success"]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--sigma", type=float, nargs="+", help="сетка для RMS без исходов альтернатив")
    mode.add_argument("--pairs-sigma", type=float, help="48 раскаток или меньше на 24 train-сценах")
    parser.add_argument("--extend-train", action="store_true",
                        help="дособрать закреплённый train до 96 сцен с тем же sigma")
    args = parser.parse_args()
    if args.extend_train and args.pairs_sigma is None:
        parser.error("--extend-train используется с --pairs-sigma")
    sigmas = args.sigma if args.sigma is not None else [args.pairs_sigma]
    if not np.isfinite(sigmas).all() or min(sigmas) <= 0 or len(set(sigmas)) != len(sigmas):
        parser.error("требуются разные, конечные и положительные значения sigma")
    run_probe(args)


if __name__ == "__main__":
    main()
