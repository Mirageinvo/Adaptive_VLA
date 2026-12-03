#!/usr/bin/env python3
"""K-48: парный пилот T32 и четырёх вариантов обратной связи."""

import argparse
from copy import deepcopy
from pathlib import Path
import socket

import numpy as np
import torch

import k15h_analyze as paired
import k31_collect as col
import k33_bank as bank
import k33_protocol as p33
import k36_harness as kh
import k36_protocol as pc
import k37_confirm as kcf
from k40b_eval_base import Card, PREV, MANIFEST, file_hash_ok
import k48_feedback as fb
import k48_train as train


SPACE, DEV = 48, 2
TASK = train.TASK
POLICIES = ("T32", *fb.VARIANTS)
OUT, DATA = train.OUT / "pilot", train.DATA / "pilot"
BANK = str(DATA / "bank")
BOOT = dict(boot_n=10000, boot_seed=48013)
PREVIOUS = (*PREV, MANIFEST, "reports/k42/recovery/v1/bank_manifest.json",
            "reports/k43/handoff/v1/pilot/bank_manifest.json",
            "reports/k47/haar/v1/pilot/plan.json")


def code_shas():
    files = ("k48_eval.py", "k33_bank.py", "k36_bank.py", "k36_harness.py",
             "k40b_eval_base.py", "k15h_analyze.py")
    return train.code_shas() | {f: kcf.sha256(Path(__file__).with_name(f)) for f in files}


def read_heads(prep):
    report = pc.load_json(train.REPORT)
    if report["checkpoint_sha256"] != kcf.sha256(train.CHECKPOINT):
        raise SystemExit("чекпойнт K-48 изменился после обучения")
    saved = torch.load(train.CHECKPOINT, map_location="cpu", weights_only=True)
    inp = saved["inputs"]
    if (inp != report["inputs"] or inp["protocol"] != train.PROTOCOL
            or inp["provenance"]["source"] != train.source_ids(prep)
            or inp["provenance"]["code"] != train.code_shas()
            or set(saved["heads"]) != set(fb.VARIANTS)
            or not all(0 < h and lo < hi for h, lo, hi in zip(inp["half"], inp["lower"], inp["upper"]))):
        raise SystemExit("чекпойнт K-48 не соответствует источнику T32 или отчёту")
    heads = {}
    for name in fb.VARIANTS:
        head = fb.Head(saved["features"])
        head.load_state_dict(saved["heads"][name])
        if (not all(torch.isfinite(v).all() for v in head.state_dict().values())
                or not torch.all(head.std > 0)):
            raise SystemExit(f"{name}: повреждены веса или нормировка")
        heads[name] = head.eval().requires_grad_(False)
    return inp, heads


def previous_cases(excluded):
    sigs, seeds = set(excluded["sig"]), set(excluded["seed"])
    checked, missing = {}, []
    for name in PREVIOUS:
        if not Path(name).exists():
            missing.append(name)
            continue
        manifest = pc.load_json(name)
        if manifest.get("space") == SPACE:
            raise SystemExit(f"место банка {SPACE} уже занято в {name}")
        files = {f: h for f, h in manifest["files"].items()
                 if Path(f).suffix == ".npz" and "bank" in Path(f).parts}
        for path, sha in files.items():
            if not Path(path).exists() or not file_hash_ok(path, sha):
                raise SystemExit(f"{path}: файл прежнего банка отсутствует или изменён")
            with np.load(path, allow_pickle=False) as z:
                sigs.update(z["sig"].tolist())
                seeds.update(z["seed"].tolist())
        checked[name] = kcf.sha256(name)
    # K-33 встречается и на хостах, куда переносили только файл задачи.
    for space in bank.SPACES:
        path = bank.task_path(space, TASK)
        if Path(path).exists():
            with np.load(path, allow_pickle=False) as z:
                sigs.update(z["sig"].tolist())
                seeds.update(z["seed"].tolist())
            checked[path] = kcf.sha256(path)
    return sigs, seeds, checked, missing


def build_bank(n, workers, excluded):
    seen, seeds, checked, missing = previous_cases(excluded)
    official = set(bank.official_joint_sigs(TASK))
    candidates = []
    with p33.pool(workers) as pool:
        for start in range(0, 480, 12):
            batch = pool.map(bank._gen_job, [(SPACE, TASK, i) for i in range(start, start + 12)])
            for candidate in batch:
                if candidate["seed"] in seeds:
                    continue
                seeds.add(candidate["seed"])
                candidates.append(candidate)
            cases, _ = bank.select(candidates, n + DEV, set(seen), official)
            if len(cases) == n + DEV:
                break
        else:
            raise SystemExit(f"допустимых сцен {len(cases)}/{n + DEV}")
        meta = cases[0]["meta"]
        if any(c["meta"] != meta for c in cases):
            raise SystemExit("сцены банка имеют разные модели среды")
        replay = pool.map(bank._replay_job, [(SPACE, TASK, c, meta) for c in cases])
    scenes = []
    for i, (c, r) in enumerate(zip(cases, replay)):
        if (not r["ok"] or r["case_id"] != c["case_id"] or not r["finite"] or r["success"] or r["done"]
                or any(c[k] != r[k] for k in ("init_hash", "init_hash_full"))):
            raise SystemExit(f"{c['case_id']}: холодный повтор не пройден")
        scenes.append({k: c[k] for k in ("case_id", "init_hash", "init_hash_full", "seed")} |
                      dict(pos=i, dev=i >= n))
    path = bank.save_task(SPACE, TASK, cases, meta, BANK)
    return path, scenes, checked, missing


def prepare(args):
    lock = kcf.Lock(str(OUT / ".prepare.lock"), "банк K-48", kcf.Busy)
    try:
        path = OUT / "plan.json"
        if path.exists():
            plan = load_plan()
            if args.scenes != plan["n"]:
                raise SystemExit("план уже закреплён на другом числе сцен")
        else:
            inp, _ = read_heads(pc.load_prepare())
            bank_path, scenes, checked, missing = build_bank(args.scenes, args.workers, inp["excluded_c2"])
            files = {str(f): kcf.sha256(f) for f in (bank_path, train.CHECKPOINT, train.REPORT)}
            plan = dict(protocol=train.PROTOCOL, code=code_shas(), space=SPACE, task=TASK,
                        environment=col.ENV, policies=list(POLICIES), n=args.scenes, scenes=scenes,
                        files=files, source=inp["provenance"]["source"],
                        previous_manifests=checked, missing_previous_manifests=missing)
            plan["sha256"] = kcf.canon_sha(plan)
            pc.save_json(str(path), plan)
        print(f"{path} SHA {plan['sha256']}, {plan['n']} сцен и {DEV} smoke")
        if plan["missing_previous_manifests"]:
            print("На хосте отсутствуют манифесты " + ", ".join(plan["missing_previous_manifests"]))
    finally:
        lock.release()


def load_plan():
    plan = train.checked_json(OUT / "plan.json")
    scenes = plan["scenes"]
    if (plan["code"] != code_shas() or plan["environment"] != col.ENV or plan["space"] != SPACE
            or plan["task"] != TASK or plan["policies"] != list(POLICIES)
            or len(scenes) != plan["n"] + DEV or len({s["case_id"] for s in scenes}) != len(scenes)
            or any(s["pos"] != i or s["dev"] != (i >= plan["n"]) for i, s in enumerate(scenes))
            or any(kcf.sha256(p) != sha for p, sha in plan["files"].items())):
        raise SystemExit("план, банк, код или веса K-48 изменились")
    return plan


def resources(card, plan):
    prep = pc.load_prepare()
    if train.source_ids(prep) != plan["source"]:
        raise SystemExit("источник T32_s0 отличается от плана")
    inp, heads = read_heads(prep)
    card.kcf.bind_device(torch, card.idx, card.g)
    sim = card.sim(SPACE, BANK)
    source, base = card.source(prep, train.SEED)
    io = source["io"]
    if (not np.array_equal(io.inp.max_act_q, plan["source"]["scale_q"])
            or any(v.tolist() != inp[k] for v, k in zip(fb.bounds(base), ("half", "lower", "upper")))):
        raise SystemExit("масштаб или границы команды не соответствуют обучению K-48")
    return sim, io, base, fb.ContextArm(base), {k: v.to(card.device) for k, v in heads.items()}


def rollout(sim, io, agent, scene):
    ep = col.run_episode(sim, io, agent, TASK, scene["pos"])
    if any(ep[k] != scene[k] for k in ("init_hash", "init_hash_full")):
        raise SystemExit(f"{scene['case_id']}: начальное наблюдение отличается от банка")
    calls = ep["calls"]
    stats = dict(summary={k: ep[k] for k in kh.SUMMARY}, seconds=ep["seconds"],
                 heavy_calls=len(calls), changed_chunks=0, squared_shift=0.0, probe=None)
    if isinstance(agent, fb.FeedbackArm):
        saved = io.io.scale(np.stack([c["rec"]["keep"] for c in calls]))
        for base, call in zip(saved, calls):
            t, k = call["tau"], call["k"]
            diff = ep["actions"][t:t + k, :6] - base[:k, :6]
            stats["changed_chunks"] += int(np.any(diff != 0))
            stats["squared_shift"] += float(np.square(diff, dtype=np.float64).sum())
        if agent.probe:
            stats["probe"] = {key: sum(c["rec"]["probe"][key] for c in calls)
                              for key in ("T_keep", "P_keep", "T_P", "scalars")}
    return ep, stats


def admission_path(card):
    return OUT / "smoke" / f"{socket.gethostname()}__{card.g['uuid']}.json"


def smoke(args):
    plan = load_plan()
    card = Card(args.device)
    try:
        path = admission_path(card)
        pc.save_json(str(path), dict(plan=plan["sha256"], admitted=False))
        sim, io, base, adapter, heads = resources(card, plan)
        history_io = fb.HistoryIO(io)
        zero = deepcopy(heads["T_cmd"])
        with torch.no_grad():
            zero.net[-1].weight.zero_()
            zero.net[-1].bias.zero_()
        rows = []
        for scene in (s for s in plan["scenes"] if s["dev"]):
            ref, _ = rollout(sim, io, base, scene)
            for variant in ("T_response", "P_response"):
                agent = fb.FeedbackArm(adapter, history_io, zero, variant)
                ep, _ = rollout(sim, history_io, agent, scene)
                if (ep["actions"].tobytes() != ref["actions"].tobytes()
                        or any(ep[k] != ref[k] for k in kh.SUMMARY)
                        or len(ep["calls"]) != len(ref["calls"])):
                    raise SystemExit(f"{scene['case_id']} {variant}: нулевая голова изменила эпизод")
            for variant, head in heads.items():
                agent = fb.FeedbackArm(adapter, history_io, head, variant, probe=variant == "T_response")
                _, stats = rollout(sim, history_io, agent, scene)
                rows.append(dict(stats, case_id=scene["case_id"], policy=variant))
                print(f"{scene['case_id']} {variant}: изменено "
                      f"{stats['changed_chunks']}/{stats['heavy_calls']} чанков", flush=True)
        probe = [r["probe"] for r in rows if r["probe"] is not None]
        n = sum(p["scalars"] for p in probe)
        rms = {k: (sum(p[k] for p in probe) / n) ** 0.5 for k in ("T_keep", "P_keep", "T_P")}
        active = {v: sum(r["changed_chunks"] for r in rows if r["policy"] == v) for v in fb.VARIANTS}
        admitted = any(active.values())
        pc.save_json(str(path), dict(plan=plan["sha256"], admitted=admitted, rows=rows,
                                    matched_correction_rms=rms, changed_chunks=active,
                                    env=card.kcf.env_versions()))
        print(f"Одинаковая поправка узла, RMS фактических команд {rms}")
        if not admitted:
            raise SystemExit(f"{path}: все головы воспроизвели команды T32 на сценах smoke")
        print(f"Допуск {path}")
    finally:
        card.close()


def result_path(scene, name):
    return DATA / "episodes" / scene["case_id"] / f"{name}.json"


def read_result(path, plan, scene, name):
    row = pc.load_json(path)
    s = row["summary"]
    if (row["plan"] != plan["sha256"] or row["policy"] != name or row["case_id"] != scene["case_id"]
            or kh.summary_problems({"phys": s["physical"]}, s, s["steps"])
            or any(s[k] != scene[k] for k in ("init_hash", "init_hash_full"))
            or row["heavy_calls"] != (s["steps"] + col.N8 - 1) // col.N8
            or not 0 <= row["changed_chunks"] <= row["heavy_calls"]
            or not np.isfinite(row["squared_shift"]) or row["squared_shift"] < 0):
        raise SystemExit(f"{path}: результат не соответствует плану")
    return row


def collect(args):
    plan = load_plan()
    scenes = [s for s in plan["scenes"] if not s["dev"]]
    lock = kcf.Lock(str(DATA / ".collect.lock"), "сбор K-48", kcf.Busy)
    try:
        card = Card(args.device)
        try:
            path = admission_path(card)
            permit = pc.load_json(path) if path.is_file() else {}
            if (not permit.get("admitted") or permit["plan"] != plan["sha256"]
                    or permit["env"] != card.kcf.env_versions()):
                raise SystemExit("нужен успешный smoke этого плана на этой карте")
            sim, io, base, adapter, heads = resources(card, plan)
            history_io = fb.HistoryIO(io)
            agents = {"T32": base} | {k: fb.FeedbackArm(adapter, history_io, head, k) for k, head in heads.items()}
            total = len(scenes) * len(POLICIES)
            for i, scene in enumerate(scenes):
                for j, name in enumerate(POLICIES, 1):
                    path = result_path(scene, name)
                    if path.exists():
                        row = read_result(path, plan, scene, name)
                    else:
                        _, row = rollout(sim, io if name == "T32" else history_io, agents[name], scene)
                        row.update(plan=plan["sha256"], policy=name, case_id=scene["case_id"])
                        pc.save_json(str(path), row)
                    print(f"{i * len(POLICIES) + j}/{total} {scene['case_id']} {name}: "
                          f"успех {int(row['summary']['success'])}", flush=True)
        finally:
            card.close()
    finally:
        lock.release()


def interaction(outcomes, states):
    t = {s: int(outcomes["T_response"][s]) - int(outcomes["T_cmd"][s]) for s in states}
    p = {s: int(outcomes["P_response"][s]) - int(outcomes["P_cmd"][s]) for s in states}
    return dict(delta=paired.equal_weight(t, states) - paired.equal_weight(p, states),
                ci95=paired.bootstrap_diff(t, p, states, n=BOOT["boot_n"], seed=BOOT["boot_seed"]))


def analyze(args):
    plan = load_plan()
    scenes = [s for s in plan["scenes"] if not s["dev"]]
    paths = [result_path(s, name) for s in scenes for name in POLICIES]
    done = sum(p.is_file() for p in paths)
    if done != len(paths):
        raise SystemExit(f"готово {done}/{len(paths)} эпизодов")
    rows = {name: {(TASK, s["case_id"]): read_result(result_path(s, name), plan, s, name)
                   for s in scenes} for name in POLICIES}
    outcomes = {name: {s: r["summary"]["success"] for s, r in v.items()} for name, v in rows.items()}
    states = sorted(outcomes["T32"])
    pairs = [(v, "T32") for v in fb.VARIANTS] + [
             ("T_response", "T_cmd"), ("P_response", "P_cmd"),
             ("T_response", "P_response"), ("T_cmd", "P_cmd")]
    comparisons = {}
    for left, right in pairs:
        res = paired.compare(outcomes[left], outcomes[right], states, **BOOT)
        res["net"] = res["gain"] - res["loss"]
        comparisons[f"{left} − {right}"] = res
        print(f"{left} − {right}, W/L/D {res['gain']}/{res['loss']}/{res['net']:+d}, "
              f"ΔSR {100 * res['d_sr_equal_weight']:+.1f} п.п.")
    effect = interaction(outcomes, states)
    result = dict(plan=plan["sha256"], scenes=len(states), comparisons=comparisons, interaction=effect,
                  sr={v: paired.equal_weight(outcomes[v], states) for v in POLICIES}, metrics={})
    for name, v in rows.items():
        episodes = list(v.values())
        n = 6 * sum(r["summary"]["steps"] for r in episodes)
        result["metrics"][name] = dict(executed_shift_rms=(sum(r["squared_shift"] for r in episodes) / n) ** 0.5,
                                       heavy_calls=sum(r["heavy_calls"] for r in episodes),
                                       changed_chunks=sum(r["changed_chunks"] for r in episodes),
                                       seconds=sum(r["seconds"] for r in episodes))
    lo, hi = (100 * x for x in effect["ci95"])
    print(f"Дополнительный вклад реакции через T, {100 * effect['delta']:+.1f} п.п. "
          f"95% [{lo:+.1f}; {hi:+.1f}]")
    path = OUT / "analysis.json"
    pc.save_json(str(path), result)
    print(f"Сохранено {path}")


def selftest(_args):
    from tempfile import TemporaryDirectory

    import k21_model as model
    import k25_model
    import k29_model
    import k31_readout
    import k32_operator as op
    from k32_policy import Arm

    torch.manual_seed(4800)
    m = k29_model.build(torch)
    mod = k25_model.build(torch)["K25"](model.fake_bar(torch), -np.ones(6), np.ones(6), seed=0).eval()
    with torch.no_grad():
        for p in (*mod.readout.parameters(), *mod.cond.parameters()):
            p.add_(0.1 * torch.randn_like(p))
    dec = m["Decoder"](mod).freeze()

    def actor(x):
        return x.new_tensor([[0, 1, 0]]), x.new_full((1, 3, 6), 0.4)

    class ToyIO(col.FakeIO):
        def prep(self, obs, desc, task):
            return model.fake_batch(torch, B=1, seed=4), 1, np.zeros((1, 8))

    class ToySim(col.FakeSim):
        def _obs(self):
            obs = super()._obs()
            obs["state"][0, 2] = self.x
            obs["state"][0, -1] = 1.0
            return obs

    io = ToyIO()
    base = Arm(torch, mod, dec, m, kind="T", seed=0, actor=actor)
    observed = fb.ContextArm(base)
    init = 0
    observed.begin(TASK, init)
    initial = ToySim().reset(TASK, [init])
    keep, rec = observed.decide(*io.prep(initial, "toy", TASK), 0)
    context = {k: v[None] for k, v in observed.context(keep, rec).items()}
    half, lo, hi = fb.bounds(observed)
    vector = torch.full((1, 6), 0.01)
    t = fb.compose(dec, context, vector, "T", half, lo, hi)
    p = fb.compose(dec, context, vector, "P", half, lo, hi)
    assert not torch.equal(t, p)
    scale = context["weights"].sum(-1).square().mean().sqrt().clamp_min(op.C_FLOOR)
    edit = k31_readout.build(torch)["edited"]
    e_actor = (op.ALPHA * np.tanh(rec["eta"].astype(np.float64)) / rec["c"][1]).astype(np.float32)
    updated = edit(dec, observed.F, observed.ref, ["mid"], [rec["path"][1]],
                   e_actor[None] + (vector / scale).numpy())
    old = observed.edited["Zhat"][:, :col.N8]
    new = updated["Zhat"][:, :col.N8]
    latent = context["latent"]
    expected = context["keep"][..., :6] + half * (torch.tanh(latent + (new - old) / half) - torch.tanh(latent))
    torch.testing.assert_close(t[..., :6], expected, atol=3e-7, rtol=0)

    sim = ToySim(thr=1e6, flicker_at=col.ENV["waiting_steps"] + 27)
    ref = col.run_episode(sim, io, base, TASK, init)
    head = fb.Head(context["features"].shape[-1])
    history_io = fb.HistoryIO(io)
    for variant in fb.VARIANTS:
        arm = fb.FeedbackArm(observed, history_io, head, variant, probe=variant == "T_response")
        result = col.run_episode(sim, history_io, arm, TASK, init)
        assert result["steps"] == 27 and not col.continuation_problems(ref, result, tau=0)
        assert all(np.array_equal(a["rec"]["path"], b["rec"]["path"])
                   and np.array_equal(a["rec"]["eta"], b["rec"]["eta"])
                   for a, b in zip(ref["calls"], result["calls"]))
    assert history_io.actions.shape == (3, 7) and history_io.past[-1] == 1
    assert np.array_equal(history_io.past[:fb.COMMAND_DIM], ref["actions"][16:24].ravel())

    state = initial["state"][0].copy()
    later = state.copy()
    later[2] += 0.1
    later[5:9] = fb.Rotation.from_rotvec([0.0, 0.0, 0.25]).as_quat()
    hist = fb.trajectory_history(dict(state=later[None], actions=ref["actions"], elapsed=np.array([8])), state)
    np.testing.assert_allclose(hist[0, fb.COMMAND_DIM:], [0.1, 0, 0, 0, 0, 0.25, 0, 1], atol=1e-7)
    changed = hist.copy()
    changed[:, fb.COMMAND_DIM] = 0.3
    with torch.no_grad():
        head.net[-1].weight.normal_(std=0.1)
    a, b = torch.as_tensor(hist), torch.as_tensor(changed)
    assert torch.equal(head(context["features"], a, False), head(context["features"], b, False))
    assert not torch.equal(head(context["features"], a, True), head(context["features"], b, True))

    archived = keep.copy()
    archived[0, 0] += 0.1
    keep_shard = {key: value.copy() for key, value in initial.items()}
    keep_shard.update(a_codec=archived[None], elapsed=np.array([0]), k=np.array([col.N8]),
                      actions=io.scale(archived))
    cached, drift = train.cache_example(observed, io, dict(role="keep", before_fork=None), keep_shard)
    assert np.array_equal(cached["target"][0], archived) and drift["changed"] == 1
    np.testing.assert_allclose(drift["max_abs"], 0.1, atol=1e-7)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "keep.npz"
        train.save_context(path, dict(role="keep"), cached)
        meta, loaded = train.read_context(path)
        assert meta == dict(role="keep") and np.array_equal(loaded["target"], cached["target"])
        with np.load(path, allow_pickle=False) as archive:
            modified = dict(archive)
        modified["target"][0, 0, 0] += 0.5
        np.savez_compressed(path, **modified)
        try:
            train.read_context(path)
        except SystemExit as exc:
            assert "контрольная сумма" in str(exc)
        else:
            raise AssertionError("изменённая цель в кэше прошла проверку")

    arrays = {k: v.detach().numpy().repeat(8, axis=0) for k, v in context.items()}
    target = arrays["keep"].copy()
    target[2:4, :, 0] += 0.02
    target[6:, :, 0] += 0.02
    arrays.update(target=target, history=np.repeat(hist, 8, axis=0), k=np.repeat(8, 8))
    examples = [dict(split=split, role=role, case_id=f"{split}_{role}", start=2 * i, stop=2 * i + 2)
                for i, (split, role) in enumerate([(s, r) for s in ("train", "val") for r in ("keep", "rescue")])]
    meta = dict(half=half.tolist(), lower=lo.tolist(), upper=hi.tolist(), examples=examples)
    train.validate_arrays(arrays, 8)
    cached_decoder = train.load_decoder(train.decoder_state(dec), meta, "cpu")
    torch.testing.assert_close(t, fb.compose(cached_decoder, context, vector, "T", half, lo, hi))
    models, _ = train.fit(meta, arrays, cached_decoder, "cpu", 3)
    assert all(v["net.4.weight"].count_nonzero() > 0 for v in models.values())
    assert all(p.grad is None for p in cached_decoder.readout.parameters())
    states = [(TASK, case) for case in range(2)]
    outcomes = {v: {s: v == "T_response" for s in states} for v in fb.VARIANTS}
    assert interaction(outcomes, states) == dict(delta=1.0, ci95=[1.0, 1.0])
    print("Самопроверки K-48 пройдены: T/P, нулевая голова, история, общий кэш и обучение.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("prepare")
    cmd.add_argument("--scenes", type=train.positive, default=32)
    cmd.add_argument("--workers", type=train.positive, default=2)
    cmd.set_defaults(handler=prepare)
    for name, handler in (("smoke", smoke), ("collect", collect)):
        cmd = sub.add_parser(name)
        cmd.add_argument("--device", required=True)
        cmd.set_defaults(handler=handler)
    sub.add_parser("analyze").set_defaults(handler=analyze)
    sub.add_parser("selftest").set_defaults(handler=selftest)
    args = p.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
