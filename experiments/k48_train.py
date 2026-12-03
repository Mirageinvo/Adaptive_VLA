#!/usr/bin/env python3
"""K-48: переносимый набор K-46, общий кэш T32 и обучение четырёх голов."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

import k29_model
import k31_collect as col
import k33_bank as bank
import k36_protocol as pc
import k37_confirm as kcf
import k48_feedback as fb
from k40b_eval_base import Card


PROTOCOL = "k48-feedback-v1"
TASK, SEED = 8, 0
DATA = Path("data/k48/feedback/v1")
OUT = Path("reports/k48/feedback/v1")
BUNDLE = DATA / "bundle"
CACHE = DATA / "context.npz"
DECODER = DATA / "decoder.pt"
CHECKPOINT = DATA / "heads.pt"
REPORT = OUT / "train.json"
TARGET_KEYS = ("elapsed", "k", "a_codec", "actions", "obs_hash")


def code_shas():
    files = ("k48_feedback.py", "k48_train.py", "k29_model.py", "k25_readout.py",
             "k21_tree.py", "k32_policy.py", "k31_readout.py", "k32_operator.py",
             "k29_policy.py", "k31_collect.py")
    return {f: kcf.sha256(Path(__file__).with_name(f)) for f in files}


def checked_json(path):
    doc = pc.load_json(path)
    if doc.get("protocol") != PROTOCOL or doc.get("sha256") != kcf.canon_sha(
            {k: v for k, v in doc.items() if k != "sha256"}):
        raise SystemExit(f"{path}: манифест K-48 повреждён")
    return doc


def save_torch(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def source_ids(prep):
    base = pc.load_json(prep["placement"]["k32_base"]["path"])
    for path, key in (("data/pos_offset_table.json", "offset_table_sha1"),
                      ("third_party/actioncodec/config/eval/bar.yaml", "harness_cfg_sha1")):
        if pc.sha(path) != base[key]:
            raise SystemExit(f"{path}: вход препроцессора отличается от подготовки K-32")
    seed = prep["k32"]["seeds"][str(SEED)]
    return dict(k36_prepare_sha1=prep["sha1"], actor_hash=seed["T"]["actor_hash"],
                source_weights_hash=seed["source"]["weights_hash"], scale_q=prep["k32_plan"]["scale_q"])


def read_example(path, row, scale_q):
    import k46_selfroll as pilot
    from k29_policy import scale_exec

    if kcf.sha256(path) != row["sha256"]:
        raise SystemExit(f"{path}: SHA шарда K-46 изменился")
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        a = {key: z[key] for key in (*pilot.OBS, *TARGET_KEYS)}
    n = row["chunks"]
    if (meta["case_id"] != row["case_id"] or not meta["summary"]["success"]
            or meta["chunks"] != n or not n or a["elapsed"].shape != (n,)
            or a["k"].shape != (n,) or a["obs_hash"].shape != (n,)
            or a["a_codec"].shape != (n, col.N8, 7)
            or a["actions"].shape != (meta["summary"]["steps"], 7)
            or any(len(a[key]) != n for key in pilot.OBS)
            or a["a_codec"].dtype != np.float32 or a["actions"].dtype != np.float32
            or not np.isfinite(a["a_codec"]).all() or not np.isfinite(a["actions"]).all()
            or a["elapsed"].dtype.kind not in "iu" or a["k"].dtype.kind not in "iu"
            or col.actions_sha(a["actions"]) != meta["summary"]["actions_sha1"]):
        raise SystemExit(f"{path}: повреждён учебный пример")
    tau = row["tau"] if row["role"] == "rescue" else 0
    if row["role"] == "rescue" and (meta["tau"] != tau or meta["replica"] != row["replica"]
                                   or meta["plan"] != row["plan"]):
        raise SystemExit(f"{path}: спасение относится к другой реплике или плану")
    pilot.check_commands(a, lambda x: scale_exec(x, np.asarray(scale_q)), tau, len(a["actions"]))
    for i, h in enumerate(a["obs_hash"]):
        if col.obs_hash({k: a[k][i:i + 1] for k in pilot.OBS}) != h:
            raise SystemExit(f"{path}: кадр {i} не совпал с хешем")
    return meta, a


def fork_history(sim, scene, actions, summary, fork_hash):
    from k39_cache import Replay

    rp = Replay(sim, SimpleNamespace(seed=bank.seed_all), TASK, scene["reset_id"])
    if (rp.ih[0][0], rp.ih[1][0]) != (summary["init_hash"], summary["init_hash_full"]):
        raise SystemExit(f"{scene['case_id']}: начальное состояние отличается от K-46")
    tau = scene["tau"]
    if tau < col.N8 or len(actions) < tau:
        raise SystemExit(f"{scene['case_id']}: неполный префикс")
    for t, action in enumerate(actions[:tau]):
        if t == tau - col.N8:
            previous = rp.obs["state"][0].copy()
        rp.step(action)
    if rp.done_step >= 0 or col.obs_hash(rp.obs) != fork_hash:
        raise SystemExit(f"{scene['case_id']}: развилка K-46 не воспроизвелась")
    return previous.tolist()


def pack(args):
    import k36_bank
    import k37_bank as c2
    import k46_selfroll as pilot
    import k46_selfroll_data as data46
    import k46_selfroll_expand as expand

    path = args.bundle / "manifest.json"
    lock = kcf.Lock(str(args.bundle / ".pack.lock"), "переносимый набор K-48", kcf.Busy)
    try:
        plan, parent = data46.load_plan()
        ext, _, _ = expand.load_plans()
        prep = pilot.load_inputs(parent)
        input_path = data46.OUT / "dataset.json"
        ds = pc.load_json(input_path)
        expected = [*plan["rescue"], *(data46.keep_example(data46.keep_path(s), plan, parent, s)
                                        for s in plan["keep"])]
        if (ds.get("protocol") != data46.PROTOCOL or ds["plan"] != plan["sha256"]
                or ds["task"] != TASK or ds["scale_q"] != plan["scale_q"]
                or ds["examples"] != expected):
            raise SystemExit("dataset.json не соответствует проверенным примерам K-46")
        input_sha = kcf.sha256(input_path)
        if path.exists():
            saved = checked_json(path)
            if saved["dataset_sha256"] != input_sha:
                raise SystemExit(f"{path}: уже закреплён другой набор K-46")
            for row in saved["examples"]:
                if kcf.sha256(args.bundle / row["file"]) != row["sha256"]:
                    raise SystemExit(f"{row['file']}: повреждена копия шарда")
            print(f"{path} SHA {saved['sha256']}")
            return
        c2_path = bank.task_path(c2.SPACE, TASK, c2.BANK_DIR)
        bank_sha = pc.load_json(c2.MANIFEST)["files"][c2_path]
        if kcf.sha256(c2_path) != bank_sha:
            raise SystemExit("банк c2 отличается от манифеста")
        with np.load(c2_path, allow_pickle=False) as z:
            excluded = dict(sig=z["sig"].tolist(), seed=z["seed"].tolist())
        scenes = {s["case_id"]: s for s in (*parent["pilot"], *ext["scenes"])}
        sim = k36_bank.BankSim("bank", c2.SPACE, bank_dir=c2.BANK_DIR)
        prefixes, rows = {}, []
        try:
            for row in expected:
                shard = Path(row["shard"])
                case = row["case_id"]
                meta, a = read_example(shard, row, ds["scale_q"])
                if row["role"] == "rescue":
                    tau = row["tau"]
                    identity = (col.actions_sha(a["actions"][:tau]), meta["fork_hash"])
                    if case not in prefixes:
                        previous = fork_history(sim, scenes[case], a["actions"], meta["summary"], identity[1])
                        prefixes[case] = identity, previous
                        print(f"{case}: история на tau={tau} воспроизведена", flush=True)
                    if prefixes[case][0] != identity or a["obs_hash"][0] != identity[1]:
                        raise SystemExit(f"{case}: реплики расходятся до развилки")
                file = f"shards/{case}_{shard.stem}.npz"
                dest = args.bundle / file
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists() or kcf.sha256(dest) != row["sha256"]:
                    tmp = dest.with_suffix(".tmp")
                    shutil.copyfile(shard, tmp)
                    if kcf.sha256(tmp) != row["sha256"]:
                        raise SystemExit(f"{shard}: исходный шард изменился при копировании")
                    tmp.replace(dest)
                rows.append(dict(row, file=file, before_fork=prefixes[case][1] if case in prefixes else None))
        finally:
            kcf.close_sim(sim)
        doc = dict(protocol=PROTOCOL, source=source_ids(prep), dataset_sha256=input_sha,
                   k46_plan=plan["sha256"], examples=rows, excluded_c2=excluded, c2_bank_sha256=bank_sha)
        doc["sha256"] = kcf.canon_sha(doc)
        pc.save_json(str(path), doc)
        print(f"{path}: {len(rows)} траекторий, {len(prefixes)} историй префикса, SHA {doc['sha256']}")
    finally:
        lock.release()


def decoder_state(dec):
    return {"mlp": {k: v.detach().cpu() for k, v in dec.readout.mlp.state_dict().items()},
            "action": {k: v.detach().cpu() for k, v in dec.cond.A_a.state_dict().items()}}


def load_decoder(state, meta, device):
    import k21_tree
    import k25_readout

    hidden = state["action"]["weight"].shape[0]
    readout = k21_tree.build(torch)["Readout"](hidden, meta["lower"], meta["upper"])
    cond = k25_readout.build(torch)["CondModules"](hidden)
    readout.mlp.load_state_dict(state["mlp"])
    cond.A_a.load_state_dict(state["action"])
    return SimpleNamespace(readout=readout.to(device).eval().requires_grad_(False),
                           cond=cond.to(device).eval().requires_grad_(False))


def cache_example(arm, io, row, arrays):
    import k46_selfroll as pilot

    prior = row["before_fork"]
    past = fb.trajectory_history(arrays, None if prior is None else np.asarray(prior))
    arm.begin(TASK, 0)
    desc = io.task_desc(TASK)
    contexts = []
    for i, elapsed in enumerate(arrays["elapsed"]):
        obs = {k: arrays[k][i:i + 1] for k in pilot.OBS}
        batch, po, state = io.prep(obs, desc, TASK)
        arm.call = int(elapsed) // col.N8
        keep, rec = arm.decide(batch, po, state, int(elapsed))
        contexts.append({k: v.cpu().numpy() for k, v in arm.context(keep, rec).items()})
    a = {k: np.stack([c[k] for c in contexts]) for k in fb.CONTEXT}
    archived = arrays["a_codec"]
    drift = None
    if row["role"] == "keep":
        diff = np.abs(a["keep"] - archived)
        real = np.arange(col.N8)[None] < arrays["k"][:, None]
        drift = dict(max_abs=float(diff[real].max()),
                     changed=int(np.any((diff != 0) & real[..., None], axis=(1, 2)).sum()))
    return dict(a, history=past, target=archived, k=arrays["k"]), drift


def context_digest(meta, arrays):
    fields = {}
    for key, value in arrays.items():
        a = np.ascontiguousarray(value)
        fields[key] = (a.dtype.str, a.shape, hashlib.sha256(a.view(np.uint8)).hexdigest())
    return kcf.canon_sha(dict(meta=meta, arrays=fields))


def save_context(path, meta, arrays):
    import k46_selfroll as pilot

    pilot.save_shard(path, dict(meta, payload_sha256=context_digest(meta, arrays)), arrays)


def read_context(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        arrays = {k: z[k] for k in (*fb.CONTEXT, "history", "target", "k")}
    sha = meta.pop("payload_sha256", None)
    if sha != context_digest(meta, arrays):
        raise SystemExit(f"{path}: контрольная сумма данных кэша K-48 не совпала")
    return meta, arrays


def cache(args):
    bundle = checked_json(args.bundle / "manifest.json")
    prep = pc.load_prepare()
    if bundle["source"] != source_ids(prep):
        raise SystemExit("источник T32_s0 отличается от K-46")
    provenance = dict(bundle=bundle["sha256"], source=bundle["source"], code=code_shas())
    lock = kcf.Lock(str(DATA / ".cache.lock"), "кэш K-48", kcf.Busy)
    try:
        if CACHE.exists():
            meta, _ = load_cache()
            if meta["provenance"] != provenance:
                raise SystemExit("кэш K-48 закреплён на другом наборе")
            print(f"{CACHE}: готовый кэш")
            return
        card = Card(args.device)
        try:
            card.kcf.bind_device(torch, card.idx, card.g)
            source, base = card.source(prep, SEED)
            io, arm = source["io"], fb.ContextArm(base)
            if not np.array_equal(io.inp.max_act_q, bundle["source"]["scale_q"]):
                raise SystemExit("масштабирование T32 не совпало с K-46")
            lower, upper = [v.tolist() for v in fb.bounds(arm)[1:]]
            parts, offset, examples, keep_replay = [], 0, [], {}
            for i, row in enumerate(bundle["examples"], 1):
                path = DATA / "work" / row["file"]
                key = dict(provenance=provenance, example=row["sha256"])
                shard = args.bundle / row["file"]
                if path.exists():
                    if kcf.sha256(shard) != row["sha256"]:
                        raise SystemExit(f"{shard}: исходный шард изменился")
                    saved, arr = read_context(path)
                    if saved["input"] != key:
                        raise SystemExit(f"{path}: кэш относится к другому набору или коду")
                    drift = saved["keep_replay"]
                else:
                    _, a = read_example(shard, row, bundle["source"]["scale_q"])
                    arr, drift = cache_example(arm, io, row, a)
                    save_context(path, dict(input=key, keep_replay=drift), arr)
                if drift is not None:
                    keep_replay[row["case_id"]] = drift
                n = row["chunks"]
                validate_arrays(arr, n)
                examples.append({k: row[k] for k in ("case_id", "role", "split", "file")} |
                                dict(start=offset, stop=offset + n))
                offset += n
                parts.append(arr)
                print(f"{i}/{len(bundle['examples'])} {row['file']}: {n} чанков", flush=True)
            save_torch(DECODER, decoder_state(arm.dec))
            meta = dict(provenance=provenance, decoder_sha256=kcf.sha256(DECODER),
                        lower=lower, upper=upper, half=arm.half.tolist(),
                        examples=examples, excluded_c2=bundle["excluded_c2"], keep_replay=keep_replay)
            save_context(CACHE, meta, {k: np.concatenate([a[k] for a in parts]) for k in parts[0]})
            print(f"{CACHE}: {offset} чанков, SHA {kcf.sha256(CACHE)}")
            print(f"Архивный KEEP, изменено чанков {sum(r['changed'] for r in keep_replay.values())}, "
                  f"max |Δ| {max(r['max_abs'] for r in keep_replay.values()):.3g}")
        finally:
            card.close()
    finally:
        lock.release()


def validate_arrays(arr, n):
    hidden = arr["static"].shape[-1]
    shapes = dict(features=(hidden + 12 + col.N8 * 6,), keep=(col.N8, 7),
                  latent=(col.N8, 6), parent=(col.N8, 6), static=(2, hidden),
                  time=(2, col.N8, arr["time"].shape[-1]), weights=(col.N8, 2),
                  gates=(2,), history=(fb.HISTORY_DIM,), target=(col.N8, 7), k=())
    if (any(arr[k].shape != (n, *shape) or not np.isfinite(arr[k]).all()
            for k, shape in shapes.items())
            or arr["k"].dtype.kind not in "iu" or not np.all((arr["k"] > 0) & (arr["k"] <= col.N8))
            or not np.isin(arr["history"][:, -1], [0, 1]).all()):
        raise SystemExit("повреждены массивы кэша K-48")


def groups(meta, split):
    out = defaultdict(list)
    for row in meta["examples"]:
        if row["split"] == split:
            out[row["case_id"]].append(np.arange(row["start"], row["stop"]))
    return dict(sorted(out.items()))


def load_cache():
    meta, arr = read_context(CACHE)
    validate_arrays(arr, len(arr["k"]))
    index = [0] + [e["stop"] for e in meta["examples"]]
    if (not all(a < b for a, b in zip(index, index[1:]))
            or index[-1] != len(arr["k"]) or index[:-1] != [e["start"] for e in meta["examples"]]
            or set(groups(meta, "train")) & set(groups(meta, "val"))
            or any(not any((e["split"], e["role"]) == (s, r) for e in meta["examples"])
                   for s in ("train", "val") for r in ("keep", "rescue"))
            or meta["provenance"]["code"] != code_shas()
            or meta["decoder_sha256"] != kcf.sha256(DECODER)):
        raise SystemExit("кэш, сплит или readout K-48 изменились")
    return meta, arr


def fit(meta, arrays, dec, device, steps):
    train_cases, val_cases = (groups(meta, s) for s in ("train", "val"))
    weights = np.zeros(len(arrays["k"]), np.float64)
    for trajectories in train_cases.values():
        for i in trajectories:
            weights[i] = 1 / (len(trajectories) * len(i))
    x = np.concatenate((arrays["features"], arrays["history"][:, :-1]), axis=-1)
    mean = np.average(x, axis=0, weights=weights)
    std = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=weights)).clip(1e-4)
    arr = {k: torch.as_tensor(v, device=device) for k, v in arrays.items()}
    bounds = tuple(torch.as_tensor(meta[k], device=device) for k in ("half", "lower", "upper"))
    keep_weight = torch.arange(col.N8, device=device)[None] < arr["k"][:, None]
    role = {e["case_id"]: e["role"] for e in meta["examples"]}

    def predict(head, idx, variant):
        c = {k: arr[k][idx] for k in fb.CONTEXT}
        e = head(c["features"], arr["history"][idx], variant.endswith("_response"))
        return fb.compose(dec, c, e, variant[0], *bounds)[..., :6]

    def metrics(errors):
        per_case = {c: np.mean([errors[i].mean() for i in paths]) for c, paths in val_cases.items()}
        return {r: float(np.sqrt(np.mean([m for c, m in per_case.items() if role[c] == r])))
                for r in ("keep", "rescue")}

    def mse(prediction, idx):
        diff = (prediction - arr["target"][idx, :, :6]) / bounds[0]
        return (diff.square().mean(dim=-1) * keep_weight[idx]).sum(dim=-1) / arr["k"][idx]

    with torch.no_grad():
        start = torch.arange(len(weights), device=device)
        baseline = metrics(mse(arr["keep"][..., :6], start).cpu().numpy())
    models, results = {}, {}
    for variant in fb.VARIANTS:
        torch.manual_seed(4800)
        rng = np.random.default_rng(4800)
        head = fb.Head(arrays["features"].shape[1]).to(device)
        head.mean.copy_(torch.as_tensor(mean, device=device))
        head.std.copy_(torch.as_tensor(std, device=device))
        optim = torch.optim.AdamW(head.parameters(), lr=3e-4)
        for _ in range(steps):
            idx = np.array([rng.choice(paths[rng.integers(len(paths))]) for paths in train_cases.values()])
            i = torch.as_tensor(idx, device=device)
            prediction = predict(head, i, variant)
            diff = (prediction - arr["target"][i, :, :6]) / bounds[0]
            loss = F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=0.05, reduction="none")
            loss = ((loss.mean(dim=-1) * keep_weight[i]).sum(dim=-1) / arr["k"][i]).mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        with torch.no_grad():
            errors = np.empty(len(weights))
            for i in start.split(64):
                errors[i.cpu().numpy()] = mse(predict(head, i, variant), i).cpu().numpy()
            results[variant] = metrics(errors)
        models[variant] = {k: v.cpu() for k, v in head.state_dict().items()}
        if not all(torch.isfinite(v).all() for v in models[variant].values()):
            raise SystemExit(f"{variant}: неконечные веса")
        print(f"{variant}: val RMSE в долях half {results[variant]}", flush=True)
    return models, dict(baseline=baseline, variants=results, steps=steps,
                        features=arrays["features"].shape[1], parameters=sum(p.numel() for p in head.parameters()))


def train(args):
    k29_model.no_tf32(torch)
    lock = kcf.Lock(str(OUT / ".train.lock"), "обучение K-48", kcf.Busy)
    try:
        meta, arrays = load_cache()
        inp = dict(protocol=PROTOCOL, cache_sha256=kcf.sha256(CACHE), decoder_sha256=meta["decoder_sha256"],
                   provenance=meta["provenance"], excluded_c2=meta["excluded_c2"], steps=args.steps,
                   lower=meta["lower"], upper=meta["upper"], half=meta["half"], fit_device=args.device)
        if REPORT.exists():
            saved = pc.load_json(REPORT)
            if saved["inputs"] != inp or saved["checkpoint_sha256"] != kcf.sha256(CHECKPOINT):
                raise SystemExit("обучение K-48 уже закреплено на другом наборе или бюджете")
            print(f"{CHECKPOINT}: готовы все четыре головы")
            return
        state = torch.load(DECODER, map_location="cpu", weights_only=True)
        decoder = load_decoder(state, meta, args.device)
        models, metrics = fit(meta, arrays, decoder, args.device, args.steps)
        save_torch(CHECKPOINT, dict(inputs=inp, features=metrics["features"], heads=models))
        pc.save_json(str(REPORT), dict(inputs=inp, metrics=metrics, checkpoint_sha256=kcf.sha256(CHECKPOINT)))
        print(f"T32: {metrics['baseline']}. Сохранены {CHECKPOINT} и {REPORT}")
    finally:
        lock.release()


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("требуется положительное целое")
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name, handler in (("pack", pack), ("cache", cache)):
        cmd = sub.add_parser(name)
        cmd.add_argument("--bundle", type=Path, default=BUNDLE)
        cmd.set_defaults(handler=handler)
        if name == "cache":
            cmd.add_argument("--device", required=True)
    cmd = sub.add_parser("train")
    cmd.add_argument("--device", default="cpu")
    cmd.add_argument("--steps", type=positive, default=400)
    cmd.set_defaults(handler=train)
    args = p.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
