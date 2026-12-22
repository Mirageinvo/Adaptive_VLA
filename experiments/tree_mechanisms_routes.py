"""Matched Square training and held-out oracle for compact K-35 routes."""
from pathlib import Path
import shutil

import numpy as np
import torch

import k21_model
import k34_train
import k35_model
import k35_topology
from robomimic_can_replay import sha256
from robomimic_square_tree import window_inputs
from robomimic_square_tree_exits import POSITION_OFFSET, parameter_groups
from smolvla_prepare import digest, read
from tree_ablation_manifest import freeze_json
from tree_mechanisms_cache import sampled_rows
from tree_mechanisms_square import compact_from_square


def compact_output(model, policy, data, cut, *, dense=False):
    batch, raw, _, _ = data
    states = k21_model.state11(raw)
    with torch.autocast(policy.device.type, dtype=policy.dtype, enabled=policy.device.type == "cuda"):
        if dense:
            return model.source_forward(batch, POSITION_OFFSET, states)
        return model(batch, POSITION_OFFSET, states, cuts=[cut])


def atomic_checkpoint(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def check_checkpoint_space(output, parameter_bytes, count):
    # Three weight snapshots and an AdamW resume file with an atomic replacement.
    reserve = count * parameter_bytes + 6 * parameter_bytes + 2**30
    if shutil.disk_usage(output).free < reserve:
        raise ValueError(f"K-35 needs about {reserve / 2**30:.1f} GiB free for its remaining checkpoints")


def balanced_cuts(seed, count):
    rng = np.random.default_rng([35, seed])
    n = k35_topology.N_CUTS
    return np.concatenate([rng.permutation(n) for _ in range((count + n - 1) // n)])[:count]


def overlay(model, path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    parameters = dict(model.named_parameters())
    if set(saved["weights"]) != {name for name, p in parameters.items() if p.requires_grad}:
        raise ValueError("Compact checkpoint trainable names differ from its source")
    with torch.no_grad():
        for name, tensor in saved["weights"].items():
            param = parameters[name]
            if tensor.shape != param.shape or tensor.dtype != param.dtype:
                raise ValueError(f"Compact checkpoint tensor contract differs for {name}")
            param.copy_(tensor)
    return saved


def train_compact(policy, windows, provenance, output, *, updates=4000, warm=500, resume=False):
    seed = provenance["k34"]["seed"]
    torch.manual_seed(seed)
    model = compact_from_square(policy.model)
    groups = parameter_groups(model)
    heads = {id(p) for p in model.readout.parameters()}
    groups["heads"].extend(p for p in groups["new"] if id(p) in heads)
    groups["new"] = [p for p in groups["new"] if id(p) not in heads]
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    rng = np.random.default_rng(seed)
    count = updates + warm
    batches = rng.integers(len(windows.splits["train"]), size=(count, 4))
    cuts = balanced_cuts(seed, 4 * count).reshape(count, 4)
    work = dict(source=provenance["k34"], seed=seed, warm=warm, main=updates, effective_batch=4,
                batches=digest(batches.tolist()), cuts=digest(cuts.tolist()), dtype=str(policy.dtype),
                device=str(policy.device), gpu_uuid=str(torch.cuda.get_device_properties(policy.device).uuid),
                code_sha256=sha256(Path(__file__)), loss="mixed-plan L1 + 0.1 BCE", backend=model.backend)
    output.mkdir(parents=True, exist_ok=True)
    freeze_json(output / "decoder_plan.json", work)
    final = output / "decoder.json"
    if final.exists():
        record = read(final)
        if record["plan"] != work or sha256(output / record["weights"]) != record["sha256"]:
            raise ValueError("Existing K-35 output differs from the registered run")
        return record
    latest = output / "resume.pt"
    parameter_bytes = sum(p.numel() * p.element_size() for p in parameters.values())
    milestones = sorted({step for step in (warm, warm + 2000, count) if 1 <= step <= count})
    check_checkpoint_space(output, parameter_bytes, sum(not (output / f"step_{step:06d}.pt").exists() for step in milestones))
    saved, start = None, 0
    scaler = torch.amp.GradScaler("cuda", init_scale=256, enabled=policy.dtype == torch.float16)
    if latest.exists():
        if not resume:
            raise ValueError("Use --resume for the incomplete K-35 run")
        saved = overlay(model, latest)
        if saved["plan"] != work:
            raise ValueError("K-35 resume plan changed")
        start = saved["step"]
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"], policy.device)
        scaler.load_state_dict(saved["scaler"])
    optimizer, previous_phase = None, None
    model.train()
    model.bar.vlm.vision_model.eval()
    for u in range(start, count):
        phase = "warmup" if u < warm else "main"
        if phase != previous_phase:
            k34_train.set_phase(groups, phase)
            optimizer = k34_train.make_opt(torch, groups, phase)
            if u == start and saved and saved["phase"] == phase:
                optimizer.load_state_dict(saved["optimizer"])
            previous_phase = phase
        if phase == "main":
            from robomimic_square_tree_exits import joint_lr
            for group in optimizer.param_groups:
                group["lr"] = joint_lr(u - warm, group["base"], updates)
        optimizer.zero_grad(set_to_none=True)
        value = 0.
        for i, cut in zip(batches[u], cuts[u], strict=True):
            data = window_inputs(policy, windows, "train", int(i), include_valid=True)
            loss = k21_model.loss_fn(torch, compact_output(model, policy, data, int(cut)), data[2], data[3])[0].mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite K-35 loss at update {u + 1}")
            scaler.scale(loss / 4).backward()
            value += float(loss.detach()) / 4
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(parameters.values(), 1., error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        step = u + 1
        if step % 20 == 0 or step == count:
            print(f"K-35 {step}/{count} loss={value:.6f}", flush=True)
        if step % 100 == 0 or step in (warm, warm + 2000, count):
            check_checkpoint_space(output, parameter_bytes, int(step in milestones))
            weights = {name: p.detach().cpu() for name, p in parameters.items()}
            data = dict(plan=work, weights=weights, step=step, phase=phase)
            if step in (warm, warm + 2000, count):
                atomic_checkpoint(output / f"step_{step:06d}.pt", data)
            atomic_checkpoint(latest, dict(data, optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                                           rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(policy.device)))
    weights = f"step_{count:06d}.pt"
    record = dict(status="completed", plan=work, weights=weights, sha256=sha256(output / weights), step=count)
    freeze_json(final, record)
    return record


@torch.inference_mode()
def oracle(policy, windows, dataset, decoder, output, train_count=512, valid_count=160):
    decoder = Path(decoder)
    entry = read(decoder)
    weights = decoder.parent / entry["weights"]
    if entry["status"] != "completed" or sha256(weights) != entry["sha256"]:
        raise ValueError("K-35 oracle requires the signed trained compact model")
    compact = compact_from_square(policy.model)
    panel = {split: sampled_rows(windows, dataset, split, count, entry["plan"]["seed"])
             for split, count in (("train", train_count), ("valid", valid_count))}
    dense_scores = {}
    for split, rows in panel.items():
        values = []
        for index in rows:
            batch, raw, target, mask = window_inputs(policy, windows, split, index, include_valid=True)
            with torch.autocast(policy.device.type, dtype=policy.dtype, enabled=policy.device.type == "cuda"):
                baseline = policy.model(batch, POSITION_OFFSET, k21_model.state11(raw), exit_depth=24)
            values.append(float(k21_model.loss_fn(torch, baseline, target, mask)[0]))
        dense_scores[split] = values
    state = overlay(compact, weights)
    if state["plan"] != entry["plan"] or state["step"] != entry["step"]:
        raise ValueError("K-35 decoder manifest and checkpoint disagree")
    result, costs = {}, {}
    output.mkdir(parents=True, exist_ok=True)
    for split, rows in panel.items():
        dense = dense_scores[split]
        loss, arm8, demos, roots, mids_by_root, root_iv, mid_iv = [], [], [], [], [], [], []
        for index in rows:
            data = window_inputs(policy, windows, split, index, include_valid=True)
            target, mask = data[2:]
            l, motion, mids, intervals = [], [], [], []
            for cut in range(k35_topology.N_CUTS):
                mixed = compact_output(compact, policy, data, cut)
                loss_row = k21_model.loss_fn(torch, mixed, target, mask)[0]
                l.append(float(loss_row))
                motion.append(float((mixed["arm"][:, :8] - target[:, :8, :6]).abs().mean()))
                if cut == 0:
                    roots.append(mixed["snap"]["roots_n"][0].float().cpu().numpy())
                    root_iv.append(mixed["snap"]["iv_root"][0].float().cpu().numpy())
                if cut % 6 == 0:
                    mids.append(mixed["snap"]["mids_n"][0].float().cpu().numpy())
                    intervals.append(mixed["snap"]["iv_mid"][0].float().cpu().numpy())
            loss.append(l)
            arm8.append(motion)
            mids_by_root.append(mids)
            mid_iv.append(intervals)
            demos.append(windows.splits[split][index][1])
        path = output / f"{split}.npz"
        with path.with_suffix(".tmp").open("wb") as stream:
            np.savez_compressed(stream, J=loss, arm8=arm8, dense=dense, demo=demos, roots=roots,
                                mids_by_root=mids_by_root, iv_root=root_iv, iv_mid=mid_iv, indices=rows)
        path.with_suffix(".tmp").replace(path)
        costs[split] = (np.asarray(loss), np.asarray(arm8), np.asarray(dense))
        result[split] = dict(path=path.name, sha256=sha256(path), rows=len(rows))
    training, _, _ = costs["train"]
    J, arm8, dense = costs["valid"]
    chosen, best = int(training.mean(0).argmin()), J.argmin(1)
    index = np.arange(len(J))
    fixed, lower, baseline = J[:, chosen].mean(), J[index, best].mean(), dense.mean()
    arm_const, arm_best = arm8[:, chosen].mean(), arm8[index, best].mean()
    gap = float((fixed - lower) / fixed) if fixed else 0.
    arm_gain = float((arm_const - arm_best) / arm_const) if arm_const else 0.
    return dict(status="completed", decoder_sha256=entry["sha256"], shards=result, c_train=chosen, c_front=0,
                gap=gap, arm8_gain=arm_gain, fixed_loss=float(fixed), dense_loss=float(baseline),
                eligible=bool(gap >= .10 and arm_gain >= .05 and fixed <= 1.25 * baseline))


def selectors(oracle_report, output):
    import k35_selector

    entry = read(oracle_report)
    if not entry["eligible"]:
        return dict(status="stopped", reason="compact-route oracle did not pass the held-out gate")

    def panel(split):
        info = entry["shards"][split]
        path = oracle_report.parent / info["path"]
        if sha256(path) != info["sha256"]:
            raise ValueError("K-35 oracle panel bytes changed")
        with np.load(path, allow_pickle=False) as z:
            features = {key: z[key] for key in ("roots", "iv_root", "iv_mid")}
            features.update(mids=z["mids_by_root"], C={"full": z["J"], "arm8": z["arm8"]})
            return features, z["demo"], z["indices"]

    a, train_demo, train = panel("train")
    b, valid_demo, valid = panel("valid")
    if set(train_demo) & set(valid_demo) or len(set(train_demo)) < 5:
        raise ValueError("K-35 selector requires disjoint whole demonstrations and five train folds")
    task = np.zeros(int(max(train.max(), valid.max())) + 1, dtype=np.int32)
    enc = {name: i for i, name in enumerate(sorted(set(train_demo)))}
    ids = np.array([enc[name] for name in train_demo])
    model = k35_selector.train_selectors(torch, a, b, train, valid, ids, task)
    _, _, choices = k35_selector.choose(torch, model, b, np.arange(len(valid)))
    metrics, failures = k35_selector.selector_gate(b["C"]["full"], valid, task, choices, entry["c_train"], b["C"]["arm8"])
    path = output / "selector.pt"
    model_hash = k35_selector.save_bundle(torch, model, str(path), dict(oracle_sha256=sha256(oracle_report)))
    return dict(status="stopped" if failures else "completed", eligible=not failures,
                failures=failures, metrics=metrics, folds=model["fold_report"],
                bundle=path.name, bundle_hash=model_hash, bundle_sha256=sha256(path))
