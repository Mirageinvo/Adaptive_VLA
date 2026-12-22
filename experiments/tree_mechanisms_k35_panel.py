"""Measure all initial K-35 cuts and dense exits on a frozen 64+32 Square panel."""
import argparse
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import k21_model
import k35_topology
from robomimic_can_replay import sha256
from robomimic_square_tree import window_inputs
from robomimic_square_tree_exits import POSITION_OFFSET
from smolvla_prepare import read
from tree_ablation_manifest import freeze_json
from tree_mechanisms_cache import sampled_rows
from tree_mechanisms_square import compact_from_square, load_square, require_finite_plan


def loss_pair(output, target, valid):
    require_finite_plan(output, "pre-adaptation panel")
    total, arm, _ = k21_model.loss_fn(torch, output, target, valid)
    grip = target[..., 6]
    ok = valid.bool() & (grip != 0)
    switch = ok[:, 1:] & ok[:, :-1] & ((grip[:, 1:] > 0) != (grip[:, :-1] > 0))
    incorrect = (output["grip_logit"][:, 1:] > 0) != (grip[:, 1:] > 0)
    metrics = dict(loss=float(total.mean()), arm20_mae=float(arm.mean()),
                   arm8_mae=float((output["arm"][:, :8] - target[:, :8, :6]).abs().mean()))
    for horizon in (8, 20):
        metrics[f"switches{horizon}"] = int(switch[:, :horizon - 1].sum())
        metrics[f"wrong_sign{horizon}"] = int((switch & incorrect)[:, :horizon - 1].sum())
    if "term_roots" in output:
        weights = output["snap"]["W0"][:, :8]
        roots = output["term_roots"].to(weights.device)[:, None, :].expand(-1, 8, -1)
        metrics["terminal_root_mass8"] = float(weights.gather(-1, roots).sum(-1).mean())
    return metrics


def isolated_compact(dense):
    # compact_from_square reuses its input BAR. An A03 overlay must never mutate the timed L24.
    compact = compact_from_square(deepcopy(dense))
    dense_storages = {p.untyped_storage().data_ptr() for p in dense.parameters() if p.numel()}
    if any(p.numel() and p.untyped_storage().data_ptr() in dense_storages for p in compact.parameters()):
        raise ValueError("Compact and dense decoders still share parameter storage")
    return compact


def verify_fixed_routes(outputs, cut):
    left, right = outputs["fixed_with_selector"], outputs["fixed_no_selector"]
    if any(out["c"].reshape(-1).tolist() != [cut] for out in (left, right)):
        raise ValueError("Fixed selector and explicit route must execute c_train")
    for key in ("arm", "grip_logit"):
        if not torch.equal(left[key], right[key]):
            raise ValueError(f"Fixed route predictions disagree for {key}")


@torch.inference_mode()
def evaluate_panel(policy, windows, dataset, seed):
    compact = compact_from_square(policy.model)
    result = {}
    for split, count in (("train", 64), ("valid", 32)):
        rows = result[split] = []
        for index in sampled_rows(windows, dataset, split, count, seed):
            batch, raw, target, valid = window_inputs(policy, windows, split, index, include_valid=True)
            if not valid[:, :8].all():
                raise ValueError("A panel window has a truncated execution prefix")
            state = k21_model.state11(raw)
            with torch.autocast(policy.device.type, dtype=policy.dtype, enabled=policy.device.type == "cuda"):
                dense = {f"L{depth}": loss_pair(policy.model(batch, POSITION_OFFSET, state, exit_depth=depth), target, valid)
                         for depth in (16, 24)}
                routes = [loss_pair(compact(batch, POSITION_OFFSET, state, cuts=[cut]), target, valid)
                          for cut in range(k35_topology.N_CUTS)]
            rows.append(dict(window=list(windows.splits[split][index]), dense=dense, routes=routes))
    groups = [{row["window"][1] for row in result[split]} for split in ("train", "valid")]
    if groups[0] & groups[1]:
        raise ValueError("Train and validation panel demonstrations overlap")
    return result


def summarize_panel(panel):
    train, valid = panel["train"], panel["valid"]
    cut = int(np.array([[p["loss"] for p in row["routes"]] for row in train]).mean(axis=0).argmin())
    fixed = [row["routes"][cut] for row in valid]
    oracle = [min(row["routes"], key=lambda p: p["loss"]) for row in valid]
    series = dict(fixed=fixed, oracle=oracle,
                  **{depth: [row["dense"][depth] for row in valid] for depth in ("L16", "L24")})
    means = {name: {k: float(np.mean([x[k] for x in values])) for k in ("loss", "arm8_mae")}
             for name, values in series.items()}
    for name, values in series.items():
        for key in ("arm20_mae", "terminal_root_mass8"):
            if key in values[0]:
                means[name][key] = float(np.mean([x[key] for x in values]))
        for horizon in (8, 20):
            count, errors = f"switches{horizon}", f"wrong_sign{horizon}"
            if count in values[0]:
                means[name].update({k: sum(v[k] for v in values) for k in (count, errors)})
    return dict(c_train=cut, validation=means)


@torch.inference_mode()
def profile_selector(policy, windows, dataset, seed, directory, plan_hash, base):
    import k35_model
    from k35_policy import Controller
    from k35_selector import load_bundle
    from tree_mechanisms_routes import overlay

    if policy.device.type != "cuda":
        raise ValueError("Selector latency profiling requires CUDA")
    paths = [directory / path for path in ("A03/decoder.json", "A04/oracle.json", "A05/selector.json")]
    decoder, oracle, selector = (read(path) for path in paths)
    for path, record in zip(paths, (decoder, oracle, selector), strict=True):
        pin = read(path.with_name("receipt.json"))
        if (record["status"] != "completed" or pin["plan_sha256"] != plan_hash
                or pin["result_sha256"] != sha256(path)):
            raise ValueError(f"Unverified compact-model stage: {path}")
    weights = paths[0].parent / decoder["weights"]
    bundle_path = paths[2].parent / selector["bundle"]
    if (decoder["plan"]["source"] != base["k34"] or sha256(weights) != decoder["sha256"]
            or oracle["decoder_sha256"] != decoder["sha256"] or not selector["eligible"]
            or sha256(bundle_path) != selector["bundle_sha256"]):
        raise ValueError("Compact weights or selector differ from the signed stages")
    bundle = load_bundle(torch, bundle_path, want_hash=selector["bundle_hash"])
    if bundle["meta"]["oracle_sha256"] != sha256(paths[1]):
        raise ValueError("The selector was trained on another oracle report")
    compact = isolated_compact(policy.model)
    checkpoint = overlay(compact, weights)
    if checkpoint["plan"] != decoder["plan"] or checkpoint["step"] != decoder["step"]:
        raise ValueError("Compact checkpoint and decoder manifest disagree")
    cut = oracle["c_train"]
    adaptive = Controller(torch, "A", bundle, policy.device)
    fixed_with_selector = Controller(torch, "C", bundle, policy.device, c_const=cut)
    samples = []
    for position, index in enumerate(sampled_rows(windows, dataset, "valid", 80, seed)):
        batch, raw, _ = window_inputs(policy, windows, "valid", index)
        state = k21_model.state11(raw)
        calls = (
            ("dense_L24", lambda: policy.model(batch, POSITION_OFFSET, state, exit_depth=24), None),
            ("adaptive", lambda: compact(batch, POSITION_OFFSET, state, controller=adaptive), 2),
            ("fixed_with_selector", lambda: compact(batch, POSITION_OFFSET, state, controller=fixed_with_selector), 2),
            ("fixed_no_selector", lambda: compact(batch, POSITION_OFFSET, state, cuts=[cut]), 0),
        )
        offset = position % len(calls)
        values, fixed, routes = {}, {}, {}
        with torch.autocast("cuda", dtype=policy.dtype):
            for name, forward, decisions in calls[offset:] + calls[:offset]:
                if position == 0:
                    for _ in range(3):
                        forward()
                torch.cuda.synchronize(policy.device)
                start = perf_counter()
                output = forward()
                torch.cuda.synchronize(policy.device)
                values[name] = (perf_counter() - start) * 1e3
                require_finite_plan(output, name)
                if decisions is not None and k35_model.counters_problems(compact.counters, decisions=decisions):
                    raise ValueError(f"Unexpected compact execution for {name}")
                if decisions is not None:
                    routes[name] = int(output["c"].item())
                if name.startswith("fixed_"):
                    fixed[name] = {k: output[k] for k in ("arm", "grip_logit", "c")}
        verify_fixed_routes(fixed, cut)
        samples.append(dict(window=list(windows.splits["valid"][index]), forward_ms=values, routes=routes))
    timing = {name: dict(zip(("p50", "p95"), np.percentile([s["forward_ms"][name] for s in samples], (50, 95)).tolist(),
                            strict=True))
              for name in samples[0]["forward_ms"]}
    return dict(scope="synchronized model forward on prepared inputs, including selector when enabled",
                selector_sha256=selector["bundle_sha256"], decoder_sha256=decoder["sha256"], cut=cut,
                warmup_per_policy=3, samples=samples, forward_ms=timing)


def check_stages(directory, plan_hash, last):
    from tree_mechanisms import OUTPUTS, stages

    queue = stages()
    seen = {}

    def check(stage):
        if stage not in seen:
            path = directory / stage / OUTPUTS[stage]
            pin = read(path.with_name("receipt.json"))
            inputs = {key: check(key) for key in queue[stage]["requires"].split()}
            digest = sha256(path)
            record = read(path)
            if (pin != dict(plan_sha256=plan_hash, result_sha256=digest, inputs=inputs)
                    or record["status"] != "completed"
                    or (stage in ("A04", "A05") and not record["eligible"])):
                raise ValueError(f"Unverified study dependency: {stage}")
            seen[stage] = digest
        return seen[stage]

    check(last)
    return seen


def main():
    from tree_mechanisms import source_hashes
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--profile-selector", action="store_true")
    args = parser.parse_args()
    plan = read(args.plan)
    if plan["code"] != source_hashes():
        raise ValueError("Use the pinned study code")
    source = args.plan.parent / "X03" / "bases.json"
    base = read(source)
    receipt = read(source.with_name("receipt.json"))
    plan_hash = sha256(args.plan)
    if (base["status"] != "completed" or receipt["plan_sha256"] != plan_hash
            or receipt["result_sha256"] != sha256(source)):
        raise ValueError("The plan and registered Square base disagree")
    inputs = check_stages(args.plan.parent, plan_hash, "A05" if args.profile_selector else "X03")
    dataset = Path(plan["dataset"])
    policy, windows, actual = load_square(Path(plan["run"]), args.device, dataset)
    if actual != {k: v for k, v in base.items() if k != "status"}:
        raise ValueError("Loaded weights or data differ from the registered base")
    gpu_uuid = str(torch.cuda.get_device_properties(args.device).uuid) if policy.device.type == "cuda" else None
    if args.profile_selector:
        result = profile_selector(policy, windows, dataset, plan["seed"], args.plan.parent, plan_hash, actual)
    else:
        panel = evaluate_panel(policy, windows, dataset, plan["seed"])
        result = dict(scope="losses on prepared Square windows before compact adaptation", rows=panel,
                      **summarize_panel(panel))
    freeze_json(args.out, dict(status="completed", plan_sha256=plan_hash, base_sha256=sha256(source),
                               inputs=inputs, panel_sha256=sha256(Path(__file__)),
                               controller_sha256=sha256(Path(__file__).with_name("k35_policy.py")),
                               device=args.device, gpu_uuid=gpu_uuid, **result))


if __name__ == "__main__":
    main()
