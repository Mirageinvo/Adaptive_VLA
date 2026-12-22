"""Freeze and run evidence-backed stages of the follow-up tree mechanism study."""
import argparse
import csv
from pathlib import Path
import subprocess

from robomimic_can_replay import lock_output, sha256
from smolvla_prepare import read
from tree_ablation_manifest import freeze_json
from tree_ablation_statistics import write_table


HERE = Path(__file__).resolve().parent
OUTPUTS = {"X01": "protocol.json", "X02": "inventory.json", "X03": "bases.json", "X07": "cache_manifest.json",
           "A01": "cuts.json", "A02": "parity.json", "A03": "decoder.json", "A04": "oracle.json", "A05": "selector.json",
           "B00": "archive_pairs.json", "B02": "cond_delta.json", "B03": "operator.json", "C00": "archive_gates.json",
           "D01": "poses.json", "D02": "pose_probe.json"}
LIVE_SOURCES = ("tree_mechanisms.py", "tree_mechanisms_square.py", "tree_mechanisms_routes.py", "tree_mechanisms_cache.py",
                "tree_mechanisms_probes.py", "tree_mechanisms_queue.csv", "robomimic_square_tree.py",
                "robomimic_square_tree_exits.py", "k21_tree.py", "k34_model.py", "k35_model.py", "k35_topology.py",
                "k35_selector.py", "k35_oracle.py", "k28_geometry.py", "k34_train.py", "k21_model.py",
                "k16_models.py", "k22_model.py", "k26_model.py", "k26_attention.py", "k32_operator.py",
                "robomimic_bar_fitcheck.py", "robomimic_measurements.py", "square_tree_variants.py",
                "tree_ablation_square.py", "tree_ablation_manifest.py", "robomimic_actions.py", "smolvla_prepare.py",
                "robomimic_can_bar_eval.py", "robomimic_can_bar_train.py", "robomimic_can_codec_eval.py",
                "robomimic_can_replay.py", "robomimic_tasks.py", "k21_train.py", "k34_split_regularization.py",
                "tree_training_cost.py", "../third_party/actioncodec/smolvla/bar.py",
                "../third_party/actioncodec/actioncodec/modeling_actioncodec.py",
                "../third_party/actioncodec/actioncodec/rvq.py")
ARCHIVES = ("reports/k32/analysis.json", "reports/k36/analysis_a.json", "data/k32/runs/T_s0/final.pt",
            "reports/k35/analysis.json", "reports/k35/oracle_gate.json", "reports/k35/train_s0.json",
            "reports/k44/level/v1/plan.json", "reports/k44/level/v1/analysis.json", "reports/k44/level/v1/shards/*.json",
            "reports/k44/level/v1/descendants_ablation/*.json", "reports/k46/selfroll/fit_v1/*/analysis.json",
            "data/k46/selfroll/fit_v1/readout.pt", "reports/k52/probe_v1/analysis.json", "data/k52/fit_v1/readout.pt",
            "reports/k53/v1/smoke/*.json", "reports/k53/v1/train.json", "data/k53/v1/gates.pt")


def stages():
    with (HERE / "tree_mechanisms_queue.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != 46 or len(rows) != len(by_id):
        raise ValueError("Unexpected mechanism stage identifiers")
    visited = set()
    while len(visited) != len(rows):
        ready = {key for key, row in by_id.items() if set(row["requires"].split()) <= visited} - visited
        if not ready:
            raise ValueError("Mechanism queue contains unresolved dependencies")
        visited.update(ready)
    return by_id


def source_hashes():
    return {name: sha256(HERE / name) for name in LIVE_SOURCES}


def archive_scan(root):
    files = {}
    for spec in ARCHIVES:
        paths = sorted(root.glob(spec))
        if not paths:
            files[spec] = dict(status="missing")
        for path in paths:
            files[str(path.relative_to(root))] = dict(status="verified_bytes", bytes=path.stat().st_size, sha256=sha256(path))
    return dict(status="completed", root=str(root.resolve()), files=files)


def optional(root, path):
    p = root / path
    return read(p) if p.is_file() else {}


def archive_pairs(root, output):
    folder = root / "reports/k44/level/v1"
    archives = sorted((folder / "shards").glob("*.json"))
    pairs = []
    for path in archives:
        row = read(path)
        for level, success in enumerate(row["Y"]):
            pairs.append(dict(case=row["case_id"], task=row["task"], tau=row["tau"], level=level,
                              active=row["active"], t_success=success, p_success="", source_sha256=sha256(path)))
    write_table(output / "archive_pairs.csv", pairs)
    return dict(status="completed", t_rows=len(pairs), p_reports=[str(p) for p in sorted((folder / "descendants_ablation").glob("*.json"))],
                paired_effect_available=False, k32=optional(root, "reports/k32/analysis.json").get("main"),
                k36={key: value for key, value in optional(root, "reports/k36/analysis_a.json").items() if key in ("status", "joint", "estimand")})


def gate_evidence(root):
    checkpoints = root / "data/k53/v1/gates.pt"
    fit = optional(root, "reports/k53/v1/train.json")
    return dict(status="completed", checkpoint_sha256=sha256(checkpoints) if checkpoints.is_file() else None,
                fit=fit, endpoint_smoke=[dict(path=str(path), sha256=sha256(path), admitted=read(path)["admitted"],
                                              rows=len(read(path)["rows"]))
                                         for path in sorted((root / "reports/k53/v1/smoke").glob("*.json"))])


def protocol(args, config):
    seed = str(args.seed)
    return dict(series=args.series, seed=args.seed, run=str(Path(config["square_bases"][seed]).resolve()),
                dataset=str(Path(config["square_dataset"]).resolve()), archive_root=str(Path(config.get("archive_root", ".")).resolve()),
                output=str(args.out.resolve()), code=source_hashes(), H=20, execute=8, warm=500, train_updates=4000,
                probe_updates=2000, oracle_train=512, oracle_val=160, aa_required_for_closed_loop=True,
                revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())


def execute(stage, plan, report, output, device, resume):
    root = Path(plan["archive_root"])
    if stage == "X01":
        return dict(status="completed", code=plan["code"], contract=plan)
    if stage == "X02":
        return archive_scan(root)
    if stage == "B00":
        return archive_pairs(root, output)
    if stage == "C00":
        return gate_evidence(root)
    if stage == "X03":
        from tree_mechanisms_square import square_base
        base = square_base(Path(plan["run"]))
        if base["k34"]["seed"] != plan["seed"] or sha256(Path(plan["dataset"])) != base["dataset_sha256"]:
            raise ValueError("Square source or dataset differs from the frozen study")
        return dict(status="completed", **base)
    if stage == "A01":
        import k35_model
        import k35_topology as topology
        topology.selftest()
        k35_model.selftest()
        return dict(status="completed", cuts=topology.CUTS, query_layers=topology.Q_OPS, router_queries=topology.ROUTER_Q)
    if stage in ("A02", "A03", "A04", "X07"):
        import torch
        from tree_mechanisms_square import load_square, route_parity
        torch.cuda.set_device(device)
        dataset = Path(plan["dataset"])
        policy, windows, base = load_square(Path(plan["run"]), device, dataset)
        if base != {key: value for key, value in read(report("X03")).items() if key != "status"}:
            raise ValueError("Live K-34 source differs from the frozen base")
        if stage == "A02":
            frames, timing = route_parity(policy, windows)
            return dict(status="completed", frames=frames, pilot_timing=timing, device=device,
                        gpu_uuid=str(torch.cuda.get_device_properties(device).uuid))
        if stage == "X07":
            from tree_mechanisms_cache import build_cache
            return build_cache(policy, windows, base, dataset, output, train=plan["oracle_train"], valid=plan["oracle_val"])
        from tree_mechanisms_routes import oracle, train_compact
        if stage == "A03":
            return train_compact(policy, windows, base, output, warm=plan["warm"], updates=plan["train_updates"], resume=resume)
        return oracle(policy, windows, dataset, report("A03"), output, plan["oracle_train"], plan["oracle_val"])
    if stage == "A05":
        from tree_mechanisms_routes import selectors
        return selectors(report("A04"), output)
    import torch
    from tree_mechanisms_cache import load_cache
    from tree_mechanisms_probes import ParentDelta, fit_probe, paired_pose_errors, probe_error_arrays, sample_batch
    train = load_cache(report("X07"), "train")
    valid = load_cache(report("X07"), "valid")
    if stage == "D01":
        return dict(status="completed", target_times=list(range(21)), train=len(train["demo"]), valid=len(valid["demo"]),
                    coordinates="world meters; rotations SO(3) from xyzw", cache_sha256=sha256(report("X07")))
    if stage == "B03":
        widths = [valid[f"h{d}"].shape[-1] for d in (8, 16, 24)]
        model = ParentDelta(widths).to(device)
        trained = read(report("B02"))["models"]["conditional"]
        path = report("B02").parent / trained["checkpoint"]
        if sha256(path) != trained["sha256"]:
            raise ValueError("Conditional probe checkpoint changed")
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        data = sample_batch(valid, slice(0, 16), device)
        levels = []
        leaf = data["w24"][:, :8].sum(dim=1).argmax(dim=-1)
        vector = torch.full((len(leaf), 6), .1 / (6 ** .5), device=device)
        with torch.no_grad():
            for level in range(3):
                index = leaf // (4 >> level)
                t, p = model.interventions(data, level, index, vector)
                simple = model.interventions(data, level, index, vector, inherit=False)
                no_edit = model.interventions(data, level, index, vector * 0)
                torch.testing.assert_close(*simple, atol=1e-6, rtol=0)
                torch.testing.assert_close(*no_edit, atol=0, rtol=0)
                if level == 2:
                    torch.testing.assert_close(t, p, atol=1e-6, rtol=0)
                rms = (t - p).square().mean(dim=(1, 2)).sqrt()
                a, b = model.edited_actions(data, level, index, vector)
                for actions in (a, b):
                    torch.testing.assert_close(actions[..., 6], data["dense_y"][..., 6], atol=0, rtol=0)
                delivered = (a[:, :8, :6] - b[:, :8, :6]).square().mean(dim=(1, 2)).sqrt()
                levels.append(dict(level=level, nodes=index.tolist(), edit=vector[0].tolist(),
                                   rms_t_minus_p=rms.tolist(), rms_executed_arm8=delivered.tolist(),
                                   examples=int((rms > 1e-6).sum())))
        return dict(status="completed", levels=levels, basis_sha256=sha256(path))
    models, errors = {}, {}
    specs = {"conditional": None} if stage == "B02" else {"nested": True, "direct": False}
    for label, nested in specs.items():
        model, history = fit_probe(train, valid, steps=plan["probe_updates"], device=device, seed=plan["seed"], nested=nested)
        path = output / f"{label}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(model.state_dict(), tmp)
        tmp.replace(path)
        models[label] = dict(checkpoint=path.name, sha256=sha256(path), metrics=history,
                             parameters=sum(p.numel() for p in model.parameters()))
        if nested is not None:
            errors[label] = probe_error_arrays(model, valid, device, nested=nested)
    result = dict(status="completed", cache_sha256=sha256(report("X07")), models=models)
    if errors:
        result["paired_pose"] = paired_pose_errors(errors["nested"], errors["direct"], valid["demo"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inventory", "plan", "check", "smoke", "run", "status"))
    for name in ("config", "plan", "out", "root"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--series", choices=tuple("ABCDE"), default="A")
    parser.add_argument("--seed", type=int, choices=(101, 102), default=101)
    parser.add_argument("--stage")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    queue = stages()
    if args.action == "inventory":
        result = archive_scan(args.root or Path.cwd())
        if args.out:
            freeze_json(args.out, result)
        print(result)
        return
    if args.action == "plan":
        if not args.config or not args.out:
            parser.error("plan requires --config and --out")
        plan = protocol(args, read(args.config))
        freeze_json(args.out / "plan.json", plan)
        print(args.out / "plan.json")
        return
    if not args.plan:
        parser.error("Choose a frozen --plan")
    plan = read(args.plan)
    output = Path(plan["output"])

    def path_of(stage):
        return output / stage / OUTPUTS.get(stage, queue[stage]["output"])

    def status(stage):
        path = path_of(stage)
        if not path.is_file():
            return None
        receipt = path.with_name("receipt.json")
        if not receipt.is_file():
            return "unverified"
        pin = read(receipt)
        inputs = {d: sha256(path_of(d)) for d in queue[stage]["requires"].split() if path_of(d).is_file()}
        if pin != dict(plan_sha256=sha256(args.plan), result_sha256=sha256(path), inputs=inputs):
            raise ValueError(f"{stage}: result or its registered inputs changed")
        result = read(path)
        if stage == "A05" and result.get("eligible") is not True:
            return "stopped"
        # B03 and D02 also read X07, through B02 and D01 respectively.
        # Verify the entire provenance chain, including upstream receipts.
        for dep in queue[stage]["requires"].split():
            if status(dep) != "completed":
                raise ValueError(f"{stage}: upstream receipt missing or not admitted: {dep}")
        return result.get("status")

    if args.action == "status":
        for stage in queue:
            print(stage, status(stage) or ("waiting" if stage in OUTPUTS else "pending implementation"))
        return
    if plan["code"] != source_hashes():
        raise ValueError("Use the exact pinned study code")
    selected = ({"check": ("X01", "X02", "X03", "A01", "B00", "C00"), "smoke": ("A02",)}.get(args.action)
                or (args.stage,))
    for stage in selected:
        if stage not in OUTPUTS:
            raise ValueError(f"{stage}: stage runner is pending implementation")
        missing = [d for d in queue[stage]["requires"].split() if status(d) != "completed"]
        if missing:
            raise ValueError(f"{stage}: dependencies are incomplete: {', '.join(missing)}")
        if queue[stage]["resource"] == "GPU" and not args.device.startswith("cuda:"):
            raise ValueError(f"{stage}: select the authorized CUDA device")
        path = path_of(stage)
        with lock_output(path.with_name("execution")):
            if status(stage) not in ("completed", "stopped"):
                result = execute(stage, plan, path_of, path.parent, args.device, args.resume)
                freeze_json(path, result)
                inputs = {d: sha256(path_of(d)) for d in queue[stage]["requires"].split()}
                freeze_json(path.with_name("receipt.json"), dict(plan_sha256=sha256(args.plan), result_sha256=sha256(path), inputs=inputs))
        print(stage, status(stage), path)


if __name__ == "__main__":
    main()
