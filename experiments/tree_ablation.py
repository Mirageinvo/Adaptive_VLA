"""Plan or run a single checked stage of the tree-mechanism study."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys

from robomimic_can_replay import lock_output, sha256, write_json
from smolvla_prepare import read
from tree_ablation_jobs import Job, command_artifacts, command_job, complete, receipts, require_dependencies
from tree_ablation_manifest import freeze_json, json_value
from tree_ablation_statistics import CONTRASTS, PRIMARY, SEEDS


CODE = Path(__file__).resolve().parent
SMOL = {"R": ("tree", "root_only"), "J4": ("flat4_joint", "joint"),
        "T": ("tree", "joint"), "F16": ("flat", "joint")}
SQUARE = {"S00": ("own", "learned"), "S10": ("level_mean", "learned"),
          "S01": ("own", "uniform"), "S11": ("level_mean", "uniform"),
          "CL": ("own", "learned"), "CU": ("own", "uniform")}
GRID = (8000, 12000, 16000, 20000, 24000, 28000, 30000)


def protocol():
    return json_value(dict(study="tree_mechanisms_v1", seeds=SEEDS, sign="left_minus_right_percentage_points",
                bootstrap=dict(samples=20000, seed=42, paired_unit="physical_start", equal_task_weights=True,
                               intervals=[.95, .9875]), contrasts=CONTRASTS, primary=PRIMARY,
                smolvla=dict(main_depth=6, updates=30000, bank="audited_reserve", known_bank="confirm300_exploratory",
                             short=4000, warm=500, H=50, execute=10, dev_grid=GRID),
                square=dict(main_depth=24, k26_updates=16000, warm=500, joint=4000, count=256,
                            seed_start=70000, H=20, execute=8, horizon=400)))


def queue():
    with (CODE / "tree_ablation_queue.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    ids = {row["job_id"] for row in rows}
    incoming = {row["job_id"]: set(row["depends_on"].split()) for row in rows}
    if len(rows) != len(ids) or any(not deps <= ids for deps in incoming.values()):
        raise ValueError("Duplicate or unknown jobs in the study queue")
    resolved = set()
    while resolved != ids:
        ready = {job for job in ids - resolved if incoming[job] <= resolved}
        if not ready:
            raise ValueError("Cyclic study queue")
        resolved.update(ready)
    return rows


def version():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def inventory(args, conf):
    def query(command):
        if shutil.which(command[0]) is None:
            return {"unavailable": command[0]}
        result = subprocess.run(command, text=True, capture_output=True, check=False)
        return dict(status=result.returncode, stdout=result.stdout, stderr=result.stderr)

    result = dict(host=socket.gethostname(), git=version(), time=datetime.now(timezone.utc).isoformat(),
                  disk_free_bytes=shutil.disk_usage(Path.cwd()).free, assets={},
                  gpu=query(["nvidia-smi", "--query-gpu=index,uuid,name,memory.free,utilization.gpu", "--format=csv,noheader"]),
                  contexts=query(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory", "--format=csv,noheader"]),
                  ports=query(["ss", "-ltn"]),
                  processes=[row for row in query(["ps", "-eo", "pid,ppid,etime,args"]).get("stdout", "").splitlines()
                             if any(word in row for word in ("robomimic", "smolvla", "k34_k33", "tree_ablation"))])
    for label, path in conf.get("inspect", {}).items():
        path = Path(path)
        if path.is_dir():
            path = path / "train.json"
        result["assets"][label] = dict(path=str(path.resolve()), present=path.is_file())
        if path.is_file():
            result["assets"][label].update(bytes=path.stat().st_size, sha256=sha256(path))
    if args.dry_run:
        return result
    args.results.mkdir(parents=True, exist_ok=True)
    write_json(args.results / "inventory.json", result)
    freeze_json(args.results / "protocol.json", protocol())
    return result


def options(**values):
    parts = []
    for key, value in values.items():
        if value is not None:
            parts += ["--" + key.replace("_", "-"), str(value)]
    return parts


def location(args, conf):
    root = args.data / args.suite / args.arm / f"seed_{args.seed}"
    reports = args.results / "runs" / args.suite / args.arm / f"seed_{args.seed}"
    attempt = getattr(args, "attempt", None)
    if attempt:
        if args.action != "smoke" or not re.fullmatch(r"[A-Za-z0-9_-]+", attempt):
            raise ValueError("Use a simple --attempt name only for smoke")
        root, reports = root / "attempts" / attempt, reports / "attempts" / attempt
    defaults = {"smolvla": "data/smolvla/libero_10/venv/bin/python", "square": "data/robomimic/can_ph_v15/venv/bin/python"}
    python = conf.get(f"{args.suite}_python", defaults[args.suite])
    return root, reports, python


def smolvla_commands(args, conf):
    root, reports, python = location(args, conf)
    prepared = Path(conf.get("smolvla_prepared", "reports/smolvla/libero_10/svla101_rgbref"))
    base = Path(conf.get("smolvla_root", "data/smolvla/libero_10"))
    frames = Path(conf.get("smolvla_frames", base / "svla101_rgbref/frames"))
    mode, objective = SMOL[args.arm]
    depths = (6,) if args.arm == "R" else (6, 10, 16)
    common = options(root=base, prepared=prepared, device=args.device)

    def train(out, steps, warm):
        return [python, "-u", str(CODE / "smolvla_train.py"), *common,
                *options(mode=mode, training_objective=objective, seed=args.seed, steps=steps, warm=warm,
                         micro=2, precision="fp32", out=out), "--record-cost"]

    def evaluate(weights, output, depth, *, count=100, split="dev", selection=None, reference=None):
        return [python, "-u", str(CODE / "smolvla_eval.py"), *common,
                *options(out=output, checkpoint=weights, depth=depth, count=count, split=split,
                         selection=selection, reference=reference)]

    if args.action == "fit":
        if args.stage == "short":
            return [train(root / "short", 4000, 500)]
        if args.stage != "long":
            raise ValueError("SmolVLA fit stage is short or long")
        out = train(root / "long", 30000, 0) + options(continue_from=root / "short/step_004000.pt", frames=frames)
        for depth in depths:
            out += options(verify_start=reports / f"dev_004000_L{depth}.json")
        return [out]
    if args.action == "smoke":
        smoke = root / "smoke"
        resumed, continuous = smoke / "resumed", smoke / "continuous"
        verify = [python, str(CODE / "tree_ablation.py"), "compare-smoke", "--left", str(resumed), "--right", str(continuous)]
        local_reference = reports / "smoke_fm10.json"
        return [train(resumed, 3, 1) + ["--stop-at", "2"], train(resumed, 3, 1), train(continuous, 3, 1), verify,
                evaluate(None, local_reference, 16, count=1),
                *(evaluate(resumed / "step_000003.pt", reports / f"smoke_L{d}.json", d, count=1,
                           reference=local_reference) for d in depths)]
    if args.action == "dev":
        step = args.step
        if step != 4000 and step not in GRID:
            raise ValueError("Choose a registered SmolVLA dev step")
        if step not in (4000, 12000, 24000, 30000):
            depths = (depths[-1],)
        weights = args.weights or root / ("short" if step == 4000 else "long") / f"step_{step:06d}.pt"
        return [evaluate(weights, reports / f"dev_{step:06d}_L{d}.json", d, reference=prepared / "fm10.json") for d in depths]
    if args.action in ("confirm", "reference"):
        selection = read(args.selection)
        if args.action == "reference":
            if selection["split"] != "reserve":
                raise ValueError("Use the existing FM-10 reference for the original confirmation bank")
            path = args.out or args.results / "rollouts/smolvla/reserve/fm10_reference.json"
            return [evaluate(None, path, 16, split="reserve", count=None, selection=args.selection)]
        if args.reference is None:
            raise ValueError("Confirm requires the FM-10 observation reference from the selected bank")
        depth = args.depth or 6
        weights = Path(selection["arms"][f"{args.arm}_{args.seed}"]["path"])
        output = args.results / "rollouts/smolvla" / selection["split"] / args.arm / str(args.seed) / f"L{depth}.json"
        return [evaluate(weights, output, depth, split=selection["split"], count=None, selection=args.selection,
                         reference=args.reference)]
    raise ValueError(args.action)


def square_commands(args, conf):
    root, reports, python = location(args, conf)
    mode, geometry = SQUARE[args.arm]
    common = options(device=args.device)
    bar = conf.get("square_bar")
    source = root / "k26/checkpoints/step_016000" if args.arm in ("CL", "CU") else Path(conf["square_sources"][str(args.seed)])
    k26 = str(CODE / "robomimic_square_tree.py")
    k34 = str(CODE / "robomimic_square_tree_exits.py")

    def first(out, steps):
        if not bar:
            raise ValueError("Set square_bar to the exact BAR 16k directory")
        return [python, "-u", k26, "train", *common, *options(base_run=bar, seed=args.seed, steps=steps, out=out,
                temporal_geometry=geometry, checkpoint_every=min(steps, 4000), sr_count=0 if steps == 3 else 32),
                "--record-cost"]

    def second(out, parent, smoke):
        return [python, "-u", k34, "train", *common, *options(source=parent, out=out, seed=args.seed,
                parent_feature=mode, temporal_geometry=geometry, warm_audit=1, warm_updates=1 if smoke else 500,
                main_updates=2 if smoke else 4000), "--record-cost", *([] if smoke else ["--checkpoint-steps", "2000"])]

    def evaluate(run, output, reference, count, depths):
        return [python, "-u", k34, "evaluate", *common, *options(run=run, out=output, reference=reference, count=count),
                "--depths", *map(str, depths)]

    if args.action == "fit":
        if args.stage == "k26" and args.arm in ("CL", "CU"):
            return [first(root / "k26", 16000)]
        if args.stage != "k34":
            raise ValueError("Only CL and CU have a separate K-26 stage")
        if args.arm == "CL" and (registered := receipts(args.results, f"CL_{args.seed}_K26").get("complete")):
            candidate = Path(registered["artifacts"][0]["path"]).parent
            if (candidate / "train.json").is_file() and read(candidate / "train.json").get("step") == 16000:
                source = candidate
        return [second(root / "k34", args.source or source, False)]
    if args.action == "smoke":
        out = root / "smoke"
        commands = []
        if args.arm in ("CL", "CU"):
            commands.append(first(out / "k26", 3))
            source = out / "k26/checkpoints/step_000003"
        reference = reports / "smoke_parent.json"
        commands += [[python, "-u", k26, "evaluate", *common, *options(run=source, out=reference, seed_start=69000, count=1)],
                     second(out / "k34", source, True),
                     evaluate(out / "k34", reports / "smoke", reference, 1, (8, 16, 24))]
        return commands
    if args.action == "dev":
        step = args.step
        if step not in (2500, 4500):
            raise ValueError("Choose total Square K-34 step 2500 or 4500")
        final = root / "k34"
        if args.arm in ("CL", "S00") and (registered := receipts(args.results, f"{args.arm}_{args.seed}_K34").get("complete")):
            final = Path(registered["artifacts"][0]["path"]).parent
        run = args.weights or (final / "checkpoints/step_002500" if step == 2500 else final)
        return [evaluate(run, reports / f"dev_{step:06d}", args.reference, 32, (24,) if step == 2500 else (8, 16, 24))]
    if args.action == "confirm":
        output = args.out or args.results / "rollouts/square" / args.bank_path.stem / args.arm / str(args.seed) / f"L{args.depth or 24}.json"
        if args.aa_probe and (not args.weights or not args.out):
            raise ValueError("An independent A/A trial requires explicit --weights and its own --out")
        run = args.weights or Path(read(args.selection)["arms"][f"{args.arm}_{args.seed}"]["manifest"]).parent
        return [[python, str(CODE / "tree_ablation.py"), "square-rollout", *common,
                 *options(weights=run, out=output, bank_path=args.bank_path, aa_report=args.aa_report,
                          selection=args.selection, depth=args.depth or 24, label=f"{args.arm}_{args.seed}", results=args.results),
                 *(["--aa-probe"] if args.aa_probe else [])]]
    raise ValueError(args.action)


def compare_smoke(left, right):
    import torch
    a, b = (torch.load(path / "resume.pt", map_location="cpu", weights_only=True) for path in (left, right))
    for key in ("step", "applied", "skipped", "plan"):
        if a[key] != b[key]:
            raise ValueError(f"Stop/resume changed {key}")
    for key in ("rng", "cuda_rng", "weights", "optimizer", "scaler"):
        torch.testing.assert_close(a[key], b[key], rtol=1e-4, atol=1e-5)


def timing_commands(args, conf):
    series = conf["timing_series"][args.label]
    if args.stage not in ("export", "measure"):
        raise ValueError("Choose timing --stage export or measure")
    export = args.stage == "export"
    destination = args.out or Path(series["reference"] if export else series["out"])
    flags = ["--write-reference"] if export else options(reference_plans=series["reference"])
    flags += options(device=args.device, out=destination)
    python = conf[f"{args.suite}_python"]
    if args.suite == "smolvla":
        reports = series["reports"]
        if not 2 <= len(reports) <= 4:
            raise ValueError("Use the original FM-10 and up to three compared policies")
        flags += options(root=conf["smolvla_root"], prepared=conf["smolvla_prepared"], frames=conf["smolvla_frames"])
        for path in series.get("checkpoints", []):
            flags += options(checkpoint=path)
        return [[python, str(CODE / "smolvla_latency.py"), *flags, "--reports", *reports]]
    for label, run, report in series["arms"]:
        flags += ["--arm", label, run, report]
    if not export:
        if series.get("shared_gpu"):
            if "allow_idle_pid" in series or "idle_profiler_log" in series:
                raise ValueError("Shared timing and idle-PID admission are separate modes")
            flags.append("--shared-gpu")
        elif "allow_idle_pid" in series:
            flags += options(allow_idle_pid=series["allow_idle_pid"], idle_profiler_log=series["idle_profiler_log"])
    return [[python, str(CODE / "robomimic_policy_latency.py"), *flags]]


def run_commands(args, commands, job, rows):
    sources = {p.name: sha256(p) for p in CODE.glob("*.py")}
    if args.dry_run:
        scripts = {Path(part).name for command in commands for part in command if part.endswith(".py")}
        scheduled = next(row for row in rows if row["job_id"] == job.name)
        print(json.dumps(dict(commands=commands, job=scheduled, unit=job.unit, git=version(), device=args.device, gpu_uuid=args.gpu_uuid,
                              sources={name: sources[name] for name in sorted(scripts & sources.keys())}), indent=2))
        return
    args.results.mkdir(parents=True, exist_ok=True)
    freeze_json(args.results / "protocol.json", protocol())
    require_dependencies(args.results, rows, job)
    details = subprocess.check_output([commands[0][0], "-c", "import json,sys,torch; p=torch.cuda.get_device_properties(sys.argv[1]); "
                                       "print(json.dumps(dict(uuid=str(p.uuid),gpu=p.name,torch=str(torch.__version__),cuda=torch.version.cuda)))",
                                       args.device], text=True)
    gpu = json.loads(details)
    if args.gpu_uuid and gpu["uuid"].removeprefix("GPU-").lower() != args.gpu_uuid.removeprefix("GPU-").lower():
        raise ValueError("Selected CUDA device does not match the scheduled GPU UUID")
    name = "_".join(str(x) for x in (args.suite, args.arm, args.seed, args.action, args.stage or args.step or args.depth or "default"))
    log = args.results / "jobs" / name / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    with lock_output(log.parent / "stage"):
        record = dict(status="running", host=socket.gethostname(), gpu=gpu, device=args.device, git=version(), job_id=job.name, unit=job.unit,
                      commands=commands, start=datetime.now(timezone.utc).isoformat(), sources=sources)
        write_json(log, record)
        try:
            with log.with_suffix(".log").open("w", encoding="utf-8") as stream:
                for command in commands:
                    subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT)
            if job.unit is not None:
                complete(args.results, rows, job, command_artifacts(commands))
        except subprocess.CalledProcessError as exc:
            record.update(status="failed", exit_code=exc.returncode)
            raise
        except (OSError, ValueError) as exc:
            record.update(status="failed", error=str(exc))
            raise
        else:
            record.update(status="verified", exit_code=0)
        finally:
            record["end"] = datetime.now(timezone.utc).isoformat()
            write_json(log, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inventory", "smoke", "fit", "dev", "audit-reserve", "freeze", "confirm",
                                           "square-rollout", "aa", "compare-smoke", "reference", "timing", "analyze",
                                           "verify-code", "audit-archive", "reuse", "import-measurements"))
    parser.add_argument("--suite", choices=("smolvla", "square"))
    parser.add_argument("--study", default="tree_mechanisms_v1", choices=("tree_mechanisms_v1",))
    parser.add_argument("--data", type=Path, default=Path("data/tree_mechanisms_v1"))
    parser.add_argument("--results", type=Path, default=Path("reports/tree_mechanisms_v1"))
    for key in ("config", "selection", "reference", "weights", "source", "bank-path", "aa-report", "out", "left", "right"):
        parser.add_argument(f"--{key}", type=Path)
    parser.add_argument("--bank")
    parser.add_argument("--arm")
    parser.add_argument("--label")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--stage")
    parser.add_argument("--step", type=int)
    parser.add_argument("--attempt", help="Separate data and reports for a smoke retry")
    parser.add_argument("--depth", type=int)
    parser.add_argument("--device", default=os.environ.get("DEVICE", "cuda:0"))
    parser.add_argument("--gpu-uuid")
    rows = queue()
    parser.add_argument("--job-id", choices=[row["job_id"] for row in rows])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--aa-probe", action="store_true")
    args = parser.parse_args()
    conf = read(args.config) if args.config else {}
    if args.action == "square-rollout":
        args.suite = "square"
        args.arm, seed = args.label.rsplit("_", 1)
        args.seed = int(seed)
        args.action = "confirm"
        job = command_job(args, rows, SMOL, SQUARE, GRID)
        args.action = "square-rollout"
    else:
        job = command_job(args, rows, SMOL, SQUARE, GRID)
    if args.action == "inventory":
        print(inventory(args, conf))
        if not args.dry_run:
            complete(args.results, rows, job, [args.results / "inventory.json"])
            complete(args.results, rows, Job("PROTO"), [args.results / "protocol.json"])
    elif args.action == "compare-smoke":
        if args.dry_run:
            print(dict(left=str(args.left), right=str(args.right)))
        else:
            compare_smoke(args.left, args.right)
    elif args.action == "square-rollout":
        if args.dry_run:
            print(dict(weights=str(args.weights), bank=str(args.bank_path), out=str(args.out), device=args.device))
        else:
            from tree_ablation_square import confirm
            require_dependencies(args.results, rows, job)
            confirm(args.weights, args.bank_path, args.out, args.device, args.depth, weights=args.selection,
                    label=args.label, aa=args.aa_report, aa_probe=args.aa_probe)
    elif args.action == "reference":
        if args.suite != "smolvla":
            parser.error("A separate reference stage is only used for the SmolVLA reserve")
        args.arm, args.seed = "T", 101
        if job.name == "MS_REF":
            from tree_ablation_io import reuse_reference
            if not args.dry_run:
                require_dependencies(args.results, rows, job)
            archive = reuse_reference(args, conf)
            if not args.dry_run:
                complete(args.results, rows, job, [archive])
        else:
            run_commands(args, smolvla_commands(args, conf), job, rows)
    elif args.action == "timing":
        if args.suite is None or args.label is None:
            parser.error("Select the suite and --label of the configured timing series")
        run_commands(args, timing_commands(args, conf), job, rows)
    elif args.action == "verify-code":
        command = [sys.executable, "-m", "unittest", "discover", "-s", str(CODE)]
        names = ("MS_CODE", "SQ_CODE", "MON", "PROF_CODE")
        if args.dry_run:
            print(command)
        else:
            for name in names:
                require_dependencies(args.results, rows, Job(name))
            subprocess.run(command, check=True)
            report = args.results / "code_verification.json"
            write_json(report, dict(status="completed", command=command, git=version()))
            for name in names:
                complete(args.results, rows, Job(name), [report])
    elif args.action in ("reuse", "import-measurements"):
        if not args.dry_run:
            require_dependencies(args.results, rows, job)
        if args.action == "reuse":
            from tree_ablation_square import reuse_training
            paths = reuse_training(args, conf)
        else:
            from tree_ablation_measurements import import_measurements
            out = args.out or args.results / "measurements" / f"{job.name}.json"
            paths = import_measurements(job.name, conf["measurement_imports"][job.name], None if args.dry_run else out)
        print(dict(job=job.name, verified=[str(path) for path in paths]))
        if not args.dry_run:
            complete(args.results, rows, job, paths)
    elif args.action in ("freeze", "aa", "audit-reserve", "analyze", "audit-archive"):
        from tree_ablation_io import run
        if job and not args.dry_run:
            require_dependencies(args.results, rows, job)
        paths = run(args, conf)
        if job and not args.dry_run and paths:
            complete(args.results, rows, job, paths)
    else:
        options_by_suite = {"smolvla": SMOL, "square": SQUARE}
        if args.suite not in options_by_suite or args.arm not in options_by_suite[args.suite] or args.seed is None:
            parser.error("Select a suite, a valid arm and a training seed")
        commands = smolvla_commands(args, conf) if args.suite == "smolvla" else square_commands(args, conf)
        run_commands(args, commands, job, rows)


if __name__ == "__main__":
    main()
