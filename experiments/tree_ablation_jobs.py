"""Map dispatcher commands to their queue units and track completed artifacts."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from robomimic_can_replay import lock_output
from smolvla_prepare import read, sha, write
from tree_ablation_statistics import write_table


ANALYSES = {"smolvla-paired": "MS_PAIRED", "smolvla-curves": "MS_CURVES", "square-paired": "SQ_PAIRED",
            "primary": "PRIMARY", "final": "FINAL"}


@dataclass(frozen=True)
class Job:
    name: str
    unit: str | None = "complete"
    expected: tuple[str, ...] = ("complete",)


def command_job(args, rows, smol, square, grid):
    action, suite, arm, seed = args.action, args.suite, args.arm, args.seed
    if action == "inventory":
        job = Job("INV")
    elif action in ("audit-reserve", "aa"):
        job = Job("MS_BANK" if action == "audit-reserve" else "SQ_AA")
    elif action == "freeze":
        if suite == "square" and args.stage in ("rebind-renderer", "pilot-bank"):
            if args.job_id:
                raise ValueError("This operation writes a separate bank and does not update queue receipts")
            return None
        if suite == "smolvla":
            job = Job("MS_FREEZE", None if args.bank == "reserve" else "complete")
        else:
            job = Job({"bank": "SQ_BANK", "cold": "SQ_COLD_LOCK"}.get(args.stage, "SQ_FREEZE"))
    elif action == "reference":
        job = Job("MS_RESREF" if read(args.selection)["split"] == "reserve" else "MS_REF")
    elif action == "smoke":
        if suite == "smolvla":
            job = Job("MS_SMOKE", f"{arm}_{seed}", tuple(f"{a}_102" for a in smol))
        else:
            job = Job(f"SQ_SMOKE_{seed}", arm, tuple(square))
    elif action in ("fit", "reuse"):
        if action == "reuse" and (suite != "square" or (arm, args.stage) not in
                                  (("S00", "k34"), ("CL", "k26"), ("CL", "k34")) or seed not in (101, 102)):
            raise ValueError("Reuse supports S00 K-34 and the CL K-26/K-34 checkpoints")
        stage = {"short": "4K", "long": "30K", "k26": "K26", "k34": "K34"}.get(args.stage)
        job = Job(f"{arm}_{seed}_{stage}")
    elif action == "dev":
        step = str(args.step)
        job = (Job(f"{arm}_{seed}_D4") if args.step == 4000 and suite == "smolvla" else
               Job(f"{arm}_{seed}_DEV", step, tuple(map(str, grid if suite == "smolvla" else (2500, 4500)))))
    elif action == "confirm" and suite == "square":
        if args.aa_probe:
            job = Job("SQ_AA", None)
        else:
            depth = args.depth or 24
            arms = ("CL", "CU") if arm in ("CL", "CU") else ("S00", "S10", "S01", "S11")
            name = ("SQ_COLD" if arm in ("CL", "CU") else "SQ_MAIN") if depth == 24 else "SQ_EARLY"
            depths = (8, 16) if name == "SQ_EARLY" else (24,)
            job = Job(name, f"{arm}_{seed}_{depth}", tuple(f"{a}_{s}_{d}" for a in arms for s in (101, 102) for d in depths))
            if name == "SQ_EARLY" and arm in ("CL", "CU"):
                raise ValueError("Square early confirmation schedules the four short arms")
    elif action == "confirm" and suite == "smolvla":
        split = read(args.selection)["split"]
        depth = args.depth or 6
        if split == "reserve":
            job = Job("MS_RES", f"{arm}_{seed}_{depth}", tuple(f"{a}_{s}_6" for a in smol for s in (101, 102)))
        else:
            job = Job(f"C_{arm}_{seed}") if depth == 6 else Job(f"DEEP_{arm}_{seed}", str(depth), ("10", "16"))
    elif action == "timing":
        job = Job("MS_TIME" if suite == "smolvla" else "SQ_TIME", None)
    elif action == "import-measurements":
        from tree_ablation_measurements import JOBS
        if args.stage not in JOBS:
            raise ValueError("Choose MS_TIME, MS_COST, SQ_TIME or SQ_COST")
        job = Job(args.stage)
    elif action == "audit-archive":
        job = Job({"smolvla": "MS_OLD", "root": "LIVE_R102"}[args.stage])
    elif action == "analyze" and args.stage:
        job = Job(ANALYSES[args.stage])
    else:
        if args.job_id:
            raise ValueError(f"{action} does not accept a queue job ID")
        return None
    if args.job_id and args.job_id != job.name:
        raise ValueError(f"{args.job_id} does not match {action}; expected {job.name}")
    if job.name not in {row["job_id"] for row in rows} or job.unit is not None and job.unit not in job.expected:
        raise ValueError(f"{action}: requested unit is outside the registered queue ({job.name}/{job.unit})")
    return job


def receipts(results, name):
    result = {}
    for path in (results / "queue_receipts" / name).glob("*.json"):
        entry = read(path)
        if all(Path(item["path"]).is_file() and sha(Path(item["path"])) == item["sha256"] for item in entry["artifacts"]):
            result[path.stem] = entry
    return result


def refresh(results, rows):
    status = results / "queue_status.csv"
    with lock_output(status):
        rows = [dict(row) for row in rows]
        for row in rows:
            entries = receipts(results, row["job_id"])
            units = set(entries)
            expected = {unit for entry in entries.values() for unit in entry["expected"]}
            row.update(status=("verified" if units and units == expected else "partial" if units else "waiting"),
                       reason=" ".join(sorted(expected - units)), artifact=" ".join(sorted(units)))
        write_table(status, rows)
    return {row["job_id"]: row for row in rows}


def require_dependencies(results, rows, job):
    row = next(row for row in rows if row["job_id"] == job.name)
    missing = []
    for dep in row["depends_on"].split():
        found = receipts(results, dep)
        if job.name == f"CU_{row['train_seed']}_K26" and dep == f"SQ_SMOKE_{row['train_seed']}":
            if "CU" not in found:
                missing.append(f"{dep}/CU")
            continue
        if not found or set(found) != {unit for entry in found.values() for unit in entry["expected"]}:
            missing.append(dep)
    if missing:
        raise ValueError(f"{job.name}: dependencies still open: {', '.join(missing)}")


def complete(results, rows, job, paths):
    if job.unit is None:
        return
    if not paths:
        raise ValueError(f"{job.name}: expected study artifacts")
    artifact = results / "queue_receipts" / job.name / f"{job.unit}.json"
    with lock_output(artifact.parent / "stage"):
        if job.name.startswith("SQ_SMOKE_"):
            paths = persist_square_smoke(artifact.parent / job.unit, paths)
        evidence = [dict(path=str(p.resolve()), sha256=sha(p)) for p in paths]
        if job.name == "MS_SMOKE":
            verify_smol_smoke(dict(receipts(results, job.name), **{job.unit: {"artifacts": evidence}}))
        write(artifact, dict(expected=list(job.expected), artifacts=evidence))
    refresh(results, rows)


def persist_square_smoke(folder, paths):
    """Keep the verified training manifests with the persistent smoke receipts."""
    stored = []
    for index, path in enumerate(paths):
        if path.name != "train.json":
            stored.append(path)
            continue
        payload = path.read_bytes()
        target = folder / f"{index}_{path.parent.name}_{sha256(payload).hexdigest()}_train.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file():
            if target.read_bytes() != payload:
                raise ValueError(f"{target}: existing smoke manifest differs")
        else:
            with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                stream.write(payload)
            Path(stream.name).replace(target)
        stored.append(target)
    return stored


def verify_smol_smoke(entries):
    plans = {}
    for unit, entry in entries.items():
        state, = [read(Path(item["path"])) for item in entry["artifacts"]
                  if Path(item["path"]).name == "train.json" and Path(item["path"]).parent.name == "resumed"]
        plan = state["plan"]
        expected_mode = {"J4": "flat4_joint", "R": "tree", "T": "tree", "F16": "flat"}[unit.split("_")[0]]
        if plan["mode"] != expected_mode or plan["seed"] != 102 or state["step"] != 3:
            raise ValueError(f"{unit}: unexpected smoke checkpoint")
        plans[unit] = plan["initial_sha"]
    roots = [plans[unit] for unit in ("R_102", "T_102", "J4_102") if unit in plans]
    if len(roots) > 1:
        required = {"query", "duration.lin.weight", "heads.6.norm.weight"}
        common = {key for key in roots[0] if key.startswith("heads.6.") or key in required}
        if not required <= common or any(any(p.get(k) != roots[0][k] for k in common) for p in roots[1:]):
            raise ValueError("SmolVLA smoke did not share the root initialization between R, T and J4")


def command_artifacts(commands):
    """A successful process must also leave the artifacts its command promised."""
    paths = []
    for command in commands:
        if "--out" not in command:
            continue
        out = Path(command[command.index("--out") + 1])
        script = next(Path(part).name for part in command if part.endswith(".py"))
        if script == "smolvla_train.py" and "--stop-at" in command:
            continue  # The next command must complete this continuation.
        if script in ("smolvla_train.py", "robomimic_square_tree.py", "robomimic_square_tree_exits.py") and (
                "train" in command or script == "smolvla_train.py"):
            check = [out / "train.json"]
        elif script == "robomimic_square_tree_exits.py":
            depths = command[command.index("--depths") + 1:]
            check = [out / f"depth_{int(depth):02d}.json" for depth in depths]
        else:
            check = [out]
        for path in check:
            if read(path).get("status") != "completed":
                raise ValueError(f"Missing completed study output: {path}")
        paths.extend(check)
    return list(dict.fromkeys(paths))
