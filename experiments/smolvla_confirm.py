"""Evaluate a frozen SmolVLA selection in the order specified by its manifest."""
import argparse
from pathlib import Path
import subprocess
import sys

from smolvla_analyze import arm_name, report_name
from smolvla_prepare import read, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    selection_file = args.selection
    selection = read(selection_file)
    policies = selection["policies"]
    if arm_name(policies[0]) != "fm10":
        raise ValueError("Frozen confirmation must begin with the native FM-10 reference")
    output = args.out
    checkpoints = {read(f.with_suffix(".json"))["sha256"]: f
                   for parent in ("tree", "flat", "fm", "tree_30k", "flat_30k", "fm_30k")
                   for f in (args.data / parent).glob("step_*.pt") if f.with_suffix(".json").is_file()}
    required = [p["weights"] for p in policies if "adaptation" in p]
    for weight in required:
        if sha(checkpoints[weight]) != weight:
            raise ValueError("Frozen checkpoint changed")
    reports = []
    for sig in policies:
        name = report_name(sig, bool(selection.get("groups")))
        path = output / f"{name}.json"
        command = [sys.executable, "-u", "experiments/smolvla_eval.py", "--prepared", str(args.reports),
                   "--device", args.device, "--split", "confirm", "--selection", str(selection_file),
                   "--out", str(path), "--depth", str(sig["depth"]), "--steps", str(sig["steps"] or 10)]
        if "adaptation" in sig:
            command.extend(("--checkpoint", str(checkpoints[sig["weights"]])))
        if reports:
            command.extend(("--reference", str(reports[0])))
        subprocess.run(command, check=True)
        reports.append(path)
    command = [sys.executable, "experiments/smolvla_analyze.py", "--bank", str(args.reports / "bank.json"),
               "--selection", str(selection_file), "--out", str(output / "summary.json"), "--reports", *map(str, reports)]
    if not (output / "tables").exists():
        command.extend(("--artifacts", str(output / "tables")))
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
