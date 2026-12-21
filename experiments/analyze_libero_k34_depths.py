"""Compare LIBERO K-34 depths without changing the frozen confirmation files."""
import argparse
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

from run_libero_k34_latency import MODEL_REVISION


def load_runner(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-checkout", type=Path, required=True)
    p.add_argument("--confirm", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    archive, root, out = a.model_checkout.resolve(), a.confirm.resolve(), a.out.resolve()
    reviewed_path = Path(__file__).resolve().with_name("k34_k33_confirm.py")
    git = ["git", "-C", str(archive)]
    if (subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != MODEL_REVISION
            or subprocess.check_output([*git, "status", "--porcelain", "--untracked-files=no", "--", "experiments"]).strip()):
        p.error(f"Expected unchanged historical model sources at {MODEL_REVISION}")
    os.chdir(archive)
    sys.path.insert(0, str(archive / "experiments"))

    from robomimic_can_replay import lock_output, write_json

    reviewed = load_runner("reviewed_libero_confirm", reviewed_path)
    plan_path = root / "plan.json"
    plan = reviewed.read(plan_path)
    frozen_runner = archive / "experiments/k34_k33_confirm.py"
    reviewed.require(reviewed.digest(frozen_runner) == plan["runner_sha1"], "The archived rollout runner changed")
    frozen = load_runner("frozen_libero_confirm", frozen_runner)
    reviewed.require(reviewed.digest(frozen.SOURCE) == plan["source_plan_sha1"], "The archived K-34 plan changed")
    with lock_output(out):
        reviewed.require(not out.exists(), "Choose a fresh supplemental report")
        labels, observed, draws = reviewed.paired_panel(plan, plan_path, root, verify=frozen.verify_block)
        original = reviewed.read(root / "summary.json")
        plan_sha = reviewed.digest(plan_path)
        reviewed.require(original["plan_sha1"] == plan_sha
                         and original["counts"] == dict(zip(labels, observed.sum(0).tolist())),
                         "The verified panel differs from the frozen summary")
        write_json(out, dict(episodes=len(observed), plan_sha1=plan_sha, role="exploratory",
                             bootstrap_seed=plan["bootstrap_seed"], draws=plan["draws"],
                             depth_comparisons=reviewed.depth_comparisons(labels, observed, draws)))


if __name__ == "__main__":
    main()
