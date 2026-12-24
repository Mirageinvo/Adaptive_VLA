"""Run the reviewed LIBERO timing entry point with the frozen K-34 model code."""
import argparse
import os
from pathlib import Path
import runpy
import subprocess
import sys


MODEL_REVISION = "9e3274fcb18ded0b5d4665be6137ae3de5c9d109"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-checkout", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="Directory containing the frozen confirmation plan")
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--timing-seed", type=int, choices=(0, 1), default=0)
    p.add_argument("--exclusive-repeat", action="store_true")
    p.add_argument("--shared-gpu", action="store_true")
    p.add_argument("--allow-idle-pid", type=int)
    p.add_argument("--idle-profiler-log", type=Path)
    args = p.parse_args()
    checkout = args.model_checkout.resolve()
    out = args.out.resolve()
    git = ["git", "-C", str(checkout)]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output([*git, "status", "--porcelain", "--untracked-files=no", "--", "experiments"],
                                    text=True).strip()
    if revision != MODEL_REVISION or dirty:
        p.error(f"Expected unchanged historical model sources at {MODEL_REVISION}")
    runner = Path(__file__).resolve().with_name("k34_k33_confirm.py")
    argv = [str(runner), "latency", "--out", str(out), "--device", args.device]
    argv.extend(["--timing-seed", str(args.timing_seed)])
    if args.exclusive_repeat:
        argv.append("--exclusive-repeat")
    if args.shared_gpu:
        argv.append("--shared-gpu")
    if args.allow_idle_pid is not None:
        argv.extend(["--allow-idle-pid", str(args.allow_idle_pid)])
    if args.idle_profiler_log is not None:
        argv.extend(["--idle-profiler-log", str(args.idle_profiler_log.resolve())])
    os.chdir(checkout)
    sys.path.insert(0, str(checkout / "experiments"))
    sys.argv = argv
    runpy.run_path(str(runner), run_name="__main__")


if __name__ == "__main__":
    main()
