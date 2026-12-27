"""Compare Square interventions with their corresponding frozen baseline."""
import argparse
import json
from pathlib import Path

import numpy as np

from robomimic_can_replay import sha256, write_json
from robomimic_measurements import episodes, start_keys, summarize_diff
from square_libero_joint_sr import paired_sr


def analyze(config):
    variants, baselines = {}, {}
    for seed, specs in config.items():
        baseline_path = Path(specs["P00"])
        baseline, original = episodes(baseline_path)
        keys = start_keys(original, True)
        keep = ("checkpoint_sha256", "study_bank_sha256", "training_seed", "horizon", "execute", "exit_depth")
        baselines[seed] = (original, keys)
        samples = np.random.default_rng(616).integers(len(original), size=(20000, len(original)))
        reference = np.array([row["success"] for row in original], dtype=int)
        for name, path in specs.items():
            path = Path(path)
            if not path.is_file():
                continue
            plan, rows = episodes(path)
            if any(plan.get(k) != baseline.get(k) for k in keep) or start_keys(rows, True) != keys:
                raise ValueError(f"{path}: baseline and intervention provenance differ")
            observed = np.array([row["success"] for row in rows], dtype=int)
            variants.setdefault(name, {})[seed] = dict(
                successes=int(observed.sum()), n=len(observed), outcomes=observed.tolist(),
                report_sha256=sha256(path), paired=summarize_diff(observed - reference, samples))
    ordered = sorted(baselines)
    for arms in variants.values():
        if len(ordered) == 2 and all(s in arms for s in ordered):
            first, second = (baselines[s] for s in ordered)
            if first[1] != second[1]:
                raise ValueError("Joint comparisons require both seeds on the same starts")
            arms["joint"] = paired_sr([arms[s]["outcomes"] for s in ordered],
                                      [[row["success"] for row in baselines[s][0]] for s in ordered],
                                      [0] * len(first[0]))
    return variants


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.out, analyze(json.loads(args.config.read_text())))


if __name__ == "__main__":
    main()
