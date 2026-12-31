"""Combine dev replays only if they match the selected training artifacts."""

from argparse import ArgumentParser
import json
from pathlib import Path

from .data import EXECUTE, HORIZON, sha256_file
from .offline import PREMATURE_RELEASE_SCOPE
from .resume import atomic_json


TREE_REPLAYS = {
    "tree_final_only_L24": ("final_only", 24),
    "tree_L8": ("joint", 8),
    "tree_L16": ("joint", 16),
    "tree_L24": ("joint", 24),
}
BANK_FIELDS = ("evaluation_bank_sha256", "split_sha256", "windows", "partition", "horizon", "execute",
               "motion_rad_per_command")


def read(path):
    return json.loads(path.read_text())


def summarize(root, bar_run, tree_run, split, labels, events):
    split_hash, labels_hash, events_hash = map(sha256_file, (split, labels, events))
    bar_path = bar_run / "train.json"
    bar = read(bar_path)
    bar_hash = sha256_file(bar_path)
    parents = dict(bar_weights_sha256=bar["weights_sha256"], bar_report_sha256=bar_hash)
    tree = {stage: read(tree_run / f"{stage}.json") for stage in ("final_only", "joint")}
    for stage, manifest in tree.items():
        if (manifest["stage"], manifest["split_sha256"], manifest["labels_sha256"],
                manifest["bar_weights_sha256"], manifest["bar_config_sha256"], manifest["reload_verified"]) != (
                stage, split_hash, labels_hash, bar["weights_sha256"], bar_hash, True):
            raise ValueError(f"Tree {stage} does not match the selected BAR, split and labels")
    if bar["split_sha256"] != split_hash or bar["reload_verified"] is not True:
        raise ValueError("Unexpected selected BAR split or reload verification")

    expected = {"hold": ("hold", "hold_current_right_state", {}),
                "bar": ("bar", bar["weights_sha256"],
                        dict(parents, codec_weights_sha256=bar["codec_weights_sha256"]))}
    for label, (stage, depth) in TREE_REPLAYS.items():
        manifest = tree[stage]
        weights = manifest["weights_sha256"]
        expected[label] = ("tree", weights, dict(parents, stage=stage, depth=depth,
            tree_weights_sha256=weights, tree_report_sha256=sha256_file(tree_run / f"{stage}.json"),
            labels_sha256=labels_hash))

    reports = {}
    for name, (policy, checkpoint, provenance) in expected.items():
        report = read(root / f"{name}.json")
        checked = report["paths_verified"]
        if ((report["status"], report["policy"], report["checkpoint_id"], report["task"],
             report["partition"], report["split_sha256"], report["horizon"], report["execute"]) !=
                ("completed", policy, checkpoint, bar["task"], "dev", split_hash, HORIZON, EXECUTE)
                or any(checked.get(key) != value for key, value in provenance.items())):
            raise ValueError(f"{name}.json does not match the selected checkpoint and replay contract")
        if policy == "tree" and report["labels_sha256"] != labels_hash:
            raise ValueError(f"{name}.json was scored against different grip labels")
        if policy != "hold" and (report.get("grip_events_sha256") != events_hash
                or report["metrics"].get("gripper_switch_timing", {}).get("premature_release_scope")
                != PREMATURE_RELEASE_SCOPE):
            raise ValueError(f"{name}.json requires replay with the selected grip events and current timing metric")
        reports[name] = report

    banks = {tuple(report[key] for key in BANK_FIELDS) for report in reports.values()}
    if len(banks) != 1:
        raise ValueError("Full dev replay used different observations or movement masks")
    return dict(zip(BANK_FIELDS, next(iter(banks)), strict=True),
                checkpoints={name: dict(checkpoint_id=report["checkpoint_id"], **report["paths_verified"])
                             for name, report in reports.items()},
                policies={name: report["metrics"] for name, report in reports.items()})


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("root", "bar_run", "tree_run", "split", "labels", "events"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = summarize(**vars(args))
    atomic_json(args.root / "summary.json", result)


if __name__ == "__main__":
    main()
