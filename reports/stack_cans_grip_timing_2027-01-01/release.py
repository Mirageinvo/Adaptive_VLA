"""Probe release with a single plan per recorded observation. No controller or robot."""
from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from experiments.real_robot.data import sha256_file, write_new_json
from experiments.real_robot.grip_refit import load_bank, restore
from experiments.real_robot.offline import grip_changes


@torch.no_grad()
def evaluate(bank, fits):
    meta = json.loads((bank / "manifest.json").read_text())
    heads = {}
    for i, fit in enumerate(fits, start=1):
        info = json.loads((fit / "fit.json").read_text())
        if info["cache"] != sha256_file(bank / "manifest.json") or not info["reload_verified"]:
            raise ValueError("Inconsistent feature bank")
        heads[f"v{i}"] = restore(fit / "best.pt", info["best"], meta["parent"], 8, "cpu")
    traces = {}
    for file, info, row in load_bank(bank):
        if info["partition"] != "dev":
            continue
        close, release = [e["action_index"] for e in row["events"]]
        entry = traces[file] = dict(events=[close, release], hold=row["hold"])
        ix = {t: i for i, t in enumerate(row["starts"])}
        grid = [ix[t] for t in range(0, row["rows"], 8)]
        for key, head in heads.items():
            plan = head(row["x"][:, 0], row["logits"][:, 0]).sigmoid()
            p = plan[grid, :8].flatten()[:row["rows"]].numpy()
            onset = {str(lead): float(plan[ix[release-lead], lead]) for lead in range(20)}
            now = [float(plan[ix[release+j], 0]) for j in range(9)]
            entry[key] = dict(changes=grip_changes(p, "open_probability"),
                              p_at_release_by_lead=onset, fresh_p0_from_release=now)
            if file in ("episode_10.hdf5", "episode_60.hdf5"):
                entry[key]["p_open"] = [round(float(z), 6) for z in p]
    return traces


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("fits", nargs=4, type=Path, help="v1 v2 v3 v4 directories")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    write_new_json(args.out, evaluate(args.bank, args.fits))
