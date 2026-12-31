"""Render reviewed Tree gripper probabilities from an offline execution audit."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from .piper_grip_audit import EVENT_CONTEXT_TICKS
from .protocol import FREQUENCY_HZ


def plot(report, out):
    audit = report["tree_gripper"]
    task = {"pick_place_green_beans": "Green Beans", "stack_cans": "Stack Cans"}[report["task"]]
    items = sorted(audit["probability_traces"].items(), key=lambda v: int(v[0].split("_")[-1].split(".")[0]))
    tick_ms = 1000 / FREQUENCY_HZ
    with PdfPages(out) as pdf:
        for start in range(0, len(items), 3):
            fig, axes = plt.subplots(3, 2, figsize=(10.4, 7.8), sharex=True, sharey=True)
            stage, depth = report.get("tree_stage", "final_only"), report.get("tree_depth", 24)
            fig.suptitle(f"{task} · вероятность открытия Tree L{depth} ({stage})",
                         x=.08, y=.97, ha="left", fontsize=17)
            fig.text(.08, .919, "Размеченное событие в 0 мс · серый фон — проверяемый интервал преждевременного открытия",
                     size=9, color="#425466")
            for ax in axes.flat:
                ax.set_visible(False)
            for (name, episode), row in zip(items[start:start + 3], axes):
                for ax, kind in zip(row, ("close", "open"), strict=True):
                    event = next((e for e in episode["events"] if e["direction"] == kind), None)
                    if event is None:
                        continue
                    ax.set_visible(True)
                    onset = event["action_index"]
                    x = tick_ms * (np.arange(len(event["probabilities"])) + event["first_index"] - onset)
                    if episode["premature_scope"]:
                        a, b = tick_ms * (np.asarray(episode["premature_scope"]) - onset)
                        ax.axvspan(a, b, color="#e3e9ef", alpha=.8)
                    for threshold in audit["thresholds"].values():
                        ax.axhline(threshold, color="#607489", lw=.8, ls="--")
                    ax.axvline(0, color="#cb6034", lw=1.3)
                    ax.plot(x, event["probabilities"], color="#1b6572", marker="o", ms=2.6, lw=1.45)
                    label = "закрытие" if kind == "close" else "открытие"
                    ax.set_title(f"{name.removesuffix('.hdf5')} · {label}", loc="left", fontsize=10)
                    ax.set(xlim=(-EVENT_CONTEXT_TICKS * tick_ms, EVENT_CONTEXT_TICKS * tick_ms), ylim=(-.035, 1.035),
                           yticks=[0., audit["thresholds"]["close"], audit["thresholds"]["open"], 1.])
                    ax.grid(axis="x", color="#e8eef3", lw=.7)
                    ax.tick_params(labelsize=9, labelbottom=True)
                    ax.spines[["top", "right"]].set_visible(False)
            fig.subplots_adjust(left=.085, right=.962, bottom=.105, top=.87, hspace=.57, wspace=.18)
            fig.supxlabel("Время относительно события, мс", y=.055, fontsize=11)
            fig.text(.024, .48, "Вероятность открытия", rotation=90, va="center", fontsize=10)
            pdf.savefig(fig)
            plt.close(fig)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("audit", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    plot(json.loads(args.audit.read_text()), args.out)


if __name__ == "__main__":
    main()
