"""Create the two-episode offline diagnostic figure."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
cases = json.loads((root / "cases.json").read_text())
traces = json.loads((root / "traces.json").read_text())
fig, axes = plt.subplots(4, 2, figsize=(12, 8), height_ratios=[.8, 1.25, 1.25, 1.25], sharex="col")
fig.subplots_adjust(top=.86, bottom=.115, left=.10, right=.98, hspace=.23, wspace=.14)
fig.text(.035, .952, "Stack Cans   /   L8", fontsize=17, weight="bold", color="#173450")
fig.text(.035, .913, "Вероятность открытия при перепланировании каждые 8 команд по записанным наблюдениям", fontsize=11)
for j, n in enumerate(("10", "60")):
    c = cases[n]
    trace = traces[f"episode_{n}.hdf5"]
    timing = trace["events"]
    a, b = trace["hold"]
    axes[0,j].set_title(f"Эпизод {n}     •     закрытие {timing[0]}     •     открытие {timing[1]}", fontsize=10)
    for i, ax in enumerate(axes[:, j]):
        ax.spines[:].set_visible(False)
        ax.axvspan(a, b, color="#e3f3ed")
        ax.set_xlim(timing[0]-35, timing[1]+30)
        ax.tick_params(length=0, labelsize=9)
        if not i:
            ax.plot(c["width_mm"], color="#3d4d60")
            ax.set_yticks([65, 80, 95])
            ax.set_ylim(60, 100)
            label = "Ширина, мм"
        else:
            ax.set_ylim(-.03,1.03)
            ax.set_yticks([0,.5,1])
            ax.axhline(.5, lw=.7, color="#718096", ls="--")
            for v, color in [("v1","#747e91"),(f"v{i+1}",["#176899","#b14c19","#006e62"][i-1])]:
                ax.plot(trace[v]["p_open"], color=color, lw=1.35, alpha=.95)
            label = ["Штраф","Порядок","Прямая"][i-1]
        if not j:
            ax.set_ylabel(label, fontsize=10)
        for t in timing:
            ax.axvline(t, color="#183454", lw=.9, ls=":")
    axes[-1,j].set_xlabel("Индекс команды")
fig.text(.035, .035, "Зелёная область — удержание. Серый график — прежняя голова. Пунктир — 0,5. Для команды открытия нужен порог 0,7.", fontsize=10)
fig.savefig(root / "episodes.pdf")

