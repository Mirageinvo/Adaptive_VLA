"""Plot previously computed Stack Cans intent diagnostics without model or HDF5 access."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


INK, SUB = "#132e41", "#466077"
LINES = ("#006d75", "#b54b0b", "#6742a6")
DEPTHS = ("8", "16", "24")


def page(title, caption, n, rows=2, cols=2):
    fig, axes = plt.subplots(rows, cols, figsize=(12, 8.5))
    fig.subplots_adjust(left=.079, right=.965, bottom=.105, top=.79, wspace=.18, hspace=.53)
    fig.text(.055, .941, "STACK CANS     /     JOINT TREE     •     DEV 8", color=LINES[0], weight="bold")
    fig.text(.95, .941, f"{n:02d}   /   04", ha="right", color=SUB)
    fig.text(.055, .886, title, size=21, weight="bold")
    fig.text(.055, .847, caption, size=11, color=SUB)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e2e8ee", zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=9, length=3)
    return fig, axes


def summary(pdf, data):
    fig, axes = page("Когда возникает намерение открыть захват",
                     "Средние по восьми эпизодам. Один чекпойнт, три глубины. Все наблюдения взяты из записи.", 1)
    x = np.arange(20)
    inputs = ("000", "001", "100", "101", "111")
    for i, depth in enumerate(DEPTHS):
        result = data["depths"][depth]["open"]
        ax = axes[0, 0]
        ax.plot(x, result["original"]["mean_p_open"], color=LINES[i], lw=2, label="L" + depth)
        ax.plot(x[8:], np.mean([e["next"][:12] for e in result["episodes"]], axis=0), "--", color=LINES[i], lw=1.8)
        ax = axes[0, 1]
        ax.bar(np.arange(len(inputs)) + .24*(i-1), [result["mix"][key]["mean_p_open"] for key in inputs],
               width=.22, color=LINES[i])
        ax = axes[1, 0]
        ax.plot(data["sequence_offsets"], result["sequences"]["natural"]["mean_p_open"], color=LINES[i], lw=2)
        ax.plot(data["sequence_offsets"], result["sequences"]["width_fixed"]["mean_p_open"], "--",
                color=LINES[i], lw=1.7)
    for ax in (*axes[0], axes[1, 0]):
        ax.set(ylim=(-.02, 1.04), yticks=[0, .25, .5, .7, 1])
        ax.axhline(.7, lw=.9, color=SUB, ls=":")
        ax.set_ylabel("P(открыть)")
    ax = axes[0, 0]
    ax.set_title("A    Исходный H20 и новый план с команды 8")
    ax.set(xticks=[0, 4, 8, 12, 16, 19], xlabel="Команда относительно начала R8")
    ax.axvline(8, color=SUB, lw=1, ls=":")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    axes[0, 1].set_title("B    Команда 0 при замене части наблюдения")
    axes[0, 1].set_xticks(range(5), ["Исходное", "Ширина", "RGB", "RGB и\nширина", "Всё"])
    ax = axes[1, 0]
    ax.set_title("C    Ширина из записи и фиксированная ширина")
    ax.axvline(0, color=SUB, lw=1, ls=":")
    ax.set(xticks=[-8, -4, 0, 4, 8, 12], xlabel="Смещение от размеченного открытия, команд")
    ax = axes[1, 1]
    for i, kind in enumerate(("open", "close")):
        rows = data["whole_episode_proxies"]["train_unreviewed"][kind]["details"]
        gaps = [r["next_target"] for r in rows if r["next_target"] is not None]
        ax.step(np.arange(25), [sum(g <= t for g in gaps) for t in range(25)], where="post", lw=2,
                color=LINES[i], label=("Открытие", "Закрытие")[i])
    ax.set_title("D    Первая метка нового состояния в обучении")
    ax.set(xlabel="Команд от сигнала детектора ширины", ylabel="Эпизоды, накопительно",
           xticks=range(0, 25, 4), ylim=(0, 52))
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.text(.055, .025, "Пунктир показывает новый план (A) и фиксированную ширину (C). В D показаны 50 эпизодов без ручных правок.",
             fontsize=10, color=SUB)
    pdf.savefig(fig)
    plt.close(fig)


def horizons(pdf, data, kind, n):
    name, cutoff = ("Открытие", .7) if kind == "open" else ("Закрытие", .3)
    fig, axes = page(name + " по эпизодам", "Сплошная линия показывает исходный H20. Пунктир показывает "
                     "пересмотр тех же команд после нового наблюдения.", n, 4, 2)
    for i, ax in enumerate(axes.flat):
        for j, d in enumerate(DEPTHS):
            row = data["depths"][d][kind]["episodes"][i]
            ax.plot(range(20), row["old"], color=LINES[j], label="L" + d, lw=1.75)
            ax.plot(range(8, 20), row["next"][:12], color=LINES[j], ls="--", lw=1.65)
        ax.axhline(cutoff, color=SUB, ls=":", lw=1)
        ax.axvline(8, color=SUB, ls=":", lw=1)
        ax.axvspan(row["phase"]-.19, row["phase"]+.19, color="#ffcc75", alpha=.67, lw=0)
        ax.set(xlim=(-.3, 19.2), ylim=(-.04, 1.04), xticks=[0, 4, 8, 12, 16, 19], yticks=[0, cutoff, 1])
        ax.set_title(f"Эпизод {Path(row['file']).stem.split('_')[-1]}     /     событие {row['event']}     /     позиция {row['phase']}",
                     fontsize=10, pad=4)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=3, loc="lower right",
               bbox_to_anchor=(.96, .012), frameon=False)
    fig.text(.055, .034, "По вертикали P(открыть), по горизонтали номер команды. Жёлтая полоса отмечает событие.",
             fontsize=10, color=SUB)
    pdf.savefig(fig)
    plt.close(fig)


def doses(pdf, data):
    fig, axes = page("Чувствительность к входной ширине",
                     "Изменение P(открыть) первой команды в начале R8. Две камеры и остальные 13 координат зафиксированы.", 4, 2, 3)
    fig.subplots_adjust(wspace=.32)
    for i, kind in enumerate(("open", "close")):
        for j, d in enumerate(DEPTHS):
            ax = axes[i, j]
            for c, (path, label) in enumerate((("both", "Оба пути"), ("prompt", "Только prompt"),
                                               ("projection", "Только проекция"))):
                values = data["depths"][d][kind]["dose"]["start"][path]
                x = [-5, -2, -1, 0, 1, 2, 5]
                y = [values[str(delta)]["mean_delta_p0"] if delta else 0 for delta in x]
                ax.plot(x, y, marker="o", markersize=4, color=LINES[c], label=label)
            ax.axhline(0, lw=.8, color=SUB)
            ax.set(xticks=x, ylim=(-.10, .14) if not i else (-.016, .016), xlabel="Сдвиг ширины, мм")
            ax.set_title(("Открытие" if not i else "Закрытие") + "     /     L" + d)
            if j == 0:
                ax.set_ylabel("Среднее изменение P")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=3, loc="lower right",
               bbox_to_anchor=(.98, .007), frameon=False)
    fig.text(.055, .028, "При закрытии для +1/+2/+5 мм доступны 5/4/3 эпизода. Иначе n = 8.", fontsize=10, color=SUB)
    pdf.savefig(fig)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.source.read_text())
    mpl.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": SUB,
                         "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlepad": 9,
                         "axes.edgecolor": "#b8c6d0", "xtick.color": SUB, "ytick.color": SUB})
    with PdfPages(args.output, metadata={"CreationDate": None}) as doc:
        summary(doc, report)
        horizons(doc, report, "open", 2)
        horizons(doc, report, "close", 3)
        doses(doc, report)
