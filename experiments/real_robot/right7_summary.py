"""Summarize the four released 7D dev audits without touching observations."""
from argparse import ArgumentParser
import json
from pathlib import Path

from .data import MODEL_CONTRACT, write_new_json


def count(mapping, key="accepted"):
    return f"{mapping.get(key, 0)}/{sum(mapping.values())}"


def summary(directory):
    paths = ("BAR", "L8", "L16", "L24")
    loaded = [json.loads((directory / f"audit_{item}.json").read_text()) for item in paths]
    keys = ("split_sha256", "task", "partition", "reviewed_events_sha256", "limits_sha256",
            "evaluation_bank_sha256", "simulated_frame_age_ms")
    common = {key: loaded[0][key] for key in keys}
    if common["partition"] != "dev":
        raise ValueError("Expected dev only")
    table, metrics = [], {}
    for artifact, report in zip(paths, loaded, strict=True):
        if (report.get("commands_published") != 0
                or any(report.get(key) != value for key, value in (common | MODEL_CONTRACT).items())):
            raise ValueError("Audit inputs differ")
        mode = artifact.lower() if artifact == "BAR" else artifact
        model, = report["models"].values()
        if list(report["models"]) != [mode]:
            raise ValueError("Wrong exit")
        metrics[artifact] = model
        timing = model["grip"]["timing"]
        directions = model["projected_motion_directions"]
        hold = timing["hold_consistency"]
        rel = timing["premature_release"]
        both = model["both_grip_events"]

        def val(key):
            number = model[key].get("mean_joint_mae_rad")
            return "—" if number is None else f"{number:.4f}"

        def ms(key):
            return "/".join(f"{model[key][pt]:.1f}" for pt in ("p50", "p95"))

        def event(kind):
            row = timing["by_direction"][kind]
            return f"{row['matched']}/{row['reviewed']}"

        anticipated = model["grip"]["anticipatory_openings"]
        cells = [
            artifact, val("motion_mae"), val("prefix_r8_mae"), ms("latency_ms"), ms("rpc_ms"),
            count(model["starting_states"]), count(model["starting_plans"]), count(model["controller"]),
            f"{directions.get('opposite', 0)}/{sum(v for k, v in directions.items() if k != 'rejected')}",
            event("close"), event("open"), f"{hold['consistent_commands']}/{hold['reviewed_commands']}",
            f"{rel['episodes']}/{rel['reviewed_episodes']}",
            f"{anticipated['inside_r8_count']}/{anticipated['inside_r8_total']}",
            f"{both.get('detected_in_both_executed_plans', 0)}/{both.get('reviewed', 0)}",
        ]
        table.append("| " + " | ".join(cells) + " |")
    markdown = f"""# Dev · {common['task']}

Связанные чекпойнты проверены на общем банке наблюдений с исходным 500 мс дедлайном R8. Угловые ошибки в радианах. Задержки p50/p95 в миллисекундах. Открытие и закрытие оценены относительно размеченных событий. Эти данные не измеряют физический SR.

| Модель | MAE движение | MAE R8 | Модель | RPC | Начальные состояния | Первые планы | Принятые планы | Против эксперта после проекции | Закрытие вовремя | Открытие вовремя | Удержание | Ранние открытия | Прогноз открытия внутри R8 | Оба порога ширины |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
""" + "\n".join(table) + "\n"
    return common, metrics, markdown


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    common, models, markdown = summary(args.directory)
    if not (args.directory / "dev_summary.json").exists():
        write_new_json(args.directory / "dev_summary.json", dict(common, **MODEL_CONTRACT, models=models))
    (args.directory / "dev_summary.md").write_text(markdown, encoding="utf-8")


if __name__ == "__main__":
    main()
