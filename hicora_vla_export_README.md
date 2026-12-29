---
license: mit
tags:
  - robotics
  - metaworld
  - vla
  - action-codec
---

# HiCora VLA — артефакты чистых MetaWorld-экспериментов

Это хранилище артефактов статьи. На кластере исходные файлы не удалялись: сюда выгружена копия нужных для статьи весов, банков, отчётов и данных.

Репозиторий: [gadzhiaskhabaliev/HiCora_VLA](https://huggingface.co/gadzhiaskhabaliev/HiCora_VLA)

Снимок: 2026-12-28. Задачи `box-close`, `hammer`, `stick-pull` и `disassemble` закрыты: есть `dev_64`, `screen_48x2`, latency и парная статистика. Задачи `coffee-push` и `door-open` ещё идут: BAR и `parents_attn24_s0` обучены, `flat_attn24_s0` на момент снимка ещё учился, закрытый `screen_48x2` для них не запускался. Их текущие `best.pt` могут смениться до конца отбора.

## Что сравнивается

Три политики на каждой задаче, один сид `s0`.

| политика | смысл |
|---|---|
| `fullbar` | BAR-учитель, SmolVLA 2.2B |
| `parents_attn24_s0` | студент с деревом родителей, attention 24 |
| `flat_attn24_s0` | плоский студент, attention 24 |

Живой рецепт обучения: warmup 100, weight decay `1e-10`, один cosine с шага 0, stack `1e-4`, LoRA `1e-5`, clip 1, накопление batch 32, бюджет 6000 шагов. Vision заморожен, text LoRA `r=16`, action expert 512. План 20, исполнение 8, `max_t=200`. Камеры `corner` и `behindGripper`, 128×128. Состояние `agent_pos` 9D.

Отбор `best.pt` идёт по среднему двух повторов `dev_64` с шага 1000 каждые 500 шагов до 6000. При равном успехе берётся меньший `val_sel_loss = L1_h8 + L1_h20 + 0.1 * grip_BCE`. `dev_64` — банк отбора, не закрытый тест. Финальная цифра для закрытых задач — `screen_48x2`: 48 сцен × 2 повтора = 96 эпизодов.

Студенческий `best.pt` хранит только веса, без optimizer. Второй сид не запускался.

## Закрытый тест screen_48x2

Успехи из 96.

| политика | box-close | hammer | stick-pull | disassemble |
|---|---:|---:|---:|---:|
| fullbar | 55/96 | 82/96 | 66/96 | 7/96 |
| parents_attn24_s0 | 70/96 | 83/96 | 83/96 | 2/96 |
| flat_attn24_s0 | 69/96 | 86/96 | 82/96 | 4/96 |

Подробности, доверительные интервалы и оговорки:

- `reports/FINAL_REPORT.md` — box-close и hammer
- `reports/FINAL_REPORT_TWO_TASKS.md` — stick-pull и disassemble, плюс сводка четырёх задач

Кратко по парным контрастам на закрытом тесте:

- box-close: студенты выше fullbar по точке, интервалы пересекают 0
- hammer: разрыв, видный на `dev_64`, на закрытом тесте почти не сохранился
- stick-pull: оба студента выше fullbar, интервалы parents−fullbar `[5.2, 30.2]` и flat−fullbar `[3.1, 30.2]` не пересекают 0; parents и flat близки
- disassemble: все три политики слабые; интервалы пересекают 0 или касаются его

## Отбор на dev_64

Среднее двух повторов, успехи из 64. Это не закрытый тест.

| политика | box-close | hammer | stick-pull | disassemble | coffee-push | door-open |
|---|---:|---:|---:|---:|---:|---:|
| fullbar | 35.0, шаг 3000 | 56.0, шаг 5500 | 46.0, шаг 4000 | 9.0, шаг 3000 | 14.0, шаг 2000 | 64.0, шаг 3000 |
| parents_attn24_s0 | 43.0, шаг 3500 | 60.5, шаг 2500 | 54.0, шаг 4500 | 5.0, шаг 2500 | 16.5, шаг 3000 | 64.0, шаг 3500 |
| flat_attn24_s0 | 46.0, шаг 3500 | 59.5, шаг 5000 | 50.0, шаг 5000 | 8.0, шаг 4000 | 15.5, шаг 1500, отбор не закончен | 64.0, шаг 1000, отбор не закончен |

Для coffee-push и door-open числа `flat` — текущий лучший чекпоинт на момент снимка, обучение ещё не дошло до 6000.

## Как устроен эксперимент

1. 40 демонстраций скриптового эксперта.
2. Отдельный RVQ-кодек задачи. Порог приёмки: replay не ниже 29/40.
3. Банки `dev_64` и `screen_48` с уникальными `rand_vec` и позами, без пересечения с train 34, demo 40 и друг с другом.
4. Fullbar на 6000 шагов, затем кэш учителя: 256 окон из 34 train-эпизодов.
5. Студенты `parents_attn24` и `flat_attn24`, сид 0.
6. Для закрытых задач: один `screen_48x2`, latency, парная статистика, итоговый отчёт.

Кэш учителя лежит в `reports/<task>_clean/teacher_cache.json`. Хэш fullbar, с которого он снят, записан в том же файле и в `CACHE_SHA.json`.

## Структура

```text
README.md
MANIFEST.sha256
reports/
  FINAL_REPORT.md
  FINAL_REPORT_TWO_TASKS.md
  <task>_clean/          банки, split, val_sel, screen, latency, stats, картинки
configs/                 clean-конфиги fullbar на 6000 шагов
checkpoints/<task>/
  fullbar/best.pt
  parents_attn24_s0/best.pt
  flat_attn24_s0/best.pt
  */best_meta.json
codecs/<task>_rvq_fit/
  best.pt
  hf/                    экспорт кодека для загрузки
data/<task>_scripted_v2.zarr
```

Имена задач в путях: `box_close`, `hammer`, `stick_pull`, `disassemble`, `coffee_push`, `door_open`.

В `reports/box_close_clean/BAD_ONE_POSE` и `reports/hammer_clean/BAD_ONE_POSE` лежит отброшенный первый банк, где сценарии схлопнулись в одну позу. В сравнение статьи он не входит.

## Веса

| путь | что внутри |
|---|---|
| `checkpoints/*/fullbar/best.pt` | полный BAR, около 4.7 ГиБ |
| `checkpoints/*/parents_attn24_s0/best.pt` | студент, только веса |
| `checkpoints/*/flat_attn24_s0/best.pt` | студент, только веса |
| `codecs/*_rvq_fit/best.pt` | лучший чекпоинт кодека |
| `codecs/*_rvq_fit/hf/` | тот же кодек в формате Hugging Face |

`best_meta.json` рядом с весами содержит шаг, успех `dev_64`, причину выбора и SHA256 файла.

Проверка целостности после скачивания:

```bash
sha256sum -c MANIFEST.sha256
```

## Данные и банки

`data/*_scripted_v2.zarr` — 40 демонстраций задачи.

В `reports/<task>_clean/`:

- `demo_split.json` — 34 train / 6 val_sel
- `dev_64.json`, `dev_64_inits.json` — банк отбора
- `screen_48.json`, `screen_48_inits.json` — закрытый банк
- `BANKS_SHA.json` — хэши банков и проверка дизъюнктности
- `pose_disjoint.json` — для задач, где эта проверка сохранялась отдельно
- `grip.json` — порог схвата, если записывался
- `render_*.png` — контрольные кадры

Банки `screen_48` для coffee-push и door-open уже собраны, но закрытый прогон по ним ещё не сделан.

## Отчёты по задаче

В каждом `reports/<task>_clean/`:

- `VAL_SEL*.md` — таблица отбора по шагам
- `fullbar/`, `parents_attn24_s0/`, `flat_attn24_s0/` — сырые `dev_64`, `val_sel` и, где прогон закрыт, `screen48_r1/r2`
- `stats.json` и `latency.json` — только у четырёх закрытых задач
- `codec_fit.json` / `codec_verified.json` — для coffee-push и door-open

Протоколы и планы лежат рядом с отчётами: `PLAN_*`, `PROMPT_*`, `PAIR_PROTOCOL*`, `RECIPE_LIVE_CAVEAT.md`.

## Latency

Замер batch=1: 50 прогрев и 100 измерений. В таймере preprocess, forward/generate и decode. Рендер снаружи. `fullbar_cached` не измерялся.

На box-close и hammer p50 fullbar около 230–240 мс, студенты около 110–120 мс. На stick-pull и disassemble порядок тот же. Пик VRAM студентов выше, потому что при загрузке рядом держится ствол учителя. Подробные таблицы — в итоговых отчётах и `latency.json`.

## Оговорки

- Один сид `s0`.
- `dev_64` использовался для выбора чекпоинта. Сравнивать политики для статьи нужно по `screen_48x2`.
- Coffee-push и door-open в этот снимок входят частично.
- Старый короткий BAR и отброшенный банк из одной позы в чистое сравнение не входят.
- Результат получен на отдельных задачах MetaWorld, не на MT50.
- Train loss не использовался как доказательство.

## Скачать

```bash
# Make sure git-xet is installed (https://hf.co/docs/hub/git-xet)
git xet install
git clone https://huggingface.co/gadzhiaskhabaliev/HiCora_VLA
```

Либо точечно:

```bash
hf download gadzhiaskhabaliev/HiCora_VLA --local-dir HiCora_VLA
```
