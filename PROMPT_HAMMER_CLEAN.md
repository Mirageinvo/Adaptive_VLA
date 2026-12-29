# PROMPT_HAMMER_CLEAN.md — чистый прогон Adaptive_VLA на `hammer-v3` (параллельно `box-close`)

## 0. Как пользоваться

Сохрани как `$HOME/mw_avla/reports/PROMPT_HAMMER_CLEAN.md`, держи открытым. Всё идентично `PROMPT_BOX_CLOSE_CLEAN.md`, кроме задачи, GPU, данных/кодека/промпта и путей — они ниже. Если что-то в этом файле противоречит `PROMPT_BOX_CLOSE_CLEAN.md` — приоритет у `PROMPT_BOX_CLOSE_CLEAN.md` (общие правила), а здесь — только hammer-специфика.

## 1. Контекст (что есть и что не трогать)

**Рецепт A (зафиксирован, не меняется):** SmolVLA 2.2B (`SmolVLM2-2.2B-Instruct`), vision frozen, text LoRA r=16 alpha=32 (~6.29M), action expert ширина 512 (1024→512, слои 24), горизонт 8, план 20, **кодек `hammer_rvq_fit`** (replay 36/40), данные **40 эпизодов hammer-v3** (zarr, старты seed + rand_vec), промпт **`hammer a nail`**. Train: 6000 обновлений, batch 32, warmup 100, cosine до 6000, wd 1e-10, clip 1, stack 1e-4, LoRA 1e-5, один cosine с шага 0. Loss: masked L1 руки + 0.1 BCE схвата.

**Историческое (не для Screen, не удалять):** старый hammer BAR-1200 (35.5/40 на 1100), старые студенты hammer (`parents` 81, `hammer_rvq_fit` replay 36/40), `TRANSFER_TASK.md`, `BEST_RECIPE.md`, `VAL_SEL.md`, `PAIR_PROTOCOL.md`, `latency_early.json`, `B_CLOSED.md`. **Старый BAR-1200 — исторический, в новом сравнении не используется.** Текущие студенты hammer — **выбросить**, перезапуск с нуля.

**`fullbar_cached`:** ранее зафиксировано — не эквивалентен `fullbar` (finding). В Screen не участвует; повторно не гонять.

**Чужое/запрещённое:** `pid 3472561` (не убивать, не занимать его память), **AI4** (битый рендер — не использовать), сломанные веса (не возобновлять), длинный фит BAR (4000–8000) не запускать, expert дальше 256 не резать, K-54/K-52/K-53/T32/KEEP_rescue не запускать.

**Параллельность:** `box-close` clean уже идёт на **GPU1** (pid 2655018). `hammer` clean — на **GPU0**, если свободна (проверить `nvidia-smi`; `pid 3472561` не на GPU0). Если GPU0 занята — ждать, не убивать, не ставить на GPU1 (там идёт box-close). Один тренировочный прогон на GPU (2.2B bf16 + оптимизатор ≈ 15–20 GB VRAM).

## 2. Железные ограничения

- Работать строго на **GPU0** (`CUDA_VISIBLE_DEVICES=0`); AI4 не использовать. Перед запуском — `nvidia-smi`, проверить свободную память (≥ 20 GB), `pid 3472561` не на GPU0.
- **Проверка рендера:** сохранить 1 контрольный PNG-кадр `hammer-v3`, проверить (mean 20–200, neighbor_corr ≥ 0.90). Если битая — не запускать.
- **Стиль:** штатные скрипты/конфиги (`train_vla.py`, `k26_train.py`, `bar_mw_valsel_offline.py`, `eval_bar_mw_closed_loop.py`). Не изобретать новых метрик.
- **Чистый рестарт:** без ручных остановок, без сброса AdamW. При падении — resume строго из `latest/last.ckpt` с `optimizer`/`scheduler`/`step`. После resume сверить `global_step`, порядок батчей, loss.
- **Диск:** максимум **2 файла** на прогон — `last.ckpt` (полный, один файл, перезапись каждые 200 шагов) и `best.pt` (только веса).
- **LR-расписание фиксировано на 6000.** `TRAINING.training_steps` в конфиге = **6000 на всех чанках, не меняется**. Остановка на target — `--stop-after-steps N`, **не** перезаписью `training_steps`.

## 2.1 Проверить до запуска (чеклист реализации)

1. `train_vla.py` — `--stop-after-steps` и `--resume` (полный Lightning ckpt с `optimizer_states`/`lr_schedulers`). **Уже проверено для box-close — те же флаги.**
2. `eval_bar_mw_closed_loop.py` — `--horizon 20` (план), `--execute 8` (исполнение), `--task hammer-v3`.
3. `bar_mw_valsel_offline.py` — существует, формула `L1_h8 + L1_h20 + 0.1 * grip_BCE`.
4. `dev_64_inits.json` для hammer — 64 сцены, не пересекается с 40 демо hammer. **`val_episodes` для hammer — 6 эпизодов, disjoint от train 34; зафиксировать конкретные индексы (например, `{4,8,11,19,24,27}` — проверить, что эти 6 не входят в train 34; если входят — выбрать другие 6 и записать в `VAL_SEL_HAMMER.md`).**
5. Путь resume/save: `$CKPT_DIR/latest/last.ckpt` (RollingDiskCheckpoint).
6. SHA `last.ckpt` / `best.pt` в лог и `best_meta.json`.
7. Eval грузит `best.pt` через `blob["state_dict"]` (weights-only) — для Screen.

## 3. Фиксация данных и банков (строго до обучения)

- **Демонстрации (40 эпизодов hammer-v3):** `train` 34 + `val_sel` 6. Зафиксировать SHA/JSON-манифест. **`val_sel` — 6 эпизодов, disjoint от train 34; конкретные индексы записать в `VAL_SEL_HAMMER.md`.**
- **`dev_64`** (64 сцены, seed + rand_vec, не совпадают с 40 демо hammer) — валидационный банк для отбора `best.pt`.
- **`screen_48x2`** (48 сцен × 2 повтора = 96 эпизодов, не пересекается с `dev_64` и 40 демо) — **закрытый тест**. Не использовать до конца.
- SHA/JSON всех банков — в лог до старта.

## 4. Единый бюджет и отбор `best.pt`

- **Бюджет: ровно 6000 шагов** для `fullbar`, `parents_attn24`, `flat_attn24`; одинаковое расписание: batch 32, warmup 100, cosine до 6000, wd 1e-10, clip 1, stack 1e-4, LoRA 1e-5, один cosine с шага 0.
- **Эвал на `dev_64`:** с шага **1000**, каждые **500 шагов** (1000, 1500, …, 6000 — 11 точек), **два повтора** (64 × 2 = 128 эпизодов).
- **`best.pt` — по среднему двух повторов** `SR_dev64_mean`; при равенстве — тай-брейкер по `val_sel_loss` (6 эпизодов, офлайн, 128 окон, `L1_h8 + L1_h20 + 0.1 * grip_BCE`). Запись в `VAL_SEL_HAMMER.md`.
- **`screen_48x2`** — не трогать до конца; финальный замер один раз, все 5 `best.pt`.

## 5. Порядок запуска (hammer, параллельно box-close)

1. **`fullbar`:** с нуля, 6000 шагов, отбор `best.pt` на `dev_64` (2 повтора, среднее) + тай-брейкер `val_sel_loss`. Заморозить `fullbar/best.pt`. Снять **учительский кэш (256 окон из `train`)** строго с этого `best.pt`, SHA.
2. **`parents_attn24`, seed 0:** с нуля, 6000 шагов, тот же живой рецепт (warmup 100, один cosine с шага 0), от нового `fullbar/best.pt` и кэша, отбор `best.pt` на `dev_64` (2 повтора, среднее) + тай-брейкер `val_sel_loss`.
3. **`flat_attn24`, seed 0:** то же (тот же учитель, кэш, сид 0, бюджет/расписание/батчи).
4. **`parents_attn24`, seed 1:** тот же рецепт, учитель, кэш, **другой сид инициализации (s1)**, 6000.
5. **`flat_attn24`, seed 1:** то же.
6. **`screen_48x2`:** один раз все 5 `best.pt` (`fullbar`, `parents_s0`, `flat_s0`, `parents_s1`, `flat_s1`) на 48 сценах × 2 повтора = 96 эпизодов на модель. Исходы по сценам (`case_id`, `seed`, `rand_vec`, `success`, `steps`).
7. **Latency:** на свободной GPU, `batch=1`, 50 прогрев + 100 замеров, `fullbar`, `parents_attn24`, `flat_attn24`; p50/p95, VRAM. `fullbar_cached` не гонять (finding).
8. **Парная статистика:** W/L, ΔSR = 100 × (W − L) / 96, 95% bootstrap CI (10 000 ресэмплов, стратификация по сценам; s0+s1 и отдельно по сидам) для `parents − fullbar`, `parents − flat`, `flat − fullbar`.

**Явно:** один учитель (`fullbar/best.pt`), один кэш (SHA), один сид (s0/s1) для пары; `s1` — тот же рецепт, другой сид; бюджет 6000 для всех. Старый hammer BAR-1200 — исторический, не для Screen; текущие студенты hammer — выбросить.

## 6. Что вернуть

- `PLAN_HAMMER_CLEAN.md` (сохранён), `VAL_SEL_HAMMER.md` (формула + таблица по 500-шаговой сетке), `PAIR_PROTOCOL_HAMMER.md` (dev_64 × 2, screen_48x2, latency, отбор по среднему двух повторов + `val_sel_loss`).
- Манифесты банков hammer (train 34 / val_sel 6, dev_64, screen_48x2) с SHA.
- `fullbar/best.pt` + SHA; учительский кэш (256 окон) + SHA.
- `parents_s0/best.pt`, `flat_s0/best.pt`, `parents_s1/best.pt`, `flat_s1/best.pt` + SHA.
- `screen_48x2.json`, `latency.json`, `stats.json` (W/L, ΔSR, 95% CI, по сидам и объединённо).
- `FINAL_REPORT_HAMMER.md`: сводка + оговорки.
- Подтверждение: AI4 не использовался, pid 3472561 не тронут, сломанные веса не возобновлялись, train loss доказательством не считался, `fullbar_cached` — finding (не в Screen), старый hammer BAR-1200 и текущие студенты не использованы.

## 7. Оговорки для статьи (обязательно)

- **Одна задача** (`hammer-v3`, tool use); обобщение на другие задачи MetaWorld / MT50 не проверялось.
- **Отбор `best`** — по среднему двух повторов на `dev_64` (128 эпизодов), тай-брейкер `val_sel_loss` (6 эпизодов, офлайн, 128 окон); `screen_48x2` — закрытый тест (48 сцен × 2 повтора).
- **Бюджет 6000** — выбранный; вопрос «мало ли» не исследовался; старый hammer BAR-1200 — исторический, не для Screen.
- **2 сида** (s0, s1).
- **LIBERO/robomimic** — результаты из плана научника, не воспроизводились.
- **`fullbar_cached`** — не эквивалентен `fullbar` (12/24 чанков, токены 91.6%, max diff 1.87); finding, не в Screen.
- **Latency** — на hammer; на других задачах не мерилось.
- **`val_sel`** — 6 эпизодов, офлайн, шумный, тай-брейкер.
- **Живой рецепт** — warmup 100, wd 1e-10, один cosine с шага 0, stack 1e-4, LoRA 1e-5. Прежний текст (warmup 200, wd 0.01, две фазы 1000+5000) — устаревшая версия. Hammer и box-close используют живой рецепт, иначе задачи не сравнимы.

## 8. Приоритет сокращений (если отстаёшь)

1. **Отказаться от seed 1** — single-seed оговорка. −~40 ч.
2. **`screen_48x2` → `screen_32x2`** — с оговоркой. −~30 мин/модель.
3. **`dev_64` → `dev_32` × 2 повтора** — шумнее. −~20 мин/эвал.
4. **Latency 100 → 50** — с оговоркой. −~5 мин.
5. **Отказаться от hammer целиком** (если GPU0 занята/не влезает) — тогда только box-close clean, честно «одна задача».

**Нельзя сокращать:** единый бюджет 6000, отбор по среднему двух повторов + `val_sel_loss`, `screen_48x2` закрытый (не в обучении), 3 политики (`fullbar`, `parents`, `flat`), latency, 2 сида (или честная оговорка single-seed).

## 9. Взаимодействие с box-close

- **`box-close` clean — GPU1, `hammer` clean — GPU0.** Не смешивать, не ставить hammer на GPU1, пока box-close идёт.
- **`screen_48x2` и latency для hammer** — после 6000 hammer; можно параллельно с box-close (разные GPU), но **не во время обучения** hammer.
- **Учительский кэш hammer** — строго с нового `fullbar/best.pt` (6000), не со старого (1200).
- **Если GPU0 занята** (чужим процессом или box-close) — **не запускать hammer**, ждать/очередь, не убивать чужое.

## 10. Первое действие (прямо сейчас)

1. `nvidia-smi` — свободна ли GPU0 (≥ 20 GB), `pid 3472561` не на GPU0, `box-close` (pid 2655018) на GPU1.
2. Сохранить контрольный PNG-кадр `hammer-v3`, проверить рендер (mean 20–200, neighbor_corr ≥ 0.90).
3. Проверить 7 пунктов §2.1 (флаги `--stop-after-steps`, `--resume`, `--execute 8`, `--task hammer-v3`, `bar_mw_valsel_offline.py`, `dev_64_inits.json` hammer = 64 disjoint, `val_episodes` hammer = 6 disjoint от train 34, `latest/last.ckpt`, SHA, eval грузит `state_dict`).
4. Подготовить манифесты hammer: train 34 / val_sel 6 (конкретные индексы в `VAL_SEL_HAMMER.md`), `dev_64`, `screen_48x2` (SHA/JSON).
5. Запустить **Шаг 1: `fullbar` 6000 шагов на `hammer-v3`**, `CUDA_VISIBLE_DEVICES=0`, `--task hammer-v3`, `--horizon 20 --execute 8`, `--n 64`, `--max-t 200`, отбор `best.pt` на `dev_64` × 2 повтора + тай-брейкер `val_sel_loss`.
