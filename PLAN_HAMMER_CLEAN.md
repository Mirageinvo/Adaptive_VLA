# PLAN_HAMMER_CLEAN

Чистый прогон Adaptive_VLA на `hammer-v3`, GPU0, параллельно box-close.

Спека: `PROMPT_HAMMER_CLEAN.md`. Общие правила: `PROMPT_BOX_CLOSE_CLEAN.md`.

## Живой рецепт

Тот же, что уже шёл в box-close clean (`bar_mw_box_close_clean6000.yaml`):

- SmolVLA 2.2B, vision frozen, text LoRA r=16 alpha=32, expert 512, plan 20, execute 8
- кодек `hammer_rvq_fit`, replay 36/40
- 40 эпизодов hammer-v3, промпт `hammer a nail`
- `training_steps: 6000` не меняется; остановка чанка — `--stop-after-steps`
- batch 32, warmup 100, cosine до 6000, wd 1e-10, clip 1
- LR в живом `train_vla.py`: stack 1e-4, LoRA 1e-5, один cosine с шага 0

Оговорка для FINAL_REPORT: живой рецепт — warmup 100, wd 1e-10, один cosine; текст промпта (warmup 200, wd 0.01, две фазы 1000+5000) — устаревшая версия; hammer и box-close используют живой рецепт, иначе задачи не сравнимы. Промпты уже приведены к живому рецепту.

Первый `dev_64`/`screen_48` — один `rand_vec` (demo 0). Банки пересобраны: уникальные `rand_vec` и позы, без пересечения с train. Старые цифры не использовать. `screen_48` не эвалить до 6000.

Диск: ран остановился на `No space left on device`. Продолжен с `last.ckpt` шага 3000, эвал 3000 не повторялся. Несохранённый прогресс после 3000 потерян.

## Банки

- train 34 / val_sel 6: `{4, 8, 11, 19, 24, 27}`
- `dev_64` — отбор best
- `screen_48x2` — закрыт до конца

## Порядок

1. fullbar 6000, GPU0
2. кэш учителя с нового `fullbar/best.pt`
3. parents/flat, seed 0 и seed 1
4. screen, latency, парная статистика

Старый hammer BAR-1200 и текущие студенты hammer в Screen не входят.
