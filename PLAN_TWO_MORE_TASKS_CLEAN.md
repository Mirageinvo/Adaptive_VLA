# PLAN_TWO_MORE_TASKS_CLEAN.md — две новые задачи MetaWorld, идентично clean-ранам

Сохранён по запросу. Общие правила — `PROMPT_BOX_CLOSE_CLEAN.md`. Живой рецепт важнее устаревшего текста про две фазы: warmup 100, wd 1e-10, один cosine с шага 0, stack 1e-4, LoRA 1e-5, бюджет 6000, остановка `--stop-after-steps`.

Выбраны `stick-pull-v3` и `disassemble-v3`. `coffee-pull-v3` не взят: это второй pull, а не новый тип манипуляции.

Не трогать `box_close_clean_*`, `hammer_clean_*` и их артефакты. `screen_48` новых задач не эвалить до конца студентов. s1 не стартовать, пока не закрыт s0; при нехватке времени оставить single-seed.

Диск: перед fullbar нужно место под `latest/last.ckpt` и `best.pt`. Старые MetaWorld-прогоны не удалять без разрешения.
