# TRANSFER_TASK

Зафиксировано 2026-12-21. Перенос обоих рецептов на одну задачу MetaWorld.

## Задача

- Имя: `hammer-v3`
- Не reach и не push.
- Скрытый сдвиг: молоток смещается по XY, цель стоит, proprio в t=0 одинаковый.
- Проба на 12 стартах: `obj_std` XY = 0.0543 и 0.0315, Z = 0; `goal_std` = 0, 0, 0.
- Proprio t=0 по 40 эпизодам: средний std = 3.86e-08.
- Камеры: `corner` и `behindGripper`, 128×128×3.
- Состояние: `agent_pos` 9D.
- Промпт: `hammer a nail`.
- Рендер aicenter1: mean 100.81, neighbor_corr 0.978.

Почему hammer: из списка disassemble, hammer, assembly, stick-pull, door-open у hammer скриптовый эксперт был 20/20 на пробе, сдвиг молотка виден на кадре, цель не двигается. У assembly объект на этой пробе не смещался, `image_std` 0.17.

## Данные

- Zarr: `$HOME/mw_avla/data/oat_single/hammer_scripted_v2.zarr`
- 40 эпизодов, 2679 кадров.
- Старты: `$HOME/mw_avla/reports/hammer_scripted_v2_inits.json`, ключи `task`, `seed`, `T`, `rand_vec`.
- Сбор: первые 40 задач `MT1("hammer-v3", seed=0)`, seed = номер задачи. Успех сбора 40/40.
- Сырой replay сохранённых команд: 40/40.
- Box-close zarr не удалялся: 40 эпизодов, 4364 кадра, 184M.

## Кодек

- Свой: `$HOME/mw_avla/codecs/hammer_rvq_fit`.
- База: `ZibinDong/ActionCodec-Base-RVQft`. `box_close_rvq_fit` для hammer не использовался и остался на месте, 565M.
- Лучший replay: шаг фита 500, **36/40**.
- Стартовый x на первом кадре 40 эпизодов: L1 **0.0229**, corr 0.9982, pred_std 0.4908, true_std 0.4908.

## Рецепты

Оба: SmolVLA 2.2B, vision frozen, text LoRA r=16 alpha=32, 24 слоя, план 20, горизонт исполнения 8, `max_t=200`, замкнутый контур, aicenter1 GPU1.

- 512: `action_hidden_size` 512, `action_intermediate_size` 2048. Конфиг `bar_mw_hammer_2p2b_half.yaml`. Каталог `/tmp/labuser_mw_ckpts/hammer_2p2b_half`.
- 256: то же, только ширина 256 и intermediate 1024. Конфиг `bar_mw_hammer_2p2b_expert256.yaml`. Стартует после эвала 512.

Длина сравнения: 1200 шагов. Чекпоинты каждые 100. `best` только по среднему успеху двух повторов на тех же 40 стартах.

## Статус на момент записи

- 512 учится, pid 883206, сохранены шаги 100, 200, 300.
- 256 ещё не запущен.
- Таблиц эвала hammer пока нет.
- Досрочный стоп по двум подряд <10/40 в текущем раннере не включён: раннер идёт до 1200.

## Контекст box-close, отдельно

- Рецепт A: среднее 25.5 на шаге 700.
- Абляция 256: среднее 25.0 на шаге 1100.
- Это не результат hammer.
