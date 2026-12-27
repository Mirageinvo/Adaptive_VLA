# Версии исходников экспериментальных очередей, 26 декабря 2026

| Очередь | Исходники | Запись на кластере |
|---|---|---|
| Square SR, CL/CU и профили на aicenter1 | `7d31ae8fa03e3c40ef65dacc882a4d81408a2a5b` | `reports/square_prefix_followup_7d31ae8`, `reports/square_clcu_a100_7d31ae8` |
| Parent Permutation на aicenter1 | Изолированный архив `185c649293865dbca30f904cbb8482e43b2c2dfa` | `reports/square_parent_permutation_185c649`, поле `parent_intervention.implementation_sha256` |
| Исходный Temporal Locality на aicenter1 | Базовые модули `7d31ae8` и изолированный скрипт диагностики | `reports/square_temporal_diagnostics_185c649`, поле `implementation_sha256` |
| Geometry seed 102 и Geometry Intervention на aicenter1 | Диагностики поверх `457dabe86f6f868f8d13f8c93389642b3ee887da`, загрузчик из базового checkout | `reports/square_geometry_457dabe_p0/{checkout_revision.txt,diagnostic_sha256.txt}` |
| Learned Mixing и Mean Prior на aicenteritl | `7d31ae8fa03e3c40ef65dacc882a4d81408a2a5b` | `reports/square_mixing_7d31ae8` |
| Новые диагностики Learned Mixing на aicenteritl | Диагностики поверх `457dabe86f6f868f8d13f8c93389642b3ee887da` | `reports/square_geometry_457dabe_learned/{checkout_revision.txt,diagnostic_sha256.txt}` |
| Fixed Mixing и Gated24 на aicenter3 | `7d31ae8fa03e3c40ef65dacc882a4d81408a2a5b` | `data/square_parent_mix_aicenter3_7d31ae8` |
| Matched-readout на aicenter3 | Отдельная копия пилота и модели поверх `457dabe86f6f868f8d13f8c93389642b3ee887da` | `data/square_progressive_matched_457dabe/{checkout_revision.txt,diagnostic_sha256.txt}`, хеши в `pilot.json` |
| Geometry Fixed Mixing на aicenter3 H100 №5 | Изолированная диагностика с обновлённой обработкой фиксированных сеток | `reports/square_geometry_457dabe_fixed/{checkout_revision.txt,diagnostic_sha256.txt}` |
| LIBERO Flat16 на ccmplanner | Архив инференса `9e3274fcb18ded0b5d4665be6137ae3de5c9d109`, отдельный раннер из `7d31ae8` | `reports/libero_flat16_20261226/flat16_L{16,24}/plan.json`, поля `runner_sha1` и `source_plan_sha1` |
| Geometry Can и Lift на ccmplanner | Изолированные диагностики поверх `457dabe86f6f868f8d13f8c93389642b3ee887da` | `reports/geometry_can_lift_457dabe/{checkout_revision.txt,diagnostic_sha256.txt}` |
| Parent Permutation seed 102 | Архив `185c649293865dbca30f904cbb8482e43b2c2dfa` на aicenter1 | `reports/square_parent_permutation_seed102_185c649/source_revision.txt` |
| Дополнительные перестановки seed 101 | Изолированные изменения поверх `8fae02eda79c29238208cc5079fc046d6ead21a2` на aicenteritl | `reports/square_parent_permutation_seed101_8fae02e/{checkout_revision.txt,diagnostic_sha256.txt}` |
| Полный matched Tree vs Progressive Flat | Изолированный раннер поверх `8fae02eda79c29238208cc5079fc046d6ead21a2`, H100 №5 для seed 101 и H100 №2 для seed 102 | `data/square_progressive_full_8fae02e/seed_{101,102}/{checkout_revision.txt,diagnostic_sha256.txt}` |
| Distance, Geometry Intervention и Locality | Изолированные диагностики поверх `8fae02eda79c29238208cc5079fc046d6ead21a2` | `reports/square_mechanism_probes_8fae02e_{a1,itl,a3}/diagnostic_sha256.txt` |
| Fixed Mixing и Gated24 dev64 | Раннер `7d31ae8fa03e3c40ef65dacc882a4d81408a2a5b` на aicenteritl | `reports/square_fixed_gated_sr_8fae02e/checkout_revision.txt` |
| SR и A/A matched-пары 500 шагов | Отдельный раннер поверх `31247da2123a7f2b6c05ce953c5e8f4d6027e702` на aicenter3, H100 №5 | `reports/square_progressive_sr_31247da/diagnostic_sha256.txt`. OSMesa загружается с системной `libstdc++.so.6` через `LD_PRELOAD` только в диагностическом процессе. |
| Обратные сдвиги, дальние обмены и matched query control | Диагностики поверх `31247da2123a7f2b6c05ce953c5e8f4d6027e702` на aicenter1 и aicenter3 | `reports/square_distance_31247da_{a1,a3}/diagnostic_sha256.txt` |
| Оценки после полного обучения matched-пары | Диагностики и SR-раннер поверх `31247da2123a7f2b6c05ce953c5e8f4d6027e702`, на исходной H100 каждого сида | `reports/square_distance_full_31247da/seed_{101,102}/diagnostic_sha256.txt` и `reports/square_progressive_full_sr_31247da/seed_{101,102}/diagnostic_sha256.txt` |
| SR дистанционных сдвигов и Geometry Intervention | Изолированные раннеры поверх `31247da2123a7f2b6c05ce953c5e8f4d6027e702` на aicenter1 | `reports/square_distance_sr_31247da/diagnostic_sha256.txt`, `reports/square_geometry_sr_31247da/diagnostic_sha256.txt` |
| Дальние обмены seed 102 и совместный анализ с seed 101 | Изолированный раннер поверх `3b6c8db697bb57434918143f0609b7eac3dca6a8` на aicenter1 | `reports/square_distance_far_3b6c8db/{diagnostic_sha256.txt,two_seed_far.json}` |
| Geometry Intervention с последовательностью доноров | Ожидавшая очередь переключена до первого эпизода на изолированный раннер поверх `3b6c8db697bb57434918143f0609b7eac3dca6a8` | `reports/square_geometry_sr_31247da/diagnostic_sha256.txt`, `geometry_donors` в эпизодах G02 |
| Совместные наклоны и SR двух сидов matched-пары | CPU-анализ поверх `3b6c8db697bb57434918143f0609b7eac3dca6a8` на aicenter3 | `reports/square_progressive_joint_3b6c8db/diagnostic_sha256.txt` |
| Финальный парный анализ LIBERO L16 и L24 | CPU-анализатор поверх `2d18ea424a3c3036fc1d5d80a187d97e907f2379` на ccmplanner | `reports/libero_flat16_20261226/joint_final_code.sha256` и `joint_L{16,24}_500.json` |
| Square, аддитивность предсказанных действий | Изолированный офлайн-прогон поверх `dc052b1e255ff2d05b9a7934f34ac9ae39da65c2` на aicenter1. Исходные окна, чекпойнты и значения MAE совпали с предыдущим прогоном | `reports/square_far_action_additivity_dc052b1/{diagnostic_sha256.txt,joint.json}` |
| Возобновление Geometry Intervention | G02–G04 используют исправленный вход состояния поверх `dc052b1e255ff2d05b9a7934f34ac9ae39da65c2` | `reports/square_geometry_sr_31247da/donor_state_fix.sha256` |
| Парный latency LIBERO L16 и L24, seed 0 | `libero_matched_latency.py` с архивными моделями `9e3274fcb18ded0b5d4665be6137ae3de5c9d109` на ccmplanner. Входы экспортированы из исходного кэша LIBERO на cds2 | `reports/libero_flat16_20261226/paired_latency/{inputs.sha256,queue.log}` |
