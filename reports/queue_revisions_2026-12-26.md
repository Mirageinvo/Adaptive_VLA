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
