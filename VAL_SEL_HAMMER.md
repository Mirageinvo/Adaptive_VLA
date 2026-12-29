# VAL_SEL_HAMMER — hammer-v3 clean

formula: `L1_h8 + L1_h20 + 0.1 * grip_BCE`

val_sel episodes: `{4, 8, 11, 19, 24, 27}`

Эти 6 индексов не входят в train 34: train = все эпизоды 0..39 кроме этого набора. Проверено по построению, 40 эпизодов в zarr.

grip_thr: 0.4 (hammer). Офлайн, 128 окон, seed 0.

Отбор `best.pt`: среднее двух повторов `SR_dev64`. `val_sel_loss` — только тай-брейкер при равном среднем.

| step | SR_r1 | SR_r2 | SR_mean | val_sel_loss | L1_h8 | L1_h20 | grip_BCE |
|---|---:|---:|---:|---:|---:|---:|---:|
