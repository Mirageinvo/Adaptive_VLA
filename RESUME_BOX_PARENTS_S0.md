# Resume note — parents_attn24 box-close s0

- Resumed 2026-12-22 from `step1500.pt` (pid 939559), weights-only.
- Pre-kill process had reached ~1701 without a newer save; rolled back to 1500 (also provisional best by val_sel_loss 0.1424 among 500/1000/1500).
- AdamW moments reset. Batch order not continuous (RNG reseeded as `seed + 1000*start`).
- **LR check:** resume enters `phase=main` with loop `u=1500`, `phase_u=500`. Cosine uses `(phase_u-200)/(8000-200)`, not warm restart.
  - expert ≈ 1.9927e-5 (≈99.6% of 2e-5 peak)
  - lora ≈ 9.9635e-6
  - new ≈ 9.9635e-05
  - Not warm (~1.5e-6) and not main warm-start (~1e-7).
- Log evidence: `PHASE main` then `{'u': 1501, ..., 'resumed_from': 1500}`.
- Confound for parents vs flat: parents has one AdamW reset at 1500; flat will train 0→9000 continuously. Document in FINAL_REPORT.md.
