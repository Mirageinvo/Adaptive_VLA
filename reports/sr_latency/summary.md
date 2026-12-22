# Adaptive VLA confirmation results and plan latency

Snapshot from 22 December 2026. SR is success rate on the named evaluation bank. Two-seed SR is the equal-weight mean of the two training runs on the same starts. Latency is batch-one plan time on V100, in milliseconds. A dash marks an unavailable latency for the listed weights and configuration.

[Pareto figure](pareto.png) · [Vector PDF](pareto.pdf) · [SmolVLA paired results and provenance](smolvla_two_seed_contrasts.json)

| Benchmark and bank | Policy | Successes | SR | Plan p50 / p95 (ms) | Timing scope |
|---|---|---:|---:|---:|---|
| LIBERO-Long BAR, confirm500 | Native BAR | 441/500 | 88.20% | 207.40 / 255.06; 204.89 / 209.83 | Two monitored repeats of the same BAR |
| LIBERO-Long BAR, confirm500 | K-34 L8 | 440/500; 436/500 | 87.60% | 72.74 / 87.60; 71.56 / 74.04 | Seeds 0, 1 |
| LIBERO-Long BAR, confirm500 | K-34 L16 | 452/500; 463/500 | 91.50% | 100.40 / 103.08; 99.20 / 102.11 | Seeds 0, 1 |
| LIBERO-Long BAR, confirm500 | K-34 L24 | 457/500; 462/500 | 91.90% | 129.12 / 159.75; 127.81 / 130.71 | Seeds 0, 1 |
| Square, starts 60000–60255 | BAR 16k | 128/256 | 50.00% | 315.04 / 322.35 | Confirmed checkpoint |
| Square, starts 60000–60255 | BAR 32k | 160/256 | 62.50% | 315.89 / 320.88 | Confirmed checkpoint |
| Square, starts 60000–60255 | BAR 36.5k | 146/256 | 57.03% | — | Equal-update baseline |
| Square, starts 60000–60255 | BAR Complete 36k | 147/256 | 57.42% | — | Tail-window control |
| Square, starts 60000–60255 | BAR Padded 36k | 147/256 | 57.42% | — | Tail-window control |
| Square, starts 60000–60255 | K-26 Tree | 171/256; 152/256 | 63.09% | 173.88 / 176.92 | Seed 101 timing |
| Square, starts 60000–60255 | K-26 Flat | 175/256; 145/256 | 62.50% | — | Seeds 101, 102 SR |
| Square, starts 60000–60255 | K-34 Tree +4k L24 | 194/256; 195/256 | 75.98% | 168.88 / 171.13 | Seed 101 timing |
| Square, starts 60000–60255 | K-34 Flat +4k L24 | 199/256; 196/256 | 77.15% | 165.7 / — | Seed 101, archived p50 summary |
| Square, starts 55000–55255 | K-34 Tree +4k L8 | 7/256 | 2.73% | 114.26 / 115.83 | Same seed-101 checkpoint across exits |
| Square, starts 55000–55255 | K-34 Tree +4k L16 | 130/256 | 50.78% | 141.80 / 143.87 | Same seed-101 checkpoint across exits |
| Square, starts 55000–55255 | K-34 Tree +4k L24 | 209/256 | 81.64% | 168.88 / 171.13 | Same seed-101 checkpoint across exits |
| Square, historical long-checkpoint fresh256 | K-34 Tree +40k L8 / L16 / L24 | — | 52.0%; 73.0%; 79.7% | 113.8; 140.4; 166.8 p50 | Archived summary of the three exits |
| Square, starts 55000–55255 | K-34 Flat +40k L8 | 169/256 | 66.02% | — | Exact final checkpoint |
| Square, starts 55000–55255 | K-34 Flat +40k L16 | 194/256 | 75.78% | — | Exact final checkpoint |
| Square, starts 55000–55255 | K-34 Flat +40k L24 | 201/256 | 78.52% | — | Exact final checkpoint |
| Can, common Padded confirm256 | BAR 52.5k | 223/256 | 87.11% | — | Equal-update baseline |
| Can, common Padded confirm256 | K-26 Tree | 240/256; 241/256 | 93.95% | — | Seeds 101, 102 |
| Can, common Padded confirm256 | K-34 L8 | 147/256; 148/256 | 57.62% | — | Seeds 101, 102 |
| Can, common Padded confirm256 | K-34 L16 | 241/256; 235/256 | 92.97% | — | Seeds 101, 102 |
| Can, common Padded confirm256 | K-34 L24 | 248/256; 246/256 | 96.48% | — | Seeds 101, 102 |
| Lift, starts 64000–64255 | Padded BAR 20k | 200/256 | 78.12% | — | Audited shared first frame |
| Lift, starts 64000–64255 | Padded BAR 40.5k | 219/256 | 85.55% | — | Equal-update baseline |
| Lift, starts 64000–64255 | K-26 Tree / Flat | 256/256; 254/256 | 100.00%; 99.22% | — | Audited shared first frame |
| Lift, starts 64000–64255 | K-34 Tree L8 / L16 / L24 | 182/256; 256/256; 256/256 | 71.09%; 100.00%; 100.00% | — | Same Tree checkpoint across exits |
| Lift, starts 64000–64255 | K-34 Flat L8 / L16 / L24 | 182/256; 254/256; 253/256 | 71.09%; 99.22%; 98.83% | — | Same Flat checkpoint across exits |
| SmolVLA, confirm300 | Native FM-10 | 189/300 | 63.00% | 297.33 / 302.72 | Frozen primary table anchor |
| SmolVLA, confirm300 | Native FM-1 | 184/300 | 61.33% | 98.09 / 102.07 | Native fast control |
| SmolVLA, confirm300 | FM-10 +4k | 216/300 | 72.00% | 304.40 / 309.38 | Checkpoint selected on dev100 |
| SmolVLA, confirm300 | FM-10 +30k | 193/300 | 64.33% | 296.60 / 301.14 | Equal-update baseline |
| SmolVLA, confirm300 | FM-1 +30k | 205/300 | 68.33% | 99.07 / 100.91 | Same weights as FM-10 +30k |
| SmolVLA, confirm300 | Tree +24k L6 | 205/300 | 68.33% | 82.67 / 84.25 | Seed 101 |
| SmolVLA, confirm300 | Tree +24k L10 | 212/300 | 70.67% | 89.87 / 103.46 | Seed 101 |
| SmolVLA, confirm300 | Tree +24k L16 | 201/300 | 67.00% | 99.71 / 101.68 | Seed 101 |
| SmolVLA, confirm300 | Tree +28k L16 | 200/300 | 66.67% | 99.46 / 102.32 | Seed 101, selected on dev100 |
| SmolVLA, confirm300 | Tree +30k L6 | 213/300; 226/300 | 73.17% | 83.29 / 85.30 | Seeds 101, 102 SR; seed 101 timing |
| SmolVLA, confirm300 | Tree +30k L10 | 217/300 | 72.33% | — | Seed 102 |
| SmolVLA, confirm300 | Tree +30k L16 | 201/300; 211/300 | 68.67% | 100.18 / 103.05 | Seeds 101, 102 SR; seed 101 timing |
| SmolVLA, confirm300 | Flat +30k L6 | 214/300 | 71.33% | 83.46 / 85.58 | Seed 101 |
| SmolVLA, confirm300 | Flat +30k L16 | 189/300 | 63.00% | 97.60 / 99.31 | Seed 101 |

## Matched effects

| Contrast | ΔSR, pp | Paired 95% CI, pp |
|---|---:|---:|
| LIBERO BAR, K-34 L16 vs BAR | +3.30 | [+0.20, +6.50] |
| LIBERO BAR, K-34 L16 vs L24 | −0.40 | [−2.60, +1.70] |
| Square, short Tree L24 vs BAR 36.5k | +18.95 | [+12.50, +25.39] |
| Square, short Tree L24 vs short Flat L24 | −1.17 | [−5.47, +3.12] |
| Square, Adaptive vs Baseline | +1.37 | [−2.54, +5.27] |
| Can, K-34 L24 vs BAR 52.5k | +9.38 | [+5.08, +13.87] |
| Lift, K-34 L16 or L24 vs BAR 40.5k | +14.45 | [+10.16, +18.75] |
| SmolVLA, Joint L6 vs native FM-10 | +10.17 | [+4.67, +15.67] |
| SmolVLA, Joint L6 vs FM-10 +4k | +1.17 | [−4.00, +6.34] |
| SmolVLA, Joint L6 vs FM-10 +30k | +8.83 | [+3.17, +14.50] |
| SmolVLA, Joint L6 vs FM-1 +30k | +4.83 | [−0.67, +10.33] |
| SmolVLA, Joint L6 vs own L16 | +4.50 | [−0.67, +9.67] |

SmolVLA's additional two-seed intervals are pointwise. The bootstrap draws 30 starts per task, sharing each draw across both training seeds. Training-seed means describe these two seeds.

## Timing and figure provenance

- LIBERO BAR timings use `cds2:reports/k34_k33_confirm500_run/resident_cuda1.7xBnqM/` and the original confirm500 observation bank. The figure averages the two measured p50 values. On seed 0 the third BAR round had a median of 252.27 ms, compared with 206.44 and 204.60 ms earlier. The complete host log shows the timing processes and one resident CUDA context. The resident context's SM and memory activity fields were unreported.
- Square K-34 exits in the figure use the short seed-101 checkpoint at starts 55000–55255 and its exact V100 latency report `cds2:data/robomimic/square_ph_v15/square_k34_clean_latency_v100.tOiDAu/latency.json`. The two-seed main comparison uses starts 60000–60255. The K-26 Tree and BAR 16k latency come from `clean_latency_v100.8PXXox/latency.json` with the same weights as their confirm reports. The historical Tree +40k row uses the prior experiment summary. The raw long-run report could not be reopened during this status check.
- The SmolVLA panel uses seed 101 for both Tree SR and latency. Its native FM-10 point takes the 307.04 ms anchor from the same series as Tree L6. The main table uses the frozen primary summary, which takes the FM-10 median from a different reviewed timing series. Flat +30k L6 is shown alongside Tree +30k L6. See `aicenter1:reports/smolvla/libero_10/svla101_rgbref/confirm_30k/tables/results.md`.
- Can and Lift are included in the table pending accepted latency reports. Transport still has codec diagnostics and no closed-loop BAR confirmation. Root-only is in progress. Other source paths and protocol details are recorded in the [measurement log](../../experiments/MEASUREMENTS.md).
