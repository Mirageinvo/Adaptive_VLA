# Tree mechanism experiments

The registered arms, budgets and dependencies are in `tree_ablation_queue.csv`. Use `tree_ablation.py` on the checked-out revision. Keep the existing Root-only seed 102 queue on its pinned checkout. Use an external JSON configuration on each cluster so the signed absolute source paths point to the cluster's actual assets.

The Square source directories on aicenter1 are under `data/robomimic/square_ph_v15/`.

| Configuration key | Verified source |
|---|---|
| `square_bar` | `bar_square_continue_32k.48VERp/checkpoints/step_016000` |
| `square_sources.101` | `tree_flat_40k_s101.FxD8B5/parents_attn24/checkpoints/step_016000` |
| `square_sources.102` | `square_replica_s102/seed102/tree/k26/checkpoints/step_016000` |

Both parents have 23,745 training windows and 2,609 validation windows and use complete windows. The existing Square Baseline directories are `split_pilot_s101_20261221/none` and `split_confirm_20261221/s102_none`. Supply the exact K-34 paths in `square_arms` as `S00_101`, `S00_102`, and so on. If CL resolves to the same signed chain as S00, put the same checkpoint in both locks and point the analysis entries at the same completed evaluation. If the K-26 parent or the K-34 training recipe differs, keep both arms separate.

SmolVLA defaults to `reports/smolvla/libero_10/svla101_rgbref` for the prepared data and `data/smolvla/libero_10/svla101_rgbref/frames` for the timing archive. `smolvla_weights` maps labels such as `J4_102` to exact `step_030000.pt` files. `smolvla_history` lists episode reports with task ID, original pose hash and settled state hash. Specify older runs when auditing the reserve. The resulting independence statement is limited to the archives that were checked.

## Training and development

Set `--config` to the external configuration. Use `smolvla_python` and `square_python` to override the standard cluster virtual environments. The training and rollout commands accept `--device` and `--gpu-uuid`. Pass `--dry-run` to print commands, source hashes and the requested device before launching. The run log contains the actual GPU UUID. A successful SmolVLA smoke includes a three-update run, a stop/resume comparison and one full episode per enabled head. Square smoke compares the K-26 source path, tests L24 warmup parity and evaluates all three exits. Square training uses fresh folders. An interrupted stage's weights and logs are retained for review.

```bash
python experiments/tree_ablation.py inventory --config study.json
python experiments/tree_ablation.py smoke --suite smolvla --arm J4 --seed 102 --config study.json
python experiments/tree_ablation.py fit --suite smolvla --arm J4 --seed 102 --stage short --config study.json
python experiments/tree_ablation.py dev --suite smolvla --arm J4 --seed 102 --step 4000 --config study.json
python experiments/tree_ablation.py fit --suite smolvla --arm J4 --seed 102 --stage long --config study.json
python experiments/tree_ablation.py smoke --suite square --arm S10 --seed 101 --config study.json
python experiments/tree_ablation.py fit --suite square --arm S10 --seed 101 --stage k34 --config study.json
python experiments/tree_ablation.py fit --suite square --arm CU --seed 101 --stage k26 --config study.json
python experiments/tree_ablation.py fit --suite square --arm CU --seed 101 --stage k34 --config study.json
```

The training commands write `train_cost.json` alongside the normal artifacts. It contains step ranges, update time, sampled CUDA times and peak memory per phase. Device events sample updates 21–52 of each phase or resumed segment. Wall time excludes validation and checkpointing. Use the training manifests to verify completed steps and aggregate the sessions.

## Matched evaluations

- For Square, provide `square_history` with the earlier completed and interrupted replay JSON files. `freeze --suite square --stage bank` enumerates the new 256 physical starts and records RGB and proprioception fingerprints. Run two separate `confirm --aa-probe` jobs with the same learned L24 weights and distinct `--out` paths. Run `aa --bank-path ... --left ... --right ...` before the main evaluations. Freeze policy weights with `freeze --suite square --bank-path ...` after both seeds in the relevant block are complete. Use separate `--out` paths for the short and full-chain locks.
- For SmolVLA, run `audit-reserve`, then freeze `--suite smolvla --bank confirm` and, after checking the archived exclusions, `--bank reserve`. Pass the archived FM-10 report to every known-bank `confirm`. For the reserve, run `reference --suite smolvla --selection ...` first, then use the resulting reserve FM-10 report as `--reference` on all eight L6 evaluations. Reports for the two banks are analyzed separately.
- Each analysis entry in `analysis` specifies `suite`, `bank`, `depth` and `reports`, a map from labels such as `T_102` to rollout JSON paths. Square `bank` is the start bank and `locks` lists its weight locks. SmolVLA `bank` is its selection and `reference` is its FM-10 report. `analyze` checks the signed starts and weights before writing paired CSV files, a Markdown summary and figures in `reports/tree_mechanisms_v1/analysis`.

## Timing and resource use

Use `timing --stage export|measure --suite ... --label ...` with `timing_series` in the configuration. A series defines `reference` and `out`. For SmolVLA, also set the three paths `smolvla_root`, `smolvla_prepared`, `smolvla_frames` and provide the series lists `reports` and `checkpoints`. Put native FM-10 first. For Square, supply `arms` as triples `[label, checkpoint_directory, rollout_report]`. Use a V100 with the normal occupancy checks for measurement. The timing and cost runners are separate processes.

Run `profile_tree_cost.py` on the same weights and an exact rollout report. SmolVLA supports the whole path and the action decoder with a prepared prefix. Square currently measures the whole path, including the ActionCodec for BAR. Its shared VLM/expert attention is measured jointly. The estimator counts matrix multiplications, linear layers, convolutions and supported attention kernels. It saves unsupported operators and uses dense-equivalent FLOPs, so the number does not estimate work saved by kernel masking. Include `profiles` and `timings` lists in the analysis configuration to generate cost tables and resource plots using the same checkpoint and exit as the SR result.
