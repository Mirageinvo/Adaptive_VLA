# Tree mechanism experiments

The registered arms, budgets and dependencies are in `tree_ablation_queue.csv`. Use `tree_ablation.py` on the checked-out revision. Keep the existing Root-only seed 102 queue on its pinned checkout. Use an external JSON configuration on each cluster so the signed absolute source paths point to the cluster's actual assets.

The Square source directories on aicenter1 are under `data/robomimic/square_ph_v15/`.

| Configuration key | Verified source |
|---|---|
| `square_bar` | `bar_square_continue_32k.48VERp/checkpoints/step_016000` |
| `square_sources.101` | `tree_flat_40k_s101.FxD8B5/parents_attn24/checkpoints/step_016000` |
| `square_sources.102` | `square_replica_s102/seed102/tree/k26/checkpoints/step_016000` |

Both parents have 23,745 training windows and 2,609 validation windows and use complete windows. The existing Square Baseline directories are `split_pilot_s101_20261221/none` and `split_confirm_20261221/s102_none`. Supply the exact K-34 paths in `square_arms` as `S00_101`, `S00_102`, and so on. If CL resolves to the same signed chain as S00, put the same checkpoint in both locks and point the analysis entries at the same completed evaluation. If the K-26 parent or the K-34 training recipe differs, keep both arms separate.

Register an existing checkpoint with `reuse --suite square --arm S00 --seed 101 --stage k34 --weights RUN --config study.json`. `reuse` supports S00 at K-34 and CL at either stage. It checks the BAR and K-26 signatures, the expected seed, the joint loss and the batch schedule before recording the training stage. Pass `--dry-run` to inspect eligibility before writing a receipt.

SmolVLA defaults to `reports/smolvla/libero_10/svla101_rgbref` for the prepared data and `data/smolvla/libero_10/svla101_rgbref/frames` for the timing archive. `smolvla_weights` maps labels such as `J4_102` to exact `step_030000.pt` files. `smolvla_history` lists completed episode reports with task ID, original pose hash and settled state hash. Set `libero_legacy_bank_manifest` to the pinned `reports/k33/bank_manifest.json` in the checkout containing the 20 archived state files. The reserve audit verifies both bank spaces and compares the original joint positions task by task. The independence statement covers the official SmolVLA dev and confirm banks, the supplied SmolVLA reports and those two legacy spaces.

## Training and development

Set `--config` to the external configuration. Use `smolvla_python` and `square_python` to override the standard cluster virtual environments. The training and rollout commands accept `--device` and `--gpu-uuid`. Pass `--dry-run` to print commands, source hashes and the requested device before launching. The run log contains the actual GPU UUID. A successful SmolVLA smoke includes a three-update run, a stop/resume comparison and one full episode per enabled head. It generates a one-episode FM-10 reference on the same GPU and EGL device. Set `MUJOCO_EGL_DEVICE_ID` for the selected card. Main dev and confirmation evaluations use their archived FM-10 references and hardware contract. Square smoke compares the K-26 source path, tests L24 warmup parity and evaluates all three exits. Square training uses fresh folders. An interrupted stage's weights and logs are retained for review.

The dispatcher derives the queue stage from the command. `--job-id` can assert the expected stage. Keep `queue_receipts/` with the study results in a location where the runner can read the preceding stages' evidence files. The CSV shows `partial` until all required units are present. SmolVLA smoke collects T, R, J4 and F16 on seed 102. Square smoke collects S00, S10, S01, S11, CL and CU for the selected seed. A single invocation below illustrates each command family. Run the remaining smoke arms before the corresponding training stage. `verify-code` uses the active Python interpreter and requires PyTorch. External timing and resource batches use their own run logs.

Keep `--results` on persistent storage. The Square smoke receipt stores a byte-for-byte copy of each completed training manifest there. Use `--attempt NAME` to give a retried smoke its own paths under both `--data` and `--results`. Older receipts whose source manifests vanished require a retry or the original bytes with the recorded digest.

```bash
python experiments/tree_ablation.py inventory --config study.json
python experiments/tree_ablation.py verify-code
python experiments/tree_ablation.py audit-archive --stage smolvla --config study.json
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

- For Square, provide `square_history` with the earlier completed and interrupted replay JSON files. `freeze --suite square --stage bank` enumerates the new 256 physical starts and records RGB and proprioception fingerprints. Run two separate `confirm --aa-probe` jobs with the same learned L24 weights and distinct `--out` paths. Each rollout records its own trial ID. Run `aa --bank-path ... --left ... --right ...` before the main evaluations. After both seeds in the relevant block are complete, use `freeze --suite square --bank-path ...` for the short block and add `--stage cold` for CL/CU.
- To diagnose an A/A mismatch, run `robomimic_square_aa_trace.py --bank BANK --run S00_CHECKPOINT --device cuda:0 --out TRACE_DIR` in the Robomimic environment. Each of the 16 starts produces two closed-loop traces and two replays of the same recorded commands. The archives store physics and the success signal after each command, plus RGB, proprioception and plans at each replan. The summary records the first success step and the final success signal. If both closed-loop traces agree on every start, the runner repeats them in two fresh processes and saves a separate comparison. This diagnostic leaves the original A/A acceptance rule in effect.
- When changing the Square renderer, set its environment before importing MuJoCo. Use `tree_ablation.py freeze --suite square --stage rebind-renderer --bank-path BANK --out NEW_BANK` to regenerate the RGB fingerprints while checking every original physical and proprioceptive start. Use a separate output for the new A/A reports, redo the weights lock against the new bank, and use the same renderer environment for all rollouts on it.
- For D03, use `tree_ablation.py freeze --suite square --stage pilot-bank --bank-path NEW_BANK --out PILOT_BANK` under the same renderer. The 64 starts begin at seed 71000 and exclude the frozen confirmation bank and its historical starts. Use the same pilot bank for D03-A and D03-B.
- For SmolVLA, run `audit-reserve`, then freeze `--suite smolvla --bank confirm` and, after checking the archived exclusions, `--bank reserve`. Pass the archived FM-10 report to every known-bank `confirm`. For the reserve, run `reference --suite smolvla --selection ...` first, then use the resulting reserve FM-10 report as `--reference` on all eight L6 evaluations. Reports for the two banks are analyzed separately.
- Each analysis entry specifies `suite`, `bank`, `depth` and `reports`, a map from labels such as `T_102` to rollout JSON paths. Square `bank` is the start bank and `locks` lists its weight locks. SmolVLA `bank` is its selection and `reference` is its FM-10 report. `analyze` checks the signed starts and weights before writing paired CSV files, a Markdown summary and figures. Use `--stage smolvla-paired`, `smolvla-curves`, `square-paired`, `primary` or `final` to validate and record a complete stage. Running `analyze` without a stage generates an interim report.

## Timing and resource use

Use `timing --stage export|measure --suite ... --label ...` with `timing_series` in the configuration. A series defines `reference` and `out`. For SmolVLA, also set the three paths `smolvla_root`, `smolvla_prepared`, `smolvla_frames` and provide the series lists `reports` and `checkpoints`. Put native FM-10 first. For Square, supply `arms` as triples `[label, checkpoint_directory, rollout_report]`. Use a V100 with the normal occupancy checks for measurement. The timing and cost runners are separate processes.

Run `profile_tree_cost.py` on the same weights and an exact rollout report. SmolVLA supports the whole path and the action decoder with a prepared prefix. Square currently measures the whole path, including the ActionCodec for BAR. Its shared VLM/expert attention is measured jointly. The estimator counts matrix multiplications, linear layers, convolutions and supported attention kernels. It saves unsupported operators and uses dense-equivalent FLOPs, so the number does not estimate work saved by kernel masking. Include `profiles` and `timings` lists in the analysis configuration to generate cost tables and resource plots using the same checkpoint and exit as the SR result.

Record completed measurement batches with `import-measurements --stage MS_TIME|MS_COST|SQ_TIME|SQ_COST --config study.json`. Put each batch under `measurement_imports` by its stage name. Set `reports` to the completed measurement paths. Set `selection` to the SmolVLA weight selection or `locks` to the two Square weight locks. Optionally list `controls` using their completed rollout JSON files. The import checks the full frozen roster, every expected exit, the trace sizes and the SmolVLA FM-10 anchor stability before it records completion.
