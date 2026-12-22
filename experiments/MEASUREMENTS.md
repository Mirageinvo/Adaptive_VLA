# IJCAI evaluation plan for SmolVLA and Robomimic

The December 22 [tree-mechanism study](TREE_ABLATIONS.md) defines the Flat-4, Mean Parent and Uniform controls and keeps their confirmation banks and results separate from the earlier measurements below.

The primary comparisons are Tree versus BAR, Tree versus native and adapted Flow Matching, and the depth–latency tradeoff within one Tree checkpoint. Finish the existing Flat jobs for the architecture ablations. Lift, Tool Hang and Transport use the Tree evaluation route.

## SmolVLA LIBERO-Long

Use the existing run svla101_rgbref with its source manifests, input archives and 4k checkpoints. The continuation uses 30,000 total optimizer updates. It applies the last 26,000 batches of a shared deterministic schedule, restarts AdamW from the exact 4k weights and uses a 200-update LR ramp followed by cosine decay. Trainable groups, effective batch 8, FP32 and the three exit losses follow the 4k recipe. The first H100 smoke checks the loaded plans and compares an interrupted 5+5 update run to an uninterrupted 10-update run.

    bash experiments/run_smolvla.sh check30 svla101_rgbref tree
    bash experiments/run_smolvla.sh continue30 svla101_rgbref tree
    bash experiments/run_smolvla.sh continue30 svla101_rgbref flat
    bash experiments/run_smolvla.sh continue30 svla101_rgbref fm

Run each training arm on one available card. Each arm writes separate manifests and saves weights every 2,000 updates. A repeated check30 stops at the saved step if it has already reached the requested stop. Evaluate on the original dev100 stack. Steps 8k, 12k, 16k, 20k, 24k, 28k and 30k get full-depth SR. Steps 12k, 24k and 30k also get both early exits. Pass explicit steps to evaluate while training continues. With SMOLVLA_WAIT_SECONDS set to a positive integer, each step waits that long for its checkpoint and SHA sidecar.

    bash experiments/run_smolvla.sh expand-dev svla101_rgbref
    bash experiments/run_smolvla.sh dev30 svla101_rgbref tree 8000 12000
    bash experiments/run_smolvla.sh adapted-fast svla101_rgbref 4000
    bash experiments/run_smolvla.sh adapted-fast svla101_rgbref 30000
    bash experiments/run_smolvla.sh compare-dev svla101_rgbref 4000 8000 12000

Before timing on V100, run `select-best` and export `timing30`, `timing-best`, `timing-adapted`, `timing-early24` and, if selected, `timing-early12` on the rollout GPU with `SMOLVLA_WRITE_TIMING_REFERENCE=1`. Each `*.reference.json` contains ten plans per policy tied to its exact dev report and archived inputs. Copy the reference files alongside the dev reports on the timing host. Run the same stages with the export flag unset. Cross-GPU timing requires maximum absolute command error at most 0.002, RMSE at most 0.0005 and identical gripper signs. The runner and analyzer check the actual FM step count or the selected Tree and Flat exit. On the source GPU each archived plan is checked bitwise.

Use the exclusive V100 for timing, timing-early, timing30 and timing-best. Every series has a common native FM-10 anchor and at most four models in memory. The freeze report lists anchor p50 by series and flags a spread above 5% of the smallest anchor median. With all dev100 results from 4k through 30k available, select-best records the checkpoint for each architecture with the most successes. Ties go to the earliest step. Timing-best measures selected checkpoints that differ from 30k. It reuses the 30k results for a winner at the final step. Measure FM-1 with the adapted FM-10 weights at 30k using adapted-fast, then run timing-adapted.

Freeze pins the matched 30k table and the selected dev100 table together. The 30k primary comparisons are Tree L16 against native FM-10, adapted FM-10, the fastest eligible native FM and adapted FM-1, with one Holm family. Tree–Flat and the best-dev table are secondary. When early exits qualify, report Tree against Flat at the same depth and each arm against its own full exit. To add the secondary Tree L10/L16 comparison at 12k, run `timing-early12` on the timing host, then set `CONFIRM_EARLY12=1` when freezing. The 12k group reuses the native and 30k-adapted FM controls. Freeze the complete plan before opening confirm300. Confirmation runs each unique checkpoint and execution profile once on the original evaluation stack and writes `summary.json` and `tables/results.md`.

The 30k freeze includes `early24` by default. The secondary group compares the three Tree 24k exits L6/L10/L16 with native FM-10 and FM-1 and the two 30k-adapted FM controls. L6 and L10 each reached 80/100 on dev, against 70/100 for their own L16. Each early exit gets a separate paired contrast against every FM control. The three Tree profiles add at most 900 episodes; control profiles already in the plan reuse their rollouts.

## Square and Can

Use run_robomimic_measurements.sh square-flat-early OUT to reuse the short Flat L24 report when both the reference and rollout plan match. Set REUSE_L24=0 for a separate three-depth evaluation on another GPU. The square-flat40 stage implements the full 500+40,000 recipe. When training already exists, evaluate its final checkpoint directly on the shared 256-start bank.

Finish both Square seed 102 branches from BAR 16k, with K-26 at +16k and K-34 L24 after 500+4,000 updates. For `square-confirm OUT REPLICA_OUT 102`, supply `SQUARE_FRESH32` and `SQUARE_FRESH64` and pass dev96 reports and any additional exclusions after the seed. Set `SQUARE_TREE_REPLICA` and `SQUARE_FLAT_REPLICA` if the two K-34 paths live under different roots. Keep the manifest's signed source paths accessible. Set `SQUARE_BAR32` to include the trained BAR control. Set `FREEZE_ONLY=1` to inspect the plan before evaluation. The new shared bank starts at 60000 by default. Both training seeds use the same scenes in the bootstrap. The frozen plan records the checkpoint, architecture, mode, exit depth, execution settings and controller and observation metadata.

Legacy seed 101 Square manifests recover the task through the signed K-26 and BAR chain, and recover the K-34 mode from its architecture. The original JSON bytes remain the identity used by old rollouts. Use the frozen `seed_averages` groups when analyzing the joint bank.

For Can, can-best selects from +4k through +40k by dev32 SR, validation loss and earlier checkpoint. The can36 stage evaluates a fixed +36k. Both take OUT tree|flat and the same CAN_BANK102. Reuse existing selection evaluations where weights and starts match. The can-only OUT stage uses CAN_TREE_K34 and adds an 80-window parity audit through warmup. Its default comparison is on dev32. Set COUNT=256 to use the K-26 fresh256 reference. The robomimic_can_phases.py runner can replay all discordances or a balanced subset via --max-per-outcome.

Use robomimic_policy_latency.py --arm LABEL RUN ROLLOUT once per policy in one command on the free V100. The runner measures exact Square BAR 32k, K-26 and any selected K-34 depths with one observation bank. It checks controller parameters and checkpoint hashes, and records the median and p95 for a plan and for eight consecutive actions.

## Tool Hang and Lift

Use run_robomimic_ph.sh TASK STAGE OUT [tree|flat|both] with tool_hang or lift. Start with mini or prepare. The preparer validates source SHA-256, raw validation replay, camera order, state-to-action alignment and three rendered demonstrations before full conversion. The task limits are 800 and 400 commands. The official Tool Hang horizon is 700. We use 800 because the verified PH recording lengths extend to 744. Tool Hang saves the first successful step and reports SR@700 and SR@800 from the same episodes. The two tasks use separate paths, banks and checkpoints.

Train with `codec` (8k), then `bar` (12k + 4k) when validation replay retains at least 14/20. If the codec gate fails, inspect replay before a continuation via `codec20` or `codec40`. Set `CODEC_RUN` explicitly to use the resulting codebook. The codec stages can run with rendering disabled. The visual stages need a working EGL or OSMesa backend. Set `BAR_FITCHECK`, `VLM_SNAPSHOT` and `VLM_REFERENCE` for relocated prerequisites. Proceed to `heads OUT tree` and `exits OUT tree` if BAR gets at least 6/32. If it gets 1–5/32 and reaches a meaningful phase, `bar24` adds one defined continuation. Set `BAR_CHECKPOINT` to the accepted BAR checkpoint for later stages. Use `confirm OUT tree` to freeze and evaluate BAR, K-26 and all three K-34 exits. Pass additional exclusion reports after `tree`; use `FREEZE_ONLY=1` to inspect the plan. Tool Hang uses the side and wrist cameras. Lift uses the agent-view and wrist cameras.

On 18 December, Lift codec 8k passed dev replay 8/8 and held-out replay 20/20 on aicenter3. The first EGL run stopped at its 2k physics replay. The completed run used `MUJOCO_GL=disable`. On Tool Hang, 20/20 saved final states met the success criterion, and full recorded-action playback reached it in 5/20. The full-training gate stays closed. Use `robomimic_replay_diagnose.py` for the recorded-state audit, controller bounds and local action windows.

Lift BAR reached 16k with 0/32 at all four dev checkpoints. The recorded-window diagnostic, `bar_ph5_s101.8cdbdX/diagnose_16k/report.json`, gives greedy RMSE@8 of 0.28589, oracle-codec RMSE@8 of 0.04798 and RMSE@8 of 0.06939 after replacing only the first token block. Once a Lift BAR passes the release gate, `bar-budget` can continue the exact admitted model for 20,500 further updates with a new AdamW. This matches the number of updates of K-26 plus K-34, including 500 steps of head warmup. Set `BAR_BUDGET_CHECKPOINT` to the exact continuation when freezing the comparison. Equal update counts leave the measured training time as a separate quantity.

Complete H20 windows retain 5,220 of the 8,640 Lift train frames. First grasp occurs outside those starts in all 180 training demonstrations, and outside an H8-only start in 93 of them. In twelve failed dev reruns, all reached within 5 cm of the cube and none made a grasp. The `bar-tail` stage continues the same exact BAR 16k for 4,000 updates in each arm with matched optimizer settings and dev32. One arm uses the original complete windows, and the other adds padded training tails with the codec's mask. Both retain the original validation windows. Pass the exact original `BAR_CHECKPOINT` and `CODEC_RUN`.

K-26 reconstructs the exact window set of its BAR parent. K-26 and every K-34 training exit apply the real-command mask to motion and gripper losses. New Lift rollouts save the first grasp step and maximum cube rise per scene. Reports produced before this instrumentation can be repeated at the same checkpoint and seeds in a separate file to recover the phase metrics.

The robomimic_measurements.py runner writes the frozen plan, episode and comparison tables, a Markdown summary, and optional figures. Supply timing with the same checkpoint SHA and exit depth to add a latency row. For long jobs estimate training ETA from steady-state updates per second and report rollout time separately using observed seconds per episode.

## Transport

The pinned PH source has 200 demonstrations, with a 180/20 split and up to 714 actions per trajectory. Full recorded-action replay passed 20/20, and one demonstration first succeeded at step 703. On aicenter3, the agent and two wrist views at 224×224 and the proprioception of both Panda robots matched across fresh environments on 12 saved states. Channel 0 moved only robot0 and channel 7 moved only robot1 in the input probe. Use `run_robomimic_ph.sh transport mini OUT` to prepare the visual pilot and signed replay report in the standard paths. The codec stage selects the joint 14-channel RVQ with a single 48-token action sequence and two independent grippers. A small CPU smoke on recorded commands passed two updates, masked encoding and bitwise save/load.

BAR uses the three cameras and both arms' proprioception in training and rollout. One K-26/K-34 tree generates 12 motion commands and two independent gripper signals per step, packed in the simulator's robot0 then robot1 order. The policy predicts 20 commands and executes eight before replanning. CPU checks cover input ordering, all three tree exits, packing and the grasp-loss gradients. Before a long BAR run, verify one real GPU training update, checkpoint reload and closed-loop rollout with the admitted codec. Use the normal `bar` stage and specify `tree` for `heads`, `exits` and `confirm`. Transport dev starts at 65000 and confirm starts at 66000.

## Launches on 19 December 2026

| Cluster | Job | Start or queue record |
|---|---|---|
| aicenter1 A100 0 | Square confirm, BAR 16k and 32k, four K-26 and four K-34 policies | `data/robomimic/square_ph_v15/square_confirm_two_seeds_60000/plan.json` |
| aicenter1 A100 1 | SmolVLA A100 reference export, then Lift Complete and Padded | `logs/smolvla/early24_reference_and_lift.log` |
| cds2 V100 1 | Seven SmolVLA timing series, then Square BAR 32k latency | `logs/smolvla/early24_v100_timing.log`, `logs/smolvla/square_bar32_after_early24.log` |
| aicenter1 A100 1 | SmolVLA confirm300 after the V100 timing audit and freeze | `logs/smolvla/early24_host_handoff_confirm.log` |
| ccmplanner V100 0 | Can BAR 28k on seeds 57000–57255, paired against Tree at +36k for both training seeds | `data/robomimic/can_ph_v15/can_bar28_fresh256_s57000/launch.log` |
| aicenter3 H100 5 | Transport mini and joint ActionCodec 8k, then validation replay and disk check for CPU conversion | `data/robomimic/transport_ph_v15/ph5_joint14_s0/launch.log` |

The launch revision was `441551f`. Square freeze passed before opening the 256-scene bank. SmolVLA exported seven reference reports including `early24`, and all seven file digests matched on cds2. The Transport raw validation replay passed 20/20. The Lift rollout phase metrics and Transport BAR and Tree changes belong to the subsequent revision.

### Completed measurements from these launches

Square confirm finished all 2,560 episodes on shared seeds 60000–60255. BAR 16k and 32k solved 128/256 and 160/256, respectively. K-34 Tree L24 solved 194/256 and 195/256 with training seeds 101 and 102. K-34 Flat L24 solved 199/256 and 196/256. Their K-26 parents scored 171/256, 152/256, 175/256 and 145/256 in the same order. Averaged over the two training seeds, Tree gained 25.98 pp against BAR 16k (paired 95% CI [18.95, 32.81]) and 13.48 pp against BAR 32k ([7.42, 19.53]). Tree minus Flat was −1.17 pp ([−5.47, 3.12]). BAR 32k had V100 plan p50/p95 of 315.89/320.88 ms.

Can BAR 28k solved 92/256 on seeds 57000–57255. At +36k, Tree seed 101 solved 207/256 (W/L 137/22 against BAR, +44.92 pp, 95% CI [36.72, 52.73]). Tree seed 102 solved 75/256 (W/L 42/59, −6.64 pp, 95% CI [−14.45, 1.17]).

Lift Complete scored 0/32 at 20k and Padded scored 26/32 in the training-time dev report. A separate replay with phase logging on the same 32 starts gave BAR 16k and Complete 20k 0/32 successes and 0/32 grasps each. Padded 20k gave 27/32 successes and 28/32 grasps, with median/maximum cube rise of 1.17/1.90 cm. The two Padded rollout results are separate measurements of the same checkpoint and starts. The phase report is under `lift_tail_20k/phase_dev32/result/` in the Lift run.

Transport ActionCodec reached 8k. On the 20 validation demonstrations, recorded actions succeeded in 20/20 and reconstructed actions succeeded in 1/20, below the 14/20 BAR gate. Full visual conversion completed with 93,752 steps.

SmolVLA completed all seven V100 timing series. The monitor recorded no compute activity from the other CUDA context. Native FM-10 median latency varied by 3.56% across series. In the `early24` series, FM-10 p50/p95 was 302.57/308.17 ms and Tree L6, L10 and L16 were 82.67/84.25, 89.87/103.46 and 99.71/101.68 ms. Native FM-1 was 98.09/102.07 ms and adapted FM-1 at 30k was 99.07/100.91 ms in their respective series. The frozen confirm plan contains 13 distinct policies. Its first invocation stopped before the first rollout because the EGL device was missing from the environment. The restart verified the same frozen selection with `MUJOCO_EGL_DEVICE_ID=1` and entered the FM-10 evaluation on A100 1. See `logs/smolvla/early24_confirm300_egl.log`.

The V100 timing used detached revision `441551f` in `~/.avla_timing_441551f_cds2`. A temporary entry point, `.timing_idle_context.py` (SHA-256 `e3a770212403b0cafbd1260b1965175dcb19096199f7c1cac05da9b9eb6f5ffc`), allowed the already present CUDA context PID 1500854 and preserved all process rows. All 552 checks across the seven timing files recorded the timing process and that context. The host profiler in `logs/smolvla/early24_v100_device1_pmon.log` recorded 2,390 rows for PID 1500854 during SmolVLA timing with zero positive SM or memory-controller activity samples. Describe the measurement as a GPU with one active timing process and an idle resident context.

### Follow-up launches

| Job | Checkpoint and schedule | Cluster log |
|---|---|---|
| Lift Tree | Exact Padded BAR 20k → K-26 +16k → K-34 warmup 500 and joint +4k | aicenter1 `logs/robomimic/lift_padded20_tree.log` |
| Lift matched BAR | Same Padded BAR 20k → BAR +20,500, then joint 256-start evaluation with Tree | aicenter1 `logs/robomimic/lift_padded20_bar40500.log`, `lift_padded20_confirm256.log` |
| Square matched BAR | Exact BAR 32k → +4,500 updates with new AdamW at LR 3e-5. Evaluate the final checkpoint on the existing Square confirm256 bank as a supplemental comparison. | aicenter1 `logs/robomimic/square_bar_matched36500.log` |
| Can window coverage | CPU replay of the training demonstrations of BAR 28k, with counts at phase observations and in executed prefixes | aicenter1 `logs/robomimic/can_bar28_tail_phase_coverage.log` |
| Transport codec continuation | Joint RVQ48 → 20k with validation replay | aicenter3 physical H100 5, `ph5_joint14_s0/codec20_launch.log` |
| Transport codec audit | Extended component substitutions on the exact 8k checkpoint that gave 1/20 | aicenter3 physical H100 5, `ph5_joint14_s0/codec8k_audit_extended.log` |

Transport commanded both grippers with values exactly −1 or +1 at all 93,752 recorded steps, including all 9,773 validation steps. Raw zero-valued gripper commands therefore cannot explain the observed loss of replay success. The validation report for the initial joint codec used its checkpoint at exactly 8,000 updates.

The extended audit is the supplied `transport_codec_audit.py` (SHA-256 `4bdac6711f44c33b1266853bd0f197ca680d07ac18eb4820ff5a770057f2bb7b`). On the first real validation demonstration, the offline smoke checked 90 windows and a final two-command prefix. The internal and public token IDs matched exactly. Reconstruction reassembly error was zero, and the maximum difference between internal decoding and public decoding of the same IDs was 5.36e-7 with zero gripper-sign changes between these paths. The full oracle-intervention report covers the 20 validation demonstrations.

The Transport continuation reached 20,000 updates, with dev RMSE@8 of 0.01784 after 0.03708 at 8k. The dev replay rule selected step 12,000 for the standard held-out replay. A separate held-out replay of the exact 20k weights is queued after the component audit and the selected-checkpoint replay, using the original training report and checkpoint hashes. See `ph5_joint14_s0/codec20_exact_eval.log`. The additional job evaluates saved weights.

During the extended audit, the lossless-window `identity` control failed on `demo_27` while the recorded commands succeeded from the same initial state. The identity path rounded the archived float64 commands to float32, with maximum absolute input change 2.96e-8. Both variants cleared the trash at step 191, and payload placement succeeded only with the archived commands in the initial comparison. A targeted CPU repeat compares the archived float64 commands, the float32 identity path, and the rounded values cast back to float64.

### Can tail-window coverage and follow-up

Can BAR 28k used 17,463 complete windows from 20,883 training frames. The diagnostic replay succeeded on 170 of 180 training demonstrations. Counts below are conditional on the phase being detected in a successful replay. A phase's coverage in the last column refers to the command before the measured event, which may still occur in the eight executed actions of an earlier 20-action window.

| Event | Detected | Observation is a complete-window start | Command in an executable prefix |
|---|---:|---:|---:|
| Grasp | 170 | 170 | 170 |
| Lift | 170 | 170 | 170 |
| Transport to target XY | 169 | 3 | 146 |
| Placement | 169 | 0 | 0 |
| Open-gripper transition after transport | 124 | 0 | 117 |
| Physical release | 169 | 0 | 2 |

The paired Can tail ablation uses the shared 28k BAR, seed 303, AdamW at 3e-5, accumulation 4, and 4k added updates in each arm. Complete uses 17,463 training windows and Padded uses 20,883. Both use the original 1,944 validation windows and a 32-start evaluation bank with seeds 59000–59031. The jobs share V100 0 on ccmplanner and write under `can_bar28_tail_compare_32k/`. This ablation tests the rollout effect of admitting the late windows, following the recorded coverage analysis.

For SmolVLA, native FM-10 finished on the frozen confirmation bank with 189/300 (63.0%). The queue proceeded to the 30k Tree L16 policy. The English manuscript draft is in [PAPER_DRAFT.md](../PAPER_DRAFT.md).

## LIBERO-Long K-34 versus archived BAR

The full archived K-33 analysis is `reports/k33/analysis.json` (SHA-1 `8d69151d9be3baaec9f686d895ec7d77ec0e189b`). BAR solved 2,695/3,000 and cached BAR solved 2,707/3,000. The K-33 Tree results below use K-26 heads, with intervals recomputed from the paired archived episode outcomes. The adjusted one-sided lower bounds come from the original noninferiority family.

| Policy | Successes | Tree − BAR (pp) | W/L | Paired 95% CI (pp) | Adjusted lower bound (pp) |
|---|---:|---:|---:|---:|---:|
| K-33 Tree seed 0 | 2,757/3,000 | +2.07 | 242/180 | [0.73, 3.37] | +0.40 |
| K-33 Tree seed 1 | 2,685/3,000 | −0.33 | 221/231 | [−1.70, 1.03] | −2.10 |

Both archived K-34 Tree checkpoints and the 600 BAR blocks were transferred from ccmplanner directly to cds2. K-34 uses its original code contract at `9e3274f`. The archive and the frozen K-34 evaluation agree on the BAR revision `97c980cec63071f8ff9e166f8efaae176afd9bbf`, LIBERO-10, eight executed commands, 600 environment steps, ten initial wait steps, no temporal ensemble, fixed rollout seed 101 and batch five. The new runner validates each reused BAR block against its original plan and the K-33 v2 bank. Every new K-34 block must match the BAR episode IDs and both start fingerprints.

The initial protocol selects 50 scenes per task using a fixed generator and complete five-scene blocks. On these 500 starts the archived BAR scored 441/500. The six tree policies comprise L8, L16 and L24 for both training seeds. The queue checks a block from each policy before continuing to all 3,000 new policy–scene rollouts. The 500-scene run lives under `reports/k34_k33_confirm500_run/` on cds2. The same runner can freeze the full 3,000-scene bank in a separate directory. The 500-scene bank is a subset of that full bank.

The separate latency queue waits for an exclusive V100 on cds2 and measures native BAR and the three depths of Tree seed 0 on an identical batch-one input sequence. It records raw times, p50 and p95 from preloaded observations through preprocessing, model execution, codec decoding where required and controller-ready commands on CPU. The older K-34 and K-33 timing series retain their original provenance. Queue logs are `logs/libero/k34_k33_confirm500_run.log` and `logs/libero/k34_k33_timing.log`.

## LIBERO-Long fine-tuning on policy rollouts

The strongest archived improvement from rescue imitation was K-46 on task t8. The first 96-start confirmation gave +12.50 percentage points, and a separate 96-start bank measured +2.08 points with a confidence interval spanning zero. K-52 covered all ten tasks and measured +1.00 point against its frozen parent. The archive search found a paired comparison with native BAR and a flat residual head in K-40B on three tasks. Its confirmation intervals spanned zero for both contrasts.

| Run | Common starts | Compared policies | Successes | W/L | Difference and paired 95% CI (pp) |
|---|---:|---|---|---:|---|
| K-46 pilot, t8 | 32 | Rescue vs T32 | 26/32 vs 23/32 | 5/2 | +9.38 [−6.25, +25.00] |
| K-46 confirmation, t8 | 96 | Rescue vs T32 | 78/96 vs 66/96 | 21/9 | +12.50 [+2.08, +23.96] |
| K-46 random-control bank, t8 | 96 | Rescue vs T32 | 79/96 vs 77/96 | 14/12 | +2.08 [−8.33, +12.50] |
| K-46 random-control bank, t8 | 96 | Rescue vs random | 79/96 vs 73/96 | 16/10 | +6.25 [−4.17, +16.67] |
| K-52 screen, ten tasks | 200 | Rescue vs K-26 | 187/200 vs 185/200 | 11/9 | +1.00 [−3.00, +5.50] |
| K-52 screen, ten tasks | 200 | Rescue vs random | 187/200 vs 184/200 | 10/7 | +1.50 [−2.50, +5.50] |

- K-46 used frozen T32 seed 0 from K-32, based on K-25 `parents_cond24`. It fitted a six-channel residual projection from leaf features and kept the original gripper commands. Its data combined successful original rollouts with 30 successful continuations collected from 15 of 35 failed scenes. The fit used 400 AdamW updates, LR 3e-4 and batch sampling RNG 4600. The pilot's KEEP-only policy also solved 23/32. The random continuation control shared 17 of its 24 selected continuations with the rescue selection.
- K-52 used frozen K-26 `parents_attn24` seed 0 and fitted a six-channel leaf-based residual while preserving the gripper command. The probe rescued 7 of 27 failed scenes. The fit manifest contains 12 KEEP and five rescued scenes for training, and four KEEP and two rescued scenes for validation. Each fit used 400 AdamW updates at 3e-4 with seed 5200. The random arm reused the same scenes and continuation counts, and 11 of 14 selected continuations overlapped the rescue arm. The 200 evaluation starts comprise 20 per task.

| Related experiment | Archived result |
|---|---|
| K-32 PPO on policy rollouts | Trained a residual actor and critic over frozen K-25 `parents_cond24` on t0/t6/t8. On 150 common starts across all ten tasks, seed 0 changed from 127 to 135 successes (15/7, +5.33 pp [−0.67, +10.67]) and seed 1 from 133 to 134 (11/10, +0.67 pp [−5.33, +6.67]). Mean SR changed from 86.67% to 89.67%. The primary three-task contrast averaged +11.11 pp [0, +22.22]. |
| K-36 follow-up | Reused T32 on 300 new starts across t0/t6/t8 and two seeds. T32 vs its parent gave 37/33 and 42/40 by seed, for +1.00 pp [−3.00, +5.00] jointly. The evaluation stopped after stage A. |
| K-40B | Fitted TreeB and FlatB residual heads over frozen T32 from successful archive rollouts and rescued trajectories. On 96 pilot starts across t0/t6/t8 and two seeds, TreeB vs T32 gave W/L 24/10 and +7.29 pp [+2.08, +12.50]. On 384 independent starts across the same three tasks and both seeds, SR was 83.07% TreeB, 82.03% native BAR, 83.59% FlatB and 85.29% T32. TreeB vs BAR was 102/94, +1.04 pp [−3.26, +5.47]. TreeB vs FlatB was 72/76, −0.52 pp [−3.52, +2.47]. TreeB vs T32 was 68/85, −2.21 pp [−5.47, +1.04]. The W/L sums use 768 comparisons over 384 physical scenes. |
| K-47 DCT correction | On 60 starts across all ten tasks, the fitted correction scored 53/60 vs 58/60 for T32, W/L 2/7, −8.33 pp [−16.67, 0]. |
| K-49 actor update | Fitted one actor update from the outcomes of all K-46 fork replicas. On 96 t8 starts, it scored 70/96 vs 68/96 for T32, W/L 16/14, +2.08 pp [−9.38, +13.54]. |
| K-31, K-48, K-50, K-53 and K-54 | K-31 has selector training and fitcheck artifacts. K-48 and K-53 have fit or smoke artifacts. K-50 has fork diagnostics. K-54 evaluated a teacher intervention, with 148/160 vs 150/160 for the original rollout, W/L 2/4, −1.25 pp [−4.38, +1.25]. No independent SR improvement from a fitted policy was verified for these branches. |

On cds2, the K-46 evaluation reports are `reports/k46/selfroll/fit_v1/{pilot,confirm,random_control/eval}/analysis.json`. The main and random projection weights are `data/k46/selfroll/fit_v1/readout.pt` and `data/k46/selfroll/fit_v1/random_control/readout.pt`. Their SHA-256 digests match the training reports. The parent residual actor is in `data/k32/runs/T_s0/final.pt`. Related reports are `reports/k32/analysis.json`, `reports/k36/analysis_a.json`, and `reports/k40b/eval/{heads,confirm_v2}/analysis.json`. The four K-40B head checkpoints are under `data/k40b/models/v1/`.

On ccmplanner, K-52 reports are `reports/k52/probe_v1/analysis.json` and `reports/k52/fit_v1/{train.json,screen/analysis.json}`. Both K-52 projections are in `data/k52/fit_v1/readout.pt`, SHA-256 `3eafaa1cddbd0e5632788af03f9d85c8010da484be9903488d732adc2a5769c3`. The parent is `data/k26/runs/s0/parents_attn24/best.pt`, with SHA-1 `2e7757cd7f8637e9bedf5dea19e6fa0f5f2c65f4` matching the archived policy specification. K-47 and K-49 reports are `reports/k47/haar/v1/pilot/analysis.json` and `reports/k49_k50/screen/v1/k49/analysis.json`, with weights at `data/k47/haar/v1/dct_fixed4_s0.pt` and `data/k49/actor/v1/actor.pt`. The audit covered archived reports and weight files. Successful model loading and fresh rollout reproducibility remain unverified.

## Square temporal intervals and visual routing

`robomimic_square_routing_phases.py` compares the two existing short K-34 Tree checkpoints on the same 20 archived validation demonstrations. It takes at most one frame per phase, eight steps before the first detected grasp, at the first lifted grasp beyond 5 cm in XY from the peg, and at the first subsequent lifted grasp within 5 cm. Lift means a nut height at least 2.5 cm above its starting height. Frame selection uses simulator state and precedes capture of any attention maps.

MuJoCo geometry masks for the nut, peg and gripper are aligned to both archived cameras by rerendering the same state. Pixel coverage is integrated over each token cell, including fractional boundaries when the token grid does not divide the raw image size. At L24, the analysis averages leaf attention maps using the actual readout weights for steps 1–8 and 9–20. The report saves both time groups, visual mass above a camera-specific uniform reference, all root, intermediate and leaf intervals, and demonstration-level bootstrap intervals. The figure uses the first demonstration with all three phases. It shows the three levels along the branch with the largest near-term weight, the leaf with the largest later weight, and the full temporal layout. Observations come from demonstrations and the plans are generated by the frozen policies.

The run uses A100 1 on aicenter1. Artifacts are under `data/robomimic/square_ph_v15/routing_phases_confirm_heads/`. The first smoke located all three phases in both test demonstrations. It exposed the fractional token-grid boundaries, which are now handled by overlap integration. The final run log is `logs/robomimic/square_routing_phases_final.log`.

The run completed all 60 phase observations for each of seeds 101 and 102. Maximum per-frame RGB mean absolute error between rerendered and archived views was 0.000020 intensity levels. The selected illustration is `demo_0` at steps 48, 66 and 84. See the [full report](../reports/square_routing_phases_20/routing_phases.json) and figures for [seed 101](../reports/square_routing_phases_20/tree101_phases.png) and [seed 102](../reports/square_routing_phases_20/tree102_phases.png).

| Phase | Nut attention, near minus later, seed 101 (pp) | Nut attention, near minus later, seed 102 (pp) |
|---|---:|---:|
| Approach | +0.84 [−0.14, +2.10] | −8.02 [−10.86, −5.23] |
| Carry | −0.24 [−0.78, +0.24] | +7.88 [+4.71, +11.42] |
| Near peg | +0.04 [−0.41, +0.45] | +8.78 [+6.78, +10.86] |

Nut differences subtract the expected mass from the observed camera allocation and uniform attention within each camera, with a paired bootstrap over the 20 demonstrations per phase. The corresponding peg differences near the peg were +0.05 pp [0.02, 0.09] for seed 101 and −0.14 pp [−0.41, 0.21] for seed 102. The mean total variation between the unadjusted near and later visual distributions ranged from 0.20 to 0.44 across the phase and seed combinations. Mean absolute displacement of interior leaf boundaries from approach was 0.26–0.27 plan steps at carry and 0.18–0.24 plan steps near the peg. The observations show descriptive temporal and visual differences, with object-specific patterns that vary across seeds.

### Temporal partition of the Square K-34 checkpoints

`robomimic_square_temporal.py` reconstructed each command's 16 leaf weights from the saved intervals using the K-21 routing functions. The reconstructed means for commands 1–8 and 9–20 agreed with the original logs within 1e-6 across all 120 observations. The table summarizes 20 demonstrations × three phases per training seed.

| Partition | Range of mean leaf widths (steps) | Mean boundary SD (steps) | Mean distance from uniform (steps) | Leaf equivalents in commands 1–8 | Effective leaves per command 1–8 / 9–20 |
|---|---:|---:|---:|---:|---:|
| Uniform | 1.25 | 0 | 0 | 6.40 | 1.95 / 1.98 |
| Learned, seed 101 | 1.00–1.45 | 0.199 | 0.305 | 6.64 | 1.91 / 1.97 |
| Learned, seed 102 | 0.94–1.50 | 0.189 | 0.325 | 6.75 | 1.92 / 1.96 |

The leaf-equivalent count sums the fraction of each interval that falls inside [0, 8]. The increase versus uniform was +0.24 [0.19, 0.29] leaves for seed 101 and +0.35 [0.31, 0.41] for seed 102, using percentile intervals from 10,000 demonstration-level bootstrap draws. The effective count is the inverse sum of squared readout weights. The observed geometry assigns slightly more interval capacity to the executed prefix while the number of queries in each layer stays fixed. With a 5% weight threshold, commands 1–8 receive substantial contributions from 2.43 and 2.46 leaves per command for seeds 101 and 102, and commands 9–20 from 2.62 and 2.61. Uniform gives 2.25 and 2.33 respectively.

The intervention compares learned geometry with the mean of up to four complete windows from 24 deterministically sampled training demonstrations, and with a uniform partition. Both fixed layouts replace roots and both sets of child intervals consistently before query expansion and before readout. The model and its input processing use the frozen checkpoint. An optional paired rollout uses a seed bank shared by all three modes and saves W/L and paired bootstrap intervals. The contrast between Learned and Mean tests sensitivity to freezing the observation-dependent geometry, and Mean versus Uniform tests sensitivity to the average learned layout.

The offline interventions completed on aicenter1 A100 1. Both policies used the same 96 training observations to estimate their respective mean layouts and the same 60 validation frames to compare commands. The native leaf intervals reproduced the original routing archive bitwise on all validation frames. RMSE is pooled over the first eight executed commands per frame, in controller command units.

| Training seed | Fixed layout | Translation RMSE vs Learned | Rotation RMSE vs Learned | Gripper sign changes |
|---|---|---:|---:|---:|
| 101 | Mean | 0.00782 | 0.00153 | 0/480 |
| 101 | Uniform | 0.01864 | 0.00385 | 1/480 |
| 102 | Mean | 0.00805 | 0.00175 | 0/480 |
| 102 | Uniform | 0.02227 | 0.00423 | 2/480 |

The uniform layout caused larger changes than the mean layout in each of the three phases for both seeds. This measures changes in the commands generated from the same observations. The effect on closed-loop success remains open. See the [geometry report](../reports/square_temporal_partition/geometry.json) and command reports for [seed 101](../reports/square_temporal_partition/tree101_offline.json) and [seed 102](../reports/square_temporal_partition/tree102_offline.json).

`robomimic_square_temporal_confirm.py` freezes the Square starts 60000–60255, checkpoint and training manifest for each of seeds 101 and 102, the offline mean layouts, and the original simulator protocol. The archival Learned reports contain start fingerprints and terminal outcomes. In preflight, seeds, physics, RGB and proprioceptive fingerprints matched and the outcome was reproduced, but success on physical start 60000 moved from step 201 to 183 for seed 101 and from step 317 to 281 for seed 102. The matching queue therefore evaluates all three policies anew for both training seeds. It runs on aicenter1 A100 0 and 1 under `data/robomimic/square_ph_v15/square_temporal_confirm60000_matched/`, with 1,536 scheduled main episodes. The summary uses 20,000 paired bootstrap samples, drawing each physical scene once for both training seeds in each resample. It reports all three contrasts per seed and their equal-weight mean. The Mean partition is the exact saved mean from the offline study.

`temporal_partition_offline.py` measures corresponding 16-leaf partitions of the available Can K-34, LIBERO BAR K-34 seeds 0 and 1, and SmolVLA Tree 24k at its full exit, then the Lift K-34 once its final short checkpoint becomes available. SmolVLA executes 10 of 50 actions. Its uniform baseline is 3.2 leaf equivalents, compared with 6.4 for the 8-of-20 BAR policies. Cross-model comparisons use percentage change relative to each uniform baseline, and each report saves its observation IDs and checkpoint provenance. The observation sets use held-out demonstration windows for BAR and archived dev camera fragments for SmolVLA. Reports and logs are under `reports/temporal_partition_offline/` on cds2 and aicenter1.

| Policy | Observations | Leaf equivalents in the executed prefix | Relative change vs uniform | Mean boundary SD (steps) |
|---|---:|---:|---:|---:|
| Can K-34 L24, seed 101 | 60 | 6.372 | −0.44% | 0.075 |
| SmolVLA Tree L16, 24k | 80 | 3.284 | +2.63% | 0.426 |
| LIBERO BAR K-34 L24, seed 0 | 42 | 6.057 | −5.36% | 0.422 |
| LIBERO BAR K-34 L24, seed 1 | 42 | 6.120 | −4.37% | 0.394 |

The LIBERO BAR cache contained validation frames for seven exact LIBERO-Long task instructions. Both seeds used six frames per available task. SmolVLA used 80 archived dev fragments across all ten tasks. The frame banks differ, so this is descriptive evidence that the Square shift is not universal across trained policies. The [compact cross-task report](../reports/square_temporal_partition/cross_task_summary.json) preserves per-task or per-demonstration counts, checkpoint digests and remote raw report hashes. A Lift job waits for the already scheduled final 4,500-step K-34 checkpoint on aicenter1.

### Completed follow-up results on 19 December 2026

Square BAR at the exact final 36,500-update checkpoint scored 146/256 on confirm seeds 60000–60255. The root training manifest points to the best dev checkpoint at 34,000, while `bar36500_fresh256.json` was evaluated from `checkpoints/step_036500`. Physics, RGB and proprioceptive start fingerprints matched the archived confirmation for all 256 scenes. K-34 Tree L24 seed 101 scored 194/256, with W/L 73/25 and +18.75 pp [11.33, 26.17] relative to BAR 36.5k. Seed 102 scored 195/256, with W/L 76/27 and +19.14 pp [11.72, 26.56]. The equal-weight mean was +18.95 pp [12.50, 25.39], resampling the same physical scenes across both seeds. BAR 32k scored 160/256 on this bank.

The Can BAR 28k continuation with complete windows scored 6/32, and the padded continuation scored 30/32 on the same dev32 physical starts. The paired contrast Padded minus Complete is W/L 24/0 and +75.00 pp [59.38, 90.63] with a paired bootstrap. Both evaluations used exact step 32,000. Their reports are under `data/robomimic/can_ph_v15/can_bar28_tail_compare_32k/{complete,padded}/checkpoints/step_032000/replay_dev32.json` on ccmplanner.

The first three SmolVLA confirm300 policies finished. Native FM-10 and Flat L16 at 30k each scored 189/300. Tree L16 at 30k scored 201/300. Against native FM-10, the paired Tree contrast was W/L 52/40 and +4.00 pp [−2.33, 10.33]. The adapted FM controls and early exits are additional entries in the ongoing 13-policy queue.

Transport's exact 20k ActionCodec snapshot reconstructed 3/20 successful held-out trajectories. The checkpoint selected by the dev replay rule at 12k reconstructed 0/20, and the original 8k snapshot reconstructed 1/20. The 8k audit measured 20/20 with original movement and reconstructed grippers, 1/20 with reconstructed movement and original grippers, 0/20 with only arm 0 reconstructed, and 4/20 with only arm 1 reconstructed. The identity pipeline scored 17/20 after float32 rounding of archived commands. These are open-loop replay measurements. The 14/20 threshold for starting Transport BAR remains unmet.

The 8k component report shows that reconstructing only rotation gave 0/20 completed payload subtasks, while reconstructing only translation gave 3/20. Reconstructing arm 0 left trash successful on all 20 but completed the payload subtask on zero. Applying only 25% of the motion error recovered 6/20 full successes. The three rounded identity failures still completed trash. On `demo_27`, rounding to float32 and converting the rounded values back to float64 caused the same reproducible failure at a maximum input difference of 2.96e−8. The mean of the 20 held-out trajectory motion RMSEs fell from 0.04284 at 8k to 0.02011 at 20k. Gripper sign errors fell from three over the bank to zero. The existing extended audit was launched on aicenter3 CPU with the exact 20k checkpoint and the same validation bank. The report is `ph5_joint14_s0/codec20k_audit_extended_cpu.json`.

The `--transport-rotation` diagnostic compares rotation errors from each arm and splits arm 0 at the first successful trash step from the recorded replay on each demo. It includes matched roundoff controls on both sides of the split. Intervention variants preserve the precision and values of untouched actions, and all runs verify the same initial state. Use the exact checkpoint manifest with `--eval-split dev --count 8` for the exploratory probe. Its CPU tests passed. The new diagnostic awaits review before a cluster run.

The reviewed `cf5f91e` rotation queue on aicenter3 waits for both the completed extended 20k audit and the reviewed sources in the main checkout. It runs dev8 and then validation20 on CPU using the exact 20k manifest and separate reports. The new `robomimic_transport_anchor_replay.py` diagnostic compares full recorded and reconstructed replay with paired 8-, 16- and 32-command segments starting from recorded physical states. Each anchored branch reloads the scene and resets the controllers. The paired original-action branch measures the error introduced by this restoration procedure. The report records payload position and quaternion angle errors, endpoint grasp retention, subtask flags, and the raw replay's first trash placement, payload grasp and payload displacement of 2 cm during a continuing grasp. The anchored outcomes are local diagnostic measurements. The BAR admission rule is unchanged.

On aicenter3 revision `43a8ccd`, the extended 20k audit completed on all 20 validation demonstrations and matched every archived raw and decoded success outcome. The rotation diagnostic then started dev8. The 20k audit returned 20/20 with reconstructed grippers, 6/20 with reconstructed translation, 2/20 with reconstructed rotation, and 3/20 or 8/20 with only robot 0 or robot 1 reconstructed. Keeping 25% of the 20k motion error gave 12/20. The float32 identity control remained at 17/20.

The recorded-state smoke completed on `demo_40`, and all eight dev demos finished. Across 484 eight-command segments, median payload position error from the archived endpoint was 29.50 mm with original commands and 29.81 mm with reconstructed commands. The original continuous replay's median was 0.90 mm at those same endpoints. This large error from restoration in the original-action control motivates the local `--replay-prefix` variant. It executes original commands before each branch, verifies that the branch physics state matches the continuous original replay, and measures the decoded suffix against that same original trajectory. Drift of the original trajectory from the saved state is reported separately.

The exact 20k rotation dev evaluation finished at 7/8 for original commands and 1/8 for fully decoded commands. Reconstructing only robot 0 rotation gave 2/8, and reconstructing only robot 1 rotation gave 4/8. Reconstructing robot 0 rotation before the first recorded trash placement gave 0/8, compared with 4/8 after that step. Rounding those same commands retained 7/8 in both time ranges. Raw phase traces recorded the first payload grasp before trash placement on two of the eight demos, and the first carry event before trash placement on one. The two subtasks can overlap, so the rotation interventions are indexed by the recorded trash event rather than by a causal payload phase boundary. The rotation queue proceeded to validation20.

On validation20, the same exact 20k checkpoint gave 20/20 for original commands, 3/20 for fully decoded commands, 2/20 for robot 0 rotation only, and 6/20 for robot 1 rotation only. Robot 0 rotation reconstructed before the trash event gave 3/20, versus 11/20 after the event. Later minus earlier was +40 pp, paired W/L 8/0, exact two-sided paired p=0.00781 for this exploratory contrast. Both control variants rounding the same robot 0 rotations alone kept 20/20. The audit's outcome and both raw subtask timestamps are pinned for a CPU replay that records the validation demonstrations' grasp and carry times in `codec20k_transport_phases_valid.json`.

The phase replay finished all 20 validation demos with identical start hashes and identical trash and payload completion timestamps to the original rotation report. The first grasp was before, at, or after the trash event on 8, 1, and 11 demos. The 2 cm carry condition was reached before trash removal on 6 demos and after on 14. Median onset relative to the trash event was +4.5 steps for the grasp and +11 for carry. All 46 local CPU tests passed, including the prefix diagnostic's separate comparison to the archived states and its matched-segment endpoints.

The local prefix diagnostic now executes the original float64 prefix independently for the raw and decoded branches. Both branch states must match the continuous original replay at the intervention, and both execute the suffix directly from that state. Each measured endpoint is compared with the continuous original replay. Snapshots copy payload poses. The report includes exact raw control endpoint counts, position and angle percentiles, grasp retention for each robot and subtask flag retention. The phase summaries cover segments with at least one reference step under grasp or under grasp at least 2 cm from that grasp's starting position. The next cluster evaluation is dev8 at the exact 20k checkpoint, followed by validation20 after checking the measured raw control. BAR admission and the codec training budget are unchanged.

The aicenter3 CPU queue `codec20k_prefix_queue` was started in the Transport run directory and awaits the reviewed `34f13b5` sources. The exact checkpoint manifest's 20k step and weight hashes match the archived validation replay. The queue runs dev8 first and checks the measured raw branch on all three periods before starting validation20. Each table reports raw and decoded coverage against the planned endpoints, and uses common reached endpoints for error and retention statistics. The coverage and paired tables are saved separately for each split. The queue records endpoints unavailable after original reference termination.

The pull to `5880ef9` changed only this journal relative to `34f13b5`. After excluding the journal from the source check, the replacement CPU queue opened the dev8 report at the verified codec step 20,000. The nominal sequential workload is 255,348 simulator commands for dev8 and 649,370 for validation20, including both replays of each prefix and the two continuous references. The prior CPU audit's throughput implies about two hours for dev8 and another five hours for validation20.

The LIBERO BAR K-34 paired rollout on cds2 saved 28 complete five-episode blocks before a subprocess failed during `forkserver` semaphore reconstruction. This is 140 of 3,000 planned policy episodes on the 500-start bank. The separate V100 timing watcher is still pending, as V100 1 retains another process's CUDA context.

### Follow-up confirmation and tail controls

- The LIBERO BAR K-34 queue on cds2 resumed from the same frozen plan and 28 saved blocks. The evaluation uses CUDA 1 and the sole EGL device, indexed 0 inside the container. The resume wrapper revalidates existing blocks and retries individual worker failures by rerunning the queue from the first unfinished block. It stops after three retries without a new saved block. The existing exclusive V100 timing watcher is still separate. The resume log is `logs/libero/k34_k33_confirm500_resume_egl0.log`.
- Can Complete and Padded use the exact 32k checkpoints and seeds 57000–57255 on ccmplanner V100s 0 and 1. These seeds overlap the earlier Can BAR/Tree confirmation and are disjoint from the 32-start tail ablation. Reports are under `data/robomimic/can_ph_v15/can_bar28_tail_compare_32k/fresh256_s57000/`. After both evaluations, the queue verifies their paired starts and trains K-26 +16k followed by K-34 +500 +4k on one V100, and the padded BAR continuation +20.5k on the other. The two final methods have 52,500 total updates. The final policies use the same 256 physical starts. Four small dataset, fitcheck, codec and replay manifests were restored on ccmplanner from aicenter1, where the original artifacts were recorded.
- Square uses the exact BAR 32k parent for both 4k continuations, with seed 303, AdamW at 3e-5 and accumulation 4. The two arms use the same complete validation windows and the shared dev32 seeds 60400–60431. The CPU diagnostic measures which recorded commands can appear in an executed eight-command prefix near grasp, lift, peg alignment, lowering, release and task success. It checks the original demonstration split and physical simulator settings. The training queue waits for that report and the existing temporal rollout workers on the corresponding A100s. Its directory is `data/robomimic/square_ph_v15/square_tail_compare_36k_s303/` on aicenter1.

Square's coverage diagnostic finished all 180 training demonstrations. Recorded commands solved 161. Complete windows use 23,745 of 27,165 possible training start observations. Among the successful replays, the commands immediately preceding grasp, lift and peg approach were covered in an executable prefix in 161/161 cases each. Coverage dropped to 51/161 for lowering over the peg, 38/161 for the opening command, 15/160 for physical release and 5/161 for the first task success.

The continued SmolVLA FM-10 30k finished confirm300 with 193/300 (64.33%). Tree L6 at 24k is the ninth distinct arm in the frozen queue. The Tree L6 and Flat L6 at 30k and adapted FM-1 at 30k are scheduled immediately ahead of it, after native FM-1.

### Completed Square temporal ablation

All 1,536 main episodes finished on the 256 physical starts 60000–60255. Seed 101 reached 200/256 Learned, 193/256 Mean and 203/256 Uniform. Seed 102 reached 205/256 Learned, 195/256 Mean and 191/256 Uniform. Mean success rates over seeds are 79.10%, 75.78% and 76.95%, respectively. The paired bootstrap resamples physical starts jointly across both training seeds.

| Contrast | W/L across seed–scene pairs | Mean difference (pp) | Paired 95% CI (pp) |
|---|---:|---:|---:|
| Learned − Mean | 64/47 | +3.32 | [−0.59, +7.42] |
| Mean − Uniform | 57/63 | −1.17 | [−5.66, +3.13] |
| Learned − Uniform | 62/51 | +2.15 | [−1.76, +6.05] |

Learned minus Mean is positive on both seeds (+2.73 and +3.91 pp). The three joint confidence intervals all span zero. The primary artifact is `data/robomimic/square_ph_v15/square_temporal_confirm60000_matched/paired.json` on aicenter1.

### Tail controls and early SmolVLA confirmation on 20 December 2026

| Comparison | Bank | Complete | Padded | Padded − Complete, W/L and paired 95% CI |
|---|---:|---:|---:|---|
| Can BAR 32k | Seeds 57000–57255 | 75/256 (29.30%) | 216/256 (84.38%) | +55.08 pp, 154/13, [47.66, 62.11] |
| Square BAR 36k | Seeds 60400–60431 | 23/32 (71.88%) | 20/32 (62.50%) | −9.38 pp, 4/7, [−31.25, 9.38] |

The Can BAR 52.5k continuation initially failed argument parsing on ccmplanner revision `1fef745`, where the explicit padded-windows flag is limited to Lift. The continuation inherits the setting from the exact Padded BAR 32k manifest and reuses its verified labels. The restarted job passed its generation smoke and completed its first four updates. See `padded_matched_52500/bar_resume.log`. Its parallel K-26 training uses the same padded parent.

SmolVLA Tree L6 at 30k scored 213/300 (71.0%) on confirm300. Native FM-1 scored 184/300 (61.33%), and native FM-10 scored 189/300 (63.0%). The corresponding paired Tree contrasts were +9.67 pp, W/L 65/36, 95% CI [3.33, 16.00], and +8.00 pp, W/L 60/36, 95% CI [1.67, 14.33]. These are individual percentile intervals before adjustment for the frozen comparison family. Tree L6 at 24k and the adapted FM-1 comparison are later entries in the queue.

Lift K-26 on padded BAR 20k scored 32/32 at +16k, and the exact matched BAR 40.5k scored 28/32 on dev32. The K-34 continuation was still training at this snapshot.

### Queue snapshot at 02:47 MSK on 20 December 2026

The 30k Tree L6 checkpoint that scored 213/300 on SmolVLA confirm300 has V100 plan latency p50/p95 of 83.29/85.30 ms. Its native FM-10 anchor in the same timing series was 307.04/311.37 ms, giving a 3.69× median speedup. Native FM-1 was 98.09/102.07 ms in its own series. On the confirmation bank, Flat L6 30k was running at 171 successes after 241/300 episodes. Six of thirteen policies were complete. The next two reports after Flat L6 are adapted FM-1 30k and Tree L6 24k.

| Active branch | Cluster | Progress |
|---|---|---|
| Can K-26 from Padded BAR 32k | ccmplanner V100 0 | 180/16,000 updates, followed by K-34 |
| Can matched BAR from Padded BAR 32k | ccmplanner V100 1 | 32,140/52,500 total updates after the restart |
| Lift K-34 | aicenter1 A100 0 | 1,940/4,500 updates, followed by dev32, confirm256 and the scheduled offline geometry analysis |
| LIBERO BAR K-34 confirm500 | cds2 V100 1 | 152 complete blocks and 760/3,000 policy episodes, with 142.7 seconds per recent five-episode block |

Both Can branches record 20,883 training windows, 1,944 validation windows and `include_tail_windows=true`. The separate LIBERO latency watcher continues to wait for an exclusive V100. On Lift, exact matched BAR checkpoints at 24k/28k/32k/36k/40k/40.5k scored 27/25/28/24/25/28 out of 32. K-26 at +4k/+8k/+12k/+16k scored 32/31/31/32 on the same development bank.

### Square 36k confirmation and rollout reproducibility

The Square Complete and Padded 36k checkpoints are queued on aicenter1 A100 0 and 1 on the 256 archived physical starts 60000–60255. The queue pins their manifests, checks that both use the same BAR 32k parent and exact simulator metadata, and checks physical, RGB and proprioceptive fingerprints against the original confirmation bank before pairing. The direct comparisons against archived K-34 use the equal-weight mean of training seeds 101 and 102. The BAR 36k budget is 500 updates below K-34. Raw reports and paired tables are written to `data/robomimic/square_ph_v15/square_tail_compare_36k_s303/confirm256_s60000/`.

The Learned audit compared both archived Square K-34 reports with the native Learned repeats from the temporal ablation. All 256 physical and sensor starts, weights, training manifests, simulator versions, policy contracts and rollout horizons matched for each seed. Neither set of historical reports contains archived command hashes. Seed 101 changed from 194/256 to 200/256, W/L 12/6, and the terminal step differed in 160 episodes. Seed 102 changed from 195/256 to 205/256, W/L 20/10, and the terminal step differed in 169 episodes. The equal-weight difference between repeat and archive is +3.12 pp [0.59, 5.66], with a bootstrap paired by physical start across seeds. This run-to-run difference is comparable to the +3.32 pp Learned-minus-Mean observation. The three temporal variants were evaluated in one new series. A short same-run Learned repeat records the first plan and hashes of all subsequent plans from three starts per seed. Its reports are in `data/robomimic/square_ph_v15/square_learned_repro60000/`.

The same-run control completed on seeds 60000–60002 for both policies. The first action plan matched bitwise for all six pairs. The first differing plan occurred between calls 13 and 22. All six pairs retained the same binary success, and three successful pairs differed in their terminal step. See the [full archive comparison](../reports/square_temporal_partition/archive_vs_repeat.json) and the same-run command hashes for [seed 101](../reports/square_temporal_partition/tree101_repeat_smoke.json) and [seed 102](../reports/square_temporal_partition/tree102_repeat_smoke.json).

SmolVLA Flat L6 at 30k finished with 214/300 (71.33%), and its matched plan latency was 83.46/85.58 ms p50/p95. Tree L6 at 30k had 213/300 (71.0%) at 83.29/85.30 ms. Their paired difference was −0.33 pp, W/L 40/41. The early-exit result against native FM does not identify an advantage of hierarchy over Flat at this depth.

Additional Tree L6 30k contrasts on the 300 confirmation scenes use the standard task-stratified bootstrap. Against FM-10 30k, the difference was +6.67 pp [0, 13.00], W/L 61/41 and exact p=0.0594. Against its own full L16 exit, the difference was +4.00 pp [−3.00, 11.00], W/L 62/50 and exact p=0.2986. The Flat L6 contrast gives [−6.00, 5.33] pp. These are secondary, unadjusted contrasts. The adapted FM-1 report is still pending, and the frozen primary testing family has not changed.

### Lift Flat with padded training windows

Lift Flat started on aicenter1 A100 1 with seed 101, the same exact Padded BAR 20k parent as Tree, and the same window masking and update budget. The queue trains K-26 Flat for 16,000 updates, then trains the K-34 exits with 500 warmup updates and 4,000 joint updates. It evaluates K-26 and each K-34 exit at L8, L16 and L24 on the same 256 physical starts as Tree (64000–64255). Pairing checks simulator settings and physical and sensor start fingerprints before computing Tree–Flat contrasts at each depth. The full-exit results also compare against the matched-budget BAR 40.5k. The launcher is [run_lift_flat_confirm.sh](run_lift_flat_confirm.sh). The queue log and results are under `data/robomimic/lift_ph_v15/lift_padded20_main/confirm_flat_256/` on aicenter1.

### Cluster results on the evening of 20 December 2026

Square BAR Complete and Padded at 36k each solved 147/256 on seeds 60000–60255. Padded versus Complete had W/L 45/45 and paired 95% CI [−7.04, +7.42] pp. Mean Tree K-34 L24 over the two training seeds was 75.98%, a difference of +18.55 pp [12.50, 24.80] versus Padded. Results are in `square_tail_compare_36k_s303/confirm256_s60000/{paired,versus_tree}/`.

SmolVLA finished all 13 policies in the frozen confirm300 plan. On the 24k Tree checkpoint, L6/L10/L16 solved 205/212/201 out of 300. Tree L6 30k solved 213/300 and Flat L6 30k solved 214/300. Adapted FM-1 30k solved 205/300 at 99.07 ms p50, and the FM-10 4k checkpoint selected on dev100 solved 216/300 at 304.40 ms p50. The full three-table report is `reports/smolvla/libero_10/svla101_rgbref/confirm_30k/tables/results.md` on aicenter1.

LIBERO BAR K-34 completed all 3,000 new policy episodes and the original runner generated `reports/k34_k33_confirm500_run/summary.json` on cds2. On the common 500 starts, BAR solved 441, Tree seed 0 solved 440/452/457 at L8/L16/L24, and seed 1 solved 436/463/462. Equal-weight contrasts against BAR were −0.60 [−3.80, 2.60], +3.30 [0.20, 6.50], and +3.70 [1.00, 6.50] pp. Both seeds at L16 and L24 met the frozen 3 pp noninferiority criterion after the multiplicity adjustment. The separate latency queue was waiting for an exclusive V100.

Lift's saved 256-start reports contain 211 successes for BAR Padded 20k, 219 for BAR Padded 40.5k, 256 for K-26 Tree, 251 for K-26 Flat, and 183/255/252 for K-34 Flat L8/L16/L24. Tree K-34 training and dev32 completed, with 32/32 at L24. The Tree confirmation stopped before the K-34 rollouts. The K-26 reference digest, simulator versions, physical starts and proprioception matched, but 133 of 256 initial RGB fingerprints differed against the BAR reference. The Flat queue completed its rollouts and is waiting for Tree before final paired analysis. Individual SR above is descriptive pending resolution of the strict sensor check. Lift's offline 60-frame analysis finished and found +0.98% executed-prefix leaf density versus uniform.

On Can, matched-budget BAR 52.5k scored 223/256, K-26 Tree scored 240/256, and K-34 Tree L8 and L16 scored 147/256 and 241/256. L16 versus matched BAR had W/L 32/14 and +7.03 pp. Those reports matched physical, RGB and proprioceptive starts. K-34 L24 was still rolling out on ccmplanner V100 0 at this snapshot. Transport had no running job and the exact joint codec at 20k remained at 3/20 versus 20/20 for recorded actions.

### P0 and P1 on 21 December 2026

Can K-34 L24 finished at **248/256 (96.88%)**. All six reports agreed on seeds 57000–57255, physical state, RGB, proprioception and simulator settings. L24 improved on Padded BAR 52.5k by **+9.77 pp**, W/L **32/7**, paired 95% CI **[5.08, 14.45]**. Its contrasts against L16, K-26 Tree and Padded BAR 32k were +2.73 [−0.78, 6.64], +3.13 [0.00, 6.25] and +12.50 [7.81, 17.19] pp. The extended ten-contrast report is `can_bar28_tail_compare_32k/padded_matched_52500/paired_p0_20261221/` on ccmplanner. Can Padded Tree seed 102 started on ccmplanner V100 0 from the same exact Padded BAR 32k checkpoint and uses the same 256-start bank. Its [launcher](run_can_padded_seed102.sh) verifies the parent, windows and reference before the first update. The downstream queue checks starts across both seeds before computing the mean paired effect.

SmolVLA's additional contrasts use all 300 confirm starts and are exploratory. Tree L6 30k versus FM-10 +4k had W/L 44/47, ΔSR −1.00 pp [−7.00, 5.00], exact p=0.8341. Versus FM-1 30k it had W/L 53/45, ΔSR +2.67 pp [−3.67, 9.00], exact p=0.4797. Both Holm-adjusted p-values are 0.9594. The checkpoint-specific p50/p95 values were 83.29/85.30 ms (`timing30_tree`), 304.40/309.38 ms (`timing30_best`) and 99.07/100.91 ms (`timing30_adapted_fast`). The corresponding FM-10 anchors were 307.04, 302.88 and 306.03 ms and the spread across the seven series was 3.56%. The monitor documented a second idle CUDA context. The archived Flat L6 30k had 214/300 and 83.46/85.58 ms. The [contrast script](smolvla_early_contrasts.py) left the original selection and report unchanged and wrote `svla101_rgbref/early30_exploratory_20261221/paired.json` on aicenter1.

On Lift, the 16-scene renderer A/A on A100 0 reproduced one-level uint8 differences in the external camera across resets and processes. In the initial two-process probe the wrist camera was byte-identical and the largest measured external-camera difference was one intensity unit among the observed channels. Two independent 256-start checks met the archived-input preflight. The fresh series `lift_padded20_main/confirm_rgb_shared_20261221/` on aicenter1 uses the same pinned first camera observations for each policy, checks each native render against the ref before substitution, and records the native fingerprint and drift. The cap is 1 uint8 count and 64 changed channels per camera. Physics and proprioception must match exactly. Pairing still checks exact observation hashes, the archive SHA and both checkpoint and policy contracts. Previous results were preserved. The [new confirmation queue](run_lift_rgb_confirm.sh) runs both BARs, both K-26s and three K-34 exits per architecture on one A100.

Square split penalties use normalized left-child durations at both levels. The adaptive gradient spans four observations of each fixed parent and uses an RNG-preserving two-pass computation. The CPU tests verified equivalent gradients with dropout, exact symmetry, normalization and the fixed-fraction intervention. The A100 smoke ran all three modes with a source-parity check and separate loads for each depth. Both regularizers produced finite nonzero penalties on real observations, including Adaptive 0.16465 at the last smoke step. The next stage on A100 0 is 32-batch calibration after the original warmup, then the three-arm pilot at fixed +4k. `split_pilot_s101_20261221/` stores the fixed dev bank and gate. `split_confirm_20261221/` waits for that gate before training and comparing a second seed on an independent candidate bank.

The [SmolVLA seed queue](run_smolvla_tree_seed.sh) uses the original aicenter1 A100 1 GPU, asset and rollout profile. Joint seed 102 passed its split-run smoke and started training from the native checkpoint. Root-only is queued from the same native weights, with only the L6 head, root geometry and first six expert layers enabled for optimization. The independent unit is the new training seed. Confirmation uses the previously measured confirm300 bank and verifies all paired frames. The historical LIBERO quartet on cds2 remained queued for an exclusive V100. The Can and Lift latency queues use [the five-arm recipe](run_robomimic_final_latency.sh), verify exact checkpoint/report provenance, compare 10 controller prefixes, and report batch-one plan and eight-call timing separately.

The full Lift A/A re-render found 62/256 external-camera differences between processes, each within one intensity unit. The wrist camera matched on all 256 starts. The fresh parent BAR finished at 200/256 with the archived first frames. Square froze calibrated coefficients of 6.9019e−5 for Asymmetry and 4.8364e−5 for Adaptive before the first dev rollout. For both, the median weighted penalty-gradient norm was 5% of the action-gradient norm by the calibration estimate. The real SmolVLA Root-only smoke reproduced the Joint initial active weights and batch list, loaded a saved checkpoint and ran a full simulator episode. Its counters were `[4,4,4,4,4,4]`, `heads=[6]` and `prefix_layers=16`. All 31 CPU tests passed, including the split gradients on both levels of a small K-34 and the active Root-only parameter groups.

After review, the Lift preflight and rollout use the same 64-channel and one-intensity-unit bounds. Old audit reports without channel counters cannot serve as the preflight for a new series. Square freezes and checks the full policy contract on each block, including both horizons and ensemble mode. The new bank pins the archived fresh32, fresh64, fresh256 and dev96 reports, the two earlier confirmation series and all three pilot reports. The verified historical ranges on aicenter1 were 54100–54131, 54200–54263, 55000–55255 and 54000–54095. SmolVLA replication checks each report against its frozen selection and archived FM-10 reference, and checks the common Joint/Root-only schedule and checkpoint identity across Joint depths. The existing aicenter1 Square confirmation watcher was observed waiting for both the gate and the paired pilot table. These code corrections were made in the local checkout, with 36 CPU tests passing.

### Lift confirmation and Square pilot on 21 December 2026

Lift completed the ten-policy series with shared first RGB frames on seeds 64000–64255. The paired report verifies physical state, RGB, proprioception, policy contracts and the frame archive SHA. The audited series supersedes the individual SRs from the earlier attempts for paired comparisons. Reports are in `lift_padded20_main/confirm_rgb_shared_20261221/paired/` on aicenter1.

| Lift outcome | Successes on 256 starts |
|---|---:|
| Padded BAR 20k | 200 |
| Padded BAR 40.5k | 219 |
| K-26 Tree / Flat | 256 / 254 |
| K-34 Tree L8 / L16 / L24 | 182 / 256 / 256 |
| K-34 Flat L8 / L16 / L24 | 182 / 254 / 253 |

Tree L16 and L24 each gained 14.45 pp [10.16, 18.75] against equal-budget BAR, W/L 37/0. Tree L24 versus Flat L24 was +1.17 pp [0.00, 2.73], W/L 3/0. Both Tree L24 and its K-26 parent scored 256/256. The A100 command reference for V100 timing was exported and transferred to cds2.

The Square seed-101 regularization pilot completed on seeds 54000–54031. Temporal boundary SD is in action steps. Split fraction SD is in percentage points of the parent's interval, averaged within each level on the held-out observations.

| Square seed-101 arm | L24 +2k | L8 / L16 / L24 at +4k | Boundary SD | Split fraction SD, levels 1 / 2 |
|---|---:|---:|---:|---:|
| Baseline | 24/32 | 1 / 20 / 26 out of 32 | 0.199 | 1.63 / 2.99 |
| Asymmetry | 21/32 | 0 / 15 / 23 out of 32 | 0.196 | 1.76 / 1.77 |
| Adaptive | 18/32 | 0 / 16 / 26 out of 32 | 0.216 | 2.16 / 4.71 |

Adaptive versus Baseline at L24 +4k gave 0.00 pp [−12.50, 12.50], W/L 2/2. Asymmetry versus Baseline gave −9.38 pp [−21.88, 3.12], W/L 1/4. Adaptive met the frozen threshold with greater split variation and no observations over the saturation limit. Freezing mean split ratios on dev32 gave 26/32 for Baseline and 22/32 for Adaptive. Learned minus fixed gave W/L 2/2 and 5/1 respectively, with matching physical and sensor starts. The dev results are under `split_pilot_s101_20261221/` and `split_mechanism_20261221/`. Square seed 102 Baseline finished training, and Adaptive was at 3,682/4,500 updates. The approved `7274e1b` confirmation runner verified the historical-bank exclusions before training the second seed.

Can seed 102 finished both training stages on ccmplanner. K-26 scored 241/256, compared with 240/256 on seed 101, with matching physical and sensor starts. K-34 L8 was at 27 successes in 45/256 episodes on the second seed. L16 and L24 are queued. SmolVLA Joint seed 102 reached 30k on aicenter1. At 24k its L6/L10/L16 dev100 scores were 73/73/67, and L16 at 28k was in progress. Joint confirm300 precedes Root-only training. The independent CPU analysis on `7274e1b` is waiting for those reports. LIBERO, Can and Lift clean timing remain queued. The LIBERO watcher was blocked by a CUDA context on each cds2 V100 at the 14:50 MSK snapshot.

### LIBERO BAR and K-34 batch-one latency on cds2

The timing finished on cds2 V100 1 using the reviewed runner `faa9d7f` and the historical model checkout `9e3274f`. Each policy ran on the same 80 prepared observations in three rotated orders, giving 240 measurements per policy. The timer includes input preparation, model computation, ActionCodec decoding for BAR, and eight controller commands returned to CPU. SR is from the same seed-0 weights and the frozen confirm500 bank.

| Policy | Confirm500 SR | Plan p50 (ms) | Plan p95 (ms) | p50 speedup vs BAR |
|---|---:|---:|---:|---:|
| BAR | 441/500 (88.2%) | 206.18 | 210.64 | 1.00× |
| K-34 L8 | 440/500 (88.0%) | 71.61 | 74.37 | 2.88× |
| K-34 L16 | 452/500 (90.4%) | 99.26 | 102.77 | 2.08× |
| K-34 L24 | 457/500 (91.4%) | 127.85 | 130.75 | 1.61× |

The 98 process checks recorded one timing process and one resident CUDA context. In the 168 samples saved for resident PID 1500854, `pmon` showed `-` for both SM and memory-controller utilization in every row. There were no explicit zeros and no positive utilization readings for that PID. The full host log contains 170 rows for the same PID with the same readings. The primary result is `reports/k34_k33_confirm500_run/latency.json` on cds2, SHA-256 `0834bb26927574e30cf1221b427d0af6577f91a320b2a113e5bfa3f6f0376566`. The archived plan digest and timing runner digest matched the report. The Lift timing queue uses its separate exclusive-GPU gate.

### Exploratory paired comparisons between LIBERO K-34 exits

All 600 Tree rollout blocks were revalidated against the frozen plan and their common start fingerprints. The paired bootstrap used the original 20,000 task-stratified draws and kept the outcomes for both training seeds together for each scene. The entries show ΔSR and paired percentile 95% CI in percentage points, with wins/losses for each seed.

| Contrast | Seed 0, Δ [95% CI], W/L | Seed 1, Δ [95% CI], W/L | Equal-weight mean, Δ [95% CI] |
|---|---:|---:|---:|
| L8 − L16 | −2.4 [−5.6, 0.8], 30/42 | −5.4 [−9.0, −2.0], 28/55 | −3.9 [−6.3, −1.5] |
| L8 − L24 | −3.4 [−6.6, −0.2], 27/44 | −5.2 [−8.6, −1.8], 26/52 | −4.3 [−6.7, −2.0] |
| L16 − L24 | −1.0 [−4.2, 2.0], 30/35 | +0.2 [−2.6, 3.0], 28/27 | −0.4 [−2.6, 1.7] |

For L16 versus L24, the lower confidence bound of the two-seed mean exceeds the exploratory −3 pp reference. Seed 0 alone has a lower bound of −4.2 pp. The primary predeclared analysis compared each exit with BAR. The [supplemental analyzer](analyze_libero_k34_depths.py) uses the original frozen verifier and writes a separate report. Timing seed 1 is supported through `TIMING_SEED=1` and writes `latency_seed1.json` alongside the seed-0 report.

The Square mechanism runner now checks the exact common archive SHA for the 96 training and 60 validation observations before reusing any completed confirmation rollout. Each new call records its explicit policy label. Legacy `tree101` labels can be reused when the archive, checkpoint, policy contract, geometry report SHA and matched starts all verify. The summary includes the Learned and Fixed success rates for each policy, their loss in percentage points, and paired intervals for Adaptive loss minus Baseline loss. The original waiting mechanism process on aicenter1 was confirmed to still have the old significance gate and was suspended while the independent Square confirmation continued. Updating that queue awaits review and pull.

For an exclusive repeat of the LIBERO timing, run with `EXCLUSIVE_TIMING_REPEAT=1` and the desired `TIMING_SEED`. The runner checks for other CUDA contexts and writes `latency_seed0_exclusive.json` or `latency_seed1_exclusive.json`, preserving the original timing. Both cds2 V100s still had resident CUDA contexts at the 16:35 MSK check.

The obsolete Square mechanism waiter was terminated on aicenter1 and its lock was acquired successfully in a nonblocking check. The separate confirm queue continued its rollouts. The previous dev mechanism evaluations are available for reuse. The main checkouts were still at `6812b47` on aicenter1 and `faa9d7f` on cds2 when checked, so the replacement queue and exclusive LIBERO repeats await the reviewed cluster revision. The geometry runner now reuses the original report and mean fractions when a fixed-ratio rollout already exists. It validates the stored geometry SHA, archive and weights before resuming. The regression test resumed a partial rollout with a legacy label and rejected a changed report digest. All 44 CPU tests passed.

After the pull to `af02e52`, the replacement Square mechanism queue acquired its lock on aicenter1 and began waiting for the paired confirmation table. On cds2, a single queue now waits for an exclusive V100, measures LIBERO seeds 0 and 1 in separate reports on the selected card, and then runs the pinned Lift timing. It replaces the two previous waiting processes. Both V100s still had other CUDA contexts at the launch check. The original LIBERO timing report retained its SHA-256.

### Completed Square, Can and SmolVLA confirmations

Square completed all 1,024 confirmation episodes and all 1,024 fixed-fraction episodes on the same starts. Learned Baseline/Adaptive scores were 201/203 out of 256 on seed 101 and 191/196 on seed 102. The average Adaptive gain was +1.37 pp with paired 95% CI [−2.54, +5.27]. With fractions fixed, Baseline/Adaptive scored 205/197 on seed 101 and 181/186 on seed 102. Adaptive minus Baseline in loss from fixing the fractions was +1.95 pp [−3.71, +7.62]. The paired mechanism table is `split_mechanism_20261221/results.md` on aicenter1.

Can Padded Tree seed 102 completed all exits. K-26 scored 241/256, and K-34 L8, L16 and L24 scored 148/256, 235/256 and 246/256. The equal-weight L24 mean across seeds was 96.48%, compared with 87.11% for the 52.5k Padded BAR on the common bank. The paired mean contrast was +9.38 pp [5.08, 13.87]. Can timing saved its command agreement checks and 720 individual samples, but its final exclusivity check detected another CUDA context. The incomplete report remains in place. The replacement `can_latency_retry_queue` waits for an exclusive V100 0 on ccmplanner and saves a separate report for each attempt. The two LIBERO repeats and Lift timing are still waiting for an exclusive V100 on cds2.

SmolVLA Joint seed 102 completed confirm300 with 226/300 at L6, 217/300 at L10 and 211/300 at L16. Root-only reached 70/100 at the 4k dev evaluation, then resumed training. It was above 5.9k/30k at the status check, with seven dev100 evaluations and its L6 confirm300 scheduled after training.

At the user's direction, the cds2 exclusive wait was replaced by a monitored timing of both LIBERO seeds on `cuda:1` using the same frozen bank. The resident context is PID 1500854. The preflight GPU utilization was 0%, and the per-process `pmon` fields were unreported. The run writes into `reports/k34_k33_confirm500_run/resident_cuda1.7xBnqM/`; the original latency report remains untouched. The local Robomimic timing runner now supports the same explicit monitored context for a subsequent Lift run, using separate output and retaining command agreement checks. The new option awaits review and pull.

Both LIBERO repeats completed on that V100 with the original plan digest and identical observations. Each row contains 240 samples per seed.

| Policy | Seed 0 p50 / p95 (ms) | Seed 1 p50 / p95 (ms) |
|---|---:|---:|
| BAR | 207.40 / 255.06 | 204.89 / 209.83 |
| K-34 L8 | 72.74 / 87.60 | 71.56 / 74.04 |
| K-34 L16 | 100.40 / 103.08 | 99.20 / 102.11 |
| K-34 L24 | 129.12 / 159.75 | 127.81 / 130.71 |

The seed-0 BAR round medians were 206.44, 204.60, and 252.27 ms. The seed-1 BAR round medians were 205.93, 204.31, and 204.49 ms. Both seed series put the L16 p50 speedup near 2.07×. The resident context's SM and memory-controller activity were unreported in all 338 cumulative samples. The slow seed-0 round is visible in the report. The original `latency.json` retained its digest. All 47 CPU tests passed after adding the monitored-context option to the local Robomimic runner.

The complete host `pmon` log was reconciled with the process audits. It contained 340 rows for resident PID 1500854, all with unreported SM and memory-controller activity. The only other PIDs were 3984971 and 3987724, the two timing processes. No sampled third process explains the slow seed-0 round. The revised local monitor rejects any unexpected PID in the sampled log for the timed GPU, pins the host timing PID, and requires fresh samples of the allowed resident PID and a new one at the end. All 50 CPU tests passed. Shared-context Lift timing and the LIBERO seed-0 repeat await review and deployment of the monitor change.

The [confirmation and latency summary](../reports/sr_latency/summary.md) includes the matched two-seed SmolVLA contrasts and the Pareto figure. All 300 starts passed the frozen-policy, reference and start-identity checks on both seeds. The L6 contrasts averaged over training seeds were +10.17 pp [4.67, 15.67] vs native FM-10, +1.17 pp [−4.00, 6.34] vs the selected FM-10 +4k, +4.83 pp [−0.67, 10.33] vs FM-1 +30k, and +4.50 pp [−0.67, 9.67] vs their own L16 exits. The task-stratified bootstrap sampled the two seed outcomes together on each start. Root-only reached 28,240 of 30,000 updates and remains queued for the matched confirmation.

Transport dev8 passed the prefix raw-control gate at all 843 planned endpoints. Validation20 began automatically. After 13 completed demonstrations the raw branch matched all 813/403/198 endpoints for the 8/16/32-command windows. Decoded reached all endpoints as well. At eight commands it lost none of the 450 reference-stable grasps and had 0.93/5.22 mm median/p95 payload position error. The validation result is still partial. The Can timing retry could not be checked in this status pass because SSH to ccmplanner timed out.

The local monitor additionally rejects gaps greater than four seconds between consecutive samples of the allowed resident PID, including when sampling resumes before the next audit. The regression test also covers midnight rollover. The archived LIBERO `pmon` log has 340 resident samples with 324 one-second and 15 two-second gaps. All 51 CPU tests passed. Lift and the seed-0 repeat await the updated monitor on cds2 for shared-context timing.

SmolVLA Root-only reached its exact 30k checkpoint and began the queued dev100 series. The seed-102 Joint L6 command-reference export waits for Root-only confirm300 on the same A100. It uses the exact Joint 30k weights, the L6 dev report, and the original FM-10 observation bank and anchor. The V100 measurement follows reference export and cross-device parity. Transport validation reached 17/20 demonstrations, with exact Raw at all 1,801 endpoints and 0/575 eight-command endpoint grasp losses. The closed-loop BAR pilot decision awaits the complete validation report.
