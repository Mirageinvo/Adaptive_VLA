# IJCAI evaluation plan for SmolVLA and Robomimic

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
