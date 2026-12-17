# SmolVLA, Square, Can, Tool Hang and Lift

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

Before timing on V100, run timing-reference on the original FM-10 evaluation GPU. It exports full commands on ten archived observations after matching their original plan hashes. Place the resulting fm10_timing_reference.json alongside the archived inputs on the timing host and set SMOLVLA_TIMING_REFERENCE to its path. Cross-GPU timing requires an absolute command error at most 0.002, RMSE at most 0.0005, identical gripper sign for every command and ten velocity calls on every preflight frame. Timing on the original GPU retains the bitwise check. These are preflight limits. Real cross-GPU parity is recorded by the runner.

Use the exclusive V100 for timing, timing-early, timing30 and timing-best. Timing30 runs four series with a common native FM-10 anchor and at most four models in memory per series. With all dev100 results from 4k through 30k available, select-best records the checkpoint for each architecture with the most successes. Ties go to the earliest step. Timing-best measures selected checkpoints that differ from 30k. It reuses the 30k results for a winner at the final step. Use timing-adapted after measuring FM-1 on the adapted weights if including this arm in confirmation.

Freeze pins both tables together, one with the matched 30k budget and one with selected dev100 checkpoints. Both include native FM-10 and the fastest eligible native FM. The fixed-budget table can also include paired early exits. Set CONFIRM_FAST_ADAPT=1 to include adapted FM-1 with its measured timing and SR. Then run confirm on the original evaluation stack on the independent 300-start bank. Shared checkpoint and execution profiles run once and populate both tables. Confirmation writes summary.json and tables/results.md. Resume requires the original policy and rollout protocol.

## Square and Can

Use run_robomimic_measurements.sh square-flat-early OUT to reuse the short Flat L24 report when both the reference and rollout plan match. Set REUSE_L24=0 for a separate three-depth evaluation on another GPU. The square-flat40 stage implements the full 500+40,000 recipe. When training already exists, evaluate its final checkpoint directly on the shared 256-start bank.

Run square-seed OUT tree 102 and square-seed OUT flat 102 from the same BAR 16k checkpoint. The runner evaluates K-26 at +16k and K-34 L24 after 500+4,000 updates. Run square-confirm OUT REPLICA_OUT 102 once the four checkpoint directories are accessible. Supply SQUARE_FRESH32 and SQUARE_FRESH64 to check disjointness. The new shared bank starts at 60000 by default. The analysis resamples physical starts jointly across the four policies. When calling Robomimic freeze directly, set --exit-depth LABEL=24 for every K-34 full exit. The frozen plan binds the checkpoint, architecture, mode, plan length, execution length, ensemble setting and exit depth.

For Can, can-best selects from +4k through +40k by dev32 SR, validation loss and earlier checkpoint. The can36 stage evaluates a fixed +36k. Both take OUT tree|flat and the same CAN_BANK102. Reuse existing selection evaluations where weights and starts match. The can-only OUT stage uses CAN_TREE_K34 and adds an 80-window parity audit through warmup. Its default comparison is on dev32. Set COUNT=256 to use the K-26 fresh256 reference. The robomimic_can_phases.py runner can replay all discordances or a balanced subset via --max-per-outcome.

Use robomimic_policy_latency.py --arm LABEL RUN ROLLOUT once per policy in one command on the free V100. The runner measures exact Square BAR 32k, K-26 and any selected K-34 depths with one observation bank. It checks controller parameters and checkpoint hashes, and records the median and p95 for a plan and for eight consecutive actions.

## Tool Hang and Lift

Use run_robomimic_ph.sh TASK STAGE OUT [tree|flat|both] with tool_hang or lift. Start with mini or prepare. The preparer validates source SHA-256, raw validation replay, camera order, state-to-action alignment and three rendered demonstrations before full conversion. The task limits are 800 and 400 commands. The official Tool Hang horizon is 700. We use 800 because the verified PH recording lengths extend to 744. Tool Hang saves the first successful step and reports SR@700 and SR@800 from the same episodes. The two tasks use separate paths, banks and checkpoints.

Train with codec (8k), then bar (12k + 4k) when held-out replay retains at least 14/20. If the codec gate fails, inspect replay and run one continuation via codec20 or codec40. Set CODEC_RUN explicitly to use the resulting codebook. Proceed to heads and exits if BAR gets at least 6/32. If it gets 1–5/32 and reaches a meaningful phase, bar24 adds one defined continuation. Set BAR_CHECKPOINT to the accepted BAR checkpoint for later stages, then use confirm to pin final policies and evaluate paired fresh256. Tool Hang uses the side and wrist cameras. Lift uses the agent-view and wrist cameras.

The robomimic_measurements.py runner writes the frozen plan, episode and comparison tables, a Markdown summary, and optional figures. Supply timing with the same checkpoint SHA and exit depth to add a latency row. For long jobs estimate training ETA from steady-state updates per second and report rollout time separately using observed seconds per episode.
