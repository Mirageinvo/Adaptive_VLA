# Hierarchical Action Trees for Efficient Single-Pass Vision-Language-Action Policies

## Abstract

Vision-language-action policies often generate an action plan through several sequential evaluations of an action expert. We present a temporal tree decoder that predicts continuous actions in one traversal of the expert and can produce a complete plan at three depths. The decoder represents a plan as nested temporal intervals. Coarse intervals provide executable actions, and deeper layers split the intervals and refine their predictions. We adapt this decoder to checkpoints from a blockwise autoregressive policy and a flow-matching policy. On 256 paired Robomimic Square starts, the full-depth tree improves over an extended BAR baseline by 13.48 percentage points on average across two decoder training seeds. The first tree seed reduces median plan latency from 315.9 to 168.9 ms on a V100. On SmolVLA, the six-layer tree exit generates a plan in 82.7 ms, compared with 302.6 ms for ten-step flow matching and 98.1 ms for single-step flow matching. The held-out success-rate comparison for SmolVLA is in progress.

## 1 Introduction

An action-chunk policy receives observations and a task instruction, predicts a sequence of future actions, and executes a prefix before observing the scene again. The time spent generating the plan contributes directly to replanning latency. Blockwise autoregression predicts successive token blocks, while flow matching repeatedly evaluates a learned vector field. In both cases, the number of sequential expert evaluations affects latency even when the observation is encoded only once. [ActionCodec](https://arxiv.org/abs/2602.15397), [SmolVLA](https://arxiv.org/abs/2506.01844).

We replace iterative action generation with hierarchical temporal decoding. The action expert starts with four interval representations covering the prediction horizon. At prescribed depths it can split each active interval into two and pass information from parent to child. The roots, intermediate nodes, and leaves each support a complete action plan. A deployment can select an exit depth in advance and terminate computation after the selected readout. Every exit retains the original plan horizon and execution length.

We investigate three questions. Can the tree improve the latency–success trade-off relative to the source policy? Can its earlier exits reduce latency while retaining useful closed-loop behavior? Does temporal hierarchy contribute beyond direct, single-pass prediction? We study the last question with a flat multi-exit control and report paired comparisons across training seeds where available.

## 2 Related Work

**Action chunks and generation.** ACT learns a policy over sequences of actions, and FAST and ActionCodec compress chunks into tokens suitable for autoregressive prediction. Flow-based policies such as π₀ and SmolVLA generate continuous action chunks by integrating a learned vector field. Our starting checkpoints represent both approaches. We retain the expert initialization and train continuous action readouts from demonstrations. The source policies remain baselines, including the fast one-step integration profile of SmolVLA. [ACT](https://arxiv.org/abs/2304.13705), [FAST](https://arxiv.org/abs/2501.09747), [ActionCodec](https://arxiv.org/abs/2602.15397), [π₀](https://arxiv.org/abs/2410.24164), [SmolVLA](https://arxiv.org/abs/2506.01844).

**Early exits.** BranchyNet attaches intermediate predictors to a network to support early termination. Here the intermediate predictors decode actions over a full future horizon. Different exits read different levels of a learned temporal partition. We select the exit depth explicitly for each evaluation, which lets us compare the closed-loop success rate and latency of several depths within one checkpoint. [BranchyNet](https://arxiv.org/abs/1709.01686).

## 3 Method

**Temporal partition.** Four learned root queries enter the action expert. Root duration logits produce positive widths that sum to the action horizon (H). At each refinement depth, a learned split divides the parent interval and an expansion module initializes its two children from the parent representation. The number of intervals read at the three exits is 4, 8, and 16. Previously formed nodes remain available during deeper expert computation.

**Plan readout.** At exit depth $d$, let $h_i$ and $I_i$ denote the representation and time interval of node $i$ at the selected tree level. The readout evaluates a shared, time-conditioned MLP over the plan horizon. Smooth weights $w_i(t)$ sum to one at each plan time and combine the node predictions.

$$
y_d(t)=\sum_i w_i(t)\,f_d\!\left(h_i,\,\phi(t/H),\,\phi(\mathrm{local}(t,I_i))\right).
$$

The readout bounds the continuous motion commands and converts the gripper logit to a binary command. The training loss is L1 on motion plus 0.1 times binary cross-entropy on gripper commands, averaged across selected exits during joint training. Padding masks exclude unrecorded actions, and the gripper loss excludes zero-valued demonstration commands. Each early exit uses a learned readout and stops the expert at its selected depth.

| Source policy | Plan / executed prefix | Exit depths | Source decoding |
|---|---:|---|---|
| ActionCodec BAR on Robomimic | 20 / 8 | 8, 16, 24 | Three token blocks and codec decoding |
| SmolVLA on LIBERO-Long | 50 / 10 | 6, 10, 16 | Flow matching with a selectable integration step count |

**Adaptation and controls.** For Square, the 24-layer K-26 policy starts from BAR 16k and trains for 16k updates. K-34 copies the full readout to two new heads, warms up those heads for 500 updates, and trains the three exits jointly for another 4k. The flat control uses 16 fixed temporal intervals and the same exit depths and training budget. For SmolVLA, both direct decoders reuse the pretrained action expert and keep the vision-language prefix frozen. The prefix is computed in full even when the expert exits early. The matched 30k protocol trains Tree, Flat, and native flow matching with the same window schedule and effective batch size. The 24k early-exit group uses all three depths of the same tree checkpoint. [Implementation and frozen evaluation protocol](experiments/MEASUREMENTS.md).

## 4 Experiments

**Evaluation.** Square uses 256 shared physical starts and two training seeds for each direct decoder. The estimates average the two seed effects on the same scenes. Paired bootstrap resampling keeps each physical scene together across seeds. SmolVLA uses 100 development episodes and a separate frozen bank of 300 confirmation episodes, with a matched 30k comparison and a secondary 24k early-exit group. We measure latency on preloaded raw observations at batch size one, from observation preprocessing to controller-ready actions on the CPU. We report median and 95th-percentile plan latency. The SmolVLA V100 campaign recorded one active timing process alongside an idle CUDA context, with 3.56% variation in the native FM-10 median across seven series. [Benchmark sources and protocol](experiments/MEASUREMENTS.md), [Robomimic](https://proceedings.mlr.press/v164/mandlekar22a.html), [LIBERO](https://arxiv.org/abs/2306.03310).

### 4.1 Square

| Policy | Seed 101 SR | Seed 102 SR | Mean SR | Plan p50 (ms) |
|---|---:|---:|---:|---:|
| BAR 16k | — | — | 50.00% | 315.0 |
| BAR 32k | — | — | 62.50% | 315.9 |
| K-34 Flat L24 | 77.73% | 76.56% | 77.15% | 165.7 |
| K-34 Tree L24 | 75.78% | 76.17% | 75.98% | 168.9 |

Each BAR row represents one shared reference. The Tree and Flat timing numbers are from seed 101. On the paired bank, the average tree improvement over BAR 32k is **+13.48 pp** (95% CI [7.42, 19.53]). The average Tree–Flat difference is **−1.17 pp** (95% CI [−5.47, 3.12]). The K-26-to-K-34 increase is 12.9 pp for Tree and 14.6 pp for Flat. The changes between stages include an additional 4,500 updates, and both architectures benefit. The exact fixed-update BAR 36.5k control is in progress. [Square results](experiments/MEASUREMENTS.md#completed-measurements-from-these-launches).

### 4.2 SmolVLA on LIBERO-Long

| Policy | Dev100 SR | Plan p50 (ms) | Plan p95 (ms) |
|---|---:|---:|---:|
| Native FM-10 | 71% | 302.57 | 308.17 |
| Native FM-1 | 73% | 98.09 | 102.07 |
| Adapted FM-1 at 30k | 70% | 99.07 | 100.91 |
| Tree 24k L6 | 80% | 82.67 | 84.25 |
| Tree 24k L10 | 80% | 89.87 | 103.46 |
| Tree 24k L16 | 70% | 99.71 | 101.68 |

The 24k L6 profile reduces median plan time by 72.7% relative to FM-10 in the same series and by 15.7% relative to the FM-1 measurement in the native timing series. Its success rates in this table come from the development bank. Native FM-10 completed the confirmation bank at 189/300 (63.0%). The other confirmation rollouts are in progress. The final table will report the registered paired contrasts, including the comparison against the adapted FM controls. [Timing and confirmation protocol](experiments/MEASUREMENTS.md#smolvla-libero-long).

### 4.3 Additional Robomimic diagnostics

On Can, the two +36k K-26 tree seeds achieved 207/256 and 75/256 compared with 92/256 for BAR 28k. The paired improvement therefore varies from +44.92 pp to −6.64 pp across seeds. A diagnostic replay of Can training demonstrations found that among successful replays with a detected placement, none of the 169 associated actions appeared in an executable eight-step prefix of a complete training window. On Lift, adding masked training windows near the end of the demonstrations raised replayed policy success from 0/32 to 27/32 with the same initial BAR and additional update budget. Grasp frequency increased from 0/32 to 28/32. This establishes a usable Lift BAR baseline for the decoder experiment. [Can and Lift results](experiments/MEASUREMENTS.md#completed-measurements-from-these-launches).

## 5 Limitations

The experiments assess simulated closed-loop behavior. The quality of the single-pass replacement varies with the source policy, task, checkpoint, and training seed. On Square the one-pass Flat control achieves similar success to the tree on the confirmation bank. The results support the effectiveness of the overall conversion and leave the isolated success-rate contribution of hierarchy uncertain. Early stopping saves action-expert computation and leaves an observation-encoding cost, especially on SmolVLA. Transport currently has a codec replay diagnostic, with 1/20 fully reconstructed demonstrations succeeding at 8k. The two-arm tree has yet to be evaluated as a closed-loop policy.
