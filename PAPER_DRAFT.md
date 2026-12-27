# Hierarchical Action Trees for Efficient Single-Pass Vision-Language-Action Policies

## Abstract

Vision-language-action policies often generate an action plan through several sequential evaluations of an action expert. We study a family of single-pass decoders that predicts continuous action chunks in one traversal of the expert. Our central contribution, **Action Trees**, initializes deeper queries by expanding parent representations into nested temporal intervals. Each exit produces a complete action plan. We adapt the decoders to blockwise autoregressive and flow-matching policies. On BAR LIBERO, Action Tree achieves 91.5% success at L16 and 91.9% at L24 across two training seeds. Exiting at L16 lowers median plan latency by 24.3% relative to L24 in the same timing series. Flat-16 has comparable success at both depths. On Square, perturbing matched query representations demonstrates that Action Tree and Progressive Flat differ in their sensitivity to temporal permutations even when their query schedules and readouts agree.

## 1 Introduction

An action-chunk policy receives observations and a task instruction, predicts a sequence of future actions, and executes a prefix before observing the scene again. The time spent generating the plan contributes directly to replanning latency. Blockwise autoregression predicts successive token blocks, while flow matching repeatedly evaluates a learned vector field. In both cases, the number of sequential expert evaluations affects latency even when the observation is encoded only once. [ActionCodec](https://arxiv.org/abs/2602.15397), [SmolVLA](https://arxiv.org/abs/2506.01844).

We replace iterative action generation with hierarchical temporal decoding. The action expert starts with four interval representations covering the prediction horizon. At prescribed depths it can split each active interval into two and pass information from parent to child. The roots, intermediate nodes, and leaves each support a complete action plan. A deployment can select an exit depth in advance and terminate computation after the selected readout. Every exit retains the original plan horizon and execution length.

We investigate three questions. How does single-pass decoding change the latency–success trade-off relative to the source policy? How much quality does Action Tree retain when it exits early? How does parent-to-child expansion change the learned representations? Flat-16 controls for single-pass decoding. Progressive Flat adds queries at the same layers as Action Tree and uses the same readout in the matched comparison. We compare the latter pair on shared physical starts and through controlled perturbations of their query representations.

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

The 24k L6 profile reduces median plan time by 72.7% relative to FM-10 in the same series and by 15.7% relative to the FM-1 measurement in the native timing series. Its success rates in this table come from the development bank. On the independent reserve100 bank, the 30k Action Tree L6 seed 101 achieves 74/100 successes, compared with 66/100 for native FM-10. The paired difference is +8 pp (95% CI [−3, 19]). The registered two-seed comparisons with Root-only and Flat-4 use the same reserve bank. [Timing and confirmation protocol](experiments/MEASUREMENTS.md#smolvla-libero-long).

### 4.3 Additional Robomimic diagnostics

On Can, the two +36k K-26 tree seeds achieved 207/256 and 75/256 compared with 92/256 for BAR 28k. The paired improvement therefore varies from +44.92 pp to −6.64 pp across seeds. A diagnostic replay of Can training demonstrations found that among successful replays with a detected placement, none of the 169 associated actions appeared in an executable eight-step prefix of a complete training window. On Lift, adding masked training windows near the end of the demonstrations raised replayed policy success from 0/32 to 27/32 with the same initial BAR and additional update budget. Grasp frequency increased from 0/32 to 28/32. This establishes a usable Lift BAR baseline for the decoder experiment. [Can and Lift results](experiments/MEASUREMENTS.md#completed-measurements-from-these-launches).

### 4.4 BAR LIBERO on paired starts

| Exit | Action Tree SR | Flat-16 SR | Tree − Flat SR (95% CI, pp) | Tree / Flat query-layers | Tree / Flat median plan latency (ms) |
|---|---:|---:|---:|---:|---:|
| L8 | — | — | — | 32 / 128 | 68.90 / 69.82 |
| L16 | 91.50% | 91.90% | −0.40 [−2.50, 1.70] | 128 / 256 | 88.16 / 88.93 |
| L24 | 91.90% | 91.80% | +0.10 [−1.70, 1.90] | 352 / 384 | 116.50 / 111.34 |

Success rates average two training seeds on 500 shared physical starts per seed. In the single-V100 timing series for seed 0, exiting Tree at L16 instead of L24 reduces median latency by 24.3% and query-layers by 63.6%. The mean latency difference between Tree and Flat-16 at L16 is +0.02 ms (95% CI [−0.41, 0.46]). Tree is slower at L24 by +5.29 ms on average (95% CI [4.16, 6.45]). Both success-rate intervals fit within a descriptive ±3 pp band. The BAR latency measurements come from a separate series. [Paired success and latency](reports/ijcai_final_results_2026-12-27.json).

### 4.5 Hierarchy at matched query schedules

On Square dev64, the Tree–Progressive Flat success difference is +2.34 pp at L16 and −3.13 pp at L24. The additional depth-by-architecture contrast is +5.47 pp (95% CI [−10.16, 21.88]). Its bootstrap resamples whole physical starts, keeping all depths, architectures, and seeds together. Under permutations of complete queries at the same point in the backbone, the quadratic coefficient relating the number of swapped pairs to action-prefix MAE is higher for Tree by 0.00103 (95% CI [0.00054, 0.00155]). This establishes a difference in perturbation sensitivity. Whether that difference improves control remains an empirical question. [Matched controls](reports/ijcai_final_results_2026-12-27.json).

## 5 Limitations

The experiments assess simulated closed-loop behavior. The quality of the single-pass replacement varies with the source policy, task, checkpoint, and training seed. On Square the one-pass Flat control achieves similar success to the tree on the confirmation bank. The results support the effectiveness of the overall conversion and leave the isolated success-rate contribution of hierarchy uncertain. Early stopping saves action-expert computation and leaves an observation-encoding cost, especially on SmolVLA. Transport currently has a codec replay diagnostic, with 1/20 fully reconstructed demonstrations succeeding at 8k. The two-arm tree has yet to be evaluated as a closed-loop policy.
