# Follow-up tree mechanism experiments

This study uses `reports/tree_mechanisms/<series>/<run_id>` and the 46-stage `tree_mechanisms_queue.csv`. The existing Tree/Flat-4 and Square geometry ablation runners use a separate namespace. The dispatcher never executes the CSV's description or budget fields as shell commands.

## Archive findings

| Archive | Result | Status |
|---|---|---|
| K‑35 on ccmplanner | Held-out oracle gap 13.30%. Arm error over the first eight actions improved by 5.49%. Fixed-route loss was 0.08368 against 0.06353 for dense L24, a ratio of 1.317 against the prespecified limit of 1.25. | `stopped_low_oracle`. Pilot and latency have no result. `reports/k35` is present. `data/k35` was absent at the default path. |
| K‑32 on cds2 | Independently trained T−P was +10.0 pp, 95% CI [−1.11, +22.22] pp. | Reports and `data/k32/runs/T_s0/final.pt` exist. |
| K‑36 on cds2 | T32−P32 +2.5 pp [−1.33, +6.33], T32−parent +1.0 pp [−3.0, +5.0]. | `stopped_A_no_signal`. This compares different trained policies. |
| K‑44 on cds2 | 96 starts, 86 active. T32 82/96, tuned level selection 79/96, fixed 80/96, oracle 91/96. | T shards exist. Default `descendants_ablation` directory had no P reports. The existing diagnostic selects rescued T scenes and cannot estimate the full-bank T−P difference. |
| K‑46 and K‑53 on cds2 | K‑46 adapter checkpoint and analyses exist. K‑53 retained the gates checkpoint and an admitted four-row g=0/1 replay report. | Read and inventoried. The historical GPU smoke was not rerun for this study. |
| K‑52 on ccmplanner | Probe report and 8,024-byte adapter checkpoint exist. | Verified by SHA-256. |

## Local runners

The existing Square A/A trace on aicenter1 completed on all 16 starts. RGB was the first observed discrepancy on every closed-loop pair. Under identical recorded commands, both physical trajectories and every success signal matched on all 16 starts, while RGB differed in 15. Two closed-loop pairs changed episode success. Confirmation remains blocked pending a reproducible rendering path.

- `X01`, `X02`, `X03`, `B00`, `C00` freeze the protocol, inventory archived bytes, verify the exact Square BASE lineage, index the archived K‑44 outcomes and recover the recorded K‑53 checks.
- `A01` tests the 36 routes. `A02` checks source parity, route counters, first-stage invariance and weight conservation on 16 real observations. It also records synchronized forward latency on prepared inputs for dense L24 and compact fixed routes. `A03` trains from the exact K‑34 source with a common balanced cut schedule and checkpointed optimizer, scaler and RNG. `A04` builds the train/validation oracle panels on the same 36 routes and applies the registered held-out loss gate. `A05` reuses the existing five-fold selector trainer and stops if the oracle gate fails.
- `X07` creates a shared signed demonstration cache. It records root, intermediate and leaf features from L8, L16 and L24 respectively, leaf readout activations, dense preactivations, actions and verified end-effector poses at state times 0–20. `B02` and `B03` fit the conditional movement head and verify the T/P intervention contract. `D01` and `D02` fit the nested and direct pose probes on the same cache with identical parameter counts, optimizer budget and initialization.

For the first run put the signed inputs in a JSON configuration. The values below identify the current aicenter1 Square baseline paths.

```json
{
  "archive_root": ".",
  "square_dataset": "data/robomimic/square_ph_v15/full_image.hdf5",
  "square_bases": {
    "101": "data/robomimic/square_ph_v15/split_pilot_s101_20261221/none",
    "102": "data/robomimic/square_ph_v15/split_confirm_20261221/s102_none"
  }
}
```

```bash
python experiments/tree_mechanisms.py inventory --root .
python experiments/tree_mechanisms.py plan --series A --seed 101 --config study.json --out reports/tree_mechanisms/A/seed101
python experiments/tree_mechanisms.py check --plan reports/tree_mechanisms/A/seed101/plan.json
python experiments/tree_mechanisms.py smoke --plan reports/tree_mechanisms/A/seed101/plan.json --device cuda:0
python experiments/tree_mechanisms.py run --plan reports/tree_mechanisms/A/seed101/plan.json --stage X07 --device cuda:0
python experiments/tree_mechanisms.py status --plan reports/tree_mechanisms/A/seed101/plan.json
```

Run CUDA stages in the existing Square virtual environment and use the corresponding EGL device. Pin the approved checkout for the run. Use `--resume` for an interrupted compact training stage. Outputs and stage receipts pin their inputs by SHA-256. Separate study directories keep results from different runs or seed choices independent.

Run the pre-adaptation panel with `python experiments/tree_mechanisms_k35_panel.py --plan PLAN --out PANEL.json --device CUDA_DEVICE`. It records all 36 compact routes and both dense exits on 64 train and 32 validation windows. Use a new output and add `--profile-selector` after A05 passes to time 80 validation inputs with adaptive selection and with the same fixed route with and without selector calls.

Use `python experiments/square_tp_audit.py --repo PINNED_CHECKOUT --plan PLAN --out TP_AXES.json` to audit the completed B03 operator on CPU. Use `python experiments/robomimic_square_render_probe.py --traces TRACE_DIR --seed 70011 --out RENDER_DIR` in the original EGL environment to compare repeated renders, camera order, shadows, and MSAA. The render report records paired preprocessed inputs and the spatial pixel differences for an archived physical state.

Use `python experiments/tree_mechanisms_pose_controls.py --plan PLAN --run CHECKPOINT --variant tree --device CUDA_DEVICE --out RESULTS --phase-metrics --plot` for the second training seed. This uses the reference plan's exact training and validation window identities and probe initialization. Use `--variant uniform` to fix the pose decoder's boundaries while keeping Tree features, or `--variant flat` with a matched Flat checkpoint. Flat queries are pooled in adjacent groups before the matched-capacity pose heads. The optional phase report uses recorded states and contacts, and the PDF uses the first fixed validation window.

The D03-A pilot runner takes a completed D02 plan and its exact Square checkpoint, two successful A/A reports with their bank, and a separate frozen pilot bank. Run `python experiments/robomimic_square_pose_feedback.py --help` for the paths. It pairs the five policies on the first 64 pilot starts with and without the registered command perturbation. It records SR, paired trajectory differences 1, 4 and 8 commands later, grasp loss relative to the normal episode, and correction latency.

D03 uses the same 64 physical starts for both conditions and all five policies. The signed pulse changes normalized X on command 36, after 35 completed commands. Offset 0 records the pre-pulse grasp. Offset 1 measures the immediate effect before a new feedback action. Offset 4 probes correction within the original eight-command chunk for Direct and Nested. Offset 8 also includes replanning. Position and orientation differences refer to the end effector. A grasp loss is a release when both branches previously held the nut and the normal branch still holds it. Delayed grasps and sustained differences are recorded separately. The exposure table gives the number of actual perturbations, available pairs and episodes at risk. SR uses all starts. The paired SR interaction subtracts the normal Nested advantage over Direct from its perturbed advantage. Bootstrap draws keep all four observations from each start together.

Run `python experiments/k28_square_feedback_fit.py --plan PLAN --run CHECKPOINT --out FIT --device cpu --shared` for D03-B. Each minibatch includes both forecasts of the same 64 state-action examples. The shared controller only sees nominal demonstration states during training. Without `--shared` the offline script still trains separate models for diagnostic MAE. Only the shared fit is accepted for D03-B rollouts.

After the same strict A/A check as D03-A, repeat the D03-A command with `--shared-feedback FIT/feedback_fit.json` and a new output directory. Direct, Nested and Stale now use identical CPU feedback weights. Only the six arm channels on commands 2 through 8 of a chunk can change. The per-call timer excludes pose extraction, planning and the simulator. Keep A and B reports separate. Check the first plan and the pre-pulse prefix of each pair before interpreting changes in grasp or pose.

K-53 C02 uses `square_selfroll_collect.py` with the exact C01 checkpoint and parity report. Supply a separate frozen pool of 256 Square starts, the C01 bank, and the D03 and other held-out banks to exclude. Set `--fork-step` to the registered number of commands before the intervention. The runner collects 128 starts by default and can extend the same report to 256. It replays the original commands up to the fork, checks the physics, sensors and first plan, and compares KEEP, a zero-edit placebo, and four antithetic edits of one leaf on the executed chunk. The report pins the per-scene prefix, feature and action archives.

The Square PPO pilot components in `square_residual_ppo.py` provide a common actor-critic and clipped loss for Time, Leaf and Hierarchical correction. All three use the same trainable parameter count, the same normalized action and RMS caps, and an unchanged gripper and unexecuted tail.

Use `--open-gate-control` on the T/P audit with a fresh output for the single matched-budget retraining with the mid-to-leaf gate fixed open.

Closed-loop pilots, confirmation and full end-to-end latency remain pending. Keep the existing strict Square A/A gate. The route count of 192 versus 352 reports action-query layers only. Use clean GPU timings and the full model FLOP profile before making a speed claim. The first pose table reports errors at integer state times and over the first eight executed actions, with uncertainty estimated by resampling whole demonstrations. Phase-stratified analysis and a real feedback pilot remain pending. The current offline B probe fits the correction module and measures T/P command differences. The full shared-prefix replay requires an additional simulator runner and the resolved A/A gate.
