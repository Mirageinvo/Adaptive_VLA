#!/usr/bin/env python3
"""Jointly train and evaluate the 8/16/24-layer K-34 Tree or Flat exits on Square/PH and Can/PH."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import signal
import time

import numpy as np
import torch

import k21_model
import k26_model
import k34_model
import k34_train
import k34_split_regularization as split_reg
import square_prefix_pilot as pilot_ops
from square_tree_variants import configure, contract, feature_diagnostics, frozen_geometry, recorded_variant
from robomimic_actions import EXECUTE, action_spec
from robomimic_bar_fitcheck import POSITION_OFFSET
from robomimic_can_bar_eval import evaluation_plan, restore_trainable
from robomimic_can_bar_train import save_trainable
from robomimic_can_replay import lock_output, sha256, write_json
from robomimic_square_latency import observation_bank, time_calls, verify_rollout_calls
from robomimic_square_tree import (
    DATASETS, SINGLE_ARM_MODEL_HASHES, TreePolicy, batch_loss, build_policy, checked_tree_run, matched_windows,
    model_hashes, replay, rollout_bank, window_inputs,
)


DEPTHS = k34_model.EXITS
LEGACY_MODE = "parents_attn24"
PRE_FLAT_SHA256 = "09a76e996331f1a8eba5a66bdab0a10e6b546e938e2031c53cd742e5ecae06ec"
WEIGHTS = "exit_weights.pt"
SHORT_RUNNER_SHA256 = "ae492c61d45f938eeae7466b8cf1a75d2a7d377c7f6a40f5b51e72ed68105811"
LONG_RUNNER_SHA256 = "dcc96b5a5e3e86ea5a6a50fa8510820a8cfe277131b53d293e10f0cb95f289e8"
CONTROL_RUNNER_SHA256 = "52940adbd5856172412dc9088c0906a0e584c667e9590454df2a97768fd70a53"
PRE_TASK_REGISTRY_TREE_SHA256 = "caf22e33176b58a6e2223cf9cdd72e71d9920e987a9f3e88cfd961be6e4c258d"
PRE_TAIL_TREE_SHA256 = "4de0efbf294447e3b5aeeae7852a1571e91b48ea1d8cc3ee1d66e4eafb08fdcd"
PRE_TAIL_EXITS_SHA256 = "a4e800a925e402d3b2153c2bb39237f934ed203448623779f402fe5c173c8385"
SINGLE_ARM_K34_MODEL_SHA256 = "ff909650f3e6ec74eb2fa6f722880e71377676e67afe8aecb2b5415cc69ab24f"
PRE_SPLIT_REG_RUNNER_SHA256 = "fa5049a735d400cb044706f9bf77e94415f9393d1b210d13f316b148982a3da5"


PRE_MECHANISM_EXIT_SHA256 = "25f3aab6180ca0d4cd3a6fbc4b64beee01a43f48b707c80779ec003429daf5ec"
PRE_MECHANISM_TREE_SHA256 = "5856b6e31538e5968ce732b6ccb1ce99c2cb0b65476d5e836f66758ff1194a8b"


class ExitPolicy(TreePolicy):
    def rollout_metadata(self):
        metadata = dict(super().rollout_metadata(), architecture=k34_model.ARCH[self.model.mode],
                        exit_depth=self.model.exit_depth)
        if getattr(self.model, "prefix_pilot", None):
            metadata["prefix_pilot"] = self.model.prefix_pilot
        return metadata

    def counter_problems(self):
        return k34_model.counters_problems(self.model.mode, self.model.counters, self.model.exit_depth,
                                          residual24=getattr(self.model, "prefix_pilot", {}).get("residual24", False)
                                          or getattr(self.model, "prefix_pilot", {}).get("gated24", False))


def source_hashes():
    script = Path(__file__)
    return dict(model_hashes(), **{name: sha256(script.with_name(name)) for name in (
        script.name, "k34_model.py", "k34_train.py", "robomimic_square_tree.py", "k34_split_regularization.py",
    )})


def compatible_sources(recorded):
    current = source_hashes()
    if recorded == current:
        return True
    sources = dict(current)
    previous_pilot_sources = {
        **sources,
        Path(__file__).name: "b14137be7bb58390bc86e8f2a8cec3102d08e112815aa96231bb1279c680f8d3",
        "k34_model.py": "70a19fc4b6a8030c446d9d6f9bbe8bc2a9cbb401303fa53f5b35024373f03a7f",
    }
    if recorded == previous_pilot_sources:
        return True
    sources.update({
        Path(__file__).name: "b4a8f200695bd101c0f5a4e07b9ccaa7feeb906eaa14974c249dd851eaa832fc",
        "k34_model.py": "e2250ac1d36332dbaedd67ad00d2d46177db16c0f2418c9ee2960d5f5a63f944",
    })
    if recorded == sources:
        return True
    if recorded == {**sources, Path(__file__).name: PRE_MECHANISM_EXIT_SHA256,
                    "robomimic_square_tree.py": PRE_MECHANISM_TREE_SHA256}:
        return True
    sources.pop("k34_split_regularization.py")
    if recorded == {**sources, Path(__file__).name: PRE_SPLIT_REG_RUNNER_SHA256,
                    "robomimic_square_tree.py": PRE_MECHANISM_TREE_SHA256}:
        return True
    previous_runners = (SHORT_RUNNER_SHA256, LONG_RUNNER_SHA256, CONTROL_RUNNER_SHA256, PRE_FLAT_SHA256,
                        "60f21bbea7cffee41febc9e0e70d45423cd27b9a809a0646d95854d5cba077b0",
                        "020234dfaeb950aa72283cbef688a19cfa5ffd848601cd796869f824a6cad411")
    previous_pairs = [(old, PRE_TASK_REGISTRY_TREE_SHA256) for old in previous_runners]
    previous_pairs.append((PRE_TAIL_EXITS_SHA256, PRE_TAIL_TREE_SHA256))
    legacy = {**sources, **SINGLE_ARM_MODEL_HASHES, "k34_model.py": SINGLE_ARM_K34_MODEL_SHA256}
    # Accept the complete source sets used by older single-arm checkpoints.
    return any(
        recorded == {**legacy, Path(__file__).name: exits, "robomimic_square_tree.py": tree}
        for exits, tree in previous_pairs
    )


def geometry_weights(model):
    if model.hierarchical and getattr(model, "prefix_pilot", {}).get("prefix50"):
        return tuple(name for name, _ in model.named_parameters()
                     if name.split(".", 1)[0] in pilot_ops.GEOMETRY_HEADS)
    return frozen_geometry(model)


def load_source(args, path):
    snapshot, base, weights = checked_tree_run(path)
    parent_task = json.loads((base / "train.json").read_text(encoding="utf-8")).get("task")
    mode = snapshot["mode"]
    if parent_task not in DATASETS or snapshot.get("task", parent_task) != parent_task or mode not in k34_model.ARCH:
        raise SystemExit("Expected a completed K-26 checkpoint")
    policy, parent = build_policy(args, base, mode, snapshot["seed"], model_builder=k34_model.build,
                                  policy_type=ExitPolicy)
    if snapshot.get("include_tail_windows", False) != parent.get("include_tail_windows", False):
        raise SystemExit("The K-26 source and its BAR parent disagree about training tails")
    configure(policy.model, recorded_variant(snapshot))
    restore_trainable(policy.model, weights, include_frozen=frozen_geometry(policy.model))
    policy.model.attach_exits()
    policy.model.eval()
    return policy, parent, snapshot


def load_trained(args):
    manifest = args.run / "train.json"
    report = json.loads(manifest.read_text(encoding="utf-8"))
    weights = args.run / WEIGHTS
    source = Path(report["source"])
    if (report["status"] != "completed" or not compatible_sources(report["model_sha256"])
            or report["weights_sha256"] != sha256(weights)
            or report["source_train_sha256"] != sha256(source / "train.json")):
        raise SystemExit("K-34 weights, their source or model code changed")
    policy, parent, snapshot = load_source(args, source)
    mode = snapshot["mode"]
    if (report.get("mode", LEGACY_MODE) != mode or report.get("architecture") != k34_model.ARCH[mode]
            or report.get("task", "square") != parent["task"]
            or action_spec(report) != policy.spec
            or report["dataset_sha256"] != parent["dataset_sha256"]
            or report["source_step"] != snapshot["step"]
            or report.get("include_tail_windows", False) != snapshot.get("include_tail_windows", False)):
        raise SystemExit("K-34 architecture, task or source step mismatch")
    if snapshot["weights_sha256"] != report["source_weights_sha256"]:
        raise SystemExit("The K-26 source weights changed")
    variant = recorded_variant(report)
    if variant and parent["task"] != "square":
        raise ValueError("A Square variant cannot be restored on another task")
    if recorded_variant(snapshot) and not variant:
        raise ValueError("A K-34 checkpoint must record the variant of its K-26 source")
    configure(policy.model, variant)
    pilot = report.get("prefix_pilot")
    if pilot and (report["model_sha256"] != source_hashes() or parent["task"] != "square"):
        raise ValueError("Square pilot requires its exact sources and task")
    pilot_ops.configure(policy.model, pilot)
    restore_trainable(policy.model, weights, include_frozen=geometry_weights(policy.model))
    policy.model.eval()
    return policy, parent, report


@torch.no_grad()
def check_initial_outputs(policy, inputs, states, *, verify_source=True):
    model = policy.model
    source_forward = k26_model.build(torch)["K26Parents" if model.mode == LEGACY_MODE else "K26Flat"].forward
    states = k21_model.state11(states)
    with torch.autocast(policy.device.type, dtype=policy.dtype, enabled=policy.device.type == "cuda"):
        source = source_forward(model, inputs, POSITION_OFFSET, states) if verify_source else None
        joint = model.forward_all(inputs, POSITION_OFFSET, states)["exits"]
        for depth in DEPTHS:
            actual = model(inputs, POSITION_OFFSET, states, exit_depth=depth)
            if (k34_model.counters_problems(model.mode, model.counters, depth,
                                                 residual24=any(getattr(model, "prefix_pilot", {}).get(key, False)
                                                                for key in ("residual24", "gated24")))
                    or any(not torch.equal(actual[k], joint[depth][k]) for k in ("arm", "grip_logit"))):
                raise RuntimeError(f"The depth-{depth} exit differs from the joint pass or ran extra layers")
        if source is not None and any(not torch.equal(source[k], joint[24][k]) for k in ("arm", "grip_logit")):
            raise RuntimeError("Attaching exits changed the source plan at depth 24")


@torch.no_grad()
def warmup_fingerprint(policy, windows, ids, *, verify_source=False, depth=24):
    digest = hashlib.sha256()
    for index in ids:
        inputs, states, _ = window_inputs(policy, windows, "valid", index)
        if verify_source:
            check_initial_outputs(policy, inputs, states)
        with torch.autocast(policy.device.type, dtype=policy.dtype, enabled=policy.device.type == "cuda"):
            output = policy.model(inputs, POSITION_OFFSET, k21_model.state11(states), exit_depth=depth)
        for key in ("arm", "grip_logit"):
            digest.update(output[key].detach().float().cpu().numpy().tobytes())
    return digest.hexdigest()


def exit_losses(policy, windows, split, index, *, with_ratios=False, segment_metrics=False):
    inputs, states, target, valid = window_inputs(policy, windows, split, index, include_valid=True)
    with torch.autocast(policy.device.type, dtype=policy.dtype, enabled=policy.device.type == "cuda"):
        out = policy.model.forward_all(inputs, POSITION_OFFSET, k21_model.state11(states))
    weight = getattr(policy.model, "prefix_pilot", {}).get("prefix_weight")
    def base_loss(prediction, target, valid):
        return k21_model.loss_fn(torch, prediction, target, valid)

    if weight is None:
        loss, parts = k34_train.multi_loss(torch, k21_model, out, target, valid)
    else:
        parts = {depth: pilot_ops.weighted_loss(base_loss, out["exits"][depth], target, valid.bool(),
                                               policy.execute, weight) for depth in DEPTHS}
        loss = sum(parts[depth][0] for depth in DEPTHS) / len(DEPTHS)
    if getattr(policy, "diversity", 0):
        from robomimic_square_diversity import diversity
        loss = loss + policy.diversity * diversity(policy.model.router.live, out["leaves"], policy.diversity_mode)
    if not torch.isfinite(loss).all():
        raise FloatingPointError("Nonfinite K-34 exit loss")
    result = loss.mean(), torch.stack([parts[d][0].detach().mean() for d in DEPTHS])
    if segment_metrics:
        segments = []
        for depth in DEPTHS:
            front, back, has_front, has_back = pilot_ops.segment_losses(
                base_loss, out["exits"][depth], target, valid.bool(), policy.execute,
            )
            # Store sums and counts separately so padded tail-only absences cannot bias the mean.
            segments.append(torch.stack([torch.stack((l1[mask].sum(), bce[mask].sum(), mask.sum()))
                                         for (_, l1, bce), mask in ((front, has_front), (back, has_back))]))
        return (*result, torch.stack(segments))
    return (*result, split_reg.ratios(out)) if with_ratios else result


def parameter_groups(model):
    groups = {name: [] for name in ("expert", "lora", "new", "heads")}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("bar.action_expert."):
            group = "expert"
        elif name.startswith("bar.vlm.text_model."):
            group = "lora"  # The Robomimic BAR loader exposes only PEFT adapters here.
        elif name.startswith(("readout8.", "readout16.")):
            group = "heads"
        elif not name.startswith("bar."):
            group = "new"
        else:
            raise RuntimeError(f"Unexpected trainable K-34 backbone parameter {name}")
        groups[group].append(param)
    return groups


def adaptive_targets(policy, windows, batch, config):
    # Run the same training kernels as the gradient pass and release each graph immediately.
    device = [policy.device] if policy.device.type == "cuda" else []
    with torch.random.fork_rng(devices=device):
        observations = []
        for index in batch:
            sample = exit_losses(policy, windows, "train", index, with_ratios=True)[2]
            observations.append(tuple(r.detach() for r in sample))
    levels = tuple(torch.cat(level) for level in zip(*observations, strict=True))
    penalty, active, gradients = split_reg.detached_gradient(levels, config["mode"], config["margin"], config["std_min"])
    return levels, gradients, penalty, active


def calibrate_splits(policy, windows, batches, config):
    model = policy.model
    groups = [tuple(module.parameters()) for module in (model.split1, model.split2)]
    params = tuple(p for group in groups for p in group)
    rows = []
    for batch in batches:
        levels, gradients, penalty, active = adaptive_targets(policy, windows, batch, config)
        total_action = [torch.zeros_like(p) for p in params]
        total_penalty = [torch.zeros_like(p) for p in params]
        for i, index in enumerate(batch):
            action, _, ratios = exit_losses(policy, windows, "train", index, with_ratios=True)
            extra = split_reg.vjp(ratios, (g[i:i+1] for g in gradients))
            ga = torch.autograd.grad(action / len(batch), params, retain_graph=True)
            gp = torch.autograd.grad(extra, params)
            for dest, grad in zip(total_action, ga, strict=True):
                dest.add_(grad)
            for dest, grad in zip(total_penalty, gp, strict=True):
                dest.add_(grad)

        def norms(grads):
            pivot = len(groups[0])
            return [float(torch.linalg.vector_norm(torch.stack([g.float().norm() for g in part])))
                    for part in (grads[:pivot], grads[pivot:])]

        action, extra = norms(total_action), norms(total_penalty)
        norm = math.hypot(*action)
        rows.append(dict(windows=list(map(int, batch)), action_grad=action, penalty_grad=extra,
                         ratio=math.hypot(*extra) / norm if norm > 0 else None,
                         penalty=float(penalty), active=active.tolist(), geometry=split_reg.describe(levels)))
    ratios = [r["ratio"] for r in rows if r["ratio"] is not None]
    median = float(np.median(ratios)) if ratios else 0.
    weighted = config["weight"] * median
    chosen = (config["weight"] if .01 <= weighted <= .10 else
              float(np.clip(.05 / median, 1e-5, 1e-2)) if median > 0 else None)
    return dict(config=config, rows=rows, median_ratio=median, excluded=len(rows) - len(ratios),
                initial_weighted_ratio=weighted, suggested_weight=chosen)


def train_update(policy, windows, batch, optimizer, scaler, params, *, full_only=False, regularizer=None):
    mode = regularizer["mode"] if regularizer else "none"
    adaptive = mode == "adaptive"
    if adaptive:
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(policy.device) if policy.device.type == "cuda" else None
        levels, gradients, penalty, active = adaptive_targets(policy, windows, batch, regularizer)
    for attempt in range(13):
        if adaptive and attempt:
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng, policy.device)
        optimizer.zero_grad(set_to_none=True)
        losses = []
        penalties, actives = [], []
        for i, index in enumerate(batch):
            if full_only:
                loss = batch_loss(policy, windows, "train", index)
                per_depth = loss.detach()[None]
            elif mode == "none":
                loss, per_depth = exit_losses(policy, windows, "train", index)
            else:
                loss, per_depth, ratios = exit_losses(policy, windows, "train", index, with_ratios=True)
                if adaptive:
                    expected = tuple(r[i:i+1] for r in levels)
                    for actual, saved in zip(ratios, expected, strict=True):
                        torch.testing.assert_close(actual.detach(), saved, atol=0, rtol=0)
                    extra = split_reg.vjp(ratios, (g[i:i+1] for g in gradients))
                else:
                    p, a = split_reg.penalty(ratios, mode, regularizer["margin"], regularizer["std_min"])
                    penalties.append(p.detach())
                    actives.append(a.detach())
                    extra = p / len(batch)
            objective = loss / len(batch)
            if mode != "none":
                objective = objective + regularizer["weight"] * extra
            scaler.scale(objective).backward()
            losses.append(per_depth)
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(params, k34_train.CLIP)
        if torch.isfinite(norm):
            scaler.step(optimizer)
            scaler.update()
            values = torch.stack(losses).mean(0).tolist()
            if regularizer is None:
                return values, float(norm)
            if mode == "asymmetry":
                penalty = torch.stack(penalties).mean()
                active = torch.stack(actives).mean(0)
            return values, float(norm), dict(penalty=float(penalty), active=active.tolist(), retries=attempt)
        if not scaler.is_enabled() or attempt == 12:
            raise FloatingPointError("Nonfinite K-34 gradients")
        scaler.update(new_scale=scaler.get_scale() / 2)


def joint_lr(update, base, main_updates):
    if update < k34_train.MAIN_WARM or main_updates == k34_train.MAIN_UPDATES:
        return k34_train.lr_main(update, base)
    progress = (update - k34_train.MAIN_WARM) / max(main_updates - k34_train.MAIN_WARM, 1)
    decay = 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    return base * (k34_train.LR_FLOOR + (1 - k34_train.LR_FLOOR) * decay)


def save_checkpoint(model, out, report, step):
    weights = out / WEIGHTS
    out.mkdir(parents=True, exist_ok=True)
    save_trainable(model, weights, include_frozen=geometry_weights(model))
    snapshot = dict(report, status="completed", step=step, weights=WEIGHTS, weights_sha256=sha256(weights))
    write_json(out / "train.json", snapshot)
    print(f"Saved K-34 weights at step {step} in {out}", flush=True)


def record_control(report, run):
    manifest = run / "train.json"
    joint = json.loads(manifest.read_text(encoding="utf-8"))
    matched = ("architecture", "source_train_sha256", "source_weights_sha256", "dataset_sha256", "execute", "dtype",
               "warm_updates", "main_updates", "seed", "accumulation", "eval_every", "val_windows", "warm_lr",
               "joint_lr", "joint_lr_warm", "joint_lr_floor")
    differences = [key for key in matched if report[key] != joint.get(key)]
    if report.get("include_tail_windows", False) != joint.get("include_tail_windows", False):
        differences.append("include_tail_windows")
    if (joint["status"] != "completed" or joint.get("prefix_pilot") or joint["loss"] != k34_train.LOSS
            or not compatible_sources(joint["model_sha256"]) or differences):
        raise SystemExit(f"{manifest}: expected a matching joint K-34 run. Differing settings {differences}")
    final_step = report["warm_updates"] + report["main_updates"]
    if joint.get("step") != final_step:
        raise SystemExit(f"{manifest}: expected the final joint checkpoint at step {final_step}, found {joint.get('step')}")
    report.update(control_of=str(run.resolve()), joint_train_sha256=sha256(manifest),
                  joint_weights_sha256=joint["weights_sha256"], joint_step=final_step, depths=[24],
                  loss="L24 = k21_model.loss_fn (L1 + 0.1·BCE) during main phase")


def head_hash(model):
    digest = hashlib.sha256()
    for param in model.heads_params():
        digest.update(param.detach().float().cpu().numpy().tobytes())
    return digest.hexdigest()


def train(args, *, stop_requested=None):
    manifest = args.out / "train.json"
    if manifest.exists():
        raise SystemExit(f"{manifest}: use a fresh K-34 output directory")
    torch.manual_seed(args.seed)
    policy, parent, source = load_source(args, args.source)
    split = getattr(args, "split_reg", "none")
    weight = getattr(args, "split_lambda", 0.)
    config = dict(mode=split, weight=weight, margin=getattr(args, "split_margin", .05),
                  std_min=getattr(args, "split_std_min", .02), ramp=getattr(args, "split_ramp", 200))
    if split != "none" and (parent["task"] != "square" or policy.model.mode != LEGACY_MODE or args.control_of):
        raise ValueError("Split regularization requires joint training of the Square tree")
    parent_feature = getattr(args, "parent_feature", None)
    temporal_geometry = getattr(args, "temporal_geometry", None)
    variant = recorded_variant(source)
    if parent_feature is not None or temporal_geometry is not None:
        variant = contract(parent_feature or variant.get("parent_feature", "own"),
                           temporal_geometry or variant.get("temporal_geometry", "learned"))
    if variant and (parent["task"] != "square" or split != "none" or args.control_of):
        raise ValueError("Square mechanisms use the unregularized joint training recipe")
    pilot_options = {
        name: getattr(args, name, default) for name, default in (
            ("prefix50", False), ("prefix_weight", None), ("visual_parent", None),
            ("parent_mix", None), ("learn_parent_mix", False), ("residual24", False), ("gated24", False),
        )
    }
    pilot = {}
    if any(value is not None and value is not False for value in pilot_options.values()):
        if parent["task"] != "square" or split != "none" or args.control_of:
            raise ValueError("Square pilots require ordinary joint training on Square")
        pilot = pilot_ops.spec(**pilot_options)
    windows, counts = matched_windows(parent, args.dataset)
    valid = np.linspace(0, counts["valid"] - 1, min(args.val_windows, counts["valid"]), dtype=int)
    inputs, states, _ = window_inputs(policy, windows, "valid", valid[0])
    check_initial_outputs(policy, inputs, states)
    print("Initial depth 24 matches K-26 exactly; all three exits stop at their selected layers", flush=True)
    audit_count = max(getattr(args, "warm_audit", 0), int(bool(variant)))
    audit_ids = np.linspace(0, counts["valid"] - 1, min(audit_count, counts["valid"]), dtype=int)
    initial_variant = None
    if variant:
        source_fingerprint = warmup_fingerprint(policy, windows, audit_ids)
        configure(policy.model, variant)
        with feature_diagnostics(policy.model) as norms:
            check_initial_outputs(policy, inputs, states, verify_source=False)
        initial_variant = dict(source_l24=source_fingerprint, feature_norms=norms, heads_sha256=head_hash(policy.model))
    if pilot:
        pilot_ops.configure(policy.model, pilot, initialize=True)
        check_initial_outputs(policy, inputs, states, verify_source=False)
    parity_required = audit_count and not (pilot.get("residual24") or pilot.get("gated24"))
    before_warmup = (warmup_fingerprint(policy, windows, audit_ids, verify_source=not (variant or pilot))
                     if parity_required else None)
    del inputs, states

    model = policy.model.train()
    model.bar.vlm.vision_model.eval()
    groups = parameter_groups(model)
    total = args.warm_updates + args.main_updates
    report = dict(status="incomplete", task=parent["task"], mode=model.mode,
                  architecture=k34_model.ARCH[model.mode], source=str(args.source.resolve()),
                  source_train_sha256=sha256(args.source / "train.json"),
                  source_weights_sha256=source["weights_sha256"], source_step=source["step"],
                  model_sha256=source_hashes(), dataset_sha256=parent["dataset_sha256"],
                  action_spec=policy.spec.as_dict(),
                  include_tail_windows=parent.get("include_tail_windows", False),
                  depths=list(DEPTHS), execute=EXECUTE, dtype=str(policy.dtype), loss=k34_train.LOSS,
                  warm_updates=args.warm_updates, main_updates=args.main_updates, seed=args.seed,
                  accumulation=args.accumulate, eval_every=args.eval_every, val_windows=valid.tolist(),
                  warm_lr=k34_train.WARM_LR, joint_lr=k34_train.LR, joint_lr_warm=k34_train.MAIN_WARM,
                  joint_lr_floor=k34_train.LR_FLOOR, checkpoint_steps=sorted(args.checkpoint_steps),
                  checkpoints=[], evaluations=[])
    if initial_variant is not None:
        report.update(variant, initial_variant=dict(initial_variant, target_l24=before_warmup),
                      trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                      frozen_geometry=list(frozen_geometry(model)))
    control_of = getattr(args, "control_of", None)
    if control_of is not None:
        record_control(report, control_of)
    if pilot:
        report.update(prefix_pilot=pilot, frozen_geometry=list(geometry_weights(model)),
                      effective_loss=dict(base=k34_train.LOSS, prefix_weight=pilot.get("prefix_weight"),
                                          separate_component_masks=True))
    if before_warmup is not None:
        report["warmup_parity"] = {"windows": audit_ids.tolist(), "before": before_warmup}
    rng = np.random.default_rng(args.seed)
    batches = np.stack([rng.integers(counts["train"], size=args.accumulate) for _ in range(total)])
    report["batch_schedule_sha256"] = hashlib.sha256(batches.astype("<i8").tobytes()).hexdigest()
    report["split_regularization"] = dict(config, normalization="parent_fraction_equal_level_v1")
    write_json(manifest, report)
    scaler = torch.amp.GradScaler("cuda", init_scale=256, enabled=policy.dtype == torch.float16)
    cost = None
    if getattr(args, "record_cost", False):
        from tree_training_cost import TrainingCost
        cost = TrainingCost(args.out, policy.device, policy.dtype)
    optimizer = None
    for step in range(1, total + 1):
        warm = step <= args.warm_updates
        full_only = control_of is not None and not warm
        if step in (1, args.warm_updates + 1):
            phase = "warmup" if warm else "main"
            k34_train.set_phase(groups, phase)
            opt_groups = {**groups, "heads": []} if full_only else groups
            model.zero_grad(set_to_none=True)
            optimizer = k34_train.make_opt(torch, opt_groups, phase)
            params = [p for group in optimizer.param_groups for p in group["params"]]
            print(f"{phase}: {sum(p.numel() for p in params):,} trainable parameters", flush=True)
        if not warm:
            for group in optimizer.param_groups:
                group["lr"] = joint_lr(step - args.warm_updates - 1, group["base"], args.main_updates)
        calibration = getattr(args, "split_calibrate", 0)
        if calibration and step == args.warm_updates + 1:
            result = calibrate_splits(policy, windows, batches[step-1:step-1+calibration], config)
            write_json(args.out / "calibration.json", result)
            return
        batch = batches[step-1]
        coefficient = weight * min((step - args.warm_updates) / config["ramp"], 1.) if not warm else 0.
        if cost:
            cost.begin(phase, step)
        started = time.perf_counter()
        if coefficient:
            loss, norm, diagnostics = train_update(policy, windows, batch, optimizer, scaler, params,
                                                  regularizer=dict(config, weight=coefficient))
        else:
            loss, norm = train_update(policy, windows, batch, optimizer, scaler, params, full_only=full_only)
            diagnostics = dict(penalty=0., active=None, retries=None)
        if cost:
            cost.finish(step)
        if split != "none" or getattr(args, "split_log", False):
            with (args.out / "split_stats.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(dict(diagnostics, step=step, phase=phase, coefficient=coefficient, action=loss,
                                          weighted_penalty=coefficient*diagnostics["penalty"], gradient_norm=norm,
                                          seconds=time.perf_counter()-started)) + "\n")
        if before_warmup is not None and step == args.warm_updates:
            model.eval()
            after_warmup = warmup_fingerprint(policy, windows, audit_ids, verify_source=not (variant or pilot))
            report["warmup_parity"]["after"] = after_warmup
            report["warmup_parity"]["head_weights_sha256"] = head_hash(model)
            write_json(manifest, report)
            if after_warmup != before_warmup:
                raise RuntimeError("Frozen depth-24 output changed during warmup")
            model.train()
            model.bar.vlm.vision_model.eval()
        if step <= 4 or step % 20 == 0 or step == total:
            depths = (24,) if full_only else DEPTHS
            losses_text = ", ".join(f"L{depth}={value:.5f}" for depth, value in zip(depths, loss, strict=True))
            print(f"train {step}/{total}: {losses_text}, grad={norm:.4f}", flush=True)
        checkpoint_due = step - args.warm_updates in args.checkpoint_steps
        halted = stop_requested is not None and stop_requested()
        if cost and (step % 500 == 0 or step == total or halted):
            cost.save()
        if not halted and (step % args.eval_every == 0 or step in (args.warm_updates, total) or checkpoint_due):
            model.eval()
            metrics = getattr(args, "segment_metrics", False)
            with torch.no_grad():
                observations = [exit_losses(policy, windows, "valid", i, segment_metrics=metrics) for i in valid]
                losses = torch.stack([observation[1] for observation in observations]).mean(0).tolist()
            row = dict(step=step, phase=phase, valid_loss=dict(zip(DEPTHS, losses)))
            if metrics:
                segments = torch.stack([observation[2] for observation in observations]).sum(0).tolist()
                row["valid_segments"] = {
                    depth: {
                        name: dict(n=int(n), l1=l1 / n if n else None, grip_bce=bce / n if n else None)
                        for name, (l1, bce, n) in zip(("prefix", "tail"), segment, strict=True)
                    } for depth, segment in zip(DEPTHS, segments, strict=True)
                }
            report["evaluations"].append(row)
            write_json(manifest, report)
            print(f"valid {step}: {row['valid_loss']}", flush=True)
            model.train()
            model.bar.vlm.vision_model.eval()
        if checkpoint_due or halted:
            folder = Path("checkpoints") / f"step_{step:06d}"
            if halted and warm:
                k34_train.set_phase(groups, "main")  # Include the frozen source weights in the saved artifact.
            save_checkpoint(model, args.out / folder, report, step)
            report["checkpoints"].append(dict(step=step, main_step=max(0, step - args.warm_updates), path=str(folder)))
            if halted:
                report.update(status="interrupted", step=step, last_checkpoint=str(folder))
            write_json(manifest, report)
            if halted:
                raise SystemExit(143)

    if variant:
        report["applied_batch_schedule_sha256"] = report["batch_schedule_sha256"]
    if getattr(args, "smoke_parity", False):
        model.eval()
        ids = valid[:2]
        for index in ids:
            inputs, states, _ = window_inputs(policy, windows, "valid", index)
            check_initial_outputs(policy, inputs, states, verify_source=False)
        report["smoke_parity"] = dict(windows=ids.tolist(),
                                      exit_sha256={str(depth): warmup_fingerprint(policy, windows, ids, depth=depth)
                                                   for depth in DEPTHS})
    save_checkpoint(model, args.out, report, total)


def paired_outcomes(a, b):
    a_rows, b_rows = a["episodes"], b["episodes"]
    keys = ("seed", "state_sha256")
    if [tuple(row[k] for k in keys) for row in a_rows] != [tuple(row[k] for k in keys) for row in b_rows]:
        raise RuntimeError("K-34 exits used different physical starts")
    diff = [int(x["success"]) - int(y["success"]) for x, y in zip(a_rows, b_rows)]
    return dict(wins=diff.count(1), losses=diff.count(-1), delta_sr=sum(diff) / len(diff))


def extend_prefix(path, prefix, policy, snapshot, bank, *, reuse_full=False):
    """Seed a fresh result with completed, byte-compatible protocol rows."""
    if path.exists():
        return  # replay checks the full plan on resume
    old = json.loads(prefix.read_text())
    starts, horizon, versions, ref = bank
    rows = old["episodes"]
    n = len(rows)
    expected = evaluation_plan(starts, horizon, policy.device, torch.cuda.get_device_name(policy.device),
                               snapshot["weights_sha256"], snapshot["manifest"], None, versions)
    expected.update(policy.rollout_metadata(), execute=policy.execute, temporal_ensemble=False,
                    reference_weights_sha256=ref["plan"]["checkpoint_sha256"],
                    reference_report_sha256=ref["report_sha256"])
    valid_length = n == len(starts) if reuse_full else 0 < n < len(starts)
    if (old["status"] != "completed" or not valid_length
            or old["plan"] != dict(expected, seeds=expected["seeds"][:n])
            or any((e["seed"],e["state_sha256"]) != (r["seed"],r["state_sha256"])
                   for e,r in zip(rows, starts))):
        raise ValueError(f"{prefix}: changed policy, environment, reference or starts")
    write_json(path, dict(status="incomplete", plan=expected, episodes=rows, prefix_sha256=sha256(prefix)))


def evaluate(args):
    policy, parent, report = load_trained(args)
    source = Path(report["source"])
    reference = args.reference or source / "replay_dev32.json"
    bank = rollout_bank(parent, reference, None, args.count)
    reference_plan = bank[3]["plan"]
    if (reference_plan["checkpoint_sha256"] != report["source_weights_sha256"]
            or reference_plan["train_sha256"] != report["source_train_sha256"]):
        raise SystemExit("Use a rollout report of the exact K-26 source")
    snapshot = dict(report, manifest=args.run / "train.json")
    results, summaries = {}, {}
    depths = report.get("depths", DEPTHS)
    if getattr(args, "depths", None):
        if not set(args.depths).issubset(depths) or 24 not in args.depths:
            raise SystemExit("Requested depths must include 24 and exist in the checkpoint")
        depths = sorted(set(args.depths))
    for depth in depths:
        policy.model.exit_depth = depth
        path = args.out / f"depth_{depth:02d}.json"
        if getattr(args, "prefix", None):
            extend_prefix(path, args.prefix / path.name, policy, snapshot, bank)
        if getattr(args, "reuse", None) and (args.reuse / path.name).is_file():
            extend_prefix(path, args.reuse / path.name, policy, snapshot, bank, reuse_full=True)
    for depth in depths:
        policy.model.exit_depth = depth
        path = args.out / f"depth_{depth:02d}.json"
        summaries[depth] = replay(policy, parent, snapshot, bank, path)
        results[depth] = json.loads(path.read_text(encoding="utf-8"))
    write_json(args.out / "summary.json", dict(status="completed", weights_sha256=report["weights_sha256"],
               reference_sha256=bank[3]["report_sha256"], depths=summaries,
               versus_depth24={d: paired_outcomes(results[d], results[24]) for d in depths if d != 24}))


@torch.no_grad()
def latency(args):
    if args.out.exists():
        raise SystemExit(f"{args.out}: use a fresh timing report")
    policy, parent, report = load_trained(args)
    bank = observation_bank(args.dataset or DATASETS[parent["task"]], parent)
    selected = [bank[i] for i in np.linspace(0, len(bank) - 1, args.frames, dtype=int)]
    depths = tuple(report.get("depths", DEPTHS))
    samples = {d: [] for d in depths}
    for depth in depths:
        policy.model.exit_depth = depth
        verify_rollout_calls(policy, selected[0][2])
        for i in range(args.warmup):
            time_calls(policy, selected[i % len(selected)][2][:1])
    for repeat in range(args.rounds):
        offset = repeat % len(depths)
        for depth in depths[offset:] + depths[:offset]:
            policy.model.exit_depth = depth
            for demo, step, frames in selected:
                samples[depth].append(dict(round=repeat, demo=demo, start=step,
                                           plan_ms=time_calls(policy, frames[:1])))
    timing = {depth: dict(zip(("p50", "p95"), np.percentile(
        [r["plan_ms"] for r in rows], (50, 95),
    ).tolist())) for depth, rows in samples.items()}
    properties = torch.cuda.get_device_properties(args.device)
    write_json(args.out, dict(status="completed", weights_sha256=report["weights_sha256"], batch_size=1,
               dtype=str(policy.dtype), backend=parent["backend"], gpu=properties.name,
               gpu_uuid=str(getattr(properties, "uuid", "")), device=args.device, execute=EXECUTE,
               dataset_sha256=parent["dataset_sha256"], samples=samples, latency_ms=timing))
    print(timing, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--source", required=True, type=Path)
    fit.add_argument("--seed", type=int, default=101)
    fit.add_argument("--warm-updates", type=int, default=k34_train.WARM_UPDATES)
    fit.add_argument("--main-updates", type=int, default=k34_train.MAIN_UPDATES)
    fit.add_argument("--accumulate", type=int, default=4)
    fit.add_argument("--val-windows", type=int, default=32)
    fit.add_argument("--eval-every", type=int, default=500)
    fit.add_argument("--checkpoint-steps", type=int, nargs="+", default=[],
                     help="Joint update numbers at which to save additional checkpoints")
    fit.add_argument("--control-of", type=Path, help="Match this completed joint run and train only L24 after warmup")
    fit.add_argument("--parent-feature", choices=("own", "level_mean"))
    fit.add_argument("--temporal-geometry", choices=("learned", "uniform"))
    fit.add_argument("--prefix50", action="store_true")
    fit.add_argument("--prefix-weight", type=float)
    fit.add_argument("--visual-parent", type=float)
    fit.add_argument("--parent-mix", type=float, nargs=2, metavar=("L8_L16", "L16_L24"))
    fit.add_argument("--learn-parent-mix", action="store_true")
    fit.add_argument("--residual24", action="store_true")
    fit.add_argument("--gated24", action="store_true")
    fit.add_argument("--warm-audit", type=int, default=0, help="Verify fixed validation plans before and after warmup")
    fit.add_argument("--split-reg", choices=("none", "asymmetry", "adaptive"), default="none")
    fit.add_argument("--split-lambda", type=float, default=0.)
    fit.add_argument("--split-margin", type=float, default=.05)
    fit.add_argument("--split-std-min", type=float, default=.02)
    fit.add_argument("--split-ramp", type=int, default=200)
    fit.add_argument("--split-calibrate", type=int, default=0)
    fit.add_argument("--split-log", action="store_true")
    fit.add_argument("--record-cost", action="store_true")
    fit.add_argument("--segment-metrics", action="store_true")
    fit.add_argument("--smoke-parity", action="store_true")
    verify = commands.add_parser("verify-smoke")
    rollout = commands.add_parser("evaluate")
    prior = rollout.add_mutually_exclusive_group()
    prior.add_argument("--prefix", type=Path, help="Completed shorter evaluation on the same reference")
    prior.add_argument("--reuse", type=Path, help="Completed full reports for any already evaluated depths")
    rollout.add_argument("--depths", type=int, choices=DEPTHS, nargs="+")
    rollout.add_argument("--reference", type=Path)
    rollout.add_argument("--count", type=int, default=32)
    bench = commands.add_parser("latency")
    bench.add_argument("--rounds", type=int, default=3)
    bench.add_argument("--warmup", type=int, default=8)
    bench.add_argument("--frames", type=int, default=80)
    for sub in (rollout, bench, verify):
        sub.add_argument("--run", required=True, type=Path)
    for sub in (fit, bench, verify):
        sub.add_argument("--dataset", type=Path)
    for sub in (fit, rollout, bench, verify):
        sub.add_argument("--device", default="cuda:0")
        sub.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.profile = "v100"
    if not args.device.startswith("cuda:"):
        parser.error("Expected an explicit CUDA device")
    if args.command == "train":
        if (not all(math.isfinite(x) for x in (args.split_lambda, args.split_margin, args.split_std_min))
                or args.split_lambda < 0 or min(args.split_margin, args.split_std_min, args.split_ramp) <= 0
                or args.split_reg == "none" and (args.split_lambda or args.split_calibrate)
                or args.split_reg == "adaptive" and args.accumulate < 2
                or args.split_calibrate and not 0 < args.split_calibrate <= args.main_updates):
            parser.error("Invalid split regularization settings")
        if args.warm_updates < 0 or args.warm_audit < 0 or min(args.main_updates, args.accumulate, args.val_windows, args.eval_every) < 1:
            parser.error("Invalid Square K-34 training settings")
        if len(set(args.checkpoint_steps)) != len(args.checkpoint_steps) or any(
            not 1 <= step < args.main_updates for step in args.checkpoint_steps
        ):
            parser.error("Use distinct checkpoint steps strictly inside the joint training budget")
        stopped = False

        def request_stop(_signal_number, _frame):
            nonlocal stopped
            stopped = True

        signal.signal(signal.SIGTERM, request_stop)
        signal.signal(signal.SIGINT, request_stop)
        with lock_output(args.out / "train.json"):
            train(args, stop_requested=lambda: stopped)
    elif args.command == "verify-smoke":
        policy, parent, report = load_trained(args)
        windows, _ = matched_windows(parent, args.dataset)
        expected = report["smoke_parity"]
        for index in expected["windows"]:
            inputs, states, _ = window_inputs(policy, windows, "valid", index)
            check_initial_outputs(policy, inputs, states, verify_source=False)
        actual = {str(depth): warmup_fingerprint(policy, windows, expected["windows"], depth=depth)
                  for depth in DEPTHS}
        if actual != expected["exit_sha256"]:
            raise RuntimeError("K-34 motion or gripper changed after checkpoint reload")
        write_json(args.out, dict(status="completed", exit_sha256=actual,
                                  weights_sha256=report["weights_sha256"]))
    elif args.command == "evaluate":
        previous = args.prefix or args.reuse
        if previous and previous.resolve() == args.out.resolve():
            parser.error("Keep the original prefix intact")
        if args.count < 1:
            parser.error("Expected at least one paired start")
        with lock_output(args.out / "summary.json"):
            evaluate(args)
    else:
        if not 1 <= args.frames <= 80 or min(args.rounds, args.warmup) < 1:
            parser.error("Expected 1 to 80 timing inputs and positive rounds and warmup")
        with lock_output(args.out):
            latency(args)


if __name__ == "__main__":
    main()
