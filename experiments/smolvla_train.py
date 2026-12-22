"""SmolVLA paired adaptation. Only trainable tensors and optimizer state are saved."""
import argparse
import hashlib
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from smolvla_eval import check_execution, environment
from smolvla_policy import IMAGES, Policy, load
from smolvla_prepare import H, ROOT, digest, immutable, read, sha, sources, write
from smolvla_tree import DEPTHS, Temporal


# Training math is identical on 6feee5a and ef40ae0. The latter adds the stop guard.
COMPATIBLE_TRAINING_CODE = (
    "fb40c7ecf179b2d61416d9591bb3d94fcc7a8a1480591c5ab78c2c0f374ee0ac",
    "21d8b61113f0a7194ea1497cb44259c3a80001d84583468761099e05f43bb72e",
)
COMPATIBLE_TRAINER_SOURCE = "60a0702b3c27776134313029835b17e406c34aef366f5ac3174cd00513a683c3"


def resume_environment(previous, current):
    if {**previous, "commit": None} == {**current, "commit": None}:
        return True
    if digest(previous.get("code")) not in COMPATIBLE_TRAINING_CODE:
        return False
    source = Path(__file__).read_text().replace(f'"{COMPATIBLE_TRAINER_SOURCE}"', '""', 1)
    if digest(source) != COMPATIBLE_TRAINER_SOURCE:
        return False
    ignored = {"smolvla_train.py", "smolvla_latency.py", "smolvla_analyze.py", "smolvla_confirm.py"}
    def contract(env):
        return {**env, "commit": None, "code": {name: value for name, value in env["code"].items() if name not in ignored}}
    return contract(previous) == contract(current)


def schedule(split, steps, seed):
    rng = np.random.default_rng(seed)
    indexes = [np.concatenate([np.arange(e["start"], e["start"] + e["length"]) for e in g["train"]])
               for g in split["groups"]]
    return [[int(rng.choice(indexes[t])) for t in rng.integers(10, size=8)] for _ in range(steps)]


def window(actions, index, end):
    if not 0 <= index < end <= len(actions):
        raise ValueError("Window outside episode")
    ids = torch.arange(H) + index
    return actions[ids.clamp(max=end-1)], ids < end


class Windows:
    def __init__(self, root, split):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        import pyarrow.parquet as pq
        self.data = LeRobotDataset("lerobot/libero", root=root, video_backend="pyav")
        chunks = [pq.read_table(f, columns=["action"]).column("action").to_pylist()
                  for f in sorted((root / "data").rglob("*.parquet"))]
        self.actions = torch.tensor([v for c in chunks for v in c], dtype=torch.float32)
        self.ends = {}
        for g in split["groups"]:
            for ep in g["train"] + g["valid"]:
                lo, hi = ep["start"], ep["start"] + ep["length"]
                self.ends.update(dict.fromkeys(range(lo, hi), hi))
                for i in {lo, min(lo+1,hi-1), max(lo, hi-H), max(lo,hi-2), hi-1}:
                    row = self.data.hf_dataset[i]
                    if int(row["episode_index"]) != ep["episode"] or int(row["frame_index"]) != i-lo:
                        raise ValueError(f"Misaligned window at {i}")
                    torch.testing.assert_close(row["action"], self.actions[i])

    def batch(self, indices, pre, device):
        frames = [self.data[i] for i in indices]
        inputs = {k: torch.stack([r[k] for r in frames]) for k in (*IMAGES, "observation.state")}
        inputs["task"] = [r["task"] for r in frames]
        target, valid = zip(*(window(self.actions, i, self.ends[i]) for i in indices))
        raw = torch.stack(target)
        batch = pre(dict(inputs, action=raw))
        return batch, raw.to(device), torch.stack(valid).to(device)


def masked(x, valid):
    return ((x * valid).sum(-1) / valid.sum(-1).clamp_min(1)).mean()


def objective(pred, target, valid):
    err = pred[..., :6].float() - target[..., :6]
    grip = target[..., 6]
    grip_mask = valid & (grip != 0)
    bce = F.binary_cross_entropy_with_logits(pred[..., 6].float(), (grip > 0).float(), reduction="none")
    return masked(err.abs().mean(-1), valid) + .1 * masked(bce, grip_mask)


def fm_loss(native, batch, valid):
    from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
    err = native.model(*native.prepare_images(batch), batch[OBS_LANGUAGE_TOKENS],
                       batch[OBS_LANGUAGE_ATTENTION_MASK], native.prepare_state(batch),
                       native.prepare_action(batch))
    return masked(err.mean(-1), valid)


def groups(model, fm, training_objective="joint"):
    new, expert = {}, {}
    for name, p in model.named_parameters():
        if training_objective == "root_only":
            layer = name.partition(".lm_expert.layers.")[2].partition(".")[0]
            active = (name == "query" or name.startswith(("duration.", "heads.6."))
                      or ".lm_expert.norm." in name or bool(layer) and int(layer) < 6)
            if not active:
                p.requires_grad_(False)
                continue
        if ".vlm_with_expert.lm_expert." in name:
            expert[name] = p
        elif (fm and name.startswith("model.action_")) or (not fm and not name.startswith("native.")):
            new[name] = p
        else:
            p.requires_grad_(False)
    if not new or not expert:
        raise ValueError("Expected action and expert parameters")
    return new, expert


def optimizer(new, expert, warm):
    params = [dict(params=list(new.values()), peak=3e-4 if warm else 1e-4)]
    for p in expert.values():
        p.requires_grad_(not warm)
    if not warm:
        params.append(dict(params=list(expert.values()), peak=2e-5))
    return torch.optim.AdamW(params, betas=(.9, .95), weight_decay=.01)


def copy_weights(params, state):
    if params.keys() != state.keys():
        raise ValueError("Unexpected adaptation tensor names")
    with torch.no_grad():
        for key, p in params.items():
            if p.shape != state[key].shape:
                raise ValueError(key)
            p.copy_(state[key])


def checkpoint(path, prepared):
    sidecar = read(path.with_suffix(".json"))
    if sidecar["sha256"] != sha(path):
        raise ValueError("Invalid checkpoint hash")
    state = torch.load(path, map_location="cpu", weights_only=True)
    plan = state["plan"]
    if plan["sources"] != sha(prepared / "sources.json") or plan["split"] != sha(prepared / "split.json"):
        raise ValueError("Different adaptation data or model")
    if digest(plan) != sidecar["plan"] or state["step"] != sidecar["step"]:
        raise ValueError("Mismatched checkpoint metadata")
    return state


def direct_model(native, mode):
    if mode == "flat4_joint":
        from smolvla_flat4 import Flat4Joint
        return Flat4Joint(native)
    return Temporal(native, mode)


def architecture_contract(mode, plan=None):
    current = None
    if mode == "flat4_joint":
        from smolvla_flat4 import geometry_contract
        current = geometry_contract()
    if plan is not None and plan.get("temporal_geometry") != current:
        raise ValueError("Adaptation temporal geometry or its implementation changed")
    return {} if current is None else {"temporal_geometry": current}


def adaptation_signature(state):
    plan = state["plan"]
    info = {k:plan[k] for k in ("seed", "steps", "warm", "micro", "overfit", "schedule", "precision", "split", "sources")}
    info["shared_init"] = digest({k:v for k,v in plan["initial_sha"].items()
                                  if k.startswith("heads.") or k in plan["expert"]})
    info["expert_init"] = digest({k.removeprefix("native."): plan["initial_sha"][k] for k in plan["expert"]})
    info.update(recipe=plan["recipe"], step=state["step"], applied=state["applied"], **architecture_contract(plan["mode"], plan))
    if "continuation" in plan:
        info["continuation"] = plan["continuation"]
    fm = plan["mode"] == "fm"
    objective = plan.get("training_objective", "joint")
    enabled_depths = [16] if fm else [6] if objective == "root_only" else list(DEPTHS)
    if (objective not in ("joint", "root_only") or objective == "root_only" and plan["mode"] != "tree"
            or plan.get("enabled_depths", enabled_depths) != enabled_depths):
        raise ValueError("Invalid trained objective or exit depths")
    if "training_objective" in plan:
        info.update(training_objective=objective, enabled_depths=enabled_depths)
    return info, enabled_depths


def restore(native, path, prepared):
    state = checkpoint(path, prepared)
    plan = state["plan"]
    native.adaptation, enabled_depths = adaptation_signature(state)
    fm = plan["mode"] == "fm"
    model = native if fm else direct_model(native, plan["mode"]).to(next(native.parameters()).device)
    objective = plan.get("training_objective", "joint")
    if not fm:
        model.enabled_depths = enabled_depths
    a, b = groups(model, fm, objective)
    copy_weights({**a, **b}, state["weights"])
    model.eval()
    return None if fm else model


def atomic_torch(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def validation(model, fm, windows, ids, pre, device, micro, training_objective="joint"):
    metrics = {}
    totals = {}
    with torch.random.fork_rng(devices=[torch.device(device).index] if torch.device(device).type == "cuda" else []):
        torch.manual_seed(101)
        for start in range(0, len(ids), micro):
            batch, target, valid = windows.batch(ids[start:start+micro], pre, device)
            if fm:
                metrics.setdefault("flow", []).append(float(fm_loss(model, batch, valid)))
                continue
            outputs = {6: model(batch, exit_depth=6)} if training_objective == "root_only" else model.forward_all(batch)
            for d, y in outputs.items():
                err = y[..., :6].float() - target[..., :6]
                sign = target[..., 6]
                switch = torch.zeros_like(valid)
                switch[:, 1:] = sign[:, 1:] * sign[:, :-1] < 0
                values = dict(loss=objective(y, target, valid),
                              xyz=masked(err[..., :3].abs().mean(-1), valid),
                              rotation=masked(err[..., 3:].abs().mean(-1), valid),
                              grip_error=masked(((y[..., 6] > 0) != (sign > 0)).float(), valid & (sign != 0)))
                for key, value in values.items():
                    metrics.setdefault(f"{d}/{key}", []).append(float(value))
                for name, squared, mask in (
                    ("rmse10", True, valid[:, :10]),
                    ("rmse50", True, valid),
                    ("switch_error", False, switch & valid),
                ):
                    selected = err[:, :mask.shape[1]][mask].double()
                    total = totals.setdefault(f"{d}/{name}", [0., 0])
                    total[0] += float((selected.square() if squared else selected.abs()).sum())
                    total[1] += selected.numel()
    result = {k:float(np.mean(v)) for k,v in metrics.items()}
    for key, (total, count) in totals.items():
        if key.endswith("/switch_error"):
            result[key] = total / count if count else None
            result[key.replace("switch_error", "switch_count")] = count // 6
        elif count:
            result[key] = math.sqrt(total / count)
        else:
            raise ValueError("Empty validation horizon")
    return result


def continuation(path, prepared, plan, batches):
    state = checkpoint(path, prepared)
    old = state["plan"]
    keys = ("mode", "seed", "micro", "split", "sources", "precision", "new", "expert",
            "frozen", "recipe", "initial_sha")
    if (state["step"] != old["steps"] or old["steps"] != 4000 or old["overfit"]
            or old.get("training_objective", "joint") != plan.get("training_objective", "joint")
            or old.get("enabled_depths", plan.get("enabled_depths")) != plan.get("enabled_depths")
            or old.get("temporal_geometry") != plan.get("temporal_geometry")
            or any(old[k] != plan[k] for k in keys)):
        raise ValueError("Continuation requires matching completed 4k weights")
    completed = batches[:4000]
    if read(path.parent / "batches.json") != completed or digest(completed) != old["schedule"] or old["schedule"] != state["applied"]:
        raise ValueError("The 4k sampling prefix changed")
    return state["weights"], dict(weights=sha(path), plan=digest(old), step=4000, batches=old["schedule"])


def learning_rate(step, budget, warmup):
    if step <= warmup:
        return step / warmup
    return .55 + .45 * math.cos(math.pi * (step - warmup) / (budget - warmup))


def verify_warm_start(native, model, pre, post, fm, args):
    from smolvla_latency import frames

    row = read(args.prepared / "bank.json")["dev"][0]
    _, raw, _ = frames(args.frames, 0, row)
    expected = {16} if fm else {6} if args.training_objective == "root_only" else set(DEPTHS)
    audit = {}
    source_hash = sha(args.continue_from)
    current_env = environment(args.device)
    known_policy = None
    for path in args.verify_start:
        report = read(path)
        sig = report["plan"]["policy"]
        depth = sig["depth"]
        if (report["status"] != "completed" or sig["weights"] != source_hash
                or sig["architecture"] != args.mode or depth not in expected or depth in audit
                or sig["steps"] != (10 if fm else None)
                or any(report["episodes"][0][key] != value for key, value in row.items())):
            raise ValueError(f"Wrong 4k parity reference: {path}")
        policy = Policy(native, pre, post, None if fm else model, depth)
        audit[depth] = check_execution(policy, raw[0], row)
        original_env = report["plan"]["environment"]
        original_hash = report["episodes"][0]["plan_hashes"][0]
        audit[depth]["original_plan_sha256"] = original_hash
        if any(current_env[k] != original_env[k] for k in ("gpu", "packages", "cuda", "precision", "tf32")):
            if known_policy is None:
                baseline, before, after = load(args.root, args.device)
                loaded = restore(baseline, args.continue_from, args.prepared)
                if (loaded is None) != fm:
                    raise ValueError("Wrong continuation architecture")
                known_policy = baseline, before, after, None if fm else loaded
            original_hash = check_execution(Policy(*known_policy, depth), raw[0], row)["plan_sha256"]
        audit[depth]["reference_plan_sha256"] = original_hash
        if audit[depth]["plan_sha256"] != original_hash:
            raise ValueError(f"Initial continuation plan differs from 4k rollout: {path}")
    if set(audit) != expected:
        raise ValueError("Provide the original reports of all enabled exits")
    immutable(args.out / "warm_start_parity.json", {str(d): v for d, v in audit.items()})


def train(a):
    torch.cuda.set_device(a.device)
    torch.manual_seed(a.seed)
    fm = a.mode == "fm"
    split = read(a.prepared / "split.json")
    if sources(a.root) != read(a.prepared / "sources.json"):
        raise ValueError("Source fingerprint changed")
    windows = Windows(a.root / "dataset", split)
    native, pre, post = load(a.root, a.device)
    torch.manual_seed(a.seed)
    model = native if fm else direct_model(native, a.mode).to(a.device)
    model.eval()  # disable stochastic layers in the shared backbone
    objective_mode = getattr(a, "training_objective", "joint")
    new, expert = groups(model, fm, objective_mode)
    params = {**new, **expert}
    schedule_rows = schedule(split, a.steps, a.seed)
    if a.overfit:
        schedule_rows = [schedule_rows[0]] * a.steps
    plan = dict(mode=a.mode, seed=a.seed, steps=a.steps, warm=a.warm, micro=a.micro, overfit=a.overfit,
                split=sha(a.prepared/"split.json"), sources=sha(a.prepared/"sources.json"),
                environment=environment(a.device), schedule=digest(schedule_rows), precision=a.precision,
                trainable=sum(p.numel() for p in params.values()), new=list(new), expert=list(expert),
                frozen=[k for k,_ in model.named_parameters() if k not in params],
                initial_sha={k:hashlib.sha256(p.detach().cpu().numpy().tobytes()).hexdigest() for k,p in params.items()})
    if objective_mode == "root_only":
        plan.update(training_objective=objective_mode, enabled_depths=[6])
    elif a.mode == "flat4_joint":
        plan.update(training_objective=objective_mode, enabled_depths=list(DEPTHS))
    plan.update(architecture_contract(a.mode))
    plan.update(recipe=dict(betas=[.9,.95], decay=.01, clip=1., warm_lr=.0003, expert_lr=.00002,
                            new_lr=.0001, lr_warm=200, floor=.1, batch=8))
    origin = 0
    if a.continue_from:
        initial, plan["continuation"] = continuation(a.continue_from, a.prepared, plan, schedule_rows)
        origin = plan["continuation"]["step"]
        copy_weights(params, initial)
        del initial
        verify_warm_start(native, model, pre, post, fm, a)
    immutable(a.out/"batches.json", schedule_rows)
    plan_path = a.out / "plan.json"
    current_commit = plan["environment"]["commit"]
    if plan_path.exists():
        previous = read(plan_path)
        if resume_environment(previous["environment"], plan["environment"]):
            plan["environment"] = previous["environment"]
    immutable(plan_path, plan)
    scaler = torch.amp.GradScaler("cuda", enabled=a.precision == "fp16")
    start, history, skipped = origin, [], 0
    resume = a.out/"resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["plan"] != plan or state["applied"] != digest(schedule_rows[:state["step"]]):
            raise ValueError("Resume plan changed")
        start, history, skipped = state["step"], state["history"], state["skipped"]
        if start >= (a.stop_at or a.steps):
            print(f"Already reached step {start}", flush=True)
            return
        copy_weights(params, state["weights"])
        opt = optimizer(new, expert, start <= a.warm)
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"], device=a.device)
        del state
    cost = None
    if getattr(a, "record_cost", False):
        from tree_training_cost import TrainingCost
        cost = TrainingCost(a.out, a.device, a.precision)
    t0 = perf_counter()
    for step in range(start+1, a.steps+1):
        warm = step <= a.warm
        if step in (origin + 1, a.warm + 1):
            opt = optimizer(new, expert, warm)
        phase_start = max(a.warm, origin)
        ratio = 1. if warm else learning_rate(step - phase_start, a.steps - phase_start, 200)
        for group in opt.param_groups:
            group["lr"] = group["peak"] * ratio
        ids = schedule_rows[step-1]
        if cost:
            cost.begin("warmup" if warm else "main", step)
        for attempt in range(9):
            opt.zero_grad(set_to_none=True)
            total = 0.
            for i in range(0, 8, a.micro):
                batch, target, valid = windows.batch(ids[i:i+a.micro], pre, a.device)
                with torch.autocast("cuda", dtype=torch.bfloat16 if a.precision=="bf16" else torch.float16,
                                    enabled=a.precision != "fp32"):
                    if fm:
                        loss = fm_loss(model, batch, valid)
                    elif objective_mode == "root_only":
                        loss = objective(model(batch, exit_depth=6), target, valid)
                    else:
                        outputs = model.forward_all(batch)
                        loss = torch.stack([objective(outputs[d], target, valid) for d in DEPTHS]).mean()
                total += float(loss.detach()) * a.micro/8
                scaler.scale(loss * (a.micro/8)).backward()
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(params.values(), 1.)
            if torch.isfinite(norm) and math.isfinite(total):
                scaler.step(opt)
                scaler.update()
                break
            if not scaler.is_enabled() or attempt == 8:
                raise FloatingPointError(f"Nonfinite update {step}")
            skipped += 1
            scaler.update(new_scale=scaler.get_scale()/2)
        if cost:
            cost.finish(step)
        group_norms = {}
        for key, tensors in (("expert", expert), ("new", new)):
            norms = [p.grad.detach().norm() for p in tensors.values() if p.grad is not None]
            group_norms[key] = float(torch.stack(norms).norm()) if norms else 0.
        if step <= origin + 4 or step % 20 == 0:
            print(f"train {step}/{a.steps} loss={total:.6f} grad={float(norm):.4f} elapsed={perf_counter()-t0:.1f}s",
                  flush=True)
        if step % 500 == 0 or step in (a.warm, a.steps, a.stop_at):
            if cost:
                cost.save()
            metrics = validation(model, fm, windows, split["validation"] if not a.overfit else ids,
                                 pre, a.device, a.micro, objective_mode)
            history.append(dict(step=step, commit=current_commit, valid=metrics, train=total, grad=float(norm), clipped_groups=group_norms, lr=[g["lr"] for g in opt.param_groups], elapsed=perf_counter()-t0))
            data = dict(plan=plan, step=step, applied=digest(schedule_rows[:step]), skipped=skipped, history=history)
            snapshot = {**data, "weights":{k:p.detach() for k,p in params.items()}}
            milestone = step % 2000 == 0 if origin else step in (1000, 2000, 3000)
            if milestone or step in (a.warm, a.steps, a.stop_at):
                path = a.out / f"step_{step:06d}.pt"
                atomic_torch(path, snapshot)
                write(path.with_suffix(".json"), dict(step=step, sha256=sha(path), plan=digest(plan)))
            atomic_torch(resume, dict(snapshot, optimizer=opt.state_dict(), scaler=scaler.state_dict(),
                                      rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()))
            write(a.out/"train.json", dict(data, status="completed" if step == a.steps else "incomplete",
                                           peak_bytes=torch.cuda.max_memory_allocated()))
        if step == a.stop_at:
            break


if __name__ == "__main__":
    import fcntl
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=("tree", "flat", "flat4_joint", "fm"), required=True)
    p.add_argument("--training-objective", choices=("joint", "root_only"), default="joint")
    p.add_argument("--record-cost", action="store_true")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--precision", choices=("fp32","bf16","fp16"), default="fp32")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--warm", type=int, default=500)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--micro", type=int, choices=[1,2,4,8], default=2)
    p.add_argument("--stop-at", type=int)
    p.add_argument("--overfit", action="store_true")
    p.add_argument("--continue-from", type=Path, help="Warm-start the joint phase from exact 4k weights")
    p.add_argument("--verify-start", type=Path, action="append", default=[])
    p.add_argument("--frames", type=Path)
    args = p.parse_args()
    if args.training_objective == "root_only" and args.mode != "tree":
        p.error("Root-only training requires the Tree architecture")
    if args.stop_at is not None and not 1 <= args.stop_at <= args.steps:
        p.error("Invalid stop point")
    if args.continue_from:
        if args.steps != 30000 or args.warm != 0 or args.overfit or (args.stop_at and args.stop_at <= 4000):
            p.error("Continuation uses --steps 30000 --warm 0 and a new output directory")
        if not args.verify_start or not args.frames:
            p.error("Use the original dev reports and timing frames to check warm-start parity")
        if args.out.resolve() == args.continue_from.parent.resolve():
            p.error("Keep the original training directory intact")
    elif not 0 < args.warm < args.steps:
        p.error("Both phases must contain updates")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/"train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        train(args)
