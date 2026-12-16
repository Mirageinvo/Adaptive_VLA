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

from smolvla_eval import compatible_env, environment
from smolvla_policy import IMAGES, load
from smolvla_prepare import H, ROOT, digest, immutable, read, sha, sources, write
from smolvla_tree import DEPTHS, Temporal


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


def groups(model, fm):
    new, expert = {}, {}
    for name, p in model.named_parameters():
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


def restore(native, path, prepared):
    sidecar = read(path.with_suffix(".json"))
    if sidecar["sha256"] != sha(path):
        raise ValueError("Invalid checkpoint hash")
    state = torch.load(path, map_location="cpu", weights_only=True)
    plan = state["plan"]
    if plan["sources"] != sha(prepared / "sources.json") or plan["split"] != sha(prepared / "split.json"):
        raise ValueError("Different adaptation data or model")
    if digest(plan) != sidecar["plan"] or state["step"] != sidecar["step"]:
        raise ValueError("Mismatched checkpoint metadata")
    native.adaptation = {k:plan[k] for k in ("seed", "steps", "warm", "micro", "overfit", "schedule", "precision", "split", "sources")}
    native.adaptation["shared_init"] = digest({k:v for k,v in plan["initial_sha"].items()
                                               if k.startswith("heads.") or k in plan["expert"]})
    native.adaptation["expert_init"] = digest({k.removeprefix("native."): plan["initial_sha"][k]
                                               for k in plan["expert"]})
    native.adaptation.update(recipe=plan["recipe"], step=state["step"], applied=state["applied"])
    fm = plan["mode"] == "fm"
    model = native if fm else Temporal(native, plan["mode"]).to(next(native.parameters()).device)
    a, b = groups(model, fm)
    copy_weights({**a, **b}, state["weights"])
    model.eval()
    return None if fm else model


def atomic_torch(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def validation(model, fm, windows, ids, pre, device, micro):
    metrics = {}
    totals = {}
    with torch.random.fork_rng(devices=[torch.device(device).index] if torch.device(device).type == "cuda" else []):
        torch.manual_seed(101)
        for start in range(0, len(ids), micro):
            batch, target, valid = windows.batch(ids[start:start+micro], pre, device)
            if fm:
                metrics.setdefault("flow", []).append(float(fm_loss(model, batch, valid)))
                continue
            for d, y in model.forward_all(batch).items():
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


def train(a):
    torch.cuda.set_device(a.device)
    torch.manual_seed(a.seed)
    fm = a.mode == "fm"
    split = read(a.prepared / "split.json")
    if sources(a.root) != read(a.prepared / "sources.json"):
        raise ValueError("Source fingerprint changed")
    windows = Windows(a.root / "dataset", split)
    native, pre, _ = load(a.root, a.device)
    torch.manual_seed(a.seed)
    model = native if fm else Temporal(native, a.mode).to(a.device)
    model.eval()  # disable stochastic layers in the shared backbone
    new, expert = groups(model, fm)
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
    plan.update(recipe=dict(betas=[.9,.95], decay=.01, clip=1., warm_lr=.0003, expert_lr=.00002,
                            new_lr=.0001, lr_warm=200, floor=.1, batch=8))
    immutable(a.out/"batches.json", schedule_rows)
    plan_path = a.out / "plan.json"
    current_commit = plan["environment"]["commit"]
    if plan_path.exists():
        previous = read(plan_path)
        if compatible_env(plan["environment"], previous["environment"]):
            plan["environment"] = previous["environment"]
    immutable(plan_path, plan)
    scaler = torch.amp.GradScaler("cuda", enabled=a.precision == "fp16")
    start, history, skipped = 0, [], 0
    resume = a.out/"resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["plan"] != plan or state["applied"] != digest(schedule_rows[:state["step"]]):
            raise ValueError("Resume plan changed")
        start, history, skipped = state["step"], state["history"], state["skipped"]
        copy_weights(params, state["weights"])
        opt = optimizer(new, expert, start <= a.warm)
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"], device=a.device)
        del state
    t0 = perf_counter()
    for step in range(start+1, a.steps+1):
        warm = step <= a.warm
        if step in (1, a.warm + 1):
            opt = optimizer(new, expert, warm)
        j = step - a.warm
        ratio = 1. if warm else (j / 200 if j <= 200 else .55 + .45*math.cos(math.pi*(j-200)/(a.steps-a.warm-200)))
        for group in opt.param_groups:
            group["lr"] = group["peak"] * ratio
        ids = schedule_rows[step-1]
        for attempt in range(9):
            opt.zero_grad(set_to_none=True)
            total = 0.
            for i in range(0, 8, a.micro):
                batch, target, valid = windows.batch(ids[i:i+a.micro], pre, a.device)
                with torch.autocast("cuda", dtype=torch.bfloat16 if a.precision=="bf16" else torch.float16,
                                    enabled=a.precision != "fp32"):
                    if fm:
                        loss = fm_loss(model, batch, valid)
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
        group_norms = {}
        for key, tensors in (("expert", expert), ("new", new)):
            norms = [p.grad.detach().norm() for p in tensors.values() if p.grad is not None]
            group_norms[key] = float(torch.stack(norms).norm()) if norms else 0.
        if step <= 4 or step % 20 == 0:
            print(f"train {step}/{a.steps} loss={total:.6f} grad={float(norm):.4f} elapsed={perf_counter()-t0:.1f}s",
                  flush=True)
        if step % 500 == 0 or step in (a.warm, a.steps, a.stop_at):
            metrics = validation(model, fm, windows, split["validation"] if not a.overfit else ids,
                                 pre, a.device, a.micro)
            history.append(dict(step=step, commit=current_commit, valid=metrics, train=total, grad=float(norm), clipped_groups=group_norms, elapsed=perf_counter()-t0))
            data = dict(plan=plan, step=step, applied=digest(schedule_rows[:step]), skipped=skipped, history=history)
            snapshot = {**data, "weights":{k:p.detach() for k,p in params.items()}}
            if step in (a.warm, a.steps, 1000, 2000, 3000, a.stop_at):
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
    p.add_argument("--mode", choices=("tree","flat","fm"), required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--precision", choices=("fp32","bf16","fp16"), default="fp32")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--warm", type=int, default=500)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--micro", type=int, choices=[1,2,4,8], default=2)
    p.add_argument("--stop-at", type=int)
    p.add_argument("--overfit", action="store_true")
    args = p.parse_args()
    if args.stop_at is not None and not 1 <= args.stop_at <= args.steps:
        p.error("Invalid stop point")
    if not 0 < args.warm < args.steps:
        p.error("Both phases must contain updates")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/"train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        train(args)
