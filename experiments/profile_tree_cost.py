"""Profile the verified policy path in a fresh process, separately from latency."""
import argparse
from collections import Counter
from math import prod
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from robomimic_can_replay import lock_output, sha256, write_json


ATTENTION_OPS = {"scaled_dot_product_attention",
                 "_scaled_dot_product_flash_attention", "_scaled_dot_product_flash_attention_for_cpu",
                 "_scaled_dot_product_efficient_attention", "_scaled_dot_product_cudnn_attention"}


def flops(op, args):
    if op in ("addmm", "baddbmm"):
        return flops("mm" if op == "addmm" else "bmm", args[1:3])
    if op == "linear":
        x, weight = args[:2]
        return 2 * prod(x.shape[:-1]) * weight.shape[0] * weight.shape[1]
    if op in ("mm", "bmm", "matmul", "_int_mm") and args[0].ndim >= 2 and args[1].ndim >= 2:
        x, y = args[:2]
        batch = prod(torch.broadcast_shapes(x.shape[:-2], y.shape[:-2]))
        return 2 * batch * x.shape[-2] * x.shape[-1] * y.shape[-1]
    if op in ATTENTION_OPS and len(args) >= 3 and all(t.ndim >= 3 for t in args[:3]):
        q, k, v = args[:3]
        # Dense-equivalent accounting, even if a kernel skips padding or masked positions.
        return 2 * prod(q.shape[:-2]) * q.shape[-2] * k.shape[-2] * (q.shape[-1] + v.shape[-1])
    if op in ("convolution", "_convolution") and not args[6]:
        x, weight, _, stride, padding, dilation = args[:6]
        output = [1 + (n + 2 * p - d * (w - 1) - 1) // s
                  for n, w, s, p, d in zip(x.shape[2:], weight.shape[2:], stride, padding, dilation, strict=True)]
        return 2 * x.shape[0] * weight.shape[0] * prod(weight.shape[1:]) * prod(output)
    return None


class Operations(TorchDispatchMode):
    def __init__(self):
        self.covered, self.uncovered = Counter(), Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func._schema.name.split("::", 1)[-1]
        value = flops(name, args)
        if value is None:
            self.uncovered[name] += 1
        else:
            self.covered[name] += value
        return func(*args, **(kwargs or {}))


def measure(call, device):
    # Warmup, a separate uninstrumented call for memory, then operation counting.
    with torch.inference_mode():
        call()
        torch.cuda.synchronize(device)
        memory = dict(allocated=torch.cuda.memory_allocated(device), reserved=torch.cuda.memory_reserved(device))
        torch.cuda.reset_peak_memory_stats(device)
        call()
        torch.cuda.synchronize(device)
        memory.update(peak_allocated=torch.cuda.max_memory_allocated(device), peak_reserved=torch.cuda.max_memory_reserved(device))
        memory["extra_allocated"] = memory["peak_allocated"] - memory["allocated"]
        with Operations() as counter:
            call()
        torch.cuda.synchronize(device)
    return dict(estimated_flops=sum(counter.covered.values()), flop_by_operation=dict(counter.covered),
                unsupported_operator_calls=dict(counter.uncovered), vram_bytes=memory)


def smolvla(args):
    from smolvla_eval import check_execution, compatible_env, environment
    from smolvla_latency import frames, plan_agreement, policy_preflight
    from smolvla_policy import Policy, load, prepare_observation
    from smolvla_prepare import digest, read, sha, sources
    from smolvla_train import restore
    from smolvla_tree import Expert, prefix

    report, anchor = read(args.report), read(args.anchor)
    sig = report["plan"]["policy"]
    bank = read(args.prepared / "bank.json")
    if (report["status"] != "completed" or report["plan"]["split"] != "dev"
            or sig["bank"] != digest(bank) or sig["sources"] != digest(sources(args.root, dataset=False))
            or anchor["plan"]["policy"]["steps"] != 10):
        raise ValueError("Expected exact verified dev observations for SmolVLA profiling")
    native, pre, post = load(args.root, args.device, sig["steps"] or 10)
    native_sha = sources(args.root, dataset=False)["policy"]["files"]["model.safetensors"]
    if sig["weights"] != (sha(args.checkpoint) if args.checkpoint else native_sha):
        raise ValueError("Profiling checkpoint differs from the signed report")
    direct = None if args.checkpoint is None else restore(native, args.checkpoint, args.prepared)
    if (direct.mode if direct is not None else "fm") != sig["architecture"]:
        raise ValueError("Profiling architecture differs from the signed report")
    policy = Policy(native, pre, post, direct, sig["depth"])
    env = environment(args.device)
    if not compatible_env(report["plan"]["environment"], env, separate_timing=True):
        raise ValueError("Incompatible SmolVLA profiling environment")
    observations = [frames(args.frames, i, row) for i, row in enumerate(bank["dev"][:80])]
    bundle = {} if args.reference is None else read(args.reference)
    references = bundle.get("references", {bundle["identity"]["report_sha256"]: bundle} if "identity" in bundle else {})
    reference = references.get(sha(args.report))
    preflight, _ = policy_preflight(env, report, args.report, policy, observations, anchor, reference)
    row, raw, _ = observations[0]
    execution = check_execution(policy, raw[0], row)

    def full():
        policy.reset(row)
        return policy.plan(raw[0])

    kv_bytes = None
    call = full
    if args.section == "decoder":
        policy.reset(row)
        with torch.no_grad():
            batch = pre(prepare_observation(raw[0], row["language"]))
            pad, kv = prefix(native, batch)
        tensors, visited = [kv], set()
        kv_bytes = 0
        while tensors:
            value = tensors.pop()
            if isinstance(value, dict):
                tensors.extend(value.values())
            elif isinstance(value, (tuple, list)):
                tensors.extend(value)
            elif isinstance(value, torch.Tensor) and id(value) not in visited:
                kv_bytes += value.numel() * value.element_size()
                visited.add(id(value))

        def call():
            model = native.model
            if direct is not None:
                core = model.vlm_with_expert
                return direct.decode(Expert(core, pad, kv), core.lm_expert.norm, pad.size(0), policy.depth)
            x = policy.noise(0)
            steps = native.config.num_steps
            for i in range(steps):
                t = x.new_full((x.shape[0],), 1 - i / steps)
                x = x - model.denoise_step(pad, kv, x, t) / steps
            return x

        with torch.inference_mode():
            y = call()
            if direct is not None:
                grip = torch.where(y[..., 6:] > 0, 1., -1.)
                y = torch.cat((y[..., :6], grip), -1)[0]
            else:
                y = post(y[..., :7])[0]
            plan_agreement(y.float().clamp(-1, 1).cpu().numpy(), full())
    return call, dict(policy=sig, execution=execution, preflight=preflight, prefix_kv_bytes=kv_bytes,
                      resident_parameters=sum(p.numel() for p in (direct or native).parameters()),
                      observation_sha256=digest(observations[0][2]), environment=env)


def square(args):
    from robomimic_can_bar_eval import observation_fingerprint
    from robomimic_measurements import episodes
    from robomimic_policy_latency import policy_for
    from robomimic_square_latency import observation_bank
    from robomimic_square_tree import DATASETS
    from robomimic_tasks import camera_keys, proprio_keys

    if args.section != "model":
        raise ValueError("Square interleaves VLM and expert layers; only the full measured path is supported here")
    plan, _ = episodes(args.report)
    args.profile = "v100"
    policy, parent = policy_for(args, args.run, plan)
    _, _, observations = observation_bank(DATASETS[parent["task"]], parent)[0]

    def call():
        policy.start_episode()
        policy(ob=observations[0])

    call()
    return call, dict(policy=policy.rollout_metadata(), weights_sha256=plan["checkpoint_sha256"],
                      observation=observation_fingerprint(observations[0], camera_keys(parent["task"]), proprio_keys(parent["task"])),
                      resident_parameters=sum(p.numel() for p in policy.model.parameters()),
                      execution=getattr(policy.model, "counters", None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("smolvla", "square"), required=True)
    parser.add_argument("--section", choices=("model", "decoder"), default="model")
    for flag in ("root", "prepared", "frames", "report", "anchor", "reference", "checkpoint", "run", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=flag in ("report", "out"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    required = ("root", "prepared", "frames", "anchor") if args.suite == "smolvla" else ("run",)
    if any(getattr(args, key) is None for key in required):
        parser.error(f"{args.suite} requires " + ", ".join(f"--{key}" for key in required))
    with lock_output(args.out):
        if args.out.exists():
            raise FileExistsError(args.out)
        torch.cuda.set_device(args.device)
        load = smolvla if args.suite == "smolvla" else square
        call, profile = load(args)
        write_json(args.out, dict(status="completed", suite=args.suite, section=args.section,
                                  gpu=torch.cuda.get_device_name(args.device), batch=1,
                                  gpu_uuid=str(torch.cuda.get_device_properties(args.device).uuid), **profile,
                                  report_sha256=sha256(args.report), **measure(call, args.device)))


if __name__ == "__main__":
    main()
