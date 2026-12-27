"""Measure paired LIBERO Tree and Flat16 latency on an exclusive GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from time import perf_counter_ns

import numpy as np
import torch

import k15h_protocol
import k20_data
import k21_data
import k21_latency
import k21_model
import k34_model
import k34_policy
from libero_latency_gpu import check_process_list, cuda_driver_uuid
from robomimic_can_replay import lock_output, sha256, write_json


MODES = ("parents_attn24", "flat_attn24")


def gpu_query(uuid, key):
    return subprocess.check_output(["nvidia-smi", "-i", uuid, key, "--format=csv,noheader,nounits"],
                                   text=True).strip().splitlines()


def summarize(timings):
    # Resample observations together across architectures and timing rounds.
    means = timings.mean(axis=0)
    indices = np.random.default_rng(614).integers(len(means), size=(10000, len(means)))
    model_draws = means[indices].mean(axis=1)
    paired = means[:, 0] - means[:, 1]
    draws = model_draws[:, 0] - model_draws[:, 1]
    return dict(latency_ms={mode: dict(zip(("p50", "p90", "p95"), np.percentile(
        timings[:, :, i], [50, 90, 95]).tolist(), strict=True), mean=float(means[:, i].mean()),
        mean_ci95=np.quantile(model_draws[:, i], [.025, .975]).tolist()) for i, mode in enumerate(MODES)},
        tree_minus_flat_mean_ms=float(paired.mean()),
        tree_minus_flat_ci95_ms=np.quantile(draws, [.025, .975]).tolist())


def timing_rows(dataset):
    return np.stack(k21_latency.make_queue(dataset["task"], dataset["val_rows"], 1, 80)).astype(int)


def export_timing_bank(prepared_data, out):
    dataset = k21_data.load_prepared(path=prepared_data, require_teacher=False)
    indices = np.unique(timing_rows(dataset))
    np.savez_compressed(out, indices=indices, images=dataset["IMG"][indices],
                        preparation_sha256=sha256(Path(prepared_data)),
                        image_cache_sha1=dataset["prep_report"]["inputs"]["images"]["sha1"])


def timing_inputs(prepared_data, bank, bank_sha256):
    if bank is None:
        dataset = k21_data.load_prepared(path=prepared_data, require_teacher=False)
        rows = timing_rows(dataset)
        return dataset, rows, {int(i): np.array(dataset["IMG"][i], copy=True) for i in np.unique(rows)}
    if sha256(bank) != bank_sha256:
        raise ValueError("Timing bank differs from the exported reference")
    report = json.loads(Path(k21_data.REPORT).read_text())
    with prepared_data.open("rb") as source:
        if hashlib.file_digest(source, "sha1").hexdigest() != report["out"]["sha1"]:
            raise ValueError("LIBERO preparation differs from its manifest")
    with np.load(prepared_data, allow_pickle=False) as archive:
        dataset = {k: archive[k] for k in ("task", "val_rows", "state8", "pos_offset")}
    rows = timing_rows(dataset)
    with np.load(bank, allow_pickle=False) as archive:
        indices, images = archive["indices"], archive["images"]
        manifest = report["inputs"]["images"]
        if (not np.array_equal(indices, np.unique(rows))
                or images.shape != (len(indices), *manifest["shape"][1:])
                or str(images.dtype) != manifest["dtype"]
                or archive["preparation_sha256"].item() != sha256(prepared_data)
                or archive["image_cache_sha1"].item() != manifest["sha1"]):
            raise ValueError("Timing bank does not match the selected LIBERO observations")
    return dataset, rows, dict(zip(map(int, indices), images, strict=True))


@torch.inference_mode()
def run(args):
    paths = (args.tree_plan, args.flat_plan)
    tree, flat = plans = [json.loads(path.read_text()) for path in paths]
    fields = ("starts", "source_plan_sha1", "archive_contract", "bar_revision", "bounds")
    if (any(tree[key] != flat[key] for key in fields)
            or {k: v for k, v in tree["setup"].items() if k != "ckpt"}
            != {k: v for k, v in flat["setup"].items() if k != "ckpt"}):
        raise ValueError("Tree and Flat must share the LIBERO evaluation protocol")
    device = torch.device(args.device)
    uuid = "GPU-" + cuda_driver_uuid(device.index)
    process_query = "--query-compute-apps=pid"
    if args.profile_arm is None:
        check_process_list(gpu_query(uuid, process_query), expected=0)
    torch.cuda.set_device(device)
    dataset, rows, images = timing_inputs(args.prepared_data, args.timing_bank, args.timing_bank_sha256)
    scale = np.asarray(k15h_protocol.harness_scale(), dtype=np.float32)
    specs = []
    for plan, mode in zip(plans, MODES, strict=True):
        # The Flat rollout plan registers L16 only, but the joint checkpoint contains all exits.
        label = k34_policy.label(mode, args.seed, args.depth)
        if label not in plan["arms"]:
            label = k34_policy.label(mode, args.seed, 16)
        specs.append(plan["arms"][label]["spec"])
    selected = range(len(MODES)) if args.profile_arm is None else (MODES.index(args.profile_arm),)
    models = {i: k34_policy.load_trained(torch, MODES[i], args.seed, args.depth, specs[i], args.device)[:2]
              for i in selected}
    for model, _ in models.values():
        model.checkpoint = False
        model.collect = False
    active = gpu_query(uuid, process_query)
    if args.profile_arm is None:
        check_process_list(active, expected=1)

    def measure(model_index, indices):
        model, bar = models[model_index]
        torch.cuda.synchronize(device)
        begin = perf_counter_ns()
        state = dataset["state8"][indices]
        batch = k20_data.prompt_batch(bar, [images[int(i)] for i in indices],
                                      k20_data.norm_states(state), dataset["task"][indices].tolist())
        model_state = torch.as_tensor(k21_model.state11(state), device=device)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = model(batch, int(dataset["pos_offset"][indices[0]]), model_state, exit_depth=args.depth)
        grip = torch.where(pred["grip_logit"].float() > 0, 1., -1.)
        actions = torch.cat((pred["arm"].float(), grip[..., None]), dim=-1)[:, :tree["setup"]["horizon"]]
        actions = actions.cpu().numpy()
        actions[..., :6] *= scale[:6]
        actions[..., 6] *= -1
        torch.cuda.synchronize(device)
        elapsed = (perf_counter_ns() - begin) / 1e6
        if actions.shape != (1, 8, 7) or not np.isfinite(actions).all():
            raise ValueError("Invalid action chunk")
        if k34_model.counters_problems(MODES[model_index], model.counters, args.depth):
            raise ValueError("Unexpected exit computation")
        return elapsed

    from k34_benchmark_cost import profile

    if args.profile_arm is not None:
        i = MODES.index(args.profile_arm)
        measure(i, rows[0])
        write_json(args.out, dict(gpu=torch.cuda.get_device_name(device), uuid=uuid,
                                 mode=args.profile_arm, seed=args.seed, depth=args.depth,
                                 inputs_sha256=[sha256(p) for p in paths],
                                 checkpoint_sha1=specs[i]["ckpt_sha1"],
                                 timing_bank_sha256=args.timing_bank_sha256,
                                 implementation_sha256=sha256(Path(__file__)),
                                 compute_profile=profile(lambda: measure(i, rows[0]), models[i][0], device)))
        return
    for i in range(args.warmup):
        for model_index in (i % 2, 1 - i % 2):
            measure(model_index, rows[i % len(rows)])
    timings = np.empty((args.rounds, len(rows), len(MODES)))
    telemetry = []
    for repeat in range(args.rounds):
        telemetry.append(gpu_query(uuid, "--query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw")[0])
        for i, indices in enumerate(rows):
            if i % 8 == 0 and gpu_query(uuid, process_query) != active:
                raise RuntimeError("CUDA contexts changed during the timing series")
            first = (repeat + i) % 2
            for model_index in (first, 1 - first):
                timings[repeat, i, model_index] = measure(model_index, indices)
    if gpu_query(uuid, process_query) != active:
        raise RuntimeError("CUDA contexts changed before the final audit")
    costs = {mode: profile(lambda i=i: measure(i, rows[0]), models[i][0], device)
             for i, mode in enumerate(MODES)}
    if gpu_query(uuid, process_query) != active:
        raise RuntimeError("CUDA contexts changed during compute profiling")
    write_json(args.out, dict(gpu=torch.cuda.get_device_name(device), uuid=uuid, torch=torch.__version__,
                             seed=args.seed, depth=args.depth, warmup=args.warmup, model_order=MODES,
                             source_weight_sha1={mode: spec["ckpt_sha1"]
                                                 for mode, spec in zip(MODES, specs, strict=True)},
                             plans_sha256={mode: sha256(path) for mode, path in zip(MODES, paths, strict=True)},
                             implementation_sha256=sha256(Path(__file__)), telemetry=telemetry,
                             timing_bank_sha256=args.timing_bank_sha256,
                             telemetry_fields=["clocks.sm", "clocks.mem", "temperature.gpu", "power.draw"],
                             cuda_context=active, rows=rows.ravel().tolist(), raw_ms=timings.tolist(),
                             compute_profile=costs,
                             boundary="preloaded observation to eight controller commands on CPU",
                             **summarize(timings)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tree-plan", "flat-plan", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--prepared-data", type=Path, default=Path(k21_data.OUT))
    parser.add_argument("--timing-bank", type=Path)
    parser.add_argument("--timing-bank-sha256")
    parser.add_argument("--profile-arm", choices=MODES, help="Measure FLOPs and memory for one resident model")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, choices=(0, 1), default=0)
    parser.add_argument("--depth", type=int, choices=(8, 16, 24), required=True)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=15)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or device.index is None:
        parser.error("Use an explicit CUDA ordinal")
    if min(args.warmup, args.rounds) < 1:
        parser.error("Warmup and rounds must be positive")
    if (args.timing_bank is None) != (args.timing_bank_sha256 is None):
        parser.error("Supply the timing bank and its reference SHA-256 together")
    with lock_output(args.out):
        if args.out.exists():
            parser.error("Use a fresh timing report")
        run(args)


if __name__ == "__main__":
    main()
