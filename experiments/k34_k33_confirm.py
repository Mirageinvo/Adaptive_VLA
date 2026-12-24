"""Compare existing LIBERO K-34 Tree exits with archived K-33 BAR on paired starts."""

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from time import perf_counter_ns

import numpy as np

import k33_bank as bank
import k33_eval as old_eval
import k34_policy
import k34_protocol
from libero_latency_gpu import check_process_list, cuda_driver_uuid, monitor_idle_context
from robomimic_can_replay import lock_output, write_json


DEPTHS = (8, 16, 24)
SEEDS = (0, 1)
TASKS = tuple(range(10))
SAMPLE_SEED = 34101
BOOTSTRAP_SEED = 34102
DRAWS = 20_000
BASE = "reports/k33"
SOURCE = Path("reports/k34/plan_eval.json")


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha1").hexdigest()


def selected_starts(count):
    if count not in (50, 300):
        raise ValueError("Expected 50 or 300 starts per task")
    rng = np.random.default_rng(SAMPLE_SEED)
    return {str(t): sorted(int(5 * i) for i in rng.choice(60, count // 5, replace=False)) for t in TASKS}


def require(check, message):
    if not check:
        raise ValueError(message)


def timing_result_path(root, seed, exclusive_repeat, *, shared_gpu=False):
    if shared_gpu:
        return root / f"latency_seed{seed}_shared.json"
    if exclusive_repeat:
        return root / f"latency_seed{seed}_exclusive.json"
    return root / ("latency.json" if seed == SEEDS[0] else f"latency_seed{seed}.json")


def freeze(out, count):
    import k21_data

    source = read(SOURCE)
    archives = {host: read(f"{BASE}/plan_{host}.json") for host in ("A", "B")}
    contract = archives["A"]["contract_fp"]
    archived_setup = {k: v for k, v in source["setup"].items() if k != "ckpt"}
    arms = {k34_policy.label("parents_attn24", s, d): source["arms"][k34_policy.label("parents_attn24", s, d)]
            for s in SEEDS for d in DEPTHS}
    for host, plan in archives.items():
        require(plan["contract_fp"] == old_eval.contract_of(plan) == contract, f"K-33 plan {host} changed")
        require({k: v for k, v in plan["setup"].items() if k != "ckpt"} == archived_setup
                and plan["bar_revision"] == source["bar_revision"]
                and plan["prep_id"] == source["prep_id"] and plan["bounds"] == source["bounds"],
                f"K-33 {host} and K-34 rollout or policy contract differs")
    setup = source["setup"]
    prep = read(k21_data.REPORT)
    require(Path(k21_data.check_pin(prep["bar_pin"], verify_content=True)).resolve() == Path(setup["ckpt"]).resolve(),
            "The local BAR snapshot differs from the original K-34 evaluation")
    bank_record = old_eval.bank_record()
    require(bank_record["bank_id"] == archives["A"]["bank"]["bank_id"]
            and bank_record["files"] == archives["A"]["bank"]["files"], "K-33 bank changed")
    for name, expected in source["code"].items():
        require(digest(Path(k34_protocol.HERE) / name) == expected, f"Use archived K-34 code for {name}")
    require(digest(k34_protocol.PREPARE) == source["prepare_sha1"], "K-34 preparation changed")
    checkpoints = {(ck["ckpt"], ck["ckpt_sha1"]) for arm in arms.values()
                   for ck in (arm["spec"], arm["spec"]["source"])}
    for path, expected in checkpoints:
        require(digest(path) == expected, f"Changed weights {path}")

    starts = selected_starts(count)
    baseline = {}
    for task in TASKS:
        for start in starts[str(task)]:
            host = ("A", "B")[(start // 5) % 2]
            old = archives[host]
            path = old_eval.block_path(host, "sr", "B", task, start)
            problems = old_eval.block_problems(old, f"{BASE}/plan_{host}.json", "sr", "B", task, start, path)
            require(not problems, f"{path}: {'; '.join(problems[:5])}")
            rows = read(path)["episodes"]
            baseline[f"{task}:{start}"] = dict(report=path, sha1=digest(path), episodes=rows)
    plan = dict(kind="libero_k34_on_k33", setup=setup, arms=arms, bank=bank_record, starts=starts,
                n_envs=5, env_seed=101, bar_revision=source["bar_revision"], bounds=source["bounds"],
                debug=False, baseline=baseline, source_plan_sha1=digest(SOURCE), archive_contract=contract,
                archive_plans={h: digest(f"{BASE}/plan_{h}.json") for h in archives},
                runner_sha1=digest(__file__), sample_seed=SAMPLE_SEED, bootstrap_seed=BOOTSTRAP_SEED,
                draws=DRAWS, margin=.03, ni_tail=.05 / (len(SEEDS) * len(DEPTHS)))
    write_json(out, plan)
    print(f"Frozen {count * len(TASKS)} shared starts. BAR archived SR {np.mean([e['success'] for b in baseline.values() for e in b['episodes']]):.2%}.")


@lru_cache(maxsize=10)
def cases_for(space, task):
    return bank.load_task(space, task)


def verify_block(plan, plan_path, label, task, start, path):
    problems = k34_protocol.block_problems(plan, plan_path, "eval", label, task, start, str(path))
    if problems:
        raise ValueError(f"{path}: {'; '.join(problems[:5])}")
    d = read(path)
    reference = plan["baseline"][f"{task}:{start}"]
    require(digest(reference["report"]) == reference["sha1"], "Archived BAR report changed")
    paired = [(e["init_state_id"], e["init_hash"], e["init_hash_full"]) for e in reference["episodes"]]
    starts = [(e["init_state_id"], e["init_hash"], e["init_hash_full"]) for e in d["episodes"]]
    require(starts == paired, f"{path}: starts differ from archived BAR")
    problems = old_eval.bank_parity(1, task, start, d["episodes"], load=cases_for)
    require(not problems, f"{path}: {problems[:5]}")
    return d["episodes"]


def worker(plan, path, label, task, start, output, device):
    import k15f_policy
    import k33_harness
    import k34_harness

    require(start in plan["starts"][str(task)] and label in plan["arms"], "Unregistered rollout cell")
    setup = plan["setup"]
    pattern = output.with_name(f"t{task}_i{{i0}}.json")
    argv = ["--ckpt", setup["ckpt"], "--task-suite", setup["suite"], "--n-envs", str(setup["n_envs"]),
            "--seed", str(setup["seed"]), "--rollout-seed-mode", setup["rollout_seed_mode"],
            "--ensemble", setup["ensemble"], "--horizon", str(setup["horizon"]),
            "--max-steps", str(setup["max_steps"]), "--waiting-steps", str(setup["waiting_steps"]),
            "--device", device, "--save-actions", "--policy", "k15f", "--k15f-basis", "data/k15f/basis_s0.pt",
            "--arm-label", label, "--task-id", str(task), "--init-starts", str(start),
            "--run-tag", "k34_k33_confirm", "--out", str(pattern)]
    k33_harness.install(argv, "bank", 1, plan["bank"]["dir"])
    spec = plan["arms"][label]["spec"]
    plan_sha = digest(path)

    def build(device, basis, arm_label, torch, **_):
        require(arm_label == label, f"Unexpected arm {arm_label}")
        arm = k34_policy.build_arm(device, basis, label, torch, spec=spec, plan_sha1=plan_sha)
        arm.meta.update(harness_adapter_sha1=k34_harness.adapter_sha(), k34_plan_sha1=plan_sha)
        return arm

    k15f_policy.build_arm = build
    import k9h_multiarm_gate

    sys.argv = [sys.argv[0], *argv]
    k9h_multiarm_gate.main()


def path_for(root, label, task, start):
    return root / "rollouts" / label / f"t{task}_i{start}.json"


def run(plan, plan_path, root, device, smoke):
    with lock_output(root / "worker"):
        chosen = list(plan["arms"])
        cells = [(label, task, start) for task in TASKS for start in plan["starts"][str(task)] for label in chosen]
        if smoke:
            cells = cells[:len(chosen)]
        for label, task, start in cells:
            path = path_for(root, label, task, start)
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.with_suffix(".log").open("ab") as output:
                    subprocess.run([sys.executable, __file__, "worker", "--out", str(root), "--device", device,
                                    "--label", label, "--task", str(task), "--start", str(start)],
                                   stdout=output, stderr=subprocess.STDOUT, check=True)
            rows = verify_block(plan, plan_path, label, task, start, path)
            print(f"{label} task {task} block {start}: {sum(e['success'] for e in rows)}/5", flush=True)


def depth_comparisons(labels, observed, draws):
    result = {}
    for left, right in combinations(DEPTHS, 2):
        first = [labels.index(k34_policy.label("parents_attn24", seed, left)) for seed in SEEDS]
        second = [labels.index(k34_policy.label("parents_attn24", seed, right)) for seed in SEEDS]
        delta = observed[:, first] - observed[:, second]
        boot = draws[:, first] - draws[:, second]
        by_seed = {}
        for i, seed in enumerate(SEEDS):
            by_seed[str(seed)] = dict(delta=float(delta[:, i].mean()), wins=int((delta[:, i] > 0).sum()),
                                      losses=int((delta[:, i] < 0).sum()),
                                      ci95=np.quantile(boot[:, i], [.025, .975]).tolist())
        result[f"L{left}-L{right}"] = dict(by_seed=by_seed, two_seed_mean=dict(
            delta=float(delta.mean()), ci95=np.quantile(boot.mean(1), [.025, .975]).tolist(),
            pooled_wins=int((delta > 0).sum()), pooled_losses=int((delta < 0).sum())))
    return result


def paired_panel(plan, plan_path, root, verify=verify_block):
    labels = ["BAR", *plan["arms"]]
    per_task = []
    for task in TASKS:
        pred = {label: [] for label in labels}
        for start in plan["starts"][str(task)]:
            pred["BAR"].extend(e["success"] for e in plan["baseline"][f"{task}:{start}"]["episodes"])
            for label in plan["arms"]:
                pred[label].extend(e["success"] for e in verify(
                    plan, plan_path, label, task, start, path_for(root, label, task, start)))
        per_task.append(np.array([pred[k] for k in labels], dtype=int).T)
    rng = np.random.default_rng(plan["bootstrap_seed"])
    draws = np.zeros((plan["draws"], len(labels)))
    for data in per_task:
        unique, counts = np.unique(data, axis=0, return_counts=True)
        draws += rng.multinomial(len(data), counts / len(data), size=len(draws)) @ unique
    observed = np.concatenate(per_task)
    draws /= len(observed)
    return labels, observed, draws


def analyze(plan, plan_path, root):
    labels, observed, draws = paired_panel(plan, plan_path, root)
    comparisons = {}
    for i, label in enumerate(labels[1:], 1):
        delta = observed[:, i] - observed[:, 0]
        diff = draws[:, i] - draws[:, 0]
        lower = float(np.quantile(diff, plan["ni_tail"]))
        comparisons[label] = dict(delta=float(delta.mean()), wins=int((delta > 0).sum()),
                                  losses=int((delta < 0).sum()), ci95=np.quantile(diff, [.025, .975]).tolist(),
                                  corrected_lower=lower, noninferior=lower > -plan["margin"])
    averaged = {}
    for depth in DEPTHS:
        indices = [labels.index(k34_policy.label("parents_attn24", seed, depth)) for seed in SEEDS]
        diff = draws[:, indices].mean(1) - draws[:, 0]
        averaged[str(depth)] = dict(delta=float(observed[:, indices].mean() - observed[:, 0].mean()),
                                    ci95=np.quantile(diff, [.025, .975]).tolist())
    result = dict(episodes=len(observed), counts=dict(zip(labels, observed.sum(0).tolist())),
                  comparisons=comparisons, averaged=averaged,
                  depth_comparisons=depth_comparisons(labels, observed, draws), plan_sha1=digest(plan_path))
    write_json(root / "summary.json", result)
    print(json.dumps(result, indent=2))


def latency(plan, plan_path, result_path, device, seed, idle_context=None, *, shared_gpu=False):
    import torch

    import k15h_protocol
    import k20_data
    import k21_data
    import k21_latency
    import k21_model
    import k34_model

    require(not result_path.exists(), "Choose a fresh latency report")
    dev = torch.device(device)
    gpu = subprocess.check_output(["nvidia-smi", "-i", str(dev.index), "--query-gpu=uuid,name",
                                   "--format=csv,noheader"], text=True).strip()
    uuid, name = (part.strip() for part in gpu.split(",", maxsplit=1))
    require("V100" in name, "The comparison requires a V100")

    def processes(expected):
        active = subprocess.check_output(["nvidia-smi", "-i", uuid, "--query-compute-apps=pid,process_name",
                                          "--format=csv,noheader"], text=True).strip().splitlines()
        if shared_gpu:
            utilization = subprocess.check_output(["nvidia-smi", "-i", uuid, "--query-gpu=utilization.gpu,memory.used",
                                                    "--format=csv,noheader,nounits"], text=True).strip().split(",")
            return dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), processes=active,
                        gpu_utilization_pct=utilization[0].strip(), gpu_memory_used_mib=utilization[1].strip())
        if idle_context:
            idle_context.check_processes(active, expected)
        else:
            check_process_list(active, expected)
        return active

    initial_audit = processes(0)
    torch.cuda.set_device(dev)
    gpu = torch.cuda.get_device_properties(dev)
    cuda_uuid = getattr(gpu, "uuid", None)
    detected_uuid = cuda_driver_uuid(dev.index) if cuda_uuid is None else str(cuda_uuid).removeprefix("GPU-")
    require(detected_uuid.lower() == uuid.removeprefix("GPU-").lower(), "CUDA and timing GPU differ")
    data = k21_data.load_prepared(require_teacher=False)
    rows = np.stack(k21_latency.make_queue(data["task"], data["val_rows"], 1, 80)).astype(int)
    images = {int(i): np.array(data["IMG"][i], copy=True) for i in np.unique(rows)}
    spec = plan["arms"][k34_policy.label("parents_attn24", seed, 24)]["spec"]
    tree, _, _, _ = k34_policy.load_trained(torch, "parents_attn24", seed, 24, spec, device)
    tree.checkpoint = False
    tree.collect = False
    bar = k21_data.load_bar(dev, data["prep_report"]["bar_pin"])
    scale = np.asarray(k15h_protocol.harness_scale(), dtype=np.float32)
    audits = [processes(1)]
    if shared_gpu:
        audits.insert(0, initial_audit)

    @torch.no_grad()
    def sample(depth, indices):
        torch.cuda.synchronize(dev)
        begin = perf_counter_ns()
        state = data["state8"][indices]
        batch = k20_data.prompt_batch(bar, [images[int(i)] for i in indices],
                                      k20_data.norm_states(state), data["task"][indices].tolist())
        position = int(data["pos_offset"][indices[0]])
        if depth is None:
            ids = bar["model"].generate(**batch, position_offset=position,
                                        do_sample=False, initial_position_shift=1)
            tokens = ids.cpu().numpy().reshape(1, 3, 16)
            indices = torch.as_tensor(tokens, dtype=torch.long, device=dev)
            e0, e1, e2 = bar["E"]
            latent = e0[indices[:, 0]] + e1[indices[:, 1]] + e2[indices[:, 2]]
            x, _ = bar["codec"]._decode(latent, embodiment_ids=0)
            commands = x[..., :7].float()
        else:
            state = torch.as_tensor(k21_model.state11(state), device=dev)
            with torch.autocast("cuda", dtype=torch.float16):
                pred = tree(batch, position, state, exit_depth=depth)
            grip = torch.where(pred["grip_logit"].float() > 0, 1., -1.)
            commands = torch.cat((pred["arm"].float(), grip[..., None]), dim=-1)
        act = commands[:, :plan["setup"]["horizon"]].cpu().numpy()
        act[..., :6] *= scale[:6]
        act[..., 6] *= -1
        torch.cuda.synchronize(dev)
        elapsed = (perf_counter_ns() - begin) / 1e6
        require(np.isfinite(act).all() and act.shape == (1, 8, 7), "Invalid action chunk")
        if depth is not None:
            require(not k34_model.counters_problems("parents_attn24", tree.counters, depth), "Wrong exit computation")
        return elapsed

    modes = [None, *DEPTHS]
    raw = {depth: [] for depth in modes}
    for depth in modes:
        for row in rows[:20]:
            sample(depth, row)
    orders = [modes[r:] + modes[:r] for r in range(3)]
    for order in orders:
        for depth in order:
            for i, row in enumerate(rows):
                if i % 10 == 0:
                    audits.append(processes(1))
                raw[depth].append(sample(depth, row))
    result = {f"L{k}" if k is not None else "BAR":
              dict(p50_ms=float(np.median(v)), p95_ms=float(np.percentile(v, 95)), raw_ms=v)
              for k, v in raw.items()}
    audits.append(processes(1))
    condition = dict(idle_context=idle_context.report()) if idle_context else {}
    if shared_gpu:
        condition["gpu_access"] = "shared"
    write_json(result_path, dict(plan_sha1=digest(plan_path), timing_runner_sha1=digest(__file__),
                                 gpu=gpu.name, uuid=uuid, torch=torch.__version__,
                                 source_weight_sha1=spec["ckpt_sha1"], seed=seed, rows=rows.ravel().tolist(),
                                 orders=orders, results=result, process_audits=audits,
                                 boundary="preloaded observation to eight controller commands on CPU", **condition))
    print({name: (r["p50_ms"], r["p95_ms"]) for name, r in result.items()}, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "smoke", "run", "worker", "analyze", "latency"))
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--per-task", type=int, choices=(50, 300), default=50)
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--timing-seed", type=int, choices=SEEDS, help="Training seed to benchmark, default 0")
    p.add_argument("--exclusive-repeat", action="store_true", help="Save a separate timing on a GPU with no other CUDA contexts")
    p.add_argument("--shared-gpu", action="store_true", help="Record workload snapshots and use a separate timing report")
    p.add_argument("--allow-idle-pid", type=int, help="Audit and allow this idle resident CUDA context for timing")
    p.add_argument("--idle-profiler-log", type=Path, help="Live nvidia-smi pmon log collected on the GPU host")
    p.add_argument("--label")
    p.add_argument("--task", type=int)
    p.add_argument("--start", type=int)
    args = p.parse_args()
    if args.allow_idle_pid is not None and (args.allow_idle_pid <= 0 or args.stage != "latency"):
        p.error("--allow-idle-pid is only available for latency and requires a positive PID")
    if (args.allow_idle_pid is None) != (args.idle_profiler_log is None):
        p.error("Supply --allow-idle-pid and --idle-profiler-log together")
    if args.timing_seed is not None and args.stage != "latency":
        p.error("--timing-seed is only available for latency")
    if args.exclusive_repeat and (args.stage != "latency" or args.allow_idle_pid is not None):
        p.error("--exclusive-repeat requires latency with an exclusive GPU")
    if args.shared_gpu and (args.stage != "latency" or args.exclusive_repeat or args.allow_idle_pid is not None):
        p.error("--shared-gpu requires latency without exclusive or idle-PID admission")
    root = args.out.resolve()
    plan_path = root / "plan.json"
    if args.stage == "freeze":
        with lock_output(plan_path):
            require(not plan_path.exists(), "Choose a fresh frozen plan")
            freeze(plan_path, args.per_task)
        return
    plan = read(plan_path)
    require(plan["source_plan_sha1"] == digest(SOURCE), "The archived K-34 plan changed")
    if args.stage != "latency":
        require(plan["runner_sha1"] == digest(__file__), "The frozen rollout runner changed")
    if args.stage == "worker":
        worker(plan, plan_path, args.label, args.task, args.start, path_for(root, args.label, args.task, args.start),
               args.device)
    elif args.stage == "analyze":
        analyze(plan, plan_path, root)
    elif args.stage == "latency":
        index = int(args.device.removeprefix("cuda:"))
        seed = SEEDS[0] if args.timing_seed is None else args.timing_seed
        result_path = timing_result_path(root, seed, args.exclusive_repeat, shared_gpu=args.shared_gpu)
        with lock_output(result_path), monitor_idle_context(index, args.allow_idle_pid, args.idle_profiler_log) as idle:
            latency(plan, plan_path, result_path, args.device, seed, idle, shared_gpu=args.shared_gpu)
    else:
        run(plan, plan_path, root, args.device, args.stage == "smoke")


if __name__ == "__main__":
    main()
