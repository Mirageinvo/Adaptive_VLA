"""Freeze Square mechanisms, sensor-matched starts and exact rollout weights."""
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

from robomimic_can_replay import lock_output, sha256
from robomimic_measurements import checkpoint, episodes, freeze_arm, linked_parent, read, start_keys, verify_rollout_contract
from robomimic_square_tree import replay
from square_tree_variants import recorded_variant
from smolvla_prepare import digest
from tree_ablation_manifest import freeze_json


VARIANTS = {"S00": ("own", "learned"), "S10": ("level_mean", "learned"),
            "S01": ("own", "uniform"), "S11": ("level_mean", "uniform"),
            "CL": ("own", "learned"), "CU": ("own", "uniform")}
TREE_MODE = "parents_attn24"
TREE_ARCHITECTURE = "k34_parents_attn24_exits"


def renderer_contract():
    keys = ("MUJOCO_GL", "PYOPENGL_PLATFORM", "MUJOCO_EGL_DEVICE_ID", "LIBGL_ALWAYS_SOFTWARE",
            "GALLIUM_DRIVER", "LP_NUM_THREADS")
    return {key: os.environ.get(key) for key in keys}


def require_renderer(bank):
    current = renderer_contract()
    expected = bank.get("renderer")
    if expected is not None and current != expected:
        raise ValueError("Square replay must use the renderer settings recorded in the bank")
    if expected is None and current["MUJOCO_GL"] == "osmesa":
        raise ValueError("OSMesa requires a bank with freshly recorded renderer settings and RGB fingerprints")
    return expected


def rebind_renderer(bank_path, output):
    """Refresh only RGB fingerprints for the same frozen physical starts."""
    from robomimic.utils import env_utils, obs_utils

    from robomimic_can_bar_eval import observation_fingerprint, seeded_bank
    from robomimic_can_bc_eval import seeded_scene
    from robomimic_tasks import camera_keys, proprio_keys

    bank = read(bank_path)
    bar_path = Path(bank["bar"]["manifest"])
    bar = read(bar_path)
    env_meta = bar["env_metadata"]
    _, horizon, versions = seeded_bank(bank["seed_start"], 1, env_meta)
    if (bank["suite"] != "square" or len(bank["rows"]) != 256 or checkpoint(bar_path, bar) != bank["bar"]
            or (horizon, versions, digest(env_meta)) != (bank["horizon"], bank["simulator_versions"],
                                                        bank["environment_sha256"])):
        raise ValueError("Square renderer rebind requires the original frozen 256-start physical bank")
    cameras, proprio = camera_keys("square"), proprio_keys("square")
    obs_utils.initialize_obs_modality_mapping_from_dict(dict(rgb=list(cameras), low_dim=list(proprio)))

    def make_env():
        env = env_utils.create_env_from_metadata(env_meta=env_meta, render=False, render_offscreen=False,
                                                use_image_obs=True)
        env.postprocess_visual_obs = False
        return env

    with lock_output(output):
        if output.exists():
            raise FileExistsError(output)
        rows = []
        for index, row in enumerate(bank["rows"], 1):
            with seeded_scene(make_env, row["seed"]) as (_, obs, state):
                fingers = observation_fingerprint(obs, cameras, proprio)
                if state != row["state_sha256"] or fingers["proprio_sha256"] != row["proprio_sha256"]:
                    raise ValueError(f"Square physical start changed while rebinding RGB at seed {row['seed']}")
                rows.append({**row, "rgb_sha256": fingers["rgb_sha256"]})
            if index % 16 == 0:
                print(f"Rebound RGB for {index}/{len(bank['rows'])} Square starts", flush=True)
        frozen = dict(bank, rows=rows, renderer=renderer_contract(), source_bank_sha256=sha256(bank_path))
        freeze_json(output, frozen)
    return frozen


def require_tree(policy, parent_mode):
    if ((policy.get("architecture"), policy.get("policy_mode")) != (TREE_ARCHITECTURE, TREE_MODE)
            or parent_mode != TREE_MODE):
        raise ValueError("Square requires a routed K-34 tree and a parents_attn24 K-26 parent")


def reuse_training(args, conf):
    import hashlib
    import numpy as np
    import k34_train
    from robomimic_square_tree import checked_tree_run
    from robomimic_square_tree_exits import compatible_sources

    source_path = Path(conf["square_sources"][str(args.seed)]) / "train.json"
    bar_path = Path(conf["square_bar"]) / "train.json"
    source, _, _ = checked_tree_run(source_path.parent)
    actual_bar, bar = linked_parent(source_path, source, "base_run", "base")
    entry = checkpoint(source_path, source)
    base = checkpoint(actual_bar, bar)
    source_variant = recorded_variant(source)
    if (entry["task"] != "square" or entry["seed"] != args.seed or source["mode"] != TREE_MODE
            or (entry["step"], source["accumulation"], source["lr"]) != (16000, 4, 3e-5)
            or source_variant.get("temporal_geometry", "learned") != "learned"
            or base["step"] != 16000 or base["train_sha256"] != sha256(bar_path)):
        raise ValueError("Reuse requires the registered learned K-26 and BAR 16k chain")
    run = args.weights or (source_path.parent if args.stage == "k26" else
                           Path(conf["square_arms"].get(f"{args.arm}_{args.seed}") or conf["square_arms"][f"S00_{args.seed}"]))
    path = run / "train.json"
    if args.stage == "k26":
        if sha256(path) != entry["train_sha256"] or checkpoint(path)["weights_sha256"] != entry["weights_sha256"]:
            raise ValueError("The reused K-26 differs from the registered parent")
        return list(dict.fromkeys((path, source_path, actual_bar)))

    m = read(path)
    k34 = freeze_arm(path, 24)
    parent_path, _ = linked_parent(path, m, "source", "source")
    require_tree(k34["policy"], source["mode"])
    variant = recorded_variant(m)
    rng = np.random.default_rng(args.seed)
    batches = rng.integers(source["window_counts"]["train"], size=(4500, 4), dtype=np.int64)
    schedule = hashlib.sha256(batches.astype("<i8").tobytes()).hexdigest()
    if (sha256(parent_path) != entry["train_sha256"] or k34["task"] != "square" or k34["seed"] != args.seed
            or k34["step"] != 4500 or m["source_step"] != 16000
            or (m["warm_updates"], m["main_updates"], m["accumulation"]) != (500, 4000, 4)
            or m["batch_schedule_sha256"] != schedule or m.get("applied_batch_schedule_sha256", schedule) != schedule
            or (m["loss"], m["warm_lr"], m["joint_lr"], m["joint_lr_warm"], m["joint_lr_floor"])
            != (k34_train.LOSS, k34_train.WARM_LR, k34_train.LR, k34_train.MAIN_WARM, k34_train.LR_FLOOR)
            or m["dtype"] != source["dtype"] or m.get("include_tail_windows", False) != source.get("include_tail_windows", False)
            or m.get("control_of") or m.get("split_regularization", {}).get("mode", "none") != "none"
            or variant.get("parent_feature", "own") != "own" or variant.get("temporal_geometry", "learned") != "learned"
            or not compatible_sources(m["model_sha256"])):
        raise ValueError("The archived K-34 does not implement the registered joint learned recipe")
    return [path, source_path, actual_bar]


def archive_starts(paths):
    reused, states, exclusions = set(), set(), []
    for path in paths:
        report = read(path)
        if report.get("suite") == "square" and "rows" in report:
            rows = report["rows"]
            seeds = [row["seed"] for row in rows]
        else:
            rows, seeds = report["episodes"], report["plan"]["seeds"]
        observed = [row["seed"] for row in rows]
        if observed != seeds[:len(rows)] or not rows or len(set(observed)) != len(rows):
            raise ValueError(f"{path}: invalid archived start order")
        reused.update(seeds)
        states.update(row["state_sha256"] for row in rows)
        exclusions.append(dict(path=str(path.resolve()), sha256=sha256(path), planned=len(seeds), observed=len(rows)))
    if not exclusions:
        raise ValueError("Enumerate earlier Square rollout reports before creating a new bank")
    return reused, states, exclusions


def recipe_matches(left, right, fields):
    return all(left.get(key, False if key == "include_tail_windows" else None)
               == right.get(key, False if key == "include_tail_windows" else None) for key in fields)


def freeze_bank(bar, historical, output, *, count=256, seed_start=70000, pilot_against=None):
    from robomimic.utils import env_utils, obs_utils

    from robomimic_can_bar_eval import observation_fingerprint, seeded_bank
    from robomimic_can_bc_eval import seeded_scene
    from robomimic_tasks import camera_keys, proprio_keys

    parent = read(bar / "train.json")
    entry = checkpoint(bar / "train.json", parent)
    allowed = (64,) if pilot_against is not None else (256, 1024)
    if entry["task"] != "square" or count not in allowed:
        raise ValueError("Square requires a Square checkpoint and the registered pilot or confirmation bank size")
    env_meta = parent["env_metadata"]
    _, horizon, versions = seeded_bank(seed_start, 1, env_meta)
    pilot_hash = None
    if pilot_against is None:
        used_seeds, used_states, exclusions = archive_starts(historical)
    else:
        reference = read(pilot_against)
        renderer = require_renderer(reference)
        if (renderer is None or reference["suite"] != "square" or reference["bar"] != entry
                or (reference["horizon"], reference["simulator_versions"], reference["environment_sha256"])
                != (horizon, versions, digest(env_meta))):
            raise ValueError("The D03 pilot must share the confirmation bank's Square environment and renderer")
        used_seeds, used_states, _ = archive_starts([Path(item["path"]) for item in reference["exclusions"]])
        for item in reference["exclusions"]:
            if sha256(Path(item["path"])) != item["sha256"]:
                raise ValueError(f"Square historical start manifest changed: {item['path']}")
        used_seeds.update(row["seed"] for row in reference["rows"])
        used_states.update(row["state_sha256"] for row in reference["rows"])
        exclusions = reference["exclusions"]
        pilot_hash = sha256(pilot_against)
    cameras, proprio = camera_keys("square"), proprio_keys("square")
    obs_utils.initialize_obs_modality_mapping_from_dict({"low_dim": list(proprio), "rgb": list(cameras)})

    def make_env():
        env = env_utils.create_env_from_metadata(env_meta=env_meta, render=False, render_offscreen=False, use_image_obs=True)
        env.postprocess_visual_obs = False
        return env

    rows, rejected = [], []
    seed = seed_start
    with lock_output(output):
        if output.is_file():
            saved = read(output)
            require_renderer(saved)
            if (saved["bar"] != entry or saved["exclusions"] != exclusions
                    or saved["seed_start"] != seed_start or len(saved["rows"]) != count
                    or saved.get("pilot_against_sha256") != pilot_hash
                    or saved["simulator_versions"] != versions):
                raise ValueError("Existing bank has different sources or settings")
            return saved
        while len(rows) < count:
            if seed in used_seeds:
                rejected.append(dict(seed=seed, reason="archived_seed"))
            else:
                with seeded_scene(make_env, seed) as (_, obs, state):
                    if state in used_states:
                        rejected.append(dict(seed=seed, state_sha256=state, reason="repeated_physics"))
                    else:
                        rows.append(dict(seed=seed, state_sha256=state, **observation_fingerprint(obs, cameras, proprio)))
                        used_states.add(state)
            seed += 1
        frozen = dict(suite="square", seed_start=seed_start, horizon=horizon, simulator_versions=versions,
                      environment_sha256=digest(env_meta), bar=entry, rows=rows, rejected=rejected, exclusions=exclusions)
        frozen["renderer"] = renderer_contract()
        if pilot_hash is not None:
            frozen["pilot_against_sha256"] = pilot_hash
        freeze_json(output, frozen)
    return frozen


def freeze_weights(paths, bank_path, output):
    bank = read(bank_path)
    seeds = {101, 102}
    blocks = [arms for arms in (("S00", "S10", "S01", "S11"), ("CL", "CU"))
              if any(arm in arms for arm, _ in paths)]
    if set(paths) != {(arm, seed) for arms in blocks for arm in arms for seed in seeds} or not paths:
        raise ValueError("Freeze a complete two-seed Square block")
    pinned, sources = {}, {}
    for (arm, seed), run in paths.items():
        manifest = run / "train.json"
        m = read(manifest)
        if m.get("prefix_pilot"):
            raise ValueError("Square prefix pilot weights are outside the registered factorial study")
        entry = freeze_arm(manifest, 24)
        source_manifest, source = linked_parent(manifest, m, "source", "source")
        require_tree(entry["policy"], source.get("mode"))
        base_manifest, base = linked_parent(source_manifest, source, "base_run", "base")
        checkpoint(source_manifest, source)
        base_entry = checkpoint(base_manifest, base)
        variant = recorded_variant(m)
        parent_variant = recorded_variant(source)
        found = (variant.get("parent_feature", "own"), variant.get("temporal_geometry", "learned"))
        source_geometry = parent_variant.get("temporal_geometry", "learned")
        if (entry["seed"] != seed or source["seed"] != seed or entry["task"] != "square"
                or entry["step"] != 4500 or m["source_step"] != source["step"] or source["step"] != 16000
                or (m["warm_updates"], m["main_updates"], m["accumulation"], source["accumulation"]) != (500, 4000, 4, 4)
                or source["lr"] != 3e-5 or base_entry["step"] != 16000 or found != VARIANTS[arm]
                or source_geometry != ("uniform" if arm == "CU" else "learned")
                or m.get("control_of") or m.get("split_regularization", {}).get("mode", "none") != "none"
                or base_entry["weights_sha256"] != bank["bar"]["weights_sha256"]
                or digest(base["env_metadata"]) != bank["environment_sha256"]):
            raise ValueError(f"{arm} seed {seed}: wrong variant, checkpoint ancestry or recipe")
        pinned[f"{arm}_{seed}"] = entry
        sources[arm, seed] = (m, source)
    recipe = ("dataset_sha256", "dtype", "accumulation", "loss", "warm_lr", "joint_lr", "joint_lr_warm",
              "joint_lr_floor", "val_windows", "batch_schedule_sha256", "include_tail_windows")
    parent_recipe = ("dataset_sha256", "dtype", "accumulation", "lr", "window_counts", "valid_windows", "include_tail_windows")
    for arms in blocks:
        for seed in seeds:
            first, source = sources[arms[0], seed]
            head_ids = set()
            for arm in arms:
                m, src = sources[arm, seed]
                if (not recipe_matches(m, first, recipe)
                        or not recipe_matches(src, source, parent_recipe)
                        or (arms[0] == "S00" and m["source_train_sha256"] != first["source_train_sha256"])):
                    raise ValueError(f"{arm} seed {seed}: mixed source or update schedule")
                initial = m.get("initial_variant")
                if initial:
                    head_ids.add(initial["heads_sha256"])
                    parity = m["warmup_parity"]
                    if parity["before"] != parity["after"] or m["applied_batch_schedule_sha256"] != first["batch_schedule_sha256"]:
                        raise ValueError(f"{arm} seed {seed}: warmup parity or applied batches failed")
            if arms[0] == "S00" and len(head_ids) > 1:
                raise ValueError(f"Square seed {seed}: short arms started with different exit heads")
    frozen = dict(suite="square", bank_sha256=sha256(bank_path), arms=pinned)
    freeze_json(output, frozen)
    return frozen


def verify_aa(bank_path, first, second, output):
    bank = read(bank_path)
    a, left = episodes(first)
    b, right = episodes(second)
    expected = start_keys(bank["rows"][:len(left)], True)
    bank_hash = sha256(bank_path)
    fields = ("first_plan_sha256", "success", "first_success_step", "replans", "termination")
    left_plan, right_plan = dict(a), dict(b)
    ids = [plan.pop("aa_run_id", None) for plan in (left_plan, right_plan)]
    require_tree(a, a.get("study_k26_mode"))
    if (any(not isinstance(i, str) or UUID(i).version != 4 for i in ids)
            or ids[0] == ids[1] or left_plan != right_plan or len(left) != 16
            or a.get("study_renderer") != bank.get("renderer")
            or a["study_bank_sha256"] != bank_hash or a["exit_depth"] != 24
            or a.get("parent_feature", "own") != "own" or a.get("temporal_geometry", "learned") != "learned"
            or start_keys(left, True) != expected or start_keys(right, True) != expected
            or any(row["first_plan_sha256"] is None for row in left + right)
            or any(x[k] != y[k] for x, y in zip(left, right, strict=True) for k in fields)):
        raise ValueError("Square independent A/A differs in initial sensors, first commands or outcomes")
    record = dict(bank_sha256=bank_hash, reports=[sha256(first), sha256(second)], run_ids=ids, count=len(left),
                  rollout_plan=left_plan)
    freeze_json(output, record)
    return record


def confirm(run, bank_path, output, device, depth, *, weights=None, label=None, aa=None, aa_probe=False):
    from robomimic_can_bar_eval import seeded_bank
    from robomimic_square_tree_exits import load_trained
    import numpy as np

    bank = read(bank_path)
    renderer = require_renderer(bank)
    entry = freeze_arm(run / "train.json", depth)
    manifest_path = run / "train.json"
    _, source = linked_parent(manifest_path, read(manifest_path), "source", "source")
    require_tree(entry["policy"], source.get("mode"))
    aa_metadata = {}
    if aa_probe:
        if (depth != 24 or entry["policy"].get("parent_feature", "own") != "own"
                or entry["policy"].get("temporal_geometry", "learned") != "learned"):
            raise ValueError("The Square A/A control uses learned tree L24")
        rows = bank["rows"][:16]
        run_id = read(output)["plan"]["aa_run_id"] if output.is_file() else uuid4().hex
        aa_metadata = dict(aa_run_id=run_id, study_k26_mode=source["mode"])
    else:
        plan = read(weights)
        audit = read(aa)
        if (plan["bank_sha256"] != sha256(bank_path) or audit["bank_sha256"] != sha256(bank_path)
                or len(set(audit.get("run_ids", []))) != 2
                or audit["count"] != 16 or audit["rollout_plan"]["simulator_versions"] != bank["simulator_versions"]
                or audit["rollout_plan"].get("study_renderer") != renderer
                or plan["arms"][label] != freeze_arm(run / "train.json", 24)):
            raise ValueError("The requested Square policy or bank is outside the frozen study")
        rows = bank["rows"]
    policy, parent, manifest = load_trained(SimpleNamespace(run=run, device=device, profile="v100"))
    if not aa_probe:
        import torch
        if audit["rollout_plan"]["gpu"] != torch.cuda.get_device_name(policy.device):
            raise ValueError("Square confirmation requires the GPU model used in its A/A control")
    _, horizon, versions = seeded_bank(rows[0]["seed"], 1, parent["env_metadata"])
    if (horizon != bank["horizon"] or versions != bank["simulator_versions"]
            or digest(parent["env_metadata"]) != bank["environment_sha256"]):
        raise ValueError("Square simulator differs from the frozen bank")
    policy.model.exit_depth = depth
    policy.record_mechanism_plans = True
    reset, plan_chunk, metadata = policy.start_episode, policy.plan_chunk, policy.rollout_metadata

    def start():
        policy.first_plan_sha256 = None
        return reset()

    def plan(inputs, state):
        commands = plan_chunk(inputs, state)
        if policy.first_plan_sha256 is None:
            import hashlib
            policy.first_plan_sha256 = hashlib.sha256(np.ascontiguousarray(commands).tobytes()).hexdigest()
        return commands

    policy.start_episode, policy.plan_chunk = start, plan
    if renderer is not None:
        aa_metadata["study_renderer"] = renderer
    policy.rollout_metadata = lambda: dict(metadata(), study_bank_sha256=sha256(bank_path), **aa_metadata)
    replay(policy, parent, dict(manifest, manifest=run / "train.json"), (rows, horizon, versions, None), output)
    frozen, evaluated = episodes(output)
    verify_rollout_contract(output, frozen, entry)
    if start_keys(evaluated, True) != start_keys(rows, True):
        raise ValueError("Square evaluation does not reproduce the frozen starts")
