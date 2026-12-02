#!/usr/bin/env python3
"""Контроль P для спасших команд T из K-44 на исходном узле и с исходным μ."""

import argparse
from pathlib import Path

import numpy as np

import k31_collect as collect
import k32_operator as operator
import k36_protocol as pc
import k44_level as k44
from k31_readout import LEVELS
from k44_reachability import rescue_jobs
from k45_generator_probe import ForkDecoder, bind_scene, rms


OUT = k44.OUT / "descendants_ablation"


def commands_at_rescue(capture, level, eta):
    """Штатные T/P относительно одной исходной команды декодера K-25."""
    arm, torch = capture.arm, capture.arm.torch
    with torch.no_grad():
        ref = arm.dec(capture.features)
    rc = dict(Z0=ref["Z"][0].detach().float().cpu(),
              arm=ref["arm"][0, :k44.H8].detach().float().cpu(),
              half=arm.half, mid=arm.mid)

    def edited(r, e):
        result = arm.E["edited"](arm.dec, capture.features, ref, [LEVELS[r]],
                                 [capture.path["path"][r]], np.asarray(e)[None])
        return result["Zhat"][0].detach().float().cpu()

    cmds = {}
    for kind in ("T", "P"):
        hand, _ = operator.command(torch, kind, level, eta, rc, capture.path, edited)
        cmd = np.concatenate((hand.numpy(), capture.keep[:, 6:7]), axis=1)
        if ((cmd[:, :6] < arm.L - 1e-4) | (cmd[:, :6] > arm.U + 1e-4)).any():
            raise SystemExit(f"{kind}: команда руки вне пределов")
        cmds[kind] = cmd
    return cmds


def run_p(sim, io, arm, scene, actions, summary, obs_hash, ep_no, commands, scaled, keep):
    if scaled["P"].tobytes() == scaled["T"].tobytes():
        return dict(success=True, reused="T")
    if scaled["P"].tobytes() == keep.tobytes():
        return dict(success=summary["success"], reused="KEEP")
    tau = scene["tau"]
    arm.episode = ep_no
    ep = collect.run_episode(sim, io, arm, scene["task"], scene["reset_id"],
                             prefix=actions[:tau],
                             fork=dict(tau=tau, hash=obs_hash, a_codec=commands["P"]))
    call = ep["calls"][0]
    k = call["k"]
    if (any(ep[key] != summary[key] for key in ("init_hash", "init_hash_full"))
            or not call["forced"] or call["tau"] != tau or k <= 0
            or not np.array_equal(ep["actions"][:tau], actions[:tau])
            or not np.array_equal(ep["actions"][tau:tau + k], scaled["P"][:k])):
        raise SystemExit(f"{scene['eid']}: раскатка P не соответствует развилке")
    return {key: ep[key] for key in ("success", "steps", "physical", "actions_sha1")}


def run(args):
    import k37_bank as c2bank
    import k37_confirm as kcf
    from k40b_eval_base import Card

    plan = k44.load_plan()
    # Тот же выбор одной спасшей команды на сцену, что в проверке достижимости.
    jobs = {j[0]["case_id"]: j for j in rescue_jobs(plan) if j[-2] in (0, 1)}
    if not jobs:
        raise SystemExit("нет выбранных спасших команд на корне или среднем узле")
    if args.rollout:
        if missing := set(args.rollout) - jobs.keys():
            raise SystemExit(f"нет спасших команд для {sorted(missing)}")
        jobs = {case: jobs[case] for case in args.rollout}
    archive = Path(plan["archive"])
    archived, k36 = kcf.load_plan(str(archive))
    if archived["sha256"] != plan["archive_plan"] or k36["sha1"] != plan["k36_prepare_sha1"]:
        raise SystemExit("архив c2 или подготовка K-36 ≠ плану K-44")
    wanted = {j[0]["eid"] for j in jobs.values()}
    parts = {j[0]["part_c2"] for j in jobs.values()}
    entries = {w["eid"]: dict(part=p, want=w) for p in parts
               for w in kcf.part_wants(archived, k36, p) if w["eid"] in wanted}
    if entries.keys() != wanted:
        raise SystemExit("в архивном плане c2 отсутствуют выбранные сцены")

    card = Card(args.device)
    try:
        card.kcf.check_gpu(card.idx, card.kcf.RES["min_free_gb"])
        card.kcf.bind_device(card.torch, card.idx, card.g)
        sim = card.sim(c2bank.SPACE, c2bank.BANK_DIR)
        source, arm = card.source(k36, k44.SEED)
        io, capture = source["io"], ForkDecoder(arm)
        stem = card.g["uuid"]
        if args.rollout:
            selection = k44.h256("|".join(sorted(jobs)))[:12]
            stem = f"rollout_{stem}_{selection}"
        report = dict(k44_plan=plan["sha256"], archive_plan=archived["sha256"],
                      device_uuid=card.g["uuid"], code_sha256=k44.sha256(__file__),
                      mode="rollout" if args.rollout else "inspect", cases=list(jobs), rows=[])
        out = OUT / f"{stem}.json"
        for case, (scene, row, keep, saved, mu, level, n_exec) in jobs.items():
            actions, summary, obs_hash, ep_no = bind_scene(
                sim, io, capture, archive, scene, entries[scene["eid"]])
            rec = capture.original.last["rec"]
            if (summary["success"] or obs_hash != row["o_tau"] or capture.r != row["r0"]
                    or capture.keep.tobytes() != keep.tobytes()
                    or not np.array_equal(rec["mu"], mu)):
                raise SystemExit(f"{case}: развилка, KEEP или μ ≠ сохранённому K-44")
            exec_keep = io.scale(keep[None])[0]
            if exec_keep.tobytes() != saved[row["r0"]].tobytes():
                raise SystemExit(f"{case}: масштабированный KEEP ≠ сохранённому K-44")
            commands = commands_at_rescue(capture, level, mu[level])
            scaled = {kind: io.scale(cmd[None])[0] for kind, cmd in commands.items()}
            with np.load(k44.scene_paths(scene)[1], allow_pickle=False) as data:
                original_t = data["cmds"][level]
            if (commands["T"].tobytes() != original_t.tobytes()
                    or scaled["T"].tobytes() != saved[level].tobytes()):
                raise SystemExit(f"{case}: T не воспроизвёл спасшую команду побитово")
            if not np.array_equal(scaled["P"][:, 6], exec_keep[:, 6]):
                raise SystemExit(f"{case}: схват P после масштабирования отличается")
            t, p = scaled["T"], scaled["P"]
            result = dict(case_id=case, task=scene["task"], tau=scene["tau"], fork_hash=obs_hash,
                          keep_level=row["r0"], winner_level=level, node=capture.path["path"][level],
                          mu=mu[level], n_exec=n_exec, t_success=True, codec=commands, scaled=scaled,
                          identical=(t.tobytes() == p.tobytes()), rms_t_p=rms(t, p),
                          rms_t_keep=rms(t, exec_keep), rms_p_keep=rms(p, exec_keep),
                          max_abs_t_p=float(np.max(np.abs(t[:, :6] - p[:, :6]))))
            line = (f"t{scene['task']} {case} {LEVELS[level]} "
                    f"RMS T−P {result['rms_t_p']:.6g}, max {result['max_abs_t_p']:.6g}, "
                    f"RMS к KEEP T/P {result['rms_t_keep']:.6g}/{result['rms_p_keep']:.6g}, "
                    f"побитово {'да' if result['identical'] else 'нет'}")
            print(line, flush=True)
            if args.rollout:
                trial = run_p(sim, io, arm, scene, actions, summary, obs_hash, ep_no,
                              commands, scaled, exec_keep)
                result["p_rollout"] = trial
                print(f"  P сохранил спасение: {'да' if trial['success'] else 'нет'}"
                      + (f" (совпадает с {trial['reused']})" if "reused" in trial else ""),
                      flush=True)
            report["rows"].append(result)
            pc.save_json(str(out), k44.jsonable(report))
        print(f"Сцен {len(report['rows'])}. Сохранено {out}")
    finally:
        card.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    parser.add_argument("--rollout", metavar="CASE_ID", nargs="+",
                        help="раскатать P только на перечисленных сценах")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
