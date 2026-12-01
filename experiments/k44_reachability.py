#!/usr/bin/env python3
"""Подгоняет T и P к успешным командам K-44 при фиксированном уровне T32."""

import argparse
from pathlib import Path
import socket

import numpy as np

import k32_operator as operator
import k36_protocol as pc
import k44_level as k44
from k31_readout import LEVELS
from k45_generator_probe import ForkDecoder, bind_scene, rms


OUT = k44.OUT / "reachability"
EXP = "k44-keep-reachability-v2"
FD_STEP = 1e-3
MAX_ITER = 80
BUDGET_TOL = 1e-5
LEAF_TOL = 2e-6


def winning_target(row, scaled):
    """При нескольких спасениях выбирает ближайшую к KEEP исполненную команду."""
    keep = scaled[row["r0"]]
    runs = {run["r"]: run for run in row["runs"]}
    candidates = []
    for level, success in enumerate(row["Y"]):
        if not success:
            continue
        twin = row["same_as"][level]
        run = runs[level if twin is None else twin]
        executed = min(k44.H8, int(run["steps"]) - row["tau"])
        if executed <= 0 or run["success"] is not True:
            raise SystemExit(f"{row['eid']}: успешная ветвь не исполнила команду")
        distance = rms(keep[:executed], scaled[level, :executed])
        candidates.append((distance, level, executed))
    return min(candidates) if candidates else None


def rescue_jobs(plan):
    if problems := k44.ledgers_problems(plan):
        raise SystemExit("K-44: " + "; ".join(problems[:4]))
    jobs = []
    for scene in plan["pilot"]:
        if not scene["active"] or scene["t32_success"]:
            continue
        jp, npz = k44.scene_paths(scene)
        row = pc.load_json(jp)
        if problems := k44.scene_problems(row, scene, plan):
            raise SystemExit(f"{scene['eid']}: {problems}")
        with np.load(npz, allow_pickle=False) as data:
            scaled, keep, mu = data["scaled"], data["keep"], data["mu"]
        target = winning_target(row, scaled)
        if target is not None:
            error, level, n_exec = target
            if error == 0 or not np.array_equal(scaled[level, :, 6], scaled[row["r0"], :, 6]):
                raise SystemExit(f"{scene['eid']}: неверная успешная альтернатива")
            jobs.append((scene, row, keep, scaled, mu, level, n_exec))
    return jobs


class OperatorsAtKeep:
    """Операторы T/P с общей базой T32 и общей дополнительной нормировкой."""

    def __init__(self, fork):
        self.arm, self.keep, self.path = fork.arm, fork.keep, fork.path
        self.features, self.r0 = fork.features, fork.r
        rec = fork.original.last["rec"]
        self.q0 = np.tanh(fork.eta.astype(np.float64))
        with self.arm.torch.no_grad():
            self.ref = self.arm.dec(self.features)
        self.keep_latent = (self.arm.torch.as_tensor(rec["Z0"][:k44.H8]) / self.arm.half
                            + self.arm.torch.as_tensor(rec["Du"]))
        self.keep_tanh = self.keep_latent.tanh()

    def node_scale(self, level):
        return operator.ALPHA / float(self.path["c"][level])

    def edited(self, level, q):
        e = (self.node_scale(level) * q).astype(np.float32)
        out = self.arm.E["edited"](self.arm.dec, self.features, self.ref, [LEVELS[level]],
                                   [self.path["path"][level]], e[None])
        return out["Zhat"][0, :k44.H8].detach().float().cpu()

    def commands(self, level, q0):
        """q = tanh(η) в [-1, 1]; правка P опирается на тот же KEEP, что и T."""
        baseline = self.edited(level, q0)
        weight = self.path["w"][level][:k44.H8, None]
        scale = self.node_scale(level)
        keep_arm = self.arm.torch.as_tensor(self.keep[:, :6])

        def command(kind, q):
            if np.array_equal(q, q0):
                return self.keep.copy()
            delta = ((self.edited(level, q) - baseline) / self.arm.half if kind == "T"
                     else weight * (scale * (q - q0)))
            limited, _ = operator.limit(self.arm.torch, delta)
            arm = keep_arm + self.arm.half * ((self.keep_latent + limited).tanh() - self.keep_tanh)
            np_arm = np.clip(arm.numpy(), self.arm.L, self.arm.U)
            result = self.keep.copy()
            result[:, :6] = np_arm
            return result

        return command

    def leaf_check(self, io):
        q0 = self.q0 if self.r0 == 2 else np.zeros(6)
        command = self.commands(2, q0)
        errors = []
        for axis in np.eye(6):
            for sign in (-1, 1):
                q = np.clip(q0 + sign * 0.25 * axis, -1.0, 1.0)
                scaled = io.scale(np.stack([command(kind, q) for kind in ("T", "P")]))
                errors.append(float(np.max(np.abs(scaled[0] - scaled[1]))))
        return max(errors)


def fit(command, io, kind, q0, target):
    """Ошибка на префиксе цели, общий предел RMS на префиксе и всём чанке."""
    from scipy.optimize import minimize

    keep = command(kind, q0)
    scaled_keep = io.scale(keep[None])[0]
    n_exec = len(target)
    budget = rms(scaled_keep[:n_exec], target)
    best = dict(q=q0.copy(), codec=keep, scaled=scaled_keep, error_ratio=1.0,
                shift_ratio=0.0, full_shift_ratio=0.0)
    last_q, last = None, None

    def evaluate(q):
        nonlocal best, last_q, last
        if last_q is not None and np.array_equal(q, last_q):
            return last
        cmd = command(kind, q)
        scaled = io.scale(cmd[None])[0]
        error = rms(scaled[:n_exec], target) / budget
        shift = rms(scaled_keep[:n_exec], scaled[:n_exec]) / budget
        full_shift = rms(scaled_keep, scaled) / budget if n_exec < len(keep) else shift
        last_q, last = q.copy(), (error, shift, full_shift)
        if max(shift, full_shift) <= 1 + BUDGET_TOL and error < best["error_ratio"]:
            best = dict(q=q.copy(), codec=cmd, scaled=scaled, error_ratio=error,
                        shift_ratio=shift, full_shift_ratio=full_shift)
        return last

    def budget_slack(q):
        _, shift, full_shift = evaluate(q)
        if n_exec < len(keep):
            return np.array([1 - shift, 1 - full_shift])
        return 1 - shift

    linear_columns = []
    for axis in np.eye(6):
        hi = np.clip(q0 + FD_STEP * axis, -1, 1)
        lo = np.clip(q0 - FD_STEP * axis, -1, 1)
        ends = io.scale(np.stack([command(kind, hi), command(kind, lo)]))
        linear_columns.append(((ends[0, :n_exec, :6] - ends[1, :n_exec, :6])
                               / np.linalg.norm(hi - lo)).ravel())
    offset = np.linalg.lstsq(np.stack(linear_columns, axis=1),
                             (target[:, :6] - scaled_keep[:n_exec, :6]).ravel(),
                             rcond=1e-3)[0]
    attempts = []
    for start in (q0, np.clip(q0 + offset, -1, 1)):
        result = minimize(lambda q: evaluate(q)[0] ** 2, start, method="SLSQP",
                          bounds=[(-1.0, 1.0)] * 6,
                          constraints=[dict(type="ineq", fun=budget_slack)],
                          options=dict(eps=FD_STEP, maxiter=MAX_ITER, ftol=1e-7))
        evaluate(result.x)
        attempts.append(dict(converged=bool(result.success), status=int(result.status),
                             iterations=int(result.nit)))
    if not np.array_equal(best["scaled"][:, 6], scaled_keep[:, 6]):
        raise SystemExit(f"{kind}: схват изменился при подгонке")
    base = scaled_keep[:n_exec, :6].astype(np.float64)
    desired = (target[:, :6] - base).ravel()
    actual = (best["scaled"][:n_exec, :6] - base).ravel()
    cosine = None
    if best["shift_ratio"] > 0:
        cosine = float(np.clip((actual @ desired) /
                               (np.linalg.norm(actual) * np.linalg.norm(desired)), -1, 1))
    best.update(error_rms=budget * best["error_ratio"], shift_rms=budget * best["shift_ratio"],
                full_shift_rms=budget * best["full_shift_ratio"],
                budget_rms=budget, target_direction_cosine=cosine, optimizer=attempts)
    return best


def run(device):
    import k37_bank as c2bank
    import k37_confirm as kcf
    from k40b_eval_base import Card

    plan = k44.load_plan()
    jobs = rescue_jobs(plan)
    if not jobs:
        raise SystemExit("в K-44 нет спасений для подгонки")
    archive = Path(plan["archive"])
    archived, k36 = kcf.load_plan(str(archive))
    if archived["sha256"] != plan["archive_plan"] or k36["sha1"] != plan["k36_prepare_sha1"]:
        raise SystemExit("архив c2 или подготовка K-36 ≠ плану K-44")
    wanted = {scene["eid"] for scene, *_ in jobs}
    parts = {scene["part_c2"] for scene, *_ in jobs}
    entries = {w["eid"]: dict(part=p, want=w) for p in parts
               for w in kcf.part_wants(archived, k36, p) if w["eid"] in wanted}
    if entries.keys() != wanted:
        raise SystemExit("в архивном плане c2 отсутствуют выбранные сцены")
    card = Card(device)
    rows = []
    try:
        card.kcf.check_gpu(card.idx, card.kcf.RES["min_free_gb"])
        card.kcf.bind_device(card.torch, card.idx, card.g)
        sim = card.sim(c2bank.SPACE, c2bank.BANK_DIR)
        source, arm = card.source(k36, k44.SEED)
        io, capture = source["io"], ForkDecoder(arm)
        print("задача сцена tau KEEP/цель шагов RMS KEEP→цель | "
              "T ошибка/сдвиг_префикс/сдвиг_весь | P ошибка/сдвиг_префикс/сдвиг_весь",
              flush=True)
        for scene, row, keep, scaled, mu, level, n_exec in jobs:
            eid = scene["eid"]
            _, outcome, obs_hash, _ = bind_scene(sim, io, capture, archive, scene, entries[eid])
            if (outcome["success"] or obs_hash != row["o_tau"] or capture.r != row["r0"]
                    or not np.array_equal(capture.keep, keep)
                    or not np.array_equal(capture.eta, mu[capture.r])
                    or not np.array_equal(io.scale(keep[None])[0], scaled[capture.r])):
                raise SystemExit(f"{eid}: развилка или KEEP ≠ сохранённому K-44")
            operators = OperatorsAtKeep(capture)
            leaf_error = operators.leaf_check(io)
            if leaf_error > LEAF_TOL:
                raise SystemExit(f"{eid}: T/P расходятся на листе (max abs {leaf_error:.4g})")
            command = operators.commands(capture.r, operators.q0)
            for kind in ("T", "P"):
                if command(kind, operators.q0).tobytes() != keep.tobytes():
                    raise SystemExit(f"{eid}: нулевая правка {kind} изменила KEEP")
            fits = {kind: fit(command, io, kind, operators.q0, scaled[level, :n_exec])
                    for kind in ("T", "P")}
            rows.append(dict(scene=scene, fork_hash=obs_hash, keep_level=capture.r,
                             winner_level=level, n_exec=n_exec, q_keep=operators.q0,
                             target_scaled=scaled[level, :n_exec], leaf_max_abs=leaf_error,
                             keep_scaled=scaled[capture.r], fits=fits))
            formatted = []
            for kind, f in fits.items():
                flag = "" if any(a["converged"] for a in f["optimizer"]) else " *"
                formatted.append(f"{kind} {f['error_rms']:.6f}/{f['shift_rms']:.6f}"
                                 f"/{f['full_shift_rms']:.6f}{flag}")
            print(f"t{scene['task']} {scene['case_id']} {scene['tau']} "
                  f"{LEVELS[capture.r]}/{LEVELS[level]} {n_exec} "
                  f"{fits['T']['budget_rms']:.6f} | " + " | ".join(formatted), flush=True)
        out = OUT / f"{card.g['uuid']}.json"
        report = dict(protocol=EXP, host=socket.gethostname(), device_uuid=card.g["uuid"],
                      k44_plan=plan["sha256"], archive_plan=archived["sha256"],
                      code_sha256=k44.sha256(__file__), optimizer=dict(
                          fd_step=FD_STEP, max_iter=MAX_ITER, budget_tol=BUDGET_TOL),
                      rows=rows)
        pc.save_json(str(out), k44.jsonable(report))
        if any(not any(a["converged"] for a in f["optimizer"])
               for r in rows for f in r["fits"].values()):
            print("* Решатель не подтвердил сходимость. Показана лучшая допустимая команда.")
        print(f"Сцен {len(rows)}, максимум |T−P| на листе "
              f"{max(r['leaf_max_abs'] for r in rows):.3g}. Сохранено {out}")
    finally:
        card.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    run(args.device)


if __name__ == "__main__":
    main()
