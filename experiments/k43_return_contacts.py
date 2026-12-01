#!/usr/bin/env python3
"""Контакты кофеварок на последнем чанке опции и первом чанке T32."""

import numpy as np

import k31_collect as collect
import k36_bank as bank
import k36_protocol as pc
import k43_pilot as pilot
import k43_transfer as transfer
from k42_audit import _SeedIO
from k39_cache import Replay


CASES = ("k33s7_t8_c00058", "k33s7_t8_c00063", "k33s7_t8_c00082")


def geom_labels(inner, first):
    model = inner.sim.model
    names = transfer.OBJECTS
    roots = {int(inner.obj_body_id[names[first]]): "первая",
             int(inner.obj_body_id[names[1 - first]]): "вторая"}
    if transfer.STOVE in inner.obj_body_id:
        roots[int(inner.obj_body_id[transfer.STOVE])] = "плита"
    fingers = set(inner.robots[0].gripper.contact_geoms)
    labels = []
    for geom in range(model.ngeom):
        name = model.geom_id2name(geom) or f"geom#{geom}"
        body = int(model.geom_bodyid[geom])
        while body and body not in roots:
            body = int(model.body_parentid[body])
        role = roots.get(body)
        if role is None:
            role = "схват" if name in fingers else "другая геометрия"
        labels.append((role, name))
    return labels


class ContactWindow:
    """Записывает активные пары геометрий после каждого mj_step."""

    def __init__(self, inner, first):
        self.sim = inner.sim
        self.labels = geom_labels(inner, first)
        self.original_step = self.sim.step
        self.frames = []
        self.sim.step = self.step

    def step(self, *args, **kwargs):
        self.original_step(*args, **kwargs)
        pairs = {}
        data = self.sim.data
        for i in range(data.ncon):
            c = data.contact[i]
            if c.efc_address < 0:
                continue
            a, b = self.labels[c.geom1], self.labels[c.geom2]
            if not any(role in ("первая", "вторая") for role, _ in (a, b)):
                continue
            pair = tuple(sorted((a, b)))
            pairs[pair] = min(pairs.get(pair, float("inf")), float(c.dist))
        self.frames.append(pairs)

    def take(self):
        pairs = {}
        for i, substep in enumerate(self.frames, 1):
            for pair, distance in substep.items():
                r = pairs.setdefault(pair, dict(geoms=pair, first_substep=i, last_substep=i,
                                                n_substeps=0, min_dist_mm=1000 * distance))
                r["last_substep"] = i
                r["n_substeps"] += 1
                r["min_dist_mm"] = min(r["min_dist_mm"], 1000 * distance)
        result = dict(substeps=len(self.frames), pairs=[pairs[k] for k in sorted(pairs)])
        self.frames.clear()
        return result


def contact_worker(conn):
    standard_probe = transfer._probe43
    window = None

    def probe(data):
        nonlocal window
        result = standard_probe(data)
        if "start_contacts" in data:
            inner = transfer._LIVE[0].env.env
            window = ContactWindow(inner, data["start_contacts"])
        if window is not None:
            result["contacts"] = window.take()
        return result

    transfer._probe43 = probe
    transfer._worker43(conn)


class ContactSim(bank.BankSim):
    def probe(self, **kwargs):
        return self._call("probe", kwargs)


def make_sim():
    original = bank._worker
    bank._worker = contact_worker
    try:
        return ContactSim("bank", pilot.SPACE, bank_dir=pilot.BANK_DIR)
    finally:
        bank._worker = original


def window(sim, scene, z, meta):
    first = int(meta["trigger"]["first"])
    second = int(meta["trigger"]["second"])
    last = int(np.flatnonzero(z["c_opt"])[-1])
    start = int(z["c_tau"][last])
    switch = start + int(z["c_k"][last])
    stop = min(switch + pilot.H8, len(z["actions"]))
    if pilot.controller_at(z, switch) != "t32":
        raise SystemExit(f"{scene['case_id']}: после опции нет действий T32")
    rp = Replay(sim, _SeedIO(), scene["task"], scene["pos"])
    init = [rp.ih[0][0], rp.ih[1][0]]
    if init != [meta["summary"][key] for key in ("init_hash", "init_hash_full")]:
        raise SystemExit(f"{scene['case_id']}: начальные хеши ≠ архиву")
    hashes = {int(t): str(h) for t, h in zip(z["c_tau"], z["c_hash"])}
    hashes[int(meta["trigger"]["tau"])] = meta["fork_hash"]
    rows = []
    for obs in range(stop + 1):
        if obs in hashes and collect.obs_hash(rp.obs) != hashes[obs]:
            raise SystemExit(f"{scene['case_id']}: хеш наблюдения {obs} ≠ архиву")
        if obs >= start:
            sample = sim.probe(start_contacts=first) if obs == start else sim.probe()
            if (not np.array_equal(sample["pos"], z["pot_hist"][obs])
                    or not np.array_equal(sample["on"], z["on_hist"][obs])
                    or not np.array_equal(sample["grasp"], z["grasp_hist"][obs])
                    or not np.array_equal(rp.obs["state"][0], z["state_hist"][obs])):
                raise SystemExit(f"{scene['case_id']}: физическое состояние {obs} ≠ архиву")
            act = obs - 1 if obs > start else None
            if act is not None and not sample["contacts"]["substeps"]:
                raise SystemExit(f"{scene['case_id']}: нет подшагов MuJoCo для действия {act}")
            rows.append(dict(observation=obs, action=act,
                             controller=pilot.controller_at(z, act),
                             grip_command=None if act is None else float(z["actions"][act, 6]),
                             on_first=bool(sample["on"][first]), on_second=bool(sample["on"][second]),
                             grasp_first=int(sample["grasp"][first]),
                             grasp_second=int(sample["grasp"][second]),
                             contacts=sample["contacts"]))
        if obs < stop:
            rp.step(z["actions"][obs])
    return dict(case_id=scene["case_id"], return_action=switch,
                success=meta["summary"]["success"], rows=rows)


def main():
    plan = pilot.load_plan(verify=False)
    scenes = {s["case_id"]: s for s in plan["pilot"]}
    sim = make_sim()
    results = []
    try:
        for case in CASES:
            scene = scenes[case]
            base = pilot.read_shard(pilot.shard_path(pilot.eid_of("T32", scene)))
            eid = pilot.eid_of("Transfer", scene)
            job = dict(eid=eid, branch="Transfer", scene=scene)
            _, problems = pilot.check_shard(job, plan, t32=base)
            if problems:
                raise SystemExit(f"{case}: шард Full не прошёл сверку {problems}")
            z, meta = pilot.read_shard(pilot.shard_path(eid))
            result = window(sim, scene, z, meta)
            results.append(result)
            print(f"{case}: первый шаг T32 {result['return_action']}, "
                  f"успех Full {result['success']}", flush=True)
            for r in result["rows"]:
                grip = "—" if r["grip_command"] is None else f"{r['grip_command']:+.3f}"
                print(f"  obs {r['observation']}, действие {r['action']} ({r['controller']}), "
                      f"схват {grip}, удержание {r['grasp_first']}/{r['grasp_second']}, "
                      f"On {int(r['on_first'])}/{int(r['on_second'])}")
                for c in r["contacts"]["pairs"]:
                    a, b = (f"{role}/{name}" for role, name in c["geoms"])
                    print(f"    {a} ↔ {b}, подшаги {c['first_substep']}–{c['last_substep']}, "
                          f"активных {c['n_substeps']}/{r['contacts']['substeps']}")
    finally:
        sim.close()
    path = pilot.ROOT / "short" / "diag_return_contacts.json"
    pc.save_json(str(path), dict(pilot_plan=plan["sha256"], cases=results))
    print(f"Сохранено {path}")


if __name__ == "__main__":
    main()
