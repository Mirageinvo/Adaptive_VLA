#!/usr/bin/env python3
"""CALVIN SFT trainer of the continuous one-pass models (port of experiments/k21_train.py
@ 1ba5051 with the K-23/K-25/K-26 substitutions: builder by mode with seed = S, data queue
seeded by S, 1000 warmup + 8000 main updates without extension, K-21 train panel).

Models (all from the same pinned BAR source, CALVIN step 10000):
  flat24          K-21 flat24
  parents24       K-22 (K-23 = its seed-1 run)
  parents_cond24  K-25 (readout cond1)
  parents_attn24  K-26 (visual router)

Regime (K-21, section 8): warmup 1000 updates, new modules only, AdamW lr 3e-4; main: separate
AdamW (expert 2e-5, LoRA 1e-5, new 1e-4), linear warm-up 200, cosine to 0.1 lr at 16000, budget
8000; validation every 500 (including 0); best = minimum weighted L on val_rows (earlier on ties).
Effective batch 32, wd 0.01, clip 1.0; sources 3 expert : 1 teacher; row weights: tasks equal ->
episodes equal -> rows equal. Loss: L1 arm (valid positions) + 0.1 BCE gripper.

Modes:
  real-check --mode M        layer check against BAR _shared_attention_forward, forward/backward +
                             AdamW step (lr 0) per microbatch, gradients, bounds, counters
  fitcheck --mode M          128 fixed train rows, 500 updates at 3x lr: arm L1 down >= 4x, below the
                             constant prediction, gripper >= 95%; re-creation reproduces init weights
  train --mode M --seed S    resumable (resume.pt every 250 updates, best.pt at each improvement)
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

MODES = ("flat24", "parents24", "parents_cond24", "parents_attn24")
SEEDS = (0, 1)
EFF_BATCH = 32
WARM_UPDATES, WARM_LR = 1000, 3e-4
MAIN_UPDATES, MAIN_MAX = 8000, 16000
LR = dict(expert=2e-5, lora=1e-5, new=1e-4)
MAIN_WARM, LR_FLOOR = 200, 0.1
WD, CLIP = 0.01, 1.0
EVAL_EVERY = 500
SAVE_EVERY = 250
TEACHER_EVERY = 4
PANEL_N, PANEL_SEED = 256, 5
FIT_N, FIT_UPDATES = 128, 500
FIT_RATIO, FIT_GRIP = 4.0, 0.95
REL_TOL_BAR = 1e-3
ACTIVE = {"flat24": [16] * 24, "parents24": [4] * 8 + [12] * 8 + [28] * 8}
ACTIVE["parents_cond24"] = ACTIVE["parents_attn24"] = ACTIVE["parents24"]
CODE_DEPS = ("calvin_k21_train.py", "calvin_k21_data.py", "calvin_k21_model.py", "calvin_k21_tree.py",
             "calvin_k22_model.py", "calvin_k25_model.py", "calvin_k25_readout.py",
             "calvin_k26_model.py", "calvin_k26_attention.py", "calvin_teacher.py", "calvin_common.py")


def sha(p):
    return hashlib.sha1(open(p, "rb").read()).hexdigest()


def run_contract(mode, seed, a, D):
    """Everything that defines a run; checked on every resume."""
    return dict(mode=mode, seed=seed, micro=a.micro, dtype=a.dtype,
                prep_id=D["prep_report"]["prep_id"], eff_batch=EFF_BATCH, wd=WD, clip=CLIP,
                teacher_every=TEACHER_EVERY, warm_updates=WARM_UPDATES, warm_lr=WARM_LR, lr=LR,
                main_updates=MAIN_UPDATES, main_max_scheduler=MAIN_MAX, extension=False,
                main_warm=MAIN_WARM, lr_floor=LR_FLOOR, eval_every=EVAL_EVERY, panel_n=PANEL_N,
                checkpoint=True, backend="math",
                code={f: sha(os.path.join(HERE, f)) for f in CODE_DEPS})


def row_weights(task, episode):
    task, episode = np.asarray(task), np.asarray(episode)
    w = np.zeros(len(task))
    for t in np.unique(task):
        mt = task == t
        eps = np.unique(episode[mt])
        for e in eps:
            me = mt & (episode == e)
            w[me] = 1.0 / (len(eps) * me.sum())
    return w * len(w) / max(w.sum(), 1e-300)


def schedule(D, n_updates, micro, seed, start=0):
    """Fixed queue: for update u - source and microbatch rows (expert: train rows by weight;
    teacher: indices into the teacher set). Independent of micro and of resumption."""
    tr = np.asarray(D["train_rows"])
    if "_p_train" not in D:
        w = row_weights(D["task"][tr], D["episode"][tr])
        D["_p_train"] = w / w.sum()
    p = D["_p_train"]
    acc = EFF_BATCH // micro
    out = []
    for u in range(start, n_updates):
        g = np.random.default_rng([seed, 7, u])
        if u % TEACHER_EVERY == TEACHER_EVERY - 1:
            idx = g.integers(0, len(D["teacher_rows"]), EFF_BATCH)
            out.append(("teacher", idx.reshape(acc, micro)))
        else:
            idx = g.choice(len(tr), EFF_BATCH, replace=True, p=p)
            out.append(("expert", tr[idx].reshape(acc, micro)))
    return out


def lr_main(u, base):
    if u < MAIN_WARM:
        return base * (u + 1) / MAIN_WARM
    t = (u - MAIN_WARM) / max(MAIN_MAX - MAIN_WARM, 1)
    return base * (LR_FLOOR + (1 - LR_FLOOR) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))


# --- model -----------------------------------------------------------------------------
def build_module(torch, mode, m, D, seed, checkpoint=True):
    L, U, mu, sd = D["L"], D["U"], D["state_mean"], D["state_std"]
    if mode == "flat24":
        import calvin_k21_model as km
        return km.build(torch)["K21"](m, "flat24", L, U, mu, sd, checkpoint=checkpoint, seed=seed)
    if mode == "parents24":
        import calvin_k22_model as k22
        return k22.build(torch)["K22"](m, L, U, mu, sd, checkpoint=checkpoint, seed=seed)
    if mode == "parents_cond24":
        import calvin_k25_model as k25
        return k25.build(torch)["K25"](m, L, U, mu, sd, checkpoint=checkpoint, seed=seed,
                                       readout_mode="cond")
    if mode == "parents_attn24":
        import calvin_k26_model as k26
        return k26.build(torch)["make"](mode, m, L, U, mu, sd, checkpoint=checkpoint, seed=seed)
    raise SystemExit(f"unknown mode {mode!r}")


def make_model(torch, mode, D, dev, seed, dtype, checkpoint=True):
    import calvin_k21_data as d
    bar = d.load_bar(dev, D, dtype)
    m = bar["model"]
    m.action_expert.float()
    return build_module(torch, mode, m, D, seed, checkpoint).to(dev), bar


def trainable_state(mod):
    """Only trainable and new tensors (without the frozen BAR)."""
    keep = {}
    for n, p in mod.named_parameters():
        if p.requires_grad or not n.startswith("bar.") or n.endswith((".A", ".B")):
            keep[n] = p.detach().cpu().clone()
    for n, b in mod.named_buffers():
        if not n.startswith("bar."):
            keep[n] = b.detach().cpu().clone()
    for n, p in mod.bar.action_expert.named_parameters():
        keep[f"bar.action_expert.{n}"] = p.detach().cpu().clone()
    return keep


def state_hash(st):
    h = hashlib.sha1()
    for k in sorted(st):
        h.update(k.encode())
        h.update(np.ascontiguousarray(st[k].float().numpy()).tobytes())
    return h.hexdigest()


def set_phase(mod, phase):
    for k, v in mod.groups_all.items():
        on = (k == "new") or phase == "main"
        for p in v:
            p.requires_grad_(on)


def make_opt(torch, mod, phase):
    gr = mod.groups_all
    if phase == "warmup":
        return torch.optim.AdamW([dict(params=gr["new"], lr=WARM_LR, name="new", base=WARM_LR)],
                                 weight_decay=WD)
    return torch.optim.AdamW([dict(params=gr[k], lr=LR[k], name=k, base=LR[k])
                              for k in ("expert", "lora", "new")], weight_decay=WD)


def run_micro(torch, km, mod, bar, D, rows, src, dev, dt):
    import calvin_k21_data as d
    if src == "teacher":
        batch, po, st, tgt, val = d.make_batch(D, D["teacher_rows"][rows], bar, dev, teacher_idx=rows)
    else:
        batch, po, st, tgt, val = d.make_batch(D, rows, bar, dev)
    with torch.autocast("cuda", dtype=dt, enabled=dev.type == "cuda"):
        out = mod(batch, po, st)
        loss, l1, bce = km.loss_fn(torch, out, tgt, val)
    return out, loss, l1, bce, tgt, val


def evaluate(torch, km, mod, bar, D, rows, dev, dt, micro, weights=None, tree_diag=False):
    """Metrics on expert rows: L, arm L1 over 30 / first 12 (executed) positions, gripper accuracy;
    weighted and plain; per task; saturation; tree intervals and leaf masses."""
    mod.eval()
    rows = np.asarray(rows)
    L_, l1s, l1n, gacc, sat, roots, leafm = [], [], [], [], [], [], []
    Lt = torch.as_tensor(D["L"], device=dev)
    Ut = torch.as_tensor(D["U"], device=dev)
    with torch.no_grad():
        for s0 in range(0, len(rows), micro):
            r = rows[s0:s0 + micro]
            out, loss, l1, bce, tgt, val = run_micro(torch, km, mod, bar, D, r, "expert", dev, dt)
            if not (torch.isfinite(loss).all() and torch.isfinite(out["arm"]).all()):
                raise SystemExit("non-finite validation")
            v = val.float()
            e = (out["arm"].float() - tgt[..., :6]).abs().mean(-1)
            L_.append(loss.float().cpu().numpy())
            l1s.append(((e * v).sum(1) / v.sum(1)).cpu().numpy())
            vn = v[:, :12]
            l1n.append(((e[:, :12] * vn).sum(1) / vn.sum(1).clamp_min(1)).cpu().numpy())
            g = ((out["grip_logit"] > 0) == (tgt[..., 6] > 0)).float()
            gacc.append(((g * v).sum(1) / v.sum(1)).cpu().numpy())
            near = ((out["arm"] - Lt).abs() < 0.01 * (Ut - Lt)) | ((Ut - out["arm"]).abs() < 0.01 * (Ut - Lt))
            sat.append(near.float().mean((1, 2)).cpu().numpy())
            if tree_diag and "root" in out:
                roots.append((out["root"][..., 1] - out["root"][..., 0]).float().cpu().numpy())
                leafm.append(out["weights"].sum(1).float().cpu().numpy())
    w = np.ones(len(rows)) if weights is None else np.asarray(weights)

    def wm(x):
        x = np.concatenate(x)
        return float((x * w).sum() / w.sum()), float(x.mean())
    res = dict(L=wm(L_), l1_arm_30=wm(l1s), l1_arm_12=wm(l1n), grip_acc=wm(gacc), saturation=wm(sat))
    task = D["task"][rows]
    Lc = np.concatenate(L_)
    res["per_task_L"] = {str(t): float(Lc[task == t].mean()) for t in np.unique(task)}
    if roots:
        import calvin_k21_tree as kt
        R, LM = np.concatenate(roots), np.concatenate(leafm)
        res["tree"] = dict(root_durations_q=np.percentile(R, [5, 25, 50, 75, 95], 0).tolist(),
                           root_dev_from_uniform=float(np.abs(R - kt.T / 4).mean()),
                           leaf_mass_mean=LM.mean(0).tolist(),
                           leaves_mass_lt_0_1=float((LM < 0.1).sum(1).mean()))
    mod.train()
    return res


def grad_norms(mod):
    out = {}
    for k, v in mod.groups_all.items():
        gs = [p.grad.float() for p in v if p.grad is not None]
        out[k] = float(np.sqrt(sum(float((g ** 2).sum()) for g in gs))) if gs else 0.0
    ae = mod.bar.action_expert.layers
    for i in (0, 23):
        g = ae[i].self_attn.q_proj.weight.grad
        out[f"expert_layer{i + 1}"] = float(g.norm()) if g is not None else 0.0
    return out


class Trainer:
    def __init__(self, torch, a, D, mode, seed, outdir):
        import calvin_k21_model as km
        self.torch, self.km, self.a, self.D = torch, km, a, D
        self.mode, self.seed, self.tag = mode, seed, f"{mode}_s{seed}"
        self.dev = torch.device(a.device)
        self.dt = getattr(torch, a.dtype)
        self.dir = outdir
        os.makedirs(self.dir, exist_ok=True)
        self.state_path = os.path.join(self.dir, "resume.pt")
        self.mod, self.bar = make_model(torch, mode, D, self.dev, seed, a.dtype)
        self.mod.groups_all = self.mod.groups()
        self.init_hash = state_hash(trainable_state(self.mod))
        vr = np.asarray(D["val_rows"])
        self.val_rows = vr
        self.val_w = row_weights(D["task"][vr], D["episode"][vr])
        tr = np.asarray(D["train_rows"])
        pw = row_weights(D["task"][tr], D["episode"][tr])
        self.panel = np.sort(np.random.default_rng(PANEL_SEED).choice(tr, PANEL_N, replace=False,
                                                                       p=pw / pw.sum()))
        self.st = dict(phase="warmup", u=0, curve=[], best=None, limit=MAIN_UPDATES,
                       init_hash=self.init_hash, acc={})

    def config(self):
        return run_contract(self.mode, self.seed, self.a, self.D)

    def save(self, opt):
        torch = self.torch
        st = dict(self.st, weights=trainable_state(self.mod), opt=opt.state_dict(),
                  rng=torch.random.get_rng_state(), config=self.config())
        torch.save(st, self.state_path + ".tmp")
        os.replace(self.state_path + ".tmp", self.state_path)
        json.dump(dict(phase=self.st["phase"], u=self.st["u"], best=self.st["best"],
                       time=time.strftime("%Y-%m-%d %H:%M:%S")),
                  open(os.path.join(self.dir, "progress.json"), "w"))

    def load(self):
        torch = self.torch
        if not os.path.exists(self.state_path):
            return None
        st = torch.load(self.state_path, map_location="cpu", weights_only=False)
        if st["config"] != self.config():
            diff = sorted(k for k in set(st["config"]) | set(self.config())
                          if st["config"].get(k) != self.config().get(k))
            raise SystemExit(f"{self.state_path}: different configuration {diff}")
        if st["init_hash"] != self.init_hash:
            raise SystemExit("initial weights != pinned")
        own = dict(self.mod.named_parameters())
        own.update(dict(self.mod.named_buffers()))
        with torch.no_grad():
            for k, v in st["weights"].items():
                own[k].copy_(v.to(own[k].device, own[k].dtype))
        torch.random.set_rng_state(st["rng"])
        opt_state = st.pop("opt")
        for k in ("weights", "rng", "config"):
            st.pop(k)
        self.st = st
        print(f"  {self.tag}: resume - phase {st['phase']}, update {st['u']}", flush=True)
        return opt_state

    def check(self, opt, u):
        a = self.a
        t0 = time.time()
        val = evaluate(self.torch, self.km, self.mod, self.bar, self.D, self.val_rows, self.dev, self.dt,
                       a.eval_micro, self.val_w, tree_diag=self.mode != "flat24")
        pan = evaluate(self.torch, self.km, self.mod, self.bar, self.D, self.panel, self.dev, self.dt,
                       a.eval_micro)
        tr = {k: {kk: vv / v["n"] for kk, vv in v.items() if kk != "n"}
              for k, v in self.st["acc"].items() if v.get("n")}
        self.st["acc"] = {}
        rec = dict(update=u, val=val, panel=pan, train=tr, grad=self.st.get("last_grad"),
                   seconds=time.time() - t0)
        self.st["curve"].append(rec)
        v = val["L"][0]
        st = trainable_state(self.mod)
        snap = dict(weights=st, update=u, val_L=v, config=self.config(),
                    init_hash=self.init_hash, weights_hash=state_hash(st))
        # Closed-loop probe snapshots every val check (for rollout selection vs holdout-best).
        sp = os.path.join(self.dir, f"snap_{u}.pt")
        self.torch.save(snap, sp + ".tmp")
        os.replace(sp + ".tmp", sp)
        if self.st["best"] is None or v < self.st["best"][1]:
            self.st["best"] = (u, v)
            p = os.path.join(self.dir, "best.pt")
            self.torch.save(snap, p + ".tmp")
            os.replace(p + ".tmp", p)
        json.dump(self.st["curve"], open(os.path.join(self.dir, "curve.json"), "w"), indent=1, default=float)
        print(f"  {self.tag} main {u}: val L {v:.4f} (arm-30 {val['l1_arm_30'][0]:.4f}, -12 "
              f"{val['l1_arm_12'][0]:.4f}, grip {100 * val['grip_acc'][0]:.1f}%), panel train L "
              f"{pan['L'][0]:.4f}; best {self.st['best']}; check {rec['seconds']:.0f} s", flush=True)

    def run(self, until_main):
        torch = self.torch
        opt_state = self.load()
        phase = self.st["phase"]
        set_phase(self.mod, phase)
        opt = make_opt(torch, self.mod, phase)
        if opt_state is not None:
            opt.load_state_dict(opt_state)
        t_start, n_seen = time.time(), 0
        while True:
            phase = self.st["phase"]
            if phase == "warmup" and self.st["u"] >= WARM_UPDATES:
                self.st.update(phase="main", u=0)
                set_phase(self.mod, "main")
                opt = make_opt(torch, self.mod, "main")
                print(f"  {self.tag}: warmup done -> main (new optimizer)", flush=True)
                self.check(opt, 0)
                self.save(opt)
                continue
            if phase == "main" and self.st["u"] >= until_main:
                break
            u = self.st["u"]
            if phase == "main":
                for gr in opt.param_groups:
                    gr["lr"] = lr_main(u, gr["base"])
                src, idx = schedule(self.D, WARM_UPDATES + u + 1, self.a.micro, self.seed,
                                    start=WARM_UPDATES + u)[0]
            else:
                src, idx = schedule(self.D, u + 1, self.a.micro, self.seed, start=u)[0]
            opt.zero_grad(set_to_none=True)
            accd = self.st["acc"].setdefault(src, {})
            for rows in idx:
                out, loss, l1, bce, tgt, val = run_micro(torch, self.km, self.mod, self.bar, self.D, rows,
                                                         src, self.dev, self.dt)
                lm = loss.mean() / len(idx)
                if not bool(torch.isfinite(lm)):
                    raise SystemExit(f"{self.tag}: non-finite loss")
                lm.backward()
                for k, x in (("L", loss), ("l1", l1), ("bce", bce)):
                    accd[k] = accd.get(k, 0.0) + float(x.mean()) / len(idx)
                n_seen += len(rows)
            accd["n"] = accd.get("n", 0) + 1
            gn = torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], CLIP)
            if not bool(torch.isfinite(gn)):
                raise SystemExit(f"{self.tag}: non-finite gradient")
            if (u + 1) % EVAL_EVERY == 0 or u < 2:
                self.st["last_grad"] = dict(grad_norms(self.mod), total=float(gn))
            opt.step()
            self.st["u"] = u + 1
            if self.st["u"] in (20, 100):
                el = time.time() - t_start
                mem = torch.cuda.max_memory_allocated(self.dev) / 2 ** 30 if self.dev.type == "cuda" else 0
                rate = n_seen / max(el, 1e-9)
                left = (WARM_UPDATES - self.st["u"] if phase == "warmup" else 0) + until_main - \
                    (self.st["u"] if phase == "main" else 0)
                print(f"  {self.tag} ({phase} {self.st['u']}): {rate:.1f} rows/s, memory {mem:.1f} GB; "
                      f"~{left * EFF_BATCH / rate / 3600:.1f} h to {until_main} main updates (no checks)",
                      flush=True)
            if phase == "main" and self.st["u"] % EVAL_EVERY == 0:
                self.check(opt, self.st["u"])
            if self.st["u"] % SAVE_EVERY == 0:
                self.save(opt)
        self.save(opt)
        return self.st


# --- fitcheck ----------------------------------------------------------------------------
def fit_rows(D, n=FIT_N, seed=9):
    """128 train rows: with gripper switches, with rotations, the rest."""
    tr = np.asarray(D["train_rows"])
    act = D["act"][tr]
    sw = (np.sign(act[:, 1:, 6]) != np.sign(act[:, :-1, 6])).any(1)
    rot = np.abs(act[..., 3:6]).max((1, 2))
    rng = np.random.default_rng(seed)
    a = rng.choice(tr[sw], min(n // 4, sw.sum()), replace=False)
    b = rng.choice(tr[np.argsort(-rot)[:4000]], n // 4, replace=False)
    rest = np.setdiff1d(tr, np.r_[a, b])
    c = rng.choice(rest, n - len(np.unique(np.r_[a, b])), replace=False)
    return np.sort(np.unique(np.r_[a, b, c]))[:n]


def fitcheck(torch, a, D):
    import calvin_k21_model as km
    rows = fit_rows(D)
    out_dir = os.path.join(a.out, f"fitcheck_{a.mode}")
    T = Trainer(torch, a, D, a.mode, 0, out_dir)
    set_phase(T.mod, "main")
    opt = make_opt(torch, T.mod, "main")
    for g in opt.param_groups:
        g["lr"] = g["base"] * 3
    dev, dt = T.dev, T.dt
    act = D["act"][rows]
    const = float(np.abs(act[..., :6] - act[..., :6].mean(0)).mean())
    ev0 = evaluate(torch, km, T.mod, T.bar, D, rows, dev, dt, a.eval_micro)
    curve = [dict(update=0, l1=ev0["l1_arm_30"][1], grip=ev0["grip_acc"][1])]
    print(f"  fitcheck {a.mode} 0: arm L1 {curve[0]['l1']:.4f} (constant {const:.4f}), grip "
          f"{100 * curve[0]['grip']:.1f}%", flush=True)
    rng = np.random.default_rng(3)
    t0 = time.time()
    for u in range(1, FIT_UPDATES + 1):
        idx = rng.choice(len(rows), EFF_BATCH, replace=False).reshape(-1, a.micro)
        opt.zero_grad(set_to_none=True)
        for r in idx:
            out, loss, l1, bce, tgt, val = run_micro(torch, km, T.mod, T.bar, D, rows[r], "expert", dev, dt)
            (loss.mean() / len(idx)).backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], CLIP)
        opt.step()
        if u % 100 == 0:
            ev = evaluate(torch, km, T.mod, T.bar, D, rows, dev, dt, a.eval_micro)
            curve.append(dict(update=u, l1=ev["l1_arm_30"][1], grip=ev["grip_acc"][1],
                              seconds=time.time() - t0))
            print(f"  fitcheck {a.mode} {u}: arm L1 {ev['l1_arm_30'][1]:.4f} (start {curve[0]['l1']:.4f}, "
                  f"constant {const:.4f}), grip {100 * ev['grip_acc'][1]:.1f}%; {time.time() - t0:.0f} s",
                  flush=True)
    fin = curve[-1]
    ok = fin["l1"] <= curve[0]["l1"] / FIT_RATIO and fin["l1"] < const and fin["grip"] >= FIT_GRIP
    init_hash = T.init_hash
    del T, opt
    torch.cuda.empty_cache()
    T2 = Trainer(torch, a, D, a.mode, 0, out_dir + "_reinit")
    same = T2.init_hash == init_hash
    del T2
    torch.cuda.empty_cache()
    rep = dict(mode=a.mode, rows=rows.tolist(), curve=curve, constant_l1=const, ok=ok,
               reinit_same_init=same, criteria=dict(ratio=FIT_RATIO, grip=FIT_GRIP, updates=FIT_UPDATES,
                                                    lr_mult=3),
               contract=run_contract(a.mode, 0, a, D))
    json.dump(rep, open(os.path.join(a.out, f"fitcheck_{a.mode}.json"), "w"), indent=1, default=float)
    print(f"  fitcheck {a.mode}: {'PASSED' if ok else 'FAILED'}; init weights after re-creation "
          f"{'equal' if same else 'DIFFERENT'}", flush=True)
    return 0 if (ok and same) else 3


# --- real-check --------------------------------------------------------------------------
def real_check(torch, a, D):
    import calvin_k21_model as km
    import calvin_k21_data as d
    dev = torch.device(a.device)
    dt = getattr(torch, a.dtype)
    mod, bar = make_model(torch, a.mode, D, dev, 0, a.dtype)
    model = bar["model"]
    prob = []
    extra = [n for n, _m in model.named_modules()
             if ("lora" in n.lower() or "adapter" in n.lower()) and not n.startswith("vlm.text_model.layers")]
    print(f"  {a.mode}: class {type(model).__name__}, step {bar['step']}; BAR blocks {model.num_blocks}, "
          f"tokens per block {model.block_size}", flush=True)
    r = mod.report()
    print(f"  model report: {json.dumps(r, ensure_ascii=False, default=str)}", flush=True)
    rows = np.asarray(D["train_rows"])[:: max(1, len(D["train_rows"]) // 64)][:64]
    batch, po, st, tgt, val = d.make_batch(D, rows[:2], bar, dev)
    with torch.no_grad(), torch.autocast("cuda", dtype=dt):
        img = model.vlm.get_image_features(batch["pixel_values"], batch.get("pixel_attention_mask"))
        _b, _l, hv, _i = model._build_vlm_inputs_embeds(input_ids=batch["input_ids"], inputs_embeds=None,
                                                         pixel_values=None, pixel_attention_mask=None,
                                                         image_hidden_states=img)
        B, V = hv.shape[:2]
        sn = torch.as_tensor(st, device=dev, dtype=torch.float32).clone()
        sn[:, km.NORM_IDX] = (sn[:, km.NORM_IDX] - mod.state_mean) / mod.state_std
        ha = (mod.q0 + mod.slot).expand(B, -1, -1) + mod.state_proj(sn)[:, None]
        A = ha.shape[1]
        mask = mod._mask(batch["attention_mask"], V, A, dev)
        pos = mod._pos(B, V, list(range(A)), po, dev)
        cos, sin = model.vlm.text_model.rotary_emb(hv[:, :1].expand(B, V + A, hv.shape[-1]), position_ids=pos)
        cmp = {}
        for li in (0, 23):
            ov, oa = mod._layer(li, hv, ha, mask, cos, sin)
            rv, ra = model._shared_attention_forward(vlm_hidden_states=hv, action_hidden_states=ha,
                                                     layer_idx=li, attention_mask=mask, position_ids=pos)
            keep = batch["attention_mask"].bool()
            dv = float((ov - rv).float()[keep].abs().max() / rv.float()[keep].abs().max().clamp_min(1e-6))
            da = float((oa - ra).float().abs().max() / ra.float().abs().max().clamp_min(1e-6))
            cmp[li] = dict(prefix_rel=dv, action_rel=da)
            if not (dv <= REL_TOL_BAR and da <= REL_TOL_BAR):
                prob.append(f"layer {li}: differs from BAR {cmp[li]}")
    print(f"  layer check against BAR _shared_attention_forward: {cmp}; prefix length {V}", flush=True)
    opt = torch.optim.AdamW([p for g in mod.groups().values() for p in g], lr=0.0, weight_decay=0.0)
    mod.groups_all = mod.groups()
    sizes, any_ok = {}, False
    for mb in a.microbatches:
        out = loss = None
        batch, po, st, tgt, val = d.make_batch(D, rows[:mb], bar, dev)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)
        t0 = time.time()
        try:
            mod.train()
            with torch.autocast("cuda", dtype=dt):
                out = mod(batch, po, st)
                loss, l1, bce = km.loss_fn(torch, out, tgt, val)
            loss.mean().backward()
            torch.cuda.synchronize(dev)
            t_fb = time.time() - t0
            opt.step()
            torch.cuda.synchronize(dev)
            ok = True
        except torch.cuda.OutOfMemoryError:
            ok = False
        el = time.time() - t0
        mem = torch.cuda.max_memory_allocated(dev) / 2 ** 30
        res = dict(ok=ok, seconds=el, peak_gb_with_adamw=mem)
        if ok:
            any_ok = True
            c = mod.counters
            gnorm = grad_norms(mod)
            Lt = torch.as_tensor(D["L"], device=dev)
            Ut = torch.as_tensor(D["U"], device=dev)
            checks = dict(
                shapes=tuple(out["arm"].shape) == (mb, 30, 6) and tuple(out["grip_logit"].shape) == (mb, 30),
                finite=bool(torch.isfinite(out["arm"]).all() and torch.isfinite(out["grip_logit"]).all()
                            and torch.isfinite(loss).all()),
                grads_finite=all(np.isfinite(v) for v in gnorm.values()),
                grads_nonzero=all(gnorm[k] > 0 for k in ("expert", "lora", "new", "expert_layer1",
                                                         "expert_layer24")),
                in_bounds=bool(((out["arm"] >= Lt - 1e-4) & (out["arm"] <= Ut + 1e-4)).all()),
                counters=c["vision"] == 1 and all(x == 1 for x in c["text"]) and
                all(x == 1 for x in c["expert"]) and list(c["active"]) == ACTIVE[a.mode])
            res.update(seconds_forward_backward=t_fb, loss=float(loss.mean()), grad_norms=gnorm,
                       checks=checks, active=list(c["active"]), router=c.get("router"))
            bad = [k for k, v in checks.items() if not v]
            if bad:
                prob.append(f"microbatch {mb}: failed {bad}")
        mod.zero_grad(set_to_none=True)
        del out, loss, batch, tgt, val
        torch.cuda.empty_cache()
        sizes[mb] = res
        print(f"    microbatch {mb}: {json.dumps(res, default=float)}", flush=True)
        if not ok:
            break
    if not any_ok:
        prob.append("no usable microbatch")
    if extra:
        prob.append(f"adapters in the BAR source: {extra[:3]}")
    rep = dict(mode=a.mode, report=r, bar_layer_check=cmp, prefix_len=int(V), microbatch=sizes,
               problems=prob, dtype=a.dtype, note="memory includes AdamW states (step with lr 0)",
               contract=run_contract(a.mode, 0, a, D))
    json.dump(rep, open(os.path.join(a.out, f"real_check_{a.mode}.json"), "w"), ensure_ascii=False, indent=1,
              default=float)
    if prob:
        print("  FAILED: " + "; ".join(prob[:6]), flush=True)
        return 3
    print(f"  {a.mode}: real-check passed", flush=True)
    return 0


def apply_recipe_overrides(a):
    """Optional CLI recipe knobs for catch-up experiments (recorded in run_contract)."""
    global TEACHER_EVERY, LR
    if getattr(a, "teacher_every", None) is not None:
        TEACHER_EVERY = int(a.teacher_every)
    if getattr(a, "new_lr", None) is not None:
        LR = dict(LR)
        LR["new"] = float(a.new_lr)


def train(torch, a, D):
    if a.seed not in SEEDS:
        raise SystemExit(f"training seed {a.seed}: only {SEEDS}")
    apply_recipe_overrides(a)
    run_name = a.run_name or f"{a.mode}_s{a.seed}"
    tr = Trainer(torch, a, D, a.mode, a.seed, os.path.join(a.out, run_name))
    st = tr.run(MAIN_UPDATES)
    b = torch.load(os.path.join(tr.dir, "best.pt"), map_location="cpu", weights_only=False)
    rep = dict(mode=a.mode, seed=a.seed, updates=st["u"], phase=st["phase"], best=st["best"],
               best_sha1=sha(os.path.join(tr.dir, "best.pt")), best_weights_hash=b["weights_hash"],
               init_hash=st["init_hash"], curve=st["curve"], config=tr.config())
    json.dump(rep, open(os.path.join(tr.dir, "train.json"), "w"), ensure_ascii=False, indent=1, default=float)
    print(f"  {tr.tag}: done, best {st['best']}", flush=True)
    return 0


def selftest():
    D = dict(train_rows=np.arange(100), task=np.array(["a", "b"] * 60), episode=np.arange(120) // 6,
             teacher_rows=np.arange(0, 40, 2))
    s1 = schedule(D, 12, 8, 0)
    assert all(x[0] == y[0] and np.array_equal(x[1], y[1]) for x, y in zip(s1, schedule(D, 12, 8, 0)))
    assert [x[0] for x in s1[:4]] == ["expert"] * 3 + ["teacher"]
    assert s1[0][1].shape == (4, 8)
    assert np.array_equal(schedule(D, 12, 8, 0, start=5)[0][1], s1[5][1])
    assert np.array_equal(schedule(D, 12, 16, 0)[0][1].reshape(-1), s1[0][1].reshape(-1))
    assert not np.array_equal(schedule(D, 12, 8, 1)[0][1], s1[0][1])
    assert lr_main(0, 1.0) < lr_main(199, 1.0) <= 1.0
    lrs = [lr_main(u, 1.0) for u in range(200, MAIN_MAX)]
    assert all(y <= x + 1e-12 for x, y in zip(lrs, lrs[1:]))
    assert abs(lr_main(MAIN_MAX, 1.0) - LR_FLOOR) < 1e-6
    w = row_weights(["a", "a", "a", "b"], [1, 1, 2, 3])
    assert np.allclose(w / w.sum(), [.125, .125, .25, .5])
    print("calvin_k21_train selftest passed: queue (repeatable, 3:1, independent of microbatch and "
          "resumption, seed-dependent), LR without jump to floor 0.1, row weights")
    return 0


def main():
    ap = argparse.ArgumentParser(description="CALVIN SFT of the continuous one-pass models")
    ap.add_argument("kind", choices=("real-check", "fitcheck", "train", "selftest"))
    ap.add_argument("--mode", choices=MODES, default="flat24")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prep", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--eval-micro", type=int, default=16)
    ap.add_argument("--microbatches", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--new-lr", type=float, default=None,
                    help="override LR['new'] for main phase (default 1e-4)")
    ap.add_argument("--teacher-every", type=int, default=None,
                    help="override TEACHER_EVERY (default 4; e.g. 2 = more teacher)")
    ap.add_argument("--run-name", default="",
                    help="subdir under --out (default {mode}_s{seed})")
    a = ap.parse_args()
    a.run_name = a.run_name or ""
    if a.kind == "selftest":
        return selftest()
    if EFF_BATCH % a.micro:
        print("  REFUSED: effective batch 32 is not divisible by microbatch")
        return 3
    import faulthandler
    import signal
    import torch
    import calvin_k21_data as d
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    os.makedirs(a.out, exist_ok=True)
    try:
        D = d.load_prepared(a.prep, require_teacher=a.kind != "real-check")
        return dict(real_check=real_check, fitcheck=fitcheck, train=train)[a.kind.replace("-", "_")](torch, a, D)
    except SystemExit as e:
        if isinstance(e.code, str):
            print(f"  REFUSED: {e.code}", flush=True)
            return 3
        raise


if __name__ == "__main__":
    sys.exit(main())
