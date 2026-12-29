#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ported to CALVIN from experiments/k25_model.py @ 1ba5051: imports switched to the calvin_* ports
(horizon T and query state from calvin_k21_tree / calvin_k21_model); model code unchanged.
"""
"""K-25: parents_cond24 — parents24 K-22 с условным readout вдоль пути
дерева (k25_readout, cond1).

Backbone, query 4/12/28, RoPE-адреса, маска, порождение детей, геометрия и
температуры — K-22 без изменений; при одном seed все тензоры K-22 совпадают
побитово. Добавлены общие модули self.cond (A_h, A_a, gate; группа new,
H² + 7H + 1 параметров), детерминированно: нули и bias гейта log(1/9).
Readout строится из окончательных hidden корней, средних и листьев после
слоя 24 (k25_readout.cond_readout). readout_mode="legacy" — прежняя
сборка из листьев K-22 (новые модули не используются) для сверки с K-22.
forward — копия K22.forward с сохранением W0/W1/W2 (как в K-24).
"""
import sys

import numpy as np

import calvin_k21_model as km
import calvin_k21_tree as kt
import calvin_k22_model as k22
import calvin_k25_readout as kr

MODE = "parents_cond24"
ARCHITECTURE = "k25_parents_cond24"


def query_layer_ops():
    return k22.query_layer_ops()


def build(torch):
    import torch.utils.checkpoint as tuc
    K22 = k22.build(torch)["K22"]
    R = kr.build(torch)

    class K25(K22):
        def __init__(self, bar, L, U, state_mean=None, state_std=None,
                     backend="math", checkpoint=False, seed=0, lora=True,
                     readout_mode="cond"):
            super().__init__(bar, L, U, state_mean, state_std,
                             backend=backend, checkpoint=checkpoint,
                             seed=seed, lora=lora)
            if readout_mode not in ("cond", "legacy"):
                raise ValueError(readout_mode)
            self.readout_mode = readout_mode
            self.mode = MODE if readout_mode == "cond" else k22.MODE
            self.cond = R["CondModules"](self.H)
            self._L = np.asarray(L, np.float64)
            self._U = np.asarray(U, np.float64)

        def forward(self, batch, po, state):
            bar = self.bar
            dev = batch["input_ids"].device
            cnt = dict(vision=0, text=[0] * 24, expert=[0] * 24,
                       active=[0] * 24)
            with torch.no_grad():
                img = bar.vlm.get_image_features(
                    batch["pixel_values"], batch.get("pixel_attention_mask"))
            cnt["vision"] += 1
            _b, _l, hv, _i = bar._build_vlm_inputs_embeds(
                input_ids=batch["input_ids"], inputs_embeds=None,
                pixel_values=None, pixel_attention_mask=None,
                image_hidden_states=img)
            B, V = hv.shape[0], hv.shape[1]
            st = torch.as_tensor(state, device=dev, dtype=torch.float32)
            st = st.clone()
            idx = km.NORM_IDX
            st[:, idx] = (st[:, idx] - self.state_mean) / self.state_std
            ha = (self.q0 + self.slot).expand(B, -1, -1) + \
                self.state_proj(st)[:, None]
            aux = {}
            for si, (l0, l1, slots) in enumerate(k22.STAGES):
                A = ha.shape[1]
                if A != len(slots):
                    raise SystemExit(f"активных query {A}, слотов "
                                     f"{len(slots)}")
                mask = self._mask(batch["attention_mask"], V, A, dev)
                pos = self._pos(B, V, slots, po, dev)
                cos, sin = bar.vlm.text_model.rotary_emb(
                    hv[:, :1].expand(B, V + A, hv.shape[-1]),
                    position_ids=pos)
                for l in range(l0, l1):
                    if self.checkpoint and self.training:
                        hv, ha = tuc.checkpoint(self._layer, l, hv, ha, mask,
                                                cos, sin, use_reentrant=False)
                    else:
                        hv, ha = self._layer(l, hv, ha, mask, cos, sin)
                    cnt["text"][l] += 1
                    cnt["expert"][l] += 1
                    cnt["active"][l] = A
                if si == 0:
                    roots = ha
                    iv = self.T["root"](self.dur(roots), False)
                    W0 = self.T["root_weights"](iv)
                    iv2, s1 = self.T["split"](iv, self.split1(roots), False)
                    W1 = self.T["split_weights"](W0, iv, s1)
                    aux.update(root=iv, split1=s1)
                    ha = torch.cat([roots, self.exp1(roots, iv2)], 1)
                elif si == 1:
                    mids = ha[:, 4:12]
                    iv3, s2 = self.T["split"](iv2, self.split2(mids), False)
                    W2 = self.T["split_weights"](W1, iv2, s2)
                    aux.update(mid=iv2, split2=s2)
                    ha = torch.cat([ha, self.exp2(mids, iv3)], 1)
            norm = bar.action_expert.norm
            out = dict(leaves=iv3, weights=W2, hv_last=hv, **aux)
            if self.readout_mode == "legacy":
                out.update(self.readout(norm(ha[:, 12:28]), iv3, W2))
            else:
                o = R["cond_readout"](self.readout, self.cond, norm,
                                      ha[:, :4], ha[:, 4:12], ha[:, 12:28],
                                      iv, iv2, iv3, W0, W1, W2, self._L,
                                      self._U)
                out.update(y=o["Z"], arm=o["arm"], grip_logit=o["grip_logit"],
                           cond=dict(o, W0=W0, W1=W1, W2=W2))
            self.counters = cnt
            return out

    return dict(K25=K25, K22=K22, R=R)


def shared_keys(st25, st22):
    return sorted(set(st25) & set(st22))


def selftest():
    import copy
    import os
    import tempfile
    import torch
    import calvin_k21_train as ktr
    M = build(torch)
    bar0 = km.fake_bar(torch)
    L = np.array([-1.1, -2.0, -1.5, -0.5, -3.0, -1.0])
    U = np.array([4.0, 1.0, 2.5, 0.7, 3.0, 2.0])

    def mk(cls, s, **kw):
        return cls(copy.deepcopy(bar0), L, U, seed=s, **kw)
    for s in (0, 1):
        a, b = mk(M["K25"], s), mk(M["K22"], s)
        sa, sb = ktr.trainable_state(a), ktr.trainable_state(b)
        assert set(sb) <= set(sa)
        new = sorted(set(sa) - set(sb))
        assert new == ["cond.A_a.weight", "cond.A_h.weight",
                       "cond.gate.bias", "cond.gate.weight"], new
        assert all(torch.equal(sa[k], sb[k]) for k in sb), s
        n_new = sum(sa[k].numel() for k in new)
        assert n_new == M["R"]["n_new_params"](a.H)
        assert "cond.A_h.weight" in [n for n, p in a.named_parameters()
                                     if any(p is q for q in a.groups()["new"])]
    m = mk(M["K25"], 0)
    lg = mk(M["K25"], 0, readout_mode="legacy")
    ref = mk(M["K22"], 0)
    bt = km.fake_batch(torch, B=3, pad=2)
    st = torch.randn(3, km.STATE_DIM)
    for x in (m, lg, ref):
        x.eval()
    with torch.no_grad():
        o, ol, orf = m(bt, 1, st), lg(bt, 1, st), ref(bt, 1, st)
    assert torch.equal(ol["arm"], orf["arm"]) and \
        torch.equal(ol["grip_logit"], orf["grip_logit"])
    assert m.counters["active"] == [4] * 8 + [12] * 8 + [28] * 8
    assert m.counters["vision"] == 1 and all(c == 1 for c in m.counters["text"])
    assert o["arm"].shape == (3, kt.T, 6) and o["cond"]["y2"].shape == (3, 16, kt.T, 7)
    assert M["R"]["recon_error"](o["cond"]) < 1e-5
    lo, hi = torch.as_tensor(L).float(), torch.as_tensor(U).float()
    assert (o["arm"] >= lo - 1e-5).all() and (o["arm"] <= hi + 1e-5).all()
    bt2 = km.fake_batch(torch, B=3, pad=2, seed=5)
    mixed = {k: v.clone() for k, v in bt.items()}
    for k in mixed:
        mixed[k][1:] = bt2[k][1:]
    with torch.no_grad():
        om = m(mixed, 1, torch.cat([st[:1], torch.randn(2, km.STATE_DIM)]))
    assert torch.allclose(om["arm"][0], o["arm"][0], atol=1e-6)
    m.train()
    out = m(bt, 1, st)
    loss, _a, _b = km.loss_fn(torch, out, torch.rand(3, kt.T, 7))
    loss.mean().backward()
    for nm in ("cond", "dur", "split1", "split2", "readout"):
        ps = list(getattr(m, nm).parameters())
        assert all(p.grad is not None and torch.isfinite(p.grad).all()
                   for p in ps), nm
    assert float(m.cond.A_a.weight.grad.abs().sum()) > 0
    assert float(m.cond.gate.weight.grad.abs().sum()) > 0
    with torch.no_grad():
        m.eval()
        a1 = m(bt, 1, st)["arm"]
        km.loss_fn(torch, dict(arm=a1, grip_logit=a1[..., 0]),
                   torch.rand(3, kt.T, 7) * 9)
        a2 = m(bt, 1, st)["arm"]
    assert torch.equal(a1, a2)
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "w.pt")
        torch.save(ktr.trainable_state(m), p)
        m2 = mk(M["K25"], 1)
        own = dict(m2.named_parameters())
        own.update(dict(m2.named_buffers()))
        with torch.no_grad():
            for k, v in torch.load(p, weights_only=False).items():
                own[k].copy_(v)
        m2.eval()
        with torch.no_grad():
            assert torch.equal(m2(bt, 1, st)["arm"], a1)
    assert query_layer_ops() == 352
    print("самопроверка k25_model пройдена: общие тензоры = K-22 (seed 0 и "
          "1), новые — ровно cond.{A_h, A_a, gate} в группе new, legacy = "
          "K-22 побитово, счётчики 4/12/28, пересборка Z, пределы, "
          "независимость от соседей, градиенты, разметка не влияет, "
          "save/load")
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
