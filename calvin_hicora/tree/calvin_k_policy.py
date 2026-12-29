#!/usr/bin/env python3
"""CALVIN policy adapter of the continuous one-pass SFT models (flat24, parents24, parents_cond24,
parents_attn24) for calvin_eval.py.

Same preprocessing and receding horizon as BarCalvinPolicy (rgb_static, rgb_gripper at native
size, robot_obs text, instruction; chunk 30, 12 executed, clip and gripper sign); instead of
generate + codec decode, one forward of the K module: arm [30, 6] (inside [L, U]) and gripper
logit [30] -> +-1. Weights: best.pt of calvin_k21_train (trainable and new tensors).
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def build_policy(sr_eval, model, processor, device, dtype, prompt_template, mode, weights, prep):
    import calvin_k21_data as d
    import calvin_k21_model as km
    import calvin_k21_train as kt

    D = d.load_prepared(prep, require_teacher=False)
    model.action_expert.float()
    mod = kt.build_module(torch, mode, model, D, seed=0, checkpoint=False).to(device)
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    if ck["config"]["mode"] != mode:
        raise SystemExit(f"{weights}: trained as {ck['config']['mode']}, requested {mode}")
    own = dict(mod.named_parameters())
    own.update(dict(mod.named_buffers()))
    want = set(kt.trainable_state(mod))
    missing = sorted(want - set(ck["weights"]))
    if missing:
        raise SystemExit(f"{weights}: missing tensors {missing[:4]}")
    with torch.no_grad():
        for k, v in ck["weights"].items():
            own[k].copy_(v.to(own[k].device, own[k].dtype))
    if kt.state_hash(kt.trainable_state(mod)) != ck["weights_hash"]:
        raise SystemExit(f"{weights}: loaded weights do not reproduce the saved hash")
    mod.eval()

    class KCalvinPolicy(sr_eval.BarCalvinPolicy):
        def _predict_chunk(self, obs: dict) -> np.ndarray:
            from PIL import Image
            flat = sr_eval._flatten_obs(obs)
            images = [Image.fromarray(np.asarray(flat["rgb_static"]).astype(np.uint8, copy=False)),
                      Image.fromarray(np.asarray(flat["rgb_gripper"]).astype(np.uint8, copy=False))]
            robot_obs = np.asarray(flat["robot_obs"], np.float32)
            messages = self.prompt_template(robot_obs, None, self.lang, mode="discrete",
                                            action_vocab_size=2048, action_token_len=48)
            texts = self.processor.apply_chat_template([messages], add_generation_prompt=True)
            batch = self.processor(text=texts, images=[images], return_tensors="pt", padding=True,
                                   padding_side="left")
            batch = {k: (v.to(self.device).to(self.dtype) if v.is_floating_point() else v.to(self.device))
                     for k, v in batch.items() if torch.is_tensor(v)}
            st = torch.as_tensor(km.state18(robot_obs[None]), device=self.device)
            po = torch.full((1,), d.PO, device=self.device, dtype=torch.long)
            t0 = time.perf_counter()
            with torch.inference_mode(), torch.autocast("cuda", dtype=self.dtype,
                                                         enabled=self.device.type == "cuda"):
                out = mod(batch, po, st)
            arm = out["arm"][0].float().cpu().numpy()
            grip = np.where(out["grip_logit"][0].float().cpu().numpy() > 0, 1.0, -1.0)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            self.infer_seconds += time.perf_counter() - t0
            self.infer_calls += 1
            self.action_chunks += 1
            chunk = np.concatenate([arm, grip[:, None]], 1).astype(np.float32)
            if chunk.shape != (sr_eval.CHUNK_LEN, 7) or not np.isfinite(chunk).all():
                raise RuntimeError(f"bad chunk {chunk.shape} chain_id={self.chain_id} lang={self.lang!r}")
            return sr_eval._discretize_gripper(chunk)

    pol = KCalvinPolicy(model, processor, device, dtype, prompt_template)
    pol.k_meta = dict(mode=mode, weights=os.path.abspath(weights), update=ck["update"], val_L=ck["val_L"],
                      weights_hash=ck["weights_hash"], prep_id=D["prep_report"]["prep_id"])
    return pol
