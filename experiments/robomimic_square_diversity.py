"""Optional paired routing-only adaptation of a frozen joint K-34 tree."""
import argparse
import json
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

import k26_attention
from robomimic_can_bar_eval import restore_trainable
from robomimic_can_bar_train import save_trainable
from robomimic_can_replay import lock_output, sha256, write_json
from robomimic_square_tree import matched_windows, replay, rollout_bank
from robomimic_square_tree_exits import exit_losses, load_trained, train_update


def diversity(prob, intervals, mode="all_temporal"):
    """Cosine hinge on eight adjacent sibling pairs or all 120 temporal pairs."""
    if prob.ndim != 4 or prob.shape[2] != 16:
        raise ValueError("Expected B,h,16,N leaf probabilities")
    if mode == "siblings":
        i = torch.arange(0, 16, 2, device=prob.device)
        j = i + 1
        weights = prob.new_ones(8, dtype=torch.float32)
    elif mode == "all_temporal":
        i, j = torch.triu_indices(16, 16, 1, device=prob.device)
        centers = intervals.detach().float().mean(-1)
        weights = (centers[:, i] - centers[:, j]).abs()[:, None] / 20
    else:
        raise ValueError(mode)
    p = F.normalize(prob.float(), dim=-1)
    costs = ((p[:, :, i] * p[:, :, j]).sum(-1) - .9).relu()
    return ((costs * weights).sum(-1) / weights.sum(-1).clamp_min(1e-12)).mean()


def capture_live(router):
    # Keep the frozen K-26 source hashes unchanged. Capture the last live P before detach.
    ops = k26_attention.build(torch)
    def forward(self, ha, K, Vimg, valid, sizes, hierarchical, collect=False, keep_maps=False):
        if collect or keep_maps or not hierarchical:
            raise ValueError("Only hierarchical training supports the live tap")
        with torch.autocast(ha.device.type, enabled=False):
            features = F.layer_norm(ha.float(), (self.H,), eps=k26_attention.LN_EPS)
        q = self._heads(self.Wq(features))
        with torch.autocast(ha.device.type, enabled=False):
            scores = q.float() @ K.float().transpose(-1,-2) / self.dh**.5
            prob = ops["tree_probs"](scores, valid, sizes, self.eps, True)["P"]
            self.live = prob[:, :, -16:]
            context = ops["weighted_context"](prob, Vimg)
        return ha + self.gamma*self.Wo(context).to(ha.dtype), None
    router.forward = MethodType(forward, router)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--diversity-mode", choices=["all_temporal", "siblings"], default="all_temporal")
    p.add_argument("--penalty", type=float, choices=[0., .01])
    p.add_argument("--reference", type=Path, help="Evaluate previously trained router against the K-34 source")
    p.add_argument("--steps", type=int, default=2000)
    a = p.parse_args()
    torch.manual_seed(101)
    policy,parent,source = load_trained(SimpleNamespace(run=a.source, device=a.device, profile="v100"))
    model = policy.model
    if (parent["task"] != "square" or not model.hierarchical or source["step"] != 4500
            or source["depths"] != [8,16,24] or source["main_updates"] != 4000):
        p.error("Expected the short Square K-34 tree")
    model.requires_grad_(False)
    model.router.requires_grad_(True)
    path, weights = a.out/"train.json", a.out/"router.pt"
    with lock_output(path):
        info = dict(diversity_mode=a.diversity_mode, source_sha256=sha256(a.source/"train.json"), code=sha256(Path(__file__)))
        if a.reference:
            saved = json.loads(path.read_text())
            bank = rollout_bank(parent, a.reference, None, 96)
            ref = bank[3]["plan"]
            if (any(saved[k] != v for k,v in info.items()) or saved["status"] != "completed"
                    or saved["weights_sha256"] != sha256(weights)
                    or ref["checkpoint_sha256"] != source["weights_sha256"] or ref["exit_depth"] != 24
                    or ref["train_sha256"] != info["source_sha256"]):
                p.error("Different source, code or weights")
            restore_trainable(model.router, weights)
            replay(policy, parent, dict(saved,manifest=path), bank, a.out/"replay96.json")
            return
        if path.exists() or a.penalty is None or a.steps < 1:
            p.error("Provide --penalty and a fresh directory")
        windows, counts = matched_windows(parent, None)
        params = list(model.router.parameters())
        opt = torch.optim.AdamW(params, lr=3e-5)
        scaler = torch.amp.GradScaler("cuda", init_scale=256, enabled=policy.dtype == torch.float16)
        batches = np.random.default_rng(101).integers(counts["train"], size=(a.steps,4))
        info.update(seed=101, lr=3e-5, accumulation=4, penalty=a.penalty, steps=a.steps)
        write_json(path, dict(info,status="incomplete"))
        capture_live(model.router)
        policy.diversity = a.penalty
        policy.diversity_mode = a.diversity_mode
        for step, batch in enumerate(batches, 1):
            loss,norm = train_update(policy,windows,batch,opt,scaler,params)
            if step <= 2 or step % 20 == 0:
                print(step,loss,norm,flush=True)
        save_trainable(model.router,weights)
        write_json(path,dict(info,status="completed",weights_sha256=sha256(weights)))


if __name__ == "__main__":
    main()
