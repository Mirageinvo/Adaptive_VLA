#!/usr/bin/env python3
"""K-47: обучение фиксированной четырёхкодовой DCT-головы поверх T32_s0."""

import argparse
from copy import deepcopy
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from k40b_train import compose
from k47_features import CACHE, read_cache, report_metrics
import k47_tokenizer as tok


N_CODES = 4
HIDDEN = 128
PROTOCOL = "k47-dct-fixed4-v1"
CHECKPOINT = CACHE.with_name("dct_fixed4_s0.pt")
REPORT = tok.OUTPUT.with_name("train_dct_fixed4_s0.json")
CFG = dict(seed=0, epochs=20, batch=128, lr=3e-4, weight_decay=0.01,
           smooth_l1_beta=0.05, std_floor=1e-6)


def features(s, base):
    return torch.cat((s, base[..., :tok.CHANNELS].flatten(1)), dim=1)


class FixedDCTHead(nn.Module):
    def __init__(self, s_dim):
        super().__init__()
        width = s_dim + tok.N * tok.CHANNELS
        self.net = nn.Sequential(nn.Linear(width, HIDDEN), nn.GELU(),
                                 nn.Linear(HIDDEN, HIDDEN), nn.GELU(),
                                 nn.Linear(HIDDEN, N_CODES * tok.CHANNELS))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("std", torch.ones(width))
        self.register_buffer("quant_step", torch.zeros((N_CODES, tok.CHANNELS)))
        self.register_buffer("inverse", torch.from_numpy(
            tok.dct_basis()[:N_CODES].T.astype(np.float32)))
        for key in ("action_half", "lower", "upper"):
            self.register_buffer(key, torch.zeros(tok.CHANNELS))

    def forward(self, s, base, *, straight_through=False):
        x = (features(s, base) - self.mean) / self.std
        coeff = self.net(x).reshape(-1, N_CODES, tok.CHANNELS)
        active = self.quant_step > 0
        step = torch.where(active, self.quant_step, 1)
        quant = (coeff / step).round().clamp(-tok.MAX_CODE, tok.MAX_CODE) * self.quant_step
        if straight_through:
            quant = quant.detach() + (coeff - coeff.detach()) * active
        delta = self.inverse @ quant
        command = compose(torch, base, delta, self.action_half, self.lower, self.upper)
        if not straight_through:
            # Включает сохранение знака машинного нуля у команды KEEP.
            nonzero = (quant != 0).flatten(1).any(dim=1)
            command = torch.where(nonzero[:, None, None], command, base)
        return command, delta


def calibrate(head, cache, tensors, train):
    """Нормировка признаков и шаги квантования по train-эпизодам."""
    s, b, _, _ = tensors
    with torch.no_grad():
        std, mean = torch.std_mean(features(s[train], b[train]), dim=0, unbiased=False)
        head.mean.copy_(mean)
        head.std.copy_(std.clamp_min(CFG["std_floor"]))
        delta = ((cache["A"][train].astype(np.float64) - cache["B"][train, :, :tok.CHANNELS])
                 / cache["half"])
        coeff = tok.encode(delta, tok.dct_basis()[:N_CODES])
        head.quant_step.copy_(torch.from_numpy(tok.quant_steps(coeff)))
        for attr, key in (("action_half", "half"), ("lower", "L"), ("upper", "U")):
            getattr(head, attr).copy_(torch.as_tensor(cache[key]))


def evaluate(head, tensors, val, tasks):
    s, b, a, _ = tensors
    head.eval()
    with torch.no_grad():
        command, delta = head(s[val], b[val])
        hand = command[..., :tok.CHANNELS]
        base = b[val, :, :tok.CHANNELS]
        proposed = base + delta * head.action_half
        change = hand - base
        return dict(report_metrics((hand - a[val]).cpu().numpy(), tasks[val]),
                    clipped_fraction=float((hand != proposed).float().mean().item()),
                    changed_chunks=int((change != 0).flatten(1).any(dim=1).sum().item()),
                    correction_rms=float(change.square().mean().sqrt().item()))


def fit(cache, device):
    train = np.flatnonzero(cache["split"] == "train")
    val = np.flatnonzero(cache["split"] == "val")
    tasks = cache["task"]
    counts = np.bincount(tasks[train], minlength=len(tok.TASKS))
    weights = len(train) / (len(tok.TASKS) * counts[tasks[train]])
    weight_by_row = np.zeros(len(tasks), np.float32)
    weight_by_row[train] = weights
    tensors = tuple(torch.as_tensor(array, dtype=torch.float32, device=device)
                    for array in (cache["S"], cache["B"], cache["A"], weight_by_row))
    s, b, a, weight = tensors
    rng = np.random.default_rng(CFG["seed"])
    torch.manual_seed(CFG["seed"])
    head = FixedDCTHead(s.shape[1]).to(device)
    calibrate(head, cache, tensors, train)
    baseline = report_metrics(cache["B"][val, :, :tok.CHANNELS] - cache["A"][val], tasks[val])
    with torch.no_grad():
        initial, _ = head(s[val], b[val])
        if initial.cpu().numpy().tobytes() != b[val].cpu().numpy().tobytes():
            raise SystemExit("нулевая DCT-голова не воспроизвела KEEP побитово")
    opt = torch.optim.AdamW(head.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    curve, best, best_state = [], None, None
    print(f"DCT: train {len(train)}, val {len(val)}, T32 val RMSE "
          f"{baseline['macro_rmse']['command']:.6f}", flush=True)
    for epoch in range(1, CFG["epochs"] + 1):
        head.train()
        shuffled = rng.permutation(train)
        weighted_error = 0.0
        for start in range(0, len(shuffled), CFG["batch"]):
            ids = shuffled[start:start + CFG["batch"]]
            command, _ = head(s[ids], b[ids], straight_through=True)
            error = (command[..., :tok.CHANNELS] - a[ids]) / head.action_half
            row_loss = nn.functional.smooth_l1_loss(
                error, torch.zeros_like(error), reduction="none", beta=CFG["smooth_l1_beta"]
            ).mean(dim=(1, 2))
            loss = (row_loss * weight[ids]).sum()
            opt.zero_grad(set_to_none=True)
            (loss / CFG["batch"]).backward()
            opt.step()
            weighted_error += float(loss.detach().item())
        val_metrics = evaluate(head, tensors, val, tasks)
        rmse = val_metrics["macro_rmse"]["command"]
        if not np.isfinite(weighted_error) or not np.isfinite(rmse):
            raise SystemExit(f"эпоха {epoch}: потеря или RMSE не конечны")
        entry = dict(epoch=epoch, train_smooth_l1=weighted_error / len(train), **val_metrics)
        curve.append(entry)
        if best is None or rmse < best["macro_rmse"]["command"]:
            best, best_state = entry, deepcopy(head.state_dict())
        print(f"  эпоха {epoch:2}/{CFG['epochs']}: train {entry['train_smooth_l1']:.6f}, "
              f"val RMSE {rmse:.6f}, изменено {entry['changed_chunks']}/{len(val)}",
              flush=True)
    head.load_state_dict(best_state)
    return head, dict(baseline=baseline, best=best, curve=curve,
                      chunks=dict(train=len(train), val=len(val)))


def train(args):
    import k21_data as d21
    import k32_protocol as p32

    start = time.perf_counter()
    cache, cache_meta = read_cache(args.cache)
    cache_sha1 = d21.sha_stream(args.cache)
    head, report = fit(cache, args.device)
    meta = dict(protocol=PROTOCOL, cache_sha1=cache_sha1, cache_meta=cache_meta, cfg=CFG,
                s_dim=cache["S"].shape[1], coefficients=list(range(N_CODES)),
                bits=N_CODES * tok.CHANNELS * tok.BITS, best_epoch=report["best"]["epoch"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    torch.save(dict(meta=meta, weights={key: value.cpu() for key, value in head.state_dict().items()}),
               tmp)
    tmp.replace(args.out)
    base = report["baseline"]["macro_rmse"]["command"]
    best = report["best"]["macro_rmse"]["command"]
    delta = float(best - base)
    report.update(meta=meta, checkpoint_sha1=d21.sha_stream(args.out),
                  seconds=time.perf_counter() - start, device=args.device,
                  torch_version=str(torch.__version__),
                  delta_val_rmse=delta, val_rmse_improved=delta < 0)
    p32.save_json(str(args.report), report)
    print(f"T32 {base:.6f}, DCT {best:.6f}, Δ {delta:+.6f}. "
          f"Лучшая эпоха {report['best']['epoch']}.")
    print(f"Сохранены {args.out} и {args.report}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=CHECKPOINT)
    parser.add_argument("--report", type=Path, default=REPORT)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
