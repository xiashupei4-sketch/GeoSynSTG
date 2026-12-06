# -*- coding: utf-8 -*-
"""Part B · 官方 PatchTST（taohan10200/WEATHER-5K @ 2a5f1a2f，models/PatchTST.py）原版点预测。

零修改官方模型代码：直接导入 vendor/WEATHER-5K/models/PatchTST.py 及其 layers 依赖。
严格采用 WEATHER-5K 官方超参：task_name=global_forecast, seq_len=48, pred_len=24,
patch_len=16, stride=8, e_layers=2, n_heads=4, d_model=512, d_ff=2048, dropout=0.1,
activation=gelu, factor=3, output_attention=False, enc_in=6（含官方内置 RevIN）。

输入 [B,N,48,6] 展平为 [B*N,48,6] 纯单站、通道独立（严格无跨站信息交换）。
"""
import math
import os
import time
from types import SimpleNamespace

import numpy as np
import torch

import discover_b6 as D
import core
import official_s2t as _OS  # noqa: F401  确保 models/layers 命名空间包与 timm/metis stub 就绪

DEV = D.DEV
SEEDS = D.SEEDS

from models.PatchTST import Model as PatchTSTModel  # noqa: E402


def _cfg(seq_len=48, pred_len=24):
    return SimpleNamespace(
        task_name="global_forecast", seq_len=seq_len, pred_len=pred_len,
        d_model=512, dropout=0.1, factor=3, output_attention=False,
        n_heads=4, d_ff=2048, activation="gelu", e_layers=2, enc_in=6)


def build_model(seq_len=48, pred_len=24):
    return PatchTSTModel(_cfg(seq_len, pred_len), patch_len=16, stride=8).to(DEV)


def make_batch(hub, hs, stress=None, dur=12, with_y=True):
    hs = np.asarray(hs)
    hs_t = torch.as_tensor(hs, device=DEV, dtype=torch.long)
    hist = hs_t[:, None] + torch.arange(-47, 1, device=DEV)[None, :]
    x = hub.obs_causal_n[:, hist, :].permute(1, 0, 2, 3).contiguous()   # [B,N,48,6]
    if stress is not None and dur > 0:
        idx = torch.as_tensor(np.asarray(stress), device=DEV, dtype=torch.long)
        ref = x[:, idx, -(dur + 1), :]                                  # [B,ns,6]
        x[:, idx, -dur:, :] = ref[:, :, None, :]
    out = dict(x=x)
    if with_y:
        fut = hs_t[:, None] + torch.arange(1, 25, device=DEV)[None, :]
        out["y"] = hub.obs_n[:, fut, :].permute(1, 0, 2, 3).contiguous()
        out["ym"] = (hub.mask[:, fut, :] > 0.5).permute(1, 0, 2, 3).float().contiguous()
        out["yp"] = hub.obs[:, fut, :].permute(1, 0, 2, 3).contiguous()
    return out


def masked_mse(pred, y, ym):
    return ((pred - y) ** 2 * ym).sum() / ym.sum().clamp_min(1.0)


def _amp():
    return torch.cuda.is_available()


def _forward(model, x):
    B, N, T, C = x.shape
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=_amp()):
        out = model(x.reshape(B * N, T, C), None, None, None)   # [B*N,24,6]
    return out.reshape(B, N, out.shape[1], C)


def _val(model, hub, hs, bs=16):
    model.eval()
    tot, wt = 0.0, 0.0
    with torch.no_grad():
        for i in range(0, len(hs), bs):
            b = make_batch(hub, hs[i:i + bs])
            pred = _forward(model, b["x"])
            s = float(b["ym"].sum())
            tot += float(masked_mse(pred.float(), b["y"], b["ym"])) * s
            wt += s
    return tot / max(wt, 1e-9)


def train_official_patchtst(hub, seed, epochs=20, bs=32, lr=1e-4, patience=5,
                            quick=False, log=print, curve_rows=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = build_model()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hs_tr = hub.h_tr[:512] if quick else hub.h_tr
    hs_va = hub.h_va[:64] if quick else hub.h_va
    n = len(hs_tr)
    steps = int(math.ceil(n / bs))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * steps))
    rng = np.random.default_rng(seed)
    best = (1e18, None, -1)
    bad = 0
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n)
        run, cnt = 0.0, 0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            b = make_batch(hub, hs_tr[idx])
            pred = _forward(model, b["x"])
            loss = masked_mse(pred.float(), b["y"], b["ym"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            run += float(loss)
            cnt += 1
        vl = _val(model, hub, hs_va)
        if vl < best[0]:
            best = (vl, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep)
            bad = 0
        else:
            bad += 1
        row = dict(model_family="official_patchtst", variable="ALL6", seed=int(seed),
                   epoch=int(ep), train_mse=run / max(cnt, 1), val_mse=vl,
                   lr=float(opt.param_groups[0]["lr"]), epoch_time_s=float(time.time() - t0),
                   gpu_mem_mb=float(torch.cuda.max_memory_allocated() / 1e6)
                   if torch.cuda.is_available() else 0.0, best_epoch=int(best[2]),
                   params=int(sum(p.numel() for p in model.parameters())))
        if curve_rows is not None:
            curve_rows.append(row)
        log(f"    [PatchTST s{seed}] ep{ep:02d} train {run/max(cnt,1):.5f} val {vl:.5f} bad {bad}")
        if bad >= patience:
            break
    model.load_state_dict(best[1])
    model.eval()
    payload = dict(state=best[1], best_epoch=int(best[2]), best_val=float(best[0]),
                   seed=int(seed), arch="official_patchtst",
                   params=int(sum(p.numel() for p in model.parameters())))
    path = os.path.join(D.CKPT, f"official_patchtst_{seed}.pt")
    torch.save(payload, path)
    log(f"    [PatchTST s{seed}] best_ep {best[2]} val {best[0]:.5f} -> {os.path.basename(path)}")
    return model, payload


def load_official_patchtst(seed):
    model = build_model()
    payload = torch.load(os.path.join(D.CKPT, f"official_patchtst_{seed}.pt"),
                         map_location=DEV)
    model.load_state_dict(payload["state"], strict=True)
    model.eval()
    return model, payload


@torch.no_grad()
def predict(hub, model, hs, stress=None, dur=12, bs=32):
    preds, yps, yms = [], [], []
    model.eval()
    hs = np.asarray(hs)
    sd = hub.std[None, :, None, :]     # [1,N,1,6] 广播到 [B,N,24,6]
    mu = hub.mean[None, :, None, :]
    for i in range(0, len(hs), bs):
        b = make_batch(hub, hs[i:i + bs], stress, dur)
        pred = _forward(model, b["x"]).float()
        preds.append((pred * sd + mu).float().cpu().numpy())
        yps.append(b["yp"].float().cpu().numpy())
        yms.append(b["ym"].float().cpu().numpy())
    return dict(pred=np.concatenate(preds), yp=np.concatenate(yps),
                ym=np.concatenate(yms))


if __name__ == "__main__":
    hub = core.DataHub()
    m = build_model()
    print("params", sum(p.numel() for p in m.parameters()))
    hs = hub.h_te[:8]
    b = make_batch(hub, hs)
    print("x", b["x"].shape)
    t0 = time.time()
    m.eval()
    with torch.no_grad():
        p1 = _forward(m, b["x"])
        p2 = _forward(m, b["x"])
    print("pred", p1.shape, "fwd", time.time() - t0, "det", float((p1 - p2).abs().max()))
    m.train()
    opt = torch.optim.Adam(m.parameters(), lr=1e-4)
    pred = _forward(m, b["x"])
    loss = masked_mse(pred, b["y"], b["ym"])
    opt.zero_grad(); loss.backward(); opt.step()
    print("loss", float(loss))
