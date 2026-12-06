# -*- coding: utf-8 -*-
"""极简因果诊断（seed=42）：GWNet-NoAdp vs GeoSynSTG+LastSkip+LocRel。

- 不修改任何已有 checkpoint / REPORT.md；
- 诊断模型权重写入 checkpoints/diag/（独立子目录）；
- 结果写入 results/diagnose_gwnet.csv。
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import core
import metrics

ROOT = core.ROOT
RES = os.path.join(ROOT, "results")
CKPT = os.path.join(ROOT, "checkpoints")
DIAG_CKPT = os.path.join(CKPT, "diag")
os.makedirs(DIAG_CKPT, exist_ok=True)
SEED = 42
V4 = ["TMP", "WSPD", "WB", "SLP"]
V3 = ["TMP", "WSPD", "SLP"]


# ---------------------------------------------------------------- 模型 1
class GWNetNoAdp(core.Base):
    """修复版 GraphWaveNet，仅移除 E1/E2/A_adp，仅保留 [P_f, P_b] 两支撑。"""

    def __init__(self, hub, d=80, c=72, layers=4):
        super().__init__(d)
        self.c, self.layers = c, layers
        self.inp = nn.Linear(16, c)
        self.tcn = nn.ModuleList([core.GatedTCN(c, 3, 2 ** i) for i in range(layers)])
        self.gw = nn.ModuleList([nn.ModuleList([nn.Linear(c, c) for _ in range(6)])
                                 for _ in range(layers)])
        self.skip = nn.ModuleList([nn.Conv1d(c, c, 1) for _ in range(layers)])
        self.res = nn.ModuleList([nn.Conv1d(c, c, 1) for _ in range(layers - 1)])
        self.out = nn.Sequential(nn.Linear(3 * c * layers, d), nn.GELU(), nn.LayerNorm(d))

    def forward(self, x, ea, hub, rel):
        B, N = x.shape[:2]
        c, L = self.c, 48
        z = self.inp(x).permute(0, 1, 3, 2).contiguous()
        supports = [hub.P_f.to(z.dtype), hub.P_b.to(z.dtype)]
        skips = []
        for i in range(self.layers):
            t = self.tcn[i](z.contiguous().reshape(B * N, c, L)).reshape(B, N, c, L)
            u = t
            for s, A in enumerate(supports):
                h1 = torch.einsum("nm,bnct->bmct", A, t)
                h2 = torch.einsum("nm,bnct->bmct", A, h1)
                u = u + core._lin_t(self.gw[i][3 * s], t) \
                    + core._lin_t(self.gw[i][3 * s + 1], h1) \
                    + core._lin_t(self.gw[i][3 * s + 2], h2)
            if i < self.layers - 1:
                z = z + self.res[i](u.contiguous().reshape(B * N, c, L)).reshape(B, N, c, L)
            skips.append(self.skip[i](u.contiguous().reshape(B * N, c, L)).reshape(B, N, c, L))
        sk = torch.cat(skips, 2)
        hs = torch.cat([sk[..., -1], sk[..., -6:].mean(-1), sk.mean(-1)], -1)
        return self.heads([self.out(hs)] * 6)


# ---------------------------------------------------------------- 模型 2
class GraphLayerRel(core.GraphLayer):
    """在边打分中加入源节点可靠度偏置 log(rel_source + 0.05)。"""

    def forward(self, h, ea, ei, rel):
        B, N, d = h.shape
        q = self.q(h).view(B, N, self.nh, self.dh)
        k = self.k(h).view(B, N, self.nh, self.dh)
        v = self.v(h).view(B, N, self.nh, self.dh)
        e = self.we(ea)
        e = e.view(1, -1, self.nh, self.dh) if ea.dim() == 2 else e.view(B, -1, self.nh, self.dh)
        s, dd = ei[0], ei[1]
        score = torch.nn.functional.leaky_relu(q[:, dd] + k[:, s] + e, negative_slope=0.2).sum(-1) \
            / np.sqrt(self.dh) + self.att.view(1, 1, self.nh)
        score = score + torch.log(rel[:, s].clamp_min(0) + 0.05).unsqueeze(-1)
        sc32 = score.float()
        mx = torch.full((B, N, self.nh), -1e9, device=h.device, dtype=torch.float32)
        mx.scatter_reduce_(1, dd.view(1, -1, 1).expand(B, -1, self.nh), sc32, reduce="amax",
                           include_self=True)
        ex = torch.exp(sc32 - mx[:, dd])
        den = torch.zeros((B, N, self.nh), device=h.device, dtype=torch.float32)
        den.scatter_add_(1, dd.view(1, -1, 1).expand(B, -1, self.nh), ex)
        al = (ex / (den[:, dd] + 1e-9)).to(v.dtype)
        msg = v[:, s] * al.unsqueeze(-1)
        out = torch.zeros((B, N, self.nh, self.dh), device=h.device, dtype=v.dtype)
        out.scatter_add_(1, dd.view(1, -1, 1, 1).expand(B, -1, self.nh, self.dh), msg)
        h = self.ln1(h + self.out(out.reshape(B, N, d)))
        return self.ln2(h + self.ff(h))


class SynSkipRel(core.GeoSynSTG):
    """GeoSynSTG + 末 1h 原始输入残差直连 + 局地 GATv2 源可靠度边偏置。"""

    def __init__(self, hub, d=80):
        super().__init__(hub, d)
        self.g1 = GraphLayerRel(d)
        self.g2 = GraphLayerRel(d)
        self.last = nn.Linear(16, d)

    def forward(self, x, ea, hub, rel, ret_gate=False):
        B, N = x.shape[:2]
        h0 = self.enc(x.reshape(B * N, 48, 16)).view(B, N, self.d)
        h0 = h0 + self.last(x[:, :, -1, :])
        hloc = self.g2(self.g1(h0, ea, hub.edge_index, rel), ea, hub.edge_index, rel)
        hsyn = self.sup(h0, hub, rel)
        hvs = []
        for v in range(6):
            g = torch.sigmoid(self.gates[v](torch.cat([hloc, hsyn], -1)))
            hvs.append(torch.nn.functional.layer_norm(hloc + g * hsyn, (self.d,)))
        return self.heads(hvs)


# ---------------------------------------------------------------- 训练/评估
def train(model, hub, tag, epochs=20, bs=128, min_epochs=12, patience=5, lam=0.25):
    core.set_seed(SEED)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    hs_all = hub.h_tr
    steps = int(np.ceil(len(hs_all) / bs))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps)
    vhs = core.val_hs_uniform(hub)
    best = (1e18, None, 0); bad = 0
    rng = np.random.default_rng(SEED)
    amp = torch.cuda.is_available()
    t0 = time.time()
    for ep in range(epochs):
        model.train(); perm = rng.permutation(len(hs_all)); run = 0.0
        for i in range(0, len(hs_all), bs):
            b = hub.batch(hs_all[perm[i:i + bs]])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                loss = core.total_loss(model, hub, b, lam)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); run += float(loss)
        vl = core._val(model, hub, vhs, lam)
        if vl < best[0]:
            best = (vl, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep); bad = 0
        else:
            bad += 1
        print(f"  [{tag}] ep{ep:02d} train {run/steps:.4f} val {vl:.4f} bad {bad}", flush=True)
        if ep + 1 >= min_epochs and bad >= patience:
            break
    model.load_state_dict(best[1]); model.eval()
    torch.save(best[1], os.path.join(DIAG_CKPT, f"{tag}.pt"))
    print(f"  [{tag}] best {best[0]:.4f} ep{best[2]} {(time.time()-t0)/60:.1f}min "
          f"params {sum(p.numel() for p in model.parameters())/1e3:.1f}k", flush=True)
    return model


def _wb_np(T, Td):
    es_T = np.exp(17.625 * T / (243.04 + T))
    es_Td = np.exp(17.625 * Td / (243.04 + Td))
    RH = np.clip(100.0 * es_Td / es_T, 1.0, 100.0)
    return (T * np.arctan(0.151977 * np.sqrt(RH + 8.313659)) + np.arctan(T + RH)
            - np.arctan(RH - 1.676331) + 0.00391838 * RH ** 1.5 * np.arctan(0.023101 * RH) - 4.686035)


def refs(hub, hs):
    idx = np.stack([np.arange(h + 1, h + 25) for h in hs])
    obs = hub.obs.cpu().numpy(); mk = hub.mask.cpu().numpy()
    yp = obs[:, idx, :].transpose(1, 0, 2, 3); ym = mk[:, idx, :].transpose(1, 0, 2, 3)
    y = {"TMP": yp[..., 0], "DEW": yp[..., 1], "WSPD": yp[..., 4], "SLP": yp[..., 5]}
    y["WB"] = _wb_np(y["TMP"], y["DEW"])
    m = {"TMP": ym[..., 0] > .5, "DEW": ym[..., 1] > .5, "WSPD": ym[..., 4] > .5,
         "SLP": ym[..., 5] > .5, "WB": (ym[..., 0] > .5) & (ym[..., 1] > .5)}
    return y, m


@torch.no_grad()
def latency_ms(model, hub, bs=128, n=5):
    model.eval(); b = hub.batch(hub.h_te[:bs]); amp = torch.cuda.is_available()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        for _ in range(2):
            model(b["x"], b["ea"], hub, b["rel"])
    torch.cuda.synchronize(); t0 = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        for _ in range(n):
            model(b["x"], b["ea"], hub, b["rel"])
    torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000.0


def cell_crps(out, v):
    m = out["ym"][v]
    return (out[v]["crps"] * m).sum(-1), m.sum(-1)


def main():
    t00 = time.time()
    hub = core.DataHub()
    hs = hub.h_te
    y, m = refs(hub, hs)
    stress, healthy = core.outage_indices(hub)
    rows = []

    def add(model, name):
        model.eval()
        out = core.infer(hub, model, hs)
        outs = core.infer(hub, model, hs, stress=stress)
        lat = latency_ms(model, hub)
        print(f"[{name}] latency {lat:.1f}ms", flush=True)
        subsets = {"All": np.arange(hub.N), "Out30": stress, "Healthy70": healthy}
        for v in V4:
            mask = m[v]
            rmse = float(np.sqrt(metrics.wmean((out[v]["point"] - y[v]) ** 2, mask)))
            d = dict(model=name, variable=v,
                     CRPS=metrics.wmean(out[v]["crps"], mask),
                     twCRPS95=metrics.wmean(out[v]["tw95"], mask),
                     RMSE=rmse, latency_ms=round(lat, 2))
            if v in V3:
                nc, dc = cell_crps(out, v)
                ns, ds = cell_crps(outs, v)
                for sub, idx in subsets.items():
                    c = float(nc[:, idx].sum() / max(dc[:, idx].sum(), 1e-9))
                    s = float(ns[:, idx].sum() / max(ds[:, idx].sum(), 1e-9))
                    d[f"CRPS_{sub}"] = s
                    d[f"dCRPS_{sub}"] = s - c
            rows.append(d)

    # --- 参考模型：已有 checkpoint（只读） ---
    m0 = core.build("syn", hub).to(core.DEV)
    m0.load_state_dict(torch.load(os.path.join(CKPT, f"syn_{SEED}.pt"), map_location=core.DEV))
    add(m0, "GeoSynSTG")
    del m0; torch.cuda.empty_cache()

    m1 = core.build("gwnet", hub).to(core.DEV)
    m1.load_state_dict(torch.load(os.path.join(CKPT, f"gwnet_{SEED}.pt"), map_location=core.DEV))
    add(m1, "GraphWaveNet-Prob")
    del m1; torch.cuda.empty_cache()

    # --- 诊断模型：seed=42 重训 ---
    core.set_seed(SEED)
    d1 = GWNetNoAdp(hub).to(core.DEV)
    print(f"GWNet-NoAdp params {sum(p.numel() for p in d1.parameters())/1e3:.1f}k", flush=True)
    train(d1, hub, "diag_gwnet_noadp")
    add(d1, "GWNet-NoAdp")
    del d1; torch.cuda.empty_cache()

    core.set_seed(SEED)
    d2 = SynSkipRel(hub).to(core.DEV)
    p0 = sum(p.numel() for p in core.build("syn", hub).parameters())
    p1 = sum(p.numel() for p in d2.parameters())
    print(f"SynSkipRel params {p1/1e3:.1f}k (+{(p1/p0-1)*100:.2f}%)", flush=True)
    train(d2, hub, "diag_syn_skip_rel")
    add(d2, "GeoSynSTG+LastSkip+LocRel")
    del d2; torch.cuda.empty_cache()

    cols = ["model", "variable", "CRPS", "twCRPS95", "RMSE", "latency_ms",
            "CRPS_All", "CRPS_Out30", "CRPS_Healthy70",
            "dCRPS_All", "dCRPS_Out30", "dCRPS_Healthy70"]
    df = pd.DataFrame(rows)[cols]
    df.to_csv(os.path.join(RES, "diagnose_gwnet.csv"), index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 240)
    print(df.round(4).to_string(index=False))
    print(f"total {(time.time()-t00)/60:.1f} min")


if __name__ == "__main__":
    main()
