# -*- coding: utf-8 -*-
"""Part B · AQI-437 单变量统一概率框架 + 10 个公平对齐模型。

统一输入 x [B,N,48,6] = [obs_causal_n, mask, sin_hod, cos_hod, sin_doy, cos_doy]
统一 11 非交叉分位头 + 物理空间非负硬投影 + 标准化空间梯形 CRPS + 0.25*twCRPS_P90。
"""
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import discover_b4 as D
import core
import models_b15 as M15

PP = D.PP
DEV = core.DEV
IN_CH = 6
D_MODEL = 56
DS_SUPER = 40

TAUS = [0.01, 0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975, 0.99]


# ================================================================ 公共头
class Q1(nn.Module):
    def __init__(self, d=D_MODEL):
        super().__init__()
        self.fc = nn.Linear(d, 24 * 11)

    def forward(self, h):
        return self.fc(h).view(h.shape[0], h.shape[1], 24, 11)


class Base1(nn.Module):
    def __init__(self, d=D_MODEL):
        super().__init__()
        self.d = d
        self.heads = Q1(d)


class _MetaHub:
    """供 models_b15.Hierarchy 复用的最小 hub 视图（lat/lon/A_tilde 均为张量）。"""

    def __init__(self, hub):
        self.lat = hub.t_lat
        self.lon = hub.t_lon
        self.A_tilde = hub.A_tilde


# ================================================================ 1-4 GeoSynSTG
class AQIGeoSynSTG(Base1):
    def __init__(self, hub, use_loc_rel=True, use_syn_rel=True, d=D_MODEL, ds=DS_SUPER):
        super().__init__(d)
        self.use_loc_rel = use_loc_rel
        self.use_syn_rel = use_syn_rel
        self.enc = core.NodeEnc(IN_CH, 6, 3, d)
        self.g1 = core.GraphLayer(d)
        self.g2 = core.GraphLayer(d)
        self.sup = core.SuperBranch(hub, d=d, ds=ds, M=16)
        self.gates = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * d, 32), nn.GELU(), nn.Linear(32, d))])
        for g in self.gates:
            nn.init.zeros_(g[-1].weight)
            g[-1].bias.data.fill_(-2.0)
        self.last = nn.Linear(IN_CH, d)

    def forward(self, x, ea, hub, rel):
        B, N = x.shape[:2]
        h0 = self.enc(x.reshape(B * N, 48, IN_CH)).view(B, N, self.d)
        h0 = h0 + self.last(x[:, :, -1, :])
        rel_loc = rel if self.use_loc_rel else None
        hloc = self.g2(self.g1(h0, ea, hub.edge_index, rel_loc), ea, hub.edge_index, rel_loc)
        rel_syn = rel if self.use_syn_rel else torch.ones_like(rel)
        hsyn = self.sup(h0, hub, rel_syn)
        g = torch.sigmoid(self.gates[0](torch.cat([hloc, hsyn], -1)))
        hv = F.layer_norm(hloc + g * hsyn, (self.d,))
        return self.heads(hv)


# ================================================================ 5-6 S2Transformer
class AQIS2T(Base1):
    def __init__(self, hub, d=D_MODEL, nh=4, ff=80, use_rel=False):
        super().__init__(d)
        self.use_rel = use_rel
        self.enc = core.NodeEnc(IN_CH, 6, 3, d)
        self.last = nn.Linear(IN_CH, d)
        self.geo = nn.Linear(4, d)
        self.meta = M15.Hierarchy(_MetaHub(hub), (16, 8, 4))
        blk = PP.SpatialStructuredBlockRel if use_rel else M15.SpatialStructuredBlock
        self.blocks = nn.ModuleList([blk(d, nh, ff) for _ in range(3)])
        sph = torch.stack([torch.sin(torch.deg2rad(hub.t_lat)), torch.cos(torch.deg2rad(hub.t_lat)),
                           torch.sin(torch.deg2rad(hub.t_lon)), torch.cos(torch.deg2rad(hub.t_lon))], -1)
        self.register_buffer("sph", sph)

    def forward(self, x, ea, hub, rel):
        B, N = x.shape[:2]
        h = self.enc(x.reshape(B * N, 48, IN_CH)).view(B, N, self.d)
        h = h + self.last(x[:, :, -1, :]) + self.geo(self.sph)[None]
        for blk, P in zip(self.blocks, (16, 8, 4)):
            h = blk(h, hub, self.meta, P, rel) if self.use_rel else blk(h, hub, self.meta, P)
        return self.heads(h)


# ================================================================ 7-8 GraphWaveNet
class AQIGWNet(Base1):
    def __init__(self, hub, d=D_MODEL, c=56, layers=3, use_rel=False):
        super().__init__(d)
        self.c, self.layers = c, layers
        self.use_rel = use_rel
        self.inp = nn.Linear(IN_CH, c)
        self.E1 = nn.Parameter(torch.randn(hub.N, 8) * 0.1)
        self.E2 = nn.Parameter(torch.randn(hub.N, 8) * 0.1)
        self.tcn = nn.ModuleList([core.GatedTCN(c, 3, 2 ** i) for i in range(layers)])
        self.gw = nn.ModuleList([nn.ModuleList([nn.Linear(c, c) for _ in range(9)])
                                 for _ in range(layers)])
        self.skip = nn.ModuleList([nn.Conv1d(c, c, 1) for _ in range(layers)])
        self.res = nn.ModuleList([nn.Conv1d(c, c, 1) for _ in range(layers - 1)])
        self.out = nn.Sequential(nn.Linear(3 * c * layers, d), nn.GELU(), nn.LayerNorm(d))

    def forward(self, x, ea, hub, rel):
        B, N = x.shape[:2]
        c, L = self.c, 48
        z = self.inp(x).permute(0, 1, 3, 2).contiguous()
        A_adp = torch.softmax(torch.relu(self.E1.float() @ self.E2.float().t()), -1).to(z.dtype)
        bases = [hub.P_f.to(z.dtype), hub.P_b.to(z.dtype), A_adp]
        if self.use_rel:
            supports = [PP.GraphWaveNetRel._rel_support(A, rel, z.dtype) for A in bases]
        else:
            supports = bases
        skips = []
        for i in range(self.layers):
            t = self.tcn[i](z.contiguous().reshape(B * N, c, L)).reshape(B, N, c, L)
            u = t
            for s, A in enumerate(supports):
                if self.use_rel:
                    h1 = torch.einsum("bnm,bnct->bmct", A, t)
                    h2 = torch.einsum("bnm,bnct->bmct", A, h1)
                else:
                    h1 = torch.einsum("nm,bnct->bmct", A, t)
                    h2 = torch.einsum("nm,bnct->bmct", A, h1)
                u = u + core._lin_t(self.gw[i][3 * s], t) + core._lin_t(self.gw[i][3 * s + 1], h1) \
                    + core._lin_t(self.gw[i][3 * s + 2], h2)
            if i < self.layers - 1:
                z = z + self.res[i](u.contiguous().reshape(B * N, c, L)).reshape(B, N, c, L)
            skips.append(self.skip[i](u.contiguous().reshape(B * N, c, L)).reshape(B, N, c, L))
        sk = torch.cat(skips, 2)
        hs = torch.cat([sk[..., -1], sk[..., -6:].mean(-1), sk.mean(-1)], -1)
        return self.heads(self.out(hs))


# ================================================================ 9 HD-TTS
class AQIHDTTS(Base1):
    """ICML'24 HD-TTS 同架构：层次化 4 倍下采样 + 有效观测归一化图池化 + 缺测条件多尺度融合。"""

    def __init__(self, hub, d=D_MODEL, c=60):
        super().__init__(d)
        self.c = c
        self.inp = nn.Linear(IN_CH, c)
        self.meta = M15.Hierarchy(_MetaHub(hub), (16, 8, 4))
        self.tcn = nn.ModuleList(); self.g1 = nn.ModuleList(); self.g2 = nn.ModuleList()
        self.read = nn.ModuleList(); self.ln = nn.ModuleList(); self.score = nn.ModuleList()
        for _ in range(3):
            self.tcn.append(nn.ModuleList([core.GatedTCN(c, 3, 1), core.GatedTCN(c, 3, 2)]))
            self.g1.append(nn.Linear(c, c)); self.g2.append(nn.Linear(c, c))
            self.read.append(nn.Linear(2 * c, c)); self.ln.append(nn.LayerNorm(c))
            self.score.append(nn.Sequential(nn.Linear(c + 4, 32), nn.GELU(), nn.Linear(32, 1)))
        self.final = nn.Sequential(nn.Linear(c, d), nn.GELU(), nn.LayerNorm(d))

    @staticmethod
    def _gconv(h, A, m, W1, W2):
        return W1(h) + W2(torch.einsum("nm,bntc->bmtc", A, h * m))

    def forward(self, x, ea, hub, rel):
        B, N = x.shape[:2]
        m = x[..., 1:2].mean(-1, keepdim=True)
        h = self.inp(x)
        S = [self.meta.S0, self.meta.S1]
        A = [self.meta.A0, self.meta.A1, self.meta.A2]
        Zs, ms = [], []
        for l in range(3):
            Bl, Nl, Tl, c = h.shape
            z = h.reshape(Bl * Nl, Tl, c).transpose(1, 2)
            z = self.tcn[l][0](z)
            z = z + self.tcn[l][1](z)
            z = z.transpose(1, 2).reshape(Bl, Nl, Tl, c)
            z = self.ln[l](z + self._gconv(z, A[l], m, self.g1[l], self.g2[l]))
            Zs.append(self.read[l](torch.cat([z[:, :, -1], z.mean(2)], -1)))
            ms.append(m)
            if l == 2:
                break
            h4 = z.reshape(Bl, Nl, Tl // 4, 4, c)
            m4 = m.reshape(Bl, Nl, Tl // 4, 4, 1)
            h = (h4 * (m4 + 0.05)).sum(3) / (m4 + 0.05).sum(3).clamp_min(1e-6)
            m = m4.mean(3)
            Sl = S[l]
            num = torch.einsum("kn,bntc->bktc", Sl, h * (m + 0.05))
            den = torch.einsum("kn,bntc->bktc", Sl, (m + 0.05).expand(-1, -1, -1, c)) + 1e-6
            h = num / den
            cnt = Sl.sum(1).clamp_min(1.0)
            m = torch.einsum("kn,bntc->bktc", Sl, m) / cnt[None, :, None, None]
        U0 = Zs[0]
        U1 = torch.einsum("kn,bkd->bnd", self.meta.S0, Zs[1])
        U2 = torch.einsum("kn,bkd->bnd", self.meta.S10, Zs[2])
        a0 = ms[0][..., -12:, :].mean(2).squeeze(-1)
        a1 = torch.einsum("kn,bk->bn", self.meta.S0, ms[1][..., -3:, :].mean(2).squeeze(-1))
        a2 = torch.einsum("kn,bk->bn", self.meta.S10, ms[2][..., -1:, :].mean(2).squeeze(-1))
        av = torch.stack([a0, a1, a2, rel], -1)
        sc = torch.stack([self.score[i](torch.cat([U, av], -1)).squeeze(-1)
                          for i, U in enumerate([U0, U1, U2])], -1)
        al = torch.softmax(sc.float(), -1).to(U0.dtype)
        hout = al[..., 0:1] * U0 + al[..., 1:2] * U1 + al[..., 2:3] * U2
        return self.heads(self.final(hout))


# ================================================================ 10 PatchTST
class AQIPatchTST(Base1):
    def __init__(self, d=D_MODEL):
        super().__init__(d)
        self.enc = core.NodeEnc(IN_CH, 6, 3, d)
        self.blocks = nn.ModuleList([
            nn.ModuleDict(dict(ln=nn.LayerNorm(d),
                               ff=nn.Sequential(nn.Linear(d, 224), nn.GELU(), nn.Dropout(0.1),
                                                nn.Linear(224, d)))) for _ in range(3)])

    def forward(self, x, ea, hub, rel):
        B, N = x.shape[:2]
        h = self.enc(x.reshape(B * N, 48, IN_CH)).view(B, N, self.d)
        for blk in self.blocks:
            h = h + blk["ff"](blk["ln"](h))
        return self.heads(h)


# ================================================================ 构建
KINDS = ["stg_norel", "stg_locrel", "stg_synrel", "stg_dualrel", "s2t", "s2t_rel",
         "gwnet", "gwnet_rel", "hdtts", "patchtst"]
NAMES = {"stg_norel": "STG-NoRel", "stg_locrel": "STG-LocRel-Only",
         "stg_synrel": "STG-SynRel-Only", "stg_dualrel": "GeoSynSTG(DualRel)",
         "s2t": "S2Transformer-Prob", "s2t_rel": "S2Transformer+Rel",
         "gwnet": "GraphWaveNet-Prob", "gwnet_rel": "GWNet+Rel",
         "hdtts": "HD-TTS-Prob", "patchtst": "PatchTST-Prob"}
STG_ABL = {"stg_norel": (False, False), "stg_locrel": (True, False),
           "stg_synrel": (False, True), "stg_dualrel": (True, True)}


def build_aqi(kind, hub):
    if kind in STG_ABL:
        return AQIGeoSynSTG(hub, *STG_ABL[kind])
    if kind == "s2t":
        return AQIS2T(hub, use_rel=False)
    if kind == "s2t_rel":
        return AQIS2T(hub, use_rel=True)
    if kind == "gwnet":
        return AQIGWNet(hub, use_rel=False)
    if kind == "gwnet_rel":
        return AQIGWNet(hub, use_rel=True)
    if kind == "hdtts":
        return AQIHDTTS(hub)
    if kind == "patchtst":
        return AQIPatchTST()
    raise ValueError(kind)


def n_params(model):
    return int(sum(p.numel() for p in model.parameters()))


# ================================================================ 损失
def denorm(qn, hub):
    return torch.clamp(qn * hub.t_std[None, :, None, None] +
                       hub.t_mean[None, :, None, None], min=0.0)


def stdize(qp, hub):
    return (qp - hub.t_mean[None, :, None, None]) / hub.t_std[None, :, None, None]


def loss_fn(model, hub, b, lam=0.25):
    raw = model(b["x"], b["ea"], hub, b["rel"])
    qn = core.construct_q(raw.float())
    qp = denorm(qn, hub)
    qs = stdize(qp, hub)
    m = b["ym"] > 0.5
    den = m.sum().clamp_min(1)
    Lc = (core.trap_crps(qs, b["y"]) * m).sum() / den
    tau = (hub.t_thr[:, 0][None, :, None] - hub.t_mean[None, :, None]) / hub.t_std[None, :, None]
    Ltw = (core.trap_twcrps(qs, b["y"], tau, "high") * m).sum() / den
    return Lc + lam * Ltw


def val_loss(model, hub, hs, lam=0.25):
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16,
                                         enabled=torch.cuda.is_available()):
        for i in range(0, len(hs), 64):
            tot += float(loss_fn(model, hub, hub.batch(hs[i:i + 64]), lam))
            n += 1
    return tot / max(n, 1)


def train(model, hub, tag, seed, save_path, epochs=20, bs=32, min_epochs=12,
          patience=5, lr=2e-3, log=print):
    core.set_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    hs = hub.h_tr
    steps = int(np.ceil(len(hs) / bs))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps)
    vhs = hub.h_va if len(hub.h_va) else hub.h_tr[:64]
    best = (1e18, None, 0); bad = 0
    rng = np.random.default_rng(seed)
    amp = torch.cuda.is_available()
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(hs))
        run = 0.0
        for i in range(0, len(hs), bs):
            b = hub.batch(hs[perm[i:i + bs]])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                loss = loss_fn(model, hub, b)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step()
            run += float(loss)
        vl = val_loss(model, hub, vhs)
        if vl < best[0]:
            best = (vl, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep)
            bad = 0
        else:
            bad += 1
        log(f"  [{tag}] ep{ep:02d} train {run/steps:.4f} val {vl:.4f} bad {bad} "
            f"{(time.time()-t0)/60:.1f}min")
        if ep + 1 >= min_epochs and bad >= patience:
            break
    model.load_state_dict(best[1])
    model.eval()
    torch.save(best[1], save_path)
    log(f"  [{tag}] best {best[0]:.4f} ep{best[2]} {(time.time()-t0)/60:.1f}min")
    return model


# ================================================================ 推理 / 评估
def _weighted(x, w):
    return float((x * w).sum() / max(w.sum(), 1e-9))


@torch.no_grad()
def evaluate(model, hub, hs, stress=None, dur=12, rel_mode="w12", bs=32, time_it=False,
             stats=None):
    model.eval()
    out = {k: [] for k in ["crps", "tw95", "tw99", "mse", "mae", "tail95_sq",
                           "tail95_cnt", "cnt", "rel", "nbr_rel"]}
    viol_num, viol_den = 0.0, 0.0
    amp = torch.cuda.is_available()
    if stats is None:
        mu, sd = hub.t_mean, hub.t_std
    else:
        mu, sd = stats
    for i in range(0, len(hs), bs):
        b = hub.batch(hs[i:i + bs], stress, dur, rel_mode, stats=stats)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            raw = model(b["x"], b["ea"], hub, b["rel"])
        qn = core.construct_q(raw.float())
        qp = torch.clamp(qn * sd[None, :, None, None] + mu[None, :, None, None], min=0.0)
        qs = (qp - mu[None, :, None, None]) / sd[None, :, None, None]
        y = b["y"]; ym = b["ym"]; yp = b["yp"]
        valid = ym > 0.5
        cnt = valid.sum(-1).float().clamp_min(1.0)
        viol_num += float((qp < 0).float().sum()); viol_den += float(qp.numel())
        crps = (core.trap_crps(qs, y) * valid).sum(-1) / cnt
        t95 = ((hub.t_thr[:, 1][None, :] - mu[None, :]) /
               sd[None, :])[:, :, None]
        t99 = ((hub.t_thr[:, 2][None, :] - mu[None, :]) /
               sd[None, :])[:, :, None]
        tw95 = (core.trap_twcrps(qs, y, t95, "high") * valid).sum(-1) / cnt
        tw99 = (core.trap_twcrps(qs, y, t99, "high") * valid).sum(-1) / cnt
        point = (qp * core.W.view(1, 1, 1, 11)).sum(-1)
        yp0 = torch.where(valid, yp, torch.zeros_like(yp))
        sq = (point - yp0) ** 2
        mse = (sq * valid).sum(-1) / cnt
        mae = ((qp[..., 5] - yp0).abs() * valid).sum(-1) / cnt
        flag95 = valid & (yp0 > hub.t_thr[:, 1][None, :, None])
        t_cnt = flag95.sum(-1).float()
        t_sq = (sq * flag95).sum(-1) / t_cnt.clamp_min(1.0)
        m12 = b["x"][..., 1][:, :, -12:].mean(-1)                   # [B,N]
        s, d = hub.edge_index[0], hub.edge_index[1]
        num = torch.zeros_like(m12); den = torch.zeros_like(m12)
        num.index_add_(1, d, m12[:, s]); den.index_add_(1, d, torch.ones_like(m12[:, s]))
        nbr = num / den.clamp_min(1.0)
        for k, v in [("crps", crps), ("tw95", tw95), ("tw99", tw99), ("mse", mse),
                     ("mae", mae), ("tail95_sq", t_sq), ("tail95_cnt", t_cnt),
                     ("cnt", cnt), ("rel", b["rel"]), ("nbr_rel", nbr)]:
            out[k].append(v.float().cpu().numpy())
    res = {k: np.concatenate(v, 0) for k, v in out.items()}
    res["viol"] = float(viol_num / max(viol_den, 1))
    res["infer_ms"] = np.nan
    if time_it and len(hs) >= 16:
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t0 = time.time()
        b = hub.batch(np.asarray(hs[:16]))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            _ = model(b["x"], b["ea"], hub, b["rel"])
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        res["infer_ms"] = (time.time() - t0) / 16 * 1000
    return res


def summarize(o, idx=None):
    """聚合到全网/子集指标（按有效观测加权）。"""
    sel = slice(None) if idx is None else idx
    cnt = o["cnt"][:, sel]
    w = cnt
    res = dict(
        CRPS=_weighted(o["crps"][:, sel], w),
        twCRPS95=_weighted(o["tw95"][:, sel], w),
        twCRPS99=_weighted(o["tw99"][:, sel], w),
        RMSE=float(np.sqrt(_weighted(o["mse"][:, sel], w))),
        q50_MAE=_weighted(o["mae"][:, sel], w),
        Tail95_RMSE=float(np.sqrt(_weighted(o["tail95_sq"][:, sel],
                                            o["tail95_cnt"][:, sel]))),
        ViolRate=float(o["viol"]),
        n_cells=int(w.sum()))
    return res


def snap_crps(o, idx=None):
    sel = slice(None) if idx is None else idx
    return o["crps"][:, sel].sum(1) / np.maximum(o["cnt"][:, sel].sum(1), 1e-9)


def summarize_sel(o, sel):
    """sel 为 [S,N] bool 单元掩码（用于邻域分层），按有效观测加权。"""
    cnt = o["cnt"] * sel
    if cnt.sum() <= 0:
        return dict(CRPS=np.nan, twCRPS95=np.nan, twCRPS99=np.nan, RMSE=np.nan,
                    q50_MAE=np.nan, Tail95_RMSE=np.nan, ViolRate=float(o["viol"]),
                    n_cells=0)
    return dict(
        CRPS=_weighted(o["crps"] * sel, cnt),
        twCRPS95=_weighted(o["tw95"] * sel, cnt),
        twCRPS99=_weighted(o["tw99"] * sel, cnt),
        RMSE=float(np.sqrt(_weighted(o["mse"] * sel, cnt))),
        q50_MAE=_weighted(o["mae"] * sel, cnt),
        Tail95_RMSE=float(np.sqrt(_weighted(o["tail95_sq"] * sel, o["tail95_cnt"] * sel))),
        ViolRate=float(o["viol"]), n_cells=int(cnt.sum()))


def snap_crps_sel(o, sel):
    return (o["crps"] * sel).sum(1) / np.maximum((o["cnt"] * sel).sum(1), 1e-9)


@torch.no_grad()
def evaluate_quantiles(model, hub, hs, bs=32):
    """返回逐单元 q05/q10/q50/q90/q95 与真值，供 24h 因果 ACI 使用。"""
    model.eval()
    keys = ["q05", "q10", "q50", "q90", "q95", "yp", "ym"]
    out = {k: [] for k in keys}
    amp = torch.cuda.is_available()
    for i in range(0, len(hs), bs):
        b = hub.batch(hs[i:i + bs])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            raw = model(b["x"], b["ea"], hub, b["rel"])
        qn = core.construct_q(raw.float())
        qp = denorm(qn, hub)
        for k, j in [("q05", 2), ("q10", 3), ("q50", 5), ("q90", 7), ("q95", 8)]:
            out[k].append(qp[..., j].float().cpu().numpy())
        out["yp"].append(b["yp"].float().cpu().numpy())
        out["ym"].append((b["ym"] > 0.5).cpu().numpy())
    return {k: np.concatenate(v, 0) for k, v in out.items()}


def causal_aci(q, alpha=0.1, gamma=0.05):
    """24h 严格因果 Global Scaled-ACI；h_te_aci 步长已断言 >=24h。"""
    q05, q95, yp, ym = q["q05"], q["q95"], q["yp"], q["ym"]
    S = q05.shape[0]
    qg = 0.0
    num_raw = den_raw = num_aci = den_aci = 0.0
    wink = 0.0
    for s in range(S):
        if s > 0:
            sp = np.maximum(q95[s - 1] - q05[s - 1], 1e-3)
            lc = q05[s - 1] - qg * sp
            hc = q95[s - 1] + qg * sp
            m = ym[s - 1]
            miss = m & ~((yp[s - 1] >= lc) & (yp[s - 1] <= hc))
            if m.sum():
                qg += gamma * (float(miss[m].mean()) - alpha)
        sp = np.maximum(q95[s] - q05[s], 1e-3)
        m = ym[s]
        raw_in = (yp[s] >= q05[s]) & (yp[s] <= q95[s])
        lc = np.maximum(q05[s] - qg * sp, 0.0)
        hc = q95[s] + qg * sp
        aci_in = (yp[s] >= lc) & (yp[s] <= hc)
        num_raw += float((raw_in & m).sum()); den_raw += float(m.sum())
        num_aci += float((aci_in & m).sum()); den_aci += float(m.sum())
        w = (hc - lc) + (2 / alpha) * np.maximum(lc - yp[s], 0) + \
            (2 / alpha) * np.maximum(yp[s] - hc, 0)
        wink += float(w[m].sum()); 
    return dict(Raw_Cov=num_raw / max(den_raw, 1), ACI_Cov=num_aci / max(den_aci, 1),
                ACI_Winkler=wink / max(den_aci, 1), n=int(den_aci))

