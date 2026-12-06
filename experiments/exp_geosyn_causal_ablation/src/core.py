# -*- coding: utf-8 -*-
"""GeoSynSTG 因果消融实验 core.py

- DataHub: 严格因果 LOCF 输入 + 观测真值监督（全向量化，无 for h 循环）
- NodeEnc / QHeads / GraphLayer / GeoAttn
- SuperBranch(M=16, 可选地理锚定 / 可靠度偏置) / FixedGeoPoolBranch(4x4 高斯核池化)
- 6 个等 M=16 参数量对齐模型 + 零偏热力学硬投影 + 梯形 CRPS/twCRPS 损失
"""
import os, json, math, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "cache")
DEV = "cuda" if torch.cuda.is_available() else "cpu"

TAU = torch.tensor([0.01, 0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975, 0.99], device=DEV)
W = torch.zeros(11, device=DEV)
W[0] = (TAU[0] + TAU[1]) / 2
for j in range(1, 10):
    W[j] = (TAU[j + 1] - TAU[j - 1]) / 2
W[10] = 1 - (TAU[9] + TAU[10]) / 2

VARS = ["TMP", "DEW", "WSPD", "WB", "SLP"]
DIRN = {"TMP": "high", "DEW": "high", "WSPD": "high", "WB": "high", "SLP": "low"}
SIDX = {"TMP": 0, "DEW": 1, "WSPD": 4, "SLP": 5}
VKEY = {"TMP": "tmp", "DEW": "dew", "WSPD": "wspd", "WB": "wb", "SLP": "slp"}


def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def wetbulb(T, Td):
    es_T = torch.exp(17.625 * T / (243.04 + T))
    es_Td = torch.exp(17.625 * Td / (243.04 + Td))
    RH = torch.clamp(100.0 * es_Td / es_T, 1.0, 100.0)
    return (T * torch.atan(0.151977 * torch.sqrt(RH + 8.313659)) + torch.atan(T + RH)
            - torch.atan(RH - 1.676331) + 0.00391838 * RH.pow(1.5) * torch.atan(0.023101 * RH) - 4.686035)


def trap_crps(q, y):
    e = y.unsqueeze(-1) - q
    return 2 * (torch.maximum(TAU * e, (TAU - 1) * e) * W).sum(-1)


def v_u(z, tau, direction):
    return torch.relu(z - tau) if direction == "high" else torch.minimum(z - tau, torch.zeros_like(z))


def trap_twcrps(q, y, tau, direction):
    qv = v_u(q, tau.unsqueeze(-1), direction)
    yv = v_u(y, tau, direction)
    e = yv.unsqueeze(-1) - qv
    return 2 * (torch.maximum(TAU * e, (TAU - 1) * e) * W).sum(-1)


def prob_exceed(q, u, direction):
    """q [...,11], u broadcast -> 超越概率（高尾 1-F，低尾 F）。"""
    Fv = torch.zeros_like(q[..., 0]); ub = u
    for j in range(10):
        qj = q[..., j]; qj1 = q[..., j + 1]
        m = (qj <= ub) & (ub <= qj1)
        Fj = TAU[j] + (ub - qj) / (qj1 - qj).clamp_min(1e-6) * (TAU[j + 1] - TAU[j])
        Fv = torch.where(m, Fj, Fv)
    Fv = torch.where(ub >= q[..., 10], torch.ones_like(Fv), Fv)
    return 1 - Fv if direction == "high" else Fv


# ================================================================== 数据
class DataHub:
    def __init__(self):
        info = json.load(open(os.path.join(CACHE, "causal_info.json"), encoding="utf-8"))
        src = info["cache_src"]
        d = np.load(os.path.join(src, "data.npz"))
        m = np.load(os.path.join(src, "meta.npz"), allow_pickle=True)
        dc = np.load(os.path.join(CACHE, "data_causal.npz"))
        st = np.load(os.path.join(CACHE, "stats_causal.npz"))

        self.N = d["obs"].shape[0]
        self.T = d["obs"].shape[1]
        assert self.N == 100, self.N
        self.sids = [str(x) for x in m["sid"]]
        self.h_tr, self.h_va, self.h_te = m["h_tr"], m["h_va"], m["h_te"]

        self.obs = torch.tensor(d["obs"], device=DEV)
        self.mask = torch.tensor(d["mask"], device=DEV)
        self.obs_causal = torch.tensor(dc["obs_causal"], device=DEV)
        self.mean = torch.tensor(st["mean"], device=DEV)
        self.std = torch.tensor(st["std"], device=DEV)
        self.obs_causal_n = torch.clamp((self.obs_causal - self.mean[:, None, :])
                                        / self.std[:, None, :], -10.0, 10.0)
        self.obs_n = (self.obs - self.mean[:, None, :]) / self.std[:, None, :]
        self.thr = {k: torch.tensor(st[k], device=DEV) for k in ["tmp", "dew", "wspd", "wb", "slp"]}

        self.edge_index = torch.tensor(m["edge_index"], device=DEV, dtype=torch.long)
        self.est = torch.tensor(m["edge_static"], device=DEV)
        self.lat = torch.tensor(m["lat"], device=DEV)
        self.lon = torch.tensor(m["lon"], device=DEV)
        self.is_train = np.asarray(m["is_train"], bool)

        la = self.lat.cpu().numpy(); lo = self.lon.cpu().numpy()
        le = np.linspace(la.min(), la.max(), 5); oe = np.linspace(lo.min(), lo.max(), 5)
        anchors = np.array([[(le[i] + le[i + 1]) / 2, (oe[j] + oe[j + 1]) / 2]
                            for i in range(4) for j in range(4)], np.float32)
        self.anchor = torch.tensor(anchors, device=DEV)
        dy = (anchors[None, :, 0] - la[:, None]) * 111.32
        dx = (anchors[None, :, 1] - lo[:, None]) * np.cos(
            np.deg2rad((anchors[None, :, 0] + la[:, None]) / 2)) * 111.32
        self.anchor_dist = torch.tensor(np.sqrt(dx ** 2 + dy ** 2), device=DEV, dtype=torch.float32)
        self.anchor_dx = torch.tensor(dx, device=DEV, dtype=torch.float32)
        self.anchor_dy = torch.tensor(dy, device=DEV, dtype=torch.float32)

        dxy = np.zeros((self.N, self.N, 3), np.float32)
        for i in range(self.N):
            ddx = (lo - lo[i]) * np.cos(np.deg2rad((la + la[i]) / 2)) * 111.32
            ddy = (la - la[i]) * 111.32
            dxy[i, :, 0] = ddx / 500
            dxy[i, :, 1] = ddy / 500
            dxy[i, :, 2] = np.sqrt(ddx ** 2 + ddy ** 2) / 500
        self.pair_geo = torch.tensor(dxy, device=DEV)
        print(f"DataHub {DEV}: N={self.N} T={self.T} edges={self.edge_index.shape[1]} "
              f"snap tr/va/te={len(self.h_tr)}/{len(self.h_va)}/{len(self.h_te)}")

    def batch(self, hs, stress=None):
        """全向量化取批。x 使用 obs_causal（因果 LOCF），y/yp 使用 obs 真值。"""
        hs_t = torch.as_tensor(np.asarray(hs), device=DEV, dtype=torch.long)
        hist = hs_t[:, None] + torch.arange(-47, 1, device=DEV)[None, :]
        fut = hs_t[:, None] + torch.arange(1, 25, device=DEV)[None, :]
        B = len(hs_t)
        oc = self.obs_causal_n[:, hist, :].permute(1, 0, 2, 3)      # [B,N,48,6]
        mask_h = self.mask[:, hist, :].permute(1, 0, 2, 3)          # [B,N,48,6]
        hod = (hist % 24).float() / 24
        doy = (hist % 8760).float() / 8760
        tenc = torch.stack([torch.sin(2 * torch.pi * hod), torch.cos(2 * torch.pi * hod),
                            torch.sin(2 * torch.pi * doy), torch.cos(2 * torch.pi * doy)], -1)
        tenc = tenc[:, None].expand(B, self.N, 48, 4)
        x = torch.cat([oc, mask_h, tenc], -1)
        rel = mask_h[:, :, -12:, :].mean(dim=(2, 3))
        if stress is not None:                                      # 断报压力：最近 12h 强制 LOCF 冻结
            idx = torch.as_tensor(np.asarray(stress), device=DEV, dtype=torch.long)
            x[:, idx, -12:, :6] = oc[:, idx, -13:-12, :]
            x[:, idx, -12:, 6:12] = 0.0
            rel[:, idx] = 0.0
        y = self.obs_n[:, fut, :].permute(1, 0, 2, 3)
        ym = self.mask[:, fut, :].permute(1, 0, 2, 3)
        yp = self.obs[:, fut, :].permute(1, 0, 2, 3)
        ea = self.est[None].expand(B, -1, -1)
        return dict(x=x, y=y, ym=ym, yp=yp, ea=ea, rel=rel)


# ================================================================== 模型
class NodeEnc(nn.Module):
    """快速视图切片 z.unfold 代替慢核 F.unfold。"""

    def __init__(self, in_ch=16, pl=6, stride=3, d=80, nh=4, layers=2):
        super().__init__()
        self.pl, self.stride = pl, stride
        self.np = (48 - pl) // stride + 1
        self.embed = nn.Linear(in_ch * pl, d)
        self.pos = nn.Parameter(torch.zeros(1, self.np, d))
        self.enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, nh, d * 2, batch_first=True, dropout=0.1), layers)
        self.head = nn.Linear(self.np * d, d)

    def forward(self, x):
        M = x.shape[0]
        z = x.transpose(1, 2)                                # [M,16,48]
        p = z.unfold(2, self.pl, self.stride)                # [M,16,np,pl]
        p = p.permute(0, 2, 1, 3).reshape(M, self.np, -1)    # [M,np,16*pl]
        z = self.enc(self.embed(p) + self.pos)
        return self.head(z.flatten(1))


class QHeads(nn.Module):
    def __init__(self, d=80):
        super().__init__()
        self.fc = nn.ModuleList([nn.Linear(d, 24 * 11) for _ in range(6)])

    def forward(self, hvs):
        return torch.stack([fc(hv).view(hv.shape[0], hv.shape[1], 24, 11)
                            for fc, hv in zip(self.fc, hvs)], -2)


def construct_q(raw):
    """非交叉 11 分位：以 raw[...,5] 为中位数，左减右增 F.softplus。"""
    m = raw[..., 5]
    left, cur = [], m
    for k in [4, 3, 2, 1, 0]:
        cur = cur - F.softplus(raw[..., k]); left.append(cur)
    right, cur = [], m
    for k in [6, 7, 8, 9, 10]:
        cur = cur + F.softplus(raw[..., k]); right.append(cur)
    return torch.stack([left[4], left[3], left[2], left[1], left[0], m,
                        right[0], right[1], right[2], right[3], right[4]], -1)


def quantile_phys(qn, hub):
    """物理空间反标准化 + 零偏保序热力学硬投影。

    dew_proj = tmp - relu(tmp - dew)：dew<=tmp 时严格等于 dew（零偏差，Sterbenz 精确）；
    dew>tmp 时钳至 tmp，且对 (tmp, dew) 双单调非减。绝不截断 TMP<0。
    """
    q = qn * hub.std[None, :, None, :, None] + hub.mean[None, :, None, :, None]
    tmp = q[..., 0, :]
    dew = q[..., 1, :]
    q[..., 1, :] = tmp - F.relu(tmp - dew)
    q[..., 4, :] = torch.clamp(q[..., 4, :], min=0.0)
    return q


class GraphLayer(nn.Module):
    def __init__(self, d=80, nh=4):
        super().__init__()
        self.nh, self.dh = nh, d // nh
        self.q = nn.Linear(d, d); self.k = nn.Linear(d, d); self.v = nn.Linear(d, d)
        self.we = nn.Linear(3, d)
        self.att = nn.Parameter(torch.zeros(nh, 1))
        self.out = nn.Linear(d, d)
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))

    def forward(self, h, ea, ei):
        B, N, d = h.shape
        q = self.q(h).view(B, N, self.nh, self.dh)
        k = self.k(h).view(B, N, self.nh, self.dh)
        v = self.v(h).view(B, N, self.nh, self.dh)
        e = self.we(ea)
        e = e.view(1, -1, self.nh, self.dh) if ea.dim() == 2 else e.view(B, -1, self.nh, self.dh)
        s, dd = ei[0], ei[1]
        score = F.leaky_relu(q[:, dd] + k[:, s] + e, negative_slope=0.2).sum(-1) \
            / math.sqrt(self.dh) + self.att.view(1, 1, self.nh)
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


class GeoAttn(nn.Module):
    def __init__(self, d=80, nh=4):
        super().__init__()
        self.nh, self.dh = nh, d // nh
        self.q = nn.Linear(d, d); self.k = nn.Linear(d, d); self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.alpha = nn.Parameter(torch.zeros(nh))
        self.L = nn.Parameter(torch.zeros(nh) + math.log(400))
        self.geomlp = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, nh))
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))

    def forward(self, h, pair, rel):
        B, N, d = h.shape
        q = self.q(h).view(B, N, self.nh, self.dh)
        k = self.k(h).view(B, N, self.nh, self.dh)
        v = self.v(h).view(B, N, self.nh, self.dh)
        sc = torch.einsum("bihd,bjhd->bhij", q, k).float() / math.sqrt(self.dh)
        dist = pair[..., 2] * 500.0
        logterm = torch.log1p(dist[None] / F.softplus(self.L)[:, None, None])
        bias = -F.softplus(self.alpha)[:, None, None] * logterm + self.geomlp(pair).permute(2, 0, 1)
        bias = bias[None] + torch.log(rel.clamp_min(0) + 0.05)[:, None, None, :]
        al = torch.softmax(sc + bias, -1).to(v.dtype)
        out = torch.einsum("bhij,bjhd->bihd", al, v).reshape(B, N, d)
        h = self.ln1(h + self.o(out))
        return self.ln2(h + self.ff(h))


class SuperBranch(nn.Module):
    """M=16 超节点分支（可选地理锚定 + 可选可靠度偏置；无任何死参数）。"""

    def __init__(self, hub, d=80, ds=48, nh=4, M=16, use_geo=True, use_rel=True):
        super().__init__()
        self.M, self.ds, self.nh, self.dh = M, ds, nh, ds // nh
        self.use_geo, self.use_rel = use_geo, use_rel
        self.qs = nn.Parameter(torch.randn(1, M, ds) * 0.02)
        self.k1 = nn.Linear(d, ds)
        self.v1 = nn.Linear(d, ds)
        if use_geo:
            self.alpha_in = nn.Parameter(torch.zeros(nh))
            self.L_in = nn.Parameter(torch.zeros(nh) + math.log(400))
            self.mlp_in = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, nh))
        self.blocks = nn.ModuleList([
            nn.ModuleDict(dict(
                q=nn.Linear(ds, ds), k=nn.Linear(ds, ds), v=nn.Linear(ds, ds), o=nn.Linear(ds, ds),
                ln1=nn.LayerNorm(ds), ln2=nn.LayerNorm(ds),
                ff=nn.Sequential(nn.Linear(ds, ds * 2), nn.GELU(), nn.Linear(ds * 2, ds))))
            for _ in range(2)])
        if use_geo:
            self.self_alpha = nn.Parameter(torch.zeros(nh))
            self.self_L = nn.Parameter(torch.zeros(nh) + math.log(400))
            self.self_mlp = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, nh))
            ap = np.zeros((M, M, 3), np.float32)
            A = hub.anchor.cpu().numpy()[:M]
            for i in range(M):
                ddx = (A[:, 1] - A[i, 1]) * np.cos(np.deg2rad((A[:, 0] + A[i, 0]) / 2)) * 111.32
                ddy = (A[:, 0] - A[i, 0]) * 111.32
                ap[i, :, 0] = ddx / 500
                ap[i, :, 1] = ddy / 500
                ap[i, :, 2] = np.sqrt(ddx ** 2 + ddy ** 2) / 500
            self.register_buffer("anchor_pair", torch.tensor(ap, device=DEV))
        self.q2 = nn.Linear(d, ds)
        self.k2 = nn.Linear(ds, ds)
        self.v2 = nn.Linear(ds, ds)
        if use_geo:
            self.alpha_out = nn.Parameter(torch.zeros(nh))
            self.L_out = nn.Parameter(torch.zeros(nh) + math.log(400))
            self.mlp_out = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, nh))
        self.out = nn.Linear(ds, d)

    def forward(self, h0, hub, rel):
        B, N, d = h0.shape
        H, dh, M = self.nh, self.dh, self.M
        q = self.qs.expand(B, -1, -1).view(B, M, H, dh)
        k = self.k1(h0).view(B, N, H, dh)
        v = self.v1(h0).view(B, N, H, dh)
        sc = torch.einsum("bmhd,bnhd->bhmn", q, k).float() / math.sqrt(dh)
        bias = torch.zeros(B, H, M, N, device=h0.device)
        if self.use_rel:
            bias = bias + torch.log(rel.clamp_min(0) + 0.05)[:, None, None, :]
        if self.use_geo:
            dd = hub.anchor_dist.t()                                   # [M,N]
            pair = torch.stack([hub.anchor_dx.t() / 500, hub.anchor_dy.t() / 500, dd / 500], -1)
            gb = -F.softplus(self.alpha_in)[:, None, None] * torch.log1p(
                dd[None] / F.softplus(self.L_in)[:, None, None])
            gb = gb + self.mlp_in(pair).permute(2, 0, 1)[None]
            bias = bias + gb
        S = torch.einsum("bhmn,bnhd->bmhd", torch.softmax(sc + bias, -1).to(v.dtype), v)
        S = S.reshape(B, M, self.ds)

        for blk in self.blocks:
            sq = blk["q"](S).view(B, M, H, dh)
            sk = blk["k"](S).view(B, M, H, dh)
            sv = blk["v"](S).view(B, M, H, dh)
            ss = torch.einsum("bihd,bjhd->bhij", sq, sk).float() / math.sqrt(dh)
            if self.use_geo:
                ap = self.anchor_pair
                gb = -F.softplus(self.self_alpha)[:, None, None] * torch.log1p(
                    ap[..., 2][None] * 500 / F.softplus(self.self_L)[:, None, None])
                gb = gb + self.self_mlp(ap).permute(2, 0, 1)
                ss = ss + gb[None]
            a = torch.softmax(ss, -1).to(sv.dtype)
            upd = torch.einsum("bhij,bjhd->bihd", a, sv).reshape(B, M, self.ds)
            S = blk["ln1"](S + blk["o"](upd))
            S = blk["ln2"](S + blk["ff"](S))

        q2 = self.q2(h0).view(B, N, H, dh)
        k2 = self.k2(S).view(B, M, H, dh)
        v2 = self.v2(S).view(B, M, H, dh)
        sc2 = torch.einsum("bnhd,bmhd->bhnm", q2, k2).float() / math.sqrt(dh)
        if self.use_geo:
            dd = hub.anchor_dist                                         # [N,M]
            pair = torch.stack([-hub.anchor_dx / 500, -hub.anchor_dy / 500, dd / 500], -1)
            gb = -F.softplus(self.alpha_out)[:, None, None] * torch.log1p(
                dd[None] / F.softplus(self.L_out)[:, None, None])
            gb = gb + self.mlp_out(pair).permute(2, 0, 1)[None]
            sc2 = sc2 + gb
        hs = torch.einsum("bhnm,bmhd->bnhd", torch.softmax(sc2, -1).to(v2.dtype), v2)
        return self.out(hs.reshape(B, N, self.ds))


class FixedGeoPoolBranch(nn.Module):
    """M=16=4x4 固定地理高斯核池化/插值（无学习 Q/K 交叉注意力）。"""

    def __init__(self, hub, d=80, ds=48, nh=4, M=16, sigma=350.0):
        super().__init__()
        self.M, self.ds, self.nh, self.dh = M, ds, nh, ds // nh
        self.v1 = nn.Linear(d, ds)
        self.v2 = nn.Linear(ds, ds)
        self.out = nn.Linear(ds, d)
        self.blocks = nn.ModuleList([
            nn.ModuleDict(dict(
                q=nn.Linear(ds, ds), k=nn.Linear(ds, ds), v=nn.Linear(ds, ds), o=nn.Linear(ds, ds),
                ln1=nn.LayerNorm(ds), ln2=nn.LayerNorm(ds),
                ff=nn.Sequential(nn.Linear(ds, ds * 2), nn.GELU(), nn.Linear(ds * 2, ds))))
            for _ in range(2)])
        dd = hub.anchor_dist.cpu().numpy()                              # [N,M]
        kern = np.exp(-dd ** 2 / (2 * sigma ** 2)).astype(np.float32)   # [N,M]
        wout = kern / np.maximum(kern.sum(1, keepdims=True), 1e-12)
        self.register_buffer("kern", torch.tensor(kern, device=DEV))    # [N,M]
        self.register_buffer("wout", torch.tensor(wout, device=DEV))    # [N,M]

    def forward(self, h0, hub, rel):
        B, N, d = h0.shape
        H, dh, M = self.nh, self.dh, self.M
        v1 = self.v1(h0).view(B, N, H, dh)
        g = (rel + 0.05).unsqueeze(1)                                   # [B,1,N]
        num = g * self.kern.t().unsqueeze(0)                            # [B,M,N]
        Wm = num / num.sum(-1, keepdim=True).clamp_min(1e-9)
        S = torch.einsum("bmn,bnhd->bmhd", Wm.to(v1.dtype), v1).reshape(B, M, self.ds)
        for blk in self.blocks:
            sq = blk["q"](S).view(B, M, H, dh)
            sk = blk["k"](S).view(B, M, H, dh)
            sv = blk["v"](S).view(B, M, H, dh)
            ss = torch.einsum("bihd,bjhd->bhij", sq, sk).float() / math.sqrt(dh)
            a = torch.softmax(ss, -1).to(sv.dtype)
            upd = torch.einsum("bhij,bjhd->bihd", a, sv).reshape(B, M, self.ds)
            S = blk["ln1"](S + blk["o"](upd))
            S = blk["ln2"](S + blk["ff"](S))
        v2 = self.v2(S).view(B, M, H, dh)
        hs = torch.einsum("nm,bmhd->bnhd", self.wout.to(v2.dtype), v2)
        return self.out(hs.reshape(B, N, self.ds))


class Base(nn.Module):
    def __init__(self, d=80):
        super().__init__()
        self.enc = NodeEnc(16, 6, 3, d)
        self.heads = QHeads(d)
        self.d = d


class G1(Base):
    """3 维静态几何边 GraphLayer ×2 + 2 残差 FFN。"""

    def __init__(self, d=80):
        super().__init__(d)
        self.g1 = GraphLayer(d)
        self.g2 = GraphLayer(d)
        self.ff1 = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))
        self.ff2 = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))

    def forward(self, x, ea, hub, rel):
        B, N = x.shape[:2]
        h = self.enc(x.reshape(B * N, 48, 16)).view(B, N, self.d)
        h = self.g1(h, ea, hub.edge_index)
        h = self.g2(h, ea, hub.edge_index)
        h = h + self.ff1(h)
        h = h + self.ff2(h)
        return self.heads([h] * 6)


class G2(Base):
    """稠密 O(N^2) 全局几何自注意力参照。"""

    def __init__(self, d=80):
        super().__init__(d)
        self.a1 = GeoAttn(d)
        self.a2 = GeoAttn(d)
        self.ff1 = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))
        self.ff2 = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))

    def forward(self, x, ea, hub, rel):
        B, N = x.shape[:2]
        h = self.enc(x.reshape(B * N, 48, 16)).view(B, N, self.d)
        h = self.a1(h, hub.pair_geo, rel)
        h = self.a2(h, hub.pair_geo, rel)
        h = h + self.ff1(h)
        h = h + self.ff2(h)
        return self.heads([h] * 6)


class M16Model(Base):
    """等 M=16 消融模型族：free / fixed / syn / syn_norel。"""

    KINDS = ("free", "fixed", "syn", "syn_norel")

    def __init__(self, hub, kind="syn", d=80):
        super().__init__(d)
        assert kind in self.KINDS, kind
        self.kind = kind
        self.g1 = GraphLayer(d)
        self.g2 = GraphLayer(d)
        if kind == "fixed":
            self.sup = FixedGeoPoolBranch(hub, d)
        elif kind == "free":
            self.sup = SuperBranch(hub, d, use_geo=False, use_rel=True)
        elif kind == "syn_norel":
            self.sup = SuperBranch(hub, d, use_geo=True, use_rel=False)
        else:
            self.sup = SuperBranch(hub, d, use_geo=True, use_rel=True)
        self.gates = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * d, 32), nn.GELU(), nn.Linear(32, d)) for _ in range(6)])
        for g in self.gates:
            nn.init.zeros_(g[-1].weight)
            g[-1].bias.data.fill_(-2.0)

    def forward(self, x, ea, hub, rel):
        B, N = x.shape[:2]
        h0 = self.enc(x.reshape(B * N, 48, 16)).view(B, N, self.d)
        hloc = self.g2(self.g1(h0, ea, hub.edge_index), ea, hub.edge_index)
        hsyn = self.sup(h0, hub, rel)
        hvs = []
        for v in range(6):
            g = torch.sigmoid(self.gates[v](torch.cat([hloc, hsyn], -1)))
            hvs.append(F.layer_norm(hloc + g * hsyn, (self.d,)))
        return self.heads(hvs)


def build(kind, hub, d=80):
    if kind == "g1":
        return G1(d)
    if kind == "g2":
        return G2(d)
    if kind == "free":
        return M16Model(hub, "free", d)
    if kind == "fixed":
        return M16Model(hub, "fixed", d)
    if kind == "norel":
        return M16Model(hub, "syn_norel", d)
    return M16Model(hub, "syn", d)


# ================================================================== 损失/训练/推理
def total_loss(model, hub, b, lam=0.25):
    q = construct_q(model(b["x"], b["ea"], hub, b["rel"]).float())
    Lc = 0.0
    for k in range(6):
        m = b["ym"][..., k] > 0.5
        Lc = Lc + (trap_crps(q[..., k, :], b["y"][..., k]) * m).sum() / m.sum().clamp_min(1)
    Lc = Lc / 6
    Ltw, cnt = 0.0, 0
    for k in [0, 1, 4, 5]:
        if k == 5:
            tau = ((hub.thr["slp"][:, 2][None] - hub.mean[:, 5]) / hub.std[:, 5])[:, :, None]
            dr = "low"
        else:
            key = "tmp" if k == 0 else ("dew" if k == 1 else "wspd")
            tau = ((hub.thr[key][:, 3][None] - hub.mean[:, k]) / hub.std[:, k])[:, :, None]
            dr = "high"
        m = b["ym"][..., k] > 0.5
        Ltw = Ltw + (trap_twcrps(q[..., k, :], b["y"][..., k], tau, dr) * m).sum() / m.sum().clamp_min(1)
        cnt += 1
    return Lc + lam * (Ltw / cnt)


def val_hs_uniform(hub, n=256):
    """2021 全年均匀 n 快照（覆盖四季）。"""
    idx = np.linspace(0, len(hub.h_va) - 1, n).round().astype(int)
    return hub.h_va[np.unique(idx)]


def _val(model, hub, hs, lam):
    model.eval(); tot = 0.0; n = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
        for i in range(0, len(hs), 128):
            tot += float(total_loss(model, hub, hub.batch(hs[i:i + 128]), lam)); n += 1
    return tot / max(n, 1)


def train_model(hub, kind, tag, seed, ckpt_dir, epochs=20, bs=128, min_epochs=12,
                patience=5, lam=0.25, lr=2e-3, logf=None):
    set_seed(seed)
    model = build(kind, hub).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    hs_all = hub.h_tr                                   # 严禁 [::2] 缩水
    n = len(hs_all); steps = math.ceil(n / bs)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps)
    vhs = val_hs_uniform(hub)
    best = (1e18, None, 0); bad = 0
    rng = np.random.default_rng(seed)
    t0 = time.time(); amp = torch.cuda.is_available()
    for ep in range(epochs):
        model.train(); perm = rng.permutation(n); run = 0.0
        for i in range(0, n, bs):
            b = hub.batch(hs_all[perm[i:i + bs]])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                loss = total_loss(model, hub, b, lam)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); run += float(loss)
        vl = _val(model, hub, vhs, lam)
        if vl < best[0]:
            best = (vl, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep); bad = 0
        else:
            bad += 1
        msg = f"  [{tag}] ep{ep:02d} train {run/steps:.4f} val {vl:.4f} bad {bad}"
        print(msg, flush=True)
        if logf is not None:
            logf.write(msg + "\n"); logf.flush()
        if ep + 1 >= min_epochs and bad >= patience:
            break
    model.load_state_dict(best[1]); model.eval()
    os.makedirs(ckpt_dir, exist_ok=True)
    torch.save(best[1], os.path.join(ckpt_dir, f"{tag}.pt"))
    msg = (f"  [{tag}] best_val {best[0]:.4f} best_ep {best[2]} "
           f"time {(time.time()-t0)/60:.1f}min params {sum(p.numel() for p in model.parameters())/1e3:.0f}k")
    print(msg, flush=True)
    if logf is not None:
        logf.write(msg + "\n"); logf.flush()
    return model


@torch.no_grad()
def infer(hub, model, hs, bs=64, stress=None):
    """返回逐样本 RAW 数组（float32），供下游全部指标/校准/分层使用。"""
    keys = ["crps", "tw95", "tw99", "point", "q05", "q10", "q50", "q90", "q95", "p95"]
    VINF = ["TMP", "DEW", "WSPD", "WB", "SLP"]
    st = {v: {k: [] for k in keys} for v in VINF}
    yms = {v: [] for v in VINF}
    rels, viols = [], []
    amp = torch.cuda.is_available()
    model.eval()
    for i in range(0, len(hs), bs):
        b = hub.batch(hs[i:i + bs], stress)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            raw = model(b["x"], b["ea"], hub, b["rel"])
        q = quantile_phys(construct_q(raw.float()), hub)
        viols.append(float((q[..., 1, :] > q[..., 0, :] + 1e-6).float().mean()))
        qs = {"TMP": q[..., 0, :], "DEW": q[..., 1, :], "WSPD": q[..., 4, :],
              "WB": wetbulb(q[..., 0, :], q[..., 1, :]), "SLP": q[..., 5, :]}
        yp = b["yp"]
        true = {"TMP": yp[..., 0], "DEW": yp[..., 1], "WSPD": yp[..., 4],
                "WB": wetbulb(yp[..., 0], yp[..., 1]), "SLP": yp[..., 5]}
        ymv = {"TMP": b["ym"][..., 0] > 0.5, "DEW": b["ym"][..., 1] > 0.5,
               "WSPD": b["ym"][..., 4] > 0.5,
               "WB": (b["ym"][..., 0] > 0.5) & (b["ym"][..., 1] > 0.5),
               "SLP": b["ym"][..., 5] > 0.5}
        for v in st:
            qv = qs[v]; dr = DIRN[v]; th = hub.thr[VKEY[v]]
            t95 = (th[:, 4] if dr == "high" else th[:, 1])[None, :, None]
            t99 = (th[:, 5] if dr == "high" else th[:, 0])[None, :, None]
            st[v]["point"].append((qv * W).sum(-1).float().cpu().numpy())
            st[v]["crps"].append(trap_crps(qv, true[v]).float().cpu().numpy())
            st[v]["tw95"].append(trap_twcrps(qv, true[v], t95, dr).float().cpu().numpy())
            st[v]["tw99"].append(trap_twcrps(qv, true[v], t99, dr).float().cpu().numpy())
            for name, idx in [("q05", 2), ("q10", 3), ("q50", 5), ("q90", 7), ("q95", 8)]:
                st[v][name].append(qv[..., idx].float().cpu().numpy())
            st[v]["p95"].append(prob_exceed(qv, t95, dr).float().cpu().numpy())
            yms[v].append(ymv[v].cpu().numpy())
        rels.append(b["rel"].float().cpu().numpy())
    out = {v: {k: np.concatenate(st[v][k]) for k in keys} for v in st}
    out["ym"] = {v: np.concatenate(yms[v]) for v in yms}
    out["rel"] = np.concatenate(rels)
    out["viol"] = float(np.mean(viols)) if viols else 0.0
    return out
