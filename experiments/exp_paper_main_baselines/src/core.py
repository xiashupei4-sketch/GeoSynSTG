# -*- coding: utf-8 -*-
"""批次1 core.py —— 统一概率框架 + GeoSynSTG + 8 个外部 SOTA 基线（纯 PyTorch 自包含）。

所有模型共享：
  x [B,N,48,16] = 6 维因果 LOCF 标准化 + 6 维实测掩码 + 4 维时间周期编码；
  末端 construct_q(11 非交叉分位) + quantile_phys(零偏热力学硬投影) + QHeads；
  梯形 CRPS + 0.25 * twCRPS(u90/10)。
softmax / scatter_softmax / rfft 全部显式 FP32。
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
W = torch.tensor([0.0175, 0.02, 0.0375, 0.10, 0.20, 0.25, 0.20, 0.10, 0.0375, 0.02, 0.0175], device=DEV)

VARS = ["TMP", "DEW", "WSPD", "WB", "SLP"]
DIRN = {"TMP": "high", "DEW": "high", "WSPD": "high", "WB": "high", "SLP": "low"}
KTHR = {"TMP": "tmp", "DEW": "dew", "WSPD": "wspd", "WB": "wb", "SLP": "slp"}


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
        disc = json.load(open(os.path.join(CACHE, "discovery.json"), encoding="utf-8"))
        self.causal_dir = disc["causal_dir"]
        self.raw_dir = disc["raw_dir"]
        d = np.load(os.path.join(self.raw_dir, "data.npz"))
        m = np.load(os.path.join(self.raw_dir, "meta.npz"), allow_pickle=True)
        dc = np.load(os.path.join(self.causal_dir, "data_causal.npz"))
        st = np.load(disc["stats_path"])

        self.N = d["obs"].shape[0]
        self.T = d["obs"].shape[1]
        assert (self.N, self.T) == (100, 87648), (self.N, self.T)
        assert tuple(dc["obs_causal"].shape) == (100, 87648, 6)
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

        # 全站对几何 [N,N,3]：dx/500, dy/500, d/500
        ddx = (lo[None, :] - lo[:, None]) * np.cos(np.deg2rad((la[None, :] + la[:, None]) / 2)) * 111.32
        ddy = (la[None, :] - la[:, None]) * 111.32
        D = np.sqrt(ddx ** 2 + ddy ** 2)
        dxy = np.stack([ddx / 500, ddy / 500, D / 500], -1).astype(np.float32)
        self.pair_geo = torch.tensor(dxy, device=DEV)
        self.D = D

        # ---- STGCN 对称归一化高斯邻接（k=8, sigma=250km, 含自环）----
        Wg = np.zeros((self.N, self.N), np.float32)
        for i in range(self.N):
            idx = np.argsort(D[i])[1:9]
            Wg[i, idx] = np.exp(-D[i, idx] ** 2 / (2 * 250.0 ** 2))
        Wg = np.maximum(Wg, Wg.T)
        A = Wg + np.eye(self.N, dtype=np.float32)
        deg = A.sum(1)
        Din = np.diag(1.0 / np.sqrt(deg))
        self.A_tilde = torch.tensor(Din @ A @ Din, device=DEV, dtype=torch.float32)
        self.A_tilde2 = self.A_tilde @ self.A_tilde
        # ---- GraphWaveNet 静态转移矩阵 ----
        Wn = Wg + np.eye(self.N, dtype=np.float32)
        self.P_f = torch.tensor(Wn / Wn.sum(1, keepdims=True), device=DEV, dtype=torch.float32)
        self.P_b = torch.tensor((Wn.T) / Wn.T.sum(1, keepdims=True), device=DEV, dtype=torch.float32)

        # ---- Corrformer 4x4 区域簇（按到 16 锚点最近距离划分）----
        cl = np.argmin(self.anchor_dist.cpu().numpy(), axis=1)
        self.cluster = torch.tensor(cl, device=DEV, dtype=torch.long)
        C = np.zeros((16, self.N), np.float32)
        for k in range(16):
            idx = np.flatnonzero(cl == k)
            if len(idx):
                C[k, idx] = 1.0 / len(idx)
        self.cluster_pool = torch.tensor(C, device=DEV)
        cnt = np.bincount(cl, minlength=16)
        self.cluster_valid = torch.tensor(cnt > 0, device=DEV)
        km = np.zeros((16, 16), np.float32)
        km[:, cnt == 0] = -1e9          # 空簇作为 key 时被完全屏蔽
        self.cluster_key_mask = torch.tensor(km, device=DEV)
        cm = np.zeros((self.N, self.N), np.float32)
        for i in range(self.N):
            cm[i][cl != cl[i]] = -1e9
        self.cluster_mask = torch.tensor(cm, device=DEV, dtype=torch.float32)

        print(f"DataHub {DEV}: N={self.N} T={self.T} edges={self.edge_index.shape[1]} "
              f"snap tr/va/te={len(self.h_tr)}/{len(self.h_va)}/{len(self.h_te)} "
              f"clusters={np.bincount(cl, minlength=16).tolist()}")

    def batch(self, hs, stress=None):
        hs_t = torch.as_tensor(np.asarray(hs), device=DEV, dtype=torch.long)
        hist = hs_t[:, None] + torch.arange(-47, 1, device=DEV)[None, :]
        fut = hs_t[:, None] + torch.arange(1, 25, device=DEV)[None, :]
        B = len(hs_t)
        oc = self.obs_causal_n[:, hist, :].permute(1, 0, 2, 3)
        mask_h = self.mask[:, hist, :].permute(1, 0, 2, 3)
        hod = (hist % 24).float() / 24
        doy = (hist % 8760).float() / 8760
        tenc = torch.stack([torch.sin(2 * torch.pi * hod), torch.cos(2 * torch.pi * hod),
                            torch.sin(2 * torch.pi * doy), torch.cos(2 * torch.pi * doy)], -1)
        tenc = tenc[:, None].expand(B, self.N, 48, 4)
        x = torch.cat([oc, mask_h, tenc], -1)
        rel = mask_h[:, :, -12:, :].mean(dim=(2, 3))
        if stress is not None:
            idx = torch.as_tensor(np.asarray(stress), device=DEV, dtype=torch.long)
            x[:, idx, -12:, :6] = oc[:, idx, -13:-12, :]
            x[:, idx, -12:, 6:12] = 0.0
            rel[:, idx] = 0.0
        y = self.obs_n[:, fut, :].permute(1, 0, 2, 3)
        ym = self.mask[:, fut, :].permute(1, 0, 2, 3)
        yp = self.obs[:, fut, :].permute(1, 0, 2, 3)
        ea = self.est[None].expand(B, -1, -1)
        return dict(x=x, y=y, ym=ym, yp=yp, ea=ea, rel=rel)


# ================================================================== 公共头/损失
class NodeEnc(nn.Module):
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
        z = x.transpose(1, 2)
        p = z.unfold(2, self.pl, self.stride)
        p = p.permute(0, 2, 1, 3).reshape(M, self.np, -1)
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
    q = qn * hub.std[None, :, None, :, None] + hub.mean[None, :, None, :, None]
    tmp = q[..., 0, :]
    dew = q[..., 1, :]
    q[..., 1, :] = tmp - F.relu(tmp - dew)      # 合法 dew<=tmp 严格零偏差（Sterbenz 精确）
    q[..., 4, :] = torch.clamp(q[..., 4, :], min=0.0)
    return q


class Base(nn.Module):
    def __init__(self, d=80, heads=True):
        super().__init__()
        self.d = d
        self.heads = QHeads(d) if heads else None


# ================================================================== GeoSynSTG
class GraphLayer(nn.Module):
    """几何边 GATv2 风格：q+k+e -> LeakyReLU -> /sqrt(dh)，FP32 scatter-softmax。"""

    def __init__(self, d=80, nh=4):
        super().__init__()
        self.nh, self.dh = nh, d // nh
        self.q = nn.Linear(d, d); self.k = nn.Linear(d, d); self.v = nn.Linear(d, d)
        self.we = nn.Linear(3, d)
        self.att = nn.Parameter(torch.zeros(nh, 1))
        self.out = nn.Linear(d, d)
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))

    def forward(self, h, ea, ei, rel=None):
        B, N, d = h.shape
        q = self.q(h).view(B, N, self.nh, self.dh)
        k = self.k(h).view(B, N, self.nh, self.dh)
        v = self.v(h).view(B, N, self.nh, self.dh)
        e = self.we(ea)
        e = e.view(1, -1, self.nh, self.dh) if ea.dim() == 2 else e.view(B, -1, self.nh, self.dh)
        s, dd = ei[0], ei[1]
        score = F.leaky_relu(q[:, dd] + k[:, s] + e, negative_slope=0.2).sum(-1) \
            / math.sqrt(self.dh) + self.att.view(1, 1, self.nh)
        if rel is not None:                                   # LocRel：源节点可靠度边偏置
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


class SuperBranch(nn.Module):
    """16 地理锚定超节点：Station→Super / Super↔Super / Super→Station，双向独立参数。"""

    def __init__(self, hub, d=80, ds=48, nh=4, M=16):
        super().__init__()
        self.M, self.ds, self.nh, self.dh = M, ds, nh, ds // nh
        self.qs = nn.Parameter(torch.randn(1, M, ds) * 0.02)
        self.k1 = nn.Linear(d, ds); self.v1 = nn.Linear(d, ds)
        self.alpha_in = nn.Parameter(torch.zeros(nh))
        self.L_in = nn.Parameter(torch.zeros(nh) + math.log(400))
        self.mlp_in = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, nh))
        self.blocks = nn.ModuleList([
            nn.ModuleDict(dict(
                q=nn.Linear(ds, ds), k=nn.Linear(ds, ds), v=nn.Linear(ds, ds), o=nn.Linear(ds, ds),
                ln1=nn.LayerNorm(ds), ln2=nn.LayerNorm(ds),
                ff=nn.Sequential(nn.Linear(ds, ds * 2), nn.GELU(), nn.Linear(ds * 2, ds))))
            for _ in range(2)])
        self.self_alpha = nn.Parameter(torch.zeros(nh))
        self.self_L = nn.Parameter(torch.zeros(nh) + math.log(400))
        self.self_mlp = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, nh))
        ap = np.zeros((M, M, 3), np.float32)
        A = hub.anchor.cpu().numpy()[:M]
        for i in range(M):
            ddx = (A[:, 1] - A[i, 1]) * np.cos(np.deg2rad((A[:, 0] + A[i, 0]) / 2)) * 111.32
            ddy = (A[:, 0] - A[i, 0]) * 111.32
            ap[i, :, 0] = ddx / 500; ap[i, :, 1] = ddy / 500
            ap[i, :, 2] = np.sqrt(ddx ** 2 + ddy ** 2) / 500
        self.register_buffer("anchor_pair", torch.tensor(ap, device=DEV))
        self.q2 = nn.Linear(d, ds); self.k2 = nn.Linear(ds, ds); self.v2 = nn.Linear(ds, ds)
        self.alpha_out = nn.Parameter(torch.zeros(nh))
        self.L_out = nn.Parameter(torch.zeros(nh) + math.log(400))
        self.mlp_out = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, nh))
        self.out = nn.Linear(ds, d)

    def forward(self, h0, hub, rel, ret_attn=False):
        B, N, d = h0.shape
        H, dh, M = self.nh, self.dh, self.M
        q = self.qs.expand(B, -1, -1).view(B, M, H, dh)
        k = self.k1(h0).view(B, N, H, dh)
        v = self.v1(h0).view(B, N, H, dh)
        sc = torch.einsum("bmhd,bnhd->bhmn", q, k).float() / math.sqrt(dh)
        dd = hub.anchor_dist.t()
        pair = torch.stack([hub.anchor_dx.t() / 500, hub.anchor_dy.t() / 500, dd / 500], -1)
        gb = -F.softplus(self.alpha_in)[:, None, None] * torch.log1p(
            dd[None] / F.softplus(self.L_in)[:, None, None])
        gb = gb + self.mlp_in(pair).permute(2, 0, 1)[None]
        bias = torch.log(rel.clamp_min(0) + 0.05)[:, None, None, :] + gb
        A_in = torch.softmax(sc + bias, -1).to(v.dtype)          # [B,H,M,N]
        S = torch.einsum("bhmn,bnhd->bmhd", A_in, v).reshape(B, M, self.ds)

        for blk in self.blocks:
            sq = blk["q"](S).view(B, M, H, dh)
            sk = blk["k"](S).view(B, M, H, dh)
            sv = blk["v"](S).view(B, M, H, dh)
            ss = torch.einsum("bihd,bjhd->bhij", sq, sk).float() / math.sqrt(dh)
            ap = self.anchor_pair
            gb2 = -F.softplus(self.self_alpha)[:, None, None] * torch.log1p(
                ap[..., 2][None] * 500 / F.softplus(self.self_L)[:, None, None])
            gb2 = gb2 + self.self_mlp(ap).permute(2, 0, 1)[None]
            a = torch.softmax(ss + gb2, -1).to(sv.dtype)
            upd = torch.einsum("bhij,bjhd->bihd", a, sv).reshape(B, M, self.ds)
            S = blk["ln1"](S + blk["o"](upd))
            S = blk["ln2"](S + blk["ff"](S))

        q2 = self.q2(h0).view(B, N, H, dh)
        k2 = self.k2(S).view(B, M, H, dh)
        v2 = self.v2(S).view(B, M, H, dh)
        sc2 = torch.einsum("bnhd,bmhd->bhnm", q2, k2).float() / math.sqrt(dh)
        dd2 = hub.anchor_dist
        pair2 = torch.stack([-hub.anchor_dx / 500, -hub.anchor_dy / 500, dd2 / 500], -1)
        gb3 = -F.softplus(self.alpha_out)[:, None, None] * torch.log1p(
            dd2[None] / F.softplus(self.L_out)[:, None, None])
        gb3 = gb3 + self.mlp_out(pair2).permute(2, 0, 1)[None]
        A_out = torch.softmax(sc2 + gb3, -1).to(v2.dtype)         # [B,H,N,M]
        hs = torch.einsum("bhnm,bmhd->bnhd", A_out, v2)
        out = self.out(hs.reshape(B, N, self.ds))
        if ret_attn:
            return out, A_in.float().mean(1), A_out.float().mean(1)   # [B,M,N], [B,N,M]
        return out


class GeoSynSTG(Base):
    def __init__(self, hub, d=80):
        super().__init__(d, heads=False)
        # 与先前封板实现保持完全一致的参数初始化顺序：enc -> heads -> g1/g2 -> sup -> gates
        self.enc = NodeEnc(16, 6, 3, d)
        self.heads = QHeads(d)
        self.g1 = GraphLayer(d)
        self.g2 = GraphLayer(d)
        self.sup = SuperBranch(hub, d)
        self.gates = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * d, 32), nn.GELU(), nn.Linear(32, d)) for _ in range(6)])
        for g in self.gates:
            nn.init.zeros_(g[-1].weight)
            g[-1].bias.data.fill_(-2.0)
        self.last = nn.Linear(16, d)          # LastSkip：末 1h 原始输入直连（+1,360 参数）

    def forward(self, x, ea, hub, rel, ret_gate=False):
        B, N = x.shape[:2]
        h0 = self.enc(x.reshape(B * N, 48, 16)).view(B, N, self.d)
        h0 = h0 + self.last(x[:, :, -1, :])
        hloc = self.g2(self.g1(h0, ea, hub.edge_index, rel), ea, hub.edge_index, rel)
        hsyn = self.sup(h0, hub, rel)
        hvs, gs = [], []
        for v in range(6):
            g = torch.sigmoid(self.gates[v](torch.cat([hloc, hsyn], -1)))
            gs.append(g)
            hvs.append(F.layer_norm(hloc + g * hsyn, (self.d,)))
        raw = self.heads(hvs)
        if ret_gate:
            return raw, torch.stack([g.mean(-1) for g in gs], 0)   # [6,B,N]
        return raw


# ================================================================== 1. PatchTST
class PatchTST(Base):
    def __init__(self, d=80):
        super().__init__(d)
        self.enc = NodeEnc(16, 6, 3, d)
        self.blocks = nn.ModuleList([
            nn.ModuleDict(dict(ln=nn.LayerNorm(d),
                               ff=nn.Sequential(nn.Linear(d, 320), nn.GELU(), nn.Dropout(0.1),
                                                nn.Linear(320, d)))) for _ in range(3)])

    def forward(self, x, ea, hub, rel):
        B, N = x.shape[:2]
        h = self.enc(x.reshape(B * N, 48, 16)).view(B, N, self.d)
        for blk in self.blocks:
            h = h + blk["ff"](blk["ln"](h))
        return self.heads([h] * 6)


# ================================================================== 2. LSTM
class LSTMProb(Base):
    def __init__(self, d=80, hd=136):
        super().__init__(d)
        self.inp = nn.Linear(16, hd)
        self.lstm = nn.LSTM(hd, hd, num_layers=2, batch_first=True, dropout=0.1)
        self.proj = nn.Sequential(nn.Linear(2 * hd, d), nn.GELU(), nn.LayerNorm(d))

    def forward(self, x, ea, hub, rel):
        B, N = x.shape[:2]
        z = self.inp(x.reshape(B * N, 48, 16))
        o, _ = self.lstm(z)
        h = self.proj(torch.cat([o[:, -1], o.mean(1)], -1)).view(B, N, self.d)
        return self.heads([h] * 6)


# ================================================================== 3. iTransformer
class ITransformer(Base):
    def __init__(self, d=80):
        super().__init__(d)
        self.proj = nn.Sequential(nn.Linear(48 * 16, 128), nn.LayerNorm(128), nn.GELU(),
                                  nn.Linear(128, d))
        layer = nn.TransformerEncoderLayer(d, 4, 320, dropout=0.1, batch_first=True,
                                           norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 3)

    def forward(self, x, ea, hub, rel):
        B, N = x.shape[:2]
        h = self.enc(self.proj(x.reshape(B, N, -1)))
        return self.heads([h] * 6)


# ================================================================== 4. TimeMixer
class PDMBlock(nn.Module):
    def __init__(self, dm):
        super().__init__()
        self.pool = nn.AvgPool1d(5, stride=1, padding=2)
        self.mlp = nn.ModuleList([nn.Sequential(nn.Linear(dm, 2 * dm), nn.GELU(),
                                                nn.Linear(2 * dm, dm)) for _ in range(3)])
        self.ln = nn.ModuleList([nn.LayerNorm(dm) for _ in range(3)])
        self.down = nn.ModuleList([nn.Linear(dm, dm) for _ in range(2)])
        self.up = nn.ModuleList([nn.Linear(dm, dm) for _ in range(2)])

    def forward(self, zs):
        tr, se = [], []
        for z in zs:
            t = self.pool(z.transpose(1, 2)).transpose(1, 2)
            tr.append(t)
            se.append(z - t)
        s0, s1, s2 = se
        s1 = s1 + self.down[0](F.avg_pool1d(s0.transpose(1, 2), 2).transpose(1, 2))
        s2 = s2 + self.down[1](F.avg_pool1d(s1.transpose(1, 2), 2).transpose(1, 2))
        t0, t1, t2 = tr
        t1 = t1 + self.up[0](F.interpolate(t2.transpose(1, 2), scale_factor=2,
                                           mode="nearest").transpose(1, 2))
        t0 = t0 + self.up[1](F.interpolate(t1.transpose(1, 2), scale_factor=2,
                                           mode="nearest").transpose(1, 2))
        out = []
        for i, (s, t) in enumerate([(s0, t0), (s1, t1), (s2, t2)]):
            z = s + t
            out.append(self.ln[i](z + self.mlp[i](z)))
        return out


class TimeMixer(Base):
    def __init__(self, d=80, dm=48):
        super().__init__(d)
        self.dm = dm
        self.inp = nn.Linear(16, dm)
        self.pdm = nn.ModuleList([PDMBlock(dm) for _ in range(2)])
        self.fmm = nn.ModuleList([nn.Linear(48 * dm, d), nn.Linear(24 * dm, d), nn.Linear(12 * dm, d)])
        self.ln = nn.LayerNorm(d)

    def forward(self, x, ea, hub, rel):
        B, N = x.shape[:2]
        z = self.inp(x.reshape(B * N, 48, 16))
        zs = [z,
              F.avg_pool1d(z.transpose(1, 2), 2).transpose(1, 2),
              F.avg_pool1d(F.avg_pool1d(z.transpose(1, 2), 2), 2).transpose(1, 2)]
        for blk in self.pdm:
            zs = blk(zs)
        h = sum(self.fmm[i](zs[i].reshape(zs[i].shape[0], -1)) for i in range(3))
        h = self.ln(h).view(B, N, self.d)
        return self.heads([h] * 6)


# ================================================================== 5. STGCN
class CausalGLU(nn.Module):
    def __init__(self, cin, cout, k=3, dilation=1):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(cin, cout * 2, k, dilation=dilation)

    def forward(self, x):
        y = self.conv(F.pad(x, (self.pad, 0)))
        a, b = y.chunk(2, dim=1)
        return a * torch.sigmoid(b)


def _lin_t(lin, t):
    return lin(t.transpose(-1, -2)).transpose(-1, -2)


class STGCN(Base):
    def __init__(self, hub, d=80, c=104):
        super().__init__(d)
        self.c = c
        self.inp = nn.Linear(16, c)
        self.blocks = nn.ModuleList()
        for _ in range(2):
            self.blocks.append(nn.ModuleDict(dict(
                t1=CausalGLU(c, c), t2=CausalGLU(c, c),
                w=nn.ModuleList([nn.Linear(c, c) for _ in range(3)]),
                ln=nn.LayerNorm(c))))
        # 保留末时刻 / 近 6h 趋势 / 全局均值（修复时间顺序被池化抹平的问题）
        self.proj = nn.Sequential(nn.Linear(3 * c, d), nn.GELU(), nn.LayerNorm(d))

    def forward(self, x, ea, hub, rel):
        B, N = x.shape[:2]
        z = self.inp(x).permute(0, 1, 3, 2).contiguous()      # [B,N,c,48]
        A = hub.A_tilde.to(z.dtype); A2 = hub.A_tilde2.to(z.dtype)
        c = self.c
        for blk in self.blocks:
            t = blk["t1"](z.contiguous().reshape(B * N, c, 48)).reshape(B, N, c, 48)
            a1 = torch.einsum("nm,bnct->bmct", A, t)
            a2 = torch.einsum("nm,bnct->bmct", A2, t)
            u = _lin_t(blk["w"][0], t) + _lin_t(blk["w"][1], a1) + _lin_t(blk["w"][2], a2)
            u = F.gelu(u)
            # u 已经是 [B,N,c,48]，直接 reshape 到 Conv1d 输入（修复原转置导致的时间维错位）
            u = blk["t2"](u.contiguous().reshape(B * N, c, 48)).reshape(B, N, c, 48)
            z = blk["ln"]((z + u).transpose(-1, -2)).transpose(-1, -2)
        hs = torch.cat([z[..., -1], z[..., -6:].mean(-1), z.mean(-1)], -1)   # [B,N,3c]
        h = self.proj(hs)
        return self.heads([h] * 6)


# ================================================================== 6. GraphWaveNet
class GatedTCN(nn.Module):
    def __init__(self, c, k=3, dilation=1):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(c, 2 * c, k, dilation=dilation)

    def forward(self, x):
        y = self.conv(F.pad(x, (self.pad, 0)))
        a, b = y.chunk(2, dim=1)
        return torch.tanh(a) * torch.sigmoid(b)


class GraphWaveNet(Base):
    def __init__(self, hub, d=80, c=72, layers=4):
        super().__init__(d)
        self.c = c
        self.layers = layers
        self.inp = nn.Linear(16, c)
        self.E1 = nn.Parameter(torch.randn(hub.N, 16) * 0.1)
        self.E2 = nn.Parameter(torch.randn(hub.N, 16) * 0.1)
        self.tcn = nn.ModuleList([GatedTCN(c, 3, 2 ** i) for i in range(layers)])
        self.gw = nn.ModuleList([nn.ModuleList([nn.Linear(c, c) for _ in range(9)])
                                 for _ in range(layers)])
        self.skip = nn.ModuleList([nn.Conv1d(c, c, 1) for _ in range(layers)])
        self.res = nn.ModuleList([nn.Conv1d(c, c, 1) for _ in range(layers - 1)])
        # 保留末时刻 / 近 6h / 全局均值（修复时间顺序被池化抹平的问题）
        self.out = nn.Sequential(nn.Linear(3 * c * layers, d), nn.GELU(), nn.LayerNorm(d))

    def forward(self, x, ea, hub, rel):
        B, N = x.shape[:2]
        c, L = self.c, 48
        z = self.inp(x).permute(0, 1, 3, 2).contiguous()      # [B,N,c,48]
        A_adp = torch.softmax(torch.relu(self.E1.float() @ self.E2.float().t()), -1).to(z.dtype)
        supports = [hub.P_f.to(z.dtype), hub.P_b.to(z.dtype), A_adp]
        skips = []
        for i in range(self.layers):
            t = self.tcn[i](z.contiguous().reshape(B * N, c, L)).reshape(B, N, c, L)
            u = t
            for s, A in enumerate(supports):
                h1 = torch.einsum("nm,bnct->bmct", A, t)
                h2 = torch.einsum("nm,bnct->bmct", A, h1)
                u = u + _lin_t(self.gw[i][3 * s], t) + _lin_t(self.gw[i][3 * s + 1], h1) \
                    + _lin_t(self.gw[i][3 * s + 2], h2)
            if i < self.layers - 1:
                # u 已是 [B,N,c,L]，直接 reshape（修复原转置导致的时间维错位）
                z = z + self.res[i](u.contiguous().reshape(B * N, c, L)).reshape(B, N, c, L)
            skips.append(self.skip[i](u.contiguous().reshape(B * N, c, L)).reshape(B, N, c, L))
        sk = torch.cat(skips, 2)                               # [B,N,c*layers,L]
        hs = torch.cat([sk[..., -1], sk[..., -6:].mean(-1), sk.mean(-1)], -1)
        h = self.out(hs)
        return self.heads([h] * 6)


class GraphWaveNetNoAdp(Base):
    """纯归纳物理版 GraphWaveNet：零站点 ID 嵌入（无 E1/E2/A_adp），仅 [P_f, P_b]。"""

    def __init__(self, hub, d=80, c=72, layers=4):
        super().__init__(d)
        self.c, self.layers = c, layers
        self.inp = nn.Linear(16, c)
        self.tcn = nn.ModuleList([GatedTCN(c, 3, 2 ** i) for i in range(layers)])
        self.gw = nn.ModuleList([nn.ModuleList([nn.Linear(c, c) for _ in range(6)])
                                 for _ in range(layers)])
        self.skip = nn.ModuleList([nn.Conv1d(c, c, 1) for _ in range(layers)])
        self.res = nn.ModuleList([nn.Conv1d(c, c, 1) for _ in range(layers - 1)])
        self.out = nn.Sequential(nn.Linear(3 * c * layers, d), nn.GELU(), nn.LayerNorm(d))

    def forward(self, x, ea, hub, rel):
        B, N = x.shape[:2]
        c, L = self.c, 48
        z = self.inp(x).permute(0, 1, 3, 2).contiguous()      # [B,N,c,48]
        supports = [hub.P_f.to(z.dtype), hub.P_b.to(z.dtype)]
        skips = []
        for i in range(self.layers):
            t = self.tcn[i](z.contiguous().reshape(B * N, c, L)).reshape(B, N, c, L)
            u = t
            for s, A in enumerate(supports):
                h1 = torch.einsum("nm,bnct->bmct", A, t)
                h2 = torch.einsum("nm,bnct->bmct", A, h1)
                u = u + _lin_t(self.gw[i][3 * s], t) + _lin_t(self.gw[i][3 * s + 1], h1) \
                    + _lin_t(self.gw[i][3 * s + 2], h2)
            if i < self.layers - 1:
                z = z + self.res[i](u.contiguous().reshape(B * N, c, L)).reshape(B, N, c, L)
            skips.append(self.skip[i](u.contiguous().reshape(B * N, c, L)).reshape(B, N, c, L))
        sk = torch.cat(skips, 2)
        hs = torch.cat([sk[..., -1], sk[..., -6:].mean(-1), sk.mean(-1)], -1)
        return self.heads([self.out(hs)] * 6)


# ================================================================== 7. Corrformer
class AutoCorrBlock(nn.Module):
    def __init__(self, d=80, nh=4, ff=320, topk=7):
        super().__init__()
        self.nh, self.dh, self.topk = nh, d // nh, topk
        self.q = nn.Linear(d, d); self.k = nn.Linear(d, d); self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d)

    def forward(self, h):                                      # [M,L,d]
        M, L, d = h.shape
        H, dh, K = self.nh, self.dh, min(self.topk, L)
        q = self.q(h).view(M, L, H, dh).permute(0, 2, 3, 1)   # [M,H,dh,L]
        k = self.k(h).view(M, L, H, dh).permute(0, 2, 3, 1)
        v = self.v(h).view(M, L, H, dh).permute(0, 2, 3, 1)
        qf = torch.fft.rfft(q.float(), dim=-1)
        kf = torch.fft.rfft(k.float(), dim=-1)
        R = torch.fft.irfft(qf * torch.conj(kf), n=L, dim=-1).mean((1, 2))   # [M,L]
        wt, delay = torch.topk(R, K, dim=-1)                   # [M,K]
        wt = torch.softmax(wt.float(), -1).to(v.dtype)         # [M,K]
        idx = (torch.arange(L, device=h.device)[None, None, :] + delay[:, :, None]) % L  # [M,K,L]
        acc = None
        for kk in range(K):                                    # 仅 k=7 次 gather（无 torch.roll 慢循环）
            ik = idx[:, kk, :].unsqueeze(1).unsqueeze(2).expand(M, H, dh, L)
            vk = torch.gather(v, 3, ik)
            wkk = wt[:, kk][:, None, None, None]
            acc = vk * wkk if acc is None else acc + vk * wkk
        agg = acc.reshape(M, d, L)
        h = self.ln1(h + self.o(agg.transpose(1, 2)))
        return self.ln2(h + self.ff(h))


class SpatialTreeBlock(nn.Module):
    def __init__(self, d=80, nh=4, ff=320):
        super().__init__()
        self.att_in = nn.MultiheadAttention(d, nh, batch_first=True, dropout=0.1)
        self.att_reg = nn.MultiheadAttention(d, nh, batch_first=True, dropout=0.1)
        self.back = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d)

    def forward(self, h, hub):
        mask = hub.cluster_mask
        a, _ = self.att_in(h, h, h, attn_mask=mask, need_weights=False)
        h = self.ln1(h + a)
        r = torch.einsum("kn,bnd->bkd", hub.cluster_pool, h)   # [B,16,d]
        # 空簇（无站点）作为 key 时屏蔽，避免全 0 token 污染区域注意力
        rb, _ = self.att_reg(r, r, r, attn_mask=hub.cluster_key_mask, need_weights=False)
        r = r + rb
        back = self.back(r[:, hub.cluster, :])
        h = h + back
        return self.ln2(h + self.ff(h))


class Corrformer(Base):
    def __init__(self, hub, d=80, nh=4, ff=320):
        super().__init__(d)
        self.inp = nn.Sequential(nn.Linear(16, d), nn.GELU())
        self.pos = nn.Parameter(torch.zeros(1, 48, d))         # 可学习时间位置编码
        self.tb = nn.ModuleList([AutoCorrBlock(d, nh, ff) for _ in range(2)])
        self.sb = nn.ModuleList([SpatialTreeBlock(d, nh, ff) for _ in range(2)])
        # 保留起报时刻 + 多窗口相位（修复全局均值抵消循环自相关/抹平昼夜相位）
        self.fuse = nn.Sequential(nn.Linear(4 * d, d), nn.GELU(), nn.LayerNorm(d))

    def forward(self, x, ea, hub, rel):
        B, N = x.shape[:2]
        z = self.inp(x.reshape(B * N, 48, 16)) + self.pos
        with torch.autocast("cuda", enabled=False):
            for blk in self.tb:
                z = blk(z.float())
        z = z.to(x.dtype)
        h = self.fuse(torch.cat([z[:, -1], z[:, -6:].mean(1), z[:, -12:].mean(1),
                                 z.mean(1)], -1)).view(B, N, self.d)
        hf = h.float()
        for blk in self.sb:
            hf = blk(hf, hub)
        h = hf.to(x.dtype)
        return self.heads([h] * 6)


# ================================================================== 8. S2Transformer
class S2Transformer(Base):
    def __init__(self, d=80, nh=4, ff=240):
        super().__init__(d)
        self.inp = nn.Linear(16, d)
        self.pos = nn.Parameter(torch.zeros(1, 48, d))         # 可学习时间位置编码
        tlayer = nn.TransformerEncoderLayer(d, nh, ff, dropout=0.1, batch_first=True,
                                            norm_first=True)
        self.tatt = nn.TransformerEncoder(tlayer, 2)
        self.freq_w = nn.Parameter(torch.zeros(2, d, 25))
        slayer = nn.TransformerEncoderLayer(d, nh, ff, dropout=0.1, batch_first=True,
                                            norm_first=True)
        self.satt = nn.TransformerEncoder(slayer, 3)
        self.gate = nn.Linear(2 * d, d)
        self.fuse = nn.Sequential(nn.Linear(4 * d, d), nn.GELU(), nn.LayerNorm(d))

    def forward(self, x, ea, hub, rel):
        B, N = x.shape[:2]
        z = self.inp(x.reshape(B * N, 48, 16)) + self.pos
        z = self.tatt(z)
        zf = torch.fft.rfft(z.float().transpose(1, 2), dim=-1)          # [M,d,25]
        w = torch.complex(self.freq_w[0].float(), self.freq_w[1].float())
        zs = torch.fft.irfft(zf * w[None], n=48, dim=-1).transpose(1, 2).to(z.dtype)
        z = z + zs
        ht = self.fuse(torch.cat([z[:, -1], z[:, -6:].mean(1), z[:, -12:].mean(1),
                                  z.mean(1)], -1)).view(B, N, self.d)
        hs = self.satt(ht)
        g = torch.sigmoid(self.gate(torch.cat([ht, hs], -1)))
        return self.heads([ht + g * hs] * 6)


# ================================================================== 构建
KINDS = ["syn", "patchtst", "lstm", "itrans", "timemixer", "stgcn", "gwnet", "gwnet_noadp",
         "corrformer", "s2"]
NAMES = {
    "syn": "GeoSynSTG", "patchtst": "PatchTST-Prob", "lstm": "LSTM-Prob",
    "itrans": "iTransformer-Prob", "timemixer": "TimeMixer-Prob", "stgcn": "STGCN-Prob",
    "gwnet": "GraphWaveNet-Prob", "gwnet_noadp": "GWNet-NoAdp",
    "corrformer": "Corrformer-Prob", "s2": "S2Transformer-Prob",
}


def build(kind, hub):
    if kind == "syn":
        return GeoSynSTG(hub)
    if kind == "patchtst":
        return PatchTST()
    if kind == "lstm":
        return LSTMProb()
    if kind == "itrans":
        return ITransformer()
    if kind == "timemixer":
        return TimeMixer()
    if kind == "stgcn":
        return STGCN(hub)
    if kind == "gwnet":
        return GraphWaveNet(hub)
    if kind == "gwnet_noadp":
        return GraphWaveNetNoAdp(hub)
    if kind == "corrformer":
        return Corrformer(hub)
    if kind == "s2":
        return S2Transformer()
    raise ValueError(kind)


# ================================================================== 损失/训练/推理
def total_loss(model, hub, b, lam=0.25):
    raw = model(b["x"], b["ea"], hub, b["rel"])
    q = construct_q(raw.float())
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
    hs_all = hub.h_tr                                  # 全量 5108，严禁 [::2]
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
            qv = qs[v]; dr = DIRN[v]; th = hub.thr[KTHR[v]]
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


# ================================================================== 评估辅助（供分析与断言）
def fixed_risk(hub, hs):
    """固定风险触发（85% 风速 / 15% 气压）：严格读取 hub.obs_causal，绝不读 hub.obs。"""
    tr = hub.is_train
    oc = hub.obs_causal.cpu().numpy()
    p85 = np.zeros(hub.N); p15 = np.zeros(hub.N)
    for i in range(hub.N):
        w = oc[i][tr & (hub.mask[i, :, 4].cpu().numpy() > .5), 4]
        s = oc[i][tr & (hub.mask[i, :, 5].cpu().numpy() > .5), 5]
        p85[i] = np.percentile(w, 85) if len(w) > 100 else 1e9
        p15[i] = np.percentile(s, 15) if len(s) > 100 else -1e9
    out = np.zeros((len(hs), hub.N, 24), bool)
    for j, h in enumerate(hs):
        out[j] = ((oc[:, h - 5:h + 1, 4].mean(1) > p85) |
                  (oc[:, h - 5:h + 1, 5].mean(1) < p15))[:, None]
    return out


def clim_tables(hub):
    """训练期 (month, hour_of_day) 11 分位气候表；低样本 fallback 严格限定训练集。"""
    tr = hub.is_train
    obs = hub.obs.cpu().numpy()
    mk = hub.mask.cpu().numpy() > .5
    import pandas as pd
    t = pd.date_range("2014-01-01", periods=hub.T, freq="h")
    mth = t.month.values - 1
    hod = t.hour.values
    idx_mh = [np.flatnonzero((mth == a) & (hod == b) & tr) for a in range(12) for b in range(24)]
    QS = [1, 5, 10, 90, 95, 99]

    def wtb(Ta, Td):
        es_T = np.exp(17.625 * Ta / (243.04 + Ta))
        es_Td = np.exp(17.625 * Td / (243.04 + Td))
        RH = np.clip(100.0 * es_Td / es_T, 1.0, 100.0)
        return (Ta * np.arctan(0.151977 * np.sqrt(RH + 8.313659)) + np.arctan(Ta + RH)
                - np.arctan(RH - 1.676331) + 0.00391838 * RH ** 1.5 * np.arctan(0.023101 * RH)
                - 4.686035)

    tbl = {}
    for v in ["TMP", "DEW", "WSPD", "WB", "SLP"]:
        if v == "TMP":
            data = obs[..., 0]; ok = mk[..., 0]
        elif v == "DEW":
            data = obs[..., 1]; ok = mk[..., 1]
        elif v == "WSPD":
            data = obs[..., 4]; ok = mk[..., 4]
        elif v == "SLP":
            data = obs[..., 5]; ok = mk[..., 5]
        else:
            data = wtb(obs[..., 0], obs[..., 1]); ok = mk[..., 0] & mk[..., 1]
        q = np.zeros((hub.N, 12, 24, 11), np.float32)
        for i in range(hub.N):
            di = data[i]; mi = ok[i]
            fb = di[mi & tr]                              # 严格训练集 fallback
            if len(fb) < 200:
                fb = di[tr & np.isfinite(di)]
            for a in range(12):
                for b in range(24):
                    sel = idx_mh[a * 24 + b]
                    vv = di[sel][mi[sel]]
                    q[i, a, b] = np.quantile(vv, TAU.cpu().numpy()) if len(vv) >= 20 \
                        else np.quantile(fb, TAU.cpu().numpy())
        tbl[v] = q
    return tbl


def outage_indices(hub):
    """三口径断报压测：rng=default_rng(0) 抽 30 站。"""
    rng = np.random.default_rng(0)
    stress = np.sort(rng.choice(hub.N, int(round(0.3 * hub.N)), replace=False))
    healthy = np.setdiff1d(np.arange(hub.N), stress)
    return stress, healthy
