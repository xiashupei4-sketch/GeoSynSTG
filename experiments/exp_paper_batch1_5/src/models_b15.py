# -*- coding: utf-8 -*-
"""批次1.5 模型：2×2 可靠度消融 + 3 个 2024–2026 顶会/顶刊强基线。

复用批次1 core.DataHub / NodeEnc / QHeads / construct_q / quantile_phys / losses。
全部模型参数量 450k–600k，统一 11 分位头与物理投影。
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import discover  # noqa: F401  (确保 batch1 src 在 sys.path)
import core

DEV = core.DEV


# ================================================================ 地理平衡切分
def balanced_partitions(lat, lon, P):
    """递归地理主轴中位数二分：返回 [N] 标签，子图规模差 <=1，全部非空。"""
    N = len(lat)
    groups = [np.arange(N)]
    while len(groups) < P:
        gi = max(range(len(groups)), key=lambda k: len(groups[k]))
        idx = groups.pop(gi)
        la, lo = lat[idx], lon[idx]
        key = la if (la.max() - la.min()) >= (lo.max() - lo.min()) else lo
        med = float(np.median(key))
        left = idx[key <= med]
        right = idx[key > med]
        if len(left) == 0 or len(right) == 0:
            order = np.argsort(key)
            half = len(idx) // 2
            left, right = idx[order[:half]], idx[order[half:]]
        groups += [left, right]
    groups.sort(key=lambda g: float(lon[g].mean()))
    labels = np.zeros(N, np.int64)
    for k, g in enumerate(groups):
        labels[g] = k
    return labels


def _centers(lat, lon, labels, P):
    c = np.stack([[lat[labels == p].mean(), lon[labels == p].mean()] for p in range(P)])
    return c


def _pair_geo(centers):
    la, lo = centers[:, 0], centers[:, 1]
    ddx = (lo[None, :] - lo[:, None]) * np.cos(np.deg2rad((la[None, :] + la[:, None]) / 2)) * 111.32
    ddy = (la[None, :] - la[:, None]) * 111.32
    dd = np.sqrt(ddx ** 2 + ddy ** 2)
    return torch.tensor(np.stack([ddx / 500, ddy / 500, dd / 500], -1), device=DEV,
                        dtype=torch.float32)


def _mask(labels):
    P = int(labels.max()) + 1
    m = np.zeros((len(labels), len(labels)), np.float32)
    for p in range(P):
        m[np.ix_(labels == p, labels != p)] = -1e9
    return torch.tensor(m, device=DEV)


def _pool(labels, P):
    S = np.zeros((P, len(labels)), np.float32)
    for p in range(P):
        idx = np.flatnonzero(labels == p)
        S[p, idx] = 1.0
    return torch.tensor(S, device=DEV)


def _norm_adj(A):
    A = A + torch.eye(A.shape[0], device=A.device) * 1e-3
    d = A.sum(1).clamp_min(1e-6)
    return A / d.sqrt()[:, None] / d.sqrt()[None, :]


class Hierarchy:
    """多尺度平衡子图（S2）与层次粗化（HD-TTS）所需的静态结构。"""

    def __init__(self, hub, s2_P=(16, 8, 4)):
        lat = hub.lat.cpu().numpy(); lon = hub.lon.cpu().numpy()
        self.labels = {}; self.mask = {}; self.pair = {}
        for P in s2_P:
            lb = balanced_partitions(lat, lon, P)
            self.labels[P] = torch.tensor(lb, device=DEV, dtype=torch.long)
            self.mask[P] = _mask(lb)
            self.pair[P] = _pair_geo(_centers(lat, lon, lb, P))
        # HD-TTS: 100 -> 25 -> 8
        lb25 = balanced_partitions(lat, lon, 25)
        c25 = _centers(lat, lon, lb25, 25)
        lb8 = balanced_partitions(c25[:, 0], c25[:, 1], 8)
        self.S0 = _pool(lb25, 25)                       # [25,100]
        self.S1 = _pool(lb8, 8)                         # [8,25]
        A = hub.A_tilde.float()
        self.A0 = A
        self.A1 = _norm_adj(self.S0 @ A @ self.S0.t())
        self.A2 = _norm_adj(self.S1 @ self.A1 @ self.S1.t())
        self.S10 = self.S1 @ self.S0                    # [8,100]
        self.lb25, self.lb8 = lb25, lb8


# ================================================================ 2x2 消融
class GeoSynSTGAbl(core.GeoSynSTG):
    """与完全体 GeoSynSTG 参数 100% 逐位一致，仅控制 LocRel / SynRel 开关。"""

    def __init__(self, hub, use_loc_rel=True, use_syn_rel=True, d=80):
        super().__init__(hub, d=d)
        self.use_loc_rel = use_loc_rel
        self.use_syn_rel = use_syn_rel

    def forward(self, x, ea, hub, rel, ret_gate=False):
        B, N = x.shape[:2]
        h0 = self.enc(x.reshape(B * N, 48, 16)).view(B, N, self.d)
        h0 = h0 + self.last(x[:, :, -1, :])
        rel_loc = rel if self.use_loc_rel else None
        hloc = self.g2(self.g1(h0, ea, hub.edge_index, rel_loc), ea, hub.edge_index, rel_loc)
        rel_syn = rel if self.use_syn_rel else torch.ones_like(rel)
        hsyn = self.sup(h0, hub, rel_syn)
        cat = torch.cat([hloc, hsyn], -1)
        hvs, gs = [], []
        for g in self.gates:
            gv = torch.sigmoid(g(cat))
            hvs.append(F.layer_norm(hloc + gv * hsyn, (self.d,)))
            if ret_gate:
                gs.append(gv.mean(-1))
        raw = self.heads(hvs)
        return (raw, torch.stack(gs, 0)) if ret_gate else raw


# ================================================================ S2Transformer
class SpatialStructuredBlock(nn.Module):
    def __init__(self, d=80, nh=4, ff=112):
        super().__init__()
        self.nh, self.dh = nh, d // nh
        self.qi = nn.Linear(d, d); self.ki = nn.Linear(d, d)
        self.vi = nn.Linear(d, d); self.oi = nn.Linear(d, d)
        self.intra_bias = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, nh))
        self.ln1 = nn.LayerNorm(d)
        self.pool_score = nn.Linear(d, 1)
        self.qr = nn.Linear(d, d); self.kr = nn.Linear(d, d)
        self.vr = nn.Linear(d, d); self.or_ = nn.Linear(d, d)
        self.inter_bias = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, nh))
        self.ln_r = nn.LayerNorm(d)
        self.fuse = nn.Linear(2 * d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(0.1),
                                nn.Linear(ff, d))
        self.ln3 = nn.LayerNorm(d)

    def forward(self, h, hub, meta, P):
        B, N, d = h.shape
        H, dh = self.nh, self.dh
        # 1) intra-subgraph attention（子图内，带地理距离偏置；FP32 softmax）
        q = self.qi(h).view(B, N, H, dh)
        k = self.ki(h).view(B, N, H, dh)
        v = self.vi(h).view(B, N, H, dh)
        sc = torch.einsum("bihd,bjhd->bhij", q, k).float() / math.sqrt(dh)
        sc = sc + self.intra_bias(hub.pair_geo).permute(2, 0, 1)[None] + meta.mask[P][None, None]
        a = torch.softmax(sc, -1).to(v.dtype)
        out_i = torch.einsum("bhij,bjhd->bihd", a, v).reshape(B, N, d)
        h = self.ln1(h + self.oi(out_i))
        # 2) 子图表征（子图内注意力池化）
        logits = self.pool_score(h).squeeze(-1).float()
        R = h.new_zeros((B, P, d))
        for p in range(P):
            idx = (meta.labels[P] == p).nonzero(as_tuple=True)[0]
            w = torch.softmax(logits[:, idx], -1).to(h.dtype)
            R[:, p] = torch.einsum("bn,bnd->bd", w, h[:, idx])
        # 3) inter-subgraph attention（子图间，带质心地理偏置）
        qr = self.qr(R).view(B, P, H, dh)
        kr = self.kr(R).view(B, P, H, dh)
        vr = self.vr(R).view(B, P, H, dh)
        sr = torch.einsum("bihd,bjhd->bhij", qr, kr).float() / math.sqrt(dh)
        sr = sr + self.inter_bias(meta.pair[P]).permute(2, 0, 1)[None]
        ar = torch.softmax(sr, -1).to(vr.dtype)
        out_r = torch.einsum("bhij,bjhd->bihd", ar, vr).reshape(B, P, d)
        R = self.ln_r(R + self.or_(out_r))
        # 4) 广播回节点 + FFN
        h_reg = R[:, meta.labels[P], :]
        h = self.ln2(h + self.fuse(torch.cat([h, h_reg], -1)))
        return self.ln3(h + self.ff(h))


class S2TransformerProb(core.Base):
    """TMLR 2026 S²Transformer：多尺度平衡子图 + 子图内/间注意力 + 球面编码。"""

    def __init__(self, hub, d=80, nh=4, ff=112):
        super().__init__(d)
        self.enc = core.NodeEnc(16, 6, 3, d)
        self.last = nn.Linear(16, d)
        self.geo = nn.Linear(4, d)
        self.meta = Hierarchy(hub, (16, 8, 4))
        self.blocks = nn.ModuleList([SpatialStructuredBlock(d, nh, ff) for _ in range(3)])
        sph = torch.stack([torch.sin(torch.deg2rad(hub.lat)), torch.cos(torch.deg2rad(hub.lat)),
                           torch.sin(torch.deg2rad(hub.lon)), torch.cos(torch.deg2rad(hub.lon))], -1)
        self.register_buffer("sph", sph)

    def forward(self, x, ea, hub, rel):
        B, N = x.shape[:2]
        h = self.enc(x.reshape(B * N, 48, 16)).view(B, N, self.d)
        h = h + self.last(x[:, :, -1, :]) + self.geo(self.sph)[None]
        for blk, P in zip(self.blocks, (16, 8, 4)):
            h = blk(h, hub, self.meta, P)
        return self.heads([h] * 6)


# ================================================================ HD-TTS
class HDTTSProb(core.Base):
    """ICML 2024 HD-TTS：层次化下采样 + 有效观测归一化图池化 + 缺测条件多尺度融合。"""

    def __init__(self, hub, d=80, c=88):
        super().__init__(d)
        self.c = c
        self.inp = nn.Linear(16, c)
        self.meta = Hierarchy(hub, (16, 8, 4))
        self.tcn = nn.ModuleList()
        self.g1 = nn.ModuleList(); self.g2 = nn.ModuleList()
        self.read = nn.ModuleList(); self.ln = nn.ModuleList()
        for _ in range(3):
            self.tcn.append(nn.ModuleList([core.GatedTCN(c, 3, 1), core.GatedTCN(c, 3, 2)]))
            self.g1.append(nn.Linear(c, c)); self.g2.append(nn.Linear(c, c))
            self.read.append(nn.Linear(2 * c, c)); self.ln.append(nn.LayerNorm(c))
        self.score = nn.ModuleList([nn.Sequential(nn.Linear(c + 4, 32), nn.GELU(),
                                                  nn.Linear(32, 1)) for _ in range(3)])
        self.final = nn.Sequential(nn.Linear(c, d), nn.GELU(), nn.LayerNorm(d))

    @staticmethod
    def _gconv(h, A, m, W1, W2):
        hm = h * m
        agg = torch.einsum("nm,bntc->bmtc", A, hm)
        return W1(h) + W2(agg)

    def forward(self, x, ea, hub, rel):
        B, N = x.shape[:2]
        m = x[..., 6:12].mean(-1, keepdim=True)                # [B,N,48,1]
        h = self.inp(x)                                        # [B,N,48,c]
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
            Sl = S[l]                                          # [N_{l+1}, N_l]
            num = torch.einsum("kn,bntc->bktc", Sl, h * (m + 0.05))
            den = torch.einsum("kn,bntc->bktc", Sl, (m + 0.05).expand(-1, -1, -1, c)) + 1e-6
            h = num / den
            cnt = Sl.sum(1).clamp_min(1.0)                     # [N_{l+1}]
            mm = torch.einsum("kn,bntc->bktc", Sl, m)          # m 最后一维为 1
            m = mm / cnt[None, :, None, None]
        U0 = Zs[0]
        U1 = torch.einsum("kn,bkd->bnd", self.meta.S0, Zs[1])
        U2 = torch.einsum("kn,bkd->bnd", self.meta.S10, Zs[2])
        a0 = ms[0][..., -12:, :].mean(2).squeeze(-1)
        a1 = torch.einsum("kn,bk->bn", self.meta.S0, ms[1][..., -3:, :].mean(2).squeeze(-1))
        a2 = torch.einsum("kn,bk->bn", self.meta.S10, ms[2][..., -1:, :].mean(2).squeeze(-1))
        av = torch.stack([a0, a1, a2, rel], -1)                # [B,N,4]
        sc = torch.stack([self.score[i](torch.cat([U, av], -1)).squeeze(-1)
                          for i, U in enumerate([U0, U1, U2])], -1)
        al = torch.softmax(sc.float(), -1).to(U0.dtype)        # [B,N,3]
        hout = al[..., 0:1] * U0 + al[..., 1:2] * U1 + al[..., 2:3] * U2
        h = self.final(hout)
        return self.heads([h] * 6)


# ================================================================ PhysicsFormer
class PhysicsFormerProb(core.Base):
    """ICML 2026 PhysicsFormer：RK2 物理动力核 + Transformer 残差 + 平滑正则。"""

    use_smooth = True

    def __init__(self, hub, d=80, ff=320):
        super().__init__(d)
        self.d = d
        self.dyn_in = nn.Linear(33, d)
        self.fcore = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Linear(256, d))
        self.msg = nn.Linear(d, d)
        self.dyn_ln = nn.LayerNorm(d)
        self.enc = core.NodeEnc(16, 6, 3, d)
        self.last = nn.Linear(16, d)
        self.ref = nn.ModuleList([
            nn.ModuleDict(dict(ln=nn.LayerNorm(d),
                               ff=nn.Sequential(nn.Linear(d, ff), nn.GELU(),
                                                nn.Dropout(0.1), nn.Linear(ff, d))))
            for _ in range(2)])
        self.gate = nn.Linear(2 * d, d)
        self.register_buffer("fcor", torch.sin(torch.deg2rad(hub.lat)))

    def _edge_mean(self, val, hub, valid):
        """按有向边 src -> dst 聚合邻居均值（仅有效边）。"""
        B, N = val.shape[:2]
        s, d = hub.edge_index[0], hub.edge_index[1]
        w = valid[:, s].to(val.dtype) * valid[:, d].to(val.dtype)   # [B,E]
        num = torch.zeros_like(val)
        num.index_add_(1, d, val[:, s] * w[..., None])
        den = torch.zeros((B, N, 1), device=val.device, dtype=val.dtype)
        den.index_add_(1, d, w[..., None])
        return num / den.clamp_min(1.0)

    def _grads(self, val, mask, hub):
        B, N = val.shape[:2]
        s, d = hub.edge_index[0], hub.edge_index[1]
        ea = hub.est if hub.est.dim() == 2 else hub.est[0]
        ex, ey = ea[:, 0], ea[:, 1]                              # dx/500, dy/500
        dist = torch.sqrt(ex ** 2 + ey ** 2).clamp_min(1e-3)
        ux, uy = ex / dist, ey / dist
        dv = val[:, d] - val[:, s]
        w = (mask[:, s] * mask[:, d]).to(val.dtype)
        gx = torch.zeros_like(val); gy = torch.zeros_like(val)
        cx = torch.zeros((B, N), device=val.device, dtype=val.dtype)
        gx.index_add_(1, d, dv * ux[None] * w)
        gy.index_add_(1, d, dv * uy[None] * w)
        den = torch.zeros((B, N), device=val.device, dtype=val.dtype)
        den.index_add_(1, d, w)
        return (gx / den.clamp_min(1.0)).unsqueeze(-1), (gy / den.clamp_min(1.0)).unsqueeze(-1)

    def _fdyn(self, s, hub):
        agg = self._edge_mean(s, hub, torch.ones(s.shape[:2], device=s.device, dtype=s.dtype))
        return self.fcore(self.dyn_ln(s + self.msg(agg)))

    def forward(self, x, ea, hub, rel):
        B, N = x.shape[:2]
        x6 = x[..., :6]
        last = x6[:, :, -1, :]
        dx = last - x6[:, :, -2, :]
        dx6 = (last - x6[:, :, -7, :]) / 6.0
        m_slp = x[:, :, -1, 11]
        m_tmp = x[:, :, -1, 6]
        gx_s, gy_s = self._grads(last[..., 5], m_slp, hub)
        gx_t, gy_t = self._grads(last[..., 0], m_tmp, hub)
        s0 = torch.cat([last, dx, dx6, gx_s, gy_s, gx_t, gy_t,
                        self.fcor[None, :, None].expand(B, -1, -1), x[:, :, -1, 6:16]], -1)
        s = self.dyn_in(s0)
        k1 = self._fdyn(s, hub)
        k2 = self._fdyn(s + 0.5 * k1, hub)
        h_dyn = self.dyn_ln(s + k2)
        h_res = self.enc(x.reshape(B * N, 48, 16)).view(B, N, self.d)
        h_res = h_res + self.last(x[:, :, -1, :])
        for blk in self.ref:
            h_res = h_res + blk["ff"](blk["ln"](h_res))
        g = torch.sigmoid(self.gate(torch.cat([h_dyn, h_res], -1)))
        h = F.layer_norm(h_dyn + g * h_res, (self.d,))
        return self.heads([h] * 6)


# ================================================================ 构建
KINDS = ["norel", "locrel", "synrel", "dualrel", "s2t", "hdtts", "phy"]
NAMES = {
    "norel": "STG-NoRel", "locrel": "STG-LocRel-Only", "synrel": "STG-SynRel-Only",
    "dualrel": "GeoSynSTG(DualRel)", "s2t": "S2Transformer-Prob",
    "hdtts": "HD-TTS-Prob", "phy": "PhysicsFormer-Prob",
}
ABL = {"norel": (False, False), "locrel": (True, False),
       "synrel": (False, True), "dualrel": (True, True)}


def build_b15(kind, hub):
    if kind in ABL:
        lr, sr = ABL[kind]
        return GeoSynSTGAbl(hub, use_loc_rel=lr, use_syn_rel=sr)
    if kind == "s2t":
        return S2TransformerProb(hub)
    if kind == "hdtts":
        return HDTTSProb(hub)
    if kind == "phy":
        return PhysicsFormerProb(hub)
    raise ValueError(kind)
