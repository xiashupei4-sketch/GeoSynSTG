# -*- coding: utf-8 -*-
"""批次2 core.py —— 动态地理结构（RegionHub）+ GeoSynSTG 完全体 + 8 个外部基线。

关键设计（防坑 4）：
  所有空间拓扑（edge_index / edge_static / P_f / P_b / 多尺度锚点 anchor,dx,dy,dist,pair）
  全部由 build_geo_context(lat, lon) 即时构建并放在 GeoHub.geo 中，动态传入 forward；
  模型内部绝不注册任何区域相关的 buffer / 参数量随 N 变化的 embedding（GraphWaveNet 除外，
  它本来就是固定站 ID 的 transductive 基线）。

所有模型共享：
  x [B,N,48,16] = 6 维因果 LOCF 标准化 + 6 维实测掩码 + 4 维时间周期编码；
  construct_q(11 非交叉分位) + quantile_phys(零偏热力学硬投影) + QHeads；
  梯形 CRPS + 0.25 * twCRPS(u90/10)。
"""
import os, json, math, time, gc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "cache")
RES = os.path.join(ROOT, "results")
CKPT = os.path.join(ROOT, "checkpoints")
DEV = "cuda" if torch.cuda.is_available() else "cpu"

TAU = torch.tensor([0.01, 0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975, 0.99],
                   device=DEV)
W = torch.tensor([0.0175, 0.02, 0.0375, 0.10, 0.20, 0.25, 0.20, 0.10, 0.0375, 0.02, 0.0175],
                 device=DEV)

VARS = ["TMP", "DEW", "WSPD", "WB", "SLP"]
DIRN = {"TMP": "high", "DEW": "high", "WSPD": "high", "WB": "high", "SLP": "low"}
KTHR = {"TMP": "tmp", "DEW": "dew", "WSPD": "wspd", "WB": "wb", "SLP": "slp"}
THR_KEYS = ["tmp", "dew", "wspd", "wb", "slp"]


def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# ================================================================== 数学小工具
def wetbulb(T, Td):
    es_T = torch.exp(17.625 * T / (243.04 + T))
    es_Td = torch.exp(17.625 * Td / (243.04 + Td))
    RH = torch.clamp(100.0 * es_Td / es_T, 1.0, 100.0)
    return (T * torch.atan(0.151977 * torch.sqrt(RH + 8.313659)) + torch.atan(T + RH)
            - torch.atan(RH - 1.676331) + 0.00391838 * RH.pow(1.5) * torch.atan(0.023101 * RH)
            - 4.686035)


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
    Fv = torch.zeros_like(q[..., 0])
    ub = u
    for j in range(10):
        qj = q[..., j]; qj1 = q[..., j + 1]
        m = (qj <= ub) & (ub <= qj1)
        Fj = TAU[j] + (ub - qj) / (qj1 - qj).clamp_min(1e-6) * (TAU[j + 1] - TAU[j])
        Fv = torch.where(m, Fj, Fv)
    Fv = torch.where(ub >= q[..., 10], torch.ones_like(Fv), Fv)
    return 1 - Fv if direction == "high" else Fv


# ================================================================== 动态几何
def build_geo_context(lat, lon, device=DEV, k=8, max_km=500.0, need_pair_geo=False,
                      grids=(4, 5)):
    """按任意活跃站点经纬度即时构建全套几何结构（大域 / 未见站 / 跨洲迁移通用）。"""
    lat = np.asarray(lat, np.float64); lon = np.asarray(lon, np.float64)
    N = len(lat)
    la, lo = lat, lon
    ddx_ji = (lo[:, None] - lo[None, :]) * np.cos(np.deg2rad((la[:, None] + la[None, :]) / 2)) * 111.32
    ddy_ji = (la[:, None] - la[None, :]) * 111.32
    D = np.sqrt(ddx_ji ** 2 + ddy_ji ** 2)

    # 1) 局地 k=8 有向图 src(j) -> dst(i)（<=500km；极孤立站兜底最近 2 邻站）
    src_list, dst_list, ea_list = [], [], []
    n_fallback = 0
    for i in range(N):
        order = np.argsort(D[i])
        nbrs = [j for j in order[1:] if D[i, j] <= max_km][:k]
        if len(nbrs) == 0:
            nbrs = order[1:min(3, N)].tolist()
            n_fallback += 1
        for j in nbrs:
            dist = max(float(D[i, j]), 1e-4)
            src_list.append(j); dst_list.append(i)
            ea_list.append([dist / 500.0, float(ddx_ji[i, j]) / dist, float(ddy_ji[i, j]) / dist])
    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long, device=device)
    edge_static = torch.tensor(np.asarray(ea_list, np.float32), dtype=torch.float32, device=device)

    # 2) 静态转移矩阵 P_f, P_b（k=8 高斯核 sigma=250km + 自环）
    Wg = np.zeros((N, N), np.float32)
    for i in range(N):
        idx = np.argsort(D[i])[1:min(k + 1, N)]
        Wg[i, idx] = np.exp(-D[i, idx] ** 2 / (2.0 * 250.0 ** 2))
    Wg = np.maximum(Wg, Wg.T)
    Wn = Wg + np.eye(N, dtype=np.float32)
    P_f = torch.tensor(Wn / Wn.sum(1, keepdims=True), dtype=torch.float32, device=device)
    P_b = torch.tensor(Wn.T / Wn.T.sum(1, keepdims=True), dtype=torch.float32, device=device)

    # 3) 动态多尺度地理锚点（M=16 (4x4) 与 M=25 (5x5)）
    anchors_dict = {}
    for g in grids:
        M = g * g
        le = np.linspace(la.min(), la.max(), g + 1)
        oe = np.linspace(lo.min(), lo.max(), g + 1)
        A = np.array([[(le[r] + le[r + 1]) / 2, (oe[c] + oe[c + 1]) / 2]
                      for r in range(g) for c in range(g)], np.float32)
        ady = (A[None, :, 0] - la[:, None]) * 111.32
        adx = (A[None, :, 1] - lo[:, None]) * np.cos(
            np.deg2rad((A[None, :, 0] + la[:, None]) / 2)) * 111.32
        adist = np.sqrt(adx ** 2 + ady ** 2)
        ap = np.zeros((M, M, 3), np.float32)
        for i in range(M):
            px = (A[:, 1] - A[i, 1]) * np.cos(np.deg2rad((A[:, 0] + A[i, 0]) / 2)) * 111.32
            py = (A[:, 0] - A[i, 0]) * 111.32
            ap[i, :, 0] = px / 500.0
            ap[i, :, 1] = py / 500.0
            ap[i, :, 2] = np.sqrt(px ** 2 + py ** 2) / 500.0
        anchors_dict[M] = dict(
            anchor=torch.tensor(A, device=device, dtype=torch.float32),
            dx=torch.tensor(adx, device=device, dtype=torch.float32),
            dy=torch.tensor(ady, device=device, dtype=torch.float32),
            dist=torch.tensor(adist, device=device, dtype=torch.float32),
            pair=torch.tensor(ap, device=device, dtype=torch.float32),
        )

    # 4) pair_geo 仅当 need_pair_geo=True (G2-GlobalGeo) 时按需分配
    pair_geo = None
    if need_pair_geo:
        ddx_ij = (lo[None, :] - lo[:, None]) * np.cos(np.deg2rad((la[None, :] + la[:, None]) / 2)) * 111.32
        ddy_ij = (la[None, :] - la[:, None]) * 111.32
        pair_geo = torch.tensor(np.stack([ddx_ij / 500.0, ddy_ij / 500.0, D / 500.0], -1),
                                dtype=torch.float32, device=device)

    return dict(edge_index=edge_index, est=edge_static, P_f=P_f, P_b=P_b,
                anchors=anchors_dict, pair_geo=pair_geo, n_fallback=n_fallback,
                D=D, lat=la, lon=lo)


def pair_geo_of(lat, lon, device=DEV):
    la = np.asarray(lat, np.float64); lo = np.asarray(lon, np.float64)
    ddx = (lo[None, :] - lo[:, None]) * np.cos(np.deg2rad((la[None, :] + la[:, None]) / 2)) * 111.32
    ddy = (la[None, :] - la[:, None]) * 111.32
    D = np.sqrt(ddx ** 2 + ddy ** 2)
    return torch.tensor(np.stack([ddx / 500.0, ddy / 500.0, D / 500.0], -1),
                        dtype=torch.float32, device=device)


# ================================================================== 数据中枢
def _batch_arrays(obs, mask, oc, mean, std, hs, idx, stress=None):
    """从 CPU 大数组切出 [B,N,48,16] 输入与 [B,N,24,6] 目标。先切时间再切站点，避免整表复制。"""
    hs = np.asarray(hs, np.int64)
    hist = hs[:, None] + np.arange(-47, 1)[None, :]
    fut = hs[:, None] + np.arange(1, 25)[None, :]
    hi = torch.from_numpy(hist)
    fi = torch.from_numpy(fut)
    o_h = obs[:, hi, :]
    m_h = mask[:, hi, :]
    c_h = oc[:, hi, :]
    o_f = obs[:, fi, :]
    m_f = mask[:, fi, :]
    if idx is not None:
        o_h, m_h, c_h, o_f, m_f = (o_h[idx], m_h[idx], c_h[idx], o_f[idx], m_f[idx])
    B = len(hs)
    N = o_h.shape[0]
    mc = mean.cpu(); sc = std.cpu()
    c_n = ((c_h - mc[:, None, None, :]) / sc[:, None, None, :]).clamp(-10.0, 10.0)
    mf = m_h.float()
    o_n = (o_f - mc[:, None, None, :]) / sc[:, None, None, :]
    x_core = torch.cat([c_n, mf], -1).permute(1, 0, 2, 3).to(DEV, non_blocking=True)
    hod = (hist % 24).astype(np.float32) / 24.0
    doy = (hist % 8760).astype(np.float32) / 8760.0
    tenc = np.stack([np.sin(2 * np.pi * hod), np.cos(2 * np.pi * hod),
                     np.sin(2 * np.pi * doy), np.cos(2 * np.pi * doy)], -1).astype(np.float32)
    tenc = torch.from_numpy(tenc)[:, None].expand(B, N, 48, 4).to(DEV, non_blocking=True)
    x = torch.cat([x_core, tenc], -1)
    rel = mf.permute(1, 0, 2, 3)[:, :, -12:, :].mean(dim=(2, 3)).to(DEV, non_blocking=True)
    if stress is not None:
        sidx = torch.as_tensor(np.asarray(stress), device=DEV, dtype=torch.long)
        x[:, sidx, -12:, :6] = x_core[:, sidx, -13:-12, :6]
        x[:, sidx, -12:, 6:12] = 0.0
        rel[:, sidx] = 0.0
    y = o_n.permute(1, 0, 2, 3).to(DEV, non_blocking=True)
    ym = m_f.permute(1, 0, 2, 3).float().to(DEV, non_blocking=True)
    yp = o_f.permute(1, 0, 2, 3).to(DEV, non_blocking=True)
    return dict(x=x, y=y, ym=ym, yp=yp, rel=rel, ea=None)


class GeoHub:
    """一个区域的全套数据 + 动态几何。大数组常驻 CPU RAM，按 batch 搬 GPU（防坑 6）。"""

    def __init__(self, src, name="region", pair_geo=False, device=DEV):
        if isinstance(src, str):
            z = np.load(src, allow_pickle=True)
        else:
            z = src
        self.name = name
        self.obs = torch.from_numpy(np.ascontiguousarray(z["obs"], dtype=np.float32))
        self.mask = torch.from_numpy(np.ascontiguousarray(z["mask"], dtype=np.uint8))
        self.obs_causal = torch.from_numpy(np.ascontiguousarray(z["obs_causal"], dtype=np.float32))
        self.N = int(self.obs.shape[0])
        self.T = int(self.obs.shape[1])
        self.sids = [x.decode() if isinstance(x, bytes) else str(x) for x in z["sid"]]
        self.lat = np.asarray(z["lat"], np.float32)
        self.lon = np.asarray(z["lon"], np.float32)
        self.is_train = np.asarray(z["is_train"], bool)
        self.h_tr = np.asarray(z["h_tr"], np.int64)
        self.h_va = np.asarray(z["h_va"], np.int64)
        self.h_te = np.asarray(z["h_te"], np.int64)
        self.mean = torch.tensor(np.asarray(z["mean"], np.float32), device=device)
        self.std = torch.tensor(np.asarray(z["std"], np.float32), device=device)
        self.thr = {k: torch.tensor(np.asarray(z[k], np.float32), device=device) for k in THR_KEYS}
        self._idx = None
        self.geo = build_geo_context(self.lat, self.lon, device, need_pair_geo=pair_geo)
        print(f"[hub] {self.name}: N={self.N} T={self.T} edges={self.geo['edge_index'].shape[1]} "
              f"snap tr/va/te={len(self.h_tr)}/{len(self.h_va)}/{len(self.h_te)} "
              f"fallback={self.geo['n_fallback']}", flush=True)

    def batch(self, hs, stress=None):
        b = _batch_arrays(self.obs, self.mask, self.obs_causal, self.mean, self.std, hs,
                          self._idx, stress)
        b["ea"] = self.geo["est"][None].expand(len(hs), -1, -1)
        return b

    # ---- 视图（80/20 已见站子库、合并队列、替换统计量）----
    def view(self, idx=None, mean=None, std=None, thr=None, name=None, pair_geo=False):
        return HubView(self, idx, mean, std, thr, name or (self.name + "+view"), pair_geo)

    def set_pair_geo(self, on):
        self.geo["pair_geo"] = pair_geo_of(self.lat, self.lon) if on else None


class HubView:
    """GeoHub 的子集视图：共享大数组（切片按 batch 进行），可替换 mean/std/thr 与 geo。"""

    def __init__(self, hub, idx=None, mean=None, std=None, thr=None, name="view",
                 pair_geo=False):
        self.base = hub
        self.name = name
        self._idx_np = None if idx is None else np.asarray(idx, np.int64)
        self._idx = None if idx is None else torch.from_numpy(self._idx_np)
        self.N = hub.N if idx is None else len(self._idx_np)
        self.T = hub.T
        self.obs = hub.obs
        self.mask = hub.mask
        self.obs_causal = hub.obs_causal
        self.mean = (hub.mean if idx is None else hub.mean[self._idx]) if mean is None else mean
        self.std = (hub.std if idx is None else hub.std[self._idx]) if std is None else std
        self.thr = ({k: (hub.thr[k] if idx is None else hub.thr[k][self._idx]) for k in THR_KEYS}
                    if thr is None else thr)
        self.lat = hub.lat if idx is None else hub.lat[self._idx_np]
        self.lon = hub.lon if idx is None else hub.lon[self._idx_np]
        self.sids = hub.sids if idx is None else [hub.sids[i] for i in self._idx_np]
        self.is_train = hub.is_train
        self.h_tr, self.h_va, self.h_te = hub.h_tr, hub.h_va, hub.h_te
        self.geo = build_geo_context(self.lat, self.lon, DEV, need_pair_geo=pair_geo)
        print(f"[view] {self.name}: N={self.N} edges={self.geo['edge_index'].shape[1]}", flush=True)

    def batch(self, hs, stress=None):
        b = _batch_arrays(self.obs, self.mask, self.obs_causal, self.mean, self.std, hs,
                          self._idx, stress)
        b["ea"] = self.geo["est"][None].expand(len(hs), -1, -1)
        return b

    def set_pair_geo(self, on):
        self.geo["pair_geo"] = pair_geo_of(self.lat, self.lon) if on else None


# ================================================================== 公共头/损失
class NodeEnc(nn.Module):
    """Patch 时间编码器（所有模型共享，use_last_skip=True 保留起报瞬时边界）。"""

    def __init__(self, in_ch=16, pl=6, stride=3, d=80, nh=4, layers=2, use_last_skip=True):
        super().__init__()
        self.pl, self.stride = pl, stride
        self.np = (48 - pl) // stride + 1
        self.embed = nn.Linear(in_ch * pl, d)
        self.pos = nn.Parameter(torch.zeros(1, self.np, d))
        self.enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, nh, d * 2, batch_first=True, dropout=0.1), layers)
        self.head = nn.Linear(self.np * d, d)
        self.last_skip = nn.Linear(in_ch, d) if use_last_skip else None

    def forward(self, x):                                     # x: [M, 48, 16]
        M = x.shape[0]
        p = x.transpose(1, 2).unfold(2, self.pl, self.stride)
        p = p.permute(0, 2, 1, 3).reshape(M, self.np, -1)
        z = self.enc(self.embed(p) + self.pos)
        h = self.head(z.flatten(1))
        if self.last_skip is not None:
            h = h + self.last_skip(x[:, -1, :])
        return h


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
    q[..., 1, :] = tmp - F.relu(tmp - dew)      # 零偏 dew<=tmp 硬投影
    q[..., 4, :] = torch.clamp(q[..., 4, :], min=0.0)
    return q


class Base(nn.Module):
    def __init__(self, d=80):
        super().__init__()
        self.d = d
        self.heads = QHeads(d)


# ================================================================== 图/超节点
class GraphLayer(nn.Module):
    """统一可靠度感知几何 GATv2（LocRel：源节点可靠度偏置 + FP32 scatter-softmax）。"""

    def __init__(self, d=80, nh=4, use_rel=True):
        super().__init__()
        self.nh, self.dh, self.use_rel = nh, d // nh, use_rel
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
        if rel is not None and self.use_rel:
            score = score + torch.log(rel[:, s].clamp_min(0.0) + 0.05).unsqueeze(-1)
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
    """M 地理锚定超节点（M=16/25）：Station→Super / Super↔Super / Super→Station。

    防坑 4：绝不注册区域 anchor_pair buffer；所有几何从 hub.geo["anchors"][M] 动态取。
    use_geo=False 时（M16-FreeSuper）去掉全部地理偏置，仅保留内容注意力 + LocRel。
    """

    def __init__(self, d=80, ds=48, nh=4, M=16, use_geo=True):
        super().__init__()
        self.M, self.ds, self.nh, self.dh = M, ds, nh, ds // nh
        self.use_geo = use_geo
        self.qs = nn.Parameter(torch.randn(1, M, ds) * 0.02)
        self.k1 = nn.Linear(d, ds); self.v1 = nn.Linear(d, ds)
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
        self.q2 = nn.Linear(d, ds); self.k2 = nn.Linear(ds, ds); self.v2 = nn.Linear(ds, ds)
        if use_geo:
            self.alpha_out = nn.Parameter(torch.zeros(nh))
            self.L_out = nn.Parameter(torch.zeros(nh) + math.log(400))
            self.mlp_out = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, nh))
        self.out = nn.Linear(ds, d)

    def forward(self, h0, hub, rel):
        B, N, d = h0.shape
        H, dh, M = self.nh, self.dh, self.M
        anc = hub.geo["anchors"][M]
        q = self.qs.expand(B, -1, -1).view(B, M, H, dh)
        k = self.k1(h0).view(B, N, H, dh)
        v = self.v1(h0).view(B, N, H, dh)
        sc = torch.einsum("bmhd,bnhd->bhmn", q, k).float() / math.sqrt(dh)
        dd = anc["dist"].t()                                   # [M,N]
        bias = torch.log(rel.clamp_min(0) + 0.05)[:, None, None, :]
        if self.use_geo:
            pair = torch.stack([anc["dx"].t() / 500, anc["dy"].t() / 500, dd / 500], -1)
            gb = -F.softplus(self.alpha_in)[:, None, None] * torch.log1p(
                dd[None] / F.softplus(self.L_in)[:, None, None])
            gb = gb + self.mlp_in(pair).permute(2, 0, 1)[None]
            bias = bias + gb
        A_in = torch.softmax(sc + bias, -1).to(v.dtype)        # [B,H,M,N]
        S = torch.einsum("bhmn,bnhd->bmhd", A_in, v).reshape(B, M, self.ds)

        for blk in self.blocks:
            sq = blk["q"](S).view(B, M, H, dh)
            sk = blk["k"](S).view(B, M, H, dh)
            sv = blk["v"](S).view(B, M, H, dh)
            ss = torch.einsum("bihd,bjhd->bhij", sq, sk).float() / math.sqrt(dh)
            if self.use_geo:
                ap = anc["pair"]
                gb2 = -F.softplus(self.self_alpha)[:, None, None] * torch.log1p(
                    ap[..., 2][None] * 500 / F.softplus(self.self_L)[:, None, None])
                gb2 = gb2 + self.self_mlp(ap).permute(2, 0, 1)[None]
                ss = ss + gb2
            a = torch.softmax(ss, -1).to(sv.dtype)
            upd = torch.einsum("bhij,bjhd->bihd", a, sv).reshape(B, M, self.ds)
            S = blk["ln1"](S + blk["o"](upd))
            S = blk["ln2"](S + blk["ff"](S))

        q2 = self.q2(h0).view(B, N, H, dh)
        k2 = self.k2(S).view(B, M, H, dh)
        v2 = self.v2(S).view(B, M, H, dh)
        sc2 = torch.einsum("bnhd,bmhd->bhnm", q2, k2).float() / math.sqrt(dh)
        dd2 = anc["dist"]
        if self.use_geo:
            pair2 = torch.stack([-anc["dx"] / 500, -anc["dy"] / 500, dd2 / 500], -1)
            gb3 = -F.softplus(self.alpha_out)[:, None, None] * torch.log1p(
                dd2[None] / F.softplus(self.L_out)[:, None, None])
            gb3 = gb3 + self.mlp_out(pair2).permute(2, 0, 1)[None]
            sc2 = sc2 + gb3
        A_out = torch.softmax(sc2, -1).to(v2.dtype)            # [B,H,N,M]
        hs = torch.einsum("bhnm,bmhd->bnhd", A_out, v2)
        return self.out(hs.reshape(B, N, self.ds))


class GlobalGeoLayer(nn.Module):
    """G2-GlobalGeo：O(N^2) 稠密全图几何注意力（pair_geo 仅按需分配）。"""

    def __init__(self, d=80, nh=4):
        super().__init__()
        self.nh, self.dh = nh, d // nh
        self.q = nn.Linear(d, d); self.k = nn.Linear(d, d); self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.wg = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, nh))
        self.alpha = nn.Parameter(torch.zeros(nh))
        self.L = nn.Parameter(torch.zeros(nh) + math.log(700))
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))

    def forward(self, h, pg):
        B, N, d = h.shape
        H, dh = self.nh, self.dh
        q = self.q(h).view(B, N, H, dh)
        k = self.k(h).view(B, N, H, dh)
        v = self.v(h).view(B, N, H, dh)
        s = torch.einsum("bihd,bjhd->bhij", q, k).float() / math.sqrt(dh)
        gb = self.wg(pg).permute(2, 0, 1)[None]
        gb = gb - F.softplus(self.alpha)[:, None, None] * torch.log1p(
            pg[..., 2][None] * 500 / F.softplus(self.L)[:, None, None])
        a = torch.softmax(s + gb, -1).to(v.dtype)
        out = torch.einsum("bhij,bjhd->bihd", a, v)
        h = self.ln1(h + self.o(out.reshape(B, N, d)))
        return self.ln2(h + self.ff(h))


# ================================================================== 模型 1-9
class PatchTST(Base):
    """纯单站 PatchTST（含 LastSkip）。"""

    def __init__(self, d=80):
        super().__init__(d)
        self.enc = NodeEnc(16, 6, 3, d, use_last_skip=True)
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


class ITransformer(Base):
    """iTransformer-Prob：O(N^2) 全站变量 token 注意力，无任何地理先验。"""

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


class GatedTCN(nn.Module):
    def __init__(self, c, k=3, dilation=1):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(c, 2 * c, k, dilation=dilation)

    def forward(self, x):
        y = self.conv(F.pad(x, (self.pad, 0)))
        a, b = y.chunk(2, dim=1)
        return torch.tanh(a) * torch.sigmoid(b)


def _lin_t(lin, t):
    return lin(t.transpose(-1, -2)).transpose(-1, -2)


class GraphWaveNet(Base):
    """GraphWaveNet-Prob：固定站 ID 自适应邻接 E1/E2 + P_f/P_b（transductive）。"""

    def __init__(self, hub, d=80, c=72, layers=4):
        super().__init__(d)
        self.c, self.layers = c, layers
        self.inp = nn.Linear(16, c)
        self.E1 = nn.Parameter(torch.randn(hub.N, 16) * 0.1)
        self.E2 = nn.Parameter(torch.randn(hub.N, 16) * 0.1)
        self.tcn = nn.ModuleList([GatedTCN(c, 3, 2 ** i) for i in range(layers)])
        self.gw = nn.ModuleList([nn.ModuleList([nn.Linear(c, c) for _ in range(9)])
                                 for _ in range(layers)])
        self.skip = nn.ModuleList([nn.Conv1d(c, c, 1) for _ in range(layers)])
        self.res = nn.ModuleList([nn.Conv1d(c, c, 1) for _ in range(layers - 1)])
        self.out = nn.Sequential(nn.Linear(3 * c * layers, d), nn.GELU(), nn.LayerNorm(d))

    def forward(self, x, ea, hub, rel):
        B, N = x.shape[:2]
        c, L = self.c, 48
        z = self.inp(x).permute(0, 1, 3, 2).contiguous()      # [B,N,c,48]
        A_adp = torch.softmax(torch.relu(self.E1.float() @ self.E2.float().t()), -1).to(z.dtype)
        supports = [hub.geo["P_f"].to(z.dtype), hub.geo["P_b"].to(z.dtype), A_adp]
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


class GraphWaveNetNoAdp(Base):
    """GWNet-NoAdp：零站点 ID 嵌入的纯归纳物理版（仅 P_f, P_b）——可跨洲/未见站。"""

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
        z = self.inp(x).permute(0, 1, 3, 2).contiguous()
        supports = [hub.geo["P_f"].to(z.dtype), hub.geo["P_b"].to(z.dtype)]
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


class G1LocalGAT(Base):
    """G1-LocalGAT：NodeEnc(LastSkip) + 2 层局地 k=8 图 GATv2(LocRel)。"""

    def __init__(self, d=80):
        super().__init__(d)
        self.enc = NodeEnc(16, 6, 3, d, use_last_skip=True)
        self.g1 = GraphLayer(d, use_rel=True)
        self.g2 = GraphLayer(d, use_rel=True)

    def forward(self, x, ea, hub, rel):
        B, N = x.shape[:2]
        h0 = self.enc(x.reshape(B * N, 48, 16)).view(B, N, self.d)
        h = self.g2(self.g1(h0, ea, hub.geo["edge_index"], rel), ea, hub.geo["edge_index"], rel)
        return self.heads([h] * 6)


class FreeSuper(Base):
    """M16-FreeSuper：地理锚点仅作无几何偏置的自由超节点（use_geo=False）。"""

    def __init__(self, d=80, M=16):
        super().__init__(d)
        self.enc = NodeEnc(16, 6, 3, d, use_last_skip=True)
        self.g1 = GraphLayer(d, use_rel=True)
        self.g2 = GraphLayer(d, use_rel=True)
        self.sup = SuperBranch(d, M=M, use_geo=False)
        self.gates = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * d, 32), nn.GELU(), nn.Linear(32, d)) for _ in range(6)])
        for g in self.gates:
            nn.init.zeros_(g[-1].weight)
            g[-1].bias.data.fill_(-2.0)

    def forward(self, x, ea, hub, rel):
        B, N = x.shape[:2]
        h0 = self.enc(x.reshape(B * N, 48, 16)).view(B, N, self.d)
        hloc = self.g2(self.g1(h0, ea, hub.geo["edge_index"], rel), ea, hub.geo["edge_index"], rel)
        hsyn = self.sup(h0, hub, rel)
        hvs = []
        for v in range(6):
            g = torch.sigmoid(self.gates[v](torch.cat([hloc, hsyn], -1)))
            hvs.append(F.layer_norm(hloc + g * hsyn, (self.d,)))
        return self.heads(hvs)


class GeoSynSTG(Base):
    """完全体：NodeEnc(LastSkip) + 2×GraphLayer(LocRel) + SuperBranch(M) + 变量门控。"""

    def __init__(self, d=80, M=16):
        super().__init__(d)
        self.M = M
        self.enc = NodeEnc(16, 6, 3, d, use_last_skip=True)
        self.g1 = GraphLayer(d, use_rel=True)
        self.g2 = GraphLayer(d, use_rel=True)
        self.sup = SuperBranch(d, M=M, use_geo=True)
        self.gates = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * d, 32), nn.GELU(), nn.Linear(32, d)) for _ in range(6)])
        for g in self.gates:
            nn.init.zeros_(g[-1].weight)
            g[-1].bias.data.fill_(-2.0)

    def forward(self, x, ea, hub, rel):
        B, N = x.shape[:2]
        h0 = self.enc(x.reshape(B * N, 48, 16)).view(B, N, self.d)
        hloc = self.g2(self.g1(h0, ea, hub.geo["edge_index"], rel), ea, hub.geo["edge_index"], rel)
        hsyn = self.sup(h0, hub, rel)
        hvs = []
        for v in range(6):
            g = torch.sigmoid(self.gates[v](torch.cat([hloc, hsyn], -1)))
            hvs.append(F.layer_norm(hloc + g * hsyn, (self.d,)))
        return self.heads(hvs)


class GlobalGeo(Base):
    """G2-GlobalGeo：NodeEnc + 2 层 O(N^2) 稠密全图几何注意力。"""

    def __init__(self, d=80):
        super().__init__(d)
        self.enc = NodeEnc(16, 6, 3, d, use_last_skip=True)
        self.g = nn.ModuleList([GlobalGeoLayer(d) for _ in range(2)])

    def forward(self, x, ea, hub, rel):
        B, N = x.shape[:2]
        pg = hub.geo["pair_geo"]
        assert pg is not None, "G2-GlobalGeo 需要 hub.geo['pair_geo']（按需构建）"
        h = self.enc(x.reshape(B * N, 48, 16)).view(B, N, self.d)
        for blk in self.g:
            h = blk(h, pg)
        return self.heads([h] * 6)


# ================================================================== 构建
KINDS = ["patchtst", "itrans", "gwnet", "gwnet_noadp", "g1", "m16free", "m16syn", "m25syn", "g2"]
EU_EA_KINDS = ["patchtst", "itrans", "gwnet", "gwnet_noadp", "g1", "m16free", "m16syn", "g2"]
INDUCTIVE_KINDS = ["patchtst", "gwnet_noadp", "g1", "m16free", "m16syn"]
TRANSFER_KINDS = ["patchtst", "gwnet_noadp", "g1", "m16free", "m16syn"]
NAMES = {
    "patchtst": "PatchTST-Prob", "itrans": "iTransformer-Prob",
    "gwnet": "GraphWaveNet-Prob", "gwnet_noadp": "GWNet-NoAdp",
    "g1": "G1-LocalGAT", "m16free": "M16-FreeSuper",
    "m16syn": "M16-GeoSynSTG", "m25syn": "M25-GeoSynSTG", "g2": "G2-GlobalGeo",
}
ORDER9 = ["m16syn", "m25syn", "m16free", "g1", "patchtst", "itrans", "gwnet_noadp", "gwnet", "g2"]


def build(kind, hub, d=80):
    if kind == "patchtst":
        return PatchTST(d)
    if kind == "itrans":
        return ITransformer(d)
    if kind == "gwnet":
        return GraphWaveNet(hub, d)
    if kind == "gwnet_noadp":
        return GraphWaveNetNoAdp(hub, d)
    if kind == "g1":
        return G1LocalGAT(d)
    if kind == "m16free":
        return FreeSuper(d, M=16)
    if kind == "m16syn":
        return GeoSynSTG(d, M=16)
    if kind == "m25syn":
        return GeoSynSTG(d, M=25)
    if kind == "g2":
        return GlobalGeo(d)
    raise ValueError(kind)


def count_params(model):
    return sum(p.numel() for p in model.parameters()) / 1e3


# ================================================================== 损失/训练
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
        Ltw = Ltw + (trap_twcrps(q[..., k, :], b["y"][..., k], tau, dr) * m).sum() \
            / m.sum().clamp_min(1)
        cnt += 1
    return Lc + lam * (Ltw / cnt)


def val_hs_uniform(hub, n=256):
    idx = np.linspace(0, len(hub.h_va) - 1, n).round().astype(int)
    return hub.h_va[np.unique(idx)]


def _val(model, hub, hs, lam, bs=128):
    model.eval(); tot = 0.0; n = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
        for i in range(0, len(hs), bs):
            tot += float(total_loss(model, hub, hub.batch(hs[i:i + bs]), lam)); n += 1
    return tot / max(n, 1)


def _train_once(hub, kind, tag, seed, ckpt_dir, epochs, bs, accum, min_epochs, patience,
                lam, lr, logf, val_bs):
    set_seed(seed)
    model = build(kind, hub).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    hs_all = hub.h_tr                                  # 全量 5108，严禁 [::2]
    n = len(hs_all)
    total_micro = math.ceil(n / bs)
    opt_steps_per_ep = math.ceil(total_micro / accum)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * opt_steps_per_ep)
    vhs = val_hs_uniform(hub)
    best = (1e18, None, 0); bad = 0
    rng = np.random.default_rng(seed)
    t0 = time.time(); amp = torch.cuda.is_available()
    for ep in range(epochs):
        model.train(); perm = rng.permutation(n); run = 0.0
        opt.zero_grad(set_to_none=True)
        for m_idx, i in enumerate(range(0, n, bs)):
            b = hub.batch(hs_all[perm[i:i + bs]])
            rem = total_micro - (m_idx // accum) * accum
            denom = min(accum, rem)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                loss = total_loss(model, hub, b, lam)
            (loss / denom).backward()
            run += float(loss)
            if (m_idx + 1) % accum == 0 or (m_idx + 1) == total_micro:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); opt.zero_grad(set_to_none=True); sch.step()
        vl = _val(model, hub, vhs, lam, bs=val_bs)
        if vl < best[0]:
            best = (vl, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep)
            bad = 0
        else:
            bad += 1
        msg = f"  [{tag} bs={bs}x{accum}] ep{ep:02d} train {run/total_micro:.4f} val {vl:.4f} bad {bad}"
        print(msg, flush=True)
        if logf is not None:
            logf.write(msg + "\n"); logf.flush()
        if ep + 1 >= min_epochs and bad >= patience:
            break
    model.load_state_dict(best[1]); model.eval()
    os.makedirs(ckpt_dir, exist_ok=True)
    torch.save(best[1], os.path.join(ckpt_dir, f"{tag}.pt"))
    msg = (f"  [{tag}] best_val {best[0]:.4f} best_ep {best[2]} time {(time.time()-t0)/60:.1f}min "
           f"params {count_params(model):.0f}k")
    print(msg, flush=True)
    if logf is not None:
        logf.write(msg + "\n"); logf.flush()
    return model


def train_model(hub, kind, tag, seed, ckpt_dir, epochs=20, bs=32, accum=4, min_epochs=12,
                patience=5, lam=0.25, lr=2e-3, logf=None, val_bs=128):
    """梯度累积训练；若 OOM 自动降 bs 并保持等效批大小（防坑 7）。"""
    try:
        return _train_once(hub, kind, tag, seed, ckpt_dir, epochs, bs, accum, min_epochs,
                           patience, lam, lr, logf, val_bs)
    except torch.cuda.OutOfMemoryError:
        if bs <= 8:
            raise
        print(f"  [{tag}] OOM @ bs={bs} -> retry bs={bs // 4}, accum={accum * 4}", flush=True)
        if logf is not None:
            logf.write(f"  [{tag}] OOM @ bs={bs} -> retry bs={bs // 4}, accum={accum * 4}\n")
            logf.flush()
        gc.collect(); torch.cuda.empty_cache()
        return train_model(hub, kind, tag, seed, ckpt_dir, epochs, bs // 4, accum * 4,
                           min_epochs, patience, lam, lr, logf, val_bs)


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


# ================================================================== 效率实测
def measure_efficiency(kind, hub, bs=16, warm=5, n=15):
    """统一资源实测：训练步（fwd+bwd+step）与推理步的峰值显存 / 单步延迟（BF16）。"""
    bs_try = bs
    while True:
        try:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            model = build(kind, hub).to(DEV)
            model.train()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
            b = hub.batch(hub.h_te[:bs_try])
            amp = torch.cuda.is_available()

            def step():
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    loss = total_loss(model, hub, b, 0.25)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            for _ in range(warm):
                step()
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            for _ in range(n):
                step()
            torch.cuda.synchronize()
            train_ms = (time.time() - t0) / n * 1000.0
            train_peak = torch.cuda.max_memory_allocated() / 1e9
            del opt; gc.collect(); torch.cuda.empty_cache()

            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                for _ in range(warm):
                    model(b["x"], b["ea"], hub, b["rel"])
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                for _ in range(n):
                    model(b["x"], b["ea"], hub, b["rel"])
            torch.cuda.synchronize()
            infer_ms = (time.time() - t0) / n * 1000.0
            infer_peak = torch.cuda.max_memory_allocated() / 1e9
            del model, b; gc.collect(); torch.cuda.empty_cache()
            return dict(bs_used=bs_try, requested_bs=bs, oom=False,
                        train_peak_mem_GB=round(train_peak, 3), infer_peak_mem_GB=round(infer_peak, 3),
                        train_step_ms=round(train_ms, 2), infer_step_ms=round(infer_ms, 2))
        except torch.cuda.OutOfMemoryError:
            model = None; opt = None; b = None
            gc.collect(); torch.cuda.empty_cache()
            if bs_try <= 4:
                return dict(bs_used=bs_try, requested_bs=bs, oom=True,
                            train_peak_mem_GB=np.nan, infer_peak_mem_GB=np.nan,
                            train_step_ms=np.nan, infer_step_ms=np.nan)
            bs_try = bs_try // 2


# ================================================================== 评估辅助
def fixed_risk(hub, hs):
    """固定风险触发（85% 风速 / 15% 气压）：严格读取 hub.obs_causal，绝不读 hub.obs。"""
    tr = hub.is_train
    oc = hub.obs_causal.cpu().numpy()
    mk = hub.mask.cpu().numpy() > 0.5
    idx = None if getattr(hub, "_idx", None) is None else hub._idx.numpy()
    if idx is not None:
        oc = oc[idx]; mk = mk[idx]
    p85 = np.zeros(oc.shape[0]); p15 = np.zeros(oc.shape[0])
    for i in range(oc.shape[0]):
        w = oc[i][tr & mk[i, :, 4], 4]
        s = oc[i][tr & mk[i, :, 5], 5]
        p85[i] = np.percentile(w, 85) if len(w) > 100 else 1e9
        p15[i] = np.percentile(s, 15) if len(s) > 100 else -1e9
    out = np.zeros((len(hs), oc.shape[0], 24), bool)
    for j, h in enumerate(hs):
        out[j] = ((oc[:, h - 5:h + 1, 4].mean(1) > p85) |
                  (oc[:, h - 5:h + 1, 5].mean(1) < p15))[:, None]
    return out


def clim_tables(hub):
    """训练期 (month, hour_of_day) 11 分位气候表；低样本 fallback 严格限定训练集（& tr）。"""
    tr = hub.is_train
    obs = hub.obs.numpy()
    mk = hub.mask.numpy() > 0.5
    idx = None if getattr(hub, "_idx", None) is None else hub._idx.numpy()
    if idx is not None:
        obs, mk = obs[idx], mk[idx]
    N = obs.shape[0]
    import pandas as pd
    t = pd.date_range("2014-01-01", periods=hub.T, freq="h")
    mth = t.month.values - 1
    hod = t.hour.values
    tau = TAU.cpu().numpy().astype(np.float64)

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
        # 站点级训练集 fallback：fb = di[mi & tr]
        arr_tr = np.where(ok & tr[None, :], data, np.nan)[:, tr]
        fb = np.nanquantile(arr_tr, tau, axis=1)                    # [11,N]
        q = np.zeros((N, 12, 24, 11), np.float32)
        for a in range(12):
            for b in range(24):
                sel = np.flatnonzero((mth == a) & (hod == b) & tr)
                sub = np.where(ok[:, sel], data[:, sel], np.nan)
                qq = np.nanquantile(sub, tau, axis=1)               # [11,N]
                cnt = ok[:, sel].sum(1)
                if (cnt < 20).any():
                    qq[:, cnt < 20] = fb[:, cnt < 20]
                q[:, a, b] = qq.T
        tbl[v] = q
    return tbl


def outage_indices(hub):
    rng = np.random.default_rng(0)
    stress = np.sort(rng.choice(hub.N, int(round(0.3 * hub.N)), replace=False))
    healthy = np.setdiff1d(np.arange(hub.N), stress)
    return stress, healthy


def idw_values(D, src_idx, vals, dst_idx, k=8, eps=10.0):
    """反距离加权插值：vals[src_idx] -> dst_idx（k=8 最近邻，权重 1/(d+eps)）。

    严格只读取 src_idx 的统计量，绝不触碰 dst 站任何训练期观测（防坑 9）。
    """
    src_idx = np.asarray(src_idx); dst_idx = np.asarray(dst_idx)
    out = np.zeros((len(dst_idx), vals.shape[1]), np.float32)
    for t, u in enumerate(dst_idx):
        d_us = D[u, src_idx]
        nn = np.argsort(d_us)[:k]
        w = 1.0 / (d_us[nn] + eps)
        w = w / w.sum()
        out[t] = (w[:, None] * vals[nn]).sum(0)
    return out

