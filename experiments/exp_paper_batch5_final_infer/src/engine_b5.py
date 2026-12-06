# -*- coding: utf-8 -*-
"""批次5 · 统一推理引擎（纯推理，0 训练 / 0 backward / 0 改权重）。

提供：
  * batch_b5          : 严格因果、可变断报时长/恢复偏移/可靠度窗口/填补器注入的批次构造函数
  * make_idw          : 断报站最近 12h 的严格因果 IDW-Local8 / IDW-Global8 标准化异常插补
  * infer_nd          : NA-100 三变量 (TMP/WSPD/SLP) 逐快照逐站 CRPS 分子/分母
  * infer_aqi_nd      : AQI-437 修复版逐快照逐站 CRPS 分子/分母（消灭 24× 重复除以 cnt Bug）
  * 冻结权重加载器与 eps 连续扫描子类
  * Station→Super 逐头注意力导出（Property 1 实证审计）
"""
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

import discover_b5 as D
import core
import models_b15 as M15
import propagation as P
import metrics as BM

PP = D.PP
DEV = D.DEV
SEEDS = D.SEEDS
V3 = D.V3


# ================================================================ 可靠度窗口
def rel_from_mask(m, mode):
    """m: [B,N,12,K] 掩码通道切片。返回 rel [B,N]。"""
    mm = m.mean(-1) if m.shape[-1] > 1 else m[..., 0]
    if mode == "w12":
        return mm.mean(-1)
    if mode == "w6":
        return mm[..., -6:].mean(-1)
    if mode == "exp3":
        k = torch.arange(12, device=m.device, dtype=torch.float32)
        w = torch.exp(-(11.0 - k) / 3.0)
        w = w / w.sum()
        return (mm * w[None, None, :]).sum(-1)
    raise ValueError(mode)


# ================================================================ 批次构造
def batch_b5(hub, hs, stress=None, rel_mode="w12", mask_tail=0, offset=0,
             imput=None, mask_valid=False):
    """严格因果；断报从窗口末尾遮蔽 mask_tail 小时，最近 offset 小时保留原始观测。

    imput: [B,n_stress,12,6] 标准化插补值，覆盖断报站 [-12:]；与 mask_tail=12 配合使用。
    """
    hs_t = torch.as_tensor(np.asarray(hs), device=DEV, dtype=torch.long)
    hist = hs_t[:, None] + torch.arange(-47, 1, device=DEV)[None, :]
    fut = hs_t[:, None] + torch.arange(1, 25, device=DEV)[None, :]
    B = len(hs_t)
    oc = hub.obs_causal_n[:, hist, :].permute(1, 0, 2, 3)
    mask_h = hub.mask[:, hist, :].permute(1, 0, 2, 3)
    hod = (hist % 24).float() / 24
    doy = (hist % 8760).float() / 8760
    tenc = torch.stack([torch.sin(2 * torch.pi * hod), torch.cos(2 * torch.pi * hod),
                        torch.sin(2 * torch.pi * doy), torch.cos(2 * torch.pi * doy)], -1)
    tenc = tenc[:, None].expand(B, hub.N, 48, 4)
    x = torch.cat([oc, mask_h, tenc], -1)
    if stress is not None and mask_tail > 0:
        idx = torch.as_tensor(np.asarray(stress), device=DEV, dtype=torch.long)
        start = -(mask_tail + offset)
        end = -offset if offset > 0 else None
        ref = oc[:, idx, -(mask_tail + offset + 1), :]          # [B,ns,6]
        x[:, idx, start:end, :6] = ref[:, :, None, :]
        x[:, idx, start:end, 6:12] = 0.0
    if imput is not None and stress is not None:
        idx = torch.as_tensor(np.asarray(stress), device=DEV, dtype=torch.long)
        imp = torch.as_tensor(imput, device=DEV, dtype=x.dtype)
        x[:, idx, -12:, :6] = imp
        x[:, idx, -12:, 6:12] = 1.0 if mask_valid else 0.0
    rel = rel_from_mask(x[..., -12:, 6:12], rel_mode)
    y = hub.obs_n[:, fut, :].permute(1, 0, 2, 3)
    ym = hub.mask[:, fut, :].permute(1, 0, 2, 3)
    yp = hub.obs[:, fut, :].permute(1, 0, 2, 3)
    ea = hub.est[None].expand(B, -1, -1)
    return dict(x=x, y=y, ym=ym, yp=yp, ea=ea, rel=rel)


# ================================================================ IDW 插补
def make_idw(hub, hs, stress, healthy, kind="local", k=8, obs_c=None, mk=None):
    """断报站最近 12h 严格因果 IDW（同小时标准化异常）。

    仅使用 t<=t0 且掩码有效的健康邻站，绝不读取断报站自身或未来观测。
    kind: 'local' | 'global'
    """
    if obs_c is None:
        obs_c = hub.obs_causal_n.detach().cpu().numpy().astype(np.float32)
    if mk is None:
        mk = (hub.mask.detach().cpu().numpy() > 0.5)
    Dm = hub.D.astype(np.float32)
    hs = np.asarray(hs)
    N, T, C = obs_c.shape
    stress = np.asarray(stress)
    NS = len(stress)
    healthy_mask = np.zeros(N, bool)
    healthy_mask[healthy] = True
    hours = hs[:, None] + np.arange(-12, 0)[None, :]            # [S,12]
    uniq, inv = np.unique(hours.ravel(), return_inverse=True)
    mapcol = inv.reshape(hours.shape)
    Th = len(uniq)
    out = np.zeros((len(hs), NS, 12, C), np.float32)
    order_all = np.argsort(Dm, 1)
    for si, i in enumerate(stress):
        order = order_all[i]
        order = order[order != i]
        dref = Dm[i][order]
        w = 1.0 / (dref + 10.0)
        self_oc = obs_c[i][uniq, :]                             # [Th,C] 自身 LOCF
        for c in range(C):
            OC = obs_c[order][:, :, c][:, uniq]                 # [N-1,Th]
            MK = (mk[order][:, :, c] & healthy_mask[order][:, None])[:, uniq]  # [N-1,Th]
            if kind == "local":
                kk = min(k, MK.shape[0])
                ww = w[:kk, None] * MK[:kk, :]
                num = (ww * OC[:kk, :]).sum(0)
                den = ww.sum(0)
            else:
                cum = np.cumsum(MK, axis=0)
                rank = cum - 1
                inc = MK & (rank < k)
                ww = w[:, None] * inc
                num = (ww * OC).sum(0)
                den = ww.sum(0)
            val = np.where(den > 0, num / np.maximum(den, 1e-9), self_oc[:, c])
            val = np.clip(val, -10.0, 10.0).astype(np.float32)
            out[:, si, :, c] = val[mapcol]
    return out


# ================================================================ NA-100 推理
@torch.no_grad()
def infer_nd(hub, model, hs, stress=None, rel_mode="w12", mask_tail=0, offset=0,
             imput=None, mask_valid=False, bs=128):
    num = {v: [] for v in V3}
    den = {v: [] for v in V3}
    rels = []
    amp = torch.cuda.is_available()
    model.eval()
    hs = np.asarray(hs)
    for i in range(0, len(hs), bs):
        imp = None if imput is None else imput[i:i + bs]
        b = batch_b5(hub, hs[i:i + bs], stress, rel_mode, mask_tail, offset, imp, mask_valid)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            raw = model(b["x"], b["ea"], hub, b["rel"])
        q = core.quantile_phys(core.construct_q(raw.float()), hub)
        qs = {"TMP": q[..., 0, :], "WSPD": q[..., 4, :], "SLP": q[..., 5, :]}
        yp = b["yp"]
        true = {"TMP": yp[..., 0], "WSPD": yp[..., 4], "SLP": yp[..., 5]}
        ymv = {"TMP": b["ym"][..., 0] > 0.5, "WSPD": b["ym"][..., 4] > 0.5,
               "SLP": b["ym"][..., 5] > 0.5}
        for v in V3:
            c = core.trap_crps(qs[v], true[v])
            m = ymv[v].float()
            num[v].append((c * m).sum(-1).float().cpu().numpy())
            den[v].append(m.sum(-1).float().cpu().numpy())
        rels.append(b["rel"].float().cpu().numpy())
    return dict(num={v: np.concatenate(num[v]) for v in V3},
                den={v: np.concatenate(den[v]) for v in V3},
                rel=np.concatenate(rels))


# ================================================================ AQI 推理（修复版）
def ensure_aqi_loader():
    """用 tables 直读 pandas-HDFStore，绕过 pandas/tables 版本校验；不改旧源码。"""
    import tables

    def _dec(a):
        return np.array([x.decode() if isinstance(x, (bytes, bytearray)) else x for x in a])

    def load_raw_tables(data_dir=None, log=print):
        path = D.AQI_H5
        if path in D.AD._RAW:
            return D.AD._RAW[path]
        f = tables.open_file(path, "r")
        pm = f.root.pm25
        obs = pm.block0_values.read()
        cols = pm.axis0.read()
        ax1 = pm.axis1.read()
        st = f.root.stations
        names = [str(x) for x in _dec(st.block0_items)]
        svals = st.block0_values.read()
        f.close()
        import pandas as pd
        times = pd.DatetimeIndex(pd.to_datetime(ax1))
        lat = svals[:, names.index("latitude")].astype(np.float32)
        lon = svals[:, names.index("longitude")].astype(np.float32)
        sids = [str(int(c)) for c in cols]
        rec = dict(obs=np.asarray(obs, np.float32).T.copy(), lat=lat, lon=lon,
                   sids=sids, times=times, path=path, is_small=False)
        D.AD._RAW[path] = rec
        log(f"[AQI-b5] tables 直读 {os.path.basename(path)} T={obs.shape[0]} N={obs.shape[1]}")
        return rec

    D.AD.load_raw = load_raw_tables


@torch.no_grad()
def infer_aqi_nd(hub, model, hs, stress=None, dur=12, rel_mode="w12", bs=32, stats=None):
    num = []
    den = []
    nbrs = []
    rels = []
    amp = torch.cuda.is_available()
    model.eval()
    if stats is None:
        mu, sd = hub.t_mean, hub.t_std
    else:
        mu, sd = stats
    s_idx, d_idx = hub.edge_index[0], hub.edge_index[1]
    for i in range(0, len(hs), bs):
        b = hub.batch(hs[i:i + bs], stress, dur, rel_mode, stats=stats)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            raw = model(b["x"], b["ea"], hub, b["rel"])
        qn = core.construct_q(raw.float())
        qp = torch.clamp(qn * sd[None, :, None, None] + mu[None, :, None, None], min=0.0)
        qs = (qp - mu[None, :, None, None]) / sd[None, :, None, None]
        y = b["y"]
        ym = b["ym"]
        valid = ym > 0.5
        cnum = (core.trap_crps(qs, y) * valid).sum(-1)
        cden = valid.sum(-1).float()
        num.append(cnum.float().cpu().numpy())
        den.append(cden.float().cpu().numpy())
        m12 = b["x"][..., 1][:, :, -12:].mean(-1)
        nn = torch.zeros_like(m12)
        dd = torch.zeros_like(m12)
        nn.index_add_(1, d_idx, m12[:, s_idx])
        dd.index_add_(1, d_idx, torch.ones_like(m12[:, s_idx]))
        nbrs.append((nn / dd.clamp_min(1.0)).float().cpu().numpy())
        rels.append(b["rel"].float().cpu().numpy())
    return dict(num=np.concatenate(num), den=np.concatenate(den),
                nbr=np.concatenate(nbrs), rel=np.concatenate(rels))


# ================================================================ 聚合工具
def cell_crps(num, den, idx=None):
    if idx is None:
        return float(num.sum() / max(den.sum(), 1e-9))
    return float(num[:, idx].sum() / max(den[:, idx].sum(), 1e-9))


def snap_crps(num, den, idx=None):
    if idx is None:
        return num.sum(1) / np.maximum(den.sum(1), 1e-9)
    return num[:, idx].sum(1) / np.maximum(den[:, idx].sum(1), 1e-9)


def mean3(vals):
    return np.mean(np.stack(vals, 0), 0)


def pair_boot(da, db, block=14, n=2000, seed=0, base=None):
    """配对块自助 diff = A - B（A、B 为逐快照序列）。"""
    diff = np.asarray(da) - np.asarray(db)
    if base is None:
        base = float(np.mean(db))
    r = BM.block_bootstrap(diff, block, n, seed=seed, base=base)
    return r


# ================================================================ 模型构建 / 加载
class EpsGraphLayer(core.GraphLayer):
    """源可靠度对数偏置可参数化（eps 取代 0.05 底；eps=inf → 无偏置）。"""

    def __init__(self, d=80, nh=4, eps=0.05, hard=False):
        super().__init__(d, nh)
        self.eps = eps
        self.hard = hard

    def forward(self, h, ea, ei, rel=None):
        # 边界恒等：eps=0.05 与 Frozen+Rel、eps=inf 与 NoRel 逐比特委托旧实现
        if not self.hard:
            if not np.isfinite(self.eps):
                return super().forward(h, ea, ei, None)
            if abs(self.eps - 0.05) <= 1e-12:
                return super().forward(h, ea, ei, rel)
        B, N, d = h.shape
        q = self.q(h).view(B, N, self.nh, self.dh)
        k = self.k(h).view(B, N, self.nh, self.dh)
        v = self.v(h).view(B, N, self.nh, self.dh)
        e = self.we(ea)
        e = e.view(1, -1, self.nh, self.dh) if ea.dim() == 2 else e.view(B, -1, self.nh, self.dh)
        s, dd = ei[0], ei[1]
        score = F.leaky_relu(q[:, dd] + k[:, s] + e, negative_slope=0.2).sum(-1) \
            / math.sqrt(self.dh) + self.att.view(1, 1, self.nh)
        if rel is not None:
            if self.hard:
                rh = (rel.float() >= 0.05).float() + 1e-6
                score = score + torch.log(rh[:, s]).unsqueeze(-1)
            elif np.isfinite(self.eps):
                score = score + torch.log(rel[:, s].clamp_min(0) + self.eps).unsqueeze(-1)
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


class EpsSuperBranch(core.SuperBranch):
    """SynRel 对数偏置可参数化（eps 取代 0.05 底）。"""

    def __init__(self, hub, d=80, ds=48, nh=4, M=16, eps=0.05, hard=False):
        super().__init__(hub, d=d, ds=ds, nh=nh, M=M)
        self.eps = eps
        self.hard = hard

    def _rel_logbias(self, rel):
        if self.hard:
            rh = (rel.float() >= 0.05).float() + 1e-6
            return torch.log(rh)
        if np.isfinite(self.eps):
            return torch.log(rel.clamp_min(0) + self.eps)
        return None

    def forward(self, h0, hub, rel, ret_attn=False):
        # 边界恒等：eps=0.05 → Frozen+Rel；eps=inf → NoRel（rel 视为全 1）
        if not self.hard:
            if not np.isfinite(self.eps):
                return super().forward(h0, hub, torch.ones_like(rel), ret_attn)
            if abs(self.eps - 0.05) <= 1e-12:
                return super().forward(h0, hub, rel, ret_attn)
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
        rb = self._rel_logbias(rel)
        bias = gb if rb is None else rb[:, None, None, :] + gb
        A_in = torch.softmax(sc + bias, -1).to(v.dtype)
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
        A_out = torch.softmax(sc2 + gb3, -1).to(v2.dtype)
        hs = torch.einsum("bhnm,bmhd->bnhd", A_out, v2)
        out = self.out(hs.reshape(B, N, self.ds))
        if ret_attn:
            return out, A_in.float().mean(1), A_out.float().mean(1)
        return out


class EpsGeoSynSTG(M15.GeoSynSTGAbl):
    """与 GeoSynSTG 参数逐位一致，仅把可靠度偏置底 0.05 参数化为 eps。"""

    def __init__(self, hub, eps=0.05, hard=False, d=80):
        super().__init__(hub, True, True, d=d)
        self.g1 = EpsGraphLayer(d, eps=eps, hard=hard)
        self.g2 = EpsGraphLayer(d, eps=eps, hard=hard)
        self.sup = EpsSuperBranch(hub, d=d, eps=eps, hard=hard)


class EpsS2Block(PP.SpatialStructuredBlockRel):
    def __init__(self, d=80, nh=4, ff=112, eps=0.05, hard=False):
        super().__init__(d, nh, ff)
        self.eps = eps
        self.hard = hard

    def _lr(self, rel):
        if self.hard:
            return torch.log((rel.float() >= 0.05).float() + 1e-6)
        if np.isfinite(self.eps):
            return torch.log(rel.clamp_min(0.0) + self.eps).float()
        return torch.zeros_like(rel).float()

    def forward(self, h, hub, meta, Pn, rel):
        B, N, d = h.shape
        H, dh = self.nh, self.dh
        log_rel = self._lr(rel)
        q = self.qi(h).view(B, N, H, dh)
        k = self.ki(h).view(B, N, H, dh)
        v = self.vi(h).view(B, N, H, dh)
        sc = torch.einsum("bihd,bjhd->bhij", q, k).float() / math.sqrt(dh)
        sc = sc + self.intra_bias(hub.pair_geo).permute(2, 0, 1)[None] \
            + meta.mask[Pn][None, None] + log_rel[:, None, None, :]
        a = torch.softmax(sc, -1).to(v.dtype)
        out_i = torch.einsum("bhij,bjhd->bihd", a, v).reshape(B, N, d)
        h = self.ln1(h + self.oi(out_i))
        logits = self.pool_score(h).squeeze(-1).float() + log_rel
        R = h.new_zeros((B, Pn, d))
        rel_sub = torch.zeros((B, Pn), device=h.device, dtype=torch.float32)
        for p in range(Pn):
            idx = (meta.labels[Pn] == p).nonzero(as_tuple=True)[0]
            w = torch.softmax(logits[:, idx], -1).to(h.dtype)
            R[:, p] = torch.einsum("bn,bnd->bd", w, h[:, idx])
            rel_sub[:, p] = rel[:, idx].float().mean(-1)
        qr = self.qr(R).view(B, Pn, H, dh)
        kr = self.kr(R).view(B, Pn, H, dh)
        vr = self.vr(R).view(B, Pn, H, dh)
        sr = torch.einsum("bihd,bjhd->bhij", qr, kr).float() / math.sqrt(dh)
        sr = sr + self.inter_bias(meta.pair[Pn]).permute(2, 0, 1)[None]
        if np.isfinite(self.eps) or self.hard:
            if self.hard:
                lr_sub = torch.log((rel_sub >= 0.05).float() + 1e-6)
            else:
                lr_sub = torch.log(rel_sub.clamp_min(0.0) + self.eps)
            sr = sr + lr_sub[:, None, None, :]
        ar = torch.softmax(sr, -1).to(vr.dtype)
        out_r = torch.einsum("bhij,bjhd->bihd", ar, vr).reshape(B, Pn, d)
        R = self.ln_r(R + self.or_(out_r))
        h_reg = R[:, meta.labels[Pn], :]
        h = self.ln2(h + self.fuse(torch.cat([h, h_reg], -1)))
        return self.ln3(h + self.ff(h))


class EpsS2T(PP.S2TransformerRel):
    def __init__(self, hub, eps=0.05, hard=False, d=80, nh=4, ff=112):
        super().__init__(hub, d, nh, ff)
        self.blocks = torch.nn.ModuleList(
            [EpsS2Block(d, nh, ff, eps=eps, hard=hard) for _ in range(3)])


class EpsGWNet(PP.GraphWaveNetRel):
    def __init__(self, hub, eps=0.05, hard=False):
        super().__init__(hub)
        self.eps = eps
        self.hard = hard

    def _rel_support_eps(self, A, rel, dtype):
        if self.hard:
            w = (rel.float() >= 0.05).float() + 1e-6
        elif np.isfinite(self.eps):
            w = (rel.clamp_min(0.0) + self.eps) / (1.0 + self.eps)
        else:
            return A.float().to(dtype)[None].expand(rel.shape[0], -1, -1)
        Af = A.float()
        A_raw = Af[None, :, :] * w[:, :, None]
        orig_col = Af.sum(0, keepdim=True)[None]
        new_col = A_raw.sum(1, keepdim=True).clamp_min(1e-6)
        return (A_raw * (orig_col / new_col)).to(dtype)

    def forward(self, x, ea, hub, rel):
        if not self.hard and abs(self.eps - 0.05) <= 1e-12:
            return super().forward(x, ea, hub, rel)
        B, N = x.shape[:2]
        c, L = self.c, 48
        z = self.inp(x).permute(0, 1, 3, 2).contiguous()
        A_adp = torch.softmax(torch.relu(self.E1.float() @ self.E2.float().t()), -1).to(z.dtype)
        supports = [self._rel_support_eps(A, rel, z.dtype)
                    for A in (hub.P_f, hub.P_b, A_adp)]
        skips = []
        for i in range(self.layers):
            t = self.tcn[i](z.contiguous().reshape(B * N, c, L)).reshape(B, N, c, L)
            u = t
            for s, Ab in enumerate(supports):
                h1 = torch.einsum("bnm,bnct->bmct", Ab, t)
                h2 = torch.einsum("bnm,bnct->bmct", Ab, h1)
                u = u + core._lin_t(self.gw[i][3 * s], t) \
                    + core._lin_t(self.gw[i][3 * s + 1], h1) \
                    + core._lin_t(self.gw[i][3 * s + 2], h2)
            if i < self.layers - 1:
                z = z + self.res[i](u.contiguous().reshape(B * N, c, L)).reshape(B, N, c, L)
            skips.append(self.skip[i](u.contiguous().reshape(B * N, c, L)).reshape(B, N, c, L))
        sk = torch.cat(skips, 2)
        hs = torch.cat([sk[..., -1], sk[..., -6:].mean(-1), sk.mean(-1)], -1)
        return self.heads([self.out(hs)] * 6)


# ---------------------------------------------------------------- 构建/加载 NA-100
def build_backbone(kind, hub, rel=False):
    if kind == "stg":
        return M15.GeoSynSTGAbl(hub, True, True) if rel else M15.GeoSynSTGAbl(hub, False, False)
    if kind == "s2t":
        return PP.S2TransformerRel(hub) if rel else M15.S2TransformerProb(hub)
    if kind == "gwnet":
        return PP.GraphWaveNetRel(hub) if rel else core.GraphWaveNet(hub)
    raise ValueError(kind)


def ckpt_backbone(kind, sd):
    if kind == "stg":
        return os.path.join(D.BATCH15_CK, f"norel_{sd}.pt")
    if kind == "s2t":
        return os.path.join(D.BATCH15_CK, f"s2t_{sd}.pt")
    if kind == "gwnet":
        return os.path.join(D.BATCH1_CK, f"gwnet_{sd}.pt")
    raise ValueError(kind)


def build_eps(kind, hub, eps, hard=False):
    if kind == "stg":
        return EpsGeoSynSTG(hub, eps=eps, hard=hard)
    if kind == "s2t":
        return EpsS2T(hub, eps=eps, hard=hard)
    if kind == "gwnet":
        return EpsGWNet(hub, eps=eps, hard=hard)
    raise ValueError(kind)


def load_backbone(kind, sd, hub, rel=False, eps=None, hard=False):
    if eps is None:
        model = build_backbone(kind, hub, rel=rel).to(DEV)
    else:
        model = build_eps(kind, hub, eps, hard=hard).to(DEV)
    model.load_state_dict(torch.load(ckpt_backbone(kind, sd), map_location=DEV), strict=True)
    model.eval()
    return model


NA100_KEYS = {
    "patchtst": ("core", "patchtst", D.BATCH1_CK),
    "stgcn": ("core", "stgcn", D.BATCH1_CK),
    "gwnet_noadp": ("core", "gwnet_noadp", D.BATCH1_CK),
    "hdtts": ("b15", "hdtts", D.BATCH15_CK),
    "s2t": ("b15", "s2t", D.BATCH15_CK),
    "gwnet": ("core", "gwnet", D.BATCH1_CK),
    "s2t_rel": ("b3", "s2t_rel", D.BATCH3_CK),
    "gwnet_rel": ("b3", "gwnet_rel", D.BATCH3_CK),
}


def build_na100_key(key, hub):
    if key == "norel":
        return M15.GeoSynSTGAbl(hub, False, False)
    if key == "dualrel":
        return M15.GeoSynSTGAbl(hub, True, True)
    if key == "frozen_rel":
        return M15.GeoSynSTGAbl(hub, True, True)
    fam, k, _ = NA100_KEYS[key]
    if fam == "core":
        return core.build(k, hub)
    if fam == "b15":
        return M15.build_b15(k, hub)
    if fam == "b3":
        return PP.build_new(k, hub)
    raise ValueError(key)


def ckpt_na100_key(key, sd):
    if key == "norel":
        return os.path.join(D.BATCH15_CK, f"norel_{sd}.pt")
    if key == "dualrel":
        return os.path.join(D.BATCH1_CK, f"syn_{sd}.pt")
    if key == "frozen_rel":
        return os.path.join(D.BATCH15_CK, f"norel_{sd}.pt")
    _, _, d = NA100_KEYS[key]
    return os.path.join(d, f"{key}_{sd}.pt")


def load_na100_key(key, sd, hub):
    model = build_na100_key(key, hub).to(DEV)
    model.load_state_dict(torch.load(ckpt_na100_key(key, sd), map_location=DEV), strict=True)
    model.eval()
    return model


# ================================================================ Station→Super 逐头注意力
def sup_attn_in_perhead(model, x, hub, rel):
    B, N = x.shape[:2]
    h0 = model.enc(x.reshape(B * N, 48, 16)).view(B, N, model.d)
    h0 = h0 + model.last(x[:, :, -1, :])
    sup = model.sup
    H, dh, M = sup.nh, sup.dh, sup.M
    q = sup.qs.expand(B, -1, -1).view(B, M, H, dh)
    k = sup.k1(h0).view(B, N, H, dh)
    v = sup.v1(h0).view(B, N, H, dh)
    sc = torch.einsum("bmhd,bnhd->bhmn", q, k).float() / math.sqrt(dh)
    dd = hub.anchor_dist.t()
    pair = torch.stack([hub.anchor_dx.t() / 500, hub.anchor_dy.t() / 500, dd / 500], -1)
    gb = -F.softplus(sup.alpha_in)[:, None, None] * torch.log1p(
        dd[None] / F.softplus(sup.L_in)[:, None, None])
    gb = gb + sup.mlp_in(pair).permute(2, 0, 1)[None]
    bias = torch.log(rel.clamp_min(0) + 0.05)[:, None, None, :] + gb
    A = torch.softmax(sc + bias, -1)
    return A.float()  # [B,H,M,N]


@torch.no_grad()
def sup_attn_series(hub, model, hs, stress=None, rel_mode="w12", mask_tail=12,
                    offset=0, use_rel=True, bs=128):
    out = []
    model.eval()
    amp = torch.cuda.is_available()
    hs = np.asarray(hs)
    for i in range(0, len(hs), bs):
        b = batch_b5(hub, hs[i:i + bs], stress, rel_mode, mask_tail, offset)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            rel_sup = b["rel"] if use_rel else torch.ones_like(b["rel"])
        out.append(sup_attn_in_perhead(model, b["x"], hub, rel_sup).cpu().numpy())
    return np.concatenate(out, 0)
