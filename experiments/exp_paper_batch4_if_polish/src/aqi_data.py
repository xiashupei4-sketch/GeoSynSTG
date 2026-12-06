# -*- coding: utf-8 -*-
"""Part B · AQI-437 数据层：安全获取、严格因果 LOCF、4 季 72h 隔离划分。

铁律：
* 绝不 pip install / 重装 torch，只读 HDF5（pandas + pytables）。
* 所有统计量（mean/std/P90/P95/P99）严格仅从训练段计算。
* 训练 / 验证 / 测试起报点的完整窗口 [h-47, h+24] 两两不重叠。
* 若数据无法获取，立即报错并给出手动下载指引，绝不生成模拟数据。
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

import discover_b4 as D

ROOT = D.ROOT
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
DEV = "cuda" if torch.cuda.is_available() else "cpu"

TEST_MONTHS = (3, 6, 9, 12)
_RAW = {}


# ================================================================ 数据获取
def ensure_data(data_dir=DATA, log=print):
    env = os.environ.get("GEOSYN_AQI_H5", "")
    if env:
        envp = os.path.abspath(env)
        if os.path.isfile(envp) and os.path.getsize(envp) > 1_000_000:
            log(f"[AQI] using GEOSYN_AQI_H5={envp}")
            return envp
        raise FileNotFoundError(f"GEOSYN_AQI_H5 does not point to a valid full437.h5: {envp}")
    os.makedirs(data_dir, exist_ok=True)
    full = os.path.join(data_dir, "full437.h5")
    small = os.path.join(data_dir, "small36.h5")
    if os.path.isfile(full) and os.path.getsize(full) > 1_000_000:
        return full
    if os.path.isfile(small) and os.path.getsize(small) > 100_000:
        return small
    # 工作区其它位置的回退搜索（零硬编码）
    for dp, dns, _ in os.walk(D.WORKSPACE):
        dns[:] = [d for d in dns if d not in (".git", "__pycache__", ".venv", "venv",
                                              "node_modules", "checkpoints", "results", "cache")]
        for nm in ("full437.h5", "small36.h5"):
            p = os.path.join(dp, nm)
            if os.path.isfile(p) and os.path.getsize(p) > 100_000:
                log(f"[AQI] 复用工作区已有数据 {p}")
                return p
    raise RuntimeError(
        "AQI-437 raw data not found. Download air_quality.zip from the official release "
        "https://github.com/TorchSpatiotemporal/ProcessedDatasets/releases/tag/v1.0.0 "
        "(asset: air/air_quality.zip), extract full437.h5, then either place it at "
        f"{os.path.join(data_dir, 'full437.h5')} or set GEOSYN_AQI_H5 to its path. "
        "The helper scripts/download_aqi.py can perform the download for you.")
    if os.path.isfile(full):
        return full
    if os.path.isfile(small):
        log("[AQI][WARN] full437.h5 不可用，回退 AQI-36 小网络，REPORT 将醒目标注")
        return small
    raise RuntimeError(f"未找到 full437.h5 / small36.h5，请手动放置到 {data_dir}")


def load_raw(data_dir=DATA, log=print):
    key = os.path.abspath(data_dir)
    if key in _RAW:
        return _RAW[key]
    path = ensure_data(data_dir, log)
    log(f"[AQI] 读取 {path}")
    df = pd.read_hdf(path, "pm25")
    st = pd.read_hdf(path, "stations")
    obs = np.asarray(df.values, dtype=np.float32)            # [T, N]
    obs[~np.isfinite(obs)] = np.nan
    obs[obs < 0] = np.nan                                    # 非物理负值 → 缺测
    meta = {}
    for c in ("latitude", "longitude"):
        if c in st.columns:
            meta[c] = st[c].values.astype(np.float32)
    if "latitude" not in meta or "longitude" not in meta:
        cols = [c for c in st.columns if st[c].dtype.kind in "fi"]
        meta["latitude"] = st[cols[0]].values.astype(np.float32)
        meta["longitude"] = st[cols[1]].values.astype(np.float32)
    times = pd.DatetimeIndex(df.index)
    sids = [str(c) for c in df.columns]
    rec = dict(obs=obs.T.copy(), lat=meta["latitude"], lon=meta["longitude"],
               sids=sids, times=times, path=path,
               is_small=os.path.basename(path).startswith("small"))
    _RAW[key] = rec
    log(f"[AQI] T={obs.shape[0]} N_raw={obs.shape[1]} 原生缺测率={np.mean(~np.isfinite(obs))*100:.2f}%")
    return rec


# ================================================================ 时间隔离划分
def time_split(times):
    month = times.month.values
    is_test = np.isin(month, TEST_MONTHS)
    T = len(times)
    val_time = np.zeros(T, bool)
    for m in range(1, 13):
        if m in TEST_MONTHS:
            continue
        idx = np.flatnonzero(month == m)
        if len(idx) == 0:
            continue
        start, end = int(idx[0]), int(idx[-1])
        nxt = m % 12 + 1
        prv = 12 if m == 1 else m - 1
        if nxt in TEST_MONTHS:
            end -= 72                                        # 避开紧邻测试月的前 72h
        if prv in TEST_MONTHS:
            start += 72
        vs = max(start, end - 119)
        if vs <= end:
            val_time[vs:end + 1] = True
    # 训练段：非测试月、非验证段，且距任一测试月边界 ≥72h
    train_time = (~is_test) & (~val_time)
    for m in TEST_MONTHS:
        idx = np.flatnonzero(month == m)
        if len(idx) == 0:
            continue
        a, b = int(idx[0]), int(idx[-1])
        train_time[max(0, a - 72):a] = False
        train_time[b + 1:min(T, b + 72)] = False
    return is_test, val_time, train_time


def spans_ok(hs, mask_time, T, lo=47, hi=24):
    ok = []
    for h in np.asarray(hs):
        a, b = h - lo, h + hi
        if a >= 0 and b < T and mask_time[a:b + 1].all():
            ok.append(int(h))
    return np.asarray(ok, np.int64)


def collect_starts(hs, mask_time, T, lo=47, hi=24, stride=1):
    out = []
    for h in range(lo, T - hi, stride):
        if mask_time[h - lo:h + hi + 1].all():
            out.append(int(h))
    return np.asarray(out, np.int64)


def target_starts(is_test, T, lo=47, hi=24, stride=12):
    """目标窗口 [h+1, h+24] 全部位于测试月内，起点步长 stride。"""
    out = []
    for h in range(lo, T - hi, stride):
        if is_test[h + 1:h + hi + 1].all():
            out.append(h)
    return np.asarray(out, np.int64)


# ================================================================ 图构建
def geo_graph(lat, lon, k=8):
    la = np.asarray(lat, np.float64); lo = np.asarray(lon, np.float64)
    N = len(la)
    ddx = (lo[None, :] - lo[:, None]) * np.cos(np.deg2rad((la[None, :] + la[:, None]) / 2)) * 111.32
    ddy = (la[None, :] - la[:, None]) * 111.32
    Dm = np.sqrt(ddx ** 2 + ddy ** 2).astype(np.float32)
    src, dst = [], []
    for i in range(N):
        order = np.argsort(Dm[i])
        order = order[order != i]
        pick = [int(j) for j in order if Dm[i, j] <= 500.0][:k]
        if len(pick) < k:
            pick = [int(j) for j in order if Dm[i, j] <= 800.0][:k]
        if len(pick) < 2:
            pick = [int(j) for j in order[:2]]
        for j in pick:
            src.append(i); dst.append(j)
    src = np.asarray(src); dst = np.asarray(dst)
    # 保证无孤立点（双向补边）
    for i in range(N):
        has_in = np.any(dst == i)
        if not has_in:
            j = int(np.argsort(Dm[i])[1])
            src = np.append(src, j); dst = np.append(dst, i)
    ei = np.stack([src, dst], 0).astype(np.int64)
    dx = (lo[dst] - lo[src]) * np.cos(np.deg2rad((la[dst] + la[src]) / 2)) * 111.32
    dy = (la[dst] - la[src]) * 111.32
    dd = np.sqrt(dx ** 2 + dy ** 2)
    eg = np.stack([dx / 500, dy / 500, dd / 500], -1).astype(np.float32)
    return Dm, ei, eg


# ================================================================ Hub
class AQIHub:
    def __init__(self, keep=None, data_dir=DATA, obs_override=None, mask_override=None, log=print):
        raw = load_raw(data_dir, log)
        obs = raw["obs"].copy() if obs_override is None else obs_override.copy()
        if mask_override is not None:
            obs = np.where(mask_override, obs, np.nan)
        lat, lon = raw["lat"].copy(), raw["lon"].copy()
        sids = list(raw["sids"])
        times = raw["times"]
        self.times = times
        self.data_path = raw["path"]
        self.is_small = raw["is_small"]
        is_test_t, val_t, train_t = time_split(times)
        T = obs.shape[1]
        self.T = T
        self.is_test_t = is_test_t
        self.val_t = val_t
        self.train_t = train_t
        mask_all = np.isfinite(obs)
        n_tr_valid = (mask_all & train_t[None]).sum(1)
        n_te_valid = (mask_all & is_test_t[None]).sum(1)
        n_tr_total = max(int(train_t.sum()), 1)
        cand = np.isfinite(lat) & np.isfinite(lon) & \
            (n_tr_valid / n_tr_total >= 0.50) & (n_te_valid >= 200)
        if keep is not None:
            cand = np.zeros(len(cand), bool)
            cand[np.asarray(keep, np.int64)] = True
        self.N_raw = obs.shape[0]
        self.keep_idx = np.flatnonzero(cand)
        self.N = len(self.keep_idx)
        self.obs_raw = obs[self.keep_idx]
        self.lat = lat[self.keep_idx]
        self.lon = lon[self.keep_idx]
        self.sids = [sids[i] for i in self.keep_idx]
        self.mask = np.isfinite(self.obs_raw)
        self.is_test, self.val_time, self.train_time = time_split(times)

        # ---- 起报点（严格 72h 窗口隔离）
        self.h_tr = collect_starts(self.train_time, self.train_time, T, stride=1)
        self.h_va = np.concatenate([
            collect_starts(np.arange(T), self.val_time, T, stride=6)
        ]) if self.val_time.any() else np.asarray([], np.int64)
        all_te = target_starts(self.is_test, T, stride=12)
        self.h_te = all_te
        self.h_te_aci = all_te[::2]
        assert len(self.h_te) > 50, f"测试快照太少: {len(self.h_te)}"
        assert np.all(np.diff(self.h_te) > 0)
        if len(self.h_te_aci) > 1:
            assert np.all(np.diff(self.h_te_aci) >= 24), "ACI 起报点未满足 24h 因果延迟"

        # ---- 训练段统计（严格因果，仅训练段实测）
        m_tr = self.mask & self.train_time[None]
        cnt = m_tr.sum(1)
        fill = np.where(m_tr, self.obs_raw, 0.0)
        mean = fill.sum(1) / np.maximum(cnt, 1)
        var = np.where(m_tr, (self.obs_raw - mean[:, None]) ** 2, 0.0).sum(1) / np.maximum(cnt, 1)
        std = np.maximum(np.sqrt(var), 1.0)
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        q = np.zeros((self.N, 3), np.float32)
        for i in range(self.N):
            vv = self.obs_raw[i][m_tr[i]]
            if len(vv) >= 100:
                q[i] = np.quantile(vv, [0.90, 0.95, 0.99])
            else:
                q[i] = [np.nan, np.nan, np.nan]
        self.thr = q                                            # P90/P95/P99（高尾）

        # ---- 严格因果 LOCF（前向沿用最近实测；首段缺失填 mean）
        dfc = pd.DataFrame(self.obs_raw.T).ffill()
        dfc = dfc.fillna(pd.Series(self.mean))
        self.obs_causal = np.asarray(dfc.values.T, dtype=np.float32)
        self.obs_n = np.where(self.mask, (np.where(self.mask, self.obs_raw, 0.0) -
                                          self.mean[:, None]) / self.std[:, None], 0.0)
        self.obs_n = np.clip(self.obs_n, -10.0, 10.0).astype(np.float32)
        self.obs_causal_n = np.clip((self.obs_causal - self.mean[:, None]) /
                                    self.std[:, None], -10.0, 10.0).astype(np.float32)

        # ---- 图
        self.D, ei, eg = geo_graph(self.lat, self.lon, k=8)
        self.edge_index = torch.tensor(ei, device=DEV, dtype=torch.long)
        self.edge_geo = torch.tensor(eg, device=DEV)
        self.A_tilde, self.P_f, self.P_b = self._adjacency()
        la, lo = self.lat, self.lon
        ddx = (lo[None, :] - lo[:, None]) * np.cos(np.deg2rad((la[None, :] + la[:, None]) / 2)) * 111.32
        ddy = (la[None, :] - la[:, None]) * 111.32
        self.pair_geo = torch.tensor(
            np.stack([ddx / 500, ddy / 500, np.sqrt(ddx ** 2 + ddy ** 2) / 500], -1).astype(np.float32),
            device=DEV)
        anchors_np = self._anchors()
        ad, adx, ady = self._anchor_tables(anchors_np)
        self.anchor = torch.tensor(anchors_np, device=DEV)
        self.anchor_dist = torch.tensor(ad, device=DEV)
        self.anchor_dx = torch.tensor(adx, device=DEV)
        self.anchor_dy = torch.tensor(ady, device=DEV)

        # torch 张量
        self.t_obs = torch.tensor(self.obs_raw, device=DEV)
        self.t_causal = torch.tensor(self.obs_causal, device=DEV)
        self.t_mask = torch.tensor(self.mask.astype(np.float32), device=DEV)
        self.t_obs_n = torch.tensor(self.obs_n, device=DEV)
        self.t_causal_n = torch.tensor(self.obs_causal_n, device=DEV)
        self.t_mean = torch.tensor(self.mean, device=DEV)
        self.t_std = torch.tensor(self.std, device=DEV)
        self.t_thr = torch.tensor(np.nan_to_num(q, nan=0.0), device=DEV)
        self.t_lat = torch.tensor(self.lat, device=DEV)
        self.t_lon = torch.tensor(self.lon, device=DEV)
        log(f"[AQI] 保留站点 {self.N}/{self.N_raw} T={T} "
            f"h_tr={len(self.h_tr)} h_va={len(self.h_va)} h_te={len(self.h_te)} "
            f"(aci={len(self.h_te_aci)}) 缺测率={1-self.mask.mean():.4f}")

    def _adjacency(self):
        Dm = self.D
        N = self.N
        Wg = np.zeros((N, N), np.float32)
        for i in range(N):
            idx = np.argsort(Dm[i])[1:9]
            Wg[i, idx] = np.exp(-Dm[i, idx] ** 2 / (2 * 100.0 ** 2))
        Wg = np.maximum(Wg, Wg.T)
        A = Wg + np.eye(N, dtype=np.float32)
        deg = A.sum(1)
        A_t = (A / np.sqrt(deg)[:, None] / np.sqrt(deg)[None, :]).astype(np.float32)
        Wn = Wg + np.eye(N, dtype=np.float32)
        P_f = (Wn / Wn.sum(1, keepdims=True)).astype(np.float32)
        P_b = (Wn.T / Wn.T.sum(1, keepdims=True)).astype(np.float32)
        return (torch.tensor(A_t, device=DEV), torch.tensor(P_f, device=DEV),
                torch.tensor(P_b, device=DEV))

    def _anchors(self):
        le = np.linspace(self.lat.min(), self.lat.max(), 5)
        oe = np.linspace(self.lon.min(), self.lon.max(), 5)
        return np.array([[(le[i] + le[i + 1]) / 2, (oe[j] + oe[j + 1]) / 2]
                         for i in range(4) for j in range(4)], np.float32)

    def _anchor_tables(self, anchors):
        la, lo = self.lat, self.lon
        dy = (anchors[None, :, 0] - la[:, None]) * 111.32
        dx = (anchors[None, :, 1] - lo[:, None]) * np.cos(
            np.deg2rad((anchors[None, :, 0] + la[:, None]) / 2)) * 111.32
        return np.sqrt(dx ** 2 + dy ** 2), dx, dy

    # ------------------------------------------------------------ batch
    def batch(self, hs, stress=None, dur=12, rel_mode="w12", stats=None):
        hs_t = torch.as_tensor(np.asarray(hs), device=DEV, dtype=torch.long)
        hist = hs_t[:, None] + torch.arange(-47, 1, device=DEV)[None, :]
        fut = hs_t[:, None] + torch.arange(1, 25, device=DEV)[None, :]
        B = len(hs_t)
        if stats is None:
            oc = self.t_causal_n[:, hist].permute(1, 0, 2)
            y = self.t_obs_n[:, fut].permute(1, 0, 2)
        else:
            mu, sd = stats
            oc = torch.clamp((self.t_causal[:, hist].permute(1, 0, 2) - mu[None, :, None])
                             / sd[None, :, None], -10.0, 10.0)
            yraw = self.t_obs[:, fut].permute(1, 0, 2)
            mraw = self.t_mask[:, fut].permute(1, 0, 2) > 0.5
            y = torch.where(mraw, (yraw - mu[None, :, None]) / sd[None, :, None],
                            torch.zeros_like(yraw))
            y = torch.clamp(y, -10.0, 10.0)
        mask_h = self.t_mask[:, hist].permute(1, 0, 2)
        hod = (hist % 24).float() / 24
        doy = (hist % 8760).float() / 8760
        tenc = torch.stack([torch.sin(2 * torch.pi * hod), torch.cos(2 * torch.pi * hod),
                            torch.sin(2 * torch.pi * doy), torch.cos(2 * torch.pi * doy)], -1)
        tenc = tenc[:, None].expand(B, self.N, 48, 4)
        x = torch.cat([oc.unsqueeze(-1), mask_h.unsqueeze(-1), tenc], -1)
        rel = mask_h[:, :, -12:].mean(dim=2)
        rel_out, rel_healthy = rel, rel
        if stress is not None and dur > 0:
            idx = torch.as_tensor(np.asarray(stress), device=DEV, dtype=torch.long)
            x[:, idx, -dur:, 0] = oc[:, idx, -(dur + 1):-dur]
            x[:, idx, -dur:, 1] = 0.0
            m_mod = x[:, :, :, 1]
            if rel_mode == "w12":
                rel = m_mod[:, :, -12:].mean(dim=2)
            elif rel_mode == "w6":
                rel = m_mod[:, :, -6:].mean(dim=2)
            elif rel_mode == "exp3":
                k = torch.arange(12, device=DEV, dtype=torch.float32)
                w = torch.exp(-(11.0 - k) / 3.0); w = w / w.sum()
                rel = (m_mod[:, :, -12:] * w[None, None, :]).sum(dim=2)
        y = self.t_obs_n[:, fut].permute(1, 0, 2) if stats is None else y
        ym = self.t_mask[:, fut].permute(1, 0, 2)
        yp = self.t_obs[:, fut].permute(1, 0, 2)
        ea = self.edge_geo[None].expand(B, -1, -1)
        return dict(x=x, y=y, ym=ym, yp=yp, ea=ea, rel=rel, rel_out=rel_out)

    # ------------------------------------------------------------ 审计
    def audit(self):
        mk = self.mask
        block = []
        for i in range(self.N):
            run = 0
            for t in range(self.T):
                if not mk[i, t]:
                    run += 1
                elif run:
                    block.append(run); run = 0
            if run:
                block.append(run)
        block = np.asarray(block if block else [0], np.float64)
        trm = self.train_time
        tem = self.is_test
        return dict(data_path=self.data_path, is_small=bool(self.is_small),
                    N_raw=int(self.N_raw), N_kept=int(self.N),
                    T=int(self.T), overall_miss_rate=float(1 - mk.mean()),
                    raw_miss_rate=float(1 - (np.isfinite(self.obs_raw)).mean()),
                    train_miss_rate=float(1 - mk[:, trm].mean()),
                    test_miss_rate=float(1 - mk[:, tem].mean()),
                    block_len_P50=float(np.percentile(block, 50)),
                    block_len_P90=float(np.percentile(block, 90)),
                    block_len_max=float(block.max()),
                    lat_range=[float(self.lat.min()), float(self.lat.max())],
                    lon_range=[float(self.lon.min()), float(self.lon.max())],
                    n_h_tr=int(len(self.h_tr)), n_h_va=int(len(self.h_va)),
                    n_h_te=int(len(self.h_te)), n_h_te_aci=int(len(self.h_te_aci)))

    def manifest(self, path=None):
        mk = self.mask
        tr = self.train_time[None]; te = self.is_test[None]
        df = pd.DataFrame(dict(
            idx=np.arange(self.N), sid=self.sids, lat=self.lat, lon=self.lon,
            valid_rate_train=(mk & tr).sum(1) / max(int(self.train_time.sum()), 1),
            valid_hours_test=(mk & te).sum(1),
            miss_rate_overall=1 - mk.mean(1),
            mean=self.mean, std=self.std, thrP90=self.thr[:, 0],
            thrP95=self.thr[:, 1], thrP99=self.thr[:, 2]))
        if path:
            df.to_csv(path, index=False, encoding="utf-8-sig")
        return df

    def graph_stats(self, path=None):
        ei = self.edge_index.cpu().numpy()
        indeg = np.bincount(ei[1], minlength=self.N)
        pairs = set((min(int(a), int(b)), max(int(a), int(b))) for a, b in zip(ei[0], ei[1]))
        dist = np.array([self.D[a, b] for a, b in pairs])
        st = dict(n_nodes=int(self.N), n_directed_edges=int(ei.shape[1]),
                  n_undirected_pairs=int(len(pairs)),
                  indegree_min=int(indeg.min()), indegree_max=int(indeg.max()),
                  dist_km=dict(min=float(dist.min()), median=float(np.median(dist)),
                               p90=float(np.percentile(dist, 90)), max=float(dist.max())))
        if path:
            json.dump(st, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        return st


def build(keep=None, obs_override=None, mask_override=None, log=print):
    return AQIHub(keep=keep, obs_override=obs_override, mask_override=mask_override, log=log)
