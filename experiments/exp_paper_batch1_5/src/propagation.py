# -*- coding: utf-8 -*-
"""批次1.5 污染传播解剖 + 训练期动机审计。"""
import os
from collections import deque
import numpy as np
import pandas as pd
import torch

import discover  # noqa
import core
import analysis
import metrics


# ---------------------------------------------------------------- 断报拓扑
def regional_blocks_25(hub):
    lon = hub.lon.cpu().numpy()
    order = np.argsort(lon)
    N = len(order)
    return {
        "West25": np.sort(order[:25]),
        "Central25": np.sort(order[N // 2 - 12:N // 2 + 13]),
        "East25": np.sort(order[-25:]),
    }


def directed_hop_rings(hub, outage_idx):
    N = hub.N
    ei = hub.edge_index.cpu().numpy()
    adj = [[] for _ in range(N)]
    for s, d in zip(ei[0], ei[1]):
        adj[int(s)].append(int(d))
    dist = np.full(N, 999, dtype=int)
    q = deque()
    for u in outage_idx:
        dist[int(u)] = 0
        q.append(int(u))
    while q:
        u = q.popleft()
        for v in adj[u]:
            if dist[v] > dist[u] + 1:
                dist[v] = dist[u] + 1
                q.append(v)
    return {
        "Outage_0Hop": np.flatnonzero(dist == 0),
        "Healthy_1Hop": np.flatnonzero(dist == 1),
        "Healthy_2Hop": np.flatnonzero(dist == 2),
        "Healthy_Remote_ge3Hop": np.flatnonzero(dist >= 3),
        "Healthy_All": np.flatnonzero(dist >= 1),
    }, dist


def random_degree_buckets(hub, stress, healthy):
    ei = hub.edge_index.cpu().numpy()
    src, dst = ei[0], ei[1]
    stress_set = set(int(x) for x in stress)
    deg = np.zeros(hub.N, dtype=int)
    for s, d in zip(src, dst):
        if int(s) in stress_set:
            deg[int(d)] += 1
    d = deg[healthy]
    return {
        "Deg_0_1": healthy[d <= 1],
        "Deg_2_3": healthy[(d >= 2) & (d <= 3)],
        "Deg_ge4": healthy[d >= 4],
    }, deg


def cell_num_den(out, v):
    return analysis.cell_num_den(out, v)


def crps_from_cells(num, den, idx):
    num = np.asarray(num); den = np.asarray(den)
    return float(num[:, idx].sum() / max(den[:, idx].sum(), 1e-9))


# ---------------------------------------------------------------- 训练期动机图
def spatial_lag_train_only(hub, path=None):
    t = pd.date_range("2014-01-01", periods=hub.T, freq="h")
    mth = t.month.values - 1
    hod = t.hour.values
    tr = np.asarray(hub.is_train, bool)
    tr_idx = np.flatnonzero(tr)
    mu, _, _ = analysis._clim_means(hub)          # 仅训练期 (month,hour) 均值
    obs = hub.obs.cpu().numpy()
    mk = (hub.mask.cpu().numpy() > .5).astype(np.float32)
    D = hub.D.astype(np.float32)
    lo = hub.lon.cpu().numpy()
    bins = [0, 150, 350, 600, 900, 1300, 2000]
    rows = []
    varmap = {"TMP": 0, "WSPD": 4, "SLP": 5}
    for v, ch in varmap.items():
        a = obs[:, tr_idx, ch] - mu[:, ch][:, mth[tr_idx], hod[tr_idx]]
        a = np.where(mk[:, tr_idx, ch] > 0, a, 0.0).astype(np.float32)
        for lag in [0, 6, 12, 24]:
            X = a[:, :-lag] if lag > 0 else a
            Y = a[:, lag:] if lag > 0 else a
            num = X @ Y.T
            ssx = (X ** 2).sum(1); ssy = (Y ** 2).sum(1)
            corr = num / np.sqrt(np.outer(ssx, ssy) + 1e-9)
            np.fill_diagonal(corr, np.nan)
            for bi in range(len(bins) - 1):
                lo_, hi_ = bins[bi], bins[bi + 1]
                mm = (D >= lo_) & (D < hi_)
                if mm.any():
                    rows.append(dict(variable=v, lag=lag, bin=f"{lo_}-{hi_}km", direction="all",
                                     corr_mean=float(np.nanmean(corr[mm])), n_pairs=int(mm.sum())))
            if lag in (12, 24):
                up = np.zeros((hub.N, hub.N), bool)
                dn = np.zeros((hub.N, hub.N), bool)
                for i in range(hub.N):
                    up[:, i] = lo < lo[i] - 1.0
                    dn[:, i] = lo > lo[i] + 1.0
                for bi in range(len(bins) - 1):
                    lo_, hi_ = bins[bi], bins[bi + 1]
                    mm = (D >= lo_) & (D < hi_)
                    for nm, sel in [("upstream_west", up & mm), ("downstream_east", dn & mm)]:
                        if sel.any():
                            rows.append(dict(variable=v, lag=lag, bin=f"{lo_}-{hi_}km",
                                             direction=nm,
                                             corr_mean=float(np.nanmean(corr[sel])),
                                             n_pairs=int(sel.sum())))
    df = pd.DataFrame(rows)
    if path:
        df.to_csv(path, index=False, encoding="utf-8-sig")
    return df, tr_idx


# ---------------------------------------------------------------- 站点清单/图统计
def station_manifest(hub, path=None):
    mk = hub.mask.cpu().numpy()
    rows = []
    for i in range(hub.N):
        rows.append(dict(idx=i, sid=hub.sids[i],
                         lat=float(hub.lat[i].cpu()), lon=float(hub.lon[i].cpu()),
                         miss_rate_6ch=float((mk[i] <= .5).mean()),
                         miss_rate_slp=float((mk[i, :, 5] <= .5).mean())))
    df = pd.DataFrame(rows)
    if path:
        df.to_csv(path, index=False, encoding="utf-8-sig")
    return df


def graph_stats(hub, path=None):
    import json
    ei = hub.edge_index.cpu().numpy()
    s, d = ei[0], ei[1]
    D = hub.D
    pairs = set()
    for a, b in zip(s, d):
        pairs.add((min(int(a), int(b)), max(int(a), int(b))))
    dists = np.array([D[a, b] for a, b in pairs], np.float64)
    obs = hub.obs.cpu().numpy()
    mk = hub.mask.cpu().numpy() > .5
    u = obs[..., 2]; v = obs[..., 3]
    cos_all, ang_all = [], []
    for a, b in pairs:
        m = mk[a, :, 2] & mk[b, :, 2] & mk[a, :, 3] & mk[b, :, 3]
        if m.sum() < 100:
            continue
        ua, va, ub, vb = u[a, m], v[a, m], u[b, m], v[b, m]
        na = np.sqrt(ua ** 2 + va ** 2) + 1e-6
        nb = np.sqrt(ub ** 2 + vb ** 2) + 1e-6
        cs = (ua * ub + va * vb) / (na * nb)
        cos_all.append(cs.mean())
        ang_all.append(np.degrees(np.arccos(np.clip(cs, -1, 1))).mean())
    st = dict(
        n_nodes=int(hub.N), n_directed_edges=int(len(s)), n_undirected_pairs=int(len(pairs)),
        edge_distance_km=dict(min=float(dists.min()), p10=float(np.percentile(dists, 10)),
                              p25=float(np.percentile(dists, 25)),
                              median=float(np.median(dists)), p75=float(np.percentile(dists, 75)),
                              p90=float(np.percentile(dists, 90)), max=float(dists.max()),
                              mean=float(dists.mean())),
        wind_vector_consistency=dict(mean_cos=float(np.mean(cos_all)),
                                     median_cos=float(np.median(cos_all)),
                                     mean_abs_angle_deg=float(np.mean(ang_all)),
                                     n_pairs=int(len(cos_all))),
        miss_rate_overall=float((hub.mask.cpu().numpy() <= .5).mean()),
    )
    if path:
        json.dump(st, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return st
