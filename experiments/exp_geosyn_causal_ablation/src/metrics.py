# -*- coding: utf-8 -*-
"""GeoSynSTG 因果消融 metrics.py —— 梯形 CRPS/twCRPS、尾部误差、CSI、Block Bootstrap。"""
import numpy as np

TAU = np.array([0.01, 0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975, 0.99], np.float64)
W = np.zeros(11, np.float64)
W[0] = (TAU[0] + TAU[1]) / 2
for j in range(1, 10):
    W[j] = (TAU[j + 1] - TAU[j - 1]) / 2
W[10] = 1 - (TAU[9] + TAU[10]) / 2

VARS = ["TMP", "DEW", "WSPD", "WB", "SLP"]
DIRN = {"TMP": "high", "DEW": "high", "WSPD": "high", "WB": "high", "SLP": "low"}


def trap_crps(q, y):
    e = y[..., None] - q
    return 2 * (np.maximum(TAU * e, (TAU - 1) * e) * W).sum(-1)


def trap_twcrps(q, y, tau, direction):
    if direction == "high":
        qv = np.maximum(q - np.asarray(tau)[..., None], 0.0)
        yv = np.maximum(y - tau, 0.0)
    else:
        qv = np.minimum(q - np.asarray(tau)[..., None], 0.0)
        yv = np.minimum(y - tau, 0.0)
    e = yv[..., None] - qv
    return 2 * (np.maximum(TAU * e, (TAU - 1) * e) * W).sum(-1)


def prob_exceed(q, u, direction):
    F = np.zeros_like(q[..., 0])
    for j in range(10):
        qj = q[..., j]; qj1 = q[..., j + 1]
        m = (qj <= u) & (u <= qj1)
        Fj = TAU[j] + (u - qj) / np.maximum(qj1 - qj, 1e-6) * (TAU[j + 1] - TAU[j])
        F = np.where(m, Fj, F)
    F = np.where(u >= q[..., 10], 1.0, F)
    return 1 - F if direction == "high" else F


def wmean(x, w):
    w = w.astype(np.float64)
    return float((x.astype(np.float64) * w).sum() / max(w.sum(), 1.0))


def tail_metrics(pred, true, mask, thr95, thr99, direction):
    """pred/true/mask [S,N,24]; thr95/thr99 [N] 广播。"""
    err = pred.astype(np.float64) - true.astype(np.float64)
    m = mask
    rmse = float(np.sqrt(np.mean(err[m] ** 2))) if m.any() else np.nan
    mae = float(np.mean(np.abs(err[m]))) if m.any() else np.nan
    t95 = thr95[:, None]
    t99 = thr99[:, None]
    e95 = m & ((true > t95) if direction == "high" else (true < t95))
    e99 = m & ((true > t99) if direction == "high" else (true < t99))
    r95 = float(np.sqrt(np.mean(err[e95] ** 2))) if e95.any() else np.nan
    r99 = float(np.sqrt(np.mean(err[e99] ** 2))) if e99.any() else np.nan
    return rmse, mae, r95, r99, int(m.sum())


def csi_at(p, e, m, t):
    pred = p > t
    tp = float((pred & e & m).sum())
    fp = float((pred & (~e) & m).sum())
    fn = float(((~pred) & e & m).sum())
    return tp / max(tp + fp + fn, 1.0)


def select_thr(p, e, m, grid=(.05, .08, .10, .12, .15, .18, .20, .25, .30, .35, .40, .50)):
    return max(grid, key=lambda t: csi_at(p, e, m, t))


def block_bootstrap(diff_snap, block=7, n=2000, seed=0, base=None):
    """配对 block bootstrap：diff_snap [S]（A-B，负值表示 A 更优）。"""
    d = np.asarray(diff_snap, np.float64)
    S = len(d)
    block = int(min(block, S))
    nb = int(np.ceil(S / block))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, max(1, S - block + 1), size=(n, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n, -1)[:, :S]
    means = d[idx].mean(1)
    p1 = float((means >= 0).mean())
    p2 = float(min(1.0, 2 * min(p1, 1.0 - p1)))
    md = float(d.mean())
    return dict(mean_diff=md, rel_diff=float(md / base) if base not in (None, 0) else np.nan,
                ci_lo=float(np.quantile(means, 0.025)), ci_hi=float(np.quantile(means, 0.975)),
                n_ge0=int((means >= 0).sum()), p_one_sided=p1, p_two_sided=p2, n=n)
