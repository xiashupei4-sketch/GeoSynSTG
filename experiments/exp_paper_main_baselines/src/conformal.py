# -*- coding: utf-8 -*-
"""批次1 conformal.py —— Raw vs 24h 因果 Global Scaled-ACI + Ex-ante/Winkler。

显式断言测试快照严格 24h 步长（无窗口重叠），否则需改为 FIFO 释放队列。
"""
import numpy as np

VARS = ["TMP", "WSPD", "WB", "SLP"]
DIRN = {"TMP": "high", "WSPD": "high", "WB": "high", "SLP": "low"}
METHODS = ["Raw", "GlobalScaledACI"]


def _thr(hub, v):
    return {"TMP": hub.thr["tmp"], "WSPD": hub.thr["wspd"], "WB": hub.thr["wb"],
            "SLP": hub.thr["slp"]}[v].cpu().numpy()


def calibrate(hub, out, y, mask, alpha=0.1):
    q = {}
    for v in VARS:
        q05 = out[v]["q05"]; q95 = out[v]["q95"]
        sp = np.maximum(q95 - q05, 1e-3)
        sc = np.maximum(q05 - y[v], y[v] - q95) / sp
        m = mask[v]
        lev = min(1.0, (1 - alpha) * (1 + 1.0 / max(int(m.sum()), 1)))
        q[v] = float(np.quantile(sc[m], lev)) if m.any() else 0.0
    return q


def _is(a, b, y, alpha=0.1):
    return (b - a) + (2 / alpha) * np.maximum(a - y, 0) + (2 / alpha) * np.maximum(y - b, 0)


def causal_test(hub, out, y, mask, q0, alpha=0.1, gamma=0.05, fixed=None):
    assert np.all(np.diff(hub.h_te) >= 24), "测试快照非 24h 步长：需改为按时间戳 FIFO 释放"
    S = y["TMP"].shape[0]
    st = {m: {v: dict(cov=0., cn=0, ex=0., exn=0, post=0., postn=0, pod=0., podn=0,
                     fc=0., fcn=0, fw=0., fwn=0, wink=0., wn=0., wid=0.)
              for v in VARS} for m in METHODS}
    for v in VARS:
        th = _thr(hub, v); d = DIRN[v]
        p90 = (th[:, 3] if d == "high" else th[:, 2])[:, None]
        p95 = (th[:, 4] if d == "high" else th[:, 1])[:, None]
        qg = dict(q0)[v]
        for s in range(S):
            if s > 0:
                yp = y[v][s - 1]; mp = mask[v][s - 1]
                q05p = out[v]["q05"][s - 1]; q95p = out[v]["q95"][s - 1]
                sp = np.maximum(q95p - q05p, 1e-3)
                lc = q05p - qg * sp; hc = q95p + qg * sp
                if v == "WSPD":
                    lc = np.maximum(lc, 0.0)
                miss = (~((yp >= lc) & (yp <= hc))) & mp
                if mp.any():
                    qg += gamma * (float(miss[mp].mean()) - alpha)
            yv = y[v][s]; mv = mask[v][s]
            q05 = out[v]["q05"][s]; q95 = out[v]["q95"][s]
            q10 = out[v]["q10"][s]; q90 = out[v]["q90"][s]
            sp = np.maximum(q95 - q05, 1e-3)
            trig = (q90 > p90) if d == "high" else (q10 < p90)
            post = (yv > p95) if d == "high" else (yv < p95)
            for meth in METHODS:
                qq = 0.0 if meth == "Raw" else qg
                lc = q05 - qq * sp; hc = q95 + qq * sp
                if v == "WSPD":
                    lc = np.maximum(lc, 0.0)
                inside = (yv >= lc) & (yv <= hc)
                r = st[meth][v]
                r["cov"] += float(inside[mv].sum()); r["cn"] += int(mv.sum())
                me = mv & trig
                r["ex"] += float(inside[me].sum()); r["exn"] += int(me.sum())
                mpst = mv & post
                r["post"] += float(inside[mpst].sum()); r["postn"] += int(mpst.sum())
                r["pod"] += float((trig & post & mv).sum()); r["podn"] += int(mpst.sum())
                if fixed is not None:
                    fm = mv & fixed[s]
                    r["fc"] += float(inside[fm].sum()); r["fcn"] += int(fm.sum())
                    r["fw"] += float(_is(lc, hc, yv)[fm].sum()); r["fwn"] += int(fm.sum())
                r["wink"] += float(_is(lc, hc, yv)[mv].sum()); r["wn"] += int(mv.sum())
                r["wid"] += float((hc - lc)[mv].sum())
    res = {}
    for m in METHODS:
        res[m] = {}
        for v in VARS:
            r = st[m][v]
            res[m][v] = dict(coverage=r["cov"] / max(r["cn"], 1),
                             exante=r["ex"] / max(r["exn"], 1),
                             trigger_rate=r["exn"] / max(r["cn"], 1),
                             posthoc=r["post"] / max(r["postn"], 1),
                             pod95=r["pod"] / max(r["podn"], 1),
                             fixed_cov=r["fc"] / max(r["fcn"], 1),
                             fixed_winkler=r["fw"] / max(r["fwn"], 1),
                             winkler=r["wink"] / max(r["wn"], 1),
                             width=r["wid"] / max(r["wn"], 1), n=r["cn"])
    return res
