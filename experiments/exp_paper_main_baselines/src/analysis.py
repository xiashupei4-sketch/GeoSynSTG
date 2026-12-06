# -*- coding: utf-8 -*-
"""批次1 专项分析：三口径断报、空间-滞后相关、门控/尺度参数、极端案例注意力。"""
import os, json, time
import numpy as np
import pandas as pd
import torch

import core
import metrics

ROOT = core.ROOT
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)


# ---------------------------------------------------------------- 三口径断报
def cell_num_den(out, v):
    m = out["ym"][v]
    return (out[v]["crps"] * m).sum(-1), m.sum(-1)


SINGLE_STATION = {"PatchTST-Prob", "LSTM-Prob", "TimeMixer-Prob"}


def outage_rows(cell_clean, cell_stress, hub, stress, healthy, S):
    rows = []
    subsets = [("All-100", np.arange(hub.N)), ("Outage-30", stress), ("Healthy-70", healthy)]
    for (name, v), (nc, dc) in cell_clean.items():
        ns, ds = cell_stress[(name, v)]
        for sub, idx in subsets:
            c = float(nc[:, idx].sum() / max(dc[:, idx].sum(), 1e-9))
            s = float(ns[:, idx].sum() / max(ds[:, idx].sum(), 1e-9))
            note = ""
            if sub == "Healthy-70" and name in SINGLE_STATION:
                note = "单站豁免（无跨站边，退化恒0，不计入空间均值）"
            rows.append(dict(model=name, variable=v, subset=sub, n_cells=int(S * len(idx)),
                             CRPS_clean=c, CRPS_stress=s, dCRPS=s - c,
                             dCRPS_pct=(s - c) / max(c, 1e-9) * 100.0, note=note))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 空间-滞后相关
def _clim_means(hub):
    """每站 (month, hour) 训练期均值（仅 MASK==1）。"""
    obs = hub.obs.cpu().numpy()
    mk = hub.mask.cpu().numpy() > .5
    tr = hub.is_train
    t = pd.date_range("2014-01-01", periods=hub.T, freq="h")
    mth = t.month.values - 1
    hod = t.hour.values
    mu = np.zeros((hub.N, 6, 12, 24), np.float32)
    okn = np.zeros((12, 24), np.int64)
    for a in range(12):
        for b in range(24):
            sel = (mth == a) & (hod == b) & tr
            okn[a, b] = int(sel.sum())
            for k in range(6):
                v = obs[:, sel, k]
                m = mk[:, sel, k]
                s = np.where(m, v, 0.0).sum(1)
                cnt = m.sum(1)
                mu[:, k, a, b] = s / np.maximum(cnt, 1)
    return mu, mth, hod


def spatial_lag_corr(hub, path=None):
    t0 = time.time()
    mu, mth, hod = _clim_means(hub)
    obs = hub.obs.cpu().numpy()
    mk = (hub.mask.cpu().numpy() > .5).astype(np.float32)
    la = hub.lat.cpu().numpy(); lo = hub.lon.cpu().numpy()
    D = hub.D.astype(np.float32)
    bins = [0, 150, 350, 600, 900, 1300, 2000]
    varmap = {"TMP": 0, "WSPD": 4, "SLP": 5}
    lags = [0, 6, 12, 24]
    rows = []
    for v, ch in varmap.items():
        a = obs[:, :, ch] - mu[:, ch][:, mth, hod]
        a = np.where(mk[:, :, ch] > 0, a, 0.0).astype(np.float32)
        for lag in lags:
            X = a[:, :hub.T - lag] if lag > 0 else a
            Y = a[:, lag:] if lag > 0 else a
            num = X @ Y.T
            ssx = (X ** 2).sum(1); ssy = (Y ** 2).sum(1)
            corr = num / np.sqrt(np.outer(ssx, ssy) + 1e-9)
            np.fill_diagonal(corr, np.nan)
            for bi in range(len(bins) - 1):
                lo_, hi_ = bins[bi], bins[bi + 1]
                mm = (D >= lo_) & (D < hi_)
                if not mm.any():
                    continue
                rows.append(dict(variable=v, lag=lag, bin=f"{lo_}-{hi_}km", direction="all",
                                 corr_mean=float(np.nanmean(corr[mm])), n_pairs=int(mm.sum())))
            if lag in (12, 24):
                # 注意：corr[j, i] = corr(a_j(t), a_i(t+lag))，行 j 领先、列 i 滞后，
                # 因此方向掩码必须按 [row=j, col=i] 构造，不能转置。
                up = np.zeros((hub.N, hub.N), bool)
                dn = np.zeros((hub.N, hub.N), bool)
                for i in range(hub.N):
                    up[:, i] = lo < lo[i] - 1.0        # j 在目标站 i 西侧（上游）
                    dn[:, i] = lo > lo[i] + 1.0        # j 在目标站 i 东侧（下游）
                for bi in range(len(bins) - 1):
                    lo_, hi_ = bins[bi], bins[bi + 1]
                    mm = (D >= lo_) & (D < hi_)
                    for nm, sel in [("upstream_west", up & mm), ("downstream_east", dn & mm)]:
                        if sel.any():
                            rows.append(dict(variable=v, lag=lag, bin=f"{lo_}-{hi_}km", direction=nm,
                                             corr_mean=float(np.nanmean(corr[sel])),
                                             n_pairs=int(sel.sum())))
    df = pd.DataFrame(rows)
    if path:
        df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"[spatial_lag_corr] {len(df)} rows in {time.time()-t0:.1f}s")
    return df


# ---------------------------------------------------------------- 门控统计
def _extreme_flags(hub, yp, ym):
    """[6] 通道极端标志（24h 目标期内任一超过 P95 / 低于 P05）。

    u/v 为有符号分量，统一用风速幅值 WSPD 判定大风事件，避免负向大风被漏掉。
    """
    flags = {}
    cfg = {0: ("tmp", 4, "high"), 1: ("dew", 4, "high"), 4: ("wspd", 4, "high"),
           5: ("slp", 1, "low")}
    names = ["TMP", "DEW", "u", "v", "WSPD", "SLP"]
    for k, (key, idx, dr) in cfg.items():
        th = hub.thr[key][:, idx].cpu().numpy()[None, :, None]
        val = yp[..., k]
        m = ym[..., k] > 0.5
        e = m & ((val > th) if dr == "high" else (val < th))
        flags[names[k]] = e.any(-1)
    mw = ym[..., 4] > 0.5
    thw = hub.thr["wspd"][:, 4].cpu().numpy()[None, :, None]
    ext_w = mw & (yp[..., 4] > thw)
    flags["u"] = ext_w.any(-1)
    flags["v"] = ext_w.any(-1)
    return flags


@torch.no_grad()
def gate_stats(hub, ckpt_dir, seeds, path=None):
    hs = hub.h_te
    acc = {}
    for v in ["TMP", "DEW", "u", "v", "WSPD", "SLP"]:
        acc[v] = dict(g=[], ge=[], gn=[])
    for sd in seeds:
        model = core.build("syn", hub).to(core.DEV)
        model.load_state_dict(torch.load(os.path.join(ckpt_dir, f"syn_{sd}.pt"),
                                         map_location=core.DEV))
        model.eval()
        for i in range(0, len(hs), 64):
            b = hub.batch(hs[i:i + 64])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                _, gates = model(b["x"], b["ea"], hub, b["rel"], ret_gate=True)
            gates = gates.float().cpu().numpy()              # [6,B,N]
            yp = b["yp"].float().cpu().numpy()
            ym = b["ym"].float().cpu().numpy()
            fl = _extreme_flags(hub, yp, ym)
            names = ["TMP", "DEW", "u", "v", "WSPD", "SLP"]
            for k, v in enumerate(names):
                g = gates[k]
                e = fl[v]
                acc[v]["g"].append(g.ravel())
                acc[v]["ge"].append(g[e])
                acc[v]["gn"].append(g[~e])
        del model
        torch.cuda.empty_cache()
    rows = []
    for v, d in acc.items():
        g = np.concatenate(d["g"]); ge = np.concatenate(d["ge"]); gn = np.concatenate(d["gn"])
        rows.append(dict(variable=v, mean_gate=float(g.mean()), std_gate=float(g.std()),
                         mean_extreme=float(ge.mean()), mean_normal=float(gn.mean()),
                         diff_extreme_minus_normal=float(ge.mean() - gn.mean()),
                         n_extreme=int(ge.size), n_normal=int(gn.size)))
    df = pd.DataFrame(rows)
    if path:
        df.to_csv(path, index=False, encoding="utf-8-sig")
    return df


# ---------------------------------------------------------------- 地理尺度参数
@torch.no_grad()
def geo_params(hub, ckpt_dir, seeds, path=None):
    cols = {}
    for sd in seeds:
        model = core.build("syn", hub).to(core.DEV)
        model.load_state_dict(torch.load(os.path.join(ckpt_dir, f"syn_{sd}.pt"),
                                         map_location=core.DEV))
        sup = model.sup
        sp = torch.nn.functional.softplus
        vals = {}
        vals[("Station->Super", "alpha")] = sp(sup.alpha_in).cpu().numpy()
        vals[("Station->Super", "L_km")] = sp(sup.L_in).cpu().numpy()
        vals[("Super<->Super", "alpha")] = sp(sup.self_alpha).cpu().numpy()
        vals[("Super<->Super", "L_km")] = sp(sup.self_L).cpu().numpy()
        vals[("Super->Station", "alpha")] = sp(sup.alpha_out).cpu().numpy()
        vals[("Super->Station", "L_km")] = sp(sup.L_out).cpu().numpy()
        for k, v in vals.items():
            cols.setdefault(k, []).append(v)
        del model
        torch.cuda.empty_cache()
    rows = []
    for (stage, kind), vs in cols.items():
        v = np.mean(np.stack(vs, 0), 0)
        for h, x in enumerate(v):
            rows.append(dict(stage=stage, param=kind, head=h + 1, value=float(x)))
    df = pd.DataFrame(rows)
    if path:
        df.to_csv(path, index=False, encoding="utf-8-sig")
    return df


# ---------------------------------------------------------------- 极端案例注意力
@torch.no_grad()
def extreme_cases(hub, ckpt_dir, seeds, path_npz=None):
    obs = hub.obs.cpu().numpy()
    mk = hub.mask.cpu().numpy() > .5
    hs = np.asarray(hub.h_te)
    slp_mean = np.array([np.nanmean(np.where(mk[:, h, 5], obs[:, h, 5], np.nan)) for h in hs])
    tmp_mean = np.array([np.nanmean(np.where(mk[:, h, 0], obs[:, h, 0], np.nan)) for h in hs])
    cases = {}
    for nm, j, ch, mode in [("storm", int(np.nanargmin(slp_mean)), 5, "min"),
                            ("heatwave", int(np.nanargmax(tmp_mean)), 0, "max")]:
        h = int(hs[j])
        vals = np.where(mk[:, h, ch], obs[:, h, ch], np.nan)
        tgt = int(np.nanargmin(vals)) if mode == "min" else int(np.nanargmax(vals))
        Ain = []; Aout = []
        for sd in seeds:
            model = core.build("syn", hub).to(core.DEV)
            model.load_state_dict(torch.load(os.path.join(ckpt_dir, f"syn_{sd}.pt"),
                                             map_location=core.DEV))
            model.eval()
            b = hub.batch([h])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                h0 = model.enc(b["x"].reshape(1 * hub.N, 48, 16)).view(1, hub.N, 80)
                _, ai, ao = model.sup(h0, hub, b["rel"], ret_attn=True)
            Ain.append(ai[0].cpu().numpy()); Aout.append(ao[0].cpu().numpy())
            del model
            torch.cuda.empty_cache()
        cases[nm] = dict(h=h, target=tgt, value=float(vals[tgt]),
                         Ain=np.mean(Ain, 0), Aout=np.mean(Aout, 0))
    if path_npz:
        np.savez(path_npz,
                 lat=hub.lat.cpu().numpy(), lon=hub.lon.cpu().numpy(),
                 anchor=hub.anchor.cpu().numpy(),
                 storm_Ain=cases["storm"]["Ain"], storm_Aout=cases["storm"]["Aout"],
                 storm_target=cases["storm"]["target"], storm_h=cases["storm"]["h"],
                 storm_value=cases["storm"]["value"],
                 heat_Ain=cases["heatwave"]["Ain"], heat_Aout=cases["heatwave"]["Aout"],
                 heat_target=cases["heatwave"]["target"], heat_h=cases["heatwave"]["h"],
                 heat_value=cases["heatwave"]["value"])
    def ts(h):
        return str(pd.Timestamp("2014-01-01") + pd.Timedelta(hours=int(h)))
    info = {nm: dict(h=c["h"], time=ts(c["h"]), target_sid=hub.sids[c["target"]],
                     target_value=round(c["value"], 3)) for nm, c in cases.items()}
    json.dump(info, open(os.path.join(RES, "extreme_cases.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    return info
