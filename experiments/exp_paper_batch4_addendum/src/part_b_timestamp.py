# -*- coding: utf-8 -*-
"""Part B：WEATHER-5K 起报时间可用性。

B1  CPU 字段取证与全量计数（TIME_DIFF 单位/符号/999999、CSV↔缓存对齐、分期暴露计数）
B2  观测时间截断的冻结权重配对推理（原输入 vs t_obs<=t0 截断输入）

口径：历史窗 t0-47h..t0h，目标窗 t0+1h..t0+24h；TIME_DIFF 单位分钟，
      正偏移 = 实际观测晚于名义整点；只对 t_obs > t0 且原掩码有效的输入做截断。
"""
import os
import re
import json
import time
import hashlib

import numpy as np
import pandas as pd
import torch

import core
import part_a_outage_masks as PA

DEV = core.DEV
V3 = ["TMP", "WSPD", "SLP"]
CH6 = ["TMP", "DEW", "u", "v", "WSPD", "SLP"]
H0 = pd.Timestamp("2014-01-01 00:00:00")
T = 87648
SENTINEL = 999999.0


# ---------------------------------------------------------------- B1 读取
def parse_mask(s):
    return np.array(re.findall(r"[01]", str(s)), dtype=np.int8)


def _load_one_csv(path, hour_index):
    df = pd.read_csv(path, usecols=["DATE", "TMP", "DEW", "WND_ANGLE", "WND_RATE", "SLP",
                                    "MASK", "TIME_DIFF"])
    dt = pd.to_datetime(df["DATE"], errors="coerce")
    dup = int(dt.duplicated().sum())
    df = df.assign(_dt=dt).dropna(subset=["_dt"]).drop_duplicates("_dt").set_index("_dt").sort_index()
    n_extra = int((df.index < hour_index[0]).sum() + (df.index > hour_index[-1]).sum())
    df = df.reindex(hour_index)
    n_missing = int(df["DATE"].isna().sum()) if "DATE" in df else 0
    mm = np.stack([parse_mask(x) for x in df["MASK"].fillna("[0 0 0 0 0]").values])
    tmp = pd.to_numeric(df["TMP"], errors="coerce").values.astype(np.float32)
    dew = pd.to_numeric(df["DEW"], errors="coerce").values.astype(np.float32)
    ang = pd.to_numeric(df["WND_ANGLE"], errors="coerce").values.astype(np.float32)
    rate = pd.to_numeric(df["WND_RATE"], errors="coerce").values.astype(np.float32)
    slp = pd.to_numeric(df["SLP"], errors="coerce").values.astype(np.float32)
    td = pd.to_numeric(df["TIME_DIFF"], errors="coerce").values.astype(np.float32)
    rec = np.zeros((len(hour_index), 6), np.float32)
    rec[:, 0] = tmp
    rec[:, 1] = dew
    r = np.deg2rad(ang)
    rec[:, 2] = -rate * np.sin(r)
    rec[:, 3] = -rate * np.cos(r)
    rec[:, 4] = rate
    rec[:, 5] = slp
    m_tmp = mm[:, 0] * np.isfinite(tmp)
    m_dew = mm[:, 1] * np.isfinite(dew)
    m_ang = mm[:, 2]
    m_rt = mm[:, 3] * np.isfinite(rate)
    m_slp = mm[:, 4] * np.isfinite(slp)
    m_uv = m_ang * m_rt
    valid6 = np.stack([m_tmp, m_dew, m_uv, m_uv, m_rt, m_slp], 1) > 0.5
    stat = dict(dup=dup, missing=int(n_missing), extra=n_extra)
    return rec, valid6, td, stat


def load_b1(assets, hub, cache_dir, res_dir, log=print):
    """读取 100 站原始 CSV：对齐、重建掩码、与缓存逐元素核对、全量计数。"""
    t0 = time.time()
    w5k = assets.get("w5k")
    sta = os.path.join(w5k, "global_weather_stations")
    sids = [str(x) for x in np.load(os.path.join(assets["na100_cache"], "meta.npz"),
                                    allow_pickle=True)["sid"]]
    hour_index = pd.date_range(H0, periods=T, freq="h")
    N = len(sids)
    td = np.full((N, T), np.nan, np.float32)
    valid6 = np.zeros((N, T, 6), bool)
    recon_rows = []
    for i, sid in enumerate(sids):
        p = os.path.join(sta, sid + ".csv")
        if not os.path.exists(p):
            recon_rows.append(dict(sid=sid, status="MISSING_CSV", dup=0, missing=T, extra=0,
                                   mask_mismatch=None, obs_maxabsdiff=None))
            continue
        rec, v6, tdi, stat = _load_one_csv(p, hour_index)
        td[i] = tdi
        valid6[i] = v6
        # 与缓存原始观测/掩码逐元素核对
        o_c = hub.obs[i].cpu().numpy()
        m_c = hub.mask[i].cpu().numpy() > 0.5
        mm = int((m_c != v6).sum())
        fin = np.isfinite(o_c) & np.isfinite(rec)
        dmax = float(np.max(np.abs(o_c[fin] - rec[fin]))) if fin.any() else 0.0
        recon_rows.append(dict(sid=sid, status="OK", dup=stat["dup"], missing=stat["missing"],
                               extra=stat["extra"], mask_mismatch=mm, obs_maxabsdiff=dmax))
        if i % 20 == 0:
            log(f"  [B1] aligned {i}/{N} ({time.time()-t0:.0f}s)")
    recon = pd.DataFrame(recon_rows)
    recon.to_csv(os.path.join(res_dir, "timestamp_cache_alignment.csv"),
                 index=False, encoding="utf-8-sig")
    ok = recon[recon.status == "OK"]
    mask_mismatch = int(ok.mask_mismatch.fillna(0).sum())
    obs_maxdiff = float(ok.obs_maxabsdiff.fillna(0).max()) if len(ok) else None
    log(f"[B1] 对齐完成: stations_ok={len(ok)}/{N} mask_mismatch={mask_mismatch} "
        f"obs_maxabsdiff={obs_maxdiff} ({time.time()-t0:.1f}s)")

    np.savez_compressed(os.path.join(cache_dir, "b1_td_valid.npz"),
                        td=td, valid6=valid6, sids=np.array(sids))
    return dict(td=td, valid6=valid6, sids=sids, recon=recon,
                mask_mismatch=mask_mismatch, obs_maxabsdiff=obs_maxdiff)


def _split_ranges(assets):
    info = json.load(open(os.path.join(assets["causal_cache"], "causal_info.json"), encoding="utf-8"))
    sp = info["splits"]
    return {"train": tuple(sp["train"]), "val": tuple(sp["val"]),
            "test": tuple(sp["test"]), "all": (0, T)}


def count_rows(td, valid6, assets):
    """按分期统计 TIME_DIFF 行类别（分母=站点小时行）。"""
    allv5 = valid6[:, :, 0] & valid6[:, :, 1] & valid6[:, :, 2] & valid6[:, :, 4] & valid6[:, :, 5]
    fin = np.isfinite(td)
    pos = fin & (td > 0) & (td < SENTINEL)
    neg = fin & (td < 0)
    eq0 = fin & (td == 0)
    sent = fin & (td >= SENTINEL)
    nan = ~fin
    rows = []
    for scope, (lo, hi) in _split_ranges(assets).items():
        L = hi - lo
        rec = dict(scope=scope, hours=L, total_station_hours=int(td.shape[0] * L))
        rec["rows_eq0"] = int(eq0[:, lo:hi].sum())
        rec["rows_neg"] = int(neg[:, lo:hi].sum())
        rec["rows_pos"] = int(pos[:, lo:hi].sum())
        rec["rows_sentinel"] = int(sent[:, lo:hi].sum())
        rec["rows_nan"] = int(nan[:, lo:hi].sum())
        rec["rows_pos_allvalid5"] = int((pos & allv5)[:, lo:hi].sum())
        rec["rows_pos_partial"] = int((pos & (~allv5) & valid6.any(-1))[:, lo:hi].sum())
        for c, nm in enumerate(CH6):
            rec[f"pos_valid_{nm}"] = int((pos & valid6[:, :, c])[:, lo:hi].sum())
        den = max(rec["total_station_hours"], 1)
        rec["pos_allvalid5_frac_of_all_rows"] = rec["rows_pos_allvalid5"] / den
        rec["pos_anyvalid_rows"] = int((pos & valid6.any(-1))[:, lo:hi].sum())
        rows.append(rec)
    return pd.DataFrame(rows)


def window_counts(hs, td, valid6, back=48):
    """严格按 t_obs > t0 且原掩码有效统计历史窗内暴露（全量，按 48 个滞后逐个累计）。"""
    hs = np.asarray(hs, np.int64)
    S = len(hs)
    N = td.shape[0]
    exposed_ch = np.zeros((N, td.shape[1], 6), bool)
    win_any = np.zeros(S, bool)
    ws_any = np.zeros((N, S), bool)
    chan_expo = 0
    for k in range(back):
        d = hs - (back - 1) + k                       # [S] 名义时刻
        td_k = td[:, d]                              # [N,S]
        v_k = valid6[:, d, :]                        # [N,S,6]
        later = d[None, :] + td_k / 60.0 > hs[None, :]
        over = (td_k > 0)[:, :, None] & later[:, :, None] & v_k
        if not over.any():
            continue
        exposed_ch[:, d, :] |= over
        win_any |= over.any(axis=(0, 2))
        ws_any |= over.any(axis=2)
        chan_expo += int(over.sum())
    # 去重站点小时行（任意通道）
    exposed_any_sh = exposed_ch.any(-1)
    dedup_sh = int(exposed_any_sh.sum())
    station_affected = int(exposed_any_sh.any(1).sum())
    return dict(
        n_snapshots=S,
        dedup_station_hours=dedup_sh,
        dedup_station_hours_den=int(N * S),
        stations_affected=station_affected,
        windows_affected=int(win_any.sum()),
        windows_affected_den=S,
        window_station_pairs=int(ws_any.sum()),
        window_station_pairs_den=int(N * S),
        channel_exposures=chan_expo,
        channel_exposures_den=int(N * S * 6),
        exposed_any_sh=exposed_any_sh,
        win_any=win_any,
        ws_any=ws_any,
    )


def b1_audit(assets, hub, cache_dir, res_dir, log=print):
    loaded = load_b1(assets, hub, cache_dir, res_dir, log)
    td, valid6 = loaded["td"], loaded["valid6"]
    rows = count_rows(td, valid6, assets)
    meta = np.load(os.path.join(assets["na100_cache"], "meta.npz"), allow_pickle=True)
    hsets = {"train": meta["h_tr"], "val": meta["h_va"], "test": meta["h_te"]}

    wrows = []
    exposed = {}
    for scope, hs in hsets.items():
        wc = window_counts(hs, td, valid6)
        exposed[scope] = wc
        wrows.append(dict(scope=scope, **{k: v for k, v in wc.items()
                                          if not isinstance(v, np.ndarray)}))
    # 全体 = 三个分期合并（年份互不重叠，去重站点小时可相加）
    tot = dict(scope="all_windows", n_snapshots=sum(w["n_snapshots"] for w in exposed.values()))
    for key in ("dedup_station_hours", "dedup_station_hours_den", "stations_affected",
                "windows_affected", "windows_affected_den", "window_station_pairs",
                "window_station_pairs_den", "channel_exposures", "channel_exposures_den"):
        if key == "stations_affected":
            tot[key] = int(np.logical_or.reduce([exposed[s]["exposed_any_sh"].any(1)
                                                 for s in exposed]).sum())
        else:
            tot[key] = int(sum(exposed[s][key] for s in exposed))
    wrows.append(tot)
    wdf = pd.DataFrame(wrows)

    audit = rows.merge(wdf, on="scope", how="outer")
    audit.to_csv(os.path.join(res_dir, "timestamp_audit.csv"),
                 index=False, encoding="utf-8-sig")

    # TIME_DIFF 分布
    dist = []
    fin = np.isfinite(td) & (td < SENTINEL)
    for scope, (lo, hi) in _split_ranges(assets).items():
        v = td[:, lo:hi][fin[:, lo:hi]]
        v = v[np.abs(v) <= 60]
        if len(v) == 0:
            continue
        q = np.percentile(v, [0, 0.1, 1, 5, 25, 50, 75, 95, 99, 99.9, 100])
        dist.append(dict(scope=scope, n=int(len(v)), min=q[0], p01=q[1], p1=q[2], p5=q[3],
                         p25=q[4], p50=q[5], p75=q[6], p95=q[7], p99=q[8], p999=q[9], max=q[10]))
    pd.DataFrame(dist).to_csv(os.path.join(res_dir, "timestamp_time_diff_distribution.csv"),
                              index=False, encoding="utf-8-sig")

    log(f"[B1] 锚点 pos_allvalid5(all)={int(rows[rows.scope=='all'].rows_pos_allvalid5.iloc[0])} "
        f"/ {int(rows[rows.scope=='all'].total_station_hours.iloc[0])}")
    for s in ("train", "val", "test"):
        r = wdf[wdf.scope == s].iloc[0]
        log(f"[B1] {s}: windows {int(r.windows_affected)}/{int(r.windows_affected_den)} "
            f"({100*r.windows_affected/max(int(r.windows_affected_den),1):.3f}%), "
            f"pairs {int(r.window_station_pairs)}/{int(r.window_station_pairs_den)}, "
            f"channel_exposures {int(r.channel_exposures)}/{int(r.channel_exposures_den)}")

    ev = build_isd_evidence(assets, cache_dir, res_dir, log)
    loaded.update(audit=audit, windows=wdf, dist=pd.DataFrame(dist), exposed=exposed, isd=ev)
    return loaded


# ---------------------------------------------------------------- B1 ISD 取证
def _pf(x):
    if not isinstance(x, str):
        return np.nan
    try:
        return float(x.split(",")[0])
    except Exception:
        return np.nan


def _parse_isd(path):
    df = pd.read_csv(path, usecols=["DATE", "TMP", "DEW", "SLP", "WND"])
    out = pd.DataFrame({"DATE": pd.to_datetime(df["DATE"])})
    out["TMP"] = [_pf(v) / 10.0 for v in df["TMP"]]
    out["DEW"] = [_pf(v) / 10.0 for v in df["DEW"]]
    out["SLP"] = [_pf(v) / 10.0 for v in df["SLP"]]
    wd, ws = [], []
    for v in df["WND"]:
        if isinstance(v, str) and len(v.split(",")) >= 4:
            p = v.split(",")
            try:
                wd.append(float(p[0]))
                ws.append(float(p[3]) / 10.0)
            except Exception:
                wd.append(np.nan)
                ws.append(np.nan)
        else:
            wd.append(np.nan)
            ws.append(np.nan)
    out["WDIR"] = wd
    out["WSPD"] = ws
    return out.dropna(subset=["DATE"]).sort_values("DATE").reset_index(drop=True)


def _match_delta(isd, nominal, var, value, tol=0.051):
    if not np.isfinite(value):
        return None
    m = isd[np.abs(isd[var] - value) < tol]
    if len(m) == 0:
        return None
    d = (m.DATE - nominal).dt.total_seconds() / 60.0
    j = int(np.argmin(np.abs(d.values)))
    return float(d.values[j])


def build_isd_evidence(assets, cache_dir, res_dir, log=print):
    """用缓存的 NOAA ISD 原始报文复核 TIME_DIFF 单位与符号。"""
    isd_dir = os.path.join(cache_dir, "isd")
    if not os.path.isdir(isd_dir):
        # quick 运行复用本批次公共 ISD 取证缓存（不写入旧目录）
        isd_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache", "isd")
    w5k = assets.get("w5k")
    if not os.path.isdir(isd_dir) or not w5k:
        log("[B1][ISD] 无缓存 ISD 报文，符号证据记 BLOCKED")
        return dict(status="BLOCKED", rows=[])
    files = sorted(f for f in os.listdir(isd_dir) if f.endswith(".csv"))
    rows, sha = [], {}
    for fn in files:
        m = re.match(r"(\d+)_(\d{4})\.csv$", fn)
        if not m:
            continue
        sid, yr = m.group(1), int(m.group(2))
        ip = os.path.join(isd_dir, fn)
        cp = os.path.join(w5k, "global_weather_stations", sid + ".csv")
        if not os.path.exists(cp):
            continue
        sha[fn] = _sha256(ip)
        isd = _parse_isd(ip)
        cs = pd.read_csv(cp, usecols=["DATE", "TMP", "DEW", "WND_ANGLE", "WND_RATE", "SLP",
                                      "MASK", "TIME_DIFF"])
        cs["DT"] = pd.to_datetime(cs["DATE"], errors="coerce")
        cs = cs[cs.DT.dt.year == yr]
        for kind, sel in (("neg", cs[cs.TIME_DIFF < 0]),
                          ("zero", cs[cs.TIME_DIFF == 0]),
                          ("pos", cs[(cs.TIME_DIFF > 0) & (cs.TIME_DIFF < SENTINEL)])):
            # 优先全要素有效样例，保证与 ISD 数值可逐要素匹配
            allv = sel[~sel["MASK"].astype(str).str.contains("0")]
            pool = pd.concat([allv.head(4), sel.head(4)]).drop_duplicates(subset=["DATE"])
            for _, r in pool.head(6).iterrows():
                nom = r["DT"]
                mm = str(r["MASK"])
                rec = dict(sid=sid, year=yr, kind=kind, nominal=str(nom),
                           TIME_DIFF=float(r["TIME_DIFF"]))
                for var, col in (("TMP", "TMP"), ("DEW", "DEW"), ("SLP", "SLP")):
                    rec[f"delta_{var}"] = _match_delta(isd, nom, var, float(r[col]))
                # 风场：角度+速度联合匹配
                wm = isd[(np.abs(isd.WDIR - float(r["WND_ANGLE"])) < 0.51)
                         & (np.abs(isd.WSPD - float(r["WND_RATE"])) < 0.051)]
                if len(wm):
                    d = (wm.DATE - nom).dt.total_seconds() / 60.0
                    rec["delta_WND"] = float(d.values[int(np.argmin(np.abs(d.values)))])
                else:
                    rec["delta_WND"] = None
                rec["all5_valid"] = ("0" not in mm)
                ds = [rec.get(f"delta_{v}") for v in ("TMP", "DEW", "SLP", "WND")]
                ds = [x for x in ds if x is not None]
                rec["n_matched"] = len(ds)
                rec["any_post"] = any(x > 0.01 for x in ds) if ds else None
                rec["all_equal_field"] = (len(ds) == 4 and all(abs(x - rec["TIME_DIFF"]) < 0.05
                                                               for x in ds))
                rec["all_equal_matched"] = (len(ds) > 0 and
                                            all(abs(x - rec["TIME_DIFF"]) < 0.05 for x in ds))
                rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(res_dir, "timestamp_isd_match.csv"),
              index=False, encoding="utf-8-sig")
    neg_ok = int(((df.kind == "neg") & df.all_equal_matched).sum()) if len(df) else 0
    zero_ok = int(((df.kind == "zero") & df.all_equal_matched).sum()) if len(df) else 0
    pos_rows = df[df.kind == "pos"] if len(df) else pd.DataFrame()
    pos_matched = pos_rows[pd.to_numeric(pos_rows.n_matched, errors="coerce").fillna(0) > 0] \
        if len(pos_rows) else pos_rows
    pos_post = int((pos_matched.any_post == True).sum()) if len(pos_matched) else 0
    pos_n = int(len(pos_matched))
    neg_n = int((df.kind == "neg").sum()) if len(df) else 0
    zero_n = int((df.kind == "zero").sum()) if len(df) else 0
    status = ("PASS" if (neg_n > 0 and neg_ok == neg_n and zero_n > 0 and zero_ok == zero_n
                         and pos_n > 0 and pos_post == pos_n) else "PARTIAL")
    ev = dict(status=status, n_rows=len(df), neg_all_equal=neg_ok, zero_all_equal=zero_ok,
              neg_rows=neg_n, zero_rows=zero_n, pos_rows=pos_n,
              pos_with_post_hour_value=pos_post, isd_sha256=sha,
              source_url="https://noaa-global-hourly-pds.s3.amazonaws.com/<year>/<station_id>.csv",
              note=(f"{neg_ok}/{neg_n} 个负偏移与 {zero_ok}/{zero_n} 个零偏移样例逐要素等于"
                    f"名义时刻+TIME_DIFF；{pos_post}/{pos_n} 个正偏移样例至少有一个要素来自"
                    "名义整点之后，其余正偏移样例使用整点或整点前观测。少数负偏移样例的 "
                    "TIME_DIFF 也与逐要素来源偏移不一致，故 TIME_DIFF 只能作为行级辅助筛查，"
                    "不能视为逐要素精确观测时刻。"))
    log(f"[B1][ISD] {status}: neg_ok={neg_ok} zero_ok={zero_ok} pos={pos_post}/{pos_n}")
    return ev


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- B2 截断重建
def _tenc(hist, B, N):
    hod = (hist % 24).float() / 24
    doy = (hist % 8760).float() / 8760
    t = torch.stack([torch.sin(2 * torch.pi * hod), torch.cos(2 * torch.pi * hod),
                     torch.sin(2 * torch.pi * doy), torch.cos(2 * torch.pi * doy)], -1)
    return t[:, None].expand(B, N, 48, 4)


def build_batch(hub, hs, td_np, stress=None, dur=12, poison=False):
    """原输入（poison=False, stress=None）或时间截断输入。

    td_np: [N,T] float32 分钟；NaN/999999 视为观测时刻 UNKNOWN，不触发截断。
    """
    hs_t = torch.as_tensor(np.asarray(hs), device=DEV, dtype=torch.long)
    hist = hs_t[:, None] + torch.arange(-47, 1, device=DEV)[None, :]
    fut = hs_t[:, None] + torch.arange(1, 25, device=DEV)[None, :]
    B = len(hs_t)
    N = hub.N
    o_win = hub.obs[:, hist, :].permute(1, 0, 2, 3)                  # [B,N,48,6]
    m_win = hub.mask[:, hist, :].permute(1, 0, 2, 3) > 0.5
    td = torch.tensor(td_np, device=DEV, dtype=torch.float32)[:, hist].permute(1, 0, 2)  # [B,N,48]
    known = torch.isfinite(td) & (td < SENTINEL)
    later = hist[:, None, :] + torch.nan_to_num(td, nan=0.0, posinf=0.0) / 60.0 \
        > hs_t[:, None, None]
    overflow = known & (td > 0) & later                              # [B,N,48]
    use = m_win & (~overflow[..., None])                             # [B,N,48,6]
    # 从 h-48 的原因果值出发，在窗内按新掩码前向填充
    init = hub.obs_causal[:, hs_t - 48, :].permute(1, 0, 2)          # [B,N,6]
    outs = []
    cur = init
    src_vals = o_win
    if poison:
        sent = torch.full_like(o_win, 1e6)
        src_vals = torch.where(use, o_win, sent)
    for k in range(48):
        cur = torch.where(use[:, :, k, :], src_vals[:, :, k, :], cur)
        outs.append(cur)
    phys = torch.stack(outs, 2)                                      # [B,N,48,6]
    phys_n = torch.clamp((phys - hub.mean[:, None, :]) / hub.std[:, None, :], -10.0, 10.0)
    mask_f = use.float()
    x = torch.cat([phys_n, mask_f, _tenc(hist, B, N)], -1)
    rel = mask_f[:, :, -12:, :].mean(dim=(2, 3))
    if stress is not None and dur > 0:
        idx = torch.as_tensor(np.asarray(stress), device=DEV, dtype=torch.long)
        x[:, idx, -dur:, :6] = phys_n[:, idx, -(dur + 1):-dur, :]
        x[:, idx, -dur:, 6:12] = 0.0
        rel = x[:, :, :, 6:12][:, :, -12:, :].mean(dim=(2, 3))
    y = hub.obs_n[:, fut, :].permute(1, 0, 2, 3)
    ym = hub.mask[:, fut, :].permute(1, 0, 2, 3)
    yp = hub.obs[:, fut, :].permute(1, 0, 2, 3)
    ea = hub.est[None].expand(B, -1, -1)
    return dict(x=x, y=y, ym=ym, yp=yp, ea=ea, rel=rel,
                overflow=overflow, used=use, hist=hist)


@torch.no_grad()
def infer_batch(hub, model, hs, td_np, stress=None, poison=False, bs=128):
    num = {v: [] for v in PA.V3}
    den = {v: [] for v in PA.V3}
    rels = []
    amp = torch.cuda.is_available()
    model.eval()
    for i in range(0, len(hs), bs):
        b = build_batch(hub, hs[i:i + bs], td_np, stress=stress, poison=poison)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            raw = model(b["x"], b["ea"], hub, b["rel"])
        q = core.quantile_phys(core.construct_q(raw.float()), hub)
        qs = {"TMP": q[..., 0, :], "WSPD": q[..., 4, :], "SLP": q[..., 5, :]}
        yp = b["yp"]
        true = {"TMP": yp[..., 0], "WSPD": yp[..., 4], "SLP": yp[..., 5]}
        ymv = {"TMP": b["ym"][..., 0] > 0.5, "WSPD": b["ym"][..., 4] > 0.5,
               "SLP": b["ym"][..., 5] > 0.5}
        for v in PA.V3:
            c = core.trap_crps(qs[v], true[v])
            m = ymv[v].float()
            num[v].append((c * m).sum(-1).float().cpu().numpy())
            den[v].append(m.sum(-1).float().cpu().numpy())
        rels.append(b["rel"].float().cpu().numpy())
    return dict(num={v: np.concatenate(num[v]) for v in PA.V3},
                den={v: np.concatenate(den[v]) for v in PA.V3}, rel=np.concatenate(rels))


def affected_snapshots(hub, hs, td_np):
    """返回 [S] bool（该起报窗口是否有任何 t_obs>t0 且有效的输入）与 [S,N] 站级掩码。"""
    hs_t = torch.as_tensor(np.asarray(hs), device=DEV, dtype=torch.long)
    hist = hs_t[:, None] + torch.arange(-47, 1, device=DEV)[None, :]
    td = torch.tensor(td_np, device=DEV, dtype=torch.float32)[:, hist].permute(1, 0, 2)
    known = torch.isfinite(td) & (td < SENTINEL)
    later = hist[:, None, :] + torch.nan_to_num(td, nan=0.0, posinf=0.0) / 60.0 \
        > hs_t[:, None, None]
    over = known & (td > 0) & later
    m_win = hub.mask[:, hist, :].permute(1, 0, 2, 3) > 0.5
    expo = (over[..., None] & m_win).any(2).any(-1)                  # [S,N]
    return expo.any(1).cpu().numpy(), expo.cpu().numpy()


def _agg(num, den, sel=None):
    n = num if sel is None else num * sel
    d = den if sel is None else den * sel
    return float(n.sum() / max(float(d.sum()), 1e-9)), float(d.sum())


def run_sensitivity(hub, assets, cache_dir, res_dir, quick=False, log=print):
    t0 = time.time()
    z = np.load(os.path.join(cache_dir, "b1_td_valid.npz"))
    td = z["td"]
    hs = hub.h_te[:12] if quick else hub.h_te
    seeds = PA.SEEDS[:1] if quick else PA.SEEDS
    masks = PA.build_masks(hub)
    stress = masks[0]["outage_ids"]

    aff_snap, aff_expo = affected_snapshots(hub, hs, td)
    n_aff = int(aff_snap.sum())
    log(f"[B2] affected snapshots {n_aff}/{len(hs)} "
        f"({100*n_aff/max(len(hs),1):.3f}%), station-pairs={int(aff_expo.sum())}")
    status = dict(b2_status="PASS" if n_aff > 0 else "NOT_APPLICABLE",
                  n_test_snapshots=len(hs), n_affected_snapshots=n_aff,
                  affected_pct=100.0 * n_aff / max(len(hs), 1),
                  n_affected_station_pairs=int(aff_expo.sum()),
                  note=("截断仅移除 t_obs>t0 且原掩码有效的输入，并用截至 t0 的最近有效值 LOCF；"
                        "NaN/999999 观测时刻记为 UNKNOWN，不触发截断。"))
    if n_aff == 0:
        json.dump(status, open(os.path.join(res_dir, "timestamp_sensitivity_status.json"),
                               "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        return status, pd.DataFrame()

    rows = []
    for name in PA.VARIANTS:
        for s in seeds:
            m = PA.load_variant(name, s, hub, assets)
            # 对照组严格复用原口径入口（core.DataHub.batch 等价）
            o_clean = PA.infer_outage(hub, m, hs, None)
            o_stress = PA.infer_outage(hub, m, hs, stress)
            t_clean = _infer_trunc(hub, m, hs, td, None)
            t_stress = _infer_trunc(hub, m, hs, td, stress)
            for cond, o, tt in (("Clean", o_clean, t_clean), ("Random30", o_stress, t_stress)):
                for v in PA.V3:
                    for scope, sel in (("all", None),
                                       ("affected_windows", aff_snap[:, None].astype(np.float32)),
                                       ("affected_station_pairs", aff_expo.astype(np.float32))):
                        co, no = _agg(o["num"][v], o["den"][v], sel)
                        ct, nt = _agg(tt["num"][v], tt["den"][v], sel)
                        rows.append(dict(condition=cond, model=name, model_key=PA.VKEY[name],
                                         seed=int(s), scope=scope, variable=v,
                                         CRPS_original=co, CRPS_truncated=ct, diff=ct - co,
                                         diff_pct=(ct - co) / max(co, 1e-9) * 100.0,
                                         n_labels_original=no, n_labels_truncated=nt))
            del m
            torch.cuda.empty_cache()
            log(f"  [B2] {name}@{s} done ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(res_dir, "timestamp_sensitivity.csv"), index=False, encoding="utf-8-sig")
    # 种子均值汇总
    summ = (df.groupby(["condition", "model", "scope", "variable"])
            .agg(CRPS_original=("CRPS_original", "mean"),
                 CRPS_truncated=("CRPS_truncated", "mean"),
                 diff=("diff", "mean"), diff_pct=("diff_pct", "mean"),
                 n_seeds=("seed", "nunique")).reset_index())
    summ.to_csv(os.path.join(res_dir, "timestamp_sensitivity_summary.csv"),
                index=False, encoding="utf-8-sig")
    status.update(b2_status="PASS", n_rows=len(df))
    json.dump(status, open(os.path.join(res_dir, "timestamp_sensitivity_status.json"),
                           "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    log(f"[B2] done rows={len(df)} ({time.time()-t0:.1f}s)")
    return status, df


def _infer_trunc(hub, model, hs, td, stress):
    """截断输入推理入口（单独函数便于阅读）。"""
    num = {v: [] for v in PA.V3}
    den = {v: [] for v in PA.V3}
    rels = []
    amp = torch.cuda.is_available()
    model.eval()
    with torch.no_grad():
        for i in range(0, len(hs), 128):
            b = build_batch(hub, hs[i:i + 128], td, stress=stress)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                raw = model(b["x"], b["ea"], hub, b["rel"])
            q = core.quantile_phys(core.construct_q(raw.float()), hub)
            qs = {"TMP": q[..., 0, :], "WSPD": q[..., 4, :], "SLP": q[..., 5, :]}
            yp = b["yp"]
            true = {"TMP": yp[..., 0], "WSPD": yp[..., 4], "SLP": yp[..., 5]}
            ymv = {"TMP": b["ym"][..., 0] > 0.5, "WSPD": b["ym"][..., 4] > 0.5,
                   "SLP": b["ym"][..., 5] > 0.5}
            for v in PA.V3:
                c = core.trap_crps(qs[v], true[v])
                mm = ymv[v].float()
                num[v].append((c * mm).sum(-1).float().cpu().numpy())
                den[v].append(mm.sum(-1).float().cpu().numpy())
            rels.append(b["rel"].float().cpu().numpy())
    return dict(num={v: np.concatenate(num[v]) for v in PA.V3},
                den={v: np.concatenate(den[v]) for v in PA.V3}, rel=np.concatenate(rels))
