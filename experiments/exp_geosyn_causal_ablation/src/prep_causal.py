# -*- coding: utf-8 -*-
"""GeoSynSTG 因果防泄漏输入重建 + 观测来源审计 (prep_causal.py)

- 自动发现工作区内 obs.shape[0]==100 的北美缓存目录；
- 自动发现 WEATHER-5K 原始 CSV 目录（可选，找不到不中断）；
- 严格只用 is_train & (mask>0.5) 重算 mean/std/thr（fallback 也只用训练期）；
- 严格因果 LOCF 重建 obs_causal（绝不读取 mask<=0.5 位置的 obs 数值）。
"""
import os, sys, json, math, zipfile
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WS = os.path.dirname(ROOT)
CACHE = os.path.join(ROOT, "cache")
RES = os.path.join(ROOT, "results")
os.makedirs(CACHE, exist_ok=True)
os.makedirs(RES, exist_ok=True)

H0 = pd.Timestamp("2014-01-01 00:00:00")
CH = ["TMP", "DEW", "u", "v", "WSPD", "SLP"]
QS = [1, 5, 10, 90, 95, 99]


# ------------------------------------------------------------------ 工具
def npy_shape(npz_path, key):
    """不加载数组本体，只读 .npy header 取 shape。"""
    try:
        with zipfile.ZipFile(npz_path) as z:
            with z.open(key + ".npy") as f:
                version = np.lib.format.read_magic(f)
                if version == (1, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
                elif version == (2, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
                else:
                    shape, fortran, dtype = np.lib.format._read_array_header(f, version)
        return tuple(shape)
    except Exception:
        return None


def find_cache(ws):
    """递归查找含 data/meta/stats.npz 且 obs.shape[0]==100 的缓存目录。"""
    cands = []
    for dp, dns, fns in os.walk(ws):
        if os.path.basename(dp) == "exp_geosyn_causal_ablation":
            dns[:] = []
            continue
        if not all(os.path.exists(os.path.join(dp, f)) for f in ("data.npz", "meta.npz", "stats.npz")):
            continue
        shp = npy_shape(os.path.join(dp, "data.npz"), "obs")
        if shp is not None and len(shp) == 3 and shp[0] == 100 and shp[2] == 6:
            cands.append((dp, shp))
    if not cands:
        raise FileNotFoundError("未找到 obs.shape[0]==100 的北美 100 站缓存目录")
    cands.sort(key=lambda x: (x[1][1] != 87648, -x[1][1]))
    print(f"[discover] cache = {cands[0][0]}  obs{cands[0][1]}")
    return cands[0][0]


def find_weather5k(ws):
    """递归查找含 meta_info.json + global_weather_stations 的 WEATHER-5K 目录。"""
    env = os.environ.get("GEOSYN_WEATHER5K_DIR", "")
    if env and os.path.isfile(os.path.join(env, "meta_info.json")):
        print(f"[discover] WEATHER-5K = {env} (GEOSYN_WEATHER5K_DIR)")
        return os.path.abspath(env)
    for dp, dns, fns in os.walk(ws):
        dns[:] = [d for d in dns if d not in (".git", "__pycache__", "exp_geosyn_causal_ablation")]
        if "meta_info.json" in fns and os.path.isdir(os.path.join(dp, "global_weather_stations")):
            n = len([f for f in os.listdir(os.path.join(dp, "global_weather_stations")) if f.endswith(".csv")])
            if n > 100:
                print(f"[discover] WEATHER-5K = {dp}  csv={n}")
                return dp
    print("[discover] 未找到 WEATHER-5K CSV，审计仅基于缓存 mask（不中断）")
    return None


def parse_mask(s):
    import re
    return np.array(re.findall(r"[01]", str(s)), dtype=np.int8)


def wetbulb_np(Ta, Td):
    es_T = np.exp(17.625 * Ta / (243.04 + Ta))
    es_Td = np.exp(17.625 * Td / (243.04 + Td))
    RH = np.clip(100.0 * es_Td / es_T, 1.0, 100.0)
    return (Ta * np.arctan(0.151977 * np.sqrt(RH + 8.313659)) + np.arctan(Ta + RH)
            - np.arctan(RH - 1.676331) + 0.00391838 * RH ** 1.5 * np.arctan(0.023101 * RH) - 4.686035)


# ------------------------------------------------------------------ 因果 LOCF
def causal_locf(obs, mask, mean):
    """严格因果前向填充。绝不读取 mask<=0.5 位置的 obs 数值。

    对每站每通道按 t=0..T-1 扫描：mask>0.5 时取 obs 并更新 last_valid，
    否则强制写入 last_valid（从未实测则写训练期均值 mean[i,k]）。
    """
    N, T, K = obs.shape
    out = np.empty_like(obs, dtype=np.float32)
    ar = np.arange(T, dtype=np.int64)
    for i in range(N):
        for k in range(K):
            valid = mask[i, :, k] > 0.5
            idx = np.where(valid, ar, -1)
            last = np.maximum.accumulate(idx)          # 最后一个实测位置（无则 -1）
            src = np.clip(last, 0, None)
            vals = np.where(last >= 0, obs[i, src, k], mean[i, k])
            out[i, :, k] = vals.astype(np.float32)
    return out


# ------------------------------------------------------------------ 严格统计量
def compute_stats(obs, mask, is_tr, N, T):
    """mean/std/thr 严格仅由 is_train & (mask>0.5) 导出；fallback 仅用训练期。"""
    mean = np.zeros((N, 6), np.float32)
    std = np.ones((N, 6), np.float32)
    for i in range(N):
        for k in range(6):
            v = obs[i, is_tr & (mask[i, :, k] > 0.5), k]
            v = v[np.isfinite(v)]
            if len(v) < 50:                            # fallback: 仅训练期原始值
                v = obs[i, is_tr, k]
                v = v[np.isfinite(v)]
            mean[i, k] = float(np.mean(v))
            s = float(np.std(v))
            std[i, k] = s if (np.isfinite(s) and s >= 1e-3) else 1.0

    thr = {k: np.zeros((N, 6), np.float32) for k in ["tmp", "dew", "wspd", "wb", "slp"]}

    def qs_of(v, fb):
        v = v[np.isfinite(v)]
        if len(v) < 200:
            v = fb[np.isfinite(fb)]
        return np.percentile(v, QS).astype(np.float32)

    for i in range(N):
        tr_all = obs[i, is_tr, :]
        thr["tmp"][i] = qs_of(obs[i, is_tr & (mask[i, :, 0] > 0.5), 0], tr_all[:, 0])
        thr["dew"][i] = qs_of(obs[i, is_tr & (mask[i, :, 1] > 0.5), 1], tr_all[:, 1])
        thr["wspd"][i] = qs_of(obs[i, is_tr & (mask[i, :, 4] > 0.5), 4], tr_all[:, 4])
        thr["slp"][i] = qs_of(obs[i, is_tr & (mask[i, :, 5] > 0.5), 5], tr_all[:, 5])
        wb = wetbulb_np(obs[i, :, 0], obs[i, :, 1])
        both = is_tr & (mask[i, :, 0] > 0.5) & (mask[i, :, 1] > 0.5)
        thr["wb"][i] = qs_of(wb[both], wetbulb_np(tr_all[:, 0], tr_all[:, 1]))
    return mean, std, thr


# ------------------------------------------------------------------ 审计
def gap_lengths(missing, lo, hi):
    z = missing[:, lo:hi].astype(np.int8)
    outs = []
    for i in range(z.shape[0]):
        b = z[i]
        if not b.any():
            continue
        d = np.diff(np.concatenate(([0], b, [0])))
        s = np.flatnonzero(d == 1)
        e = np.flatnonzero(d == -1)
        outs.append((e - s).astype(np.int64))
    return np.concatenate(outs) if outs else np.array([], np.int64)


def audit(obs, mask, meta, hub_extra, splits, thr, w5k_dir):
    """按 split × variable 输出实测率/站点分位/缺口/窗口缺测/极端样本数。"""
    N, T, _ = obs.shape
    rows = []
    varmap = [("TMP", [0]), ("DEW", [1]), ("u/v", [2, 3]), ("WSPD", [4]), ("SLP", [5])]
    for vname, chs in varmap:
        for sname, (lo, hi) in splits.items():
            mk = np.stack([mask[:, lo:hi, c] > 0.5 for c in chs], 0).all(0)  # [N,L]
            hourly = float(mk.mean())
            st = mk.mean(1)
            gaps = gap_lengths(~mk, 0, hi - lo)
            rec = dict(variable=vname, split=sname, hourly_obs_rate=round(hourly, 6),
                       st_min=round(float(st.min()), 6), st_p10=round(float(np.percentile(st, 10)), 6),
                       st_median=round(float(np.median(st)), 6), st_mean=round(float(st.mean()), 6),
                       st_max=round(float(st.max()), 6),
                       gap_mean=round(float(gaps.mean()), 3) if len(gaps) else 0.0,
                       gap_p95=round(float(np.percentile(gaps, 95)), 3) if len(gaps) else 0.0,
                       gap_max=int(gaps.max()) if len(gaps) else 0)
            rows.append(rec)
    # WB 双有效
    mk = (mask[:, :, 0] > 0.5) & (mask[:, :, 1] > 0.5)
    for sname, (lo, hi) in splits.items():
        m2 = mk[:, lo:hi]; st = m2.mean(1); gaps = gap_lengths(~m2, 0, hi - lo)
        rows.append(dict(variable="WB", split=sname, hourly_obs_rate=round(float(m2.mean()), 6),
                         st_min=round(float(st.min()), 6), st_p10=round(float(np.percentile(st, 10)), 6),
                         st_median=round(float(np.median(st)), 6), st_mean=round(float(st.mean()), 6),
                         st_max=round(float(st.max()), 6),
                         gap_mean=round(float(gaps.mean()), 3) if len(gaps) else 0.0,
                         gap_p95=round(float(np.percentile(gaps, 95)), 3) if len(gaps) else 0.0,
                         gap_max=int(gaps.max()) if len(gaps) else 0))

    # ---- 测试集窗口级 ----
    h_te = meta["h_te"]
    lo, hi = splits["test"]
    win_res = {}
    for k, vname in [(0, "TMP"), (1, "DEW"), (4, "WSPD"), (5, "SLP")]:
        miss = (mask[:, :, k] <= 0.5).astype(np.int32)
        c = np.concatenate([np.zeros((N, 1), np.int32), np.cumsum(miss, axis=1)], axis=1)
        cnt = c[:, h_te + 1] - c[:, h_te - 47]          # [N,S]
        win_res[vname] = (float((cnt > 0).mean()), float((mask[:, h_te, k] <= 0.5).mean()))
    miss = ((mask[:, :, 0] <= 0.5) | (mask[:, :, 1] <= 0.5)).astype(np.int32)
    c = np.concatenate([np.zeros((N, 1), np.int32), np.cumsum(miss, axis=1)], axis=1)
    cnt = c[:, h_te + 1] - c[:, h_te - 47]
    win_res["WB"] = (float((cnt > 0).mean()), float(((mask[:, h_te, 0] <= 0.5) | (mask[:, h_te, 1] <= 0.5)).mean()))

    # ---- 测试集极端事件样本数（仅 MASK==1 真值）----
    idx = np.stack([np.arange(h + 1, h + 25) for h in h_te])          # [S,24]
    vals = obs[:, idx, :]                                             # [N,S,24,6]
    msk = mask[:, idx, :]
    wb = wetbulb_np(vals[..., 0], vals[..., 1])
    ext = {}
    ext["TMP"] = int(((vals[..., 0] > thr["tmp"][:, 4][:, None, None]) & (msk[..., 0] > 0.5)).sum())
    ext["WSPD"] = int(((vals[..., 4] > thr["wspd"][:, 4][:, None, None]) & (msk[..., 4] > 0.5)).sum())
    ext["SLP"] = int(((vals[..., 5] < thr["slp"][:, 1][:, None, None]) & (msk[..., 5] > 0.5)).sum())
    ext["WB"] = int(((wb > thr["wb"][:, 4][:, None, None]) & (msk[..., 0] > 0.5) & (msk[..., 1] > 0.5)).sum())

    for r in rows:
        if r["split"] == "test" and r["variable"] in win_res:
            w, hm = win_res[r["variable"]]
            r["test_win_any_missing"] = round(w, 6)
            r["test_h_missing"] = round(hm, 6)
            r["test_extreme_count"] = ext.get(r["variable"], np.nan)

    # ---- TIME_DIFF 抽检 ----
    td_rows = []
    if w5k_dir is not None:
        sta = os.path.join(w5k_dir, "global_weather_stations")
        nneg = n0 = npos = n2 = ntot = 0
        npos_mask1 = 0
        for sid in meta["sid"]:
            p = os.path.join(sta, str(sid) + ".csv")
            if not os.path.exists(p):
                continue
            df = pd.read_csv(p, usecols=["TIME_DIFF", "MASK"])
            v = pd.to_numeric(df["TIME_DIFF"], errors="coerce").dropna().values
            allone = np.array([("0" not in str(x)) for x in df["MASK"].values])
            ntot += len(v)
            nneg += int((v < 0).sum())
            n0 += int((v == 0).sum())
            npos += int(((v > 0) & (v < 999999)).sum())
            n2 += int((v >= 999999).sum())
            npos_mask1 += int(((v > 0) & (v < 999999) & allone).sum())
        td_rows.append(dict(
            variable="TIME_DIFF", split="all(2014-2023)", timediff_total=int(ntot),
            timediff_neg=int(nneg), timediff_eq0=int(n0),
            timediff_pos_near=int(npos), timediff_interp=int(n2),
            timediff_neg_ratio=round(nneg / max(ntot, 1), 6),
            timediff_eq0_ratio=round(n0 / max(ntot, 1), 6),
            timediff_pos_near_ratio=round(npos / max(ntot, 1), 6),
            timediff_interp_ratio=round(n2 / max(ntot, 1), 6),
            timediff_pos_mask1=int(npos_mask1)))
        print(f"[audit] TIME_DIFF total={ntot} neg={nneg} eq0={n0} pos_near={npos} "
              f"interp={n2} pos_at_mask1={npos_mask1}")
    return rows, td_rows


# ------------------------------------------------------------------ main
def main():
    cdir = find_cache(WS)
    w5k = find_weather5k(WS)
    d = np.load(os.path.join(cdir, "data.npz"))
    m = np.load(os.path.join(cdir, "meta.npz"), allow_pickle=True)
    obs = np.asarray(d["obs"], np.float32)
    mask = np.asarray(d["mask"], np.float32)
    N, T, _ = obs.shape
    is_tr = np.asarray(m["is_train"], bool)
    print(f"[load] N={N} T={T} is_train={int(is_tr.sum())}")

    def hidx(ts):
        return int((pd.Timestamp(ts) - H0).total_seconds() // 3600)

    tr_end = int(np.flatnonzero(is_tr)[-1] + 1)          # 2020-12-31 23:00 之后
    va_end = min(T, hidx("2022-01-01"))
    splits = {"train": (0, tr_end), "val": (tr_end, va_end), "test": (va_end, T)}

    mean, std, thr = compute_stats(obs, mask, is_tr, N, T)
    print("[stats] recomputed strictly on is_train & mask>0.5")

    rows, td_rows = audit(obs, mask, m, None, splits, thr, w5k)
    df = pd.DataFrame(rows)
    if td_rows:
        df = pd.concat([df, pd.DataFrame(td_rows)], ignore_index=True)
    df.to_csv(os.path.join(RES, "provenance_audit.csv"), index=False, encoding="utf-8-sig")

    # ---- 因果 LOCF ----
    obs_causal = causal_locf(obs, mask, mean)
    # 自检：污染 +1e6 后输出必须完全一致
    obs_p = obs.copy()
    obs_p[mask <= 0.5] = 1e6
    obs_cp = causal_locf(obs_p, mask, mean)
    ok = bool(np.array_equal(obs_causal, obs_cp))
    print(f"[locf] poison-invariance = {ok}")
    assert ok, "causal LOCF reads masked values!"

    np.savez(os.path.join(CACHE, "data_causal.npz"), obs_causal=obs_causal.astype(np.float32))
    np.savez(os.path.join(CACHE, "stats_causal.npz"), mean=mean, std=std, **thr, qs=np.array(QS))
    info = dict(cache_src=cdir, weather5k=w5k, N=N, T=T, channel_order=CH,
                splits={k: [int(a), int(b)] for k, (a, b) in splits.items()},
                n_snap=dict(train=len(m["h_tr"]), val=len(m["h_va"]), test=len(m["h_te"])),
                locf="causal forward fill, never reads mask<=0.5 obs values")
    json.dump(info, open(os.path.join(CACHE, "causal_info.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print(df.to_string(max_rows=80))
    print("[done] cache + provenance_audit.csv written")


if __name__ == "__main__":
    main()
