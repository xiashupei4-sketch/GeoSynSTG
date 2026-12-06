# -*- coding: utf-8 -*-
"""批次2 数据准备：u/v 符号约定自动校验 + 全球站点普查 + 预注册三域选站建库。

防坑 1：MASK 用 Unique LUT 向量化映射（绝不逐行 regex）。
防坑 2：建库前与旧北美 100 站缓存比对 u/v 符号约定（断言 max|err| < 1e-3）。
防坑 3：预注册客观选站 + 10x12 空间格网分层确定性抽样（禁止 [:600] 截断）。
"""
import os, sys, json, re, time, math
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WS = os.path.dirname(ROOT)
CACHE = os.path.join(ROOT, "cache")
RES = os.path.join(ROOT, "results")
os.makedirs(CACHE, exist_ok=True)
os.makedirs(RES, exist_ok=True)

T = 87648
N_TRAIN = 61368                     # 2014-01-01 ~ 2020-12-31 23:00
EXPECT_ROW = 87648
QS = [1, 5, 10, 90, 95, 99]
CH_COLS = ["TMP", "DEW", "WND_ANGLE", "WND_RATE", "SLP"]


# ============================================================ 发现
def _npy_shape(npz_path, key):
    import zipfile
    try:
        with zipfile.ZipFile(npz_path) as z:
            with z.open(key + ".npy") as f:
                ver = np.lib.format.read_magic(f)
                if ver == (1, 0):
                    shape, _, _ = np.lib.format.read_array_header_1_0(f)
                elif ver == (2, 0):
                    shape, _, _ = np.lib.format.read_array_header_2_0(f)
                else:
                    shape, _, _ = np.lib.format._read_array_header(f, ver)
        return tuple(shape)
    except Exception:
        return None


def find_weather5k():
    env = os.environ.get("GEOSYN_WEATHER5K_DIR", "")
    if env and os.path.isfile(os.path.join(env, "meta_info.json")):
        return os.path.abspath(env)
    best = None
    for dp, dns, fns in os.walk(WS):
        dns[:] = [d for d in dns if d not in (".git", "__pycache__", "node_modules")]
        if "meta_info.json" not in fns:
            continue
        gw = os.path.join(dp, "global_weather_stations")
        if not os.path.isdir(gw):
            continue
        n = len([f for f in os.listdir(gw) if f.endswith(".csv")])
        if n > 1000:
            cand = (n, dp)
            if best is None or cand[0] > best[0]:
                best = cand
    if best is None:
        raise FileNotFoundError("未找到含 meta_info.json + global_weather_stations(>1000 csv) 的 WEATHER-5K 根目录")
    return best[1]


def find_raw_100_cache():
    cands = []
    for dp, dns, fns in os.walk(WS):
        dns[:] = [d for d in dns if d not in (".git", "__pycache__", "node_modules")]
        if "data.npz" not in fns or "meta.npz" not in fns:
            continue
        if _npy_shape(os.path.join(dp, "data.npz"), "obs") == (100, T, 6):
            cands.append(dp)
    if not cands:
        raise FileNotFoundError("未找到 obs.shape==(100,87648,6) 的旧北美 100 站缓存")
    cands.sort(key=lambda p: (("geosyn" not in p.lower()), -len(p)))
    return cands[0]


# ============================================================ MASK / u-v
def parse_mask_fast(mask_series: pd.Series) -> np.ndarray:
    """毫秒级向量化解析 MASK：最多 2^5=32 种唯一字符串构建 LUT。"""
    codes, uniques = pd.factorize(mask_series.astype(str), sort=False)
    lut = np.zeros((len(uniques), 5), dtype=np.float32)
    for idx, s in enumerate(uniques):
        bits = re.findall(r"[01]", s)
        if len(bits) == 5:
            lut[idx] = [float(b) for b in bits]
    return lut[codes]


def conv_uv(name, ang_rad, spd):
    if name == "met_neg_sin_cos":
        return -spd * np.sin(ang_rad), -spd * np.cos(ang_rad)
    if name == "pos_sin_cos":
        return spd * np.sin(ang_rad), spd * np.cos(ang_rad)
    if name == "pos_cos_sin":
        return spd * np.cos(ang_rad), spd * np.sin(ang_rad)
    if name == "neg_cos_sin":
        return -spd * np.cos(ang_rad), -spd * np.sin(ang_rad)
    raise ValueError(name)


def detect_uv_convention(raw_cache_dir, csv_dir):
    d = np.load(os.path.join(raw_cache_dir, "data.npz"))
    m = np.load(os.path.join(raw_cache_dir, "meta.npz"), allow_pickle=True)
    obs_ref, mask_ref, sids = d["obs"], d["mask"], [str(x) for x in m["sid"]]
    for i, sid in enumerate(sids):
        p = os.path.join(csv_dir, sid + ".csv")
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p, usecols=["WND_ANGLE", "WND_RATE"])
        ang = np.deg2rad(df["WND_ANGLE"].to_numpy(np.float32))
        spd = df["WND_RATE"].to_numpy(np.float32)
        ok = (mask_ref[i, :, 2] > 0.5) & (mask_ref[i, :, 3] > 0.5) & \
            np.isfinite(ang) & np.isfinite(spd) & np.isfinite(obs_ref[i, :, 2]) & \
            np.isfinite(obs_ref[i, :, 3])
        if ok.sum() < 100:
            continue
        best_name, best_err = None, 1e9
        for nm in ["met_neg_sin_cos", "pos_sin_cos", "pos_cos_sin", "neg_cos_sin"]:
            u, v = conv_uv(nm, ang, spd)
            err = max(float(np.abs(u[ok] - obs_ref[i, ok, 2]).max()),
                      float(np.abs(v[ok] - obs_ref[i, ok, 3]).max()))
            if err < best_err:
                best_name, best_err = nm, err
        assert best_err < 1e-3, f"u/v convention mismatch! best={best_name} err={best_err}"
        return best_name, best_err, sid
    raise RuntimeError("No overlapping station found for u/v verification")


# ============================================================ 选站
def stratified_select(df: pd.DataFrame, n_target: int, ny=10, nx=12, seed=0) -> pd.DataFrame:
    """按经纬度 10x12 空间格网按比例分层确定性抽样（完全可复现、空间覆盖均匀）。"""
    df = df.sort_values("sid").reset_index(drop=True)
    if len(df) <= n_target:
        return df
    rng = np.random.default_rng(seed)
    la_e = np.linspace(df["lat"].min() - 1e-5, df["lat"].max() + 1e-5, ny + 1)
    lo_e = np.linspace(df["lon"].min() - 1e-5, df["lon"].max() + 1e-5, nx + 1)
    gy = np.clip(np.digitize(df["lat"].values, la_e) - 1, 0, ny - 1)
    gx = np.clip(np.digitize(df["lon"].values, lo_e) - 1, 0, nx - 1)
    cell = gy * nx + gx
    chosen, rem = [], []
    for c in np.unique(cell):
        idx = np.flatnonzero(cell == c)
        rng.shuffle(idx)
        k = max(1, int(round(len(idx) * n_target / len(df))))
        k = min(k, len(idx))
        chosen.extend(idx[:k].tolist())
        rem.extend(idx[k:].tolist())
    chosen = np.array(chosen, dtype=int)
    if len(chosen) > n_target:
        chosen = rng.choice(chosen, n_target, replace=False)
    elif len(chosen) < n_target:
        need = n_target - len(chosen)
        extra = rng.choice(np.array(rem, dtype=int), need, replace=False)
        chosen = np.concatenate([chosen, extra])
    return df.iloc[np.sort(chosen)].reset_index(drop=True)


# ============================================================ 并行读 CSV
def _census_station(task):
    sid, path = task
    try:
        df = pd.read_csv(path, usecols=["MASK"])
    except Exception as e:
        return dict(sid=sid, n_rows=-1, err=str(e))
    if len(df) != EXPECT_ROW:
        return dict(sid=sid, n_rows=int(len(df)))
    m5 = parse_mask_fast(df["MASK"])[:N_TRAIN]
    return dict(sid=sid, n_rows=EXPECT_ROW,
                rate_TMP=float(m5[:, 0].mean()), rate_DEW=float(m5[:, 1].mean()),
                rate_WND=float((m5[:, 2] * m5[:, 3]).mean()), rate_SLP=float(m5[:, 4].mean()))


def _read_station(task):
    sid, path, uv_name = task
    try:
        df = pd.read_csv(path, usecols=["TMP", "DEW", "WND_ANGLE", "WND_RATE", "SLP",
                                        "MASK", "TIME_DIFF"],
                         dtype={"TMP": np.float32, "DEW": np.float32, "WND_ANGLE": np.float32,
                                "WND_RATE": np.float32, "SLP": np.float32, "MASK": str,
                                "TIME_DIFF": np.float32})
    except Exception as e:
        return dict(sid=sid, ok=False, err=str(e))
    if len(df) != EXPECT_ROW:
        return dict(sid=sid, ok=False, err=f"rows={len(df)}")
    m5 = parse_mask_fast(df["MASK"])
    ang = np.deg2rad(df["WND_ANGLE"].to_numpy(np.float32))
    spd = df["WND_RATE"].to_numpy(np.float32)
    u, v = conv_uv(uv_name, ang, spd)
    obs = np.stack([df["TMP"].to_numpy(np.float32), df["DEW"].to_numpy(np.float32),
                    u.astype(np.float32), v.astype(np.float32), spd, df["SLP"].to_numpy(np.float32)],
                   -1)
    m6 = np.stack([m5[:, 0], m5[:, 1], m5[:, 2] * m5[:, 3], m5[:, 2] * m5[:, 3],
                   m5[:, 3], m5[:, 4]], -1)
    bad = ~np.isfinite(obs)
    m6 = np.where(bad, 0.0, m6).astype(np.uint8)
    obs = np.where(bad, 0.0, obs).astype(np.float32)
    td = df["TIME_DIFF"].to_numpy(np.float32)
    td = td[np.isfinite(td)]
    return dict(sid=sid, ok=True, obs=obs, mask=m6,
                td_max=float(np.abs(td).max()) if len(td) else 0.0,
                td_nz=float(np.mean(np.abs(td) > 1e-6)) if len(td) else 0.0)


def causal_locf(obs, mask, mean):
    """严格因果前向填充：绝不读取 mask<=0.5 位置的 obs 数值。"""
    N, Tn, K = obs.shape
    out = np.empty_like(obs, dtype=np.float32)
    ar = np.arange(Tn, dtype=np.int64)
    for i in range(N):
        for k in range(K):
            valid = mask[i, :, k] > 0.5
            idx = np.where(valid, ar, -1)
            last = np.maximum.accumulate(idx)
            vals = np.where(last >= 0, obs[i, np.clip(last, 0, None), k], mean[i, k])
            out[i, :, k] = vals.astype(np.float32)
    return out


def compute_stats(obs, mask, is_tr):
    N = obs.shape[0]
    mean = np.zeros((N, 6), np.float32)
    std = np.ones((N, 6), np.float32)
    for i in range(N):
        for k in range(6):
            v = obs[i, is_tr & (mask[i, :, k] > 0.5), k]
            v = v[np.isfinite(v)]
            if len(v) < 50:
                v = obs[i, is_tr, k]
                v = v[np.isfinite(v)]
            mean[i, k] = float(np.mean(v)) if len(v) else 0.0
            s = float(np.std(v)) if len(v) else 1.0
            std[i, k] = s if (np.isfinite(s) and s >= 1e-3) else 1.0
    thr = {k: np.zeros((N, 6), np.float32) for k in ["tmp", "dew", "wspd", "wb", "slp"]}

    def wtb(Ta, Td):
        es_T = np.exp(17.625 * Ta / (243.04 + Ta))
        es_Td = np.exp(17.625 * Td / (243.04 + Td))
        RH = np.clip(100.0 * es_Td / es_T, 1.0, 100.0)
        return (Ta * np.arctan(0.151977 * np.sqrt(RH + 8.313659)) + np.arctan(Ta + RH)
                - np.arctan(RH - 1.676331) + 0.00391838 * RH ** 1.5 * np.arctan(0.023101 * RH)
                - 4.686035)

    def qs(v, fb):
        v = v[np.isfinite(v)]
        if len(v) < 200:
            v = fb[np.isfinite(fb)]
        return np.percentile(v, QS).astype(np.float32) if len(v) else np.zeros(6, np.float32)

    for i in range(N):
        tr_all = obs[i, is_tr, :]
        thr["tmp"][i] = qs(obs[i, is_tr & (mask[i, :, 0] > 0.5), 0], tr_all[:, 0])
        thr["dew"][i] = qs(obs[i, is_tr & (mask[i, :, 1] > 0.5), 1], tr_all[:, 1])
        thr["wspd"][i] = qs(obs[i, is_tr & (mask[i, :, 4] > 0.5), 4], tr_all[:, 4])
        thr["slp"][i] = qs(obs[i, is_tr & (mask[i, :, 5] > 0.5), 5], tr_all[:, 5])
        wb = wtb(obs[i, :, 0], obs[i, :, 1])
        both = is_tr & (mask[i, :, 0] > 0.5) & (mask[i, :, 1] > 0.5)
        thr["wb"][i] = qs(wb[both], wtb(tr_all[:, 0], tr_all[:, 1]))
    return mean, std, thr


# ============================================================ 建库
def build_region(name, rows, csv_dir, uv_name, pool):
    N = len(rows)
    tasks = [(r["sid"], os.path.join(csv_dir, r["sid"] + ".csv"), uv_name) for r in rows]
    res = list(pool.map(_read_station, tasks, chunksize=8))
    bad = [r for r in res if not r.get("ok")]
    if bad:
        raise RuntimeError(f"{name}: {len(bad)} stations failed, e.g. {bad[0]}")
    obs = np.zeros((N, T, 6), np.float32)
    mask = np.zeros((N, T, 6), np.uint8)
    td_max = np.zeros(N, np.float32)
    td_nz = np.zeros(N, np.float32)
    for i, r in enumerate(res):
        obs[i] = r["obs"]; mask[i] = r["mask"]
        td_max[i] = r["td_max"]; td_nz[i] = r["td_nz"]
    del res
    import gc
    gc.collect()
    is_tr = np.arange(T) < N_TRAIN
    mean, std, thr = compute_stats(obs, mask, is_tr)
    t0 = time.time()
    oc = causal_locf(obs, mask, mean)
    obs_p = obs.copy(); obs_p[mask <= 0.5] = 1e6
    assert np.array_equal(oc, causal_locf(obs_p, mask, mean)), f"{name}: LOCF 读取了缺测位"
    n_poison = int((mask <= 0.5).sum())

    lat = np.array([r["lat"] for r in rows], np.float32)
    lon = np.array([r["lon"] for r in rows], np.float32)
    sids = np.array([r["sid"] for r in rows])
    h_tr = np.arange(48, N_TRAIN - 24, 12)
    h_va = np.arange(N_TRAIN + 48, 70128 - 24, 24)
    h_te = np.arange(70128 + 48, T - 24, 24)
    np.savez(os.path.join(CACHE, f"{name}.npz"),
             obs=obs, mask=mask, obs_causal=oc, mean=mean, std=std,
             lat=lat, lon=lon, sid=sids, is_train=is_tr, h_tr=h_tr, h_va=h_va, h_te=h_te,
             **thr)

    # provenance 审计
    rows_out = []
    for i, r in enumerate(rows):
        m6 = mask[i] > 0.5
        rows_out.append(dict(
            sid=r["sid"], lat=float(lat[i]), lon=float(lon[i]), n_rows=int(T),
            rate_TMP=float(m6[is_tr, 0].mean()), rate_DEW=float(m6[is_tr, 1].mean()),
            rate_u=float(m6[is_tr, 2].mean()), rate_v=float(m6[is_tr, 3].mean()),
            rate_WSPD=float(m6[is_tr, 4].mean()), rate_SLP=float(m6[is_tr, 5].mean()),
            min_rate_4core=float(min(m6[is_tr, 0].mean(), m6[is_tr, 1].mean(),
                                     m6[is_tr, 4].mean(), m6[is_tr, 5].mean())),
            locf_poison_exact=True, time_diff_absmax=float(td_max[i]),
            time_diff_nonzero_frac=float(td_nz[i])))
    pd.DataFrame(rows_out).to_csv(os.path.join(RES, f"provenance_audit_{name}.csv"),
                                  index=False, encoding="utf-8-sig")
    print(f"[build] {name}: N={N} masked={n_poison/T/N/6*100:.2f}% locf={time.time()-t0:.1f}s "
          f"snap={len(h_tr)}/{len(h_va)}/{len(h_te)} "
          f"rate4core mean={np.mean([r['min_rate_4core'] for r in rows_out]):.3f}", flush=True)
    return dict(region=name, N=N, masked_pct=n_poison / (T * N * 6) * 100,
                rate4core_mean=float(np.mean([r["min_rate_4core"] for r in rows_out])),
                snap_tr=int(len(h_tr)), snap_va=int(len(h_va)), snap_te=int(len(h_te)))


# ============================================================ 主流程
def main():
    t0 = time.time()
    w5k = find_weather5k()
    csv_dir = os.path.join(w5k, "global_weather_stations")
    meta = json.load(open(os.path.join(w5k, "meta_info.json"), encoding="utf-8"))
    print(f"[discover] WEATHER-5K = {w5k}  stations={len(meta)}", flush=True)

    try:
        raw = find_raw_100_cache()
        uv_name, uv_err, uv_sid = detect_uv_convention(raw, csv_dir)
        print(f"[uv] convention={uv_name} max|err|={uv_err:.3e} (sid={uv_sid})  raw={raw}",
              flush=True)
    except FileNotFoundError:
        # Paper protocol: meteorological from-direction convention u=-WSPD*sin(ang),
        # v=-WSPD*cos(ang). Without a NA-100 cache there is nothing to cross-check,
        # so the documented convention is used directly.
        raw = None
        uv_name, uv_err, uv_sid = "met_neg_sin_cos", 0.0, "n/a"
        print("[uv] no NA-100 cache for cross-check; using documented convention "
              "met_neg_sin_cos (u=-WSPD*sin(ang), v=-WSPD*cos(ang))", flush=True)
    json.dump(dict(convention=uv_name, max_abs_err=uv_err, sid=uv_sid, raw_cache=raw,
                   discovered_w5k=w5k), open(os.path.join(CACHE, "uv_convention.json"), "w"),
              ensure_ascii=False, indent=2)

    boxes = dict(NA=(25, 50, -125, -65), EU=(36, 62, -10, 30), EA=(20, 50, 100, 145))
    cand = []
    for sid, v in meta.items():
        la, lo = v["latitude"], v["longitude"]
        hit = [k for k, (a0, a1, o0, o1) in boxes.items() if a0 <= la <= a1 and o0 <= lo <= o1]
        if hit:
            cand.append(dict(sid=sid[:-4] if sid.endswith(".csv") else sid, lat=la, lon=lo,
                             boxes=",".join(hit)))
    print(f"[census] candidates in boxes = {len(cand)}", flush=True)

    tasks = [(c["sid"], os.path.join(csv_dir, c["sid"] + ".csv")) for c in cand]
    with ProcessPoolExecutor(max_workers=6) as pool:
        t1 = time.time()
        cen = list(pool.map(_census_station, tasks, chunksize=20))
        print(f"[census] done in {time.time()-t1:.1f}s", flush=True)
    cmap = {r["sid"]: r for r in cen}
    rows = []
    for c in cand:
        r = cmap.get(c["sid"], {})
        if r.get("n_rows") != EXPECT_ROW:
            continue
        r.update(lat=c["lat"], lon=c["lon"], boxes=c["boxes"])
        r["min_rate_4core"] = min(r["rate_TMP"], r["rate_DEW"], r["rate_WND"], r["rate_SLP"])
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "global_station_census.csv"), index=False, encoding="utf-8-sig")
    print(f"[census] usable(87648 rows) = {len(df)}", flush=True)

    sel = {}
    na = df[(df.boxes.str.contains("NA")) & (df.min_rate_4core >= 0.85)]
    na_sel = stratified_select(na, 600, seed=0)
    sel["na_large"] = na_sel
    eu = df[(df.boxes.str.contains("EU")) & (df.min_rate_4core >= 0.85)]
    eu_sel = stratified_select(eu, 250, seed=0)
    sel["eu_full"] = eu_sel
    lo = df[(df.boxes.str.contains("EU")) & (df.min_rate_4core >= 0.50)
            & (df.min_rate_4core < 0.85)]
    lo_sel = stratified_select(lo, 50, seed=1)
    sel["eu_low"] = lo_sel
    ea = df[df.boxes.str.contains("EA")]
    tier = 0.85
    ea_c = ea[ea.min_rate_4core >= tier]
    for t in (0.75, 0.65):
        if len(ea_c) < 80:
            tier = t
            ea_c = ea[ea.min_rate_4core >= tier]
    ea_sel = stratified_select(ea_c, 250, seed=0)
    sel["ea_full"] = ea_sel
    tiers = dict(na=0.85, eu=0.85, ea=tier)

    info = dict(thresholds=tiers,
                counts=dict(NA_cand=int(len(na)), EU_cand=int(len(eu)), EU_low_cand=int(len(lo)),
                            EA_cand=int(len(ea_c)), NA_sel=int(len(na_sel)), EU_sel=int(len(eu_sel)),
                            EA_sel=int(len(ea_sel)), EU_low_sel=int(len(lo_sel))),
                uv=dict(convention=uv_name, max_abs_err=uv_err))
    json.dump(info, open(os.path.join(CACHE, "selection.json"), "w"), ensure_ascii=False, indent=2)
    print("[select]", json.dumps(info["counts"], ensure_ascii=False), "tiers=", tiers, flush=True)

    summary = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        for name in ["na_large", "eu_full", "ea_full", "eu_low"]:
            rr = sel[name].to_dict("records")
            summary.append(build_region(name, rr, csv_dir, uv_name, pool))

    json.dump(dict(regions=summary, selection=info, elapsed_min=(time.time() - t0) / 60),
              open(os.path.join(RES, "prep_summary.json"), "w"), ensure_ascii=False, indent=2)
    print(f"[done] prep in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
