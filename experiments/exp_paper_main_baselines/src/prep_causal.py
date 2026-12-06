# -*- coding: utf-8 -*-
"""批次1 数据发现与因果缓存校验 (prep_causal.py)

- 严禁硬编码绝对路径：从当前工作区根目录递归发现
  `cache/` 目录，优先要求含 data_causal.npz(+stats_causal.npz+causal_info.json)
  且 obs_causal.shape == (100, 87648, 6)；
- 若未发现因果缓存，则自动查找 obs.shape == (100, 87648, 6) 的 data.npz + meta.npz，
  并用严格因果 LOCF 重建到本目录 cache/；
- 所有路径写入 cache/discovery.json 供 DataHub 读取。
"""
import os, sys, json, zipfile, math, argparse, re
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WS = os.path.dirname(ROOT)
CACHE = os.path.join(ROOT, "cache")
RES = os.path.join(ROOT, "results")
os.makedirs(CACHE, exist_ok=True)
os.makedirs(RES, exist_ok=True)

EXPECT = (100, 87648, 6)


def npy_shape(npz_path, key):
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


def walk_dirs():
    for dp, dns, fns in os.walk(WS):
        dns[:] = [d for d in dns if d not in (".git", "__pycache__", "node_modules")]
        yield dp, fns


def find_causal_cache():
    """返回 (causal_dir, causal_info_dict)。"""
    cands = []
    for dp, fns in walk_dirs():
        if "data_causal.npz" not in fns:
            continue
        if os.path.basename(dp) != "cache":
            continue
        shp = npy_shape(os.path.join(dp, "data_causal.npz"), "obs_causal")
        if shp != EXPECT:
            continue
        info = {}
        ip = os.path.join(dp, "causal_info.json")
        if os.path.exists(ip):
            try:
                info = json.load(open(ip, encoding="utf-8"))
            except Exception:
                info = {}
        score = 0
        if os.path.basename(os.path.dirname(dp)) == "exp_geosyn_causal_ablation":
            score += 10
        if os.path.exists(os.path.join(dp, "stats_causal.npz")):
            score += 5
        src = info.get("cache_src", "")
        if src and os.path.exists(os.path.join(src, "data.npz")):
            score += 5
        cands.append((score, dp, info))
    if not cands:
        return None, None
    cands.sort(key=lambda x: -x[0])
    return cands[0][1], cands[0][2]


def find_raw_cache():
    cands = []
    for dp, fns in walk_dirs():
        if "data.npz" not in fns or "meta.npz" not in fns:
            continue
        shp = npy_shape(os.path.join(dp, "data.npz"), "obs")
        if shp == EXPECT:
            cands.append(dp)
    if not cands:
        return None
    cands.sort(key=lambda p: (("geosyn" not in p.lower()), -len(p)))
    return cands[0]


def _parse_mask(s):
    return np.array(re.findall(r"[01]", str(s)), dtype=np.int8)


def build_na100_raw(w5k_dir):
    """Build the NA-100 raw cache directly from a WEATHER-5K root directory.

    The selection rule is deterministic and identical to the protocol used in the
    paper (valid rate >= 0.85, 30-46N / 95-72W, greedy 0.25 deg de-duplication).
    """
    full = os.path.abspath(w5k_dir)
    meta_path = os.path.join(full, "meta_info.json")
    sta = os.path.join(full, "global_weather_stations")
    if not (os.path.isfile(meta_path) and os.path.isdir(sta)):
        raise FileNotFoundError(
            "WEATHER-5K root must contain meta_info.json and global_weather_stations/. "
            "Pass --weather5k-dir or set GEOSYN_WEATHER5K_DIR.")
    meta = json.load(open(meta_path, encoding="utf-8"))
    cand = []
    for f, v in meta.items():
        la, lo, p = v["latitude"], v["longitude"], v["valid_percent"]
        if p >= 0.85 and 30.0 <= la <= 46.0 and -95.0 <= lo <= -72.0:
            cand.append((p, la, lo, f))
    cand.sort(reverse=True)
    sel = []
    for p, la, lo, f in cand:
        if all((la - a) ** 2 + (lo - b) ** 2 >= 0.25 ** 2 for _, a, b, _ in sel):
            sel.append((p, la, lo, f))
        if len(sel) == 100:
            break
    if len(sel) != 100:
        raise RuntimeError(f"NA-100 selection returned {len(sel)} stations (<100). "
                           "Please check the WEATHER-5K release version.")
    sids = [f[:-4] for _, _, _, f in sel]
    lat = np.array([x[1] for x in sel], np.float32)
    lon = np.array([x[2] for x in sel], np.float32)
    T = 3652 * 24
    hour_index = pd.date_range("2014-01-01 00:00:00", periods=T, freq="h")
    obs = np.zeros((len(sel), T, 6), np.float32)
    mask = np.zeros((len(sel), T, 6), np.float32)
    for i, (p, la, lo, f) in enumerate(sel):
        df = pd.read_csv(os.path.join(sta, f), parse_dates=["DATE"])
        df = df.drop_duplicates("DATE").set_index("DATE").sort_index().reindex(hour_index)
        mm = np.stack([_parse_mask(x) for x in df["MASK"].fillna("[0 0 0 0 0]").values])
        TMP = df["TMP"].values.astype(np.float32)
        DEW = df["DEW"].values.astype(np.float32)
        SPD = df["WND_RATE"].values.astype(np.float32)
        ANG = df["WND_ANGLE"].values.astype(np.float32)
        SLP = df["SLP"].values.astype(np.float32)
        r = np.deg2rad(ANG)
        u = -SPD * np.sin(r)
        v = -SPD * np.cos(r)
        obs[i, :, 0] = TMP
        obs[i, :, 1] = DEW
        obs[i, :, 2] = u
        obs[i, :, 3] = v
        obs[i, :, 4] = SPD
        obs[i, :, 5] = SLP
        mask[i, :, 0] = mm[:, 0] * np.isfinite(TMP)
        mask[i, :, 1] = mm[:, 1] * np.isfinite(DEW)
        m_uv = mm[:, 2] * mm[:, 3] * np.isfinite(SPD)
        mask[i, :, 2] = m_uv
        mask[i, :, 3] = m_uv
        mask[i, :, 4] = mm[:, 3] * np.isfinite(SPD)
        mask[i, :, 5] = mm[:, 4] * np.isfinite(SLP)
        if i % 20 == 0:
            print(f"[prep] loaded {i}/100", flush=True)

    la_r = np.deg2rad(lat)
    dx = (lon[None, :] - lon[:, None]) * np.cos((la_r[None, :] + la_r[:, None]) / 2) * 111.32
    dy = (lat[None, :] - lat[:, None]) * 111.32
    D = np.sqrt(dx ** 2 + dy ** 2)
    src, dst, est = [], [], []
    for i in range(len(sel)):
        k = 0
        for j in np.argsort(D[i]):
            if j == i:
                continue
            if D[i, j] > 500:
                break
            src.append(int(j))
            dst.append(int(i))
            est.append([D[i, j] / 500.0, dx[i, j] / D[i, j], dy[i, j] / D[i, j]])
            k += 1
            if k == 8:
                break
    edge_index = np.array([src, dst], np.int64)
    edge_static = np.array(est, np.float32)

    def hidx(ts):
        return int((pd.Timestamp(ts) - pd.Timestamp("2014-01-01")).total_seconds() // 3600)

    tr1 = hidx("2021-01-01") - 1
    va0, va1 = hidx("2021-01-01"), hidx("2022-01-01") - 1
    te0 = hidx("2022-01-01")

    def make_h(a, b, stride):
        a = max(a + 48, 48)
        b = min(b - 24, T - 1)
        return np.arange(a, b + 1, stride)

    h_tr = make_h(0, tr1, 12)
    h_va = make_h(va0, va1, 24)
    h_te = make_h(te0, T - 1, 24)
    is_tr = np.zeros(T, bool)
    is_tr[:tr1 + 1] = True

    np.savez(os.path.join(CACHE, "data.npz"), obs=obs, mask=mask)
    np.savez(os.path.join(CACHE, "meta.npz"), sid=np.array(sids), lat=lat, lon=lon,
             h_tr=h_tr, h_va=h_va, h_te=h_te, edge_index=edge_index,
             edge_static=edge_static, is_train=is_tr)
    print(f"[prep] NA-100 raw cache built: N={len(sel)} T={T} "
          f"edges={edge_index.shape[1]} snapshots={len(h_tr)}/{len(h_va)}/{len(h_te)}")
    return CACHE


def causal_locf(obs, mask, mean):
    """严格因果前向填充：绝不读取 mask<=0.5 位置的 obs 数值。"""
    N, T, K = obs.shape
    out = np.empty_like(obs, dtype=np.float32)
    ar = np.arange(T, dtype=np.int64)
    for i in range(N):
        for k in range(K):
            valid = mask[i, :, k] > 0.5
            idx = np.where(valid, ar, -1)
            last = np.maximum.accumulate(idx)
            vals = np.where(last >= 0, obs[i, np.clip(last, 0, None), k], mean[i, k])
            out[i, :, k] = vals.astype(np.float32)
    return out


def compute_stats(obs, mask, is_tr, N):
    QS = [1, 5, 10, 90, 95, 99]
    mean = np.zeros((N, 6), np.float32)
    std = np.ones((N, 6), np.float32)
    for i in range(N):
        for k in range(6):
            v = obs[i, is_tr & (mask[i, :, k] > 0.5), k]
            v = v[np.isfinite(v)]
            if len(v) < 50:
                v = obs[i, is_tr, k]
                v = v[np.isfinite(v)]
            mean[i, k] = float(np.mean(v))
            s = float(np.std(v))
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
        return np.percentile(v, QS).astype(np.float32)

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


def _weather5k_arg(args):
    return args.weather5k_dir or os.environ.get("GEOSYN_WEATHER5K_DIR", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weather5k-dir", default=None,
                    help="WEATHER-5K root containing meta_info.json and global_weather_stations/")
    args = ap.parse_args()
    causal_dir, info = find_causal_cache()
    if causal_dir is not None:
        print(f"[discover] causal cache = {causal_dir}")
        src = info.get("cache_src", "")
        if not (src and os.path.exists(os.path.join(src, "data.npz"))):
            src = find_raw_cache()
            if src is None:
                w5k = _weather5k_arg(args)
                if not w5k:
                    raise FileNotFoundError(
                        "No NA-100 raw cache found. Pass --weather5k-dir or set "
                        "GEOSYN_WEATHER5K_DIR to a WEATHER-5K root.")
                src = build_na100_raw(w5k)
        stats_path = os.path.join(causal_dir, "stats_causal.npz")
        if not os.path.exists(stats_path):
            stats_path = ""
        disc = dict(causal_dir=causal_dir, raw_dir=src, stats_path=stats_path,
                    source="reuse-verified", expect=list(EXPECT))
        d = np.load(os.path.join(causal_dir, "data_causal.npz"))
        assert d["obs_causal"].shape == EXPECT, d["obs_causal"].shape
        m = np.load(os.path.join(src, "meta.npz"), allow_pickle=True)
        dd = np.load(os.path.join(src, "data.npz"))
        assert dd["obs"].shape == EXPECT
        disc["n_snap"] = dict(train=int(len(m["h_tr"])), val=int(len(m["h_va"])), test=int(len(m["h_te"])))
        json.dump(disc, open(os.path.join(CACHE, "discovery.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
        print(f"[discover] raw cache = {src}")
        print(f"[discover] snapshots {disc['n_snap']}")
        print("[done] discovery.json written (cache 复用，旧目录只读)")
        return

    src = find_raw_cache()
    if src is None:
        w5k = _weather5k_arg(args)
        if not w5k:
            raise FileNotFoundError(
                "No NA-100 raw cache found. Pass --weather5k-dir or set "
                "GEOSYN_WEATHER5K_DIR to a WEATHER-5K root.")
        src = build_na100_raw(w5k)
    print(f"[discover] causal cache 未找到，重建 -> raw {src}")
    d = np.load(os.path.join(src, "data.npz"))
    m = np.load(os.path.join(src, "meta.npz"), allow_pickle=True)
    obs = np.asarray(d["obs"], np.float32)
    mask = np.asarray(d["mask"], np.float32)
    is_tr = np.asarray(m["is_train"], bool)
    N, T, _ = obs.shape
    mean, std, thr = compute_stats(obs, mask, is_tr, N)
    oc = causal_locf(obs, mask, mean)
    obs_p = obs.copy(); obs_p[mask <= 0.5] = 1e6
    assert np.array_equal(oc, causal_locf(obs_p, mask, mean)), "LOCF 读取了缺测位"
    np.savez(os.path.join(CACHE, "data_causal.npz"), obs_causal=oc.astype(np.float32))
    np.savez(os.path.join(CACHE, "stats_causal.npz"), mean=mean, std=std, **thr,
             qs=np.array([1, 5, 10, 90, 95, 99]))
    np.savez(os.path.join(CACHE, "stats.npz"), mean=mean, std=std, **thr,
             qs=np.array([1, 5, 10, 90, 95, 99]))
    disc = dict(causal_dir=CACHE, raw_dir=src, stats_path=os.path.join(CACHE, "stats_causal.npz"),
                source="rebuilt", expect=list(EXPECT),
                n_snap=dict(train=int(len(m["h_tr"])), val=int(len(m["h_va"])), test=int(len(m["h_te"]))))
    json.dump(disc, open(os.path.join(CACHE, "discovery.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    json.dump(dict(cache_src=src, weather5k=_weather5k_arg(args) or "",
                   N=int(N), T=int(T),
                   channel_order=["TMP", "DEW", "u", "v", "WSPD", "SLP"],
                   splits=dict(train=[0, 61368], val=[61368, 70128], test=[70128, T]),
                   n_snap=disc["n_snap"],
                   locf="causal forward fill, never reads mask<=0.5 obs values"),
              open(os.path.join(CACHE, "causal_info.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("[done] rebuilt causal cache in own cache/")


if __name__ == "__main__":
    main()
