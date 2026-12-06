# -*- coding: utf-8 -*-
"""批次4补充核验：旧资产自动发现（零硬编码本机绝对路径，纯只读）。

发现目标
  * 批次1   : cache/discovery.json + src/core.py + checkpoints/syn_42.pt
  * 批次1.5 : src/models_b15.py + src/propagation.py + checkpoints/norel_42.pt
  * 批次4   : src/part_a_infer.py + results/zeroshot_plugplay_compare.csv
  * NA-100  : 缓存目录，data.npz/meta.npz 中 obs.shape == (100, 87648, 6)
  * 因果缓存: data_causal.npz + stats_causal.npz + causal_info.json
  * WEATHER-5K: meta_info.json + global_weather_stations/*.csv (>100)

不导入任何重模块，不写任何旧目录。
"""
import os
import re
import json
import zipfile
import numpy as np

SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules",
             "global_weather_stations", "era5_yrd", "isd"}


def _iter_dirs(root):
    root = os.path.abspath(root)
    for dp, dns, _ in os.walk(root):
        dns[:] = sorted(d for d in dns if d not in SKIP_DIRS)
        yield dp


def _npy_shape(npz_path, key):
    """只读 .npy header 获取 shape，避免加载大数组。"""
    try:
        with zipfile.ZipFile(npz_path) as z:
            with z.open(key + ".npy") as f:
                ver = np.lib.format.read_magic(f)
                if ver == (1, 0):
                    return tuple(np.lib.format.read_array_header_1_0(f)[0])
                if ver == (2, 0):
                    return tuple(np.lib.format.read_array_header_2_0(f)[0])
                return tuple(np.lib.format._read_array_header(f, ver)[0])
    except Exception:
        return None


def _find_na100(root):
    best = None
    for dp in _iter_dirs(root):
        d, m = os.path.join(dp, "data.npz"), os.path.join(dp, "meta.npz")
        if not (os.path.isfile(d) and os.path.isfile(m)):
            continue
        shp = _npy_shape(d, "obs")
        if shp and len(shp) == 3 and shp[0] == 100 and shp[2] == 6:
            score = (shp[1] == 87648, os.path.getsize(d))
            if best is None or score > best[0]:
                best = (score, dp, shp)
    return (best[1], best[2]) if best else (None, None)


def _find_w5k_in(root):
    for dp in _iter_dirs(root):
        sta = os.path.join(dp, "global_weather_stations")
        if os.path.isfile(os.path.join(dp, "meta_info.json")) and os.path.isdir(sta):
            try:
                n = len([f for f in os.listdir(sta) if f.endswith(".csv")])
            except Exception:
                n = 0
            if n > 100:
                return dp
    return None


def _w5k_from_old_code(root, max_up=4):
    """从旧批次 src/prep.py 中解析 FULL = r"..." 作为权威原始数据根。"""
    cur = os.path.abspath(root)
    for _ in range(max_up):
        src = os.path.join(cur, "src")
        if os.path.isdir(src):
            for fn in ("prep.py", "prep_causal.py"):
                p = os.path.join(src, fn)
                if not os.path.isfile(p):
                    continue
                try:
                    txt = open(p, encoding="utf-8", errors="ignore").read()
                except Exception:
                    continue
                m = re.search(r'(?:FULL|W5K)\s*=\s*r?["\'](.+?)["\']', txt)
                if m:
                    cand = m.group(1)
                    sta = os.path.join(cand, "global_weather_stations")
                    if os.path.isfile(os.path.join(cand, "meta_info.json")) and os.path.isdir(sta):
                        return os.path.abspath(cand)
        cur = os.path.dirname(cur)
    return None


def find_assets(workspace, w5k_override=None, verbose=True):
    ws = os.path.abspath(workspace)
    out = dict(workspace=ws)
    batch1 = batch15 = batch4 = causal = w5k = None
    for dp in _iter_dirs(ws):
        if batch1 is None and all(os.path.isfile(os.path.join(dp, *p)) for p in [
                ("src", "core.py"), ("checkpoints", "syn_42.pt")]):
            batch1 = dp
        if batch15 is None and all(os.path.isfile(os.path.join(dp, *p)) for p in [
                ("src", "models_b15.py"), ("src", "propagation.py"),
                ("checkpoints", "norel_42.pt"), ("checkpoints", "s2t_42.pt")]):
            batch15 = dp
        if batch4 is None and all(os.path.isfile(os.path.join(dp, *p)) for p in [
                ("src", "part_a_infer.py"), ("results", "zeroshot_plugplay_compare.csv")]):
            batch4 = dp
        if causal is None and all(os.path.isfile(os.path.join(dp, f)) for f in [
                "data_causal.npz", "stats_causal.npz", "causal_info.json"]):
            causal = dp
    na100, na_shp = _find_na100(ws)
    out.update(batch1=batch1, batch15=batch15, batch4=batch4,
               causal_cache=causal, na100_cache=na100, na100_shape=na_shp)

    # WEATHER-5K 优先级：显式参数 > 环境变量 > 旧缓存的 weather5k 记录 > 旧代码 FULL > 工作区发现
    if w5k_override is None:
        w5k_override = os.environ.get("GEOSYN_WEATHER5K_DIR") or None
    if w5k_override:
        if os.path.isfile(os.path.join(w5k_override, "meta_info.json")):
            w5k = os.path.abspath(w5k_override)
    if w5k is None and causal:
        try:
            info = json.load(open(os.path.join(causal, "causal_info.json"), encoding="utf-8"))
            p = info.get("weather5k")
            if p and os.path.isfile(os.path.join(p, "meta_info.json")):
                w5k = os.path.abspath(p)
        except Exception:
            pass
    if w5k is None and na100:
        w5k = _w5k_from_old_code(os.path.dirname(os.path.dirname(na100)), 5)
    if w5k is None:
        w5k = _find_w5k_in(ws)
    out["w5k"] = w5k
    if verbose:
        for k in ("batch1", "batch15", "batch4", "na100_cache", "causal_cache", "w5k"):
            print(f"[discover] {k:12s} = {out[k]}")
        print(f"[discover] na100_shape = {na_shp}")
    missing = [k for k in ("batch1", "batch15", "na100_cache", "causal_cache") if not out[k]]
    out["missing_core"] = missing
    return out


def setup_imports(assets):
    """只读挂载旧批次 src，禁止向旧目录写 __pycache__。"""
    import sys
    sys.dont_write_bytecode = True
    for p in (os.path.join(assets["batch1"], "src"), os.path.join(assets["batch15"], "src")):
        if p not in sys.path:
            sys.path.insert(0, p)


def read_discovery(batch1_dir):
    p = os.path.join(batch1_dir, "cache", "discovery.json")
    return json.load(open(p, encoding="utf-8"))


def station_ids(na100_cache):
    m = np.load(os.path.join(na100_cache, "meta.npz"), allow_pickle=True)
    return [str(x) for x in m["sid"]]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--w5k", default=None)
    a = ap.parse_args()
    find_assets(a.workspace, a.w5k)
