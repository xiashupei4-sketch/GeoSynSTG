# -*- coding: utf-8 -*-
"""批次5 · 终极封板纯推理：旧资产自动发现（零硬编码绝对路径，纯只读）。

发现目标（均以 --workspace 递归扫描）：
  * 批次1  : cache/discovery.json + src/core.py + checkpoints/syn_42.pt
  * 批次1.5: src/models_b15.py + src/propagation.py + checkpoints/norel_42.pt
  * 批次3  : src/plugplay_and_phy.py + checkpoints/plugplay/s2t_rel_42.pt
  * 批次4  : src/aqi_data.py + checkpoints/outage_aug/norel_aug_42.pt + data/full437.h5
  * NA-100 : data.npz / meta.npz，obs.shape == (100, 87648, 6)

严禁向任何旧目录写入（含 __pycache__）：顶层强制 sys.dont_write_bytecode = True，
并通过只读方式把旧 src 挂载进 sys.path。
"""
import os
import sys

sys.dont_write_bytecode = True

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)                       # exp_paper_batch5_final_infer
WORKSPACE = os.path.abspath(os.environ.get("GEOSYN_WORKSPACE") or os.path.dirname(ROOT))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
for _d in (RES, FIG):
    os.makedirs(_d, exist_ok=True)

SKIP = {".git", "__pycache__", ".venv", "venv", "node_modules",
        "checkpoints", "results"}


def _walk_dirs(base):
    base = os.path.abspath(base)
    for dp, dns, _ in os.walk(base):
        dns[:] = sorted(d for d in dns if d not in SKIP)
        yield dp


def _find(pred, what):
    for dp in _walk_dirs(WORKSPACE):
        if dp == SRC or dp == ROOT:
            continue
        try:
            if pred(dp):
                return dp
        except Exception:  # noqa: BLE001
            continue
    raise FileNotFoundError(f"未找到 {what}")


def find_batch1_dir():
    # cache/discovery.json is produced by scripts/run_reproduce.py prep and is not
    # required for pure AQI inference.
    return _find(lambda dp: (
        os.path.isfile(os.path.join(dp, "src", "core.py"))
        and os.path.isfile(os.path.join(dp, "checkpoints", "syn_42.pt"))), "批次1")


def find_batch15_dir():
    return _find(lambda dp: (
        os.path.isfile(os.path.join(dp, "src", "models_b15.py"))
        and os.path.isfile(os.path.join(dp, "src", "propagation.py"))
        and os.path.isfile(os.path.join(dp, "checkpoints", "norel_42.pt"))
        and os.path.isfile(os.path.join(dp, "checkpoints", "s2t_42.pt"))), "批次1.5")


def find_batch3_dir():
    return _find(lambda dp: (
        os.path.isfile(os.path.join(dp, "src", "plugplay_and_phy.py"))
        and os.path.isfile(os.path.join(dp, "checkpoints", "plugplay", "s2t_rel_42.pt"))
        and os.path.isfile(os.path.join(dp, "checkpoints", "plugplay", "gwnet_rel_42.pt"))),
        "批次3")


def find_batch4_dir():
    return _find(lambda dp: (
        os.path.isfile(os.path.join(dp, "src", "aqi_data.py"))
        and os.path.isfile(os.path.join(dp, "checkpoints", "outage_aug", "norel_aug_42.pt"))
        and os.path.isfile(os.path.join(dp, "src", "aqi_models.py"))), "批次4")


def find_na100():
    import zipfile
    import numpy as np

    env = os.environ.get("GEOSYN_NA100_DIR", "")
    if env:
        d = os.path.join(env, "data.npz")
        m = os.path.join(env, "meta.npz")
        if os.path.isfile(d) and os.path.isfile(m):
            return os.path.abspath(env)
        raise FileNotFoundError(f"GEOSYN_NA100_DIR does not contain data.npz/meta.npz: {env}")

    def _shape(npz, key):
        try:
            with zipfile.ZipFile(npz) as z:
                with z.open(key + ".npy") as f:
                    ver = np.lib.format.read_magic(f)
                    if ver == (1, 0):
                        return tuple(np.lib.format.read_array_header_1_0(f)[0])
                    if ver == (2, 0):
                        return tuple(np.lib.format.read_array_header_2_0(f)[0])
                    return tuple(np.lib.format._read_array_header(f, ver)[0])
        except Exception:  # noqa: BLE001
            return None

    def pred(dp):
        d, m = os.path.join(dp, "data.npz"), os.path.join(dp, "meta.npz")
        if not (os.path.isfile(d) and os.path.isfile(m)):
            return False
        shp = _shape(d, "obs")
        return shp is not None and len(shp) == 3 and shp[0] == 100 and shp[2] == 6

    return _find(pred, "NA-100 cache")


BATCH1_DIR = find_batch1_dir()
BATCH15_DIR = find_batch15_dir()
BATCH3_DIR = find_batch3_dir()
BATCH4_DIR = find_batch4_dir()
NA100_DIR = find_na100()
AQI_H5 = os.environ.get("GEOSYN_AQI_H5", "") or os.path.join(BATCH4_DIR, "data", "full437.h5")
if not os.path.isfile(AQI_H5):
    for dp in _walk_dirs(WORKSPACE):
        cand = os.path.join(dp, "full437.h5")
        if os.path.isfile(cand):
            AQI_H5 = cand
            break

BATCH1_CK = os.path.join(BATCH1_DIR, "checkpoints")
BATCH15_CK = os.path.join(BATCH15_DIR, "checkpoints")
BATCH3_CK = os.path.join(BATCH3_DIR, "checkpoints", "plugplay")
BATCH4_MAIN = os.path.join(BATCH4_DIR, "checkpoints", "aqi_main")
BATCH4_AUG = os.path.join(BATCH4_DIR, "checkpoints", "outage_aug")

# ---------------------------------------------------------------- 只读导入旧模块
# 批次3 discover 必须第一时间导入（plugplay_and_phy 模块级引用 discover.BATCH15_DIR）
_B3_SRC = os.path.join(BATCH3_DIR, "src")
if _B3_SRC not in sys.path:
    sys.path.insert(0, _B3_SRC)
import plugplay_and_phy as PP  # noqa: E402,F401

for _p in (os.path.join(BATCH15_DIR, "src"), os.path.join(BATCH1_DIR, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import core  # noqa: E402
import models_b15 as M15  # noqa: E402
import propagation as P  # noqa: E402
import metrics as BM  # noqa: E402
import analysis as BA  # noqa: E402

# 批次4（AQI）模块
_B4_SRC = os.path.join(BATCH4_DIR, "src")
if _B4_SRC not in sys.path:
    sys.path.insert(0, _B4_SRC)
import aqi_data as AD  # noqa: E402
import aqi_models as AM  # noqa: E402

DEV = core.DEV
SEEDS = [42, 102, 202]
V3 = ["TMP", "WSPD", "SLP"]
V4 = ["TMP", "WSPD", "WB", "SLP"]
ABL = {"norel": (False, False), "locrel": (True, False),
       "synrel": (False, True), "dualrel": (True, True)}
PRETTY = {"norel": "STG-NoRel", "locrel": "STG-LocRel-Only", "synrel": "STG-SynRel-Only",
          "dualrel": "GeoSynSTG(DualRel)", "s2t": "S2Transformer-Prob",
          "s2t_rel": "S2Transformer+Rel", "gwnet": "GraphWaveNet-Prob",
          "gwnet_rel": "GWNet+Rel", "hdtts": "HD-TTS-Prob", "patchtst": "PatchTST-Prob",
          "stgcn": "STGCN-Prob", "gwnet_noadp": "GWNet-NoAdp"}


def summary():
    return dict(batch1=BATCH1_DIR, batch15=BATCH15_DIR, batch3=BATCH3_DIR,
                batch4=BATCH4_DIR, na100=NA100_DIR, aqi_h5=AQI_H5)


if __name__ == "__main__":
    for k, v in summary().items():
        print(f"[discover_b5] {k:9s} = {v}")
