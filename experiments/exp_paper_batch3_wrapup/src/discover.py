# -*- coding: utf-8 -*-
"""批次3 目录自动发现（零硬编码绝对路径）。

* 批次1：含 cache/discovery.json + src/core.py + checkpoints/syn_42.pt
* 批次1.5：含 src/models_b15.py + src/propagation.py + checkpoints/s2t_42.pt
* ERA5-YRD：含 era5_yrd_2006.nc … era5_yrd_2025.nc 共 20 个逐年文件
"""
import os
import re
import glob
import sys

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)                     # exp_paper_batch3_wrapup
WORKSPACE = os.path.dirname(ROOT)


def _walk_dirs(base):
    base = os.path.abspath(base)
    if not os.path.isdir(base):
        return
    for dp, dns, _ in os.walk(base):
        dns[:] = [d for d in dns if d not in (".git", "__pycache__", ".venv", "venv",
                                              "node_modules", "checkpoints", "results", "cache")]
        yield dp


def find_batch1_dir():
    for dp in _walk_dirs(WORKSPACE):
        if (os.path.isfile(os.path.join(dp, "src", "core.py"))
                and os.path.isfile(os.path.join(dp, "checkpoints", "syn_42.pt"))):
            return dp
    raise FileNotFoundError("未找到批次1目录（cache/discovery.json + src/core.py + checkpoints/syn_42.pt）")


def find_batch15_dir():
    for dp in _walk_dirs(WORKSPACE):
        if (os.path.isfile(os.path.join(dp, "src", "models_b15.py"))
                and os.path.isfile(os.path.join(dp, "src", "propagation.py"))
                and os.path.isfile(os.path.join(dp, "checkpoints", "s2t_42.pt"))):
            return dp
    raise FileNotFoundError("未找到批次1.5目录（src/models_b15.py + checkpoints/s2t_42.pt）")


def find_era5_files():
    files = glob.glob(os.path.join(WORKSPACE, "**", "era5_yrd_*.nc"), recursive=True)
    by_dir = {}
    for f in files:
        m = re.search(r"era5_yrd_(\d{4})\.nc$", os.path.basename(f), re.I)
        if m:
            by_dir.setdefault(os.path.dirname(f), {})[int(m.group(1))] = f
    if not by_dir:
        raise FileNotFoundError("工作区内未找到 era5_yrd_*.nc")
    best = max(by_dir, key=lambda d: (len(by_dir[d]),
                                      sum(os.path.getsize(p) for p in by_dir[d].values())))
    years = sorted(by_dir[best])
    assert years == list(range(2006, 2026)), f"期望 2006-2025 共20年, 实际 {years}"
    return best, [by_dir[best][y] for y in years]


BATCH1_DIR = find_batch1_dir()
BATCH15_DIR = find_batch15_dir()
# ERA5-YRD is outside the EAAI scope and is intentionally not shipped. The
# plug-and-play / physics-fix stages do not need it, so discovery is optional.
try:
    ERA5_DIR, ERA5_FILES = find_era5_files()
except FileNotFoundError:
    ERA5_DIR, ERA5_FILES = None, []

# 只读复用：批次1.5 在前（models_b15/propagation），批次1 在后（core/metrics/conformal/analysis）
for _p in (os.path.join(BATCH1_DIR, "src"), os.path.join(BATCH15_DIR, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def summary():
    return dict(batch1=BATCH1_DIR, batch15=BATCH15_DIR, era5_dir=ERA5_DIR,
                era5_years=len(ERA5_FILES) if ERA5_FILES else 0)
