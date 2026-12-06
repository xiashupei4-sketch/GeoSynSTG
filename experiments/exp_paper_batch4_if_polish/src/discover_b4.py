# -*- coding: utf-8 -*-
"""批次4 目录自动发现（零硬编码绝对路径，只读复用旧批次）。

* 批次1  ：cache/discovery.json + src/core.py + checkpoints/syn_42.pt
* 批次1.5：src/models_b15.py + src/propagation.py + checkpoints/s2t_42.pt + checkpoints/norel_42.pt
* 批次3  ：src/plugplay_and_phy.py + checkpoints/plugplay/s2t_rel_42.pt + checkpoints/plugplay/gwnet_rel_42.pt

发现后按只读方式加入 sys.path，严禁写入上述目录。
"""
import os
import sys

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
WORKSPACE = os.path.dirname(ROOT)
SKIP = {".git", "__pycache__", ".venv", "venv", "node_modules", "checkpoints", "results", "cache"}


def _walk_dirs(base):
    base = os.path.abspath(base)
    for dp, dns, _ in os.walk(base):
        dns[:] = sorted(d for d in dns if d not in SKIP)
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
                and os.path.isfile(os.path.join(dp, "checkpoints", "s2t_42.pt"))
                and os.path.isfile(os.path.join(dp, "checkpoints", "norel_42.pt"))):
            return dp
    raise FileNotFoundError("未找到批次1.5目录（src/models_b15.py + checkpoints/s2t_42.pt + norel_42.pt）")


def find_batch3_dir():
    for dp in _walk_dirs(WORKSPACE):
        if (os.path.isfile(os.path.join(dp, "src", "plugplay_and_phy.py"))
                and os.path.isfile(os.path.join(dp, "checkpoints", "plugplay", "s2t_rel_42.pt"))
                and os.path.isfile(os.path.join(dp, "checkpoints", "plugplay", "gwnet_rel_42.pt"))):
            return dp
    raise FileNotFoundError("未找到批次3目录（src/plugplay_and_phy.py + checkpoints/plugplay/*_rel_42.pt）")


BATCH1_DIR = find_batch1_dir()
BATCH15_DIR = find_batch15_dir()
BATCH3_DIR = find_batch3_dir()

BATCH1_CK = os.path.join(BATCH1_DIR, "checkpoints")
BATCH15_CK = os.path.join(BATCH15_DIR, "checkpoints")
BATCH3_CK = os.path.join(BATCH3_DIR, "checkpoints", "plugplay")

# ---------------------------------------------------------------- 只读导入旧模块
# 批次3 的 discover.py 需要先被解析（plugplay_and_phy 在模块级引用 discover.BATCH15_DIR），
# 因此先把批次3 src 放到最前，导入 plugplay_and_phy 后，再把批次1.5 / 批次1 路径补齐。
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
import conformal as BC  # noqa: E402
import analysis as BA  # noqa: E402

DEV = core.DEV
SEEDS = [42, 102, 202]


def summary():
    return dict(batch1=BATCH1_DIR, batch15=BATCH15_DIR, batch3=BATCH3_DIR)
