# -*- coding: utf-8 -*-
"""批次1.5 目录自动发现（零硬编码路径）。"""
import os
import sys


def find_batch1_dir(start=None):
    start = os.path.abspath(start or os.path.dirname(os.path.abspath(__file__)))
    bases = [start, os.path.dirname(start), os.getcwd(), os.path.dirname(os.getcwd())]
    seen = set()
    for base in bases:
        base = os.path.abspath(base)
        if base in seen or not os.path.isdir(base):
            continue
        seen.add(base)
        for root, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", ".venv", "venv",
                                                    "node_modules", "checkpoints", "results")]
            if (os.path.isfile(os.path.join(root, "src", "core.py"))
                    and os.path.isfile(os.path.join(root, "checkpoints", "syn_42.pt"))):
                return root
    raise FileNotFoundError("未找到含 src/core.py 与 checkpoints/syn_42.pt 的批次1目录")


BATCH1_DIR = find_batch1_dir()
if os.path.join(BATCH1_DIR, "src") not in sys.path:
    sys.path.insert(0, os.path.join(BATCH1_DIR, "src"))
