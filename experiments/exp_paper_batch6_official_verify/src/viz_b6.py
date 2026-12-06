# -*- coding: utf-8 -*-
"""批次6 · 诊断图（基于最终 CSV，英文标签，300 dpi）。"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

VAR_LABEL = {"TMP": "TMP (K)", "SLP": "SLP (hPa)", "WSPD": "WSPD (m/s)"}
FOCUS = ["OfficialS2T-Original", "OfficialS2T-Frozen0.05",
         "OfficialPatchTST", "S2Transformer-Prob", "PatchTST-Prob"]
SHORT = {"OfficialS2T-Original": "S2T-Official",
         "OfficialS2T-Frozen0.05": "S2T-Official+Frozen",
         "OfficialPatchTST": "PatchTST-Official",
         "S2Transformer-Prob": "S2T-Inhouse",
         "PatchTST-Prob": "PatchTST-Inhouse"}


def _bar(ax, df, cond, subset, scope=None):
    xs = []
    for i, v in enumerate(["TMP", "SLP", "WSPD"]):
        for j, m in enumerate(FOCUS):
            if scope:
                g = df[(df.scope == scope) & (df.variable == v) & (df.model == m) &
                       (df.subset == subset)]
                if len(g):
                    xs.append((i + (j - 2) * 0.14, float(g.MAE.mean()),
                               list(SHORT).index(m)))
            else:
                g = df[(df.variable == v) & (df.model == m) & (df.subset == subset)]
                if len(g):
                    xs.append((i + (j - 2) * 0.14, float(g.MAE.mean()),
                               list(SHORT).index(m)))
    if not xs:
        return False
    cmap = plt.get_cmap("tab10")
    for x, y, k in xs:
        ax.bar(x, y, width=0.12, color=cmap(k), edgecolor="black", linewidth=0.3)
    ax.set_xticks(range(3))
    ax.set_xticklabels([VAR_LABEL[v] for v in ["TMP", "SLP", "WSPD"]])
    return True


def run_all(res=None):
    res = res or os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "results")
    figdir = os.path.join(res, "figures")
    os.makedirs(figdir, exist_ok=True)
    p30 = os.path.join(res, "official_random30.csv")
    preg = os.path.join(res, "official_regional25.csv")
    pcl = os.path.join(res, "official_clean_compare.csv")
    if not (os.path.isfile(p30) and os.path.isfile(preg)):
        return None
    d30 = pd.read_csv(p30)
    dreg = pd.read_csv(preg)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ok1 = _bar(axes[0], d30, "Random30", "Healthy-70")
    ok2 = _bar(axes[1], d30, "Random30", "Deg_ge4")
    ok3 = _bar(axes[2], dreg, "Regional25", "Healthy-1Hop", scope="Mean3")
    for ax, title in zip(axes, ["Random-30 Healthy-70", "Random-30 Deg>=4",
                                "Regional-25 Healthy-1Hop (Mean3)"]):
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("MAE (physical unit)")
        ax.grid(axis="y", alpha=0.25)
    handles = [plt.Rectangle((0, 0), 1, 1, color=plt.get_cmap("tab10")(i))
               for i in range(len(FOCUS))]
    fig.legend(handles, [SHORT[m] for m in FOCUS], ncol=5, loc="lower center",
               fontsize=8, frameon=False)
    fig.suptitle("Batch 6 official-implementation verification: outage spillover "
                 "and frozen reliability discount", fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(figdir, f"fig_b6_official_reversal.{ext}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 补充：Clean 横向对齐
    if os.path.isfile(pcl):
        dcl = pd.read_csv(pcl)
        fig, ax = plt.subplots(figsize=(8, 4.2))
        mods = [m for m in FOCUS if m in set(dcl.model)]
        w = 0.8 / max(len(mods), 1)
        for j, m in enumerate(mods):
            ys = []
            for v in ["TMP", "SLP", "WSPD"]:
                g = dcl[(dcl.model == m) & (dcl.variable == v)]
                ys.append(float(g.MAE_mean.iloc[0]) if len(g) else np.nan)
            ax.bar(np.arange(3) + (j - (len(mods) - 1) / 2) * w, ys, width=w,
                   label=SHORT[m])
        ax.set_xticks(range(3))
        ax.set_xticklabels([VAR_LABEL[v] for v in ["TMP", "SLP", "WSPD"]])
        ax.set_ylabel("MAE (physical unit)")
        ax.set_title("Clean All-100: official vs in-house probabilistic")
        ax.legend(fontsize=8, ncol=2, frameon=False)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(figdir, f"fig_b6_clean_compare.{ext}"),
                        dpi=300, bbox_inches="tight")
        plt.close(fig)
    print(f"[viz] figures -> {figdir}")
    return figdir


if __name__ == "__main__":
    run_all()

