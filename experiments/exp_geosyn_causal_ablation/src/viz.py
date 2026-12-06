# -*- coding: utf-8 -*-
"""GeoSynSTG 因果消融出版级图表。"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 9, "axes.unicode_minus": False, "figure.dpi": 150})

ORDER = ["G1-LocalGAT", "M16-FreeSuper", "M16-FixedGeoPool", "M16-GeoSyn-NoRel",
         "M16-GeoSynSTG", "G2-GlobalGeo"]
COL = dict(zip(ORDER, ["#4c72b0", "#dd8452", "#55a868", "#8172b3", "#c44e52", "#937860"]))
SHORT = dict(zip(ORDER, ["G1", "FreeSuper", "FixedGeoPool", "NoRel", "GeoSynSTG", "G2"]))


def _bar(ax, vals, errs, colors, labels, rot=20):
    x = np.arange(len(vals))
    bars = ax.bar(x, vals, yerr=errs, capsize=2.5, color=colors, alpha=.9,
                  edgecolor="white", linewidth=.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=rot, ha="right")
    for b, v, e in zip(bars, vals, errs):
        if np.isfinite(v):
            ax.text(b.get_x() + b.get_width() / 2, v + (e if np.isfinite(e) else 0),
                    f"{v:.3f}", ha="center", va="bottom", fontsize=6)
    ax.grid(axis="y", alpha=.25)


def fig1(df, path):
    cols = ["TMP", "WSPD", "SLP", "WB"]
    rows = [("CRPS", "CRPS"), ("twCRPS95", "twCRPS95")]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.2))
    for r, (m, lab) in enumerate(rows):
        for c, v in enumerate(cols):
            ax = axes[r, c]
            vals, errs = [], []
            for g in ORDER:
                row = df[(df.model == g) & (df.variable == v)]
                vals.append(float(row[f"{m}_mean"].values[0]) if len(row) else np.nan)
                errs.append(float(row[f"{m}_std"].values[0]) if len(row) else 0.0)
            errs = np.nan_to_num(np.array(errs))
            _bar(ax, np.array(vals), errs, [COL[g] for g in ORDER], [SHORT[g] for g in ORDER])
            ax.set_title(f"{v} · {lab}", fontsize=10)
            lo, hi = np.nanmin(vals), np.nanmax(vals)
            pad = .25 * (hi - lo + 1e-9)
            ax.set_ylim(max(0, lo - pad), hi + pad)
    fig.suptitle("Equal-M=16 ablation (2022-2023 test, mean±std over 3 seeds)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, .95])
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def fig2(df, path):
    models = ["G1-LocalGAT", "M16-FixedGeoPool", "M16-GeoSyn-NoRel", "M16-GeoSynSTG"]
    scen = ["Complete", "Native-Missing", "Stress30%"]
    vars_ = ["TMP", "WSPD", "SLP"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    w = .8 / len(models)
    for c, v in enumerate(vars_):
        ax = axes[c]
        for i, m in enumerate(models):
            vals = [float(df[(df.model == m) & (df.variable == v) & (df.subset == s)].CRPS.values[0])
                    for s in scen]
            ax.bar(np.arange(len(scen)) + (i - (len(models) - 1) / 2) * w, vals, w,
                   label=SHORT[m], color=COL[m], alpha=.9, edgecolor="white", linewidth=.5)
        ax.set_xticks(np.arange(len(scen))); ax.set_xticklabels(scen)
        ax.set_title(f"{v} · CRPS"); ax.grid(axis="y", alpha=.25)
        if c == 0:
            ax.set_ylabel("CRPS (physical units)")
            ax.legend(fontsize=7, frameon=True, framealpha=.9, loc="upper left")
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi * 1.12)
    fig.suptitle("Missing-data / 30% outage robustness (causal LOCF inference)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, .93])
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def fig3(c, path):
    sub = c[c.method == "GlobalScaledACI"]
    models = ["G1-LocalGAT", "M16-FreeSuper", "M16-GeoSynSTG"]
    vars_ = ["TMP", "WSPD", "WB", "SLP"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    w = .26
    # (1) marginal coverage
    ax = axes[0]
    for i, m in enumerate(models):
        vals = [float(sub[(sub.model == m) & (sub.variable == v)].coverage.values[0]) for v in vars_]
        ax.bar(np.arange(4) + (i - 1) * w, vals, w, label=SHORT[m], color=COL[m], alpha=.9)
    ax.axhline(.9, color="k", ls="--", lw=1)
    ax.set_xticks(np.arange(4)); ax.set_xticklabels(vars_)
    ax.set_ylim(.80, .96); ax.set_title("Marginal coverage (ACI)"); ax.grid(axis="y", alpha=.25)
    ax.legend(fontsize=7, frameon=False)
    # (2) fixed-risk Winkler per variable
    ax = axes[1]
    for i, m in enumerate(models):
        vals = [float(sub[(sub.model == m) & (sub.variable == v)].fixed_winkler.values[0]) for v in vars_]
        ax.bar(np.arange(4) + (i - 1) * w, vals, w, label=SHORT[m], color=COL[m], alpha=.9)
    ax.set_xticks(np.arange(4)); ax.set_xticklabels(vars_)
    ax.set_title("Fixed-risk Winkler (physical)"); ax.grid(axis="y", alpha=.25)
    # (3) dimensionless normalized Winkler over all 6 models
    ax = axes[2]
    vals = []
    for m in ORDER:
        r = sub[(sub.model == m)]
        vals.append(float(r.norm_fixed_winkler_mean.values[0]) if len(r) else np.nan)
    _bar(ax, np.array(vals), np.zeros(len(vals)), [COL[m] for m in ORDER], [SHORT[m] for m in ORDER])
    ax.set_title("Dimensionless normalized Fixed-risk Winkler")
    fig.suptitle("Fair calibration: 2021 calibration -> causal Global Scaled-ACI on 2022-2023", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, .93])
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)
