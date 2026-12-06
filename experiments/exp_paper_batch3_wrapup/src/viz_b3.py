# -*- coding: utf-8 -*-
"""批次3 两张出版级主图（300 DPI）。"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
os.makedirs(FIG, exist_ok=True)

C5 = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]


def _v(df, model, var, col):
    r = df[(df.model == model) & (df.variable == var)]
    return float(r[col].values[0]) if len(r) else np.nan


def fig1():
    main = pd.read_csv(os.path.join(RES, "era5_main.csv"))
    conf = pd.read_csv(os.path.join(RES, "era5_conformal.csv"))
    models = ["PatchTST-Prob", "G1-LocalGAT", "M16-FreeSuper", "M16-GeoSynSTG",
              "ConvNeXt-Prob"]
    vars_ = ["TMP", "WSPD", "WB", "SP"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    w = 0.16
    x = np.arange(len(vars_))
    for i, m in enumerate(models):
        vals = [_v(main, m, v, "CRPS_mean") for v in vars_]
        ax[0].bar(x + (i - 2) * w, vals, w, label=m, color=C5[i])
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(vars_)
    ax[0].set_ylabel("CRPS (2024-2025 blind test)")
    ax[0].set_title("(a) 20-yr ERA5-YRD unified CRPS")
    ax[0].legend(fontsize=7)
    ax[0].grid(axis="y", alpha=.3)

    for i, m in enumerate(models[:-1]):
        vals = []
        for v in ["TMP", "WSPD", "SP", "WB"]:
            a = _v(main, m, v, "CRPS_mean")
            b = _v(main, "ConvNeXt-Prob", v, "CRPS_mean")
            vals.append((a - b) / b * 100)
        ax[1].bar(np.arange(4) + (i - 1.5) * 0.15, vals, 0.15, label=m, color=C5[i])
    ax[1].axhline(0, color="k", lw=.8)
    ax[1].axhline(2.5, color="r", ls="--", lw=.8, label="+2.5% gate")
    ax[1].set_xticks(np.arange(4))
    ax[1].set_xticklabels(["TMP", "WSPD", "SP", "WB"])
    ax[1].set_ylabel("CRPS gap vs ConvNeXt-Prob (%)")
    ax[1].set_title("(b) Gap to 2D ConvNeXt")
    ax[1].legend(fontsize=7)
    ax[1].grid(axis="y", alpha=.3)

    sub = conf[conf.model == "M16-GeoSynSTG"]
    raws = [_v(sub[sub.method == "Raw"], "M16-GeoSynSTG", v, "coverage") for v in vars_]
    acis = [_v(sub[sub.method == "GlobalScaledACI"], "M16-GeoSynSTG", v, "coverage")
            for v in vars_]
    ax[2].bar(x - 0.18, raws, 0.36, label="Raw", color="#999999")
    ax[2].bar(x + 0.18, acis, 0.36, label="24h causal ACI", color="#C44E52")
    ax[2].axhline(0.9, color="k", ls="--", lw=.8)
    ax[2].axhspan(0.88, 0.92, color="g", alpha=.12, label="[0.88, 0.92]")
    ax[2].set_xticks(x)
    ax[2].set_xticklabels(vars_)
    ax[2].set_ylim(0.6, 1.0)
    ax[2].set_ylabel("coverage")
    ax[2].set_title("(c) Climate-shift blind calibration")
    ax[2].legend(fontsize=7)
    ax[2].grid(axis="y", alpha=.3)
    fig.tight_layout()
    p = os.path.join(FIG, "fig_b3_1_era5_unified_20yr.png")
    fig.savefig(p, dpi=300)
    plt.close(fig)
    return p


def fig2():
    clean = pd.read_csv(os.path.join(RES, "plugplay_clean.csv"))
    r30 = pd.read_csv(os.path.join(RES, "plugplay_random30.csv"))
    reg = pd.read_csv(os.path.join(RES, "plugplay_regional25.csv"))
    models = ["S2Transformer-Prob", "S2Transformer+Rel", "GraphWaveNet-Prob",
              "GWNet+Rel", "GeoSynSTG(DualRel)"]
    vars_ = ["TMP", "WSPD", "SLP"]
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8))
    w = 0.2
    x = np.arange(len(models))
    cvals, svals = [], []
    for m in models:
        c = np.mean([_v(clean, m, v, "CRPS_mean") for v in vars_])
        r = r30[(r30.model == m) & (r30.variable.isin(vars_)) &
                (r30.subset == "Healthy-70")]
        s = float(r.CRPS_stress.mean())
        cvals.append(c)
        svals.append(s)
    ax[0].bar(x - w / 2, cvals, w, label="Clean All-100", color="#4C72B0")
    ax[0].bar(x + w / 2, svals, w, label="Random-30% Healthy-70", color="#C44E52")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([m.replace("GraphWaveNet", "GWNet") for m in models],
                          rotation=18, fontsize=8)
    ax[0].set_ylabel("mean CRPS (TMP/WSPD/SLP)")
    ax[0].set_title("(a) Plug-and-play reliability: clean vs contaminated")
    ax[0].legend(fontsize=8)
    ax[0].grid(axis="y", alpha=.3)

    rings = ["Healthy_1Hop", "Healthy_2Hop", "Healthy_Remote_ge3Hop"]
    labels = ["1-Hop", "2-Hop", "Remote>=3Hop"]
    w2 = 0.15
    x2 = np.arange(len(rings))
    for i, m in enumerate(models):
        vals = []
        for rn in rings:
            r = reg[(reg.model == m) & (reg.variable.isin(vars_)) &
                    (reg.block == "Mean3") & (reg.ring == rn)]
            vals.append(float(r.dCRPS_pct.mean()))
        ax[1].bar(x2 + (i - 2) * w2, vals, w2, label=m, color=C5[i % len(C5)])
    ax[1].set_xticks(x2)
    ax[1].set_xticklabels(labels)
    ax[1].set_ylabel("dCRPS (%) after Regional-Block-25% outage")
    ax[1].set_title("(b) Contamination reduction across architecture-agnostic rings")
    ax[1].legend(fontsize=7)
    ax[1].grid(axis="y", alpha=.3)
    fig.tight_layout()
    p = os.path.join(FIG, "fig_b3_2_plugplay_reliability.png")
    fig.savefig(p, dpi=300)
    plt.close(fig)
    return p


if __name__ == "__main__":
    print(fig1())
    print(fig2())
