# -*- coding: utf-8 -*-
"""批次1.5 四张出版级图表（300 DPI）。"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 8, "axes.unicode_minus": False})

ABL = ["STG-NoRel", "STG-LocRel-Only", "STG-SynRel-Only", "GeoSynSTG(DualRel)"]
ABL_SHORT = {"STG-NoRel": "NoRel", "STG-LocRel-Only": "LocRel-Only",
             "STG-SynRel-Only": "SynRel-Only", "GeoSynSTG(DualRel)": "DualRel"}
ABL_COL = {"STG-NoRel": "#8c8c8c", "STG-LocRel-Only": "#4c72b0",
           "STG-SynRel-Only": "#dd8452", "GeoSynSTG(DualRel)": "#c44e52"}
RINGS = ["Healthy_1Hop", "Healthy_2Hop", "Healthy_Remote_ge3Hop"]
RING_LAB = {"Healthy_1Hop": "1-Hop", "Healthy_2Hop": "2-Hop",
            "Healthy_Remote_ge3Hop": "Remote (\u22653-Hop)"}

MAIN = ["GeoSynSTG(DualRel)", "GraphWaveNet-Prob", "GWNet-NoAdp", "Corrformer-Prob",
        "S2Transformer-Prob", "HD-TTS-Prob", "PhysicsFormer-Prob",
        "SpecSpatial-TF(b1-S2)", "STGCN-Prob", "PatchTST-Prob"]
MAIN_SHORT = {"GeoSynSTG(DualRel)": "DualRel(STG)", "GraphWaveNet-Prob": "GWNet",
              "GWNet-NoAdp": "GWNet-NoAdp", "Corrformer-Prob": "Corrformer",
              "S2Transformer-Prob": "S2-TF'26", "HD-TTS-Prob": "HD-TTS'24",
              "PhysicsFormer-Prob": "PhysFormer'26", "SpecSpatial-TF(b1-S2)": "SpecSpatial",
              "STGCN-Prob": "STGCN", "PatchTST-Prob": "PatchTST"}
MC = dict(zip(MAIN, ["#c44e52", "#da8bc3", "#8c6d31", "#7f7f7f", "#55a868",
                     "#4c72b0", "#8172b3", "#937860", "#ccb974", "#64b5cd"]))

OUT_MODELS = ["GeoSynSTG(DualRel)", "HD-TTS-Prob", "S2Transformer-Prob",
              "PhysicsFormer-Prob", "GraphWaveNet-Prob", "Corrformer-Prob"]


def _bars(ax, groups, series, colors, labels, ff="%.3f", rot=15, w=0.8):
    n = len(series)
    width = w / n
    x = np.arange(len(groups))
    for i, (lab, vals) in enumerate(series.items()):
        ax.bar(x + (i - (n - 1) / 2) * width, vals, width, color=colors[i], label=labels[i],
               alpha=.92, edgecolor="white", linewidth=.4)
    ax.set_xticks(x); ax.set_xticklabels(groups, rotation=rot, ha="right")
    ax.grid(axis="y", alpha=.25)


def fig1_rings(g, path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for c, v in enumerate(["TMP", "WSPD", "SLP"]):
        ax = axes[c]
        series = {}
        for m in ABL:
            vals = []
            for r in RINGS:
                row = g[(g.model == m) & (g.variable == v) & (g.ring == r) & (g.block == "Mean3")]
                vals.append(float(row.dCRPS.values[0]) if len(row) else np.nan)
            series[m] = vals
        _bars(ax, [RING_LAB[r] for r in RINGS], series, [ABL_COL[m] for m in ABL],
              [ABL_SHORT[m] for m in ABL], ff="%.3f")
        ax.set_title(f"{v} \u00b7 Regional-25% mean dCRPS")
        if c == 0:
            ax.set_ylabel("dCRPS (stress - clean)")
            ax.legend(fontsize=6.5, frameon=False, ncol=2)
    fig.suptitle("2\u00d72 reliability ablation under contiguous 25-station regional outage "
                 "(mean of West/Central/East blocks, 3 seeds)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, .93])
    fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)


def fig2_clean(f, pl, path):
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.6))
    for c, (met, ff) in enumerate([("CRPS", "%.3f"), ("twCRPS95", "%.4f")]):
        ax = axes[c]
        series, labels, colors = {}, [], []
        for m in MAIN:
            vals = []
            for v in ["TMP", "WSPD", "SLP", "WB"]:
                row = f[(f.model == m) & (f.variable == v)]
                vals.append(float(row[f"{met}_mean"].values[0]) if len(row) else np.nan)
            series[m] = vals; labels.append(MAIN_SHORT[m]); colors.append(MC[m])
        _bars(ax, ["TMP", "WSPD", "SLP", "WB"], series, colors, labels, ff=ff, rot=0)
        ax.set_title(f"Clean {met}")
        if c == 0:
            ax.legend(fontsize=5.2, ncol=2, frameon=False, loc="upper left")
    ax = axes[2]
    for m in MAIN:
        lat = float(f[f.model == m].latency_ms_mean.values[0])
        mean_crps = float(np.nanmean([f[(f.model == m) & (f.variable == v)].CRPS_mean.values[0]
                                      for v in ["TMP", "WSPD", "SLP", "WB"]]))
        ax.scatter(lat, mean_crps, s=70, color=MC[m], edgecolor="k", linewidth=.4, zorder=3)
        ax.annotate(MAIN_SHORT[m], (lat, mean_crps), fontsize=6, xytext=(4, 3),
                    textcoords="offset points")
    ax.set_xlabel("inference latency (ms / batch=128)")
    ax.set_ylabel("mean CRPS (4 vars)")
    ax.set_title("Accuracy vs latency")
    ax.grid(alpha=.25)
    fig.suptitle("2022-2023 Clean test: GeoSynSTG(DualRel) vs 2024-2026 SOTA baselines "
                 "(3 seeds, mean)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, .93])
    fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)


def fig3_outage(rdf, gdf, path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    groups = ["Random All-100", "Random Outage-30", "Random Healthy-70",
              "Regional 1-Hop", "Regional Remote"]
    for c, v in enumerate(["TMP", "WSPD", "SLP"]):
        ax = axes[c]
        x = np.arange(len(groups)); n = len(OUT_MODELS); w = .8 / n
        for i, m in enumerate(OUT_MODELS):
            vals = []
            for sub in ["All-100", "Outage-30", "Healthy-70"]:
                row = rdf[(rdf.model == m) & (rdf.variable == v) & (rdf.subset == sub)]
                vals.append(float(row.CRPS_stress.values[0]) if len(row) else np.nan)
            for r in ["Healthy_1Hop", "Healthy_Remote_ge3Hop"]:
                row = gdf[(gdf.model == m) & (gdf.variable == v) & (gdf.ring == r) &
                          (gdf.block == "Mean3")]
                vals.append(float(row.CRPS_stress.values[0]) if len(row) else np.nan)
            ax.bar(x + (i - (n - 1) / 2) * w, vals, w, color=MC[m], alpha=.92,
                   edgecolor="white", linewidth=.4, label=MAIN_SHORT[m])
        ax.set_xticks(x); ax.set_xticklabels(groups, rotation=18, ha="right", fontsize=7)
        ax.set_title(f"{v} stress CRPS"); ax.grid(axis="y", alpha=.25)
        if c == 0:
            ax.set_ylabel("CRPS"); ax.legend(fontsize=5.5, ncol=2, frameon=False)
    fig.suptitle("Outage robustness: Random-30% vs contiguous Regional-25% "
                 "(topological hop rings, 3 seeds)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, .93])
    fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)


def fig4_motivation(s, npz_path, path):
    z = np.load(npz_path)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    s = s.copy()
    s["mid"] = s.bin.str.split("-").str[0].astype(float) + 75
    vcol = {"TMP": "#4c72b0", "WSPD": "#dd8452", "SLP": "#55a868"}
    for v in ["TMP", "WSPD", "SLP"]:
        d0 = s[(s.lag == 0) & (s.direction == "all") & (s.variable == v)].groupby("mid").corr_mean.mean()
        ax.plot(d0.index, d0.values, "--", lw=1.0, color=vcol[v], alpha=.65, label=f"{v} lag=0h")
    for v in ["TMP", "WSPD", "SLP"]:
        d = s[(s.lag == 12) & (s.direction == "all") & (s.variable == v)].groupby("mid").corr_mean.mean()
        ax.plot(d.index, d.values, "-o", ms=3, lw=1.6, color=vcol[v], label=f"{v} lag=12h")
    ax.set_xlabel("distance (km)"); ax.set_ylabel("de-seasonalized correlation")
    ax.set_title("(a) Train-only (2014-2021) space-lag correlation")
    ax.grid(alpha=.25); ax.legend(fontsize=6.5, ncol=2, frameon=False)

    ax = axes[1]
    lat, lon, anchor = z["lat"], z["lon"], z["anchor"]
    tgt = int(z["storm_target"]); Ain = z["storm_Ain"]; Aout = z["storm_Aout"]
    ax.scatter(lon, lat, s=6, c="#bbbbbb", alpha=.7, zorder=2)
    ax.scatter(anchor[:, 1], anchor[:, 0], s=50, marker="s", c="#2b6cb0",
               edgecolor="white", linewidth=.6, zorder=4, label="16 supernodes")
    ax.scatter(lon[tgt], lat[tgt], s=150, marker="*", c="#c53030", edgecolor="k",
               linewidth=.5, zorder=6, label="target station")
    w = Aout[tgt].astype(float); w = w / max(w.max(), 1e-9)
    for m in range(len(anchor)):
        ax.plot([anchor[m, 1], lon[tgt]], [anchor[m, 0], lat[tgt]], color="#c53030",
                alpha=.12 + .75 * w[m], lw=.5 + 3 * w[m], zorder=3)
    sc = ax.scatter(anchor[:, 1], anchor[:, 0], s=40 + 220 * w, c=Ain[:, tgt],
                    cmap="viridis", edgecolor="white", linewidth=.5, zorder=5)
    plt.colorbar(sc, ax=ax, fraction=.045, pad=.02, label="Station\u2192Super weight")
    h = int(z["storm_h"])
    ts = str(pd.Timestamp("2014-01-01") + pd.Timedelta(hours=h))
    ax.set_title(f"(b) Deepest storm {ts} SLP={float(z['storm_value']):.1f} hPa (fixed LastSkip)")
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude"); ax.grid(alpha=.2)
    ax.legend(fontsize=6, frameon=False, loc="lower left")
    fig.suptitle("Clean motivation (train-only, zero test leakage) and corrected extreme-case attention",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, .93])
    fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)
