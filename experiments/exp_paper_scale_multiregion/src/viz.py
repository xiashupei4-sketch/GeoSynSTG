# -*- coding: utf-8 -*-
"""批次2 出版级图表：大域帕累托 / 三洲复现 / 未见站归纳 / 高缺测 + 跨洲迁移。"""
import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 8, "axes.unicode_minus": False, "figure.dpi": 150})

ORDER = ["M16-GeoSynSTG", "M25-GeoSynSTG", "M16-FreeSuper", "G1-LocalGAT", "PatchTST-Prob",
         "iTransformer-Prob", "GWNet-NoAdp", "GraphWaveNet-Prob", "G2-GlobalGeo"]
SHORT = {"M16-GeoSynSTG": "M16-GeoSyn", "M25-GeoSynSTG": "M25-GeoSyn", "M16-FreeSuper": "M16-Free",
         "G1-LocalGAT": "G1-LocalGAT", "PatchTST-Prob": "PatchTST", "iTransformer-Prob": "iTrans",
         "GWNet-NoAdp": "GWNet-NoAdp", "GraphWaveNet-Prob": "GWNet", "G2-GlobalGeo": "G2-GlobalGeo"}
COL = {"M16-GeoSynSTG": "#2e7d32", "M25-GeoSynSTG": "#66bb6a", "M16-FreeSuper": "#9ccc65",
       "G1-LocalGAT": "#4c72b0", "PatchTST-Prob": "#8c8c8c", "iTransformer-Prob": "#b08968",
       "GWNet-NoAdp": "#e6a23c", "GraphWaveNet-Prob": "#c44e52", "G2-GlobalGeo": "#7b1fa2"}
REGCOL = {"NA-Large": "#c44e52", "EU-Full": "#4c72b0", "EA-Full": "#55a868"}


def _lab(ax, bars, vals, errs, ff="%.3f", rot=0):
    lo, hi = np.nanmin(vals), np.nanmax(vals)
    span = hi - lo + 1e-9
    ax.set_ylim(max(0, lo - .32 * span), hi + .42 * span)
    for b, v, e in zip(bars, vals, errs):
        if np.isfinite(v):
            ax.text(b.get_x() + b.get_width() / 2, v + (e if np.isfinite(e) else 0) + .02 * span,
                    ff % v, ha="center", va="bottom", fontsize=5.0, rotation=rot)


def fig1(main, eff, path):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
    for ax, var, ycol, xcol, xlab in [
            (axes[0], "TMP", "CRPS_mean", "train_peak_mem_GB", "training peak GPU memory (GB)"),
            (axes[1], "SLP", "CRPS_mean", "infer_step_ms", "inference step latency (ms, bs=16)")]:
        pts = []
        for m in ORDER:
            r = eff[eff.model == m]
            v = main[(main.model == m) & (main.variable == var)]
            if not len(r) or not len(v):
                continue
            x = float(r[xcol].values[0]); y = float(v[ycol].values[0])
            if not (np.isfinite(x) and np.isfinite(y)):
                continue
            pts.append((m, x, y))
        xs = [p[1] for p in pts]; ys = [p[2] for p in pts]
        xspan = max(xs) - min(xs) + 1e-9
        yspan = max(ys) - min(ys) + 1e-9
        placed = []
        for m, x, y in sorted(pts, key=lambda p: p[2]):
            ax.scatter(x, y, s=150 if m.startswith(("M16-GeoSyn", "G2")) else 80,
                       c=COL.get(m, "#555"), marker="*" if m.startswith("M16-GeoSyn") else "o",
                       edgecolor="white", linewidth=.7, zorder=3)
            ox, oy = 6, 8
            for cand in [(6, 8), (6, -13), (-62, 8), (-62, -13), (6, 20), (-62, 20), (6, -26)]:
                lx = x + cand[0] / 260.0 * xspan
                ly = y + cand[1] / 260.0 * yspan
                if all(abs(lx - px) > 0.10 * xspan or abs(ly - py) > 0.055 * yspan
                       for px, py in placed):
                    ox, oy = cand
                    break
            placed.append((x + ox / 260.0 * xspan, y + oy / 260.0 * yspan))
            ax.annotate(SHORT.get(m, m), (x, y), xytext=(ox, oy), textcoords="offset points",
                        fontsize=6.0, color=COL.get(m, "#333"))
        if pts:
            ax.set_xlim(min(xs) * 0.85, max(xs) * 1.18)
            ax.set_ylim(min(ys) * 0.965, max(ys) * 1.045)
        ax.set_xlabel(xlab)
        ax.set_ylabel(f"{var} CRPS (physical units)")
        ax.grid(alpha=.25)
        ax.set_title(f"{var}: accuracy vs resource (lower-left is better)", fontsize=9.5)
    fig.suptitle("NA-Large (N=557): accuracy–resource Pareto frontier on a single RTX 4090 (24GB)\n"
                 "Measured training/inference peak memory and step latency, BF16, bs=16",
                 fontsize=10.5)
    fig.tight_layout(rect=[0, 0, 1, .90])
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def fig2(na, eu, ea, path):
    frames = {"NA-Large": na, "EU-Full": eu, "EA-Full": ea}
    vars_ = ["TMP", "WSPD", "SLP"]
    present = [m for m in ORDER if any(len(f[(f.model == m)]) for f in frames.values())]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    for c, v in enumerate(vars_):
        ax = axes[c]
        w = .8 / 3
        allv = []
        for j, (reg, f) in enumerate(frames.items()):
            vals, errs = [], []
            for m in present:
                r = f[(f.model == m) & (f.variable == v)]
                vals.append(float(r.CRPS_mean.values[0]) if len(r) else np.nan)
                errs.append(float(r.CRPS_std.values[0]) if len(r) else 0.0)
            vals = np.array(vals); errs = np.nan_to_num(np.array(errs))
            allv += [x for x in vals if np.isfinite(x)]
            x = np.arange(len(present)) + (j - 1) * w
            bars = ax.bar(x, vals, w, yerr=errs, capsize=2, color=REGCOL[reg], alpha=.92,
                          edgecolor="white", linewidth=.4, label=reg)
            for b, vv in zip(bars, vals):
                if np.isfinite(vv):
                    ax.text(b.get_x() + b.get_width() / 2, vv * 1.004, "%.2f" % vv,
                            ha="center", va="bottom", fontsize=4.6, rotation=90)
        ax.set_xticks(np.arange(len(present)))
        ax.set_xticklabels([SHORT.get(m, m) for m in present], rotation=28, ha="right", fontsize=6.3)
        ax.set_ylabel(f"{v} CRPS")
        ax.set_title(f"{v} · mean±std over 3 seeds", fontsize=9.5)
        ax.grid(axis="y", alpha=.25)
        if allv:
            lo, hi = np.nanmin(allv), np.nanmax(allv)
            ax.set_ylim(max(0, lo - .4 * (hi - lo)), hi + .55 * (hi - lo))
        if c == 0:
            ax.legend(fontsize=6.5, frameon=False, ncol=1, loc="upper left")
    fig.suptitle("Pre-registered multi-region replication: NA-Large / EU-Full / EA-Full "
                 "trained & tested independently (2022-2023)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, .92])
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def fig3(ind, split_path, na_npz, eu_npz, path):
    fig = plt.figure(figsize=(14.2, 9.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])
    split = json.load(open(split_path)) if os.path.exists(split_path) else {}
    for j, (region, npz, title) in enumerate([("na_large", na_npz, "NA-Large"),
                                              ("eu_full", eu_npz, "EU-Full")]):
        ax = fig.add_subplot(gs[0, j])
        z = np.load(npz, allow_pickle=True)
        lat, lon = z["lat"], z["lon"]
        if region in split:
            seen = np.array(split[region]["seen"]); un = np.array(split[region]["unseen"])
            ax.scatter(lon[seen], lat[seen], s=6, c="#4c72b0", alpha=.65, label=f"seen 80% (n={len(seen)})")
            ax.scatter(lon[un], lat[un], s=26, marker="*", c="#c53030", edgecolor="white",
                       linewidth=.3, label=f"unseen 20% (n={len(un)})", zorder=4)
        ax.set_title(f"({'a' if j==0 else 'b'}) {title}: 80/20 station split", fontsize=9.5)
        ax.set_xlabel("longitude"); ax.set_ylabel("latitude"); ax.grid(alpha=.2)
        ax.legend(fontsize=6.2, frameon=False, loc="lower left")

    def bars(varname, cal, row, gscol, tag):
        ax = fig.add_subplot(gs[row, gscol])
        d = ind[(ind.caliper == cal) & (ind.variable == varname)]
        models = [m for m in ["M16-GeoSynSTG", "M16-FreeSuper", "G1-LocalGAT", "PatchTST-Prob",
                              "GWNet-NoAdp"] if len(d[d.model == m])]
        w = .8 / 2
        allv = []
        for j, reg in enumerate(["na_large", "eu_full"]):
            vals, errs = [], []
            for m in models:
                r = d[(d.region == reg) & (d.model == m)]
                vals.append(float(r.CRPS_mean.values[0]) if len(r) else np.nan)
                errs.append(float(r.CRPS_std.values[0]) if len(r) else 0.0)
            vals = np.array(vals); errs = np.nan_to_num(np.array(errs))
            allv += [x for x in vals if np.isfinite(x)]
            xa = np.arange(len(models)) + (j - .5) * w
            bars_ = ax.bar(xa, vals, w, yerr=errs, capsize=2,
                           color=REGCOL["NA-Large" if reg == "na_large" else "EU-Full"],
                           alpha=.92, edgecolor="white", linewidth=.4,
                           label="NA-Large" if reg == "na_large" else "EU-Full")
            for b, vv in zip(bars_, vals):
                if np.isfinite(vv):
                    ax.text(b.get_x() + b.get_width() / 2, vv * 1.005, "%.2f" % vv,
                            ha="center", va="bottom", fontsize=4.6, rotation=90)
        ax.set_xticks(np.arange(len(models)))
        ax.set_xticklabels([SHORT.get(m, m) for m in models], rotation=26, ha="right", fontsize=6.3)
        ax.set_ylabel("unseen-20% TMP CRPS")
        ax.set_title(tag, fontsize=9.5)
        ax.grid(axis="y", alpha=.25)
        if allv:
            lo, hi = np.nanmin(allv), np.nanmax(allv)
            ax.set_ylim(max(0, lo - .4 * (hi - lo)), hi + .6 * (hi - lo))
        ax.legend(fontsize=6.2, frameon=False)

    bars("TMP", "Cold-StartIDW", 1, 0, "(c) Cold-Start IDW (no station history)")
    bars("TMP", "Warm-Stats", 1, 1, "(d) Warm-Stats unseen (own history, zero-shot)")
    fig.text(0.012, 0.012,
             "Inductive protocol: strict 80/20 station split (rng=0); all normalisation from seen stations only; "
             "Cold-Start IDW = k=8 nearest SEEN stations, w=1/(d+10); Warm-Stats = unseen own 2014-2020 stats; "
             "both zero-shot (no fine-tuning);\nmetrics & 7/14/28-day bootstrap computed ONLY on the unseen 20% slice. "
             "GraphWaveNet-Prob = N/A (transductive fixed station IDs E1/E2), excluded.",
             fontsize=7.0, va="bottom", ha="left")
    fig.suptitle("Zero-shot inductive generalisation to 20% unseen stations "
                 "(error bars = 3-seed std)", fontsize=11)
    fig.tight_layout(rect=[0, .075, 1, .94])
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def fig4(low, trf, path):
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 4.9))
    ax = axes[0]
    if len(low):
        d = low[low.variable == "TMP"].sort_values("CRPS_mean")
        vals = d.CRPS_mean.values; errs = np.nan_to_num(d.CRPS_std.values)
        cols = [COL.get(m, "#777") for m in d.model]
        b = ax.bar(np.arange(len(d)), vals, .62, yerr=errs, capsize=2.5, color=cols,
                   edgecolor="white", linewidth=.4)
        ax.set_xticks(np.arange(len(d)))
        ax.set_xticklabels([SHORT.get(m, m) for m in d.model], rotation=25, ha="right", fontsize=6.8)
        _lab(ax, b, vals, errs, "%.3f", rot=90)
    ax.set_ylabel("TMP CRPS"); ax.set_title("(a) EU-LowObs: real sparse network "
                                            "(train-period 50%-85% coverage)", fontsize=9.5)
    ax.grid(axis="y", alpha=.25)

    ax = axes[1]
    if len(trf):
        d = trf[trf.variable == "TMP"].copy()
        d["name"] = [x.replace(" (NA->EU)", "→EU").replace(" (NA->EA)", "→EA")
                     for x in d.model]
        labels = list(dict.fromkeys(d.name.tolist()))
        vals, errs, cols = [], [], []
        for nm in labels:
            r = d[d.name == nm]
            vals.append(float(r.CRPS_mean.mean()))
            errs.append(float(r.CRPS_std.fillna(0).mean()))
            cols.append("#7b1fa2" if "Climatology" in nm else "#4c72b0")
        b = ax.bar(np.arange(len(labels)), vals, .62, yerr=errs, capsize=2.5, color=cols,
                   edgecolor="white", linewidth=.4)
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=6.5)
        _lab(ax, b, vals, errs, "%.3f", rot=90)
    ax.set_ylabel("TMP CRPS")
    ax.set_title("(b) Cross-continent zero-shot: NA-Large → EU / EA (no fine-tuning)", fontsize=9.5)
    ax.grid(axis="y", alpha=.25)
    fig.suptitle("Real sparse-observation cohort & cross-continent physical transferability audit",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, .92])
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)
