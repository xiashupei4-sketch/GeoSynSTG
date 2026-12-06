# -*- coding: utf-8 -*-
"""批次1 出版级图表：主对比 / 三口径断报 / 空间-滞后相关 / 机理可解释性。"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 8, "axes.unicode_minus": False, "figure.dpi": 150})

ORDER = ["GeoSynSTG", "PatchTST-Prob", "LSTM-Prob", "iTransformer-Prob", "TimeMixer-Prob",
         "STGCN-Prob", "GraphWaveNet-Prob", "GWNet-NoAdp", "Corrformer-Prob", "S2Transformer-Prob"]
SHORT = {"GeoSynSTG": "GeoSynSTG", "PatchTST-Prob": "PatchTST", "LSTM-Prob": "LSTM",
         "iTransformer-Prob": "iTrans", "TimeMixer-Prob": "TimeMixer", "STGCN-Prob": "STGCN",
         "GraphWaveNet-Prob": "GWNet", "GWNet-NoAdp": "GWNet-NoAdp",
         "Corrformer-Prob": "Corrformer", "S2Transformer-Prob": "S2Trans"}
COL = dict(zip(ORDER, ["#c44e52", "#4c72b0", "#dd8452", "#55a868", "#8172b3",
                       "#937860", "#da8bc3", "#8c6d31", "#7f7f7f", "#ccb974"]))


def _bars(ax, vals, errs, labels, colors, rot=22, ff="%.4f"):
    x = np.arange(len(vals))
    bars = ax.bar(x, vals, yerr=errs, capsize=2.2, color=colors, alpha=.9,
                  edgecolor="white", linewidth=.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=rot, ha="right", fontsize=6.5)
    for b, v, e in zip(bars, vals, errs):
        if np.isfinite(v):
            ax.text(b.get_x() + b.get_width() / 2,
                    v + (e if np.isfinite(e) else 0) + 0.015 * (np.nanmax(vals) - np.nanmin(vals) + 1e-9),
                    ff % v, ha="center", va="bottom", fontsize=5.2, rotation=90)
    ax.grid(axis="y", alpha=.25)


def fig1(f, path):
    cols = ["TMP", "WSPD", "SLP", "WB"]
    rows = [("CRPS", "%.4f"), ("twCRPS95", "%.4f")]
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.4))
    for r, (m, ff) in enumerate(rows):
        for c, v in enumerate(cols):
            ax = axes[r, c]
            vals, errs = [], []
            for g in ORDER:
                row = f[(f.model == g) & (f.variable == v)]
                vals.append(float(row[f"{m}_mean"].values[0]) if len(row) else np.nan)
                errs.append(float(row[f"{m}_std"].values[0]) if len(row) else 0.0)
            errs = np.nan_to_num(np.array(errs))
            _bars(ax, np.array(vals), errs, [SHORT[g] for g in ORDER],
                  [COL[g] for g in ORDER], ff=ff)
            ax.set_title(f"{v} · {m}", fontsize=10)
            lo, hi = np.nanmin(vals), np.nanmax(vals)
            pad = .35 * (hi - lo + 1e-9)          # 加大顶部留白，柱顶数值不冲出图框
            ax.set_ylim(max(0, lo - .25 * (hi - lo + 1e-9)), hi + pad)
    fig.suptitle("Unified probabilistic framework: GeoSynSTG vs 9 external baselines "
                 "(2022-2023 test, mean±std over 3 seeds)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, .95])
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def fig2(o, path):
    models = ["GeoSynSTG", "PatchTST-Prob", "iTransformer-Prob",
              "GraphWaveNet-Prob", "GWNet-NoAdp", "Corrformer-Prob"]
    vars_ = ["TMP", "WSPD", "SLP"]
    scen = ["Clean", "All-100", "Outage-30", "Healthy-70"]
    w = .8 / len(models)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for c, v in enumerate(vars_):
        ax = axes[c]
        for i, m in enumerate(models):
            vals = []
            for s in scen:
                if s == "Clean":
                    vals.append(float(o[(o.model == m) & (o.variable == v) &
                                        (o.subset == "All-100")].CRPS_clean.values[0]))
                elif s == "All-100":
                    vals.append(float(o[(o.model == m) & (o.variable == v) &
                                        (o.subset == "All-100")].CRPS_stress.values[0]))
                else:
                    vals.append(float(o[(o.model == m) & (o.variable == v) &
                                        (o.subset == s)].CRPS_stress.values[0]))
            ax.bar(np.arange(4) + (i - 2.5) * w, vals, w, label=SHORT[m], color=COL[m],
                   alpha=.9, edgecolor="white", linewidth=.4)
        ax.set_xticks(np.arange(4)); ax.set_xticklabels(scen, fontsize=7.5)
        ax.set_title(f"{v} · CRPS"); ax.grid(axis="y", alpha=.25)
        if c == 0:
            ax.set_ylabel("CRPS (physical units)")
            ax.legend(fontsize=6.5, frameon=False, ncol=2)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi * 1.15)
    fig.suptitle("30% station outage stress test: All-100 / Outage-30 / Healthy-70 "
                 "(frozen last-12h causal LOCF)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, .93])
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def fig3(s, path):
    s = s.copy()
    s["lo"] = s.bin.str.split("-").str[0].astype(float)
    s["hi"] = s.bin.str.split("-").str[1].str.replace("km", "").astype(float)
    s["mid"] = (s.lo + s.hi) / 2
    fig = plt.figure(figsize=(15, 4.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1])
    ax = fig.add_subplot(gs[0, 0])
    vcol = {"TMP": "#4c72b0", "WSPD": "#dd8452", "SLP": "#55a868"}
    for v in ["TMP", "WSPD", "SLP"]:
        d0 = s[(s.lag == 0) & (s.direction == "all") & (s.variable == v)] \
            .groupby("mid").corr_mean.mean()
        ax.plot(d0.index, d0.values, ls="--", lw=1.0, color=vcol[v], alpha=.65,
                label=f"{v} lag=0h")
    for v in ["TMP", "WSPD", "SLP"]:
        d = s[(s.lag == 12) & (s.direction == "all") & (s.variable == v)] \
            .groupby("mid").corr_mean.mean()
        ax.plot(d.index, d.values, marker="o", ms=3, lw=1.7, color=vcol[v],
                label=f"{v} lag=12h")
    ax.set_xlabel("distance (km)"); ax.set_ylabel("de-seasonalized correlation")
    ax.set_title("Distance decay: lag=0h (dashed) vs lag=12h (solid)")
    ax.grid(alpha=.25); ax.legend(fontsize=6, ncol=2, frameon=False)
    for j, lag in enumerate([12, 24]):
        ax2 = fig.add_subplot(gs[0, j + 1])
        d = s[(s.lag == lag) & (s.direction != "all")]
        vars_ = ["TMP", "WSPD", "SLP"]
        x = np.arange(3)
        for k, (nm, lab, col) in enumerate([("upstream_west", "Upstream (west)", "#4c72b0"),
                                            ("downstream_east", "Downstream (east)", "#c44e52")]):
            vals = [float(d[(d.variable == v) & (d.direction == nm)].corr_mean.mean()) for v in vars_]
            ax2.bar(x + (k - .5) * .36, vals, .36, label=lab, color=col, alpha=.9)
        ax2.set_xticks(x); ax2.set_xticklabels(vars_)
        ax2.axhline(0, color="k", lw=.8)
        ax2.set_title(f"Upstream vs downstream · lag={lag}h")
        ax2.grid(axis="y", alpha=.25)
        if j == 0:
            ax2.legend(fontsize=7, frameon=False)
    fig.suptitle("Empirical space-lag correlation after removing (month, hour) climatology "
                 "(MASK==1 observations only)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, .93])
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def _geo_curves(pdf):
    curves = {}
    for stage in ["Station->Super", "Super->Station"]:
        d = pdf[pdf["stage"] == stage]
        dd = np.linspace(0, 2000, 200)
        lines = []
        for h in range(1, 5):
            a = float(d[(d["param"] == "alpha") & (d["head"] == h)]["value"].values[0])
            L = float(d[(d["param"] == "L_km") & (d["head"] == h)]["value"].values[0])
            lines.append(-a * np.log1p(dd / max(L, 1.0)))
        curves[stage] = (dd, lines)
    return curves


def _map(ax, z, key_in, key_out, target, title):
    lat, lon, anchor = z["lat"], z["lon"], z["anchor"]
    Ain = z[key_in]        # [M,N]
    Aout = z[key_out]      # [N,M]
    ax.scatter(lon, lat, s=6, c="#bbbbbb", alpha=.7, zorder=2)
    ax.scatter(anchor[:, 1], anchor[:, 0], s=46, marker="s", c="#2b6cb0",
               edgecolor="white", linewidth=.6, zorder=4, label="16 geo supernodes")
    ax.scatter(lon[target], lat[target], s=130, marker="*", c="#c53030",
               edgecolor="k", linewidth=.5, zorder=6, label="target station")
    w = Aout[target].astype(float)
    w = w / max(w.max(), 1e-9)
    for m in range(len(anchor)):
        ax.plot([anchor[m, 1], lon[target]], [anchor[m, 0], lat[target]],
                color="#c53030", alpha=0.15 + 0.75 * w[m], lw=0.5 + 3.0 * w[m], zorder=3)
    sc = ax.scatter(anchor[:, 1], anchor[:, 0], s=40 + 220 * w, c=Ain[:, target],
                    cmap="viridis", edgecolor="white", linewidth=.5, zorder=5)
    plt.colorbar(sc, ax=ax, fraction=.04, pad=.02, label="Station→Super weight")
    top = np.argsort(-w)[:3]
    for m in top:
        ax.annotate(f"M{m}", (anchor[m, 1], anchor[m, 0]), fontsize=6,
                    xytext=(3, 3), textcoords="offset points")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude"); ax.grid(alpha=.2)
    ax.legend(fontsize=6, loc="lower left", frameon=False)


def fig4(g, pdf, npz_path, path):
    z = np.load(npz_path)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    ax = axes[0, 0]
    vars_ = list(g.variable)
    x = np.arange(len(vars_)); w = .38
    ax.bar(x - w / 2, g.mean_normal.values, w, label="Normal", color="#4c72b0", alpha=.9)
    ax.bar(x + w / 2, g.mean_extreme.values, w, label="Extreme (>P95 / <P05)",
           color="#c44e52", alpha=.9)
    ax.set_xticks(x); ax.set_xticklabels(vars_)
    ax.set_ylabel("mean gate value"); ax.set_title("(a) Variable-wise residual gate: normal vs extreme")
    ax.grid(axis="y", alpha=.25); ax.legend(fontsize=7, frameon=False)

    ax = axes[0, 1]
    cur = _geo_curves(pdf)
    for stage, ls in [("Station->Super", "-"), ("Super->Station", "--")]:
        dd, lines = cur[stage]
        for h, ln in enumerate(lines):
            ax.plot(dd, ln, ls, lw=1.2, label=f"{stage} h{h+1}")
    ax.set_xlabel("distance (km)"); ax.set_ylabel("log-distance bias  -softplus(a)·log(1+d/L)")
    ax.set_title("(b) Learned multi-head geographic decay")
    ax.grid(alpha=.25); ax.legend(fontsize=5.5, ncol=2, frameon=False)

    _map(axes[1, 0], z, "storm_Ain", "storm_Aout", int(z["storm_target"]),
         f"(c) Deepest storm: {pd.Timestamp('2014-01-01') + pd.Timedelta(hours=int(z['storm_h']))}"
         f"  SLP={float(z['storm_value']):.1f} hPa")
    _map(axes[1, 1], z, "heat_Ain", "heat_Aout", int(z["heat_target"]),
         f"(d) Strongest heatwave: {pd.Timestamp('2014-01-01') + pd.Timedelta(hours=int(z['heat_h']))}"
         f"  TMP={float(z['heat_value']):.1f} °C")
    fig.suptitle("GeoSynSTG physical interpretability: gates, learned geographic scales, "
                 "and real extreme-event supernode→station attention", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, .95])
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)
