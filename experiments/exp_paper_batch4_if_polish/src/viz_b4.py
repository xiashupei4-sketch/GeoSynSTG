# -*- coding: utf-8 -*-
"""批次4 诊断汇总图（3 张 PNG，300 dpi，英文标签）。"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import discover_b4 as D

RES = os.path.join(D.ROOT, "results")
FIG = os.path.join(RES, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                     "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7})

C = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#17becf", "#7f7f7f"]


def _save(fig, name):
    p = os.path.join(FIG, name)
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("[VIZ]", p)
    return p


def _pct(g1, subset, dur=None, ratio=None):
    d = g1[g1.subset == subset]
    if dur is not None:
        d = d[d.duration_h == dur]
    if ratio is not None:
        d = d[np.isclose(d.ratio, ratio)]
    return d.groupby("model").dCRPS_pct.mean()


def fig1(a):
    g1 = a["grid1"]; g3 = a["grid3"]
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.6))
    for i, m in enumerate(["STG-NoRel", "GeoSynSTG(DualRel)", "S2Transformer-Prob",
                           "S2Transformer+Rel", "GraphWaveNet-Prob", "GWNet+Rel"]):
        v = []
        for dur in (3, 6, 12, 24):
            s = _pct(g1, "Healthy", dur=dur, ratio=0.30)
            v.append(float(s.get(m, np.nan)))
        ax[0].plot([3, 6, 12, 24], v, "o-", color=C[i], label=m, lw=1.2, ms=3)
    ax[0].set_xlabel("Outage duration (h)"); ax[0].set_ylabel("Healthy-70 dCRPS (%)")
    ax[0].set_title("(a) Duration sensitivity (ratio=30%)")
    ax[0].set_xticks([3, 6, 12, 24]); ax[0].grid(alpha=.3)
    for i, m in enumerate(["STG-NoRel", "GeoSynSTG(DualRel)", "S2Transformer-Prob",
                           "S2Transformer+Rel", "GraphWaveNet-Prob", "GWNet+Rel"]):
        v = []
        for r in (0.10, 0.30, 0.50):
            s = _pct(g1, "Healthy", dur=12, ratio=r)
            v.append(float(s.get(m, np.nan)))
        ax[1].plot([10, 30, 50], v, "s-", color=C[i], label=m, lw=1.2, ms=3)
    ax[1].set_xlabel("Outage ratio (%)"); ax[1].set_ylabel("Healthy-70 dCRPS (%)")
    ax[1].set_title("(b) Ratio sensitivity (dur=12h)")
    ax[1].set_xticks([10, 30, 50]); ax[1].grid(alpha=.3)
    styles = {"w12": "-", "w6": "--", "exp3": ":"}
    mdls = ["GeoSynSTG(DualRel)", "S2Transformer+Rel", "GWNet+Rel"]
    for i, m in enumerate(mdls):
        for j, rm in enumerate(("w12", "w6", "exp3")):
            d = g3[(g3.model == m) & (g3.subset == "Healthy-70") & (g3.rel_mode == rm) &
                   (g3.duration_h > 0)]
            v = [float(d[d.duration_h == x].dCRPS_pct.mean()) for x in (3, 6, 12)]
            ax[2].plot([3, 6, 12], v, styles[rm], color=C[i], marker="o", ms=3, lw=1.1,
                       label=f"{m} / {rm}")
    ax[2].set_xlabel("Outage duration (h)"); ax[2].set_ylabel("Healthy-70 dCRPS (%)")
    ax[2].set_title("(c) Reliability window response")
    ax[2].set_xticks([3, 6, 12]); ax[2].grid(alpha=.3)
    ax[2].legend(ncol=1, loc="upper left", framealpha=.75)
    ax[0].legend(loc="upper left", framealpha=.75)
    fig.tight_layout()
    return _save(fig, "fig_b4_1_na100_outage_sensitivity.png")


def fig2(a):
    ib = a["interaction"]; ip = a["per_seed"]; z = a["zeroshot"]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    d = ib[(ib.scenario == "Regional25") & (ib.variable == "TMP") & (ib.block == 14)]
    rings = ["Healthy_1Hop", "Healthy_2Hop", "Healthy_Remote_ge3Hop", "Healthy_All"]
    xs = np.arange(len(rings))
    for i, rn in enumerate(rings):
        row = d[d.subset == rn]
        if len(row) == 0:
            continue
        row = row.iloc[0]
        ax[0].errorbar(i, row.I_mean, yerr=[[row.I_mean - row.ci_lo], [row.ci_hi - row.I_mean]],
                       fmt="o", color=C[1], capsize=4, ms=5)
        ps = ip[(ip.scenario == "Regional25") & (ip.variable == "TMP") & (ip.subset == rn)]
        if len(ps):
            ax[0].scatter(np.full(len(ps), i) + np.linspace(-.12, .12, len(ps)),
                          ps.I_seed.values, s=16, color=C[0], zorder=3, label="per-seed" if i == 0 else None)
    ax[0].axhline(0, color="k", lw=.8, ls="--")
    ax[0].set_xticks(xs); ax[0].set_xticklabels(["1-Hop", "2-Hop", ">=3-Hop", "Healthy-All"])
    ax[0].set_ylabel("Interaction I (CRPS degradation units)")
    ax[0].set_title("(a) NA-100 2x2 interaction, TMP (95% joint bootstrap CI)")
    ax[0].grid(alpha=.3); ax[0].legend(loc="lower right")
    zz = z[(z.scenario == "Random30") & (z.subset == "Healthy-70")]
    zz = zz.groupby(["model", "variant"]).dCRPS.mean().reset_index()
    mdls = ["S2Transformer", "GraphWaveNet", "GeoSynSTG"]
    vars_ = ["Original", "ZeroShot-Frozen", "Retrained+Rel"]
    w = .25
    for i, m in enumerate(mdls):
        v = [float(zz[(zz.model == m) & (zz.variant == vv)].dCRPS.values[0])
             if len(zz[(zz.model == m) & (zz.variant == vv)]) else np.nan for vv in vars_]
        ax[1].bar(np.arange(3) + (i - 1) * w, v, w, color=C[i], label=m)
    ax[1].set_xticks(range(3)); ax[1].set_xticklabels(["Original", "Zero-Shot\nFrozen+Rel",
                                                      "Retrained\n+Rel"])
    ax[1].set_ylabel("Random-30 Healthy-70 dCRPS")
    ax[1].set_title("(b) Zero-shot plug-in vs retrained +Rel")
    ax[1].legend(); ax[1].grid(axis="y", alpha=.3)
    fig.tight_layout()
    return _save(fig, "fig_b4_2_interaction_and_zeroshot.png")


def fig3(b):
    fig, ax = plt.subplots(2, 2, figsize=(10.5, 7.0))
    nbr = b["nbr"]
    pairs = [("S2Transformer-Prob", "S2Transformer+Rel"),
             ("GraphWaveNet-Prob", "GWNet+Rel"),
             ("STG-NoRel", "GeoSynSTG(DualRel)")]
    labels, vals_sev, errs = [], [], []
    for base, rel in pairs:
        for m in (base, rel):
            d = nbr[(nbr.model == m) & (nbr.stratum == "SevereMissNbr")]
            if len(d):
                labels.append(m); vals_sev.append(d.CRPS.mean()); errs.append(d.CRPS.std())
    ax[0, 0].barh(range(len(labels)), vals_sev, xerr=np.nan_to_num(errs), color=C[:len(labels)],
                  alpha=.85)
    ax[0, 0].set_yticks(range(len(labels))); ax[0, 0].set_yticklabels(labels)
    ax[0, 0].set_xlabel("CRPS (SevereMissNbr, native missing)")
    ax[0, 0].set_title("(a) Real native missing neighbourhoods")
    ax[0, 0].grid(axis="x", alpha=.3)

    r = b["random30"]
    r = r[(r.subset == "Healthy-70")]
    rr = r.groupby("model").CRPS_stress.mean().sort_values()
    colors = ["#d62728" if ("Rel" in m and "NoRel" not in m) else "#4c72b0" for m in rr.index]
    colors = ["#ff7f0e" if m == "HD-TTS-Prob" else c for m, c in zip(rr.index, colors)]
    ax[0, 1].barh(range(len(rr)), rr.values, color=colors)
    ax[0, 1].set_yticks(range(len(rr))); ax[0, 1].set_yticklabels(rr.index)
    ax[0, 1].set_xlabel("CRPS (Random-30 Healthy-70)")
    ax[0, 1].set_title("(b) Controlled Random-30% outage")
    ax[0, 1].grid(axis="x", alpha=.3)

    ib = b["interaction"]
    rings = ["Healthy_1Hop", "Healthy_2Hop", "Healthy_Remote_ge3Hop", "Healthy_All"]
    d = ib[ib.block == 14]
    for i, rn in enumerate(rings):
        row = d[d.ring == rn]
        if len(row):
            row = row.iloc[0]
            ax[1, 0].errorbar(i, row.I_mean,
                              yerr=[[row.I_mean - row.ci_lo], [row.ci_hi - row.I_mean]],
                              fmt="o", color=C[1], capsize=4)
    ax[1, 0].axhline(0, color="k", lw=.8, ls="--")
    ax[1, 0].set_xticks(range(len(rings)))
    ax[1, 0].set_xticklabels(["1-Hop", "2-Hop", ">=3-Hop", "Healthy-All"])
    ax[1, 0].set_ylabel("Interaction I")
    ax[1, 0].set_title("(c) AQI-437 Regional-25% 2x2 synergy")
    ax[1, 0].grid(alpha=.3)

    ind = b.get("inductive")
    if ind is not None:
        s = ind["summary"]
        mdls = list(dict.fromkeys(s.model))
        x = np.arange(len(mdls)); w = .36
        for j, mode in enumerate(["Cold-Start-IDW", "Warm-Stats"]):
            v = [float(s[(s.model == m) & (s.stats_mode == mode)].CRPS.values[0])
                 if len(s[(s.model == m) & (s.stats_mode == mode)]) else np.nan for m in mdls]
            ax[1, 1].bar(x + (j - .5) * w, v, w, label=mode,
                         color=C[j], alpha=.9)
        ax[1, 1].set_xticks(x); ax[1, 1].set_xticklabels(mdls, rotation=20, ha="right")
        ax[1, 1].set_ylabel("CRPS on 20% unseen stations")
        ax[1, 1].set_title("(d) Inductive cold-start on unseen stations")
        ax[1, 1].legend(); ax[1, 1].grid(axis="y", alpha=.3)
    fig.tight_layout()
    return _save(fig, "fig_b4_3_aqi437_cross_domain.png")


def run(a=None, b=None):
    out = []
    if a is not None:
        out += [fig1(a), fig2(a)]
    if b is not None:
        out += [fig3(b)]
    return out
