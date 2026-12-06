# -*- coding: utf-8 -*-
"""批次5 · 4 张 300dpi 诊断核验图（英文标签，读最终 CSV 生成）。"""
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import discover_b5 as D  # noqa: E402

RES = D.RES
FIG = D.FIG
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                     "figure.dpi": 120, "savefig.dpi": 300})


def _save(fig, name):
    p = os.path.join(FIG, name)
    fig.tight_layout()
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p


def fig1_imputation():
    p = os.path.join(RES, "m1_imputation_counterfactual.csv")
    if not os.path.isfile(p):
        return None
    d = pd.read_csv(p)
    d = d[d.variable == "TMP"]
    schemes = ["LOCF", "ClimMean", "IDW-Local8(m=0)", "IDW-Global8(m=0)",
               "IDW-Global8(m=1)", "Frozen+Rel(LOCF)"]
    backs = [("stg", "STG-NoRel"), ("s2t", "S2Transformer"), ("gwnet", "GraphWaveNet")]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharey=False)
    for j, (scen, sub) in enumerate([("Random30", "Healthy-70"),
                                     ("Regional25", "Healthy_1Hop")]):
        for i, (bk, nm) in enumerate(backs):
            ax = axes[j, i]
            dd = d[(d.backbone == bk) & (d.scenario == scen) & (d.subset == sub)]
            vals = [float(dd[dd.scheme == s].CRPS_stress.mean())
                    if len(dd[dd.scheme == s]) else np.nan for s in schemes]
            ax.bar(range(len(schemes)), vals,
                   color=["#888", "#c9a", "#4a8", "#48c", "#26a", "#d44"])
            ax.set_xticks(range(len(schemes)))
            ax.set_xticklabels(["LOCF", "Clim", "L8", "G8(0)", "G8(1)", "Frozen"],
                               rotation=35, ha="right")
            ax.set_title(f"{nm}\n{scen} / {sub} (TMP)")
            ax.set_ylabel("CRPS (stress)")
            ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Fig B5-1  Imputation Counterfactual (TMP, 3 seeds mean)", fontsize=11)
    return _save(fig, "fig_b5_1_imputation_counterfactual.png")


def fig2_frozen2x2_eps():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    # 左：Property 1 理论 vs 实测 + 2×2
    p = os.path.join(RES, "m2_supernode_mass_audit.csv")
    if os.path.isfile(p):
        a = pd.read_csv(p)
        a = a[a.supernode >= 0]
        ax = axes[0]
        ax.scatter(a.P_B_prime_theory, a.P_B_prime_measured, s=14, c="#2a6",
                   label="16 supernodes")
        lim = [0, max(0.05, float(a.P_B_prime_theory.max()) * 1.1)]
        ax.plot(lim, lim, "k--", lw=0.8)
        ax.set_xlabel("P'_B theory (per-head exact rel)")
        ax.set_ylabel("P'_B measured")
        ax.set_title("Property 1: theory vs measured (Station→Super)")
        ax.legend()
        ax.grid(alpha=0.3)
    # 右：eps sweep
    p = os.path.join(RES, "m3_eps_sweep_mean3.csv")
    if os.path.isfile(p):
        e = pd.read_csv(p)
        ax = axes[1]
        e = e[e.backbone == "stg"]
        xs = {"1e-06": 1e-6, "0.005": 0.005, "0.01": 0.01, "0.02": 0.02, "0.05": 0.05,
              "0.1": 0.1, "0.2": 0.2, "0.5": 0.5, "1": 1.0, "inf": 100.0}
        for scen, c in [("Random30-3h-Healthy70", "#48c"),
                        ("Random30-12h-Healthy70", "#d44")]:
            dd = e[(e.scenario == scen) & (e.treatment == "eps")].copy()
            dd["x"] = dd.eps_label.map(xs)
            dd = dd.sort_values("x")
            ax.plot(dd.x, dd.dCRPS_pct_mean3, "o-", color=c, label=scen, ms=3)
        for scen, c in [("Random30-3h-Healthy70", "#48c"),
                        ("Random30-12h-Healthy70", "#d44")]:
            hm = e[(e.scenario == scen) & (e.treatment == "HardMask")]
            if len(hm):
                ax.axhline(float(hm.dCRPS_pct_mean3.mean()), color=c, ls=":", lw=0.8,
                           label=f"HardMask {scen}")
            nr = e[(e.scenario == scen) & (e.eps_label == "inf")]
            if len(nr):
                ax.axhline(float(nr.dCRPS_pct_mean3.mean()), color=c, ls="--", lw=0.7)
        ax.set_xscale("log")
        ax.set_xlabel("eps (log scale; inf→right)")
        ax.set_ylabel("mean dCRPS% (3 vars)")
        ax.set_title("M3 continuous eps sweep (STG-NoRel)")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=6)
    fig.suptitle("Fig B5-2  Frozen 2×2 / Property 1 / eps sweep", fontsize=11)
    return _save(fig, "fig_b5_2_frozen2x2_and_eps.png")


def fig3_onset_recovery():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    p = os.path.join(RES, "m4_onset_trajectory.csv")
    if os.path.isfile(p):
        d = pd.read_csv(p)
        ax = axes[0]
        d = d[(d.backbone == "stg") & (d.subset == "Healthy-70") & (d.variable == "TMP")]
        for rm, c in [("w12", "#48c"), ("w6", "#4a8"), ("exp3", "#d44")]:
            dd = d[(d.variant == "Frozen+Rel") & (d.rel_mode == rm)].sort_values("duration")
            ax.plot(dd.duration, dd.dCRPS_pct, "o-", color=c, label=f"Frozen+Rel {rm}", ms=3)
        dn = d[(d.variant == "NoRel")].sort_values("duration")
        ax.plot(dn.duration, dn.dCRPS_pct, "s--", color="#555", label="NoRel", ms=3)
        ax.set_xlabel("outage duration (h, ending at issue time)")
        ax.set_ylabel("Healthy-70 dCRPS%")
        ax.set_title("Onset trajectory (STG, TMP)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6)
    p = os.path.join(RES, "m4_recovery_trajectory.csv")
    if os.path.isfile(p):
        d = pd.read_csv(p)
        ax = axes[1]
        d = d[(d.backbone == "stg") & (d.variant == "Frozen+Rel") &
              (d.rel_mode == "w12") & (d.variable == "TMP")]
        for sub, c in [("Recovered-30", "#d44"), ("All-100", "#48c")]:
            dd = d[d.subset == sub].sort_values("recovery_r")
            ax.plot(dd.recovery_r, dd.dCRPS_pct, "o-", color=c, label=sub, ms=3)
        ax.set_xlabel("recovery delay r (h; r=12 ≡ near-clean)")
        ax.set_ylabel("dCRPS% vs Clean")
        ax.set_title("Recovery rebound (STG, Frozen+Rel w12, TMP)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6)
    fig.suptitle("Fig B5-3  Outage onset / recovery closed-loop response", fontsize=11)
    return _save(fig, "fig_b5_3_onset_recovery.png")


def fig4_aqi():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    p = os.path.join(RES, "m5_aqi_zeroshot_plugplay.csv")
    if os.path.isfile(p):
        d = pd.read_csv(p)
        ax = axes[0]
        scens = ["Clean", "SevereMissNbr", "Random30-Healthy70", "Regional25-1Hop"]
        models = ["S2Transformer", "GraphWaveNet", "GeoSynSTG"]
        variants = ["Original", "Frozen+Rel", "Retrained+Rel"]
        x = np.arange(len(models))
        w = 0.26
        for k, var in enumerate(variants):
            vals = [float(d[(d.model == m) & (d.variant == var) &
                            (d.scenario == "Random30-Healthy70")].CRPS.mean())
                    if len(d[(d.model == m) & (d.variant == var) &
                             (d.scenario == "Random30-Healthy70")]) else np.nan
                    for m in models]
            ax.bar(x + (k - 1) * w, vals, w, label=var)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=15)
        ax.set_ylabel("CRPS (Random-30 Healthy-70)")
        ax.set_title("AQI-437 frozen plug-play")
        ax.legend(fontsize=6)
        ax.grid(axis="y", alpha=0.3)
    p = os.path.join(RES, "m5_aqi_frozen_2x2.csv")
    if os.path.isfile(p):
        d = pd.read_csv(p)
        ax = axes[1]
        cfgs = ["(0,0)", "(1,0)", "(0,1)", "(1,1)"]
        for scen, c in [("Clean", "#48c"), ("SevereMissNbr", "#c9a"),
                        ("Random30-Healthy70", "#d44")]:
            vals = [float(d[(d.config == cfg) & (d.scenario == scen)].CRPS.mean())
                    for cfg in cfgs]
            ax.plot(range(len(cfgs)), vals, "o-", color=c, label=scen, ms=4)
        ax.set_xticks(range(len(cfgs)))
        ax.set_xticklabels(["(NoRel)", "(LocRel)", "(SynRel)", "(DualRel)"])
        ax.set_ylabel("CRPS")
        ax.set_title("AQI-437 frozen 2×2 (stg_norel weights)")
        ax.legend(fontsize=6)
        ax.grid(alpha=0.3)
    fig.suptitle("Fig B5-4  AQI-437 bug-fixed eval + frozen plug-play / 2×2", fontsize=11)
    return _save(fig, "fig_b5_4_aqi_fixed_and_frozen.png")


def run_all(log=print):
    outs = []
    for fn in (fig1_imputation, fig2_frozen2x2_eps, fig3_onset_recovery, fig4_aqi):
        try:
            p = fn()
            if p:
                outs.append(p)
                log(f"[VIZ] {os.path.basename(p)}")
        except Exception as e:  # noqa: BLE001
            log(f"[VIZ][WARN] {fn.__name__} 失败 {type(e).__name__}: {e}")
    return outs
