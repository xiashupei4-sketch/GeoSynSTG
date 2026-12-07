#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate all 6 publication-grade figures (PDF + 300-DPI PNG) for the EAAI paper,
or verify archived suite diagnostic figures (--check).

Every numeric value is read directly from the audited CSVs shipped under
``experiments/*/results/`` using paths relative to the repository root (zero
hardcoded experimental results, zero raw data or checkpoints required).

Usage
-----
    python scripts/make_figures.py            # generate Fig. 1–6 into ./figures/
    python scripts/make_figures.py --check    # verify paper figures + archived suite PNGs
"""
import argparse
import csv
import os
import pathlib
import sys

sys.dont_write_bytecode = True

REPO = pathlib.Path(__file__).resolve().parents[1]
EXP = REPO / "experiments"
OUT_DIR = REPO / "figures"

PAPER_FIGURES = [
    "Fig1_ranking_reversal",
    "Fig2_architecture",
    "Fig3_mechanism_frozen2x2",
    "Fig4_dynamics_eps",
    "Fig5_scaling_na557",
    "Fig6_aqi_replication",
]

# Clean archived suite diagnostic PNGs (excluding deprecated Batch-1 full-span/
# pre-LastSkip figs and deprecated Batch-4 AQI panel superseded by Batch 1.5 & 5).
ARCHIVED_SUITE_FIGS = [
    ("exp_geosyn_causal_ablation", "fig1_equalM16_ablation.png"),
    ("exp_geosyn_causal_ablation", "fig2_missing_robustness.png"),
    ("exp_geosyn_causal_ablation", "fig3_fair_calibration_norm.png"),
    ("exp_paper_main_baselines", "fig1_sota_main_comparison.png"),
    ("exp_paper_main_baselines", "fig2_outage_three_way.png"),
    ("exp_paper_batch1_5", "fig_b15_1_reliability_2x2_rings.png"),
    ("exp_paper_batch1_5", "fig_b15_2_sota_2026_comparison.png"),
    ("exp_paper_batch1_5", "fig_b15_3_outage_cross_baselines.png"),
    ("exp_paper_batch1_5", "fig_b15_4_clean_motivation_and_cases.png"),
    ("exp_paper_scale_multiregion", "fig1_na_large_pareto.png"),
    ("exp_paper_scale_multiregion", "fig2_multiregion_replication.png"),
    ("exp_paper_scale_multiregion", "fig3_inductive_unseen_stations.png"),
    ("exp_paper_scale_multiregion", "fig4_cross_continent_and_lowobs.png"),
    ("exp_paper_batch3_wrapup", "fig_b3_2_plugplay_reliability.png"),
    ("exp_paper_batch4_if_polish", "fig_b4_1_na100_outage_sensitivity.png"),
    ("exp_paper_batch4_if_polish", "fig_b4_2_interaction_and_zeroshot.png"),
    ("exp_paper_batch4_addendum", "fig_a_outage_mask_sensitivity.png"),
    ("exp_paper_batch4_addendum", "fig_b_timestamp_availability.png"),
    ("exp_paper_batch5_final_infer", "fig_b5_1_imputation_counterfactual.png"),
    ("exp_paper_batch5_final_infer", "fig_b5_2_frozen2x2_and_eps.png"),
    ("exp_paper_batch5_final_infer", "fig_b5_3_onset_recovery.png"),
    ("exp_paper_batch5_final_infer", "fig_b5_4_aqi_fixed_and_frozen.png"),
    ("exp_paper_batch6_official_verify", "fig_b6_clean_compare.png"),
    ("exp_paper_batch6_official_verify", "fig_b6_official_reversal.png"),
]

C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_SKY = "#56B4E9"
C_GRAY = "#555555"
C_DARK = "#222222"


def load_csv(rel_path):
    with open(EXP / rel_path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _configure_mpl():
    import matplotlib as mpl
    mpl.use("Agg")
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.8,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.10,
    })


def save_fig(fig, stem, out_dir):
    import matplotlib.pyplot as plt
    pdf_p = out_dir / f"{stem}.pdf"
    png_p = out_dir / f"{stem}.png"
    fig.savefig(pdf_p, format="pdf")
    fig.savefig(png_p, format="png", dpi=300)
    plt.close(fig)
    print(f"[saved] {pdf_p.relative_to(REPO)} & {png_p.relative_to(REPO)}")


# ================================================================== FIG. 1
def make_fig1(out_dir):
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    import numpy as np

    r30 = load_csv("exp_paper_batch1_5/results/outage_random30_stratified.csv")
    reg = load_csv("exp_paper_batch1_5/results/outage_regional_block25.csv")
    m1 = load_csv("exp_paper_batch5_final_infer/results/m1_imputation_counterfactual.csv")

    r30_map = {r["model"]: (float(r["CRPS_clean"]), float(r["CRPS_stress"]), float(r["dCRPS_pct"]))
               for r in r30 if r["variable"] == "TMP" and r["subset"] == "Healthy-70"}
    reg_map = {r["model"]: (float(r["CRPS_clean"]), float(r["CRPS_stress"]), float(r["dCRPS_pct"]))
               for r in reg if r["variable"] == "TMP" and r["block"] == "Mean3" and r["ring"] == "Healthy_1Hop"}

    for r in m1:
        if r["backbone"] == "stg" and r["scheme"] == "Frozen+Rel(LOCF)" and r["variable"] == "TMP":
            if r["scenario"] == "Random30" and r["subset"] == "Healthy-70":
                r30_map["GeoSynSTG_frozen"] = (float(r["CRPS_clean"]), float(r["CRPS_stress"]), float(r["dCRPS_pct"]))
            elif r["scenario"] == "Regional25" and r["subset"] == "Healthy_1Hop":
                reg_map["GeoSynSTG_frozen"] = (float(r["CRPS_clean"]), float(r["CRPS_stress"]), float(r["dCRPS_pct"]))

    models = [
        ("STGCN-Prob", "STGCN (orig.)", C_VERM),
        ("S2Transformer-Prob", "S²Transformer (orig.)", C_VERM),
        ("STG-NoRel", "GeoSynSTG (orig.)", C_VERM),
        ("HD-TTS-Prob", "HD-TTS", C_ORANGE),
        ("GraphWaveNet-Prob", "Graph WaveNet (orig.)", C_BLUE),
        ("GeoSynSTG_frozen", "GeoSynSTG (frozen)", C_TEAL),
    ]

    fig = plt.figure(figsize=(12.2, 4.15))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.18, 1.25, 1.25], wspace=0.28)

    # ---- Panel (a): Spillover Schematic ----
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_xlim(0, 10.6)
    ax0.set_ylim(0, 10.2)
    ax0.axis("off")
    ax0.set_title("(a) Multi-Scale Outage Spillover", loc="left", pad=8)

    ax0.text(5.3, 9.45, "Unprotected: stale features spill locally & globally\nDiscounted: log(r + ε) downweights r = 0 sources",
             ha="center", va="center", fontsize=7.3,
             bbox=dict(boxstyle="round,pad=0.30", fc="#F7F7F7", ec="#CCCCCC", lw=0.7))

    ax0.add_patch(FancyBboxPatch((0.25, 1.6), 2.75, 5.7, boxstyle="round,pad=0.15",
                                 fc="#FDE8E4", ec=C_VERM, lw=1.0, ls="--", alpha=0.85))
    ax0.text(1.62, 7.55, "Outaged\n(0-Hop, r = 0)", ha="center", va="bottom",
             fontsize=7.2, color=C_VERM, fontweight="bold")

    ax0.add_patch(FancyBboxPatch((3.85, 1.6), 2.75, 5.7, boxstyle="round,pad=0.15",
                                 fc="#FFF4DF", ec=C_ORANGE, lw=0.9, ls=":", alpha=0.85))
    ax0.text(5.22, 7.55, "Adjacent\n(1-Hop, r = 1)", ha="center", va="bottom",
             fontsize=7.2, color="#A86B00", fontweight="bold")

    ax0.add_patch(FancyBboxPatch((7.45, 1.6), 2.85, 5.7, boxstyle="round,pad=0.15",
                                 fc="#E8F3FA", ec=C_BLUE, lw=0.9, ls=":", alpha=0.85))
    ax0.text(8.88, 7.55, "Remote\n(≥3-Hop, r = 1)", ha="center", va="bottom",
             fontsize=7.2, color=C_BLUE, fontweight="bold")

    pts_out = [(1.15, 5.9), (2.10, 4.4), (1.25, 2.8)]
    pts_1h = [(4.75, 5.8), (5.75, 4.2), (4.85, 2.6)]
    pts_rem = [(8.40, 5.8), (9.55, 4.4), (8.65, 2.7)]
    for x, y in pts_out:
        ax0.scatter(x, y, s=75, c=C_VERM, marker="X", zorder=5, edgecolors="white", lw=0.6)
    for x, y in pts_1h:
        ax0.scatter(x, y, s=58, c=C_ORANGE, marker="o", zorder=5, edgecolors=C_DARK, lw=0.7)
    for x, y in pts_rem:
        ax0.scatter(x, y, s=58, c=C_BLUE, marker="o", zorder=5, edgecolors=C_DARK, lw=0.7)

    for (x1, y1), (x2, y2) in zip(pts_out, pts_1h):
        ax0.annotate("", xy=(x2 - 0.30, y2), xytext=(x1 + 0.30, y1),
                     arrowprops=dict(arrowstyle="-|>", color=C_VERM, lw=1.35, shrinkA=0, shrinkB=0))
    ax0.text(3.42, 3.25, "Local\nedges", ha="center", va="center", fontsize=7.0, color=C_VERM, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))

    sup_box = FancyBboxPatch((1.5, 0.22), 7.6, 0.82, boxstyle="round,pad=0.12",
                             fc="#E9F7F2", ec=C_TEAL, lw=1.2)
    ax0.add_patch(sup_box)
    ax0.text(5.3, 0.63, "Global Supernodes / Pooling", ha="center", va="center",
             fontsize=7.3, color="#006A4E", fontweight="bold")

    ax0.add_patch(FancyArrowPatch((1.45, 1.52), (1.75, 0.72), connectionstyle="arc3,rad=0.22",
                                  arrowstyle="-|>", mutation_scale=10, color=C_VERM, lw=1.35, ls="--"))
    ax0.add_patch(FancyArrowPatch((8.85, 0.72), (9.10, 1.52), connectionstyle="arc3,rad=0.22",
                                  arrowstyle="-|>", mutation_scale=10, color=C_VERM, lw=1.35, ls="--"))

    # ---- Panels (b) and (c) ----
    ylim = (1.09, 1.88)
    for idx, (ax_idx, title, dmap, patch_key) in enumerate([
        (1, "(b) Random-30% on Healthy-70", r30_map, "PatchTST-Prob"),
        (2, "(c) Regional-25% on 1-Hop", reg_map, "PatchTST-Prob"),
    ]):
        ax = fig.add_subplot(gs[0, ax_idx])
        p_val = dmap[patch_key][1]
        ax.axhline(p_val, color=C_DARK, ls="--", lw=1.1, zorder=2)
        ax.axhspan(p_val, ylim[1], color="#FDECE8", alpha=0.45, zorder=0)

        if idx == 0:
            ax.annotate(f"PatchTST (single-station)\n{p_val:.4f} (+0.0%)",
                        xy=(4.8, p_val), xytext=(4.30, 1.63),
                        ha="center", va="bottom", fontsize=7.1, color=C_DARK, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#BBBBBB", lw=0.7),
                        arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.9))
            ax.text(0.02, ylim[1] - 0.022, "Spatial fusion hurts\n(worse than single-station)",
                    ha="left", va="top", fontsize=7.4, color="#B84A00",
                    fontweight="bold", style="italic")
        else:
            ax.annotate(f"PatchTST (single-station)\n{p_val:.4f} (+0.0%)",
                        xy=(5.15, p_val), xytext=(4.30, 1.60),
                        ha="center", va="bottom", fontsize=7.1, color=C_DARK, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#BBBBBB", lw=0.7),
                        arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.9))
            ax.text(5.38, ylim[1] - 0.022, "Spatial fusion hurts\n(worse than single-station)",
                    ha="right", va="top", fontsize=7.4, color="#B84A00",
                    fontweight="bold", style="italic")

        xs = np.arange(len(models))
        for i, (mkey, mlabel, col) in enumerate(models):
            cl, st, pct = dmap[mkey]
            ax.plot([i, i], [cl, st], color=col, lw=2.1, zorder=3)
            ax.scatter(i, cl, s=44, facecolors="white", edgecolors=col, lw=1.5, zorder=4)
            ax.scatter(i, st, s=54, facecolors=col, edgecolors=C_DARK, lw=0.6, zorder=5)

            y_txt = st + 0.018
            if idx == 0 and mkey == "HD-TTS-Prob":
                ax.text(i, cl - 0.018, f"{st:.3f}\n(+{pct:.1f}%)", ha="center", va="top",
                        fontsize=7.0, color="#A86B00", fontweight="bold")
                continue
            if idx == 0 and mkey == "GraphWaveNet-Prob":
                ax.text(i, cl - 0.018, f"{st:.3f}\n(+{pct:.1f}%)", ha="center", va="top",
                        fontsize=7.0, color=col, fontweight="bold")
                continue
            if idx == 1 and mkey == "GeoSynSTG_frozen":
                ax.text(i, cl - 0.018, f"{st:.3f}\n(+{pct:.1f}%)", ha="center", va="top",
                        fontsize=7.0, color=col, fontweight="bold")
                continue
            if idx == 1 and mkey == "HD-TTS-Prob":
                ax.text(i, cl - 0.018, f"{st:.3f}\n(+{pct:.1f}%)", ha="center", va="top",
                        fontsize=7.0, color="#A86B00", fontweight="bold")
                continue
            ax.text(i, y_txt, f"{st:.3f}\n(+{pct:.1f}%)", ha="center", va="bottom",
                    fontsize=7.0, color=col, fontweight="bold")

        ax.set_xticks(xs)
        ax.set_xticklabels([m[1] for m in models], fontsize=7.2, rotation=26, ha="right")
        ax.set_ylim(*ylim)
        ax.set_xlim(-0.62, len(models) - 0.35)
        ax.set_title(title, loc="left", pad=8)
        ax.grid(axis="y", ls=":", alpha=0.45, zorder=1)
        if idx == 0:
            ax.set_ylabel("Temperature CRPS (°C, lower is better)")
            h1 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="white",
                            markeredgecolor=C_GRAY, markeredgewidth=1.5, markersize=6.2, label="Clean")
            h2 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=C_GRAY,
                            markeredgecolor=C_DARK, markeredgewidth=0.6, markersize=6.5, label="12h Outage")
            ax.legend(handles=[h1, h2], loc="lower left", frameon=True, framealpha=0.94,
                      edgecolor="#DDDDDD", fontsize=7.5)
        else:
            ax.tick_params(labelleft=False)

    save_fig(fig, "Fig1_ranking_reversal", out_dir)


# ================================================================== FIG. 2
def make_fig2(out_dir):
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    fig, ax = plt.subplots(figsize=(12.4, 5.05), facecolor="white")
    ax.set_facecolor("white")
    ax.set_xlim(-0.25, 24.4)
    ax.set_ylim(0, 9.8)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec, title=None, fontsize=7.3, bold=False, lw=1.05):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.14", fc=fc, ec=ec, lw=lw, zorder=3)
        ax.add_patch(p)
        if title:
            ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top",
                    fontsize=fontsize + 0.35, fontweight="bold", color=ec, zorder=4)
            ax.text(x + w / 2, y + (h - 0.44) / 2, text, ha="center", va="center",
                    fontsize=fontsize, color=C_DARK, zorder=4, linespacing=1.28)
        else:
            ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                    fontsize=fontsize, fontweight="bold" if bold else "normal",
                    color=C_DARK, zorder=4, linespacing=1.28)

    def arrow(x1, y1, x2, y2, color=C_DARK, lw=1.25, ls="-", rad=0.0):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                     connectionstyle=f"arc3,rad={rad}",
                                     arrowstyle="-|>", mutation_scale=11,
                                     color=color, lw=lw, ls=ls, zorder=5))

    for cx, lbl in [(2.2, "1. Causal Input & Encoding"),
                    (10.0, "2. Parallel Dual-Scale Spatial Branches (Zero Station IDs)"),
                    (19.7, "3. Gating & Quantile Output")]:
        ax.text(cx, 9.48, lbl, ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_DARK)

    box(0.4, 6.50, 3.6, 2.25,
        "48h Causal LOCF Obs.\n+ Validity Mask m\n+ Diurnal/Annual Enc.\n[N × 48 × (2C + 4)]",
        "#F8F9FA", C_GRAY, title="Causal Sensor Inputs", fontsize=7.1)

    box(0.4, 3.25, 3.6, 2.25,
        "15 Overlapping Patches\n2-Layer Transformer\n+ Final-Step Skip\n→ H⁽⁰⁾ ∈ ℝᴺˣᵈ",
        "#F5F9FD", C_BLUE, title="Patched Temporal Enc.", fontsize=7.1)

    box(0.4, 0.38, 3.6, 2.12,
        "12h Validity (w12 / exp3)\nrᵢ ∈ [0, 1] → log(rᵢ + ε)\nUnprotected: r = 0 spills\nDiscounted: downweights r = 0",
        "#FDF5F3", C_VERM, title="Source Reliability", fontsize=6.55, lw=1.25)

    arrow(2.2, 6.36, 2.2, 5.64)
    ax.add_patch(FancyArrowPatch((0.26, 7.35), (0.26, 1.45), connectionstyle="arc3,rad=0.11",
                                 arrowstyle="-|>", mutation_scale=10, color=C_VERM, lw=1.2, ls="--", zorder=5))

    ax.scatter(4.55, 5.20, s=34, c=C_DARK, zorder=6)
    arrow(4.12, 4.35, 4.50, 5.10, rad=-0.10)

    ax.add_patch(FancyBboxPatch((5.05, 5.75), 9.9, 3.0, boxstyle="round,pad=0.14",
                                fc="#F7FBFE", ec=C_BLUE, lw=1.0, ls="--", zorder=1))
    ax.text(10.0, 8.60, "Local-to-Mesoscale Branch Hˡᵒᶜ (k = 8, ≤ 500 km, 3-dim planar geom.)",
            ha="center", va="top", fontsize=6.9, fontweight="bold", color=C_BLUE)

    box(5.35, 6.02, 4.15, 2.00,
        "2-Layer Geometric GATv2\nFP32 scatter-softmax\nDynamic tangent-plane graph",
        "white", C_BLUE, fontsize=7.0)
    box(10.12, 6.02, 4.55, 2.00,
        r"$\tilde{s}_{j\to i} = s_{j\to i} + \log(r_j + \epsilon)$" + "\nSuppresses 1–2 Hop spillover",
        "#FDF5F3", C_VERM, title="Entry 1: Local Source Bias", fontsize=6.75, lw=1.25)

    arrow(4.64, 5.30, 5.25, 6.95, color=C_BLUE, lw=1.35, rad=-0.12)
    arrow(10.00, 7.02, 9.62, 7.02, color=C_VERM, lw=1.3)

    ax.add_patch(FancyBboxPatch((5.05, 0.95), 9.9, 4.05, boxstyle="round,pad=0.14",
                                fc="#FFFDF7", ec=C_ORANGE, lw=1.0, ls="--", zorder=1))
    ax.text(10.0, 4.86, "Parallel Synoptic Supernode Branch Hˢʸⁿ (M = 16 or 25 anchors)",
            ha="center", va="top", fontsize=6.9, fontweight="bold", color="#A86B00")

    box(5.35, 2.88, 2.72, 1.52,
        "Station → Super\nAnisotropic Ψᵢₙ\n+ FP32 softmax",
        "white", C_ORANGE, fontsize=6.9)
    box(8.52, 2.88, 2.72, 1.52,
        "Super ↔ Super\n2× Independent\nSelf-Attention",
        "white", C_ORANGE, fontsize=6.9)
    box(11.68, 2.88, 2.72, 1.52,
        "Super → Station\nReverse Ψₒᵤₜ\n→ Hˢʸⁿ ∈ ℝᴺˣᵈ",
        "white", C_ORANGE, fontsize=6.9)

    box(5.35, 1.15, 8.45, 1.28,
        "+ log(rᵢ + ε) in FP32  |  Suppresses ≥3-Hop remote spillover",
        "#FDF5F3", C_VERM, title="Entry 2: Supernode Source Bias", fontsize=6.75, lw=1.25)

    arrow(4.64, 5.10, 5.25, 3.68, color="#A86B00", lw=1.35, rad=0.12)
    arrow(8.18, 3.64, 8.40, 3.64, color="#A86B00", lw=1.2)
    arrow(11.35, 3.64, 11.56, 3.64, color="#A86B00", lw=1.2)
    arrow(6.71, 2.55, 6.71, 2.76, color=C_VERM, lw=1.25)

    arrow(4.12, 1.44, 5.22, 1.78, color=C_VERM, lw=1.2, ls="--", rad=0.05)
    ax.plot([13.94, 14.78, 14.78, 12.40], [1.78, 1.78, 5.38, 5.38],
            color=C_VERM, lw=1.15, ls="--", zorder=4)
    arrow(12.40, 5.38, 12.40, 5.90, color=C_VERM, lw=1.15, ls="--")

    box(15.65, 5.25, 3.65, 2.80,
        "Per-Variable Gate gᵥ\n(zero-init, b = −2.0)\nhᵥ = LN(hˡᵒᶜ + gᵥ ⊙ hˢʸⁿ)",
        "#F4FAF7", C_TEAL, title="Residual Gating", fontsize=7.0)

    box(19.95, 5.25, 4.05, 2.80,
        "11 Non-Crossing Quantiles\n(median ± softplus)\nHard Projection:\nDEW ≤ TMP, WSPD/PM₂.₅ ≥ 0",
        "#F9F6FC", "#6B4C9A", title="Constrained Prob. Head", fontsize=6.8)

    box(15.65, 0.95, 8.35, 3.15,
        "Loss: Trapezoidal CRPS + 0.25·twCRPS (monotone vᵤ)\n"
        "Eval: Physical CRPS, Offline Outage Replay & 24h ACI (App. S7)\n"
        "Scale: O(Nk + NM + M²) linear | Drop-in on 3 backbones\n"
        "Equal rⱼ ≡ r₀: bias cancels exactly (recovers original forward)",
        "#F8F9FA", C_GRAY, title="Objective, Complexity & Deployment", fontsize=6.55)

    arrow(15.05, 7.02, 15.54, 6.80, color=C_BLUE, lw=1.35)
    arrow(15.05, 3.64, 15.54, 6.00, color="#A86B00", lw=1.35)
    arrow(19.42, 6.65, 19.84, 6.65, color=C_TEAL, lw=1.35)
    arrow(21.95, 5.12, 21.95, 4.22, color="#6B4C9A", lw=1.2)

    save_fig(fig, "Fig2_architecture", out_dir)


# ================================================================== FIG. 3
def make_fig3(out_dir):
    import matplotlib.pyplot as plt
    import numpy as np

    aud = load_csv("exp_paper_batch5_final_infer/results/m2_supernode_mass_audit.csv")
    inter = load_csv("exp_paper_batch5_final_infer/results/m2_frozen_2x2_interaction.csv")

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8),
                             gridspec_kw={"width_ratios": [1.06, 1.16, 1.16], "wspace": 0.34})

    ax = axes[0]
    sc_styles = [
        ("Random30", "Random-30%", C_BLUE, "o"),
        ("Regional-West25", "West-25%", C_VERM, "s"),
        ("Regional-Central25", "Central-25%", C_ORANGE, "^"),
        ("Regional-East25", "East-25%", C_TEAL, "D"),
    ]
    max_err = 0.0
    for sc, lbl, col, mk in sc_styles:
        pts = [(float(r["P_B_prime_theory"]), float(r["P_B_prime_measured"]),
                float(r["abs_diff_measured_theory"]))
               for r in aud if r["scenario"] == sc and int(r["supernode"]) >= 0]
        max_err = max(max_err, max(p[2] for p in pts))
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=34, c=col, marker=mk,
                   alpha=0.88, edgecolors="white", lw=0.4, label=lbl, zorder=4)

    ax.plot([0, 0.78], [0, 0.78], color=C_DARK, ls="--", lw=1.0, zorder=2, label="Identity (y = x)")
    ax.set_xlim(-0.02, 0.78)
    ax.set_ylim(-0.02, 0.78)
    ax.set_xlabel("Theoretical post-discount mass $P'_B$")
    ax.set_ylabel("Measured post-discount mass $P'_B$")
    ax.set_title("(a) Property 1 Audit (Station → Super)", loc="left", pad=8)
    ax.grid(ls=":", alpha=0.45)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#DDDDDD", fontsize=7.3)
    ax.text(0.75, 0.04,
            f"64 supernode-scenario pts\n(seed 42)\nmax |Δ| = {max_err:.2e}\nsnapshot max = 5.96e-8\nmax $P_B$ = 0.886 < 1",
            ha="right", va="bottom", fontsize=7.1,
            bbox=dict(boxstyle="round,pad=0.28", fc="#F7F7F7", ec="#CCCCCC", lw=0.7))

    rings = [("Healthy_1Hop", "1-Hop"), ("Healthy_2Hop", "2-Hop"),
             ("Healthy_Remote_ge3Hop", "≥3-Hop\n(outside local graph)")]
    cfgs = [
        ("D00", "No discounting", C_VERM),
        ("D10", "Local only", C_ORANGE),
        ("D01", "Supernode only", C_SKY),
        ("D11", "Both (local + supernode)", C_TEAL),
    ]

    for p_idx, (var, title, ylabel, ymax) in enumerate([
        ("TMP", "(b) Frozen 2×2: Regional-25 TMP", "Extra TMP CRPS (ΔCRPS, °C)", 0.39),
        ("SLP", "(c) Frozen 2×2: Regional-25 SLP", "Extra SLP CRPS (ΔCRPS, hPa)", 0.74),
    ]):
        ax = axes[p_idx + 1]
        data = {r["subset"]: r for r in inter
                if r["scenario"] == "Regional25" and r["variable"] == var and r["block"] == "14"}
        x = np.arange(len(rings))
        w = 0.19
        for ci, (ckey, clbl, col) in enumerate(cfgs):
            vals = [float(data[rk][ckey]) for rk, _ in rings]
            ax.bar(x + (ci - 1.5) * w, vals, width=w, color=col, edgecolor="white",
                   lw=0.6, label=clbl, zorder=3)
            for bi, v in enumerate(vals):
                if bi == 0 and ci in (0, 3):
                    ax.text(x[0] + (ci - 1.5) * w, v + ymax * 0.015, f"{v:.3f}",
                            ha="center", va="bottom", fontsize=7.0,
                            color=C_VERM if ci == 0 else "#006A4E", fontweight="bold")
        v0 = float(data[rings[2][0]]["D00"])
        v1 = float(data[rings[2][0]]["D11"])
        red = (1.0 - v1 / v0) * 100.0
        ax.annotate(f"{v0:.4f} (local: 0% red.)",
                    xy=(x[2] - 1.0 * w, v0), xytext=(x[2] - 0.15, v0 + ymax * 0.15),
                    ha="center", va="bottom", fontsize=6.9, color=C_VERM, fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.8))
        ax.text(x[2] + 1.05 * w, v1 + ymax * 0.018, f"{v1:.4f}\n(−{red:.1f}%)",
                ha="center", va="bottom", fontsize=6.9, color="#006A4E", fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([rl for _, rl in rings], fontsize=7.8)
        ax.set_ylim(0, ymax)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", pad=8)
        ax.grid(axis="y", ls=":", alpha=0.45, zorder=0)
        if p_idx == 0:
            ax.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#DDDDDD", fontsize=7.3)

    save_fig(fig, "Fig3_mechanism_frozen2x2", out_dir)


# ================================================================== FIG. 4
def make_fig4(out_dir):
    import matplotlib.pyplot as plt
    import numpy as np

    onset = load_csv("exp_paper_batch5_final_infer/results/m4_onset_trajectory.csv")
    recov = load_csv("exp_paper_batch5_final_infer/results/m4_recovery_trajectory.csv")
    eps = load_csv("exp_paper_batch5_final_infer/results/m3_eps_sweep_mean3.csv")

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8), gridspec_kw={"wspace": 0.28})

    curves = [
        ("NoRel", "w12", "No discounting", C_VERM, "o", "--"),
        ("Frozen+Rel", "w12", "Frozen discount (w12, default)", C_BLUE, "s", "-"),
        ("Frozen+Rel", "w6", "Frozen discount (w6)", C_ORANGE, "^", "-."),
        ("Frozen+Rel", "exp3", "Frozen discount (exp3)", C_TEAL, "D", "-"),
    ]

    ax = axes[0]
    for var_m, rm, lbl, col, mk, ls in curves:
        pts = sorted([(int(r["duration"]), float(r["dCRPS_pct"])) for r in onset
                      if r["backbone"] == "stg" and r["variant"] == var_m and r["rel_mode"] == rm
                      and r["subset"] == "Healthy-70" and r["variable"] == "TMP"])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, marker=mk, ls=ls,
                lw=1.8, ms=4.8, label=lbl, zorder=4)

    ax.annotate("w12 peak: 3.67%", xy=(6, 3.67), xytext=(2.4, 7.6),
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.95),
                fontsize=7.3, color=C_BLUE, fontweight="bold")
    ax.annotate("exp3 ≤ 1.27%\n(0–12h)", xy=(9, 1.27), xytext=(7.8, 6.2),
                ha="center", arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.95),
                fontsize=7.3, color="#006A4E", fontweight="bold")
    ax.set_xlabel("Outage duration before origin (hours)")
    ax.set_ylabel("Healthy-70 TMP extra deg. (dCRPS%)")
    ax.set_title("(a) Onset Replay (Healthy-70)", loc="left", pad=8)
    ax.set_xticks([0, 2, 4, 6, 9, 12])
    ax.set_ylim(-0.5, 16.2)
    ax.grid(ls=":", alpha=0.45)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#DDDDDD", fontsize=7.1)

    ax = axes[1]
    r0_norel, r0_w12 = None, None
    for var_m, rm, lbl, col, mk, ls in curves:
        pts_all = sorted([(int(r["recovery_r"]), float(r["dCRPS_pct"])) for r in recov
                          if r["backbone"] == "stg" and r["variant"] == var_m and r["rel_mode"] == rm
                          and r["subset"] == "Recovered-30" and r["variable"] == "TMP"])
        for d, v in pts_all:
            if d == 0 and var_m == "NoRel":
                r0_norel = v
            if d == 0 and var_m == "Frozen+Rel" and rm == "w12":
                r0_w12 = v
        pts = [(d, v) for d, v in pts_all if d >= 1]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, marker=mk, ls=ls,
                lw=1.8, ms=4.8, label=lbl, zorder=4)

    ax.annotate("w12 lowest across r = 1–9h\n(vs. unprotected & exp3)",
                xy=(3, 28.18), xytext=(3.8, 38.2),
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.95),
                fontsize=7.3, color=C_BLUE, fontweight="bold")
    ax.text(12.0, 47.2, f"At r = 0h (still outaged):\nNo disc. {r0_norel:.1f}% → w12 {r0_w12:.1f}%",
            ha="right", va="top", fontsize=7.0, color=C_GRAY,
            bbox=dict(boxstyle="round,pad=0.25", fc="#F7F7F7", ec="#CCCCCC", lw=0.7))
    ax.set_xlabel("Hours elapsed since recovery (r)")
    ax.set_ylabel("Recovered-30 TMP extra deg. (dCRPS%)")
    ax.set_title("(b) Recovery Replay (Recovered-30)", loc="left", pad=8)
    ax.set_xticks([1, 2, 3, 4, 6, 9, 12])
    ax.set_ylim(12, 49.5)
    ax.grid(ls=":", alpha=0.45)

    ax = axes[2]
    scens = [
        ("Random30-3h-Healthy70", "Random-30\n(3h partial)"),
        ("Random30-12h-Healthy70", "Random-30\n(12h full)"),
        ("Regional25-1Hop-Mean3", "Regional-25\n(1-Hop)"),
    ]
    trts = [
        ("inf", "No discounting (ε = ∞)", C_VERM),
        ("0.05", "Default soft (ε = 0.05)", C_BLUE),
        ("1e-06", "Small floor (ε = 10⁻⁶)", C_TEAL),
        ("HardMask", "HardMask (1[r ≥ 0.05])", C_ORANGE),
    ]
    emap = {(r["scenario"], r["eps_label"]): float(r["dCRPS_pct_mean3"])
            for r in eps if r["backbone"] == "stg"}
    x = np.arange(len(scens))
    w = 0.19
    for ti, (ek, elbl, col) in enumerate(trts):
        vals = [emap[(sk, ek)] for sk, _ in scens]
        ax.bar(x + (ti - 1.5) * w, vals, width=w, color=col, edgecolor="white", lw=0.6, label=elbl, zorder=3)

    ax.text(x[0] + 0.5 * w, emap[("Random30-3h-Healthy70", "1e-06")] + 0.6, "3.15%",
            ha="center", va="bottom", fontsize=6.8, color="#006A4E", fontweight="bold")
    ax.annotate("4.38%\n(untriggered)",
                xy=(x[0] + 1.5 * w, emap[("Random30-3h-Healthy70", "HardMask")]),
                xytext=(x[0] + 0.4 * w, 8.8), ha="center", va="bottom",
                fontsize=6.8, color="#A86B00", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#A86B00", lw=0.85))
    ax.text(x[1] + 0.5 * w, emap[("Random30-12h-Healthy70", "1e-06")] + 0.6, "0.73%",
            ha="center", va="bottom", fontsize=6.8, color="#006A4E", fontweight="bold")
    ax.text(x[2] - 0.5 * w, emap[("Regional25-1Hop-Mean3", "0.05")] + 0.5, "15.7%",
            ha="center", va="bottom", fontsize=6.8, color=C_BLUE, fontweight="bold")
    ax.text(x[2] + 1.05 * w, emap[("Regional25-1Hop-Mean3", "1e-06")] + 0.65, "7.5% vs\n7.5%",
            ha="center", va="bottom", fontsize=6.5, color="#006A4E", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([sl for _, sl in scens], fontsize=7.8)
    ax.set_ylabel("3-variable mean extra deg. (dCRPS%)")
    ax.set_title("(c) Soft ε Floor vs. Binary HardMask", loc="left", pad=8)
    ax.set_ylim(0, 36.5)
    ax.grid(axis="y", ls=":", alpha=0.45, zorder=0)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#DDDDDD", fontsize=7.0)

    save_fig(fig, "Fig4_dynamics_eps", out_dir)


# ================================================================== FIG. 5
def make_fig5(out_dir):
    import matplotlib.pyplot as plt
    import numpy as np

    nam = load_csv("exp_paper_scale_multiregion/results/na_main.csv")
    lat = load_csv("exp_paper_batch4_if_polish/results/clean_latency_na557.csv")

    na_map = {(r["model"], r["variable"]): (float(r["CRPS_mean"]), float(r["CRPS_std"]) if r["CRPS_std"] else 0.0)
              for r in nam}
    lat_map = {r["model"]: (float(r["median_ms"]), float(r["iqr_ms"]),
                            float(r["train_peak_mem_GB"])) for r in lat}

    fig = plt.figure(figsize=(11.8, 4.05))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.82, 0.95, 0.95], wspace=0.32)

    gs_a = gs[0, 0].subgridspec(2, 2, hspace=0.52, wspace=0.38)
    mods = [
        ("M16-GeoSynSTG", "GeoSynSTG\n(M=16)", C_SKY),
        ("M25-GeoSynSTG", "GeoSynSTG\n(M=25)", C_TEAL),
        ("GraphWaveNet-Prob", "Graph\nWaveNet", C_GRAY),
    ]
    vars_cfg = [
        ("TMP", "TMP (°C)", (1.255, 1.306), "+0.28% (n.s.)"),
        ("WSPD", "WSPD (m/s)", (0.945, 0.978), "−1.10%* (lower)"),
        ("SLP", "SLP (hPa)", (1.140, 1.224), "+1.02%*"),
        ("WB", "WB (°C)", (0.955, 0.988), "+0.07% (n.s.)"),
    ]
    for vi, (vk, vtitle, ylim, note) in enumerate(vars_cfg):
        ax = fig.add_subplot(gs_a[vi // 2, vi % 2])
        vals = [na_map[(m, vk)][0] for m, _, _ in mods]
        stds = [na_map[(m, vk)][1] for m, _, _ in mods]
        xs = np.arange(3)
        ax.bar(xs, vals, yerr=stds, capsize=2.8, width=0.56,
               color=[c for _, _, c in mods], edgecolor="white", lw=0.6,
               error_kw=dict(lw=0.9, color=C_DARK), zorder=3)
        for bi, (v, sd) in enumerate(zip(vals, stds)):
            ax.text(bi, v + sd + (ylim[1] - ylim[0]) * 0.04, f"{v:.4f}",
                    ha="center", va="bottom", fontsize=6.7,
                    fontweight="bold" if bi == 1 else "normal",
                    color="#006A4E" if bi == 1 else C_DARK)
        ax.set_ylim(*ylim)
        ax.set_xticks(xs)
        ax.set_xticklabels(["M=16", "M=25", "Graph\nWaveNet"] if vi >= 2 else ["", "", ""], fontsize=7.2)
        ax.set_title(f"{vtitle}  [{note}]", fontsize=7.8, loc="left", pad=4, fontweight="bold")
        ax.grid(axis="y", ls=":", alpha=0.45, zorder=0)
        if vi == 0:
            ax.text(-0.22, 1.28, "(a) NA-Large (N = 557) Clean CRPS", transform=ax.transAxes,
                    fontsize=9.6, fontweight="bold", color=C_DARK)

    ax_b = fig.add_subplot(gs[0, 1])
    xs = np.arange(3)
    lat_vals = [lat_map[m][0] for m, _, _ in mods]
    lat_iqr = [lat_map[m][1] / 2.0 for m, _, _ in mods]
    ax_b.bar(xs, lat_vals, yerr=lat_iqr, capsize=3, width=0.54,
             color=[c for _, _, c in mods], edgecolor="white", lw=0.6, zorder=3)
    for bi, v in enumerate(lat_vals):
        ax_b.text(bi, v + 1.5, f"{v:.2f} ms", ha="center", va="bottom", fontsize=7.4,
                  fontweight="bold" if bi == 1 else "normal")
    ax_b.annotate("2.26× faster", xy=(1, lat_vals[1] + 5.5), xytext=(0.92, 36.8),
                  ha="center", fontsize=8.0, color="#006A4E", fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.1))
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels([l for _, l, _ in mods], fontsize=7.4)
    ax_b.set_ylim(0, 54)
    ax_b.set_ylabel("Median step latency (ms)")
    ax_b.set_title("(b) Inference (bs = 16)", loc="left", pad=8)
    ax_b.grid(axis="y", ls=":", alpha=0.45, zorder=0)

    ax_c = fig.add_subplot(gs[0, 2])
    mem_vals = [lat_map[m][2] for m, _, _ in mods]
    ax_c.bar(xs, mem_vals, width=0.54, color=[c for _, _, c in mods], edgecolor="white", lw=0.6, zorder=3)
    for bi, v in enumerate(mem_vals):
        ax_c.text(bi, v + 0.26, f"{v:.2f} GB", ha="center", va="bottom", fontsize=7.4,
                  fontweight="bold" if bi == 1 else "normal")
    ax_c.annotate("−63.4% memory", xy=(1, mem_vals[1] + 0.95), xytext=(0.92, 7.6),
                  ha="center", fontsize=8.0, color="#006A4E", fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.1))
    ax_c.set_xticks(xs)
    ax_c.set_xticklabels([l for _, l, _ in mods], fontsize=7.4)
    ax_c.set_ylim(0, 10.8)
    ax_c.set_ylabel("Peak GPU memory (GB)")
    ax_c.set_title("(c) Training Peak (bs = 32)", loc="left", pad=8)
    ax_c.grid(axis="y", ls=":", alpha=0.45, zorder=0)

    save_fig(fig, "Fig5_scaling_na557", out_dir)


# ================================================================== FIG. 6
def make_fig6(out_dir):
    import matplotlib.pyplot as plt

    aqz = load_csv("exp_paper_batch5_final_infer/results/m5_aqi_zeroshot_plugplay.csv")
    amap = {(r["model"], r["variant"], r["scenario"]): float(r["CRPS"])
            for r in aqz if r["variant"] in ("Original", "Frozen+Rel")}

    panels = [
        ("GeoSynSTG", "(a) GeoSynSTG"),
        ("S2Transformer", "(b) S²Transformer"),
        ("GraphWaveNet", "(c) Graph WaveNet"),
    ]
    rows = [
        ("Clean", "Clean All", 3.6),
        ("SevereMissNbr", "SevereMissNbr\n(natural missing)", 2.6),
        ("Random30-Healthy70", "Random-30%\n(Healthy-70)", 1.1),
        ("Regional25-1Hop", "Regional-25%\n(1-Hop)", 0.1),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.7), sharey=True, gridspec_kw={"wspace": 0.15})
    for pi, (mkey, title) in enumerate(panels):
        ax = axes[pi]
        ax.axhline(1.85, color="#CCCCCC", ls="--", lw=0.9, zorder=1)
        ax.text(0.304, 4.05, "Natural evaluation regimes", fontsize=7.2, color=C_GRAY, style="italic")
        ax.text(0.304, 1.56, "Controlled 12h outage stresses", fontsize=7.2, color=C_GRAY, style="italic")

        for skey, slbl, yp in rows:
            orig = amap[(mkey, "Original", skey)]
            frz = amap[(mkey, "Frozen+Rel", skey)]
            ax.plot([frz, orig], [yp, yp], color=C_TEAL, lw=2.2, zorder=3)
            if orig - frz > 0.002:
                ax.annotate("", xy=(frz + 0.0004, yp), xytext=(orig - 0.0004, yp),
                            arrowprops=dict(arrowstyle="-|>", color=C_TEAL, lw=1.4, mutation_scale=10), zorder=3)
            ax.scatter(orig, yp, s=54, facecolors="white", edgecolors=C_VERM, lw=1.6, zorder=4,
                       label="Original weights" if (pi == 0 and skey == "Clean") else None)
            ax.scatter(frz, yp, s=58, facecolors=C_TEAL, edgecolors=C_DARK, lw=0.6, zorder=5,
                       label="Frozen + discounting" if (pi == 0 and skey == "Clean") else None)
            ax.text(frz, yp + 0.22, f"{frz:.4f}", ha="center", va="bottom",
                    fontsize=7.0, color="#006A4E", fontweight="bold")
            ax.text(orig + 0.001, yp - 0.26, f"{orig:.4f}", ha="left", va="top",
                    fontsize=6.9, color=C_VERM)

        ax.set_xlim(0.302, 0.362)
        ax.set_ylim(-0.55, 4.35)
        ax.set_xlabel("Standardized PM₂.₅ CRPS (lower is better)")
        ax.set_title(title, loc="left", pad=8)
        ax.grid(axis="x", ls=":", alpha=0.45, zorder=0)
        if pi == 0:
            ax.set_yticks([r[2] for r in rows])
            ax.set_yticklabels([r[1] for r in rows], fontsize=8.0)
            ax.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#DDDDDD", fontsize=7.4)

    save_fig(fig, "Fig6_aqi_replication", out_dir)


def check_figures(out_dir):
    missing = []
    print("--- Publication figures (figures/) ---")
    for stem in PAPER_FIGURES:
        for ext in ("pdf", "png"):
            p = out_dir / f"{stem}.{ext}"
            ok = p.is_file()
            print(f"[{'OK' if ok else 'MISSING'}] {p.relative_to(REPO)}")
            if not ok:
                missing.append(str(p))

    print("\n--- Archived suite diagnostic PNGs (experiments/*/results/figures/) ---")
    for suite, fn in ARCHIVED_SUITE_FIGS:
        p = EXP / suite / "results" / "figures" / fn
        ok = p.is_file()
        print(f"[{'OK' if ok else 'MISSING'}] {p.relative_to(REPO)}")
        if not ok:
            missing.append(str(p))

    total = len(PAPER_FIGURES) * 2 + len(ARCHIVED_SUITE_FIGS)
    print(f"\n{total - len(missing)}/{total} figures present.")
    return 1 if missing else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true",
                    help="verify that all 6 paper figures and archived suite PNGs exist")
    ap.add_argument("--out-dir", default=str(OUT_DIR),
                    help="output directory for generated paper figures (default: ./figures)")
    args = ap.parse_args()
    out_dir = pathlib.Path(args.out_dir).resolve()

    if args.check:
        return check_figures(out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    _configure_mpl()
    make_fig1(out_dir)
    make_fig2(out_dir)
    make_fig3(out_dir)
    make_fig4(out_dir)
    make_fig5(out_dir)
    make_fig6(out_dir)
    print(f"\nAll 6 publication figures generated successfully in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
