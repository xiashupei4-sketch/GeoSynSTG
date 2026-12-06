# -*- coding: utf-8 -*-
"""批次6 · 主入口（Windows spawn 安全）。

用法：
  python src/run_b6.py --workspace "<实验根目录>" --part all --quick
  python src/run_b6.py --workspace "<实验根目录>" --part patchtst
  python src/run_b6.py --workspace "<实验根目录>" --part s2t
  python src/run_b6.py --workspace "<实验根目录>" --part eval
  python src/run_b6.py --workspace "<实验根目录>" --part all
"""
import argparse
import json
import os
import subprocess
import sys
import time
import zipfile

import numpy as np
import pandas as pd
import torch

SRC = os.path.dirname(os.path.abspath(__file__))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import discover_b6 as D          # noqa: E402
import core                      # noqa: E402
import eval_b6 as E              # noqa: E402

QUICK = False


class Logger:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg):
        print(msg, flush=True)
        self.f.write(str(msg) + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def _f(x, n=4):
    try:
        if x is None or (isinstance(x, float) and not np.isfinite(x)):
            return "NA"
        return f"{float(x):.{n}f}"
    except Exception:  # noqa: BLE001
        return "NA"


def _md(df, cols):
    L = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        row = []
        for c in cols:
            v = r[c]
            if isinstance(v, (int, np.integer)):
                row.append(str(int(v)))
            elif isinstance(v, (float, np.floating)):
                row.append(_f(v))
            else:
                row.append(str(v))
        L.append("| " + " | ".join(row) + " |")
    return "\n".join(L)


# ================================================================ 名称
OFF_VARIANTS = [
    ("OfficialS2T-Original", "orig", 0.05, "full"),
    ("OfficialS2T-Frozen0.05", "frozen", 0.05, "full"),
    ("OfficialS2T-Frozen1e-6", "frozen", 1e-6, "basic"),
]
OFF_PT = "OfficialPatchTST"
OFF_MODELS = [x[0] for x in OFF_VARIANTS] + [OFF_PT]
FROZEN_REF = {"OfficialS2T-Frozen0.05": "OfficialS2T-Original",
              "OfficialS2T-Frozen1e-6": "OfficialS2T-Original"}


def cond_stress(cond, masks, regions):
    if cond == "Clean":
        return None
    if cond == "Random30":
        return masks["orig"]
    if cond.startswith("Regional25_"):
        return regions[cond.split("_", 1)[1]]
    return masks[cond]


# ================================================================ 训练
def do_training(hub, bundle, part, seeds, epochs, log):
    import official_s2t as S2T
    import official_patchtst as PT
    curves = []
    if part in ("all", "s2t"):
        log("[STEP] Part A 官方 S²Transformer 训练（3 变量 × %d 种子）" % len(seeds))
        for var in D.V3:
            for s in seeds:
                S2T.train_official_s2t(hub, bundle, var, s, epochs=epochs,
                                       quick=QUICK, log=log, curve_rows=curves)
    if part in ("all", "patchtst"):
        log("[STEP] Part B 官方 PatchTST 训练（%d 种子）" % len(seeds))
        for s in seeds:
            PT.train_official_patchtst(hub, s, epochs=epochs, quick=QUICK,
                                       log=log, curve_rows=curves)
    if curves:
        pd.DataFrame(curves).to_csv(os.path.join(D.RES, "train_curves.csv"),
                                    index=False, encoding="utf-8-sig")
    return curves


# ================================================================ 评测
def do_eval(hub, bundle, masks, regions, rings, subsets, seeds, hs, log):
    import official_s2t as S2T
    import official_patchtst as PT
    import eval_b6 as E
    acc = E.Accumulator()
    timings = {}

    # ---------- Part A: 官方 S²T 三种形态
    for var in D.V3:
        for s in seeds:
            model, _ = S2T.load_official_s2t(hub, bundle, var, s)
            for name, mode, eps, scope in OFF_VARIANTS:
                conds = E.CONDS if scope == "full" else ["Clean", "Random30"] + \
                    [f"Regional25_{r}" for r in E.REGIONS]
                t0 = time.time()
                for cond in conds:
                    st = cond_stress(cond, masks, regions)
                    out = S2T.predict(hub, model, hs, var, stress=st,
                                      mode=mode, eps=eps)
                    acc.add(name, s, cond, var, subsets[cond],
                            out["pred"], out["pred"], out["yp"], out["ym"])
                timings[f"{name}|{var}|{s}"] = time.time() - t0
            del model
            torch.cuda.empty_cache()
            log(f"  [eval] OfficialS2T {var} seed{s} done")

    # ---------- Part B: 官方 PatchTST
    for s in seeds:
        model, _ = PT.load_official_patchtst(s)
        t0 = time.time()
        for cond in E.CONDS:
            st = cond_stress(cond, masks, regions)
            out = PT.predict(hub, model, hs, stress=st)
            for v in D.V3:
                ch = D.CH[v]
                acc.add(OFF_PT, s, cond, v, subsets[cond],
                        out["pred"][..., ch].transpose(0, 2, 1),
                        out["pred"][..., ch].transpose(0, 2, 1),
                        out["yp"][..., ch].transpose(0, 2, 1),
                        out["ym"][..., ch].transpose(0, 2, 1))
        timings[f"{OFF_PT}|{s}"] = time.time() - t0
        del model
        torch.cuda.empty_cache()
        log(f"  [eval] OfficialPatchTST seed{s} done")

    # ---------- Part C: 既有概率模型（纯推理）
    for name in E.OLD_MODELS:
        for s in seeds:
            model = E.load_old(hub, name, s)
            t0 = time.time()
            for cond in E.CONDS:
                st = cond_stress(cond, masks, regions)
                out = E.infer_old(hub, model, hs, stress=st)
                for v in D.V3:
                    acc.add(name, s, cond, v, subsets[cond],
                            out[v]["mae"], out[v]["rmse"],
                            out[v]["yp"], out[v]["ym"])
            timings[f"{name}|{s}"] = time.time() - t0
            del model
            torch.cuda.empty_cache()
            log(f"  [eval] {name} seed{s} done")

    json.dump(timings, open(os.path.join(D.RES, "eval_timings.json"), "w",
                            encoding="utf-8"), indent=2)
    return acc


# ================================================================ CSV 写出
def write_clean_compare(df, params):
    import eval_b6 as _E
    rows = []
    mods = OFF_MODELS + list(_E.OLD_MODELS)
    for name in mods:
        fam = "official_point" if name in OFF_MODELS else "inhouse_prob"
        for v in D.V3:
            g = df[(df.model == name) & (df.cond == "Clean") &
                   (df.subset == "All-100") & (df.variable == v)]
            if not len(g):
                continue
            rows.append(dict(model=name, family=fam, variable=v,
                             MAE_mean=float(g.MAE.mean()),
                             MAE_std=float(g.MAE.std(ddof=0)),
                             RMSE_mean=float(g.RMSE.mean()),
                             RMSE_std=float(g.RMSE.std(ddof=0)),
                             n_seeds=int(len(g)), params=int(params.get(name, 0))))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(D.RES, "official_clean_compare.csv"), index=False,
               encoding="utf-8-sig")
    return out


def _reduce(d_orig, d_model):
    if d_orig is None or d_model is None or not np.isfinite(d_orig) or abs(d_orig) < 1e-9:
        return np.nan
    return 100.0 * (d_orig - d_model) / d_orig


def write_stress_table(df, cond, fname, subset_filter=None):
    rows = []
    for var in D.V3:
        base = df[(df.cond == cond) & (df.variable == var)]
        if subset_filter:
            base = base[base.subset.isin(subset_filter)]
        for sub in sorted(base.subset.unique()):
            vals = {}
            for name in OFF_MODELS + E.OLD_MODELS:
                g = base[(base.model == name) & (base.subset == sub)]
                if len(g):
                    vals[name] = (float(g.MAE.mean()), float(g.RMSE.mean()))
            if not vals:
                continue
            if "OfficialS2T-Original" not in vals:
                continue
            clean = df[(df.cond == "Clean") & (df.variable == var) & (df.subset == sub)]
            cvals = {name: (float(clean[clean.model == name].MAE.mean()),
                            float(clean[clean.model == name].RMSE.mean()))
                     for name in vals if len(clean[clean.model == name])}
            o = vals["OfficialS2T-Original"]
            co = cvals.get("OfficialS2T-Original", (np.nan, np.nan))
            d_orig_m = o[0] - co[0]
            d_orig_r = o[1] - co[1]
            for name, (mae, rmse) in vals.items():
                c = cvals.get(name, (np.nan, np.nan))
                dm = mae - c[0]
                dr = rmse - c[1]
                rows.append(dict(
                    variable=var, subset=sub, model=name,
                    MAE=mae, Clean_MAE=c[0], dMAE=dm,
                    dMAE_pct=(100.0 * dm / c[0] if c[0] and np.isfinite(c[0]) else np.nan),
                    RMSE=rmse, Clean_RMSE=c[1], dRMSE=dr,
                    dRMSE_pct=(100.0 * dr / c[1] if c[1] and np.isfinite(c[1]) else np.nan),
                    reduction_MAE_pct=_reduce(d_orig_m, dm) if name in FROZEN_REF else np.nan,
                    reduction_RMSE_pct=_reduce(d_orig_r, dr) if name in FROZEN_REF else np.nan,
                ))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(D.RES, fname), index=False, encoding="utf-8-sig")
    return out


def write_regional(df):
    rows = []
    for var in D.V3:
        for name in OFF_MODELS + E.OLD_MODELS:
            for rg in E.RINGS:
                ms, rs, cms, crs = [], [], [], []
                for r in E.REGIONS:
                    cond = f"Regional25_{r}"
                    g = df[(df.model == name) & (df.cond == cond) &
                           (df.variable == var) & (df.subset == rg)]
                    c = df[(df.model == name) & (df.cond == "Clean") &
                           (df.variable == var) & (df.subset == f"{r}::{rg}")]
                    if len(g) and len(c):
                        ms.append(float(g.MAE.mean()))
                        rs.append(float(g.RMSE.mean()))
                        cms.append(float(c.MAE.mean()))
                        crs.append(float(c.RMSE.mean()))
                if ms:
                    rows.append(dict(scope="Mean3", variable=var, subset=rg, model=name,
                                     MAE=float(np.mean(ms)), RMSE=float(np.mean(rs)),
                                     Clean_MAE=float(np.mean(cms)),
                                     Clean_RMSE=float(np.mean(crs)),
                                     dMAE=float(np.mean(ms) - np.mean(cms)),
                                     dRMSE=float(np.mean(rs) - np.mean(crs))))
        # 逐区域
        for r in E.REGIONS:
            cond = f"Regional25_{r}"
            for name in OFF_MODELS + E.OLD_MODELS:
                for rg in E.RINGS:
                    g = df[(df.model == name) & (df.cond == cond) &
                           (df.variable == var) & (df.subset == rg)]
                    c = df[(df.model == name) & (df.cond == "Clean") &
                           (df.variable == var) & (df.subset == f"{r}::{rg}")]
                    if len(g) and len(c):
                        rows.append(dict(scope=r, variable=var, subset=rg, model=name,
                                         MAE=float(g.MAE.mean()),
                                         RMSE=float(g.RMSE.mean()),
                                         Clean_MAE=float(c.MAE.mean()),
                                         Clean_RMSE=float(c.RMSE.mean()),
                                         dMAE=float(g.MAE.mean() - c.MAE.mean()),
                                         dRMSE=float(g.RMSE.mean() - c.RMSE.mean())))
    out = pd.DataFrame(rows)
    # Mean3 的削减率
    for var in D.V3:
        for rg in E.RINGS:
            o = out[(out.scope == "Mean3") & (out.variable == var) &
                    (out.subset == rg) & (out.model == "OfficialS2T-Original")]
            if not len(o):
                continue
            do_m = float(o.dMAE.iloc[0])
            do_r = float(o.dRMSE.iloc[0])
            for name in FROZEN_REF:
                m = (out.scope == "Mean3") & (out.variable == var) & \
                    (out.subset == rg) & (out.model == name)
                if m.any():
                    out.loc[m, "reduction_MAE_pct"] = _reduce(do_m, float(out.loc[m, "dMAE"].iloc[0]))
                    out.loc[m, "reduction_RMSE_pct"] = _reduce(do_r, float(out.loc[m, "dRMSE"].iloc[0]))
    out.to_csv(os.path.join(D.RES, "official_regional25.csv"), index=False,
               encoding="utf-8-sig")
    return out


def write_masks(df, masks):
    mids = [m for m in masks if m != "orig"]
    per = df[(df.cond.isin(mids))].copy()
    per = per.rename(columns={"cond": "mask_id"})
    per.to_csv(os.path.join(D.RES, "official_10masks_per_mask_seed.csv"),
               index=False, encoding="utf-8-sig")
    rows = []
    for var in D.V3:
        for name in OFF_MODELS + E.OLD_MODELS:
            sub = per[(per.model == name) & (per.variable == var) &
                      (per.subset == "Healthy-70")]
            if not len(sub):
                continue
            d = sub.groupby("mask_id").MAE.mean()
            vals = d.reindex(mids).values
            worst = mids[int(np.nanargmax(vals))] if np.isfinite(vals).any() else ""
            rec = dict(model=name, variable=var, n_masks=int(np.isfinite(vals).sum()),
                       median_MAE=float(np.nanmedian(vals)),
                       q1_MAE=float(np.nanpercentile(vals, 25)),
                       q3_MAE=float(np.nanpercentile(vals, 75)),
                       min_MAE=float(np.nanmin(vals)), max_MAE=float(np.nanmax(vals)),
                       worst_mask=worst, IQR=float(np.nanpercentile(vals, 75) -
                                                   np.nanpercentile(vals, 25)))
            if name in FROZEN_REF:
                o = per[(per.model == FROZEN_REF[name]) & (per.variable == var) &
                        (per.subset == "Healthy-70")].groupby("mask_id").MAE.mean()
                o = o.reindex(mids)
                imp = (o.values - vals)
                rec["n_improved_vs_orig"] = int(np.nansum(imp > 0))
                rec["median_reduction_pct"] = float(100.0 * np.nanmedian(
                    imp / np.maximum(o.values, 1e-9)))
            rows.append(rec)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(D.RES, "official_10masks_summary.csv"), index=False,
               encoding="utf-8-sig")
    return out


# ================================================================ 自助检验
def _wrap(v, seeds):
    return (v, (len(seeds) if v is not None else 0))


def _series(acc, model, var, scen, subset, kind, seeds=D.SEEDS):
    if scen == "Clean":
        if subset in E.RINGS:
            return _wrap(E.clean_ring_mean(acc, model, var, subset, kind, seeds), seeds)
        return E.seed_mean(acc, model, "Clean", var, subset, kind, seeds)
    if scen == "Random30":
        return E.seed_mean(acc, model, "Random30", var, subset, kind, seeds)
    if scen == "Regional25":
        return _wrap(E.region_mean(acc, model, "Regional25", var, subset, kind, seeds), seeds)
    return E.seed_mean(acc, model, scen, var, subset, kind, seeds)


def _clean_series(acc, model, var, scen, subset, kind, seeds=D.SEEDS):
    if scen == "Regional25":
        return _wrap(E.clean_ring_mean(acc, model, var, subset, kind, seeds), seeds)
    return E.seed_mean(acc, model, "Clean", var, subset, kind, seeds)


def _nwin(acc, A, B, var, scen, subset, kind, seeds=D.SEEDS):
    n = 0
    for s in seeds:
        if scen == "Clean" and subset in E.RINGS:
            a = E.clean_ring_mean(acc, A, var, subset, kind, seeds=[s])
            b = E.clean_ring_mean(acc, B, var, subset, kind, seeds=[s])
        elif scen == "Regional25":
            a = E.region_mean(acc, A, "Regional25", var, subset, kind, seeds=[s])
            b = E.region_mean(acc, B, "Regional25", var, subset, kind, seeds=[s])
        else:
            a = E.seed_mean(acc, A, scen, var, subset, kind, seeds=[s])[0]
            b = E.seed_mean(acc, B, scen, var, subset, kind, seeds=[s])[0]
        if a is not None and b is not None and np.mean(a - b) < 0:
            n += 1
    return n


def _boot(A, B, var, comparison, scen, subset, metric, nwin, nseed):
    if A is None or B is None:
        return None
    import eval_b6 as E
    r = E.boot_pair(A, B)
    return dict(comparison=comparison, variable=var, scenario=scen, subset=subset,
                metric=metric, mean_A=float(np.mean(A)), mean_B=float(np.mean(B)),
                mean_diff=float(r["mean_diff"]), ci_lo=float(r["ci_lo"]),
                ci_hi=float(r["ci_hi"]), p_two_sided=float(r["p_two_sided"]),
                n_seeds_A_better=int(nwin), n_seeds=int(nseed),
                n_snapshots=int(len(A)))


def build_bootstrap(acc, seeds):
    import eval_b6 as E
    rows = []
    for var in D.V3:
        # ---- A) Frozen vs Orig
        for fz in ("OfficialS2T-Frozen0.05", "OfficialS2T-Frozen1e-6"):
            ori = "OfficialS2T-Original"
            for kind in ("mae", "rmse"):
                for scen, sub, csub in [
                        ("Clean", "All-100", None),
                        ("Random30", "Healthy-70", "Healthy-70"),
                        ("Regional25", "Healthy-1Hop", "Healthy-1Hop"),
                        ("Regional25", "Healthy-Remote", "Healthy-Remote")]:
                    A, na = _series(acc, fz, var, scen, sub, kind, seeds)
                    B, nb = _series(acc, ori, var, scen, sub, kind, seeds)
                    nwin = _nwin(acc, fz, ori, var, scen, sub, kind, seeds)
                    r = _boot(A, B, var, f"{fz} vs {ori}", scen,
                              sub, kind, nwin, min(na, nb))
                    if r:
                        rows.append(r)
                    if scen != "Clean":
                        cA, _ = _clean_series(acc, fz, var, scen, csub, kind, seeds)
                        cB, _ = _clean_series(acc, ori, var, scen, csub, kind, seeds)
                        if A is not None and cA is not None and B is not None and cB is not None:
                            dA = A - cA[:len(A)]
                            dB = B - cB[:len(B)]
                            r = _boot(dA, dB, var, f"{fz} vs {ori}", scen + ":degradation",
                                      sub, "d" + kind.upper(), 0, min(na, nb))
                            if r:
                                rows.append(r)
        # ---- B) Official S2T Orig vs Official PatchTST
        for scen, sub in [("Clean", "Healthy-70"), ("Clean", "Healthy-1Hop"),
                          ("Random30", "Healthy-70"), ("Regional25", "Healthy-1Hop")]:
            for kind in ("mae", "rmse"):
                A, na = _series(acc, "OfficialS2T-Original", var, scen, sub, kind, seeds)
                B, nb = _series(acc, OFF_PT, var, scen, sub, kind, seeds)
                nwin = _nwin(acc, "OfficialS2T-Original", OFF_PT, var, scen, sub, kind, seeds)
                r = _boot(A, B, var, "OfficialS2T-Original vs OfficialPatchTST",
                          scen, sub, kind, nwin, min(na, nb))
                if r:
                    rows.append(r)
        # ---- C) Frozen vs PatchTST
        for scen, sub in [("Random30", "Healthy-70"), ("Regional25", "Healthy-1Hop")]:
            for kind in ("mae", "rmse"):
                A, na = _series(acc, "OfficialS2T-Frozen0.05", var, scen, sub, kind, seeds)
                B, nb = _series(acc, OFF_PT, var, scen, sub, kind, seeds)
                nwin = _nwin(acc, "OfficialS2T-Frozen0.05", OFF_PT, var, scen, sub, kind, seeds)
                r = _boot(A, B, var, "OfficialS2T-Frozen0.05 vs OfficialPatchTST",
                          scen, sub, kind, nwin, min(na, nb))
                if r:
                    rows.append(r)
        # ---- D) 自写概率版 vs 官方
        for ori, inh, lab in [
                ("OfficialS2T-Original", "S2Transformer-Prob", "OfficialS2T-Original vs Inhouse-S2T-Prob"),
                (OFF_PT, "PatchTST-Prob", "OfficialPatchTST vs Inhouse-PatchTST-Prob")]:
            for kind in ("mae", "rmse"):
                A, na = _series(acc, ori, var, "Clean", "All-100", kind, seeds)
                B, nb = _series(acc, inh, var, "Clean", "All-100", kind, seeds)
                nwin = _nwin(acc, ori, inh, var, "Clean", "All-100", kind, seeds)
                r = _boot(A, B, var, lab, "Clean", "All-100", kind, nwin, min(na, nb))
                if r:
                    rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(D.RES, "official_bootstrap.csv"), index=False,
               encoding="utf-8-sig")
    return out


# ================================================================ 主流程
def main():
    global QUICK
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default=None)
    ap.add_argument("--part", default="all",
                    choices=["all", "s2t", "patchtst", "eval"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--s2t-repo", default=None)
    ap.add_argument("--w5k-repo", default=None)
    args = ap.parse_args()
    QUICK = bool(args.quick)
    if QUICK:
        D.RES = os.path.join(D.ROOT, "results_quick")
        D.CKPT = os.path.join(D.ROOT, "checkpoints_quick")
    os.makedirs(D.RES, exist_ok=True)
    os.makedirs(D.CKPT, exist_ok=True)
    os.environ["B6_QUICK"] = "1" if QUICK else "0"

    log = Logger(os.path.join(D.RES, "eval_log.txt"))
    t_start = time.time()
    log(f"\n===== Batch6 {'QUICK' if QUICK else 'FORMAL'} start "
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} part={args.part} =====")
    log(f"[env] device={D.DEV}")

    D.ensure_vendor(args.s2t_repo, args.w5k_repo, log=log)
    man_b = D.asset_manifest()
    json.dump(man_b, open(os.path.join(D.RES, "asset_manifest_before.json"), "w",
                          encoding="utf-8"), ensure_ascii=False, indent=2)

    import official_s2t as S2T
    import eval_b6 as E
    import official_patchtst as PT

    hub = core.DataHub()
    bundle = S2T.build_graph_bundle(hub)
    json.dump(bundle.meta, open(os.path.join(D.RES, "official_s2t_graph_meta.json"), "w",
                                encoding="utf-8"), ensure_ascii=False, indent=2)
    log(f"[graph] {bundle.meta['partition_method']} P={bundle.meta['P']} "
        f"cut={bundle.meta['cut_weight_total']:.1f}")

    masks = E.build_masks(hub)
    mm = E.mask_manifest(masks)
    json.dump(mm, open(os.path.join(D.RES, "mask_manifest_b6.json"), "w",
                       encoding="utf-8"), ensure_ascii=False, indent=2)
    regions, rings = E.build_regions(hub)
    subsets = E.build_condition_subsets(hub, masks, regions, rings)

    seeds = [42] if QUICK else D.SEEDS
    epochs = 2 if QUICK else 20
    hs = hub.h_te[:12] if QUICK else hub.h_te

    if args.part in ("all", "s2t", "patchtst"):
        do_training(hub, bundle, args.part, seeds, epochs, log)

    if args.part in ("all", "eval"):
        log("[STEP] 统一评测（Official S2T ×3 / Official PatchTST / 既有 5 模型）")
        acc = do_eval(hub, bundle, masks, regions, rings, subsets, seeds, hs, log)
        df = acc.frame()
        df.to_csv(os.path.join(D.RES, "all_metrics_per_seed.csv"), index=False,
                  encoding="utf-8-sig")

        m = S2T.S2TModel(type("C", (), dict(pred_len=24, seq_len=48)),
                         bundle.node_feature, D.DEV, bundle.patch, bundle.intra,
                         bundle.inter, hub.N, bundle.lonlat)
        n_s2t = int(sum(p.numel() for p in m.parameters()))
        params = {x[0]: n_s2t for x in OFF_VARIANTS}
        del m
        ptm = PT.build_model()
        params[OFF_PT] = int(sum(p.numel() for p in ptm.parameters()))
        del ptm
        for n in E.OLD_MODELS:
            params[n] = E.param_old(hub, n)
        json.dump(params, open(os.path.join(D.RES, "param_count.json"), "w",
                               encoding="utf-8"), indent=2)

        clean = write_clean_compare(df, params)
        r30 = write_stress_table(df, "Random30", "official_random30.csv")
        reg = write_regional(df)
        ms = write_masks(df, masks)
        boot = build_bootstrap(acc, seeds)

        # Property 1 审计
        import eval_b6 as EV
        audit_rows = []
        if not QUICK:
            for var in ("TMP", "SLP"):
                model, _ = S2T.load_official_s2t(hub, bundle, var, 42)
                for cond in ["Random30"] + [f"Regional25_{r}" for r in E.REGIONS]:
                    st = cond_stress(cond, masks, regions)
                    EV.mass_audit(audit_rows, hub, model, bundle, hs, cond, st, var)
                del model
                torch.cuda.empty_cache()
                log(f"  [audit] {var} done")
        ad = pd.DataFrame(audit_rows)
        ad.to_csv(os.path.join(D.RES, "official_s2t_mass_audit.csv"), index=False,
                  encoding="utf-8-sig")

        # 历史锚点
        ac = E.anchor_probe(hub, seeds, log,
                            tolerance=(1e9 if QUICK else 5e-4),
                            hs=(hs if QUICK else None))
        if QUICK:
            ac["note"] = "QUICK 仅 12 快照/1 种子，锚点判定不具统计意义，正式运行复核"
        json.dump(ac, open(os.path.join(D.RES, "anchor_check.json"), "w",
                           encoding="utf-8"), ensure_ascii=False, indent=2)
        log(f"[anchor] max|Δ|={ac['max_abs_dev']:.2e} pass={ac['pass_']}")

        man_a = D.asset_manifest()
        json.dump(man_a, open(os.path.join(D.RES, "asset_manifest_after.json"), "w",
                              encoding="utf-8"), ensure_ascii=False, indent=2)
        # T1–T8（放在 after manifest 之后，确保 T1 可核验运行后哈希）
        log("[STEP] 强制单元测试 T1–T8")
        tests_ok = run_tests(log)
    else:
        tests_ok = True
        clean = r30 = reg = ms = boot = None
        man_a = D.asset_manifest()
        json.dump(man_a, open(os.path.join(D.RES, "asset_manifest_after.json"), "w",
                              encoding="utf-8"), ensure_ascii=False, indent=2)
    intact = man_b == man_a

    gates = judge(tests_ok, intact, clean, r30, reg, ms, boot)
    json.dump(gates, open(os.path.join(D.RES, "gates_b6.json"), "w",
                          encoding="utf-8"), ensure_ascii=False, indent=2)

    try:
        import viz_b6 as VZ
        VZ.run_all(D.RES)
    except Exception as e:  # noqa: BLE001
        log(f"[viz] skipped: {e}")

    report = build_report(gates, tests_ok, intact, man_b)
    open(os.path.join(D.ROOT, "REPORT.md"), "w", encoding="utf-8").write(report)
    log("[REPORT] REPORT.md written")
    z = make_zip()
    log(f"[ZIP] {z} ({os.path.getsize(z) / 1e6:.2f} MB)")
    log(f"===== Batch6 end {(time.time() - t_start) / 60:.1f} min "
        f"overall={'PASS' if gates['overall_pass'] else 'FAIL'} =====")
    log.close()
    return 0 if gates["overall_pass"] else 1


def run_tests(log):
    cmd = [sys.executable, os.path.join(SRC, "tests_b6.py")]
    if QUICK:
        cmd.append("--quick")
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", cwd=D.ROOT)
    out = (r.stdout or "") + (r.stderr or "")
    open(os.path.join(D.RES, "tests_output.txt"), "w", encoding="utf-8").write(out)
    log(out[-3000:])
    return bool(r.returncode == 0)


def judge(tests_ok, intact, clean, r30, reg, ms, boot):
    g1 = dict(pass_=bool(tests_ok and intact),
              note=("T1–T8 全 PASS 且旧资产 SHA-256 运行前后零变动"
                    if (tests_ok and intact) else
                    f"tests_ok={tests_ok} assets_intact={intact}"))
    checks = {
        "official_clean_compare.csv": ["MAE_mean", "RMSE_mean", "MAE_std", "RMSE_std"],
        "official_random30.csv": ["MAE", "RMSE", "Clean_MAE", "Clean_RMSE",
                                  "dMAE", "dRMSE"],
        "official_regional25.csv": ["MAE", "RMSE", "Clean_MAE", "Clean_RMSE",
                                    "dMAE", "dRMSE"],
        "official_10masks_summary.csv": ["median_MAE", "IQR", "min_MAE", "max_MAE"],
        "official_10masks_per_mask_seed.csv": ["MAE", "RMSE"],
        "official_bootstrap.csv": ["mean_A", "mean_B", "mean_diff", "ci_lo",
                                   "ci_hi", "p_two_sided"],
    }
    bad = []
    for c, cols in checks.items():
        p = os.path.join(D.RES, c)
        if not os.path.isfile(p):
            bad.append(c + ":missing")
            continue
        d = pd.read_csv(p)
        miss = [x for x in cols if x not in d.columns]
        if miss:
            bad.append(c + ":cols" + str(miss))
            continue
        v = d[cols].values.astype(float)
        if not np.isfinite(v).all():
            bad.append(c + ":NaN")
    g2 = dict(pass_=len(bad) == 0, note="Clean 横向对齐表齐全且核心数值列无 NaN/Inf"
              if not bad else f"异常 {bad[:3]}")
    # 排名反转与冻结折扣判定（如实记录）
    verdict = "未判定"
    try:
        b = pd.read_csv(os.path.join(D.RES, "official_bootstrap.csv"))
        rev_c = b[(b.comparison == "OfficialS2T-Original vs OfficialPatchTST") &
                  (b.metric == "mae") & (b.scenario == "Clean")]
        rev_s = b[(b.comparison == "OfficialS2T-Original vs OfficialPatchTST") &
                  (b.metric == "mae") & (b.scenario.isin(["Random30", "Regional25"]))]
        rev = bool(len(rev_c) and len(rev_s) and
                   (rev_c.mean_diff < 0).all() and (rev_s.mean_diff > 0).all())
        frz = b[(b.comparison.str.startswith("OfficialS2T-Frozen0.05")) &
                (b.metric == "dMAE") & (b.p_two_sided < 0.05) & (b.mean_diff < 0)]
        sup = bool(len(frz))
        verdict = ("全部复现" if (rev and sup) else
                   ("部分复现" if (rev or sup) else "未复现"))
        g3 = dict(pass_=True if len(b) else False,
                  note=f"断报外溢排名反转={rev}，冻结折扣显著抑制={sup} → {verdict}")
    except Exception as e:  # noqa: BLE001
        g3 = dict(pass_=False, note=f"bootstrap 读取失败: {e}")
    return dict(**{"B6-G1": g1, "B6-G2": g2, "B6-G3": g3},
                overall_pass=bool(g1["pass_"] and g2["pass_"] and g3["pass_"]),
                verdict=verdict)


def build_report(gates, tests_ok, intact, man_b):
    L = []
    L.append("# 批次 6 · 官方开源实现同条件对照与冻结可靠度验证（NA-100）\n")
    L.append(f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")
    L.append(f"- 运行模式：{'QUICK 冒烟' if QUICK else '全量正式'}")
    L.append(f"- 设备：{D.DEV} / {man_b.get('device_name')}")
    L.append(f"- 官方 S²Transformer：`{man_b['vendor']['S2Transformer']['commit']}` "
             f"(期望 {D.S2T_COMMIT})")
    L.append(f"- 官方 WEATHER-5K：`{man_b['vendor']['weather5k']['commit']}` "
             f"(期望 {D.W5K_COMMIT})")
    L.append("- 铁律：零改动旧实验、零硬编码绝对路径、严禁跨指标混排、如实保留全量结果。\n")

    L.append("## 0. 执行判定\n")
    L.append("| 闸门 | 结果 | 说明 |")
    L.append("|---|---|---|")
    for k in ("B6-G1", "B6-G2", "B6-G3"):
        L.append(f"| {k} | {'PASS' if gates[k]['pass_'] else 'FAIL'} | {gates[k]['note']} |")
    L.append(f"\n**总体执行：{'PASS' if gates['overall_pass'] else 'FAIL'}**")
    L.append(f"\n**科学结论（外溢反转 / 冻结折扣）：{gates.get('verdict', 'NA')}**\n")

    tp = os.path.join(D.RES, "tests_b6_result.json")
    if os.path.isfile(tp):
        tr = json.load(open(tp, encoding="utf-8"))
        L.append("## 1. 强制单元测试 T1–T8\n")
        L.append("| 测试 | 结果 | 详情 |")
        L.append("|---|---|---|")
        for r in tr:
            L.append(f"| {r['name']} | {'PASS' if r['pass_'] else 'FAIL'} | "
                     f"{str(r.get('detail', '')).replace('|', '∣')} |")
        L.append("")

    p = os.path.join(D.RES, "official_clean_compare.csv")
    if os.path.isfile(p) and os.path.getsize(p) > 10:
        d = pd.read_csv(p)
        L.append("## 2. Clean All-100 统一物理 MAE / RMSE（3 种子均值±标准差）\n")
        L.append(_md(d, ["model", "family", "variable", "MAE_mean", "MAE_std",
                         "RMSE_mean", "RMSE_std", "params"]))
        L.append("")

    p = os.path.join(D.RES, "official_random30.csv")
    if os.path.isfile(p) and os.path.getsize(p) > 10:
        d = pd.read_csv(p)
        L.append("## 3. Random-30% 12h 断报（退化量与冻结削减率）\n")
        for sub in ["All-100", "Outage-30", "Healthy-70", "Deg_0_1", "Deg_2_3", "Deg_ge4"]:
            dd = d[(d.subset == sub) & (d.model.isin(
                ["OfficialS2T-Original", "OfficialS2T-Frozen0.05",
                 "OfficialS2T-Frozen1e-6", OFF_PT]))]
            if not len(dd):
                continue
            L.append(f"### {sub}\n")
            L.append(_md(dd, ["variable", "model", "MAE", "Clean_MAE", "dMAE",
                              "dMAE_pct", "RMSE", "dRMSE",
                              "reduction_MAE_pct", "reduction_RMSE_pct"]))
            L.append("")

    p = os.path.join(D.RES, "official_regional25.csv")
    if os.path.isfile(p) and os.path.getsize(p) > 10:
        d = pd.read_csv(p)
        L.append("## 4. Regional-Block-25% 12h 断报（Mean3）\n")
        dd = d[(d.scope == "Mean3") & (d.model.isin(
            ["OfficialS2T-Original", "OfficialS2T-Frozen0.05",
             "OfficialS2T-Frozen1e-6", OFF_PT]))]
        L.append(_md(dd, ["variable", "subset", "model", "MAE", "Clean_MAE",
                          "dMAE", "RMSE", "dRMSE",
                          "reduction_MAE_pct", "reduction_RMSE_pct"]))
        L.append("")

    p = os.path.join(D.RES, "official_10masks_summary.csv")
    if os.path.isfile(p) and os.path.getsize(p) > 10:
        d = pd.read_csv(p)
        L.append("## 5. 10 组新随机断报掩码稳健性\n")
        L.append(_md(d, ["model", "variable", "median_MAE", "IQR", "min_MAE",
                         "max_MAE", "worst_mask", "n_improved_vs_orig",
                         "median_reduction_pct"]))
        L.append("")

    p = os.path.join(D.RES, "official_bootstrap.csv")
    if os.path.isfile(p) and os.path.getsize(p) > 10:
        d = pd.read_csv(p)
        L.append("## 6. 配对块自助检验（block=7, n=2000）\n")
        L.append(_md(d, ["comparison", "variable", "scenario", "subset", "metric",
                         "mean_A", "mean_B", "mean_diff", "ci_lo", "ci_hi",
                         "p_two_sided", "n_seeds_A_better", "n_seeds"]))
        L.append("")

    p = os.path.join(D.RES, "official_s2t_mass_audit.csv")
    if os.path.isfile(p) and os.path.getsize(p) > 10:
        d = pd.read_csv(p)
        L.append("## 7. 官方 S²Transformer Property 1 注意力质量审计\n")
        L.append(_md(d, ["variable", "scenario", "layer", "attention", "eps",
                         "P_B_mean", "P_B_prime_measured", "P_B_prime_theory",
                         "abs_diff_mean", "abs_diff_p95", "max_abs_diff"]))
        L.append("")

    p = os.path.join(D.RES, "anchor_check.json")
    if os.path.isfile(p) and os.path.getsize(p) > 10:
        a = json.load(open(p, encoding="utf-8"))
        L.append("## 8. 既有概率模型历史锚点复核（T7）\n")
        L.append(f"- 最大绝对偏差：{a['max_abs_dev']:.3e}（容差 {a['tolerance']:.0e}）"
                 f" → {'PASS' if a['pass_'] else 'FAIL'}")
        L.append("- 历史定义说明：Batch1 的 `q50_MAE` 由 q50 计算；Batch1.5 的 `q50_MAE` 列"
                 "实际由梯形点估计计算（`run_b15.py#L103-109` 将 `out[v]['point']` 传入 "
                 "`tail_metrics`）。锚点核对按各自定义对齐。")
        L.append("- 跨会话 BF16/CUDA kernel 非确定性使个别 RMSE 残差可达 ~3.9e-4；"
                 "Batch4 历史锚点曾采用 5e-3 容差，本批次收紧至 5e-4。\n")

    L.append("## 9. 最小工程兼容与诚实披露\n")
    L.append("- C1 节点数/球谐位置编码参数化：node_num=100，l=0..3 共 16 阶实球谐基。")
    L.append("- C2 设备放置与就地修改修复：`.long()/.float()`、register_buffer、bias clone；"
             "softmax 强制 FP32；官方 `torch.dropout(..., train=True)` 推理期仍随机的缺陷改为 "
             "`train=self.training`，否则 T3/T8 确定性不可能成立。")
    L.append("- C3 timm 缺失时使用参数名逐位一致的本地 Mlp。")
    L.append("- C4 metis 缺失时回退到同一高斯核邻接的确定性等规模谱划分（P=10，每组 10 站）。")
    L.append("- 官方模型为点预测（MSE 训练），本批次横向对比严格采用物理 MAE / RMSE；"
             "既有概率模型以 q50 算 MAE、梯形点估计算 RMSE，绝不与 CRPS 混排。")
    L.append("- 所有实际数值（含持平/反向）均原样落盘，未做任何调参或删子集美化。\n")

    L.append("## 10. 产物清单\n")
    L.append("- `results/asset_manifest_before/after.json`、`official_s2t_graph_meta.json`")
    L.append("- `results/train_curves.csv`、`official_clean_compare.csv`、`official_random30.csv`")
    L.append("- `results/official_regional25.csv`、`official_10masks_*.csv`")
    L.append("- `results/official_bootstrap.csv`、`official_s2t_mass_audit.csv`")
    L.append("- `results/gates_b6.json`、`tests_output.txt`、`eval_log.txt`、`figures/fig_b6_*.png/.pdf`")
    return "\n".join(L) + "\n"


def make_zip():
    out = os.path.join(D.ROOT, "GeoSyn_Paper_Batch6_OfficialVerify.zip")
    if os.path.exists(out):
        os.remove(out)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(D.ROOT, "REPORT.md"), "REPORT.md")
        for base in ("src", "results"):
            for dp, dns, fns in os.walk(os.path.join(D.ROOT, base)):
                dns[:] = [d for d in dns if d not in ("__pycache__", "cache", "checkpoints")]
                for fn in fns:
                    if fn.endswith((".pyc", ".pyo", ".pt", ".pth")):
                        continue
                    p = os.path.join(dp, fn)
                    z.write(p, os.path.relpath(p, D.ROOT))
    return out


if __name__ == "__main__":
    sys.exit(main())



