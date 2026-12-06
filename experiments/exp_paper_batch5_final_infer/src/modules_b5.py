# -*- coding: utf-8 -*-
"""批次5 · M1–M4 纯推理模块（0 重新训练 / 0 backward / 0 改权重）。"""
import json
import os
import time

import numpy as np
import pandas as pd

import discover_b5 as D
import engine_b5 as E
import core

P = D.P
PP = D.PP
DEV = D.DEV
V3 = D.V3
SEEDS = D.SEEDS
BACKBONES = ["stg", "s2t", "gwnet"]
BK_PRETTY = {"stg": "STG-NoRel", "s2t": "S2Transformer-Prob", "gwnet": "GraphWaveNet-Prob"}


def _subsets_random(hub, stress, healthy):
    buckets, _ = P.random_degree_buckets(hub, stress, healthy)
    return {"All-100": np.arange(hub.N), "Outage-30": stress, "Healthy-70": healthy,
            "Deg_0_1": buckets["Deg_0_1"], "Deg_2_3": buckets["Deg_2_3"],
            "Deg_ge4": buckets["Deg_ge4"]}


def _rows_from(num_c, den_c, num_s, den_s, idx, extra):
    out = []
    for v in V3:
        c = E.cell_crps(num_c[v], den_c[v], idx)
        s = E.cell_crps(num_s[v], den_s[v], idx)
        r = dict(extra)
        r.update(variable=v, CRPS_clean=c, CRPS_stress=s, dCRPS=s - c,
                 dCRPS_pct=(s - c) / max(c, 1e-9) * 100.0,
                 n_labels_clean=int(den_c[v][:, idx].sum()),
                 n_labels_stress=int(den_s[v][:, idx].sum()))
        out.append(r)
    return out


# ================================================================ M1 填补器反事实
M1_SCHEMES = ["LOCF", "ClimMean", "IDW-Local8(m=0)", "IDW-Global8(m=0)",
              "IDW-Global8(m=1)", "Frozen+Rel(LOCF)"]


def _infer_scheme(hub, norel, relm, hs, scheme, stress, impL, impG):
    if scheme == "Frozen+Rel(LOCF)":
        return E.infer_nd(hub, relm, hs, stress=stress, rel_mode="w12", mask_tail=12,
                          offset=0, imput=None, mask_valid=False, bs=256)
    if stress is None:
        return E.infer_nd(hub, norel, hs, bs=256)
    if scheme == "LOCF":
        return E.infer_nd(hub, norel, hs, stress=stress, rel_mode="w12", mask_tail=12, bs=256)
    if scheme == "ClimMean":
        z = np.zeros((len(hs), len(stress), 12, 6), np.float32)
        return E.infer_nd(hub, norel, hs, stress=stress, rel_mode="w12", mask_tail=12,
                          imput=z, mask_valid=False, bs=256)
    if scheme == "IDW-Local8(m=0)":
        return E.infer_nd(hub, norel, hs, stress=stress, rel_mode="w12", mask_tail=12,
                          imput=impL, mask_valid=False, bs=256)
    if scheme == "IDW-Global8(m=0)":
        return E.infer_nd(hub, norel, hs, stress=stress, rel_mode="w12", mask_tail=12,
                          imput=impG, mask_valid=False, bs=256)
    if scheme == "IDW-Global8(m=1)":
        return E.infer_nd(hub, norel, hs, stress=stress, rel_mode="w12", mask_tail=12,
                          imput=impG, mask_valid=True, bs=256)
    raise ValueError(scheme)


def run_m1(hub, seeds, log, quick=False):
    t0 = time.time()
    hs = hub.h_te
    stress, healthy = core.outage_indices(hub)
    blocks = P.regional_blocks_25(hub)
    rings = {nm: P.directed_hop_rings(hub, idx)[0] for nm, idx in blocks.items()}
    subs = _subsets_random(hub, stress, healthy)
    log("[M1] 预计算 IDW 插补表（Random-30 + 3 区域块）...")
    impL = E.make_idw(hub, hs, stress, healthy, "local")
    impG = E.make_idw(hub, hs, stress, healthy, "global")
    imp_reg = {}
    for nm, oidx in blocks.items():
        hh = np.setdiff1d(np.arange(hub.N), oidx)
        imp_reg[nm] = dict(local=E.make_idw(hub, hs, oidx, hh, "local"),
                           global_=E.make_idw(hub, hs, oidx, hh, "global"))
    log(f"[M1] IDW 预计算完成 {time.time()-t0:.0f}s")

    rows = []
    snap = {}
    for kind in BACKBONES:
        for sd in seeds:
            norel = E.load_backbone(kind, sd, hub, rel=False)
            relm = E.load_backbone(kind, sd, hub, rel=True)
            clean_n = E.infer_nd(hub, norel, hs, bs=256)
            clean_r = E.infer_nd(hub, relm, hs, bs=256)
            # ---- Random-30 (12h)
            for scheme in M1_SCHEMES:
                o = _infer_scheme(hub, norel, relm, hs, scheme, stress,
                                  impL, impG)
                cl = clean_r if scheme.startswith("Frozen") else clean_n
                for sub, idx in subs.items():
                    rows += _rows_from(cl["num"], cl["den"], o["num"], o["den"], idx,
                                       dict(backbone=kind, scheme=scheme,
                                            scenario="Random30", subset=sub, seed=sd))
                for v in V3:
                    snap[("Random30", "Healthy-70", kind, sd, scheme, v)] = \
                        E.snap_crps(o["num"][v], o["den"][v], healthy)
            # ---- Regional-25 (Mean3, 12h)
            for scheme in M1_SCHEMES:
                per_blk = {}
                for nm, oidx in blocks.items():
                    br = imp_reg[nm]
                    per_blk[nm] = _infer_scheme(hub, norel, relm, hs, scheme, oidx,
                                                br["local"], br["global_"])
                cl = clean_r if scheme.startswith("Frozen") else clean_n
                for rn in ["Outage_0Hop", "Healthy_1Hop", "Healthy_2Hop",
                           "Healthy_Remote_ge3Hop", "Healthy_All"]:
                    for v in V3:
                        c = float(np.mean([E.cell_crps(cl["num"][v], cl["den"][v],
                                                       rings[nm][rn]) for nm in blocks]))
                        s = float(np.mean([E.cell_crps(per_blk[nm]["num"][v],
                                                       per_blk[nm]["den"][v],
                                                       rings[nm][rn]) for nm in blocks]))
                        nl_c = int(np.mean([cl["den"][v][:, rings[nm][rn]].sum() for nm in blocks]))
                        nl_s = int(np.mean([per_blk[nm]["den"][v][:, rings[nm][rn]].sum()
                                            for nm in blocks]))
                        rows.append(dict(backbone=kind, scheme=scheme, scenario="Regional25",
                                         subset=rn, seed=sd, variable=v,
                                         CRPS_clean=c, CRPS_stress=s, dCRPS=s - c,
                                         dCRPS_pct=(s - c) / max(c, 1e-9) * 100.0,
                                         n_labels_clean=nl_c, n_labels_stress=nl_s))
                        if rn == "Healthy_1Hop":
                            snap[("Regional25", "Healthy_1Hop", kind, sd, scheme, v)] = E.mean3(
                                [E.snap_crps(per_blk[nm]["num"][v], per_blk[nm]["den"][v],
                                             rings[nm][rn]) for nm in blocks])
            log(f"  [M1] {BK_PRETTY[kind]}@{sd} 完成 ({time.time()-t0:.0f}s)")
            del norel, relm, clean_n, clean_r
    det = pd.DataFrame(rows)
    det.to_csv(os.path.join(D.RES, "m1_imputation_per_seed.csv"), index=False,
               encoding="utf-8-sig")
    agg = det.groupby(["backbone", "scheme", "scenario", "subset", "variable"],
                      as_index=False).agg(
        CRPS_clean=("CRPS_clean", "mean"), CRPS_stress=("CRPS_stress", "mean"),
        dCRPS=("dCRPS", "mean"), dCRPS_pct=("dCRPS_pct", "mean"),
        n_labels_clean=("n_labels_clean", "first"), n_labels_stress=("n_labels_stress", "first"))
    agg.to_csv(os.path.join(D.RES, "m1_imputation_counterfactual.csv"), index=False,
               encoding="utf-8-sig")

    # ---- 配对块自助：Frozen+Rel vs 其余 5 种
    brow = []
    frz = "Frozen+Rel(LOCF)"
    for kind in BACKBONES:
        for scen, sub in [("Random30", "Healthy-70"), ("Regional25", "Healthy_1Hop")]:
            for scheme in M1_SCHEMES:
                if scheme == frz:
                    continue
                for v in V3:
                    da = np.mean([snap[(scen, sub, kind, sd, scheme, v)] for sd in seeds], 0)
                    db = np.mean([snap[(scen, sub, kind, sd, frz, v)] for sd in seeds], 0)
                    r = E.pair_boot(da, db, block=14, n=2000)
                    wins = 0
                    for sd in seeds:
                        cs = float(np.mean(snap[(scen, sub, kind, sd, scheme, v)]))
                        cf = float(np.mean(snap[(scen, sub, kind, sd, frz, v)]))
                        wins += int(cf < cs)
                    brow.append(dict(backbone=kind, compare=f"{scheme}-{frz}", scenario=scen,
                                     subset=sub, variable=v, block=14,
                                     mean_diff=r["mean_diff"], ci_lo=r["ci_lo"],
                                     ci_hi=r["ci_hi"], p_one_sided=r["p_one_sided"],
                                     p_two_sided=r["p_two_sided"],
                                     n_seeds_win=wins, n_seeds=len(seeds)))
    bdf = pd.DataFrame(brow)
    bdf.to_csv(os.path.join(D.RES, "m1_imputation_bootstrap.csv"), index=False,
               encoding="utf-8-sig")
    log(f"[M1] 完成 {time.time()-t0:.0f}s")
    return dict(det=det, agg=agg, boot=bdf)


# ================================================================ 联合块自助（复制批次4）
def joint_bootstrap(D00, D10, D01, D11, blocks=(7, 14, 28), n_boot=2000, seed=42):
    S = len(D00)
    out = []
    I_obs = D11 - D10 - D01 + D00
    for blk in blocks:
        blk = int(min(blk, S))
        nb = int(np.ceil(S / blk))
        rng = np.random.default_rng(seed)
        starts = rng.integers(0, S, size=(n_boot, nb))
        idx = (starts[:, :, None] + np.arange(blk)[None, None, :]) % S
        idx = idx.reshape(n_boot, -1)[:, :S]
        b00 = D00[idx].mean(1); b10 = D10[idx].mean(1)
        b01 = D01[idx].mean(1); b11 = D11[idx].mean(1)
        I = b11 - b10 - b01 + b00
        n_ge0 = int((I >= 0).sum()); n_le0 = int((I <= 0).sum())
        p_ge0 = (n_ge0 + 1) / (n_boot + 1); p_le0 = (n_le0 + 1) / (n_boot + 1)
        out.append(dict(block=blk, n_boot=n_boot, I_mean=float(I_obs.mean()),
                        ci_lo=float(np.quantile(I, 0.025)), ci_hi=float(np.quantile(I, 0.975)),
                        n_ge0=n_ge0, p_ge0=float(p_ge0), p_le0=float(p_le0),
                        p_two_sided=float(min(1.0, 2 * min(p_ge0, p_le0))),
                        D00=float(D00.mean()), D10=float(D10.mean()),
                        D01=float(D01.mean()), D11=float(D11.mean())))
    return out


# ================================================================ M2 冻结 2×2
M2_CFG = [("Frozen-NoRel", False, False), ("Frozen-LocRel", True, False),
          ("Frozen-SynRel", False, True), ("Frozen-DualRel", True, True)]


def run_m2(hub, seeds, log, quick=False):
    t0 = time.time()
    hs = hub.h_te
    stress, healthy = core.outage_indices(hub)
    subs = _subsets_random(hub, stress, healthy)
    blocks = P.regional_blocks_25(hub)
    rings = {nm: P.directed_hop_rings(hub, idx)[0] for nm, idx in blocks.items()}
    rows_r, rows_g = [], []
    dmap = {}
    for name, lr, sr in M2_CFG:
        for sd in seeds:
            m = D.M15.GeoSynSTGAbl(hub, lr, sr).to(DEV)
            m.load_state_dict(__import__("torch").load(
                os.path.join(D.BATCH15_CK, f"norel_{sd}.pt"), map_location=DEV), strict=True)
            m.eval()
            clean = E.infer_nd(hub, m, hs, bs=256)
            rand = E.infer_nd(hub, m, hs, stress=stress, rel_mode="w12", mask_tail=12, bs=256)
            for sub, idx in subs.items():
                for v in V3:
                    c = E.snap_crps(clean["num"][v], clean["den"][v], idx)
                    s = E.snap_crps(rand["num"][v], rand["den"][v], idx)
                    dmap[(name, sd, "Random30", sub, v)] = s - c
                    if sd == seeds[0]:
                        rows_r.append(dict(config=name, subset=sub, variable=v,
                                           CRPS_clean=float(c.mean()), CRPS_stress=float(s.mean()),
                                           dCRPS=float((s - c).mean()),
                                           dCRPS_pct=float((s - c).mean() /
                                                           max(c.mean(), 1e-9) * 100)))
            reg = {}
            for nm, oidx in blocks.items():
                reg[nm] = E.infer_nd(hub, m, hs, stress=oidx, rel_mode="w12",
                                     mask_tail=12, bs=256)
            for rn in ["Healthy_1Hop", "Healthy_2Hop", "Healthy_Remote_ge3Hop", "Healthy_All"]:
                for v in V3:
                    cs = E.mean3([E.snap_crps(clean["num"][v], clean["den"][v], rings[nm][rn])
                                  for nm in blocks])
                    ss = E.mean3([E.snap_crps(reg[nm]["num"][v], reg[nm]["den"][v],
                                              rings[nm][rn]) for nm in blocks])
                    dmap[(name, sd, "Regional25", rn, v)] = ss - cs
                    if sd == seeds[0]:
                        rows_g.append(dict(config=name, ring=rn, variable=v,
                                           CRPS_clean=float(cs.mean()), CRPS_stress=float(ss.mean()),
                                           dCRPS=float((ss - cs).mean()),
                                           dCRPS_pct=float((ss - cs).mean() /
                                                           max(cs.mean(), 1e-9) * 100)))
            del m
            log(f"  [M2] {name}@{sd} 完成 ({time.time()-t0:.0f}s)")
    pd.DataFrame(rows_r).to_csv(os.path.join(D.RES, "m2_frozen_2x2_random30.csv"),
                                index=False, encoding="utf-8-sig")
    pd.DataFrame(rows_g).to_csv(os.path.join(D.RES, "m2_frozen_2x2_regional25.csv"),
                                index=False, encoding="utf-8-sig")

    # ---- 交互量
    cells = [("00", "Frozen-NoRel"), ("10", "Frozen-LocRel"),
             ("01", "Frozen-SynRel"), ("11", "Frozen-DualRel")]
    irows, iper = [], []
    for scen, subset_list in [("Random30", ["All-100", "Outage-30", "Healthy-70",
                                            "Deg_0_1", "Deg_2_3", "Deg_ge4"]),
                              ("Regional25", ["Healthy_1Hop", "Healthy_2Hop",
                                              "Healthy_Remote_ge3Hop", "Healthy_All"])]:
        for sub in subset_list:
            for v in V3:
                Dm = {tag: np.mean([dmap[(nm, sd, scen, sub, v)] for sd in seeds], 0)
                      for tag, nm in cells}
                I_seeds = {sd: float((dmap[("Frozen-DualRel", sd, scen, sub, v)]
                                      - dmap[("Frozen-LocRel", sd, scen, sub, v)]
                                      - dmap[("Frozen-SynRel", sd, scen, sub, v)]
                                      + dmap[("Frozen-NoRel", sd, scen, sub, v)]).mean())
                           for sd in seeds}
                neg = int(sum(1 for x in I_seeds.values() if x < 0))
                for r in joint_bootstrap(Dm["00"], Dm["10"], Dm["01"], Dm["11"]):
                    irows.append(dict(scenario=scen, subset=sub, variable=v, **r,
                                      seeds_neg_count=neg, seeds_total=len(seeds)))
                for sd in seeds:
                    d = {tag: dmap[(nm, sd, scen, sub, v)] for tag, nm in cells}
                    iper.append(dict(scenario=scen, subset=sub, variable=v, seed=sd,
                                     I_seed=I_seeds[sd]))
    idf = pd.DataFrame(irows)
    idf.to_csv(os.path.join(D.RES, "m2_frozen_2x2_interaction.csv"), index=False,
               encoding="utf-8-sig")

    # ---- Property 1 超节点断报质量审计
    audit = []
    norel = E.load_backbone("stg", seeds[0], hub, rel=False)
    dual = E.load_backbone("stg", seeds[0], hub, rel=True)
    hs = hs
    scenarios = [("Random30", stress)]
    for nm, oidx in blocks.items():
        scenarios.append((f"Regional-{nm}", oidx))
    for scen, sidx in scenarios:
        A0 = E.sup_attn_series(hub, norel, hs, sidx, mask_tail=12, use_rel=False)
        A1 = E.sup_attn_series(hub, dual, hs, sidx, mask_tail=12, use_rel=True)
        # rel per snapshot
        mk = hub.mask.detach().cpu().numpy() > 0.5
        rel = np.zeros((len(hs), hub.N), np.float32)
        for bi, h in enumerate(hs):
            rel[bi] = mk[:, h - 11:h + 1, :].mean(axis=(1, 2))
            rel[bi, sidx] = 0.0
        rel_t = __import__("torch").tensor(rel, device=DEV)
        PB0 = A0[:, :, :, sidx].sum(-1).mean(1)                 # [S,M]
        PBm = A1[:, :, :, sidx].sum(-1).mean(1)                 # [S,M]
        # per-head theory
        S, H, M, N = A0.shape
        th = np.zeros((S, H, M), np.float32)
        for s in range(S):
            rr = (rel[s] + 0.05)
            for hh in range(H):
                w = A0[s, hh] * rr[None, :]
                a1 = w / w.sum(-1, keepdims=True)
                th[s, hh] = a1[:, sidx].sum(-1)
        PBth = th.mean(1)
        for m in range(M):
            p0 = float(PB0[:, m].mean()); pm = float(PBm[:, m].mean())
            pt = float(PBth[:, m].mean())
            pb = p0
            binv = (pb / 21.0) / (1 - pb + pb / 21.0) if pb > 0 else 0.0
            audit.append(dict(scenario=scen, supernode=m, P_B=p0,
                              P_B_prime_measured=pm, P_B_prime_theory=pt,
                              P_B_prime_binary=float(binv),
                              abs_diff_measured_theory=abs(pm - pt)))
        p0all = PB0.mean(0)
        audit.append(dict(scenario=scen + "_ALL", supernode=-1,
                          P_B=float(p0all.mean()),
                          P_B_prime_measured=float(PBm.mean()),
                          P_B_prime_theory=float(PBth.mean()),
                          P_B_prime_binary=float(np.mean(
                              (p0all / 21.0) / (1 - p0all + p0all / 21.0))),
                          abs_diff_measured_theory=abs(float(PBm.mean()) - float(PBth.mean())),
                          P_B_min=float(p0all.min()), P_B_median=float(np.median(p0all)),
                          P_B_max=float(p0all.max())))
    adf = pd.DataFrame(audit)
    adf.to_csv(os.path.join(D.RES, "m2_supernode_mass_audit.csv"), index=False,
               encoding="utf-8-sig")
    log(f"[M2] 完成 {time.time()-t0:.0f}s")
    return dict(random30=pd.DataFrame(rows_r), regional=pd.DataFrame(rows_g),
                interaction=idf, audit=adf)


# ================================================================ M3a eps 扫描
EPS_LIST = [1e-6, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, float("inf")]


def _eps_label(e):
    if not np.isfinite(e):
        return "inf"
    return f"{e:g}"


def run_m3a(hub, seeds, log, quick=False):
    t0 = time.time()
    hs = hub.h_te
    stress, healthy = core.outage_indices(hub)
    blocks = P.regional_blocks_25(hub)
    rings = {nm: P.directed_hop_rings(hub, idx)[0] for nm, idx in blocks.items()}
    rows = []
    for kind in BACKBONES:
        for sd in seeds:
            for treatment, eps, hard in ([("HardMask", None, True)] +
                                         [("eps", e, False) for e in EPS_LIST]):
                if treatment == "HardMask":
                    m = E.load_backbone(kind, sd, hub, eps=0.05, hard=True)
                    label = "HardMask"
                else:
                    m = E.load_backbone(kind, sd, hub, eps=eps)
                    label = _eps_label(eps)
                clean = E.infer_nd(hub, m, hs, bs=256)
                conds = [("Random30-3h-Healthy70", stress, healthy, 3),
                         ("Random30-12h-Healthy70", stress, healthy, 12)]
                for cname, sidx, hidx, dur in conds:
                    o = E.infer_nd(hub, m, hs, stress=sidx, rel_mode="w12",
                                   mask_tail=dur, bs=256)
                    for v in V3:
                        c = E.cell_crps(clean["num"][v], clean["den"][v], hidx)
                        s = E.cell_crps(o["num"][v], o["den"][v], hidx)
                        rows.append(dict(backbone=kind, eps_label=label, treatment=treatment,
                                         scenario=cname, variable=v, seed=sd,
                                         CRPS_clean=c, CRPS_stress=s, dCRPS=s - c,
                                         dCRPS_pct=(s - c) / max(c, 1e-9) * 100))
                # Regional 1-Hop Mean3
                rs = {v: [] for v in V3}; rc = {v: [] for v in V3}
                for nm, oidx in blocks.items():
                    o = E.infer_nd(hub, m, hs, stress=oidx, rel_mode="w12",
                                   mask_tail=12, bs=256)
                    idxr = rings[nm]["Healthy_1Hop"]
                    for v in V3:
                        rc[v].append(E.cell_crps(clean["num"][v], clean["den"][v], idxr))
                        rs[v].append(E.cell_crps(o["num"][v], o["den"][v], idxr))
                for v in V3:
                    c = float(np.mean(rc[v])); s = float(np.mean(rs[v]))
                    rows.append(dict(backbone=kind, eps_label=label, treatment=treatment,
                                     scenario="Regional25-1Hop-Mean3", variable=v, seed=sd,
                                     CRPS_clean=c, CRPS_stress=s, dCRPS=s - c,
                                     dCRPS_pct=(s - c) / max(c, 1e-9) * 100))
                del m
            log(f"  [M3a] {BK_PRETTY[kind]}@{sd} 完成 ({time.time()-t0:.0f}s)")
    det = pd.DataFrame(rows)
    det.to_csv(os.path.join(D.RES, "m3_eps_sweep_per_seed.csv"), index=False,
               encoding="utf-8-sig")
    agg = det.groupby(["backbone", "eps_label", "treatment", "scenario", "variable"],
                      as_index=False).agg(
        CRPS_clean=("CRPS_clean", "mean"), CRPS_stress=("CRPS_stress", "mean"),
        dCRPS=("dCRPS", "mean"), dCRPS_pct=("dCRPS_pct", "mean"),
        dCRPS_pct_std=("dCRPS_pct", "std"))
    agg["dCRPS_pct_std"] = agg["dCRPS_pct_std"].fillna(0.0)
    # 3 变量平均
    m3v = agg.groupby(["backbone", "eps_label", "treatment", "scenario"], as_index=False).agg(
        dCRPS_pct_mean3=("dCRPS_pct", "mean"))
    agg.to_csv(os.path.join(D.RES, "m3_eps_sweep.csv"), index=False, encoding="utf-8-sig")
    m3v.to_csv(os.path.join(D.RES, "m3_eps_sweep_mean3.csv"), index=False,
               encoding="utf-8-sig")
    log(f"[M3a] 完成 {time.time()-t0:.0f}s")
    return dict(det=det, agg=agg, mean3=m3v)


# ================================================================ M3b OutageAug 叠加
def _load_aug(hub, sd, rel):
    import torch
    m = D.M15.GeoSynSTGAbl(hub, True, True).to(DEV) if rel else \
        D.M15.GeoSynSTGAbl(hub, False, False).to(DEV)
    m.load_state_dict(torch.load(os.path.join(D.BATCH4_AUG, f"norel_aug_{sd}.pt"),
                                 map_location=DEV), strict=True)
    m.eval()
    return m


def run_m3b(hub, seeds, log, quick=False):
    t0 = time.time()
    hs = hub.h_te
    stress, healthy = core.outage_indices(hub)
    blocks = P.regional_blocks_25(hub)
    rings = {nm: P.directed_hop_rings(hub, idx)[0] for nm, idx in blocks.items()}
    groups = ["STG-NoRel(orig)", "Frozen+Rel", "GeoSynSTG(DualRel)",
              "OutageAug-NoRel", "OutageAug+FrozenRel"]
    ev = {}
    for g in groups:
        for sd in seeds:
            if g == "STG-NoRel(orig)":
                m = E.load_backbone("stg", sd, hub, rel=False)
            elif g == "Frozen+Rel":
                m = E.load_backbone("stg", sd, hub, rel=True)
            elif g == "GeoSynSTG(DualRel)":
                m = E.load_na100_key("dualrel", sd, hub)
            elif g == "OutageAug-NoRel":
                m = _load_aug(hub, sd, rel=False)
            else:
                m = _load_aug(hub, sd, rel=True)
            clean = E.infer_nd(hub, m, hs, bs=256)
            o3 = E.infer_nd(hub, m, hs, stress=stress, rel_mode="w12", mask_tail=3, bs=256)
            o12 = E.infer_nd(hub, m, hs, stress=stress, rel_mode="w12", mask_tail=12, bs=256)
            reg = {nm: E.infer_nd(hub, m, hs, stress=oidx, rel_mode="w12",
                                  mask_tail=12, bs=256) for nm, oidx in blocks.items()}
            ev[(g, sd)] = dict(clean=clean, o3=o3, o12=o12, reg=reg)
            del m
            log(f"  [M3b] {g}@{sd} 完成 ({time.time()-t0:.0f}s)")

    if quick:
        seeds_use = seeds[:1]
    else:
        seeds_use = seeds
    rows = []
    for g in groups:
        for cond in ["Clean", "Random30-3h-Healthy70", "Random30-12h-Healthy70",
                     "Regional25-1Hop", "Regional25-2Hop", "Regional25-Remote",
                     "Regional25-HealthyAll"]:
            for v in V3:
                cs, ss = [], []
                for sd in seeds_use:
                    e = ev[(g, sd)]
                    if cond == "Clean":
                        c = E.cell_crps(e["clean"]["num"][v], e["clean"]["den"][v], healthy)
                        s = c
                    elif cond == "Random30-3h-Healthy70":
                        c = E.cell_crps(e["clean"]["num"][v], e["clean"]["den"][v], healthy)
                        s = E.cell_crps(e["o3"]["num"][v], e["o3"]["den"][v], healthy)
                    elif cond == "Random30-12h-Healthy70":
                        c = E.cell_crps(e["clean"]["num"][v], e["clean"]["den"][v], healthy)
                        s = E.cell_crps(e["o12"]["num"][v], e["o12"]["den"][v], healthy)
                    else:
                        rn = {"Regional25-1Hop": "Healthy_1Hop",
                              "Regional25-2Hop": "Healthy_2Hop",
                              "Regional25-Remote": "Healthy_Remote_ge3Hop",
                              "Regional25-HealthyAll": "Healthy_All"}[cond]
                        c = float(np.mean([E.cell_crps(e["clean"]["num"][v], e["clean"]["den"][v],
                                                       rings[nm][rn]) for nm in blocks]))
                        s = float(np.mean([E.cell_crps(e["reg"][nm]["num"][v],
                                                       e["reg"][nm]["den"][v],
                                                       rings[nm][rn]) for nm in blocks]))
                    cs.append(c); ss.append(s)
                c = float(np.mean(cs)); s = float(np.mean(ss))
                rows.append(dict(group=g, condition=cond, variable=v,
                                 CRPS_clean=c, CRPS_stress=s, dCRPS=s - c,
                                 dCRPS_pct=(s - c) / max(c, 1e-9) * 100,
                                 seed_std=float(np.std([ss[i] - cs[i] for i in range(len(cs))],
                                                       ddof=1)) if len(cs) > 1 else 0.0,
                                 n_seeds=len(seeds_use)))
    cdf = pd.DataFrame(rows)
    cdf.to_csv(os.path.join(D.RES, "m3_outage_aug_compose.csv"), index=False,
               encoding="utf-8-sig")

    # bootstrap: OutageAug+Rel vs OutageAug, and vs Frozen+Rel
    def series(g, cond, v, sd):
        e = ev[(g, sd)]
        if cond == "Random30-12h-Healthy70":
            o = e["o12"]
        else:
            o = e["o3"]
        return E.snap_crps(o["num"][v], o["den"][v], healthy)

    brows = []
    for cand, base in [("OutageAug+FrozenRel", "OutageAug-NoRel"),
                       ("OutageAug+FrozenRel", "Frozen+Rel")]:
        for cond in ["Random30-3h-Healthy70", "Random30-12h-Healthy70"]:
            for v in V3:
                da = np.mean([series(cand, cond, v, sd) for sd in seeds_use], 0)
                db = np.mean([series(base, cond, v, sd) for sd in seeds_use], 0)
                r = E.pair_boot(da, db, block=14, n=2000)
                brows.append(dict(compare=f"{cand}-{base}", condition=cond, variable=v,
                                  block=14, **{k: r[k] for k in
                                               ("mean_diff", "ci_lo", "ci_hi",
                                                "p_one_sided", "p_two_sided")}))
    bdf = pd.DataFrame(brows)
    bdf.to_csv(os.path.join(D.RES, "m3_outage_aug_bootstrap.csv"), index=False,
               encoding="utf-8-sig")
    log(f"[M3b] 完成 {time.time()-t0:.0f}s")
    return dict(table=cdf, boot=bdf)


# ================================================================ M4 断报 Onset / Recovery
ONSET_DUR = [0, 1, 2, 3, 4, 6, 9, 12]
RECOV_R = [0, 1, 2, 3, 4, 6, 9, 12]
REL_MODES = ["w12", "w6", "exp3"]


def run_m4(hub, seeds, log, quick=False):
    t0 = time.time()
    hs = hub.h_te
    stress, healthy = core.outage_indices(hub)
    rows_o, rows_r = [], []
    for kind in BACKBONES:
        for sd in seeds:
            models = {False: E.load_backbone(kind, sd, hub, rel=False),
                      True: E.load_backbone(kind, sd, hub, rel=True)}
            # NoRel：rel_mode 无效，只算一次
            clean_n = E.infer_nd(hub, models[False], hs, bs=256)
            for dur in ONSET_DUR:
                o = E.infer_nd(hub, models[False], hs, stress=stress, rel_mode="w12",
                               mask_tail=dur, bs=256) if dur > 0 else clean_n
                for sub, idx in [("Healthy-70", healthy), ("All-100", np.arange(hub.N))]:
                    for v in V3:
                        c = E.cell_crps(clean_n["num"][v], clean_n["den"][v], idx)
                        s = E.cell_crps(o["num"][v], o["den"][v], idx)
                        rows_o.append(dict(backbone=kind, variant="NoRel", rel_mode="w12",
                                           duration=dur, subset=sub, variable=v, seed=sd,
                                           mean_rel_outage=0.0,
                                           mean_rel_healthy=float(o["rel"][:, healthy].mean()),
                                           CRPS_clean=c, CRPS_stress=s, dCRPS=s - c,
                                           dCRPS_pct=(s - c) / max(c, 1e-9) * 100))
            for r in RECOV_R:
                o = E.infer_nd(hub, models[False], hs, stress=stress, rel_mode="w12",
                               mask_tail=12, offset=r, bs=256)
                for sub, idx in [("Recovered-30", stress), ("Healthy-70", healthy),
                                 ("All-100", np.arange(hub.N))]:
                    for v in V3:
                        c = E.cell_crps(clean_n["num"][v], clean_n["den"][v], idx)
                        s = E.cell_crps(o["num"][v], o["den"][v], idx)
                        rows_r.append(dict(backbone=kind, variant="NoRel", rel_mode="w12",
                                           recovery_r=r, subset=sub, variable=v, seed=sd,
                                           mean_rel_recovered=float(o["rel"][:, stress].mean()),
                                           CRPS_clean=c, CRPS_stress=s, dCRPS=s - c,
                                           dCRPS_pct=(s - c) / max(c, 1e-9) * 100))
            # Frozen+Rel：rel_mode 生效
            for rm in REL_MODES:
                clean = E.infer_nd(hub, models[True], hs, rel_mode=rm, bs=256)
                for dur in ONSET_DUR:
                    o = E.infer_nd(hub, models[True], hs, stress=stress, rel_mode=rm,
                                   mask_tail=dur, bs=256) if dur > 0 else clean
                    for sub, idx in [("Healthy-70", healthy), ("All-100", np.arange(hub.N))]:
                        for v in V3:
                            c = E.cell_crps(clean["num"][v], clean["den"][v], idx)
                            s = E.cell_crps(o["num"][v], o["den"][v], idx)
                            rows_o.append(dict(backbone=kind, variant="Frozen+Rel", rel_mode=rm,
                                               duration=dur, subset=sub, variable=v, seed=sd,
                                               mean_rel_outage=float(o["rel"][:, stress].mean()),
                                               mean_rel_healthy=float(o["rel"][:, healthy].mean()),
                                               CRPS_clean=c, CRPS_stress=s, dCRPS=s - c,
                                               dCRPS_pct=(s - c) / max(c, 1e-9) * 100))
                for r in RECOV_R:
                    o = E.infer_nd(hub, models[True], hs, stress=stress, rel_mode=rm,
                                   mask_tail=12, offset=r, bs=256)
                    for sub, idx in [("Recovered-30", stress), ("Healthy-70", healthy),
                                     ("All-100", np.arange(hub.N))]:
                        for v in V3:
                            c = E.cell_crps(clean["num"][v], clean["den"][v], idx)
                            s = E.cell_crps(o["num"][v], o["den"][v], idx)
                            rows_r.append(dict(backbone=kind, variant="Frozen+Rel", rel_mode=rm,
                                               recovery_r=r, subset=sub, variable=v, seed=sd,
                                               mean_rel_recovered=float(o["rel"][:, stress].mean()),
                                               CRPS_clean=c, CRPS_stress=s, dCRPS=s - c,
                                               dCRPS_pct=(s - c) / max(c, 1e-9) * 100))
            del models
            log(f"  [M4] {BK_PRETTY[kind]}@{sd} 完成 ({time.time()-t0:.0f}s)")
    odf = pd.DataFrame(rows_o)
    rdf = pd.DataFrame(rows_r)
    odf.to_csv(os.path.join(D.RES, "m4_onset_trajectory_per_seed.csv"), index=False,
               encoding="utf-8-sig")
    rdf.to_csv(os.path.join(D.RES, "m4_recovery_trajectory_per_seed.csv"), index=False,
               encoding="utf-8-sig")
    oagg = odf.groupby(["backbone", "variant", "rel_mode", "duration", "subset", "variable"],
                       as_index=False).agg(
        mean_rel_outage=("mean_rel_outage", "mean"),
        mean_rel_healthy=("mean_rel_healthy", "mean"),
        CRPS_clean=("CRPS_clean", "mean"), CRPS_stress=("CRPS_stress", "mean"),
        dCRPS=("dCRPS", "mean"), dCRPS_pct=("dCRPS_pct", "mean"))
    ragg = rdf.groupby(["backbone", "variant", "rel_mode", "recovery_r", "subset", "variable"],
                       as_index=False).agg(
        mean_rel_recovered=("mean_rel_recovered", "mean"),
        CRPS_clean=("CRPS_clean", "mean"), CRPS_stress=("CRPS_stress", "mean"),
        dCRPS=("dCRPS", "mean"), dCRPS_pct=("dCRPS_pct", "mean"))
    oagg.to_csv(os.path.join(D.RES, "m4_onset_trajectory.csv"), index=False,
                encoding="utf-8-sig")
    ragg.to_csv(os.path.join(D.RES, "m4_recovery_trajectory.csv"), index=False,
                encoding="utf-8-sig")
    log(f"[M4] 完成 {time.time()-t0:.0f}s")
    return dict(onset=oagg, recovery=ragg)


# ================================================================ 便捷 smoke
def smoke(hub):
    """T8 冒烟：每模块最小路径（1 帧、1 种子、1 模型）。"""
    hs = hub.h_te[:2]
    stress, healthy = core.outage_indices(hub)
    m = E.load_backbone("stg", 42, hub, rel=False)
    mr = E.load_backbone("stg", 42, hub, rel=True)
    o = E.infer_nd(hub, m, hs)
    o2 = E.infer_nd(hub, mr, hs, stress=stress, mask_tail=12)
    imp = E.make_idw(hub, hs, stress, healthy, "local")
    o3 = E.infer_nd(hub, m, hs, stress=stress, mask_tail=12, imput=imp)
    A0 = E.sup_attn_series(hub, m, hs, stress, use_rel=False)
    A1 = E.sup_attn_series(hub, mr, hs, stress, use_rel=True)
    rec = E.infer_nd(hub, m, hs, stress=stress, mask_tail=12, offset=3)
    return dict(clean=float(o["num"]["TMP"].sum()), stress=float(o2["num"]["TMP"].sum()),
                idw=float(o3["num"]["TMP"].sum()), attn=A0.shape,
                attn1=A1.shape, rec=float(rec["num"]["TMP"].sum()))
