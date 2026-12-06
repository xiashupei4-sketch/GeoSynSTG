# -*- coding: utf-8 -*-
"""批次5 · M5：零瑕疵 AQI-437 重算（修 24× Bug + 冻结插拔 + 冻结 2×2 + 门控）
以及 NA-100 逐种子明细与 Fig.1 感受野统一表。"""
import os
import time

import numpy as np
import pandas as pd
import torch

import discover_b5 as D
import engine_b5 as E
import core

P = D.P
AM = D.AM
DEV = D.DEV
V3 = D.V3
SEEDS = D.SEEDS

AQI_STG4 = ["stg_norel", "stg_locrel", "stg_synrel", "stg_dualrel"]
AQI_RELS = [("s2t", "s2t_rel"), ("gwnet", "gwnet_rel"), ("stg_norel", "stg_dualrel")]
AQI_ALL = list(AM.KINDS)


def _std0(s):
    a = np.asarray(s, np.float64)
    return float(np.std(a, ddof=0)) if a.size else 0.0


def _blocks(hub):
    order = np.argsort(hub.lon)
    N = len(order)
    q = N // 4
    mid = N // 2 - q // 2
    return {"West": np.sort(order[:q]), "Central": np.sort(order[mid:mid + q]),
            "East": np.sort(order[-q:])}


def _sel_crps(num, den, sel):
    return float((num * sel).sum() / max((den * sel).sum(), 1e-9))


def _sel_snap(num, den, sel):
    return (num * sel).sum(1) / np.maximum((den * sel).sum(1), 1e-9)


def load_aqi(kind, sd, hub):
    m = AM.build_aqi(kind, hub).to(DEV)
    m.load_state_dict(torch.load(os.path.join(D.BATCH4_MAIN, f"{kind}_{sd}.pt"),
                                 map_location=DEV), strict=True)
    m.eval()
    return m


def load_aqi_frozen(base_kind, target_kind, sd, hub):
    m = AM.build_aqi(target_kind, hub).to(DEV)
    m.load_state_dict(torch.load(os.path.join(D.BATCH4_MAIN, f"{base_kind}_{sd}.pt"),
                                 map_location=DEV), strict=True)
    m.eval()
    return m


@torch.no_grad()
def aqi_gate_mean(hub, model, hs, bs=64):
    """GeoSynSTG 单门控 mean_gate（仅 STG 家族）。"""
    vals = []
    model.eval()
    amp = torch.cuda.is_available()
    for i in range(0, len(hs), bs):
        b = hub.batch(hs[i:i + bs])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            B, N = b["x"].shape[:2]
            h0 = model.enc(b["x"].reshape(B * N, 48, 6)).view(B, N, model.d)
            h0 = h0 + model.last(b["x"][:, :, -1, :])
            rl = b["rel"] if model.use_loc_rel else None
            hloc = model.g2(model.g1(h0, b["ea"], hub.edge_index, rl), b["ea"],
                            hub.edge_index, rl)
            rs = b["rel"] if model.use_syn_rel else torch.ones_like(b["rel"])
            hsyn = model.sup(h0, hub, rs)
            g = torch.sigmoid(model.gates[0](torch.cat([hloc, hsyn], -1)))
        vals.append(g.mean(-1).float().cpu().numpy())
    g = np.concatenate(vals, 0)
    return float(g.mean())


def _aqi_eval_all(hub, model, hs, stress, blocks, rings):
    clean = E.infer_aqi_nd(hub, model, hs)
    rand = E.infer_aqi_nd(hub, model, hs, stress=stress, dur=12, rel_mode="w12")
    reg = {nm: E.infer_aqi_nd(hub, model, hs, stress=oidx, dur=12, rel_mode="w12")
           for nm, oidx in blocks.items()}
    return dict(clean=clean, rand=rand, reg=reg)


def run_m5(hub100, seeds, log, quick=False):
    t0 = time.time()
    # ============================================================ (a) AQI-437
    E.ensure_aqi_loader()
    ah = D.AD.build(log=log)
    hs = ah.h_te
    rng = np.random.default_rng(0)
    stress = np.sort(rng.choice(ah.N, int(round(0.30 * ah.N)), replace=False))
    healthy = np.setdiff1d(np.arange(ah.N), stress)
    blocks = _blocks(ah)
    rings = {nm: P.directed_hop_rings(ah, oidx)[0] for nm, oidx in blocks.items()}
    log(f"[M5] AQI N={ah.N} h_te={len(hs)} stress={len(stress)}")

    # 先算一次 clean 的 nbr 分层阈值（用 stg_norel@seed0 的 nbr 序列）
    nbr_ref = E.infer_aqi_nd(ah, load_aqi("stg_norel", seeds[0], ah), hs)["nbr"]
    sel_sev = nbr_ref < 0.50
    sel_mod = (nbr_ref >= 0.50) & (nbr_ref < 0.90)
    sel_clean = nbr_ref >= 0.90
    log(f"[M5] AQI 邻域分层 CleanNbr={int(sel_clean.sum())} Mod={int(sel_mod.sum())} "
        f"Severe={int(sel_sev.sum())}")

    series = {}
    row_main, row_nbr, row_reg = [], [], []
    for kind in AQI_ALL:
        for sd in seeds:
            m = load_aqi(kind, sd, ah)
            ev = _aqi_eval_all(ah, m, hs, stress, blocks, rings)
            c, r, reg = ev["clean"], ev["rand"], ev["reg"]
            for scen, sub, val in [
                    ("Clean", "All", E.cell_crps(c["num"], c["den"])),
                    ("Clean", "SevereMissNbr", _sel_crps(c["num"], c["den"], sel_sev)),
                    ("Random30", "Healthy-70", E.cell_crps(r["num"], r["den"], healthy)),
                    ("Random30", "All", E.cell_crps(r["num"], r["den"]))]:
                row_main.append(dict(model=AM.NAMES[kind], kind=kind, seed=sd,
                                     scenario=scen, subset=sub, CRPS=val))
            for rn in ["Healthy_1Hop", "Healthy_2Hop", "Healthy_Remote_ge3Hop", "Healthy_All"]:
                cs = [E.cell_crps(c["num"], c["den"], rings[nm][rn]) for nm in blocks]
                ss = [E.cell_crps(reg[nm]["num"], reg[nm]["den"], rings[nm][rn]) for nm in blocks]
                row_reg.append(dict(model=AM.NAMES[kind], kind=kind, seed=sd, ring=rn,
                                    CRPS_clean=float(np.mean(cs)),
                                    CRPS_stress=float(np.mean(ss)),
                                    dCRPS=float(np.mean(ss) - np.mean(cs)),
                                    dCRPS_pct=(np.mean(ss) - np.mean(cs)) /
                                    max(np.mean(cs), 1e-9) * 100))
            for st, s in [("CleanNbr", sel_clean), ("ModMissNbr", sel_mod),
                          ("SevereMissNbr", sel_sev)]:
                row_nbr.append(dict(model=AM.NAMES[kind], kind=kind, seed=sd, stratum=st,
                                    CRPS=_sel_crps(c["num"], c["den"], s)))
            # ---- 引导序列
            d = {}
            d["clean_all"] = E.snap_crps(c["num"], c["den"])
            d["clean_sev"] = _sel_snap(c["num"], c["den"], sel_sev)
            d["clean_healthy"] = E.snap_crps(c["num"], c["den"], healthy)
            d["rand_healthy"] = E.snap_crps(r["num"], r["den"], healthy)
            for rn in ["Healthy_1Hop", "Healthy_All"]:
                d["reg_" + rn] = np.mean(np.stack(
                    [E.snap_crps(reg[nm]["num"], reg[nm]["den"], rings[nm][rn])
                     for nm in blocks], 0), 0)
                d["cleanreg_" + rn] = np.mean(np.stack(
                    [E.snap_crps(c["num"], c["den"], rings[nm][rn]) for nm in blocks], 0), 0)
            series[(kind, sd)] = d
            del m
            log(f"  [M5-AQI] {AM.NAMES[kind]}@{sd} 完成 ({time.time()-t0:.0f}s)")

    mdf = pd.DataFrame(row_main)
    mdf.to_csv(os.path.join(D.RES, "m5_aqi_main_fixed_per_seed.csv"), index=False,
               encoding="utf-8-sig")
    agg = mdf.groupby(["model", "kind", "scenario", "subset"], as_index=False).agg(
        CRPS=("CRPS", "mean"), CRPS_std=("CRPS", _std0))
    agg.to_csv(os.path.join(D.RES, "m5_aqi_main_fixed.csv"), index=False,
               encoding="utf-8-sig")
    pd.DataFrame(row_reg).groupby(["model", "kind", "ring"], as_index=False).agg(
        CRPS_clean=("CRPS_clean", "mean"), CRPS_stress=("CRPS_stress", "mean"),
        dCRPS=("dCRPS", "mean"), dCRPS_pct=("dCRPS_pct", "mean")
    ).to_csv(os.path.join(D.RES, "m5_aqi_regional25_fixed.csv"), index=False,
             encoding="utf-8-sig")
    pd.DataFrame(row_nbr).groupby(["model", "kind", "stratum"], as_index=False).agg(
        CRPS=("CRPS", "mean"), CRPS_std=("CRPS", _std0)
    ).to_csv(os.path.join(D.RES, "m5_aqi_nbr_stratified.csv"), index=False,
             encoding="utf-8-sig")

    # ---- 修复版配对块自助
    brow = []
    scen_pairs = [("Clean-All", "clean_all"), ("Clean-SevereMissNbr", "clean_sev"),
                  ("Random30-Healthy70", "rand_healthy")]
    for base, rel in AQI_RELS:
        for scen, sk in scen_pairs:
            for blk in (6, 14):
                da = np.mean([series[(rel, sd)][sk] for sd in seeds], 0)
                db = np.mean([series[(base, sd)][sk] for sd in seeds], 0)
                r = E.pair_boot(da, db, block=blk, n=2000)
                wins = int(sum(float(np.mean(series[(rel, sd)][sk])) <
                               float(np.mean(series[(base, sd)][sk])) for sd in seeds))
                brow.append(dict(compare=f"{AM.NAMES[rel]}-{AM.NAMES[base]}", scenario=scen,
                                 block=blk, **r, n_seeds_win=wins, n_seeds=len(seeds)))
        for blk in (6, 14):
            da = np.mean([series[(rel, sd)]["rand_healthy"] -
                          series[(rel, sd)]["clean_healthy"] for sd in seeds], 0)
            db = np.mean([series[(base, sd)]["rand_healthy"] -
                          series[(base, sd)]["clean_healthy"] for sd in seeds], 0)
            r = E.pair_boot(da, db, block=blk, n=2000)
            brow.append(dict(compare=f"{AM.NAMES[rel]}-{AM.NAMES[base]}",
                             scenario="Degradation-Random30-Healthy70", block=blk, **r))
        # 区域环
        for rn in ["Healthy_1Hop", "Healthy_All"]:
            for blk in (6,):
                da = np.mean([series[(rel, sd)]["reg_" + rn] -
                              series[(rel, sd)]["cleanreg_" + rn] for sd in seeds], 0)
                db = np.mean([series[(base, sd)]["reg_" + rn] -
                              series[(base, sd)]["cleanreg_" + rn] for sd in seeds], 0)
                r = E.pair_boot(da, db, block=blk, n=2000)
                brow.append(dict(compare=f"{AM.NAMES[rel]}-{AM.NAMES[base]}",
                                 scenario="Degradation-Regional25-" + rn, block=blk, **r))
    bdf = pd.DataFrame(brow)
    bdf.to_csv(os.path.join(D.RES, "m5_aqi_bootstrap_fixed.csv"), index=False,
               encoding="utf-8-sig")

    # ---- AQI Frozen +Rel 零样本插拔
    plug_rows = []
    plug_specs = [("S2Transformer", "s2t", "s2t_rel"),
                  ("GraphWaveNet", "gwnet", "gwnet_rel"),
                  ("GeoSynSTG", "stg_norel", "stg_dualrel")]
    for name, base, rel in plug_specs:
        for sd in seeds:
            variants = [("Original", base, None),
                        ("Frozen+Rel", rel, base),
                        ("Retrained+Rel", rel, None)]
            for vname, arch, frozen_base in variants:
                if frozen_base is None:
                    m = load_aqi(arch, sd, ah)
                else:
                    m = load_aqi_frozen(frozen_base, arch, sd, ah)
                ev = _aqi_eval_all(ah, m, hs, stress, blocks, rings)
                c = ev["clean"]
                vals = {"Clean": E.cell_crps(c["num"], c["den"]),
                        "SevereMissNbr": _sel_crps(c["num"], c["den"], sel_sev),
                        "Random30-Healthy70": E.cell_crps(ev["rand"]["num"],
                                                          ev["rand"]["den"], healthy),
                        "Regional25-1Hop": float(np.mean(
                            [E.cell_crps(ev["reg"][nm]["num"], ev["reg"][nm]["den"],
                                         rings[nm]["Healthy_1Hop"]) for nm in blocks]))}
                for scen, val in vals.items():
                    plug_rows.append(dict(model=name, variant=vname, scenario=scen,
                                          seed=sd, CRPS=val))
                del m
        log(f"  [M5-Frozen] {name} 完成 ({time.time()-t0:.0f}s)")
    pdf = pd.DataFrame(plug_rows)
    pdf.groupby(["model", "variant", "scenario"], as_index=False).agg(
        CRPS=("CRPS", "mean"), CRPS_std=("CRPS", _std0)
    ).to_csv(os.path.join(D.RES, "m5_aqi_zeroshot_plugplay.csv"), index=False,
             encoding="utf-8-sig")

    # ---- AQI Frozen 2×2（stg_norel 权重切换 4 开关）
    f2 = []
    for cfg, arch in [("(0,0)", "stg_norel"), ("(1,0)", "stg_locrel"),
                      ("(0,1)", "stg_synrel"), ("(1,1)", "stg_dualrel")]:
        for sd in seeds:
            m = load_aqi_frozen("stg_norel", arch, sd, ah)
            ev = _aqi_eval_all(ah, m, hs, stress, blocks, rings)
            c = ev["clean"]
            vals = {"Clean": E.cell_crps(c["num"], c["den"]),
                    "SevereMissNbr": _sel_crps(c["num"], c["den"], sel_sev),
                    "Random30-Healthy70": E.cell_crps(ev["rand"]["num"],
                                                      ev["rand"]["den"], healthy),
                    "Regional25-1Hop": float(np.mean(
                        [E.cell_crps(ev["reg"][nm]["num"], ev["reg"][nm]["den"],
                                     rings[nm]["Healthy_1Hop"]) for nm in blocks]))}
            for scen, val in vals.items():
                f2.append(dict(config=cfg, scenario=scen, seed=sd, CRPS=val))
            del m
    pd.DataFrame(f2).groupby(["config", "scenario"], as_index=False).agg(
        CRPS=("CRPS", "mean"), CRPS_std=("CRPS", _std0)
    ).to_csv(os.path.join(D.RES, "m5_aqi_frozen_2x2.csv"), index=False,
             encoding="utf-8-sig")

    # ---- AQI 门控统计
    grow = []
    for kind in ["stg_norel", "stg_locrel", "stg_dualrel"]:
        for sd in seeds:
            m = load_aqi(kind, sd, ah)
            grow.append(dict(model=AM.NAMES[kind], seed=sd,
                             mean_gate=aqi_gate_mean(ah, m, hs)))
            del m
    pd.DataFrame(grow).groupby(["model"], as_index=False).agg(
        mean_gate=("mean_gate", "mean"), gate_std=("mean_gate", _std0)
    ).to_csv(os.path.join(D.RES, "m5_aqi_gate_stats.csv"), index=False,
             encoding="utf-8-sig")
    log(f"[M5] AQI 部分完成 ({time.time()-t0:.0f}s)")

    # ============================================================ (b) NA-100 逐种子 + Fig1
    hub = hub100
    hs100 = hub.h_te
    stress100, healthy100 = core.outage_indices(hub)
    blocks100 = P.regional_blocks_25(hub)
    rings100 = {nm: P.directed_hop_rings(hub, idx)[0] for nm, idx in blocks100.items()}
    models = [("patchtst", "PatchTST-Prob"), ("stgcn", "STGCN-Prob"),
              ("gwnet_noadp", "GWNet-NoAdp"), ("hdtts", "HD-TTS-Prob"),
              ("s2t", "S2Transformer-Prob"), ("s2t_rel", "S2Transformer+Rel"),
              ("gwnet", "GraphWaveNet-Prob"), ("gwnet_rel", "GWNet+Rel"),
              ("norel", "STG-NoRel"), ("frozen_rel", "Frozen +Rel"),
              ("dualrel", "GeoSynSTG(DualRel)")]
    rows = []
    snapfr = {}
    for key, name in models:
        for sd in seeds:
            m = E.load_na100_key(key, sd, hub)
            clean = E.infer_nd(hub, m, hs100, bs=256)
            rand = E.infer_nd(hub, m, hs100, stress=stress100, rel_mode="w12",
                              mask_tail=12, bs=256)
            reg = {nm: E.infer_nd(hub, m, hs100, stress=oidx, rel_mode="w12",
                                  mask_tail=12, bs=256) for nm, oidx in blocks100.items()}
            for v in V3:
                c = E.cell_crps(clean["num"][v], clean["den"][v])
                s = E.cell_crps(rand["num"][v], rand["den"][v], healthy100)
                r1 = float(np.mean([E.cell_crps(reg[nm]["num"][v], reg[nm]["den"][v],
                                                rings100[nm]["Healthy_1Hop"])
                                    for nm in blocks100]))
                rows.append(dict(model=name, key=key, seed=sd, variable=v,
                                 CRPS_clean=c, CRPS_random30_healthy=s,
                                 dCRPS_pct_random30=(s - c) / max(c, 1e-9) * 100,
                                 CRPS_regional25_1hop=r1))
            if key in ("frozen_rel", "dualrel"):
                for v in V3:
                    snapfr[(key, sd, v)] = E.snap_crps(rand["num"][v], rand["den"][v],
                                                       healthy100)
            del m
        log(f"  [M5-NA100] {name} 完成 ({time.time()-t0:.0f}s)")
    sdf = pd.DataFrame(rows)
    sdf.to_csv(os.path.join(D.RES, "m5_na100_per_seed_summary.csv"), index=False,
               encoding="utf-8-sig")

    # Frozen+Rel vs DualRel 逐种子胜率 + 块自助
    cmp_rows = []
    for v in V3:
        da = np.mean([snapfr[("frozen_rel", sd, v)] for sd in seeds], 0)
        db = np.mean([snapfr[("dualrel", sd, v)] for sd in seeds], 0)
        r = E.pair_boot(da, db, block=14, n=2000)
        wins = int(sum(float(np.mean(snapfr[("frozen_rel", sd, v)])) <
                       float(np.mean(snapfr[("dualrel", sd, v)])) for sd in seeds))
        cmp_rows.append(dict(compare="Frozen +Rel - GeoSynSTG(DualRel)", variable=v,
                             subset="Random30-Healthy70", block=14,
                             inference_unit="snapshot_blocks_conditioned_on_3_trained_seeds",
                             **r, n_seeds_win=wins, n_seeds=len(seeds)))
    pd.DataFrame(cmp_rows).to_csv(os.path.join(D.RES, "m5_na100_frozen_vs_dualrel.csv"),
                                  index=False, encoding="utf-8-sig")

    # Fig 1 感受野统一表
    tiers = [
        ("Single-Station PatchTST", ["PatchTST-Prob"]),
        ("Local Graph STGCN / GWNet-NoAdp", ["STGCN-Prob", "GWNet-NoAdp"]),
        ("Global/Dual-Scale NoRel (STG-NoRel / S2T)", ["STG-NoRel", "S2Transformer-Prob"]),
        ("Reliability-Discounted (DualRel / Frozen +Rel / S2T+Rel / GWNet+Rel)",
         ["GeoSynSTG(DualRel)", "Frozen +Rel", "S2Transformer+Rel", "GWNet+Rel"]),
    ]
    fig = []
    for tier, members in tiers:
        sub = sdf[sdf.model.isin(members)]
        for v in V3:
            s2 = sub[sub.variable == v]
            fig.append(dict(tier=tier, members=" / ".join(members), variable=v,
                            n_models=len(members), n_seeds=len(seeds),
                            CRPS_clean=float(s2.CRPS_clean.mean()),
                            CRPS_random30_healthy=float(s2.CRPS_random30_healthy.mean()),
                            dCRPS_pct_random30=float(s2.dCRPS_pct_random30.mean()),
                            CRPS_regional25_1hop=float(s2.CRPS_regional25_1hop.mean())))
    fdf = pd.DataFrame(fig)
    fdf.to_csv(os.path.join(D.RES, "m5_fig1_receptive_field.csv"), index=False,
               encoding="utf-8-sig")
    log(f"[M5] 完成 {time.time()-t0:.0f}s")
    return dict(aqi_agg=agg, aqi_boot=bdf, plug=pdf, frozen2x2=f2, gate=grow,
                na100=sdf, fig1=fdf, aqi_hub=ah)
