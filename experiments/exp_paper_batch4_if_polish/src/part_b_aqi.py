# -*- coding: utf-8 -*-
"""Part B：AQI-437 跨领域验证（B1 真实缺测 / B2 随机断报 / B3 区域环 / B4 20% 未见站）。"""
import json
import os
import time

import numpy as np
import pandas as pd
import torch

import discover_b4 as D
import aqi_data as AD
import aqi_models as AM
import part_a_infer as PA
from discover_b4 import BM, P

ROOT = D.ROOT
RES = os.path.join(ROOT, "results")
CK_MAIN = os.path.join(ROOT, "checkpoints", "aqi_main")
CK_IND = os.path.join(ROOT, "checkpoints", "aqi_inductive")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
for _d in (RES, CK_MAIN, CK_IND, os.path.join(RES, "figures")):
    os.makedirs(_d, exist_ok=True)

STG4 = ["stg_norel", "stg_locrel", "stg_synrel", "stg_dualrel"]
RELS = [("s2t", "s2t_rel"), ("gwnet", "gwnet_rel"), ("stg_norel", "stg_dualrel")]
SERIES_KINDS = set(STG4) | {"s2t", "s2t_rel", "gwnet", "gwnet_rel"}


# ================================================================ 工况构造
def random_outage(hub, ratio=0.30):
    rng = np.random.default_rng(0)
    stress = np.sort(rng.choice(hub.N, int(round(ratio * hub.N)), replace=False))
    healthy = np.setdiff1d(np.arange(hub.N), stress)
    return stress, healthy


def regional_blocks(hub):
    order = np.argsort(hub.lon)
    N = len(order); q = N // 4
    mid = N // 2 - q // 2
    return {"West25": np.sort(order[:q]),
            "Central25": np.sort(order[mid:mid + q]),
            "East25": np.sort(order[-q:])}


def nbr_rel_series(hub, hs, bs=64):
    res = []
    s, d = hub.edge_index[0], hub.edge_index[1]
    for i in range(0, len(hs), bs):
        b = hub.batch(hs[i:i + bs])
        m12 = b["x"][..., 1][:, :, -12:].mean(-1)
        num = torch.zeros_like(m12); den = torch.zeros_like(m12)
        num.index_add_(1, d, m12[:, s]); den.index_add_(1, d, torch.ones_like(m12[:, s]))
        res.append((num / den.clamp_min(1.0)).float().cpu().numpy())
    return np.concatenate(res, 0)


def pair_boot(da, db, block=6, n=2000, seed=0):
    """配对块自助：diff = A - B（负值代表 A 更优）。"""
    diff = np.asarray(da) - np.asarray(db)
    r = BM.block_bootstrap(diff, block, n, seed=seed, base=float(np.mean(db)))
    n_ge0 = r["n_ge0"]
    p_neg = (int(n - n_ge0) + 1) / (n + 1)
    p_pos = (n_ge0 + 1) / (n + 1)
    return dict(mean_diff=float(diff.mean()),
                ci_lo=float(r["ci_lo"]), ci_hi=float(r["ci_hi"]),
                n_ge0=int(n_ge0), n=n, p_one_neg=float(p_neg), p_one_pos=float(p_pos),
                p_two_sided=float(min(1.0, 2 * min(p_neg, p_pos))))


# ================================================================ 训练/加载
def get_model(kind, seed, hub, ckpt_dir, reuse, epochs, min_epochs, patience, log_train):
    path = os.path.join(ckpt_dir, f"{kind}_{seed}.pt")
    D.core.set_seed(seed)                 # 保证随机初始化由种子决定
    model = AM.build_aqi(kind, hub).to(DEV)
    if reuse and os.path.isfile(path):
        model.load_state_dict(torch.load(path, map_location=DEV), strict=True)
        model.eval()
        log_train(f"reuse {os.path.basename(path)}")
        return model, AM.n_params(model)
    model = AM.train(model, hub, f"{kind}_{seed}", seed, path, epochs=epochs,
                     min_epochs=min_epochs, patience=patience, log=log_train)
    return model, AM.n_params(model)


def load_on_hub(kind, seed, hub, ckpt_dir):
    """在目标 hub 上重建结构并加载参数（buffer 形状不匹配时跳过，仅用于归纳评估）。"""
    model = AM.build_aqi(kind, hub).to(DEV)
    sd = torch.load(os.path.join(ckpt_dir, f"{kind}_{seed}.pt"), map_location=DEV)
    own = model.state_dict()
    dropped = []
    for k in list(sd.keys()):
        if k in own and own[k].shape != sd[k].shape:
            dropped.append(k); del sd[k]
    model.load_state_dict(sd, strict=False)
    model.eval()
    return model, dropped


# ================================================================ 主流程
def run(quick=False, reuse=False, seeds=None, epochs=20, min_epochs=12, patience=5,
        log_train=print, log_eval=print, do_inductive=True):
    t0 = time.time()
    seeds = seeds or [42]
    hub = AD.build(log=log_eval)
    json.dump(hub.audit(), open(os.path.join(RES, "aqi_provenance_audit.json"), "w",
                                encoding="utf-8"), ensure_ascii=False, indent=2)
    hub.manifest(os.path.join(RES, "aqi_station_manifest.csv"))
    gstat = hub.graph_stats(os.path.join(RES, "aqi_graph_stats.json"))
    log_eval(f"[B] hub N={hub.N} T={hub.T} h_tr={len(hub.h_tr)} h_te={len(hub.h_te)} "
             f"indeg_min={gstat['indegree_min']}")

    stress, healthy = random_outage(hub)
    hb = np.zeros(hub.N, bool); hb[healthy] = True
    blocks = regional_blocks(hub)
    rings = {nm: P.directed_hop_rings(hub, idx)[0] for nm, idx in blocks.items()}
    buckets, _ = P.random_degree_buckets(hub, stress, healthy)
    nbr = nbr_rel_series(hub, hub.h_te)
    sel_clean = nbr >= 0.90
    sel_mod = (nbr >= 0.50) & (nbr < 0.90)
    sel_sev = nbr < 0.50
    log_eval(f"[B] nbr 分层细胞: CleanNbr={int(sel_clean.sum())} "
             f"ModMissNbr={int(sel_mod.sum())} SevereMissNbr={int(sel_sev.sum())}")

    rows_seed, rows_nbr, rows_rand, rows_reg, rows_conf = [], [], [], [], []
    series = {}
    params = {}
    for kind in AM.KINDS:
        for sd in seeds:
            model, pk = get_model(kind, sd, hub, CK_MAIN, reuse, epochs, min_epochs,
                                  patience, log_train)
            params[kind] = pk
            o_c = AM.evaluate(model, hub, hub.h_te, bs=32, time_it=(sd == seeds[0]))
            o_r = AM.evaluate(model, hub, hub.h_te, stress, 12, "w12", bs=32)
            o_b = {nm: AM.evaluate(model, hub, hub.h_te, oidx, 12, "w12", bs=32)
                   for nm, oidx in blocks.items()}
            rows_seed.append(dict(model=AM.NAMES[kind], kind=kind, seed=sd,
                                  **AM.summarize(o_c), params_k=pk / 1e3,
                                  infer_ms=o_c["infer_ms"], n_show_len=len(hub.h_te)))
            for nm_, sel in [("CleanNbr", sel_clean), ("ModMissNbr", sel_mod),
                             ("SevereMissNbr", sel_sev)]:
                rows_nbr.append(dict(model=AM.NAMES[kind], kind=kind, seed=sd, stratum=nm_,
                                     **AM.summarize_sel(o_c, sel)))
            for sub, idx in [("All-100", np.arange(hub.N)), ("Outage-30", stress),
                             ("Healthy-70", healthy), ("Deg_0_1", buckets["Deg_0_1"]),
                             ("Deg_2_3", buckets["Deg_2_3"]),
                             ("Deg_ge4", buckets["Deg_ge4"])]:
                c = AM.summarize(o_c, idx); s = AM.summarize(o_r, idx)
                rows_rand.append(dict(model=AM.NAMES[kind], kind=kind, seed=sd, subset=sub,
                                      CRPS_clean=c["CRPS"], CRPS_stress=s["CRPS"],
                                      dCRPS=s["CRPS"] - c["CRPS"],
                                      dCRPS_pct=(s["CRPS"] - c["CRPS"]) / max(c["CRPS"], 1e-9) * 100))
            for rn in ["Healthy_1Hop", "Healthy_2Hop", "Healthy_Remote_ge3Hop", "Healthy_All"]:
                vals_c, vals_s = [], []
                for nm in blocks:
                    idxr = rings[nm][rn]
                    vals_c.append(AM.summarize(o_c, idxr)["CRPS"])
                    vals_s.append(AM.summarize(o_b[nm], idxr)["CRPS"])
                c = float(np.mean(vals_c)); s = float(np.mean(vals_s))
                rows_reg.append(dict(model=AM.NAMES[kind], kind=kind, seed=sd, block="Mean3",
                                     ring=rn, CRPS_clean=c, CRPS_stress=s, dCRPS=s - c,
                                     dCRPS_pct=(s - c) / max(c, 1e-9) * 100))
                for nm in blocks:
                    idxr = rings[nm][rn]
                    cc = AM.summarize(o_c, idxr)["CRPS"]
                    ss = AM.summarize(o_b[nm], idxr)["CRPS"]
                    rows_reg.append(dict(model=AM.NAMES[kind], kind=kind, seed=sd, block=nm,
                                         ring=rn, CRPS_clean=cc, CRPS_stress=ss,
                                         dCRPS=ss - cc,
                                         dCRPS_pct=(ss - cc) / max(cc, 1e-9) * 100))
            q = AM.evaluate_quantiles(model, hub, hub.h_te_aci)
            aci = AM.causal_aci(q)
            rows_conf.append(dict(model=AM.NAMES[kind], kind=kind, seed=sd, **aci,
                                  ViolRate=float(o_c["viol"])))
            if kind in SERIES_KINDS:
                d = series.setdefault((kind, sd), {})
                d["clean"] = AM.snap_crps(o_c)
                d["clean_healthy"] = AM.snap_crps(o_c, healthy)
                d["clean_sev"] = AM.snap_crps_sel(o_c, sel_sev)
                d["rand_healthy"] = AM.snap_crps(o_r, healthy)
                d["rand_healthy_sev"] = AM.snap_crps_sel(o_r, sel_sev & hb[None, :])
                for rn in ["Healthy_1Hop", "Healthy_2Hop", "Healthy_Remote_ge3Hop", "Healthy_All"]:
                    v = [AM.snap_crps(o_b[nm], rings[nm][rn]) for nm in blocks]
                    d[f"reg_{rn}"] = np.mean(np.stack(v, 0), 0)
                    vc = [AM.snap_crps(o_c, rings[nm][rn]) for nm in blocks]
                    d[f"cleanreg_{rn}"] = np.mean(np.stack(vc, 0), 0)
            log_eval(f"  [B] {AM.NAMES[kind]}@{sd} CRPS={rows_seed[-1]['CRPS']:.4f} "
                     f"aci={aci['ACI_Cov']:.3f} viol={o_c['viol']*100:.3f}% "
                     f"({(time.time()-t0)/60:.1f}min)")
            del model, o_c, o_r, o_b, q
            torch.cuda.empty_cache()

    # ---------------- 汇总 CSV
    sdf = pd.DataFrame(rows_seed)
    sdf.to_csv(os.path.join(RES, "aqi_per_seed.csv"), index=False, encoding="utf-8-sig")
    agg = sdf.groupby(["model", "kind"], as_index=False).agg(
        CRPS=("CRPS", "mean"), CRPS_std=("CRPS", "std"),
        twCRPS95=("twCRPS95", "mean"), twCRPS99=("twCRPS99", "mean"),
        RMSE=("RMSE", "mean"), q50_MAE=("q50_MAE", "mean"),
        Tail95_RMSE=("Tail95_RMSE", "mean"), ViolRate=("ViolRate", "mean"),
        params_k=("params_k", "mean"), infer_ms=("infer_ms", "mean"),
        n_show_len=("n_show_len", "first"))
    agg.to_csv(os.path.join(RES, "aqi_main.csv"), index=False, encoding="utf-8-sig")

    ndf = pd.DataFrame(rows_nbr)
    ndf.groupby(["model", "kind", "stratum"], as_index=False).agg(
        CRPS=("CRPS", "mean"), CRPS_std=("CRPS", "std"),
        twCRPS95=("twCRPS95", "mean"), RMSE=("RMSE", "mean"),
        q50_MAE=("q50_MAE", "mean"), n_cells=("n_cells", "mean")
    ).to_csv(os.path.join(RES, "aqi_native_nbr_stratified.csv"), index=False,
             encoding="utf-8-sig")

    rdf = pd.DataFrame(rows_rand)
    rdf.groupby(["model", "kind", "subset"], as_index=False).agg(
        CRPS_clean=("CRPS_clean", "mean"), CRPS_stress=("CRPS_stress", "mean"),
        dCRPS=("dCRPS", "mean"), dCRPS_pct=("dCRPS_pct", "mean")
    ).to_csv(os.path.join(RES, "aqi_random30.csv"), index=False, encoding="utf-8-sig")

    gdf = pd.DataFrame(rows_reg)
    gdf[gdf.block == "Mean3"].groupby(["model", "kind", "ring"], as_index=False).agg(
        CRPS_clean=("CRPS_clean", "mean"), CRPS_stress=("CRPS_stress", "mean"),
        dCRPS=("dCRPS", "mean"), dCRPS_pct=("dCRPS_pct", "mean")
    ).to_csv(os.path.join(RES, "aqi_regional25.csv"), index=False, encoding="utf-8-sig")

    cdf = pd.DataFrame(rows_conf)
    cdf.groupby(["model", "kind"], as_index=False).agg(
        Raw_Cov=("Raw_Cov", "mean"), ACI_Cov=("ACI_Cov", "mean"),
        ACI_Winkler=("ACI_Winkler", "mean"), ViolRate=("ViolRate", "mean"), n=("n", "first")
    ).to_csv(os.path.join(RES, "aqi_conformal.csv"), index=False, encoding="utf-8-sig")

    # ---------------- 配对块自助
    brow, brow2 = [], []
    scen_pairs = [("Clean-All", "clean"), ("Clean-SevereMissNbr", "clean_sev"),
                  ("Random30-Healthy70", "rand_healthy"),
                  ("Random30-Healthy70-SevereMissNbr", "rand_healthy_sev")]
    for base, rel in RELS:
        for scen, sk in scen_pairs:
            for blk in (6, 14, 28):
                a = np.mean([series[(rel, sd)][sk] for sd in seeds], 0)
                b = np.mean([series[(base, sd)][sk] for sd in seeds], 0)
                r = pair_boot(a, b, blk)
                brow.append(dict(compare=f"{AM.NAMES[rel]}-{AM.NAMES[base]}",
                                 scenario=scen, block=blk, **r))
        for blk in (6, 14, 28):
            da = np.mean([series[(rel, sd)]["rand_healthy"] - series[(rel, sd)]["clean_healthy"]
                          for sd in seeds], 0)
            db = np.mean([series[(base, sd)]["rand_healthy"] - series[(base, sd)]["clean_healthy"]
                          for sd in seeds], 0)
            r = pair_boot(da, db, blk)
            brow2.append(dict(compare=f"{AM.NAMES[rel]}-{AM.NAMES[base]}",
                              scenario="Degradation-Random30-Healthy70", block=blk, **r))
    bdf = pd.DataFrame(brow + brow2)
    bdf.to_csv(os.path.join(RES, "aqi_bootstrap.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(brow2).to_csv(os.path.join(RES, "aqi_random30_bootstrap.csv"),
                               index=False, encoding="utf-8-sig")

    # ---------------- 2×2 交互（Regional25）
    irow, iper = [], []
    for rn in ["Healthy_1Hop", "Healthy_2Hop", "Healthy_Remote_ge3Hop", "Healthy_All"]:
        Dg = {}
        for tag, kind in zip(["00", "10", "01", "11"], STG4):
            Dg[tag] = np.mean([series[(kind, sd)]["reg_" + rn] -
                               series[(kind, sd)]["cleanreg_" + rn] for sd in seeds], 0)
        for r in PA.joint_block_bootstrap(Dg["00"], Dg["10"], Dg["01"], Dg["11"]):
            seeds_neg = int(sum(1 for sd in seeds
                                if float((series[(STG4[3], sd)]["reg_" + rn] -
                                          series[(STG4[3], sd)]["cleanreg_" + rn] -
                                          series[(STG4[1], sd)]["reg_" + rn] +
                                          series[(STG4[1], sd)]["cleanreg_" + rn] -
                                          series[(STG4[2], sd)]["reg_" + rn] +
                                          series[(STG4[2], sd)]["cleanreg_" + rn] +
                                          series[(STG4[0], sd)]["reg_" + rn] -
                                          series[(STG4[0], sd)]["cleanreg_" + rn]).mean()) < 0))
            irow.append(dict(ring=rn, **r, seeds_neg_count=seeds_neg, seeds_total=len(seeds)))
        for sd in seeds:
            d = {tag: series[(kind, sd)]["reg_" + rn] - series[(kind, sd)]["cleanreg_" + rn]
                 for tag, kind in zip(["00", "10", "01", "11"], STG4)}
            iper.append(dict(ring=rn, seed=sd,
                             D00=float(d["00"].mean()), D10=float(d["10"].mean()),
                             D01=float(d["01"].mean()), D11=float(d["11"].mean()),
                             I_seed=float((d["11"] - d["10"] - d["01"] + d["00"]).mean())))
    idf = pd.DataFrame(irow)
    idf.to_csv(os.path.join(RES, "aqi_interaction_bootstrap.csv"), index=False,
               encoding="utf-8-sig")
    pd.DataFrame(iper).to_csv(os.path.join(RES, "aqi_interaction_per_seed.csv"),
                              index=False, encoding="utf-8-sig")

    # ---------------- 区域块状断报的「污染削减」配对自助（Rel vs 无 Rel）
    rb_rows = []
    for base, rel in RELS:
        for rn in ["Healthy_1Hop", "Healthy_2Hop", "Healthy_Remote_ge3Hop", "Healthy_All"]:
            for blk in (6, 14, 28):
                da = np.mean([series[(rel, sd)]["reg_" + rn] -
                              series[(rel, sd)]["cleanreg_" + rn] for sd in seeds], 0)
                db = np.mean([series[(base, sd)]["reg_" + rn] -
                              series[(base, sd)]["cleanreg_" + rn] for sd in seeds], 0)
                rb_rows.append(dict(compare=f"{AM.NAMES[rel]}-{AM.NAMES[base]}",
                                    ring=rn, block=blk, **pair_boot(da, db, blk)))
    rbdf = pd.DataFrame(rb_rows)
    rbdf.to_csv(os.path.join(RES, "aqi_regional25_bootstrap.csv"), index=False,
                encoding="utf-8-sig")

    # ---------------- B4 20% 未见站
    ind = None
    if do_inductive:
        ind = run_inductive(hub, seeds, epochs, min_epochs, patience, reuse, log_train, log_eval)
    return dict(hub=hub, main=agg, per_seed=sdf, nbr=ndf, random30=rdf, regional=gdf,
                conformal=cdf, boot=bdf, reg_boot=rbdf, interaction=idf,
                params=params, inductive=ind,
                runtime_min=(time.time() - t0) / 60)


# ================================================================ B4 归纳
IND_KINDS = ["stg_dualrel", "stg_norel", "s2t_rel", "hdtts", "patchtst"]


def idw_stats(hub, train_st, unseen, k=8):
    Dm = hub.D[np.ix_(unseen, train_st)]
    order = np.argsort(Dm, 1)[:, :k]
    dist = np.take_along_axis(Dm, order, 1)
    w = 1.0 / (dist + 1.0)
    w = w / w.sum(1, keepdims=True)
    mu = (hub.mean[train_st][order] * w).sum(1)
    sd = (hub.std[train_st][order] * w).sum(1)
    return mu.astype(np.float32), np.maximum(sd, 1.0).astype(np.float32)


def run_inductive(hub, seeds, epochs, min_epochs, patience, reuse, log_train, log_eval):
    t0 = time.time()
    rng = np.random.default_rng(2026)
    perm = rng.permutation(hub.N)
    n_un = int(round(0.2 * hub.N))
    unseen = np.sort(perm[:n_un])
    train_st = np.sort(perm[n_un:])
    assert len(np.intersect1d(train_st, unseen)) == 0
    log_eval(f"[B4] 未见站 {len(unseen)} / 训练站 {len(train_st)}")
    tr_hub = AD.build(keep=train_st, log=log_eval)
    mu_cold, sd_cold = idw_stats(hub, train_st, unseen)
    rows = []
    series = {}
    for kind in IND_KINDS:
        for sd in seeds:
            model, _ = get_model(kind, sd, tr_hub, CK_IND, reuse, epochs, min_epochs,
                                 patience, log_train)
            del model
            torch.cuda.empty_cache()
            model, dropped = load_on_hub(kind, sd, hub, CK_IND)
            if dropped:
                log_eval(f"  [B4] {kind}@{sd} 跳过形状不匹配 buffer: {len(dropped)}")
            for mode in ("Cold-Start-IDW", "Warm-Stats"):
                mu = hub.t_mean.clone(); st = hub.t_std.clone()
                if mode == "Cold-Start-IDW":
                    mu[unseen] = torch.tensor(mu_cold, device=DEV)
                    st[unseen] = torch.tensor(sd_cold, device=DEV)
                o = AM.evaluate(model, hub, hub.h_te, bs=32, stats=(mu, st))
                rows.append(dict(model=AM.NAMES[kind], kind=kind, seed=sd, stats_mode=mode,
                                 **AM.summarize(o, unseen)))
                series[(kind, sd, mode)] = AM.snap_crps(o, unseen)
            log_eval(f"  [B4] {kind}@{sd} 完成 ({(time.time()-t0)/60:.1f}min)")
            del model
            torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "aqi_inductive_per_seed.csv"), index=False,
              encoding="utf-8-sig")
    agg = df.groupby(["model", "kind", "stats_mode"], as_index=False).agg(
        CRPS=("CRPS", "mean"), CRPS_std=("CRPS", "std"), twCRPS95=("twCRPS95", "mean"),
        RMSE=("RMSE", "mean"), q50_MAE=("q50_MAE", "mean"),
        Tail95_RMSE=("Tail95_RMSE", "mean"), n_cells=("n_cells", "mean"))
    agg.to_csv(os.path.join(RES, "aqi_inductive_summary.csv"), index=False,
               encoding="utf-8-sig")
    brows = []
    for mode in ("Cold-Start-IDW", "Warm-Stats"):
        for kind in IND_KINDS:
            if kind == "patchtst":
                continue
            for blk in (6, 14, 28):
                a = np.mean([series[(kind, sd, mode)] for sd in seeds], 0)
                b = np.mean([series[("patchtst", sd, mode)] for sd in seeds], 0)
                brows.append(dict(compare=f"{AM.NAMES[kind]}-PatchTST-Prob",
                                  stats_mode=mode, block=blk, **pair_boot(a, b, blk)))
    bdf = pd.DataFrame(brows)
    bdf.to_csv(os.path.join(RES, "aqi_inductive_bootstrap.csv"), index=False,
               encoding="utf-8-sig")
    log_eval(f"[B4] 归纳完成 ({(time.time()-t0)/60:.1f}min)")
    return dict(summary=agg, per_seed=df, boot=bdf)
