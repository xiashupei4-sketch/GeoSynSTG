# -*- coding: utf-8 -*-
"""批次2 主流程：模块 A/B/C/D + 效率实测 + 校准 + 闸门 + 出版级图表 + REPORT + 打包。

用法：
  python src/run_experiments.py --stage prep
  python src/run_experiments.py --quick --stage all
  python src/run_experiments.py --stage all            # 正式全量（3 种子 / 20 epoch）
  python src/run_experiments.py --reuse --stage eu     # 断点续跑
"""
import os, sys, json, time, argparse, zipfile, gc, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import torch

import core
import metrics
import conformal
import viz

ROOT = core.ROOT
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
CKPT = os.path.join(ROOT, "checkpoints")
for d in (RES, FIG, CKPT):
    os.makedirs(d, exist_ok=True)

SEEDS = [42, 102, 202]
V4 = ["TMP", "WSPD", "WB", "SLP"]
V3 = ["TMP", "WSPD", "SLP"]
KTHR = core.KTHR
NAMES = core.NAMES
ORDER9 = core.ORDER9

TRAIN_LOG = os.path.join(RES, "train_log.txt")
EVAL_LOG = os.path.join(RES, "eval_log.txt")
_LOGS = {}

CONF = {
    "na": dict(region="na_large", kinds=core.KINDS, bs=32, accum=4, infer_bs=16, val_bs=96,
               tag="na", main="m16syn"),
    "eu": dict(region="eu_full", kinds=core.EU_EA_KINDS, bs=64, accum=2, infer_bs=24, val_bs=128,
               tag="eu", main="m16syn"),
    "ea": dict(region="ea_full", kinds=core.EU_EA_KINDS, bs=64, accum=2, infer_bs=24, val_bs=128,
               tag="ea", main="m16syn"),
}


def log(msg, fname="eval"):
    s = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(s, flush=True)
    f = _LOGS.get(fname)
    if f is not None:
        f.write(s + "\n"); f.flush()


def wetbulb_np(T, Td):
    es_T = np.exp(17.625 * T / (243.04 + T))
    es_Td = np.exp(17.625 * Td / (243.04 + Td))
    RH = np.clip(100.0 * es_Td / es_T, 1.0, 100.0)
    return (T * np.arctan(0.151977 * np.sqrt(RH + 8.313659)) + np.arctan(T + RH)
            - np.arctan(RH - 1.676331) + 0.00391838 * RH ** 1.5 * np.arctan(0.023101 * RH) - 4.686035)


# ---------------------------------------------------------------- 数据引用
def refs(hub, hs):
    idx = np.stack([np.arange(h + 1, h + 25) for h in hs])
    obs = hub.obs.numpy(); mk = hub.mask.numpy()
    if getattr(hub, "_idx", None) is not None:
        ii = hub._idx.numpy(); obs = obs[ii]; mk = mk[ii]
    yp = obs[:, idx, :].transpose(1, 0, 2, 3)
    ym = mk[:, idx, :].transpose(1, 0, 2, 3)
    y = {"TMP": yp[..., 0], "DEW": yp[..., 1], "WSPD": yp[..., 4], "SLP": yp[..., 5],
         "WB": wetbulb_np(yp[..., 0], yp[..., 1])}
    m = {"TMP": ym[..., 0] > .5, "DEW": ym[..., 1] > .5, "WSPD": ym[..., 4] > .5,
         "SLP": ym[..., 5] > .5, "WB": (ym[..., 0] > .5) & (ym[..., 1] > .5)}
    return y, m


def thr_np(hub):
    return {k: hub.thr[k].cpu().numpy().copy() for k in core.THR_KEYS}


def base_rates(hub, y, m):
    """气候基准事件率：严格训练期 + 实测量（与批次1同口径），用于 BSS 参考。"""
    obs = hub.obs.numpy(); mk = hub.mask.numpy()
    if getattr(hub, "_idx", None) is not None:
        ii = hub._idx.numpy(); obs = obs[ii]; mk = mk[ii]
    tr = hub.is_train
    out = {}
    for v, k, key, i, dr in [("TMP", 0, "tmp", 4, "high"), ("WSPD", 4, "wspd", 4, "high"),
                             ("SLP", 5, "slp", 1, "low")]:
        th = hub.thr[key].cpu().numpy()[:, i]
        e = (obs[:, :, k] > th[:, None]) if dr == "high" else (obs[:, :, k] < th[:, None])
        mm = tr[None, :] & (mk[:, :, k] > 0.5)
        out[v] = float(e[mm].mean()) if mm.any() else np.nan
        out[v + "_th"] = th
    wb = wetbulb_np(obs[..., 0], obs[..., 1])
    thw = hub.thr["wb"].cpu().numpy()[:, 4]
    mm = tr[None, :] & (mk[..., 0] > 0.5) & (mk[..., 1] > 0.5)
    out["WB"] = float((wb > thw[:, None])[mm].mean()) if mm.any() else np.nan
    out["WB_th"] = thw
    return out


def event(y, m, thr, v):
    t = thr[None, :, None]
    return m & ((y > t) if metrics.DIRN[v] == "high" else (y < t))


def eval_rows(out, y, m, thr, base, tstar, name, params_k=np.nan, latency_ms=np.nan,
              extra=None):
    from sklearn.metrics import average_precision_score
    rows = []
    sub_near = m["DEW"] & m["TMP"] & ((y["TMP"] - y["DEW"]) < 1.5)
    near = metrics.wmean(out["DEW"]["point"] - y["DEW"], sub_near) if sub_near.any() else np.nan
    tmpn = metrics.wmean(out["TMP"]["point"] - y["TMP"], sub_near) if sub_near.any() else np.nan
    for v in V4:
        dr = metrics.DIRN[v]; th = thr[KTHR[v]]
        th95 = th[:, 4] if dr == "high" else th[:, 1]
        th99 = th[:, 5] if dr == "high" else th[:, 0]
        mask = m[v]
        rmse, mae, r95, r99, _ = metrics.tail_metrics(out[v]["point"], y[v], mask, th95, th99, dr)
        crps = metrics.wmean(out[v]["crps"], mask)
        tw95 = metrics.wmean(out[v]["tw95"], mask)
        tw99 = metrics.wmean(out[v]["tw99"], mask)
        e = event(y[v], m[v], base[v + "_th"], v)
        p = out[v]["p95"]
        brier = metrics.wmean((p - e) ** 2, mask)
        bref = metrics.wmean((base[v] - e) ** 2, mask)
        bss = 1 - brier / max(bref, 1e-9)
        pr = float(average_precision_score(e[mask], p[mask])) if e[mask].any() else np.nan
        pcsi = metrics.csi_at(p, e, mask, tstar[v])
        row = dict(model=name, variable=v, RMSE=rmse, q50_MAE=metrics.wmean(np.abs(out[v]["q50"] - y[v]), mask),
                   Tail95_RMSE=r95, Tail99_RMSE=r99, CRPS=crps, twCRPS95=tw95, twCRPS99=tw99,
                   Brier95=brier, BSS95=bss, PR_AUC95=pr, Prob_CSI95=pcsi,
                   ViolRate=float(out["viol"]) if v == "TMP" else np.nan,
                   DEW_NearSat_Bias=near if v in ("DEW", "TMP") else np.nan,
                   TMP_NearSat_Bias=tmpn if v in ("DEW", "TMP") else np.nan,
                   params_k=params_k, latency_ms=latency_ms)
        if extra:
            row.update(extra)
        rows.append(row)
    return rows


def snapvec(out, y, m, v, met):
    mask = m[v]
    if met == "CRPS":
        x = out[v]["crps"]
    elif met == "twCRPS95":
        x = out[v]["tw95"]
    else:
        x = (out[v]["point"] - y[v]) ** 2
    return (x * mask).sum((1, 2)) / np.maximum(mask.sum((1, 2)), 1)


def clim_out(hub, tbl, hs, y, chunk=64):
    t = pd.date_range("2014-01-01", periods=hub.T, freq="h")
    mth = t.month.values - 1; hod = t.hour.values
    keys = ["point", "crps", "tw95", "tw99", "q50", "p95"]
    acc = {v: {k: [] for k in keys} for v in ["TMP", "DEW", "WSPD", "WB", "SLP"]}
    for i in range(0, len(hs), chunk):
        hc = hs[i:i + chunk]
        idx = np.stack([np.arange(h + 1, h + 25) for h in hc])
        a = mth[idx]; b = hod[idx]
        for v in acc:
            q = tbl[v][:, a, b, :].transpose(1, 0, 2, 3)
            dr = metrics.DIRN[v]; th = hub.thr[KTHR[v]].cpu().numpy()
            yv = y[v][i:i + chunk]
            t95 = (th[:, 4] if dr == "high" else th[:, 1])[:, None]
            acc[v]["point"].append((q * metrics.W).sum(-1))
            acc[v]["crps"].append(metrics.trap_crps(q, yv))
            acc[v]["tw95"].append(metrics.trap_twcrps(q, yv, t95, dr))
            acc[v]["tw99"].append(metrics.trap_twcrps(
                q, yv, (th[:, 5] if dr == "high" else th[:, 0])[:, None], dr))
            acc[v]["q50"].append(q[..., 5])
            acc[v]["p95"].append(metrics.prob_exceed(q, t95, dr))
    out = {v: {k: np.concatenate(acc[v][k]) for k in keys} for v in acc}
    out["viol"] = 0.0
    return out


def append_csv(path, rows):
    if not rows:
        return
    df = pd.DataFrame(rows)
    hdr = not os.path.exists(path)
    df.to_csv(path, mode="a", header=hdr, index=False, encoding="utf-8-sig")


# ---------------------------------------------------------------- 单区域训练评估
def run_region_stage(stage, a, seeds, EP, MINEP, PAT):
    cfg = CONF[stage]
    hub = core.GeoHub(os.path.join(core.CACHE, cfg["region"] + ".npz"), cfg["region"])
    kinds = cfg["kinds"]
    tr_dir = os.path.join(CKPT, cfg["tag"])
    os.makedirs(tr_dir, exist_ok=True)
    y_va, m_va = refs(hub, hub.h_va)
    y_te, m_te = refs(hub, hub.h_te)
    base = base_rates(hub, y_te, m_te)
    thr = thr_np(hub)
    fixed = None
    try:
        fixed = core.fixed_risk(hub, hub.h_te)
    except Exception as e:
        log(f"fixed_risk skipped: {e}")
    log(f"[{stage}] {cfg['region']} N={hub.N} snapshots te={len(hub.h_te)} "
        f"seeds={seeds} epochs={EP} bs={cfg['bs']}x{cfg['accum']}")

    partial = os.path.join(RES, f"_partial_{stage}.csv")
    if os.path.exists(partial) and not a.reuse:
        os.remove(partial)
    rows, conf_rows = [], []
    snaptot = {}
    params = {}
    eff = []
    for kind in kinds:
        name = NAMES[kind]
        if kind == "g2":
            hub.set_pair_geo(True)
        for sd in seeds:
            tag = f"{kind}_{sd}"
            path = os.path.join(tr_dir, f"{tag}.pt")
            model = core.build(kind, hub).to(core.DEV)
            if a.reuse and os.path.exists(path):
                model.load_state_dict(torch.load(path, map_location=core.DEV))
                log(f"reuse {name}@{sd}", "eval")
            else:
                log(f"train {name}@{sd}", "train")
                model = core.train_model(hub, kind, tag, sd, tr_dir, epochs=EP, bs=cfg["bs"],
                                         accum=cfg["accum"], min_epochs=MINEP, patience=PAT,
                                         lam=.25, logf=_LOGS["train"], val_bs=cfg["val_bs"])
            model.eval()
            pk = core.count_params(model)
            params[name] = pk
            out_va = core.infer(hub, model, hub.h_va, bs=cfg["infer_bs"])
            out_te = core.infer(hub, model, hub.h_te, bs=cfg["infer_bs"])
            ts = {v: metrics.select_thr(out_va[v]["p95"], event(y_va[v], m_va[v], base[v + "_th"], v),
                                        m_va[v]) for v in V4}
            log(f"infer {name}@{sd} viol={out_te['viol']*100:.4f}% params={pk:.0f}k t*={ts}", "eval")
            rr = eval_rows(out_te, y_te, m_te, thr, base, ts, name, round(pk, 1))
            rows += [dict(r, seed=sd) for r in rr]
            append_csv(partial, [dict(r, seed=sd) for r in rr])
            for v in V4:
                for mt in ("CRPS", "twCRPS95", "MSE"):
                    key = (v, mt)
                    sv = snapvec(out_te, y_te, m_te, v, mt)
                    snaptot.setdefault(name, {}).setdefault(key, np.zeros(len(hub.h_te)))
                    snaptot[name][key] += sv / len(seeds)
            q0 = conformal.calibrate(hub, out_va, y_va, m_va)
            rc = conformal.causal_test(hub, out_te, y_te, m_te, q0, fixed=fixed)
            for meth in conformal.METHODS:
                for v in conformal.VARS:
                    conf_rows.append(dict(model=name, seed=sd, method=meth, variable=v, **rc[meth][v]))
            del out_va, out_te
            gc.collect(); torch.cuda.empty_cache()
        if kind == "g2":
            hub.set_pair_geo(False)
            gc.collect(); torch.cuda.empty_cache()

    # ---------- Climatology ----------
    log(f"[{stage}] build Climatology tables (train-only)", "eval")
    tbl = core.clim_tables(hub)
    cva = clim_out(hub, tbl, hub.h_va, y_va)
    cte = clim_out(hub, tbl, hub.h_te, y_te)
    ts_c = {v: metrics.select_thr(cva[v]["p95"], event(y_va[v], m_va[v], base[v + "_th"], v), m_va[v])
            for v in V4}
    rows += eval_rows(cte, y_te, m_te, thr, base, ts_c, "Climatology", np.nan, np.nan)
    for v in V4:
        for mt in ("CRPS", "twCRPS95", "MSE"):
            snaptot.setdefault("Climatology", {})[(v, mt)] = snapvec(cte, y_te, m_te, v, mt)
    del tbl, cva, cte
    gc.collect()

    # ---------- 落盘 ----------
    dfp = pd.DataFrame(rows)
    dfp.to_csv(os.path.join(RES, f"{cfg['tag']}_per_seed.csv"), index=False, encoding="utf-8-sig")
    num_cols = ["RMSE", "q50_MAE", "Tail95_RMSE", "Tail99_RMSE", "CRPS", "twCRPS95", "twCRPS99",
                "Brier95", "BSS95", "PR_AUC95", "Prob_CSI95", "ViolRate", "DEW_NearSat_Bias",
                "TMP_NearSat_Bias", "params_k", "latency_ms"]
    fdf = dfp.groupby(["model", "variable"], as_index=False).agg({c: ["mean", "std"] for c in num_cols})
    fdf.columns = ["model", "variable"] + [f"{c}_{s}" for c in num_cols for s in ("mean", "std")]
    main = os.path.join(RES, f"{cfg['tag']}_main.csv")
    fdf.to_csv(main, index=False, encoding="utf-8-sig")

    brow = bootstrap_rows(snaptot, kinds, [k for k in ("m16syn", "m25syn") if k in kinds])
    pd.DataFrame(brow).to_csv(os.path.join(RES, f"{cfg['tag']}_bootstrap.csv"),
                              index=False, encoding="utf-8-sig")
    cdf = pd.DataFrame(conf_rows).groupby(["model", "method", "variable"], as_index=False).mean(numeric_only=True)
    obs = hub.obs.numpy(); mk = hub.mask.numpy() > .5; tr = hub.is_train
    scale = {}
    for v, ch in [("TMP", 0), ("WSPD", 4), ("SLP", 5)]:
        scale[v] = float(np.std(obs[:, :, ch][tr[None] & mk[:, :, ch]])) if obs.shape[0] else 1.0
    wbs = wetbulb_np(obs[..., 0], obs[..., 1])
    scale["WB"] = float(np.std(wbs[tr[None] & mk[..., 0] & mk[..., 1]]))
    cdf["norm_fixed_winkler"] = [r.fixed_winkler / scale[r.variable] for r in cdf.itertuples()]
    cdf["norm_winkler"] = [r.winkler / scale[r.variable] for r in cdf.itertuples()]
    cdf["norm_fixed_winkler_mean"] = cdf.groupby(["model", "method"])["norm_fixed_winkler"].transform("mean")
    cdf.to_csv(os.path.join(RES, f"{cfg['tag']}_conformal.csv"), index=False, encoding="utf-8-sig")

    if stage == "na":
        log("[na] efficiency measurement (train/infer peak mem & step ms)", "eval")
        for kind in kinds:
            if kind == "g2":
                hub.set_pair_geo(True)
            d = core.measure_efficiency(kind, hub, bs=16, warm=1 if a.quick else 5, n=3 if a.quick else 15)
            d.update(model=NAMES[kind], params_k=round(core.count_params(core.build(kind, hub).to(core.DEV)), 1))
            eff.append(d)
            log(f"  eff {NAMES[kind]}: {d}", "eval")
            if kind == "g2":
                hub.set_pair_geo(False)
            gc.collect(); torch.cuda.empty_cache()
        edf = pd.DataFrame(eff)
        edf.to_csv(os.path.join(RES, "na_large_efficiency.csv"), index=False, encoding="utf-8-sig")
        # 回填 latency（单步推理延迟 ms，bs=16 归一化到单快照）
        lat = {r["model"]: float(r["infer_step_ms"]) / 16 for r in eff if np.isfinite(r["infer_step_ms"])}
        fdf["latency_ms_mean"] = fdf["model"].map(lat)
        fdf["params_k_mean"] = fdf["model"].map(lambda m: params.get(m, np.nan))
        fdf.to_csv(main, index=False, encoding="utf-8-sig")

    if stage == "eu":
        run_lowobs(hub, seeds)
    del hub, dfp, fdf
    gc.collect(); torch.cuda.empty_cache()
    log(f"[{stage}] done. main -> {main}", "eval")
    return main


def bootstrap_rows(snaptot, kinds, mains, blocks=(7, 14, 28), n=2000):
    out = []
    for main_kind in mains:
        A = NAMES[main_kind]
        bases = [k for k in kinds if k != main_kind]
        for b in bases:
            B = NAMES[b]
            for v in V4:
                for mt in ("CRPS", "twCRPS95", "MSE"):
                    d = snaptot[A][(v, mt)] - snaptot[B][(v, mt)]
                    bmean = float(np.mean(snaptot[B][(v, mt)]))
                    for blk in blocks:
                        r = metrics.block_bootstrap(d, blk, n, seed=0, base=bmean)
                        out.append(dict(compare=f"{A}-{B}", variable=v, metric=mt, block=blk, **r))
    return out


# ---------------------------------------------------------------- 模块 B 低完整率队列
def run_lowobs(hub_eu, seeds):
    log("[eu] EU-LowObs 真实高缺测队列评估", "eval")
    low = core.GeoHub(os.path.join(core.CACHE, "eu_low.npz"), "eu_low")
    z1 = np.load(os.path.join(core.CACHE, "eu_full.npz"), allow_pickle=True)
    z2 = np.load(os.path.join(core.CACHE, "eu_low.npz"), allow_pickle=True)
    merged = {}
    for k in ["obs", "mask", "obs_causal", "mean", "std"]:
        merged[k] = np.concatenate([z1[k], z2[k]], 0)
    for k in core.THR_KEYS:
        merged[k] = np.concatenate([z1[k], z2[k]], 0)
    for k in ["lat", "lon"]:
        merged[k] = np.concatenate([z1[k], z2[k]], 0)
    merged["sid"] = np.concatenate([z1["sid"], z2["sid"]])
    merged["is_train"] = z1["is_train"]
    for k in ["h_tr", "h_va", "h_te"]:
        merged[k] = z1[k]
    hm = core.GeoHub(merged, "eu_plus_low")
    del z1, z2
    off = hub_eu.N
    low_idx = np.arange(off, hm.N)
    y_te, m_te = refs(hm, hm.h_te)
    y_un = {v: y_te[v][:, low_idx] for v in y_te}
    m_un = {v: m_te[v][:, low_idx] for v in m_te}
    thr = {k: hm.thr[k].cpu().numpy()[low_idx].copy() for k in core.THR_KEYS}
    base = base_rates_low(thr, y_un, m_un)
    rows = []
    kinds = ["patchtst", "gwnet_noadp", "g1", "m16free", "m16syn"]
    for kind in kinds:
        for sd in seeds:
            path = os.path.join(CKPT, "eu", f"{kind}_{sd}.pt")
            if not os.path.exists(path):
                continue
            model = core.build(kind, hm).to(core.DEV)
            model.load_state_dict(torch.load(path, map_location=core.DEV)); model.eval()
            out = core.infer(hm, model, hm.h_te, bs=24)
            out_un = {v: {k: out[v][k][:, low_idx] for k in out[v]} for v in out if v in core.VARS}
            out_un["viol"] = out["viol"]
            ts = {v: metrics.select_thr(out_un[v]["p95"], event(y_un[v], m_un[v], base[v + "_th"], v),
                                        m_un[v]) for v in V4}
            rows += [dict(r, seed=sd, cohort="EU-LowObs")
                     for r in eval_rows(out_un, y_un, m_un, thr, base, ts, NAMES[kind])]
            del model, out, out_un
            gc.collect(); torch.cuda.empty_cache()
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(RES, "eu_lowobs.csv"), index=False, encoding="utf-8-sig")
        s = df.groupby(["model", "variable"], as_index=False).agg(
            CRPS_mean=("CRPS", "mean"), CRPS_std=("CRPS", "std"),
            twCRPS95_mean=("twCRPS95", "mean"), RMSE_mean=("RMSE", "mean"))
        s.to_csv(os.path.join(RES, "eu_lowobs_summary.csv"), index=False, encoding="utf-8-sig")
    del hm, low
    gc.collect(); torch.cuda.empty_cache()


def base_rates_low(thr, y, m):
    out = {}
    for v, k, key, i, dr in [("TMP", 0, "tmp", 4, "high"), ("WSPD", 4, "wspd", 4, "high"),
                             ("SLP", 5, "slp", 1, "low")]:
        th = thr[key][:, i]
        e = (y[v] > th[None, :, None]) if dr == "high" else (y[v] < th[None, :, None])
        out[v] = float(e[m[v]].mean()) if m[v].any() else np.nan
        out[v + "_th"] = th
    out["WB"] = float((y["WB"] > thr["wb"][:, 4][None, :, None])[m["WB"]].mean())
    out["WB_th"] = thr["wb"][:, 4]
    return out


# ---------------------------------------------------------------- 模块 C 归纳泛化
def run_inductive(a, seeds, EP, MINEP, PAT):
    log("[inductive] 20% 未见站零样本归纳泛化（Cold-Start IDW & Warm-Stats）", "eval")
    rows, snaptot = [], {}
    split_info = {}
    for region in ["na_large", "eu_full"]:
        hub = core.GeoHub(os.path.join(core.CACHE, region + ".npz"), region)
        rng = np.random.default_rng(0)
        perm = rng.permutation(hub.N)
        n_un = int(round(0.2 * hub.N))
        unseen = np.sort(perm[:n_un]); seen = np.sort(perm[n_un:])
        assert len(set(seen.tolist()) & set(unseen.tolist())) == 0
        split_info[region] = dict(seen=seen.tolist(), unseen=unseen.tolist())
        log(f"[inductive] {region}: N={hub.N} seen={len(seen)} unseen={len(unseen)}")
        hs = hub.view(seen, name=f"{region}_seen")

        # 双口径统计量
        mean_all = hub.mean.cpu().numpy(); std_all = hub.std.cpu().numpy()
        D = hub.geo["D"]
        cm = core.idw_values(D, seen, mean_all[seen], unseen)
        cs = core.idw_values(D, seen, std_all[seen], unseen)
        mean_c = torch.tensor(mean_all.copy(), device=core.DEV)
        std_c = torch.tensor(std_all.copy(), device=core.DEV)
        mean_c[unseen] = torch.tensor(cm, device=core.DEV)
        std_c[unseen] = torch.tensor(cs, device=core.DEV)
        std_c = torch.clamp(std_c, min=1e-3)
        thr_all = {k: hub.thr[k].cpu().numpy() for k in core.THR_KEYS}
        thr_c = {}
        for k in core.THR_KEYS:
            arr = thr_all[k].copy()
            arr[unseen] = core.idw_values(D, seen, thr_all[k][seen], unseen)
            thr_c[k] = arr
        hub_cold = hub.view(None, mean=mean_c, std=std_c,
                            thr={k: torch.tensor(thr_c[k], device=core.DEV) for k in core.THR_KEYS},
                            name=f"{region}_cold")
        hub_warm = hub.view(None, name=f"{region}_warm")

        # 训练（严格只用 seen 的 hub）
        tr_dir = os.path.join(CKPT, f"inductive_{region}")
        os.makedirs(tr_dir, exist_ok=True)
        y_te, m_te = refs(hub, hub.h_te)
        y_un = {v: y_te[v][:, unseen] for v in y_te}
        m_un = {v: m_te[v][:, unseen] for v in m_te}
        base_cold = base_rates_low({k: thr_c[k][unseen] for k in core.THR_KEYS}, y_un, m_un)
        base_warm = base_rates_low({k: thr_all[k][unseen] for k in core.THR_KEYS}, y_un, m_un)

        for kind in core.INDUCTIVE_KINDS:
            name = NAMES[kind]
            for sd in seeds:
                tag = f"{kind}_{sd}"
                path = os.path.join(tr_dir, f"{tag}.pt")
                if a.reuse and os.path.exists(path):
                    model = core.build(kind, hs).to(core.DEV)
                    model.load_state_dict(torch.load(path, map_location=core.DEV)); model.eval()
                    log(f"reuse {name}@{sd} (inductive {region})", "eval")
                else:
                    log(f"train {name}@{sd} (inductive {region}, N={hs.N})", "train")
                    model = core.build(kind, hs).to(core.DEV)
                    model = core.train_model(hs, kind, tag, sd, tr_dir, epochs=EP,
                                             bs=32 if region == "na_large" else 64,
                                             accum=4 if region == "na_large" else 2,
                                             min_epochs=MINEP, patience=PAT, lam=.25,
                                             logf=_LOGS["train"], val_bs=64)
                for cal, hh, thr_e, base_e in [("Cold-StartIDW", hub_cold, thr_c, base_cold),
                                               ("Warm-Stats", hub_warm, thr_all, base_warm)]:
                    out = core.infer(hh, model, hh.h_te, bs=16 if region == "na_large" else 24)
                    ou = {v: {k: out[v][k][:, unseen] for k in out[v]} for v in out if v in core.VARS}
                    ou["viol"] = out["viol"]
                    tsu = {v: 0.3 for v in V4}
                    rr = eval_rows(ou, y_un, m_un, {k: thr_e[k][unseen] for k in core.THR_KEYS},
                                   base_e, tsu, name)
                    rows += [dict(r, region=region, caliper=cal, seed=sd) for r in rr]
                    for v in V4:
                        for mt in ("CRPS", "twCRPS95", "MSE"):
                            key = (region, cal, name, v, mt)
                            snaptot.setdefault(key, np.zeros(len(hh.h_te)))
                            snaptot[key] += snapvec(ou, y_un, m_un, v, mt) / len(seeds)
                    del out, ou
                    gc.collect(); torch.cuda.empty_cache()
                del model
                if region == "na_large":
                    gc.collect(); torch.cuda.empty_cache()
        del hub, hs, hub_cold, hub_warm
        gc.collect(); torch.cuda.empty_cache()

    json.dump(split_info, open(os.path.join(RES, "inductive_split.json"), "w"))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "inductive_unseen.csv"), index=False, encoding="utf-8-sig")
    s = df.groupby(["region", "caliper", "model", "variable"], as_index=False).agg(
        CRPS_mean=("CRPS", "mean"), CRPS_std=("CRPS", "std"),
        twCRPS95_mean=("twCRPS95", "mean"), RMSE_mean=("RMSE", "mean"),
        twCRPS95_std=("twCRPS95", "std"), RMSE_std=("RMSE", "std"))
    s.to_csv(os.path.join(RES, "inductive_unseen_summary.csv"), index=False, encoding="utf-8-sig")

    # bootstrap: M16 vs 其余
    brows = []
    for region in ["na_large", "eu_full"]:
        for cal in ["Cold-StartIDW", "Warm-Stats"]:
            for b in core.INDUCTIVE_KINDS:
                if b == "m16syn":
                    continue
                for v in V4:
                    for mt in ("CRPS", "twCRPS95", "MSE"):
                        d = snaptot[(region, cal, "M16-GeoSynSTG", v, mt)] - \
                            snaptot[(region, cal, NAMES[b], v, mt)]
                        bm = float(np.mean(snaptot[(region, cal, NAMES[b], v, mt)]))
                        for blk in (7, 14, 28):
                            r = metrics.block_bootstrap(d, blk, 2000, seed=0, base=bm)
                            brows.append(dict(region=region, caliper=cal,
                                              compare=f"M16-GeoSynSTG-{NAMES[b]}",
                                              variable=v, metric=mt, block=blk, **r))
    pd.DataFrame(brows).to_csv(os.path.join(RES, "inductive_bootstrap.csv"),
                               index=False, encoding="utf-8-sig")
    log("[inductive] done", "eval")


# ---------------------------------------------------------------- 模块 D 跨洲迁移
def run_transfer(a, seeds):
    log("[transfer] NA-Large -> EU / EA 零样本迁移审计", "eval")
    rows = []
    for tgt, region in [("EU", "eu_full"), ("EA", "ea_full")]:
        hub = core.GeoHub(os.path.join(core.CACHE, region + ".npz"), region)
        amax = float(hub.geo["anchors"][16]["dist"].max())
        assert amax < 3500.0, (region, amax)
        log(f"[transfer] {tgt} anchor_dist.max={amax:.1f}km (<3500, 未误用北美坐标)")
        y_te, m_te = refs(hub, hub.h_te)
        y_va, m_va = refs(hub, hub.h_va)
        thr = thr_np(hub)
        base = base_rates(hub, y_te, m_te)
        for kind in core.TRANSFER_KINDS:
            for sd in seeds:
                path = os.path.join(CKPT, "na", f"{kind}_{sd}.pt")
                if not os.path.exists(path):
                    log(f"[transfer] missing NA ckpt {path}")
                    continue
                model = core.build(kind, hub).to(core.DEV)
                model.load_state_dict(torch.load(path, map_location=core.DEV)); model.eval()
                out_va = core.infer(hub, model, hub.h_va, bs=24)
                out_te = core.infer(hub, model, hub.h_te, bs=24)
                ts = {v: metrics.select_thr(out_va[v]["p95"],
                                            event(y_va[v], m_va[v], base[v + "_th"], v), m_va[v])
                      for v in V4}
                rows += [dict(r, target=tgt, source="NA->"+tgt, seed=sd)
                         for r in eval_rows(out_te, y_te, m_te, thr, base, ts,
                                            f"{NAMES[kind]} (NA->{tgt})")]
                del model, out_va, out_te
                gc.collect(); torch.cuda.empty_cache()
        tbl = core.clim_tables(hub)
        cte = clim_out(hub, tbl, hub.h_te, y_te)
        ts_c = {v: 0.3 for v in V4}
        rows += [dict(r, target=tgt, source="Climatology", seed=np.nan)
                 for r in eval_rows(cte, y_te, m_te, thr, base, ts_c, "Climatology")]
        del tbl, cte, hub
        gc.collect(); torch.cuda.empty_cache()
    dfp = pd.DataFrame(rows)
    dfp.to_csv(os.path.join(RES, "cross_continent_transfer.csv"), index=False, encoding="utf-8-sig")
    s = dfp.groupby(["target", "source", "model", "variable"], as_index=False).agg(
        CRPS_mean=("CRPS", "mean"), CRPS_std=("CRPS", "std"),
        twCRPS95_mean=("twCRPS95", "mean"), RMSE_mean=("RMSE", "mean"))
    s.to_csv(os.path.join(RES, "cross_continent_transfer_summary.csv"), index=False,
             encoding="utf-8-sig")
    log("[transfer] done", "eval")


# ---------------------------------------------------------------- 图表 + 闸门 + 报告
def _read(name):
    p = os.path.join(RES, name)
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()


def _vm(f, model, v, c):
    r = f[(f.model == model) & (f.variable == v)]
    return float(r[c].values[0]) if len(r) else np.nan


def _pb(b, A, B, v, met, blk=7):
    r = b[(b["compare"] == f"{A}-{B}") & (b.variable == v) & (b.metric == met) & (b.block == blk)]
    return (float(r.p_one_sided.values[0]), float(r.mean_diff.values[0])) if len(r) else (1.0, np.nan)


def judge():
    main = _read("na_main.csv"); bst = _read("na_bootstrap.csv")
    eff = _read("na_large_efficiency.csv")
    eu = _read("eu_main.csv"); eub = _read("eu_bootstrap.csv"); euc = _read("eu_conformal.csv")
    ea = _read("ea_main.csv"); eab = _read("ea_bootstrap.csv"); eac = _read("ea_conformal.csv")
    ind = _read("inductive_unseen_summary.csv"); indb = _read("inductive_bootstrap.csv")
    logs = open(os.path.join(RES, "tests_output.txt"), encoding="utf-8").read() \
        if os.path.exists(os.path.join(RES, "tests_output.txt")) else ""

    tests_ok = "ALL 12 MANDATORY TESTS PASSED" in logs
    A = "M16-GeoSynSTG"
    bases4 = ["PatchTST-Prob", "G1-LocalGAT", "M16-FreeSuper", "GWNet-NoAdp"]
    det = {}
    ok1 = True
    for B in bases4:
        for v in V3:
            p, md = _pb(bst, A, B, v, "CRPS")
            better = _vm(main, A, v, "CRPS_mean") < _vm(main, B, v, "CRPS_mean")
            sig = better and p < .005
            det[f"{B}:{v}"] = dict(p_one_sided=p, mean_diff=md, better=bool(better), significant=bool(sig))
            ok1 = ok1 and sig
    m25 = {}
    for B in bases4:
        for v in V3:
            p, md = _pb(bst, "M25-GeoSynSTG", B, v, "CRPS")
            m25[f"{B}:{v}"] = dict(p_one_sided=p, mean_diff=md,
                                   better=bool(_vm(main, "M25-GeoSynSTG", v, "CRPS_mean")
                                               < _vm(main, B, v, "CRPS_mean")))
    mem = {}
    if len(eff):
        for m in ["M16-GeoSynSTG", "M25-GeoSynSTG", "G2-GlobalGeo", "GraphWaveNet-Prob"]:
            r = eff[eff.model == m]
            mem[m] = float(r.train_peak_mem_GB.values[0]) if len(r) else np.nan
    mem_ok = bool(np.isfinite(mem.get("M16-GeoSynSTG", np.nan)) and
                  np.isfinite(mem.get("G2-GlobalGeo", np.nan)) and
                  mem["M16-GeoSynSTG"] < mem["G2-GlobalGeo"])
    s1 = dict(pass_=bool(tests_ok and ok1 and mem_ok), tests_12_pass=tests_ok,
              detail=det, mem_GB=mem, mem_ok=mem_ok, m25_detail=m25,
              note="M16 对 4 个基线 × TMP/WSPD/SLP 全部 p<0.005 且训练峰值显存 < G2；M25 如实并列")

    det2, ok2 = {}, True
    for tag, f, b, c in [("EU-Full", eu, eub, euc), ("EA-Full", ea, eab, eac)]:
        dd = {}
        for B in bases4:
            for v in V3:
                p, md = _pb(b, A, B, v, "CRPS")
                better = _vm(f, A, v, "CRPS_mean") < _vm(f, B, v, "CRPS_mean")
                sig = better and p < .005
                dd[f"{B}:{v}"] = dict(p_one_sided=p, mean_diff=md, better=bool(better), significant=bool(sig))
                ok2 = ok2 and sig
        cov = {}
        if len(c):
            sub = c[(c.model == A) & (c.method == "GlobalScaledACI")]
            cov = {v: float(sub[sub.variable == v].coverage.values[0]) for v in V4} if len(sub) else {}
        if cov:
            ok2 = ok2 and all(.88 <= x <= .92 for x in cov.values())
        else:
            ok2 = False
        det2[tag] = dict(detail=dd, coverage=cov)
    s2 = dict(pass_=bool(tests_ok and ok2), tests_12_pass=tests_ok, detail=det2,
              note="EU/EA 各 3 变量 × 4 基线全部 p<0.005、0 退化；24h ACI 覆盖 0.88-0.92")

    det3, ok3 = {}, True
    if len(ind):
        for region in ["na_large", "eu_full"]:
            for cal in ["Cold-StartIDW", "Warm-Stats"]:
                for B in ["PatchTST-Prob", "G1-LocalGAT", "M16-FreeSuper", "GWNet-NoAdp"]:
                    r = ind[(ind.region == region) & (ind.caliper == cal) & (ind.model == A)
                            & (ind.variable == "TMP")]
                    rb = ind[(ind.region == region) & (ind.caliper == cal) & (ind.model == B)
                             & (ind.variable == "TMP")]
                    if not len(r) or not len(rb):
                        ok3 = False
                        continue
                    better = float(r.CRPS_mean.values[0]) < float(rb.CRPS_mean.values[0])
                    rb2 = indb[(indb.region == region) & (indb.caliper == cal) &
                               (indb["compare"] == f"M16-GeoSynSTG-{B}") & (indb.variable == "TMP") &
                               (indb.metric == "CRPS") & (indb.block == 7)]
                    p = float(rb2.p_one_sided.values[0]) if len(rb2) else 1.0
                    sig = better and p < .005
                    det3[f"{region}:{cal}:{B}"] = dict(p_one_sided=p, better=bool(better),
                                                      significant=bool(sig))
                    if cal == "Cold-StartIDW":
                        ok3 = ok3 and sig
    else:
        ok3 = False
    s3 = dict(pass_=bool(tests_ok and ok3), tests_12_pass=tests_ok, detail=det3,
              note="Cold-Start IDW 口径下 M16 对 4 基线 TMP CRPS 全部显著（Warm 口径并列如实报告）")
    tr = _read("cross_continent_transfer_summary.csv")
    s4 = dict(pass_=None, n_rows=int(len(tr)), note="跨洲零样本审计：如实报告，不作硬闸门")
    return dict(gates=dict(S1=s1, S2=s2, S3=s3, S4=s4),
                overall_pass=bool(s1["pass_"] and s2["pass_"] and s3["pass_"]))


def write_report(gates):
    L = []
    L.append("# GeoSynSTG 小论文正式实验 · 批次2：大域扩展性 + 多洲独立盲测 + 归纳泛化 + 跨洲迁移\n")
    L.append("> 统一概率框架（11 分位梯形 CRPS + 零偏热力学硬投影 + 24h 因果 Scaled-ACI）；"
             "统一因果 LOCF 输入、统一训练协议（3 种子 / 20 epoch / AdamW / Cosine / 梯度累积等效 bs=128）；"
             "所有空间拓扑由 `build_geo_context` 动态构建，模型内零区域 buffer。\n")
    L.append("## 0. 冷酷闸门判定表（如实报告）\n")
    g = gates["gates"]
    rows = [
        dict(gate="S1 大域一体扩展性 (NA-Large)", pass_=g["S1"]["pass_"],
             evidence=f"12 项断言={g['S1']['tests_12_pass']}; 对 4 基线×TMP/WSPD/SLP 全部 p<0.005="
                      f"{all(v['significant'] for v in g['S1']['detail'].values())}; "
                      f"训练峰值显存 M16={g['S1']['mem_GB'].get('M16-GeoSynSTG')}GB vs "
                      f"G2={g['S1']['mem_GB'].get('G2-GlobalGeo')}GB"),
        dict(gate="S2 欧亚独立盲测 (EU/EA-Full)", pass_=g["S2"]["pass_"],
             evidence="; ".join(f"{k}: 显著={all(v['significant'] for v in d['detail'].values())}, "
                                f"ACI覆盖={ {kk: round(vv,3) for kk,vv in d['coverage'].items()} }"
                                for k, d in g["S2"]["detail"].items())),
        dict(gate="S3 20% 未见站归纳泛化", pass_=g["S3"]["pass_"],
             evidence=f"Cold-Start IDW：{sum(v['significant'] for k, v in g['S3']['detail'].items() if 'Cold' in k)}"
                      f"/{sum(1 for k in g['S3']['detail'] if 'Cold' in k)} 项显著（Warm 口径见 §6）"),
        dict(gate="S4 跨洲零样本迁移审计", pass_="（不作硬闸门）",
             evidence=f"共 {g['S4']['n_rows']} 行结果，见 §8"),
    ]
    L.append(_md(pd.DataFrame(rows)) + "\n")
    L.append(f"**总体判定：{'S1–S3 全部通过' if gates['overall_pass'] else '存在未通过闸门（详见下文，绝不粉饰）'}**\n")

    na = _read("na_main.csv"); eff = _read("na_large_efficiency.csv")
    L.append("## 1. 模块 A：NA-Large (N≈600) 真实大域主表（2022–2023 测试集，MASK==1，3 种子均值）\n")
    if len(na):
        cols = ["model", "variable", "RMSE_mean", "q50_MAE_mean", "Tail95_RMSE_mean",
                "CRPS_mean", "CRPS_std", "twCRPS95_mean", "BSS95_mean", "PR_AUC95_mean",
                "Prob_CSI95_mean", "ViolRate_mean", "params_k_mean", "latency_ms_mean"]
        L.append(_md(na[[c for c in cols if c in na.columns]]) + "\n")
    L.append("## 2. 模块 A：精度-资源帕累托（训练/推理峰值显存与单步延迟，bs=16）\n")
    if len(eff):
        L.append(_md(eff[["model", "params_k", "bs_used", "train_peak_mem_GB", "infer_peak_mem_GB",
                          "train_step_ms", "infer_step_ms", "oom"]]) + "\n")
    for tag, title in [("eu", "## 3. 模块 B：EU-Full 独立盲测"), ("ea", "## 4. 模块 B：EA-Full 独立盲测")]:
        f = _read(f"{tag}_main.csv")
        L.append(title + "\n")
        if len(f):
            cols = ["model", "variable", "RMSE_mean", "CRPS_mean", "CRPS_std",
                    "twCRPS95_mean", "BSS95_mean", "Prob_CSI95_mean", "ViolRate_mean"]
            L.append(_md(f[[c for c in cols if c in f.columns]]) + "\n")
        c = _read(f"{tag}_conformal.csv")
        if len(c):
            sub = c[c.method == "GlobalScaledACI"][["model", "variable", "coverage", "exante",
                                                    "trigger_rate", "posthoc", "norm_fixed_winkler"]]
            L.append(_md(sub) + "\n")
    low = _read("eu_lowobs_summary.csv")
    L.append("## 5. 模块 B：EU-LowObs 真实高缺测队列（50%–85% 训练期实测率）\n")
    if len(low):
        L.append(_md(low) + "\n")
        try:
            pv = _read("provenance_audit_eu_low.csv")
            L.append(f"> 队列实测率 min_rate_4core：均值 {pv.min_rate_4core.mean():.3f}，"
                     f"范围 [{pv.min_rate_4core.min():.3f}, {pv.min_rate_4core.max():.3f}]，"
                     f"站点数 {len(pv)}。\n")
        except Exception:
            pass
    ind = _read("inductive_unseen_summary.csv")
    L.append("## 6. 模块 C：20% 未见站零样本归纳泛化（仅取 unseen 20% 切片）\n")
    if len(ind):
        pv = ind[(ind.caliper == "Cold-StartIDW") & (ind.variable == "TMP")]
        L.append(_md(pv[["region", "model", "CRPS_mean", "CRPS_std", "twCRPS95_mean",
                         "RMSE_mean"]]) + "\n")
        pw = ind[(ind.caliper == "Warm-Stats") & (ind.variable == "TMP")]
        L.append("**Warm-Stats 口径（有站史气候均值、从未参与训练）**\n")
        L.append(_md(pw[["region", "model", "CRPS_mean", "CRPS_std", "twCRPS95_mean",
                         "RMSE_mean"]]) + "\n")
        L.append("> `GraphWaveNet-Prob` 为 Transductive（固定站 ID E1/E2），在未见站场景记 N/A，未参与。\n")
    trf = _read("cross_continent_transfer_summary.csv")
    L.append("## 7. 模块 D：NA-Large → EU / EA 跨洲零样本迁移\n")
    if len(trf):
        L.append(_md(trf[trf.variable == "TMP"][["target", "source", "model", "CRPS_mean",
                                                 "twCRPS95_mean", "RMSE_mean"]]) + "\n")
        L.append("> 零微调直接前向；目标洲统计量按本地训练同口径使用（在报告与图表中如实披露域偏移）。\n")
    L.append("## 8. 图表\n")
    for nm in ["fig1_na_large_pareto.png", "fig2_multiregion_replication.png",
               "fig3_inductive_unseen_stations.png", "fig4_cross_continent_and_lowobs.png"]:
        if os.path.exists(os.path.join(FIG, nm)):
            L.append(f"![{nm}](results/figures/{nm})\n")
    L.append("## 9. 结论（客观）\n")
    L.append(f"1. **大域扩展性**：S1 {'通过' if g['S1']['pass_'] else '未通过'}——M16 相对 4 个可归纳基线"
             f"在 TMP/WSPD/SLP 的 CRPS 显著（p<0.005）={all(v['significant'] for v in g['S1']['detail'].values())}，"
             f"训练峰值显存 {g['S1']['mem_GB'].get('M16-GeoSynSTG')}GB < G2 {g['S1']['mem_GB'].get('G2-GlobalGeo')}GB。")
    L.append(f"2. **多洲复现**：S2 {'通过' if g['S2']['pass_'] else '未通过'}——EU/EA 双洲独立训练测试，"
             f"逐项胜负与 p 值见 §3/§4，高缺测队列结果见 §5，均如实披露。")
    L.append(f"3. **归纳泛化**：S3 {'通过' if g['S3']['pass_'] else '未通过'}——严格 80/20 站隔离，"
             f"Cold-Start IDW 与 Warm-Stats 双口径只统计未见站；显著性见 `inductive_bootstrap.csv`。")
    L.append("4. **跨洲迁移**：S4 不作硬闸门，完整汇报零样本相对本地训练与 Climatology 的差距，"
             "用于分析物理可迁移性与域偏移，不做选择性报告。\n")
    open(os.path.join(ROOT, "REPORT.md"), "w", encoding="utf-8").write("\n".join(L))
    log("REPORT.md written", "eval")


def _md(df, ff="%.4f"):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if not np.isfinite(v) else ff % v)
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def make_figs():
    viz.fig1(_read("na_main.csv"), _read("na_large_efficiency.csv"),
             os.path.join(FIG, "fig1_na_large_pareto.png"))
    viz.fig2(_read("na_main.csv"), _read("eu_main.csv"), _read("ea_main.csv"),
             os.path.join(FIG, "fig2_multiregion_replication.png"))
    viz.fig3(_read("inductive_unseen_summary.csv"), os.path.join(RES, "inductive_split.json"),
             os.path.join(core.CACHE, "na_large.npz"), os.path.join(core.CACHE, "eu_full.npz"),
             os.path.join(FIG, "fig3_inductive_unseen_stations.png"))
    viz.fig4(_read("eu_lowobs_summary.csv"), _read("cross_continent_transfer_summary.csv"),
             os.path.join(FIG, "fig4_cross_continent_and_lowobs.png"))


def make_zip():
    out = os.path.join(ROOT, "GeoSyn_Paper_Batch2_ScaleMultiRegion.zip")
    if os.path.exists(out):
        os.remove(out)
    skip = {"checkpoints", "cache", "__pycache__"}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for dp, dns, fns in os.walk(ROOT):
            dns[:] = [d for d in dns if d not in skip]
            for fn in fns:
                if fn.endswith(".zip"):
                    continue
                p = os.path.join(dp, fn)
                z.write(p, os.path.relpath(p, ROOT))
    log(f"zip -> {out}", "eval")


def run_report(a):
    make_figs()
    gates = judge()
    json.dump(gates, open(os.path.join(RES, "gates.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    log("gates " + json.dumps(gates, ensure_ascii=False), "eval")
    write_report(gates)
    make_zip()


# ---------------------------------------------------------------- 主入口
def main():
    global _LOGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["prep", "na", "eu", "ea", "inductive", "transfer", "report", "all"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=0)
    a = ap.parse_args()
    EP = 1 if a.quick else (a.epochs or 20)
    MINEP = 1 if a.quick else 12
    PAT = 99 if a.quick else 5
    seeds = SEEDS[:1] if a.quick else SEEDS[:a.seeds]

    _LOGS["train"] = open(TRAIN_LOG, "a", encoding="utf-8")
    _LOGS["eval"] = open(EVAL_LOG, "a", encoding="utf-8")
    _LOGS["train"].write(f"\n===== session {time.strftime('%Y-%m-%d %H:%M:%S')} "
                         f"stage={a.stage} quick={a.quick} reuse={a.reuse} seeds={seeds} "
                         f"epochs={EP} =====\n")
    _LOGS["train"].flush()
    t0 = time.time()

    stages = ["na", "eu", "ea", "inductive", "transfer", "report"] if a.stage == "all" else [a.stage]
    need = [os.path.join(core.CACHE, f + ".npz") for f in
            ("na_large", "eu_full", "ea_full", "eu_low")]
    if any(not os.path.exists(p) for p in need) and "prep" not in stages:
        log("[prep] cache 缺失，自动先执行 prep_regions", "eval")
        import prep_regions
        prep_regions.main()
    for st in stages:
        if st == "prep":
            import prep_regions
            prep_regions.main()
        elif st in ("na", "eu", "ea"):
            run_region_stage(st, a, seeds, EP, MINEP, PAT)
        elif st == "inductive":
            run_inductive(a, seeds, EP, MINEP, PAT)
        elif st == "transfer":
            run_transfer(a, seeds)
        elif st == "report":
            run_report(a)
    log(f"ALL DONE ({a.stage}) in {(time.time()-t0)/60:.1f} min", "eval")
    _LOGS["train"].close(); _LOGS["eval"].close()


if __name__ == "__main__":
    main()
