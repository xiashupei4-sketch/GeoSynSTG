# -*- coding: utf-8 -*-
"""Part C / 统一评测 · 物理单位 MAE / RMSE、分层子集、配对块自助检验与 Property 1 审计。

严格口径（全模型一致）：
  * 有效标签掩码 ym > 0.5；逐快照逐站逐时效聚合；
  * 官方点预测模型：MAE/RMSE 均来自其物理输出；
  * 既有概率模型：MAE 用 q50，RMSE 用梯形点估计 sum_j w_j q_j（与 Batch 1 metrics_summary 逐位一致）；
  * Δ 与削减率严格使用「同一站点子集」的 Clean 分母。
"""
import hashlib
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

import discover_b6 as D
import core
import metrics as BM
import models_b15 as M15
import propagation as PROP

DEV = D.DEV
V3 = D.V3
SEEDS = D.SEEDS

REGIONS = ["West25", "Central25", "East25"]
RINGS = ["Outage-0Hop", "Healthy-1Hop", "Healthy-2Hop", "Healthy-Remote", "Healthy-All"]


# ================================================================ 掩码 / 子集
def build_masks(hub):
    orig = np.sort(np.random.default_rng(0).choice(hub.N, 30, replace=False))
    masks = {"orig": orig}
    for k in range(1, 11):
        masks[f"m{1000 + k}"] = np.sort(
            np.random.default_rng(1000 + k).choice(hub.N, 30, replace=False))
    for mid, ids in masks.items():
        assert len(ids) == 30
        assert len(set(ids.tolist())) == 30
    return masks


def _hash_ids(ids):
    return hashlib.sha256(np.asarray(ids, np.int64).tobytes()).hexdigest()


def mask_manifest(masks):
    out = {}
    for mid, ids in masks.items():
        healthy = np.setdiff1d(np.arange(100), ids)
        out[mid] = dict(outage_ids=[int(x) for x in ids],
                        healthy_ids=[int(x) for x in healthy],
                        outage_hash=_hash_ids(ids), healthy_hash=_hash_ids(healthy),
                        rng_seed=(0 if mid == "orig" else int(mid[1:])))
    return out


_RING_MAP = {"Outage-0Hop": "Outage_0Hop", "Healthy-1Hop": "Healthy_1Hop",
             "Healthy-2Hop": "Healthy_2Hop",
             "Healthy-Remote": "Healthy_Remote_ge3Hop",
             "Healthy-All": "Healthy_All"}


def build_regions(hub):
    regions = PROP.regional_blocks_25(hub)
    rings = {}
    for r in REGIONS:
        raw = PROP.directed_hop_rings(hub, regions[r])[0]
        rings[r] = {k: raw[v] for k, v in _RING_MAP.items()}
    return regions, rings


def build_condition_subsets(hub, masks, regions, rings):
    """返回 {cond: {subset_name: idx_array}}。"""
    allid = np.arange(hub.N)
    healthy70 = np.setdiff1d(allid, masks["orig"])
    deg, _ = PROP.random_degree_buckets(hub, masks["orig"], healthy70)
    out = {}
    clean = {"All-100": allid, "Healthy-70": healthy70, "Outage-30": masks["orig"],
             "Deg_0_1": deg["Deg_0_1"], "Deg_2_3": deg["Deg_2_3"],
             "Deg_ge4": deg["Deg_ge4"]}
    for r in REGIONS:
        for rg in RINGS:
            clean[f"{r}::{rg}"] = rings[r][rg]
    out["Clean"] = clean
    out["Random30"] = {"All-100": allid, "Outage-30": masks["orig"],
                       "Healthy-70": healthy70, "Deg_0_1": deg["Deg_0_1"],
                       "Deg_2_3": deg["Deg_2_3"], "Deg_ge4": deg["Deg_ge4"]}
    for r in REGIONS:
        out[f"Regional25_{r}"] = {rg: rings[r][rg] for rg in RINGS}
    for mid in masks:
        if mid == "orig":
            continue
        out[mid] = {"All-100": allid, "Outage-30": masks[mid],
                    "Healthy-70": np.setdiff1d(allid, masks[mid])}
    return out


CONDS = ["Clean", "Random30"] + [f"Regional25_{r}" for r in REGIONS] + \
        [f"m{1000 + k}" for k in range(1, 11)]


# ================================================================ 累加器
class Accumulator:
    """逐 (model, seed, cond, var, subset) 保存逐快照 abs_sum / sq_sum / cnt。"""

    def __init__(self):
        self.d = defaultdict(dict)

    def add(self, model, seed, cond, var, subsets, pred_mae, pred_rmse, yp, ym):
        """pred_* / yp / ym: numpy [B,24,N]（物理单位 / 真值 / 有效掩码）。"""
        ymv = (ym > 0.5)
        for name, idx in subsets.items():
            idx = np.asarray(idx, int)
            m = ymv[:, :, idx]
            ea = pred_mae[:, :, idx] - yp[:, :, idx]
            er = pred_rmse[:, :, idx] - yp[:, :, idx]
            abs_sum = (np.abs(ea) * m).sum((1, 2)).astype(np.float64)
            sq_sum = ((er ** 2) * m).sum((1, 2)).astype(np.float64)
            cnt = m.sum((1, 2)).astype(np.float64)
            self.d[(model, int(seed), cond, var, name)] = dict(
                abs_sum=abs_sum, sq_sum=sq_sum, cnt=cnt)

    def has(self, model, seed, cond, var, subset):
        return (model, int(seed), cond, var, subset) in self.d

    def totals(self, model, seed, cond, var, subset):
        r = self.d[(model, int(seed), cond, var, subset)]
        c = max(float(r["cnt"].sum()), 1e-12)
        return float(r["abs_sum"].sum() / c), float(np.sqrt(r["sq_sum"].sum() / c)), c

    def series(self, model, seed, cond, var, subset, kind="mae"):
        r = self.d[(model, int(seed), cond, var, subset)]
        c = np.maximum(r["cnt"], 1e-12)
        if kind == "mae":
            return r["abs_sum"] / c
        return np.sqrt(r["sq_sum"] / c)

    def frame(self):
        rows = []
        for (model, seed, cond, var, sub), r in self.d.items():
            c = max(float(r["cnt"].sum()), 1e-12)
            rows.append(dict(model=model, seed=seed, cond=cond, variable=var, subset=sub,
                             MAE=float(r["abs_sum"].sum() / c),
                             RMSE=float(np.sqrt(r["sq_sum"].sum() / c)),
                             n_labels=c))
        return pd.DataFrame(rows)


# ================================================================ 辅助：跨 region / 跨 seed
def _seeds_available(acc, model, cond, var, subset, seeds=SEEDS):
    return [s for s in seeds if acc.has(model, s, cond, var, subset)]


def seed_mean(acc, model, cond, var, subset, kind="mae", seeds=SEEDS):
    ss = _seeds_available(acc, model, cond, var, subset, seeds)
    if not ss:
        return None, 0
    arr = np.stack([acc.series(model, s, cond, var, subset, kind) for s in ss], 0)
    return arr.mean(0), len(ss)


def region_mean(acc, model, cond_prefix, var, ring, kind="mae", seeds=SEEDS):
    """三区域逐快照平均。"""
    parts = []
    for r in REGIONS:
        v, n = seed_mean(acc, model, f"{cond_prefix}_{r}", var, ring, kind, seeds)
        if v is not None:
            parts.append(v)
    return (np.mean(np.stack(parts, 0), 0) if parts else None)


def clean_ring_mean(acc, model, var, ring, kind="mae", seeds=SEEDS):
    parts = []
    for r in REGIONS:
        v, n = seed_mean(acc, model, "Clean", var, f"{r}::{ring}", kind, seeds)
        if v is not None:
            parts.append(v)
    return (np.mean(np.stack(parts, 0), 0) if parts else None)


def seed_totals_mean(df, model, cond, var, subset, col):
    g = df[(df.model == model) & (df.cond == cond) & (df.variable == var) &
           (df.subset == subset)]
    if not len(g):
        return np.nan, np.nan
    return float(g[col].mean()), float(g[col].std(ddof=0))


# ================================================================ 既有概率模型（Part C）
OLD_MODELS = ["GeoSynSTG(DualRel)", "STG-NoRel", "S2Transformer-Prob",
              "PatchTST-Prob", "GraphWaveNet-Prob"]
OLD_KEY = {"GeoSynSTG(DualRel)": "syn", "STG-NoRel": "norel",
           "S2Transformer-Prob": "s2t", "PatchTST-Prob": "patchtst",
           "GraphWaveNet-Prob": "gwnet"}


def build_old(hub, name):
    k = OLD_KEY[name]
    if k == "syn":
        return M15.GeoSynSTGAbl(hub, True, True)
    if k == "norel":
        return M15.GeoSynSTGAbl(hub, False, False)
    if k == "s2t":
        return M15.S2TransformerProb(hub)
    if k == "patchtst":
        return core.PatchTST()
    if k == "gwnet":
        return core.GraphWaveNet(hub)
    raise ValueError(name)


def ckpt_old(name, seed):
    k = OLD_KEY[name]
    if k in ("syn", "patchtst", "gwnet"):
        return os.path.join(D.BATCH1_CK, f"{k}_{seed}.pt")
    return os.path.join(D.BATCH15_CK, f"{k}_{seed}.pt")


def load_old(hub, name, seed):
    m = build_old(hub, name).to(DEV)
    m.load_state_dict(torch.load(ckpt_old(name, seed), map_location=DEV), strict=True)
    m.eval()
    return m


def param_old(hub, name):
    m = build_old(hub, name)
    n = int(sum(p.numel() for p in m.parameters()))
    del m
    return n


def batch_outage(hub, hs, stress=None, dur=12):
    hs_t = torch.as_tensor(np.asarray(hs), device=DEV, dtype=torch.long)
    hist = hs_t[:, None] + torch.arange(-47, 1, device=DEV)[None, :]
    fut = hs_t[:, None] + torch.arange(1, 25, device=DEV)[None, :]
    B = len(hs_t)
    oc = hub.obs_causal_n[:, hist, :].permute(1, 0, 2, 3)
    mask_h = hub.mask[:, hist, :].permute(1, 0, 2, 3)
    hod = (hist % 24).float() / 24
    doy = (hist % 8760).float() / 8760
    tenc = torch.stack([torch.sin(2 * torch.pi * hod), torch.cos(2 * torch.pi * hod),
                        torch.sin(2 * torch.pi * doy), torch.cos(2 * torch.pi * doy)], -1)
    tenc = tenc[:, None].expand(B, hub.N, 48, 4)
    x = torch.cat([oc, mask_h, tenc], -1)
    rel = mask_h[:, :, -12:, :].mean(dim=(2, 3))
    if stress is not None and dur > 0:
        idx = torch.as_tensor(np.asarray(stress), device=DEV, dtype=torch.long)
        x[:, idx, -dur:, :6] = oc[:, idx, -(dur + 1):-dur, :]
        x[:, idx, -dur:, 6:12] = 0.0
        rel = x[:, :, -12:, 6:12].mean(dim=(2, 3))
    y = hub.obs_n[:, fut, :].permute(1, 0, 2, 3)
    ym = hub.mask[:, fut, :].permute(1, 0, 2, 3)
    yp = hub.obs[:, fut, :].permute(1, 0, 2, 3)
    ea = hub.est[None].expand(B, -1, -1)
    return dict(x=x, y=y, ym=ym, yp=yp, ea=ea, rel=rel)


@torch.no_grad()
def infer_old(hub, model, hs, stress=None, dur=12, bs=64):
    out = {v: dict(mae=[], mae_point=[], rmse=[], yp=[], ym=[]) for v in V3}
    model.eval()
    hs = np.asarray(hs)
    W = core.W
    for i in range(0, len(hs), bs):
        b = batch_outage(hub, hs[i:i + bs], stress, dur)
        raw = model(b["x"], b["ea"], hub, b["rel"])
        q = core.quantile_phys(core.construct_q(raw.float()), hub)
        point = (q * W).sum(-1)
        yp = b["yp"]
        ym = b["ym"]
        for v in V3:
            ch = D.CH[v]
            # q: [B,N,24,6,11]；point/yp/ym: [B,N,24,6] → 统一转成 [B,24,N]
            # Part C 主表 MAE 按指令采用 q50；历史锚点核对另用 mae_point
            # （Batch1.5 的 metrics_summary.q50_MAE 列实际由点估计计算）。
            out[v]["mae"].append(q[:, :, :, ch, 5].float().cpu().numpy().transpose(0, 2, 1))
            out[v]["mae_point"].append(point[:, :, :, ch].float().cpu().numpy().transpose(0, 2, 1))
            out[v]["rmse"].append(point[:, :, :, ch].float().cpu().numpy().transpose(0, 2, 1))
            out[v]["yp"].append(yp[..., ch].float().cpu().numpy().transpose(0, 2, 1))
            out[v]["ym"].append(ym[..., ch].float().cpu().numpy().transpose(0, 2, 1))
    for v in V3:
        for k in out[v]:
            out[v][k] = np.concatenate(out[v][k], 0)
    return out


# ================================================================ 自助检验
def boot_pair(A, B, block=7, n=2000, seed=0):
    r = BM.block_bootstrap(np.asarray(A) - np.asarray(B), block, n, seed=seed,
                           base=float(np.mean(B)))
    return r


def boot_row(acc, modelA, modelB, var, scenario, subset, kind="mae",
             cond_A=None, cond_B=None, clean_subset=None, delta=False, seeds=SEEDS):
    cond_A = cond_A or scenario
    cond_B = cond_B or scenario
    A_parts, B_parts, wins, nseed = [], [], 0, 0
    for s in seeds:
        if subset is None:
            continue
        if acc.has(modelA, s, cond_A, var, subset) and acc.has(modelB, s, cond_B, var, subset):
            a = acc.series(modelA, s, cond_A, var, subset, kind)
            b = acc.series(modelB, s, cond_B, var, subset, kind)
            if delta:
                a = a - acc.series(modelA, s, "Clean", var, clean_subset, kind)[:len(a)]
                b = b - acc.series(modelB, s, "Clean", var, clean_subset, kind)[:len(b)]
            A_parts.append(a)
            B_parts.append(b)
            nseed += 1
            wins += int(np.mean(a - b) < 0)
    if not A_parts:
        return None
    A = np.mean(np.stack(A_parts, 0), 0)
    B = np.mean(np.stack(B_parts, 0), 0)
    r = boot_pair(A, B)
    return dict(var=var, scenario=scenario, subset=subset, metric=kind,
                mean_A=float(np.mean(A)), mean_B=float(np.mean(B)),
                mean_diff=r["mean_diff"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"],
                p_two_sided=r["p_two_sided"], n_seeds_A_better=int(wins),
                n_seeds=int(nseed), n_snapshots=int(len(A)))


# ================================================================ Property 1 审计
def _mass_intra(rel_b, patch, w_intra, eps):
    """子图内：返回 [(P_B, measured, theory, abs_diff), ...]。"""
    rho = eps / (1.0 + eps)
    rows = []
    P, Nq, Nk = w_intra.shape
    for p in range(P):
        key_rel = rel_b[patch[p]]
        out = key_rel < 1e-6
        pb = float(out.mean())
        if pb <= 0:
            continue
        meas = float((w_intra[p] * out[None, :]).sum(-1).mean())
        theo = rho * pb / (1.0 - pb + rho * pb)
        rows.append((pb, meas, theo, abs(meas - theo)))
    return rows


def mass_audit(acc_rows, hub, model, bundle, hs, cond_name, stress, var,
               eps=0.05, seed=42):
    import official_s2t as OS
    cap = OS.predict_capture(hub, model, hs, var, stress=stress, eps=eps)
    B = cap["rel"].shape[0]
    P = bundle.patch.shape[0]
    records = []
    for li, lay in enumerate(cap["layers"]):
        nsub = lay["intra"].shape[-1]
        intra = lay["intra"].reshape(B, P, nsub, nsub)
        inter = lay["inter"].reshape(B, P, P)
        rho = eps / (1.0 + eps)
        for kind in ("intra", "inter"):
            vals = []
            for b in range(B):
                if kind == "intra":
                    vals.extend(_mass_intra(cap["rel"][b], bundle.patch, intra[b], eps))
                else:
                    rbar = np.array([cap["rel"][b][bundle.patch[p]].mean()
                                     for p in range(P)])
                    out = rbar < 1e-6
                    pb = float(out.mean())
                    if pb > 0:
                        meas = float((inter[b] * out[None, :]).sum(-1).mean())
                        theo = rho * pb / (1.0 - pb + rho * pb)
                        vals.append((pb, meas, theo, abs(meas - theo)))
            if not vals:
                continue
            arr = np.asarray(vals, float)
            records.append(dict(
                variable=var, scenario=cond_name, layer=li, attention=kind,
                eps=eps, n_samples=int(len(arr)),
                P_B_mean=float(arr[:, 0].mean()),
                P_B_prime_measured=float(arr[:, 1].mean()),
                P_B_prime_theory=float(arr[:, 2].mean()),
                abs_diff_mean=float(arr[:, 3].mean()),
                abs_diff_p95=float(np.percentile(arr[:, 3], 95)),
                max_abs_diff=float(arr[:, 3].max())))
    acc_rows.extend(records)
    return records


# ================================================================ 历史锚点（T7）
# (历史文件, 历史模型名, 历史 q50_MAE 列实际使用的点估计定义)
# Batch1 用 q50；Batch1.5 eval_row 用梯形点估计（run_b15.py#L103-109）
ANCHOR_SRC = {
    "GeoSynSTG(DualRel)": ("batch1", "GeoSynSTG", "q50"),
    "STG-NoRel": ("batch15", "STG-NoRel", "point"),
    "S2Transformer-Prob": ("batch15", "S2Transformer-Prob", "point"),
    "PatchTST-Prob": ("batch1", "PatchTST-Prob", "q50"),
    "GraphWaveNet-Prob": ("batch1", "GraphWaveNet-Prob", "q50"),
}


def load_anchor():
    b1 = pd.read_csv(os.path.join(D.BATCH1_DIR, "results", "metrics_summary.csv"))
    b15 = pd.read_csv(os.path.join(D.BATCH15_DIR, "results", "metrics_summary.csv"))
    return dict(batch1=b1, batch15=b15)


def anchor_probe(hub, seeds=SEEDS, log=print, tolerance=5e-4, hs=None):
    """独立重算 5 个既有模型的 Clean All-100 物理指标，与历史 CSV 对齐。

    历史定义差异：Batch1 的 q50_MAE 用 q50；Batch1.5 的 q50_MAE 列实际用梯形点估计。
    数值残差来自跨会话 BF16/CUDA kernel 非确定性（Batch4 锚点曾用 5e-3 容差）。
    """
    anchors = load_anchor()
    rec = {}
    mx = 0.0
    for name in OLD_MODELS:
        src, hist_name, defn = ANCHOR_SRC[name]
        t = anchors[src]
        q50 = {v: [] for v in V3}
        pnt = {v: [] for v in V3}
        rms = {v: [] for v in V3}
        for s in seeds:
            m = load_old(hub, name, s)
            out = infer_old(hub, m, hub.h_te if hs is None else hs)
            for v in V3:
                yp = out[v]["yp"]
                ym = out[v]["ym"] > 0.5
                q50[v].append(float((np.abs(out[v]["mae"] - yp) * ym).sum() / ym.sum()))
                pnt[v].append(float((np.abs(out[v]["mae_point"] - yp) * ym).sum() / ym.sum()))
                rms[v].append(float(np.sqrt(((out[v]["rmse"] - yp) ** 2 * ym).sum() / ym.sum())))
            del m
            torch.cuda.empty_cache()
        for v in V3:
            h = t[(t.model == hist_name) & (t.variable == v)]
            if not len(h):
                rec[f"{name}|{v}"] = None
                continue
            mae = float(np.mean(q50[v] if defn == "q50" else pnt[v]))
            rmse = float(np.mean(rms[v]))
            hmae = float(h.q50_MAE_mean.iloc[0])
            hrmse = float(h.RMSE_mean.iloc[0])
            d = dict(model=name, variable=v, hist_source=src, hist_mae_def=defn,
                     MAE=mae, MAE_hist=hmae, RMSE=rmse, RMSE_hist=hrmse,
                     dMAE=abs(mae - hmae), dRMSE=abs(rmse - hrmse))
            mx = max(mx, d["dMAE"], d["dRMSE"])
            rec[f"{name}|{v}"] = d
            log(f"    [anchor] {name} {v} def={defn} dMAE={d['dMAE']:.2e} "
                f"dRMSE={d['dRMSE']:.2e}")
    return dict(records=rec, max_abs_dev=mx, tolerance=float(tolerance),
                note=("历史定义：Batch1=q50，Batch1.5 的 q50_MAE 列=点估计；"
                      "残差为跨会话 BF16/CUDA 非确定性"),
                pass_=bool(mx < tolerance))


def anchor_check(df, anchors, seeds=SEEDS, tolerance=1e-4):
    """旧接口保留：仅用累加器 q50_MAE 快速自检（不作为 T7 最终判定）。"""
    rec = {}
    mx = 0.0
    for name, (src, hist_name, defn) in ANCHOR_SRC.items():
        t = anchors[src]
        for v in V3:
            g = df[(df.model == name) & (df.cond == "Clean") & (df.subset == "All-100")
                   & (df.variable == v)]
            if not len(g):
                rec[f"{name}|{v}"] = None
                continue
            mae = float(g.MAE.mean())
            rmse = float(g.RMSE.mean())
            h = t[(t.model == hist_name) & (t.variable == v)]
            if not len(h):
                rec[f"{name}|{v}"] = dict(MAE=mae, RMSE=rmse, hist="MISSING")
                continue
            hmae = float(h.q50_MAE_mean.iloc[0])
            hrmse = float(h.RMSE_mean.iloc[0])
            d = dict(MAE=mae, MAE_hist=hmae, RMSE=rmse, RMSE_hist=hrmse,
                     dMAE=abs(mae - hmae), dRMSE=abs(rmse - hrmse),
                     hist_source=src, hist_mae_def=defn)
            mx = max(mx, d["dMAE"], d["dRMSE"])
            rec[f"{name}|{v}"] = d
    return dict(records=rec, max_abs_dev=mx, tolerance=float(tolerance),
                pass_=bool(mx < tolerance))

