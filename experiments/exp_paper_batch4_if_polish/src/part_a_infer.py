# -*- coding: utf-8 -*-
"""Part A：NA-100 纯推理深度补强（0 重新训练）。

A1 2×2 交互量联合配对块自助 95% CI + 3 种子方向
A2 断报时长 × 比例敏感性 + rel 滑窗响应灵敏度
A3 冻结旧权重免训练零样本插拔（Zero-Shot Frozen +Rel vs Retrained +Rel）
"""
import os
import json
import time

import numpy as np
import pandas as pd
import torch

import discover_b4 as D
import core
import models_b15 as M15
import propagation as P

PP = D.PP
ROOT = D.ROOT
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
DEV = core.DEV
V3 = ["TMP", "WSPD", "SLP"]
SEEDS = [42, 102, 202]

ABL = {"norel": (False, False), "locrel": (True, False),
       "synrel": (False, True), "dualrel": (True, True)}
PRETTY = {"norel": "STG-NoRel", "locrel": "STG-LocRel-Only", "synrel": "STG-SynRel-Only",
          "dualrel": "GeoSynSTG(DualRel)", "s2t": "S2Transformer-Prob",
          "s2t_rel": "S2Transformer+Rel", "gwnet": "GraphWaveNet-Prob",
          "gwnet_rel": "GWNet+Rel", "hdtts": "HD-TTS-Prob", "patchtst": "PatchTST-Prob"}


# ================================================================ 严格因果变时长断报
def batch_outage(hub, hs, stress=None, dur=12, rel_mode="w12"):
    """与 core.DataHub.batch 完全一致，但断报时长 dur / 可靠度窗口 rel_mode 可变，且严格因果 LOCF。"""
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
        # 断报开始前最后 1h（t-dur）的因果标准化观测，前向填充最近 dur 小时，绝不读未来
        x[:, idx, -dur:, :6] = oc[:, idx, -(dur + 1):-dur, :]
        x[:, idx, -dur:, 6:12] = 0.0
        m_mod = x[:, :, :, 6:12]
        if rel_mode == "w12":
            rel = m_mod[:, :, -12:, :].mean(dim=(2, 3))
        elif rel_mode == "w6":
            rel = m_mod[:, :, -6:, :].mean(dim=(2, 3))
        elif rel_mode == "exp3":
            k = torch.arange(12, device=DEV, dtype=torch.float32)
            w = torch.exp(-(11.0 - k) / 3.0)
            w = w / w.sum()
            rel = (m_mod[:, :, -12:, :].mean(dim=3) * w[None, None, :]).sum(dim=2)
        else:
            raise ValueError(rel_mode)
    y = hub.obs_n[:, fut, :].permute(1, 0, 2, 3)
    ym = hub.mask[:, fut, :].permute(1, 0, 2, 3)
    yp = hub.obs[:, fut, :].permute(1, 0, 2, 3)
    ea = hub.est[None].expand(B, -1, -1)
    return dict(x=x, y=y, ym=ym, yp=yp, ea=ea, rel=rel)


@torch.no_grad()
def infer_outage(hub, model, hs, stress=None, dur=12, rel_mode="w12", bs=128):
    """与 core.infer 完全一致的 BF16 autocast / construct_q / quantile_phys / CRPS，
    仅保留 3 个核心变量（TMP/WSPD/SLP）的逐快照逐站 (num, den) 与 rel。"""
    num = {v: [] for v in V3}
    den = {v: [] for v in V3}
    rels = []
    amp = torch.cuda.is_available()
    model.eval()
    for i in range(0, len(hs), bs):
        b = batch_outage(hub, hs[i:i + bs], stress, dur, rel_mode)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            raw = model(b["x"], b["ea"], hub, b["rel"])
        q = core.quantile_phys(core.construct_q(raw.float()), hub)
        qs = {"TMP": q[..., 0, :], "WSPD": q[..., 4, :], "SLP": q[..., 5, :]}
        yp = b["yp"]
        true = {"TMP": yp[..., 0], "WSPD": yp[..., 4], "SLP": yp[..., 5]}
        ymv = {"TMP": b["ym"][..., 0] > 0.5, "WSPD": b["ym"][..., 4] > 0.5,
               "SLP": b["ym"][..., 5] > 0.5}
        for v in V3:
            c = core.trap_crps(qs[v], true[v])
            m = ymv[v].float()
            num[v].append((c * m).sum(-1).float().cpu().numpy())
            den[v].append(m.sum(-1).float().cpu().numpy())
        rels.append(b["rel"].float().cpu().numpy())
    return dict(num={v: np.concatenate(num[v]) for v in V3},
                den={v: np.concatenate(den[v]) for v in V3},
                rel=np.concatenate(rels))


# ================================================================ 模型加载
def build_model(key, hub):
    if key in ABL:
        return M15.GeoSynSTGAbl(hub, use_loc_rel=ABL[key][0], use_syn_rel=ABL[key][1])
    if key == "s2t":
        return M15.S2TransformerProb(hub)
    if key == "s2t_rel":
        return PP.S2TransformerRel(hub)
    if key == "gwnet":
        return core.GraphWaveNet(hub)
    if key == "gwnet_rel":
        return PP.GraphWaveNetRel(hub)
    if key == "hdtts":
        return M15.HDTTSProb(hub)
    if key == "patchtst":
        return core.build("patchtst", hub)
    raise ValueError(key)


def ckpt_path(key, sd):
    if key in ("norel", "locrel", "synrel", "hdtts"):
        return os.path.join(D.BATCH15_CK, f"{key}_{sd}.pt")
    if key == "dualrel":
        return os.path.join(D.BATCH1_CK, f"syn_{sd}.pt")
    if key == "s2t":
        return os.path.join(D.BATCH15_CK, f"s2t_{sd}.pt")
    if key == "s2t_rel":
        return os.path.join(D.BATCH3_CK, f"s2t_rel_{sd}.pt")
    if key == "gwnet":
        return os.path.join(D.BATCH1_CK, f"gwnet_{sd}.pt")
    if key == "gwnet_rel":
        return os.path.join(D.BATCH3_CK, f"gwnet_rel_{sd}.pt")
    if key == "patchtst":
        return os.path.join(D.BATCH1_CK, f"patchtst_{sd}.pt")
    raise ValueError(key)


def load_model(key, sd, hub):
    model = build_model(key, hub).to(DEV)
    st = torch.load(ckpt_path(key, sd), map_location=DEV)
    model.load_state_dict(st, strict=True)
    model.eval()
    return model


def _ckpt_size(key, sd):
    p = ckpt_path(key, sd)
    return os.path.getsize(p), os.path.getmtime(p)


def ckpt_manifest():
    keys = ["norel", "locrel", "synrel", "dualrel", "s2t", "s2t_rel",
            "gwnet", "gwnet_rel", "hdtts", "patchtst"]
    rec = {}
    for k in keys:
        for sd in SEEDS:
            rec[f"{k}_{sd}.pt"] = dict(path=ckpt_path(k, sd),
                                       size=int(os.path.getsize(ckpt_path(k, sd))),
                                       mtime=float(os.path.getmtime(ckpt_path(k, sd))))
    return rec


# ================================================================ CRPS 聚合
def cell_crps(num, den, idx=None):
    if idx is None:
        return float(num.sum() / max(den.sum(), 1e-9))
    return float(num[:, idx].sum() / max(den[:, idx].sum(), 1e-9))


def snap_crps(num, den, idx=None):
    if idx is None:
        return num.sum(1) / np.maximum(den.sum(1), 1e-9)
    return num[:, idx].sum(1) / np.maximum(den[:, idx].sum(1), 1e-9)


def mean3_snap(vals):
    """[S] 三块等权平均，保留 S 配对时间轴。"""
    return np.mean(np.stack(vals, 0), 0)


_CLEAN = {}


def get_clean(hub, key, sd):
    """Clean 工况缓存（同模型同种子仅推理一次）。"""
    ck = (key, sd)
    if ck not in _CLEAN:
        m = load_model(key, sd, hub)
        _CLEAN[ck] = infer_outage(hub, m, hub.h_te)
        del m
        torch.cuda.empty_cache()
    return _CLEAN[ck]


# ================================================================ 联合配对块自助
def joint_block_bootstrap(D00, D10, D01, D11, blocks=(7, 14, 28), n_boot=2000, seed=42):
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
        b00, b10, b01, b11 = D00[idx].mean(1), D10[idx].mean(1), D01[idx].mean(1), D11[idx].mean(1)
        I = b11 - b10 - b01 + b00
        n_ge0 = int((I >= 0).sum())
        n_le0 = int((I <= 0).sum())
        p_one = (n_ge0 + 1) / (n_boot + 1)
        p_le0 = (n_le0 + 1) / (n_boot + 1)
        p_two = min(1.0, 2 * min((n_ge0 + 1) / (n_boot + 1), (n_le0 + 1) / (n_boot + 1)))
        denom = (b00 - b10) + (b00 - b01)
        sr_b = np.where(np.abs(denom) > 1e-4, (b00 - b11) / denom, np.nan)
        denom0 = (D00.mean() - D10.mean()) + (D00.mean() - D01.mean())
        sr = ((D00.mean() - D11.mean()) / denom0) if abs(denom0) > 1e-4 else np.nan
        out.append(dict(block=blk, n_boot=n_boot, I_mean=float(I_obs.mean()),
                        ci_lo=float(np.quantile(I, 0.025)), ci_hi=float(np.quantile(I, 0.975)),
                        n_ge0=n_ge0, p_one_neg=float(p_one), p_two_sided=float(p_two),
                        p_ge0=float(p_one), p_le0=float(p_le0),
                        synergy_ratio=float(sr) if np.isfinite(sr) else np.nan,
                        sr_ci_lo=float(np.nanquantile(sr_b, 0.025)) if np.isfinite(sr_b).any() else np.nan,
                        sr_ci_hi=float(np.nanquantile(sr_b, 0.975)) if np.isfinite(sr_b).any() else np.nan,
                        D00=float(D00.mean()), D10=float(D10.mean()),
                        D01=float(D01.mean()), D11=float(D11.mean())))
    return out


# ================================================================ A1 交互量
def run_a1(hub, seeds, log):
    t0 = time.time()
    stress, healthy = core.outage_indices(hub)
    buckets, _ = P.random_degree_buckets(hub, stress, healthy)
    blocks = P.regional_blocks_25(hub)
    rings = {nm: P.directed_hop_rings(hub, idx)[0] for nm, idx in blocks.items()}
    subsets_rand = {"Healthy-70": healthy, "Deg_ge4": buckets["Deg_ge4"],
                    "All-100": np.arange(hub.N)}
    subsets_reg = {k: None for k in ["Healthy_1Hop", "Healthy_2Hop",
                                     "Healthy_Remote_ge3Hop", "Healthy_All"]}

    dmap = {}
    for ab in ABL:
        for sd in seeds:
            model = load_model(ab, sd, hub)
            o_clean = infer_outage(hub, model, hub.h_te)
            o_rand = infer_outage(hub, model, hub.h_te, stress, 12, "w12")
            reg = {}
            for nm, oidx in blocks.items():
                o = infer_outage(hub, model, hub.h_te, oidx, 12, "w12")
                reg[nm] = o
            for v in V3:
                for sub, idx in subsets_rand.items():
                    dmap[(ab, sd, "Random30", sub, v)] = \
                        snap_crps(o_rand["num"][v], o_rand["den"][v], idx) - \
                        snap_crps(o_clean["num"][v], o_clean["den"][v], idx)
                for sub in subsets_reg:
                    vals = []
                    for nm in blocks:
                        idxr = rings[nm][sub]
                        vals.append(snap_crps(reg[nm]["num"][v], reg[nm]["den"][v], idxr) -
                                    snap_crps(o_clean["num"][v], o_clean["den"][v], idxr))
                    dmap[(ab, sd, "Regional25", sub, v)] = mean3_snap(vals)
            log(f"  [A1] {PRETTY[ab]}@{sd} 完成 ({time.time()-t0:.0f}s)")
            del model, o_clean, o_rand, reg
            torch.cuda.empty_cache()

    brow, srow = [], []
    cells = [("00", "norel"), ("10", "locrel"), ("01", "synrel"), ("11", "dualrel")]
    for scen, subsets in [("Random30", list(subsets_rand)),
                          ("Regional25", list(subsets_reg))]:
        for sub in subsets:
            for v in V3:
                Dm = {}
                I_seeds = {}
                for tag, ab in cells:
                    Dm[tag] = np.mean([dmap[(ab, sd, scen, sub, v)] for sd in seeds], 0)
                for sd in seeds:
                    d = {tag: dmap[(ab, sd, scen, sub, v)] for tag, ab in cells}
                    I_seeds[sd] = float((d["11"] - d["10"] - d["01"] + d["00"]).mean())
                seeds_neg = int(sum(1 for x in I_seeds.values() if x < 0))
                for r in joint_block_bootstrap(Dm["00"], Dm["10"], Dm["01"], Dm["11"]):
                    brow.append(dict(scenario=scen, subset=sub, variable=v, **r,
                                     seeds_neg_count=seeds_neg, seeds_total=len(seeds)))
                for sd in seeds:
                    d = {tag: dmap[(ab, sd, scen, sub, v)] for tag, ab in cells}
                    I = float((d["11"] - d["10"] - d["01"] + d["00"]).mean())
                    den = (d["00"].mean() - d["10"].mean()) + (d["00"].mean() - d["01"].mean())
                    sr = (d["00"].mean() - d["11"].mean()) / den if abs(den) > 1e-4 else np.nan
                    srow.append(dict(scenario=scen, subset=sub, variable=v, seed=sd,
                                     D00=float(d["00"].mean()), D10=float(d["10"].mean()),
                                     D01=float(d["01"].mean()), D11=float(d["11"].mean()),
                                     I_seed=I, synergy_ratio_seed=float(sr) if np.isfinite(sr) else np.nan))
    bdf = pd.DataFrame(brow)
    sdf = pd.DataFrame(srow)
    bdf.to_csv(os.path.join(RES, "interaction_bootstrap.csv"), index=False, encoding="utf-8-sig")
    sdf.to_csv(os.path.join(RES, "interaction_per_seed.csv"), index=False, encoding="utf-8-sig")
    log(f"[A1] 交互量统计完成 {time.time()-t0:.0f}s rows={len(bdf)}")
    return bdf, sdf


# ================================================================ A2 敏感性
def nested_ratios(hub):
    s30, h70 = core.outage_indices(hub)
    s10 = np.sort(np.random.default_rng(1).choice(s30, 10, replace=False))
    h90 = np.setdiff1d(np.arange(hub.N), s10)
    extra20 = np.random.default_rng(2).choice(h70, 20, replace=False)
    s50 = np.sort(np.concatenate([s30, extra20]))
    h50 = np.setdiff1d(np.arange(hub.N), s50)
    return {"0.10": (s10, h90), "0.30": (s30, h70), "0.50": (s50, h50)}


GRID1_MODELS = ["norel", "dualrel", "s2t", "s2t_rel", "gwnet", "gwnet_rel", "hdtts", "patchtst"]


def run_a2(hub, seeds, log):
    t0 = time.time()
    ratios = nested_ratios(hub)
    # ---------------- 网格1：随机断报 时长 × 比例
    acc = {}
    for mk in GRID1_MODELS:
        for sd in seeds:
            model = load_model(mk, sd, hub)
            o_clean = get_clean(hub, mk, sd)
            for rk, (sidx, hidx) in ratios.items():
                for dur in (3, 6, 12, 24):
                    o = infer_outage(hub, model, hub.h_te, sidx, dur, "w12")
                    for v in V3:
                        for sub, idx in [("All-100", np.arange(hub.N)), ("Outage", sidx),
                                         ("Healthy", hidx)]:
                            key = (PRETTY[mk], rk, dur, sub, v)
                            a = acc.setdefault(key, dict(cn=0.0, sn=0.0,
                                                         ro=0.0, rh=0.0, n=0))
                            a["cn"] += cell_crps(o_clean["num"][v], o_clean["den"][v], idx)
                            a["sn"] += cell_crps(o["num"][v], o["den"][v], idx)
                            a["ro"] += float(o["rel"][:, sidx].mean())
                            a["rh"] += float(o["rel"][:, hidx].mean())
                            a["n"] += 1
            log(f"  [A2-grid1] {PRETTY[mk]}@{sd} ({time.time()-t0:.0f}s)")
            del model, o_clean
            torch.cuda.empty_cache()
    rows = []
    for (name, rk, dur, sub, v), a in acc.items():
        n = a["n"]
        c = a["cn"] / n
        s = a["sn"] / n
        rows.append(dict(model=name, ratio=float(rk), duration_h=dur, variable=v, subset=sub,
                         CRPS_clean=c, CRPS_stress=s, dCRPS=s - c,
                         dCRPS_pct=(s - c) / max(c, 1e-9) * 100,
                         rel_outage_mean=a["ro"] / n, rel_healthy_mean=a["rh"] / n,
                         n_seeds=len(seeds)))
    g1 = pd.DataFrame(rows)
    g1.to_csv(os.path.join(RES, "outage_sensitivity_grid.csv"), index=False, encoding="utf-8-sig")
    log(f"[A2] 网格1 完成 rows={len(g1)} {time.time()-t0:.0f}s")

    # ---------------- 网格2：区域块状断报 Mean3 变时长
    blocks = P.regional_blocks_25(hub)
    rings = {nm: P.directed_hop_rings(hub, idx)[0] for nm, idx in blocks.items()}
    acc2 = {}
    for mk in GRID1_MODELS:
        for sd in seeds:
            model = load_model(mk, sd, hub)
            o_clean = get_clean(hub, mk, sd)
            for dur in (6, 12, 24):
                reg = {nm: infer_outage(hub, model, hub.h_te, oidx, dur, "w12")
                       for nm, oidx in blocks.items()}
                for v in V3:
                    for sub in ["Healthy_1Hop", "Healthy_Remote_ge3Hop", "Healthy_All"]:
                        vals = []
                        for nm in blocks:
                            idxr = rings[nm][sub]
                            vals.append(snap_crps(reg[nm]["num"][v], reg[nm]["den"][v], idxr))
                        s_snap = mean3_snap(vals)
                        cvals = [snap_crps(o_clean["num"][v], o_clean["den"][v],
                                           rings[nm][sub]) for nm in blocks]
                        c_snap = mean3_snap(cvals)
                        key = (PRETTY[mk], dur, sub, v)
                        a = acc2.setdefault(key, dict(c=0.0, s=0.0, n=0))
                        a["c"] += float(c_snap.mean())
                        a["s"] += float(s_snap.mean())
                        a["n"] += 1
            log(f"  [A2-grid2] {PRETTY[mk]}@{sd} ({time.time()-t0:.0f}s)")
            del model, o_clean, reg
            torch.cuda.empty_cache()
    rows2 = []
    for (name, dur, sub, v), a in acc2.items():
        c = a["c"] / a["n"]; s = a["s"] / a["n"]
        rows2.append(dict(model=name, duration_h=dur, variable=v, ring=sub,
                          CRPS_clean=c, CRPS_stress=s, dCRPS=s - c,
                          dCRPS_pct=(s - c) / max(c, 1e-9) * 100, n_seeds=len(seeds)))
    g2 = pd.DataFrame(rows2)
    g2.to_csv(os.path.join(RES, "outage_regional_dur.csv"), index=False, encoding="utf-8-sig")
    log(f"[A2] 网格2 完成 rows={len(g2)} {time.time()-t0:.0f}s")

    # ---------------- 网格3：rel 滑窗响应灵敏度
    stress, healthy = core.outage_indices(hub)
    acc3 = {}
    for mk in ["dualrel", "s2t_rel", "gwnet_rel"]:
        for sd in seeds:
            model = load_model(mk, sd, hub)
            o_clean = get_clean(hub, mk, sd)
            for rel_mode in ("w12", "w6", "exp3"):
                for dur in (3, 6, 12):
                    o = infer_outage(hub, model, hub.h_te, stress, dur, rel_mode)
                    for v in V3:
                        for sub, idx in [("All-100", np.arange(hub.N)),
                                         ("Healthy-70", healthy)]:
                            key = (PRETTY[mk], rel_mode, dur, sub, v)
                            a = acc3.setdefault(key, dict(c=0.0, s=0.0, ro=0.0, n=0))
                            a["c"] += cell_crps(o_clean["num"][v], o_clean["den"][v], idx)
                            a["s"] += cell_crps(o["num"][v], o["den"][v], idx)
                            a["ro"] += float(o["rel"][:, stress].mean())
                            a["n"] += 1
                # Clean 口径（与 rel_mode 无关，单独记录一次）
                for v in V3:
                    for sub, idx in [("All-100", np.arange(hub.N)), ("Healthy-70", healthy)]:
                        key = (PRETTY[mk], rel_mode, 0, sub, v)
                        a = acc3.setdefault(key, dict(c=0.0, s=0.0, ro=0.0, n=0))
                        a["c"] += cell_crps(o_clean["num"][v], o_clean["den"][v], idx)
                        a["s"] += cell_crps(o_clean["num"][v], o_clean["den"][v], idx)
                        a["ro"] += float(o_clean["rel"][:, stress].mean())
                        a["n"] += 1
            log(f"  [A2-grid3] {PRETTY[mk]}@{sd} ({time.time()-t0:.0f}s)")
            del model, o_clean
            torch.cuda.empty_cache()
    rows3 = []
    for (name, rel_mode, dur, sub, v), a in acc3.items():
        c = a["c"] / a["n"]; s = a["s"] / a["n"]
        rows3.append(dict(model=name, rel_mode=rel_mode, duration_h=dur, variable=v, subset=sub,
                          CRPS_clean=c, CRPS_stress=s, dCRPS=s - c,
                          dCRPS_pct=(s - c) / max(c, 1e-9) * 100,
                          rel_outage_mean=a["ro"] / a["n"], n_seeds=len(seeds)))
    g3 = pd.DataFrame(rows3)
    g3.to_csv(os.path.join(RES, "outage_rel_window_ablation.csv"), index=False, encoding="utf-8-sig")
    log(f"[A2] 网格3 完成 rows={len(g3)} 总耗时 {time.time()-t0:.0f}s")
    return g1, g2, g3


# ================================================================ A3 零样本插拔
def run_a3(hub, seeds, log):
    t0 = time.time()
    stress, healthy = core.outage_indices(hub)
    blocks = P.regional_blocks_25(hub)
    rings = {nm: P.directed_hop_rings(hub, idx)[0] for nm, idx in blocks.items()}
    specs = [("S2Transformer", "s2t", "s2t_rel", "s2t"),
             ("GraphWaveNet", "gwnet", "gwnet_rel", "gwnet"),
             ("GeoSynSTG", "norel", "dualrel", "norel")]
    rows = []

    def collect(name, variant, model, o_clean, o_rand, reg):
        for v in V3:
            for scen, sub, idx in [("Clean", "All-100", np.arange(hub.N)),
                                   ("Random30", "All-100", np.arange(hub.N)),
                                   ("Random30", "Outage-30", stress),
                                   ("Random30", "Healthy-70", healthy)]:
                c = cell_crps(o_clean["num"][v], o_clean["den"][v], idx)
                s = c if scen == "Clean" else cell_crps(o_rand["num"][v], o_rand["den"][v], idx)
                rows.append(dict(model=name, variant=variant, scenario=scen, subset=sub,
                                 variable=v, CRPS_clean=c, CRPS_stress=s, dCRPS=s - c,
                                 dCRPS_pct=(s - c) / max(c, 1e-9) * 100))
            for sub in ["Healthy_1Hop", "Healthy_Remote_ge3Hop", "Healthy_All"]:
                cvals, svals = [], []
                for nm in blocks:
                    idxr = rings[nm][sub]
                    cvals.append(snap_crps(o_clean["num"][v], o_clean["den"][v], idxr))
                    svals.append(snap_crps(reg[nm]["num"][v], reg[nm]["den"][v], idxr))
                c = float(mean3_snap(cvals).mean()); s = float(mean3_snap(svals).mean())
                rows.append(dict(model=name, variant=variant, scenario="Regional25",
                                 subset=sub, variable=v, CRPS_clean=c, CRPS_stress=s,
                                 dCRPS=s - c, dCRPS_pct=(s - c) / max(c, 1e-9) * 100))

    for name, orig_key, rel_key, frozen_base in specs:
        for sd in seeds:
            # Original（无 Rel）
            m = load_model(orig_key, sd, hub)
            oc = get_clean(hub, orig_key, sd)
            orr = infer_outage(hub, m, hub.h_te, stress, 12, "w12")
            reg = {nm: infer_outage(hub, m, hub.h_te, oidx, 12, "w12") for nm, oidx in blocks.items()}
            collect(name, "Original", m, oc, orr, reg)
            del m, oc, orr, reg
            torch.cuda.empty_cache()
            # Zero-Shot Frozen +Rel（严格加载无 Rel 权重）
            if name == "S2Transformer":
                mz = PP.S2TransformerRel(hub).to(DEV)
                mz.load_state_dict(torch.load(ckpt_path("s2t", sd), map_location=DEV), strict=True)
            elif name == "GraphWaveNet":
                mz = PP.GraphWaveNetRel(hub).to(DEV)
                mz.load_state_dict(torch.load(ckpt_path("gwnet", sd), map_location=DEV), strict=True)
            else:
                mz = M15.GeoSynSTGAbl(hub, True, True).to(DEV)
                mz.load_state_dict(torch.load(ckpt_path("norel", sd), map_location=DEV), strict=True)
            mz.eval()
            oc = infer_outage(hub, mz, hub.h_te)
            orr = infer_outage(hub, mz, hub.h_te, stress, 12, "w12")
            reg = {nm: infer_outage(hub, mz, hub.h_te, oidx, 12, "w12") for nm, oidx in blocks.items()}
            collect(name, "ZeroShot-Frozen", mz, oc, orr, reg)
            del mz, oc, orr, reg
            torch.cuda.empty_cache()
            # Retrained +Rel（批次1/3 等参重训）
            mr = load_model(rel_key, sd, hub)
            oc = get_clean(hub, rel_key, sd)
            orr = infer_outage(hub, mr, hub.h_te, stress, 12, "w12")
            reg = {nm: infer_outage(hub, mr, hub.h_te, oidx, 12, "w12") for nm, oidx in blocks.items()}
            collect(name, "Retrained+Rel", mr, oc, orr, reg)
            del mr, oc, orr, reg
            torch.cuda.empty_cache()
            log(f"  [A3] {name}@{sd} ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    # 相对 Original 的污染削减比例
    df["reduction_vs_orig_pct"] = np.nan
    for (name, scen, sub, v), g in df.groupby(["model", "scenario", "subset", "variable"]):
        base = g[g.variant == "Original"]["dCRPS"]
        if len(base) and abs(float(base.values[0])) > 1e-6:
            b = float(base.values[0])
            for i in g.index:
                if g.loc[i, "variant"] != "Original":
                    df.loc[i, "reduction_vs_orig_pct"] = (b - df.loc[i, "dCRPS"]) / b * 100
    df.to_csv(os.path.join(RES, "zeroshot_plugplay_compare.csv"), index=False, encoding="utf-8-sig")
    log(f"[A3] 零样本插拔完成 rows={len(df)} {time.time()-t0:.0f}s")
    return df


# ================================================================ 主入口
def run(seeds=None, log=print, quick=False):
    seeds = seeds or SEEDS
    t0 = time.time()
    hub = core.DataHub()
    before = ckpt_manifest()
    json.dump(before, open(os.path.join(RES, "old_ckpt_manifest.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    log(f"[A] DataHub ok N={hub.N} test={len(hub.h_te)}")

    bdf, sdf = run_a1(hub, seeds, log)
    g1, g2, g3 = run_a2(hub, seeds, log)
    zdf = run_a3(hub, seeds, log)

    after = ckpt_manifest()
    json.dump(after, open(os.path.join(RES, "old_ckpt_manifest_after.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    intact = all(before[k]["size"] == after[k]["size"] and before[k]["mtime"] == after[k]["mtime"]
                 for k in before)
    log(f"[A] 30 个旧权重零改动核验: {'PASS' if intact else 'FAIL'}")
    return dict(interaction=bdf, per_seed=sdf, grid1=g1, grid2=g2, grid3=g3,
                zeroshot=zdf, ckpt_intact=bool(intact), runtime_min=(time.time() - t0) / 60)
