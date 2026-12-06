# -*- coding: utf-8 -*-
"""Part A：NA-100 多掩码断报外溢 —— 冻结权重纯推理（0 重训 / 0 调参）。

* A0  原掩码复核（default_rng(0) 抽 30 站）
* A1  10 个新掩码（default_rng(1001..1010)）逐掩码 × 3 模型变体 × 3 训练种子
* 唯一更换项：断报站集合；沿用原 12h 人工断报与因果 LOCF 口径。
"""
import os
import json
import time

import numpy as np
import pandas as pd
import torch

import core
import models_b15 as M15

DEV = core.DEV
V3 = ["TMP", "WSPD", "SLP"]
SEEDS = [42, 102, 202]
VARIANTS = ["STG-NoRel", "Frozen +Rel", "Retrained DualRel"]
VKEY = {"STG-NoRel": "norel", "Frozen +Rel": "frozen", "Retrained DualRel": "dualrel"}

ANCHORS = {
    "STG-NoRel": dict(clean=1.24309, stress=1.42105, d=0.17796),
    "Frozen +Rel": dict(clean=1.24308, stress=1.25825, d=0.01517),
    "Retrained DualRel": dict(clean=1.24388, stress=1.26251, d=0.01863),
}
REDUCTION_EPS = 1e-3          # D(NoRel) 必须为正且远离数值零点


# ---------------------------------------------------------------- 严格因果断报
def batch_outage(hub, hs, stress=None, dur=12, rel_mode="w12"):
    """与旧 part_a_infer.batch_outage 逐行等价（已核验锚点）。"""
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


# ---------------------------------------------------------------- 模型
def build_variant(name, hub):
    if name == "STG-NoRel":
        return M15.GeoSynSTGAbl(hub, use_loc_rel=False, use_syn_rel=False)
    if name in ("Frozen +Rel", "Retrained DualRel"):
        return M15.GeoSynSTGAbl(hub, use_loc_rel=True, use_syn_rel=True)
    raise ValueError(name)


def ckpt_path(name, seed, assets):
    if name in ("STG-NoRel", "Frozen +Rel"):
        return os.path.join(assets["batch15"], "checkpoints", f"norel_{seed}.pt")
    return os.path.join(assets["batch1"], "checkpoints", f"syn_{seed}.pt")


def load_variant(name, seed, hub, assets):
    model = build_variant(name, hub).to(DEV)
    st = torch.load(ckpt_path(name, seed, assets), map_location=DEV)
    model.load_state_dict(st, strict=True)
    model.eval()
    return model


def param_count(name, hub):
    m = build_variant(name, hub)
    n = int(sum(p.numel() for p in m.parameters()))
    del m
    return n


# ---------------------------------------------------------------- 掩码
def build_masks(hub):
    rng0 = np.random.default_rng(0)
    orig = np.sort(rng0.choice(hub.N, 30, replace=False))
    masks = [dict(mask_id="orig", rng_seed=0, outage_ids=orig.tolist())]
    for k in range(1, 11):
        s = 1000 + k
        ids = np.sort(np.random.default_rng(s).choice(hub.N, 30, replace=False))
        masks.append(dict(mask_id=f"m{s}", rng_seed=s, outage_ids=ids.tolist()))
    for mm in masks:
        ids = np.asarray(mm["outage_ids"], int)
        mm["healthy_ids"] = np.setdiff1d(np.arange(hub.N), ids).tolist()
        mm["outage_hash"] = _hash_ids(ids)
        mm["healthy_hash"] = _hash_ids(np.asarray(mm["healthy_ids"], int))
    assert len({tuple(mm["outage_ids"]) for mm in masks}) == len(masks), "掩码重复"
    for mm in masks:
        assert len(mm["outage_ids"]) == 30 and len(mm["healthy_ids"]) == 70
        assert not set(mm["outage_ids"]) & set(mm["healthy_ids"])
    return masks


def _hash_ids(ids):
    import hashlib
    return hashlib.sha256(np.asarray(ids, np.int64).tobytes()).hexdigest()


def cell_crps(num, den, idx):
    return float(num[:, idx].sum() / max(float(den[:, idx].sum()), 1e-9))


def run_cache_path(cache_dir, kind, mask_id, vkey, seed, quick):
    tag = "q_" if quick else ""
    if kind == "clean":
        return os.path.join(cache_dir, f"a_clean_{tag}{vkey}_{seed}.npz")
    return os.path.join(cache_dir, f"a_stress_{tag}{mask_id}_{vkey}_{seed}.npz")


def get_run(hub, assets, name, seed, mask_id, masks, cache_dir, quick, log):
    """读取/执行单次推理并落盘逐起报逐站分子分母。"""
    vkey = VKEY[name]
    if mask_id == "clean":
        p = run_cache_path(cache_dir, "clean", "", vkey, seed, quick)
    else:
        p = run_cache_path(cache_dir, "stress", mask_id, vkey, seed, quick)
    if os.path.exists(p):
        z = np.load(p)
        return dict(num={v: z[f"num_{v}"] for v in V3},
                    den={v: z[f"den_{v}"] for v in V3}, rel=z["rel"])
    model = load_variant(name, seed, hub, assets)
    hs = hub.h_te[:12] if quick else hub.h_te
    stress = None
    if mask_id != "clean":
        mm = next(m for m in masks if m["mask_id"] == mask_id)
        stress = mm["outage_ids"]
    out = infer_outage(hub, model, hs, stress)
    np.savez_compressed(p, **{f"num_{v}": out["num"][v] for v in V3},
                        **{f"den_{v}": out["den"][v] for v in V3}, rel=out["rel"])
    del model
    torch.cuda.empty_cache()
    log(f"    infer {name}@{seed} mask={mask_id} -> {os.path.basename(p)}")
    return out


# ---------------------------------------------------------------- 主流程
def run(hub, assets, cache_dir, res_dir, quick=False, log=print):
    t0 = time.time()
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    seeds = SEEDS[:1] if quick else SEEDS
    masks = build_masks(hub)
    if quick:
        masks = masks[:2]
    log(f"[A] masks={len(masks)} seeds={seeds} snapshots={'12' if quick else len(hub.h_te)}")

    pcount = {name: param_count(name, hub) for name in VARIANTS}
    assert pcount["STG-NoRel"] == pcount["Frozen +Rel"], pcount
    log(f"[A] params {pcount}")
    json.dump(dict(params=pcount), open(os.path.join(res_dir, "a_param_count.json"), "w",
                                        encoding="utf-8"), indent=2)

    manifest = dict(
        seeds=seeds, models={n: VKEY[n] for n in VARIANTS},
        checkpoints={n: {str(s): ckpt_path(n, s, assets) for s in SEEDS} for n in VARIANTS},
        masks=[{k: mm[k] for k in ("mask_id", "rng_seed", "outage_hash", "healthy_hash")} |
               dict(n_outage=len(mm["outage_ids"]), n_healthy=len(mm["healthy_ids"])) for mm in masks],
        outage_ids={mm["mask_id"]: mm["outage_ids"] for mm in masks},
        healthy_ids={mm["mask_id"]: mm["healthy_ids"] for mm in masks},
        protocol=dict(history="48h", horizon="24h", outage_duration_h=12,
                      rel_window="w12", variable_primary="TMP"))
    json.dump(manifest, open(os.path.join(res_dir, "mask_manifest.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    # Clean 每模型每训练种子只做一次
    clean = {}
    for name in VARIANTS:
        for s in seeds:
            clean[(name, s)] = get_run(hub, assets, name, s, "clean", masks, cache_dir, quick, log)

    rows = []
    a0 = None
    for mi, mm in enumerate(masks):
        mid = mm["mask_id"]
        healthy = np.asarray(mm["healthy_ids"], int)
        outage = np.asarray(mm["outage_ids"], int)
        allid = np.arange(hub.N)
        for name in VARIANTS:
            for s in seeds:
                run_s = get_run(hub, assets, name, s, mid, masks, cache_dir, quick, log)
                run_c = clean[(name, s)]
                for v in V3:
                    for subset, idx in [("All-100", allid), ("Outage-30", outage),
                                        ("Healthy-70", healthy)]:
                        c = cell_crps(run_c["num"][v], run_c["den"][v], idx)
                        st = cell_crps(run_s["num"][v], run_s["den"][v], idx)
                        nc = float(run_c["den"][v][:, idx].sum())
                        ns = float(run_s["den"][v][:, idx].sum())
                        rows.append(dict(
                            model=name, model_key=VKEY[name], mask_id=mid,
                            rng_seed=int(mm["rng_seed"]), seed=int(s), variable=v, subset=subset,
                            CRPS_clean=c, CRPS_stress=st, dCRPS=st - c,
                            dCRPS_pct=(st - c) / max(c, 1e-9) * 100.0,
                            n_labels_clean=nc, n_labels_stress=ns,
                            label_consistent=bool(abs(nc - ns) < 1e-9)))
        # A0 是 A1 的正式锚点：原掩码一旦完成立即复核，再进入新掩码
        if mid == "orig":
            a0 = check_a0(pd.DataFrame(rows), seeds)
            if quick:
                a0["status"] = "QUICK_SKIPPED"
                a0["note"] = ("quick 模式仅 12 快照/1 种子，不参与历史锚点判定；"
                              "正式运行会以 727 快照 × 3 种子复核。")
            json.dump(a0, open(os.path.join(res_dir, "outage_a0_check.json"), "w",
                               encoding="utf-8"), ensure_ascii=False, indent=2)
            log(f"[A] A0 复核: {a0['status']}  max|Δ|={a0['max_abs_delta']:.6f}")
    df = pd.DataFrame(rows)
    out_csv = os.path.join(res_dir, "outage_per_mask_seed.csv")
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    log(f"[A] per-mask-seed rows={len(df)} -> {out_csv}")

    # ---- 跨掩码汇总 ----
    summ = summarize(df, seeds, quick)
    out_sum = os.path.join(res_dir, "outage_summary.csv")
    summ.to_csv(out_sum, index=False, encoding="utf-8-sig")
    log(f"[A] summary rows={len(summ)} -> {out_sum}")
    log(f"[A] done {time.time()-t0:.1f}s")
    return df, summ, dict(manifest=manifest, a0=a0)


def check_a0(df, seeds):
    """原掩码 Healthy-70 TMP 三模型三种子均值对照历史锚点。"""
    sub = df[(df.mask_id == "orig") & (df.subset == "Healthy-70") & (df.variable == "TMP")]
    rec = {"anchors": ANCHORS, "observed": {}, "delta": {}, "max_abs_delta": 0.0}
    for name in VARIANTS:
        g = sub[sub.model == name]
        if len(g) == 0:
            rec["observed"][name] = None
            continue
        obs = dict(clean=float(g.CRPS_clean.mean()), stress=float(g.CRPS_stress.mean()),
                   d=float(g.dCRPS.mean()))
        rec["observed"][name] = obs
        rec["delta"][name] = {k: obs[k] - ANCHORS[name][k] for k in ("clean", "stress", "d")}
        rec["max_abs_delta"] = max(rec["max_abs_delta"],
                                   max(abs(v) for v in rec["delta"][name].values()))
    # 历史锚点精度到 1e-5，叠加 BF16/硬件差异，容差 5e-3
    ok = rec["max_abs_delta"] <= 5e-3 and len(rec["observed"]) == 3
    rec["tolerance"] = 5e-3
    rec["status"] = "PASS" if ok else "FAIL"
    rec["note"] = ("旧锚点为 3 种子均值、打印精度 1e-5；本机 BF16 autocast 与硬件差异容忍 5e-3。"
                   if ok else "超出容差，需回查站序/权重身份/h_te/推理精度。")
    return rec


def summarize(df, seeds, quick):
    """先掩码内对种子取均值，再跨掩码统计中位数/四分位/全范围/改善组数/最差组。"""
    d = df[(df.subset == "Healthy-70") & (df.variable == "TMP")].copy()
    new_ids = [m for m in d.mask_id.unique() if m != "orig"]
    recs = []
    for var in V3:
        dv = df[(df.subset == "Healthy-70") & (df.variable == var)].copy()
        piv_D = dv.groupby(["mask_id", "model", "seed"]).dCRPS.mean().reset_index()
        piv_D = piv_D.groupby(["mask_id", "model"]).dCRPS.mean().reset_index()
        piv_S = dv.groupby(["mask_id", "model", "seed"]).CRPS_stress.mean().reset_index()
        piv_S = piv_S.groupby(["mask_id", "model"]).CRPS_stress.mean().reset_index()
        piv_C = dv.groupby(["mask_id", "model", "seed"]).CRPS_clean.mean().reset_index()
        piv_C = piv_C.groupby(["mask_id", "model"]).CRPS_clean.mean().reset_index()
        Dm = {(r.mask_id, r.model): float(r.dCRPS) for r in piv_D.itertuples()}
        Sm = {(r.mask_id, r.model): float(r.CRPS_stress) for r in piv_S.itertuples()}
        Cm = {(r.mask_id, r.model): float(r.CRPS_clean) for r in piv_C.itertuples()}
        for name in VARIANTS:
            dvals, svals, avals, rpcts = [], [], [], []
            worst_mid, worst_imp = None, np.inf
            worst_red_mid, worst_red = None, np.inf
            n_improved, n_red_valid = 0, 0
            for mid in new_ids:
                if (mid, name) not in Dm or (mid, "STG-NoRel") not in Dm:
                    continue
                Dm_model = Dm[(mid, name)]
                Dm_norel = Dm[(mid, "STG-NoRel")]
                imp = Dm_norel - Dm_model
                abs_imp = Sm[(mid, "STG-NoRel")] - Sm[(mid, name)]
                dvals.append(Dm_model)
                svals.append(Sm[(mid, name)])
                avals.append(abs_imp)
                if imp > 0:
                    n_improved += 1
                if imp < worst_imp:
                    worst_imp, worst_mid = imp, mid
                if Dm_norel > REDUCTION_EPS:
                    n_red_valid += 1
                    r = 100.0 * imp / Dm_norel
                    rpcts.append(r)
                    if r < worst_red:
                        worst_red, worst_red_mid = r, mid
                else:
                    rpcts.append(np.nan)
            if not dvals:
                continue
            dvals = np.asarray(dvals); avals = np.asarray(avals)
            rp = np.asarray(rpcts, float)
            rec = dict(
                model=name, variable=var, n_masks=len(dvals),
                median_D=float(np.median(dvals)), q1_D=float(np.percentile(dvals, 25)),
                q3_D=float(np.percentile(dvals, 75)), min_D=float(dvals.min()),
                max_D=float(dvals.max()), worst_mask=worst_mid,
                median_crps_stress=float(np.median(svals)),
                median_abs_stress_improvement=float(np.median(avals)),
                n_improved=int(n_improved),
                median_reduction_pct=float(np.nanmedian(rp)) if np.isfinite(rp).any() else np.nan,
                worst_reduction_pct=float(worst_red) if worst_red_mid is not None else np.nan,
                worst_reduction_mask=worst_red_mid,
                n_reduction_valid=int(n_red_valid),
                reduction_eps=REDUCTION_EPS,
                orig_mask_D=float(Dm[("orig", name)]),
                orig_mask_CRPS_stress=float(Sm[("orig", name)]),
                orig_mask_CRPS_clean=float(Cm[("orig", name)]),
                orig_mask_reduction_pct=(float(100.0 * (Dm[("orig", "STG-NoRel")] - Dm[("orig", name)])
                                                / Dm[("orig", "STG-NoRel")])
                                          if Dm[("orig", "STG-NoRel")] > REDUCTION_EPS else np.nan),
                no_rel_median_D=float(np.median([Dm[(m, "STG-NoRel")] for m in new_ids
                                                 if (m, "STG-NoRel") in Dm])),
            )
            recs.append(rec)
    return pd.DataFrame(recs)
