# -*- coding: utf-8 -*-
"""批次5 强制单元测试 T1–T10（T1–T8 前置，T9–T10 跑后由 --post 复核）。

全部 PASS 后方可启动全量。严禁写入任何旧目录。
"""
import hashlib
import json
import os
import sys
import traceback

import numpy as np
import pandas as pd
import torch

import discover_b5 as D
import engine_b5 as E
import modules_b5 as M5MOD
import core
from discover_b5 import P, PP, M15

RES = D.RES
DEV = D.DEV
SEEDS = D.SEEDS
V3 = D.V3
RESULTS = []

B1_CK = D.BATCH1_CK
B15_CK = D.BATCH15_CK
B3_CK = D.BATCH3_CK
B4_MAIN = D.BATCH4_MAIN
B4_AUG = D.BATCH4_AUG


def _ok(name, cond, detail=""):
    RESULTS.append((name, bool(cond), detail))
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)
    return bool(cond)


def manifest_paths():
    paths = []
    for k in ("syn", "gwnet", "patchtst"):
        for sd in SEEDS:
            paths.append(os.path.join(B1_CK, f"{k}_{sd}.pt"))
    for k in ("norel", "locrel", "synrel", "s2t", "hdtts"):
        for sd in SEEDS:
            paths.append(os.path.join(B15_CK, f"{k}_{sd}.pt"))
    for k in ("s2t_rel", "gwnet_rel"):
        for sd in SEEDS:
            paths.append(os.path.join(B3_CK, f"{k}_{sd}.pt"))
    for sd in SEEDS:
        paths.append(os.path.join(B4_AUG, f"norel_aug_{sd}.pt"))
    for k in ("stg_norel", "stg_locrel", "stg_synrel", "stg_dualrel", "s2t", "s2t_rel",
              "gwnet", "gwnet_rel", "hdtts", "patchtst"):
        for sd in SEEDS:
            paths.append(os.path.join(B4_MAIN, f"{k}_{sd}.pt"))
    return paths


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest():
    return {os.path.relpath(p, D.WORKSPACE): sha256(p) for p in manifest_paths()}


# ---------------------------------------------------------------- T1
def t1_isolation():
    ok1 = bool(sys.dont_write_bytecode)
    paths = manifest_paths()
    ok2 = len(paths) == 63 and all(os.path.isfile(p) for p in paths)
    man = build_manifest()
    json.dump(man, open(os.path.join(RES, "asset_manifest_before.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
    ok3 = len(man) == 63
    return _ok("T1 字节码隔离 + 63 权重 SHA-256 基线", ok1 and ok2 and ok3,
               f"dont_write_bytecode={ok1} files={len(paths)} manifest={len(man)}")


# ---------------------------------------------------------------- T2
def _read_anchor():
    a4 = pd.read_csv(os.path.join(D.BATCH4_DIR, "results", "outage_aug_and_hardmask.csv"))
    z = pd.read_csv(os.path.join(D.BATCH4_DIR, "results", "zeroshot_plugplay_compare.csv"))
    b3c = pd.read_csv(os.path.join(D.BATCH3_DIR, "results", "plugplay_clean.csv"))
    b3r = pd.read_csv(os.path.join(D.BATCH3_DIR, "results", "plugplay_random30.csv"))

    def g(df, cond, col="CRPS_clean", mean=True):
        d = df
        for k, v in cond.items():
            d = d[d[k] == v]
        return float(d[col].mean()) if mean else d

    anc = {}
    anc["norel_clean"] = g(a4, dict(model="STG-NoRel (orig)", scenario="Clean",
                                    subset="All-100", variable="TMP"))
    anc["norel_rand"] = g(a4, dict(model="STG-NoRel (orig)", scenario="Random30",
                                   duration_h=12, subset="Healthy-70", variable="TMP"),
                          "CRPS_stress")
    anc["frozen_clean"] = g(z, dict(model="GeoSynSTG", variant="ZeroShot-Frozen",
                                    scenario="Clean", subset="All-100", variable="TMP"))
    anc["frozen_rand"] = g(z, dict(model="GeoSynSTG", variant="ZeroShot-Frozen",
                                   scenario="Random30", subset="Healthy-70", variable="TMP"),
                           "CRPS_stress")
    anc["s2t_clean"] = g(b3c, dict(model="S2Transformer-Prob", variable="TMP"), "CRPS_mean")
    anc["s2t_rand"] = g(b3r, dict(model="S2Transformer-Prob", subset="Healthy-70",
                                  variable="TMP"), "CRPS_stress")
    anc["gwnet_clean"] = g(b3c, dict(model="GraphWaveNet-Prob", variable="TMP"), "CRPS_mean")
    anc["gwnet_rand"] = g(b3r, dict(model="GraphWaveNet-Prob", subset="Healthy-70",
                                    variable="TMP"), "CRPS_stress")
    return anc


def t2_history(seeds):
    hub = core.DataHub()
    hs = hub.h_te
    stress, healthy = core.outage_indices(hub)
    anc = _read_anchor()
    mine = {}
    for kind in ("stg", "s2t", "gwnet"):
        mn = 0.0
        mr = 0.0
        mf_c = 0.0
        mf_r = 0.0
        for sd in seeds:
            m = E.load_backbone(kind, sd, hub, rel=False)
            oc = E.infer_nd(hub, m, hs, bs=256)
            orr = E.infer_nd(hub, m, hs, stress=stress, rel_mode="w12", mask_tail=12, bs=256)
            mn += E.cell_crps(oc["num"]["TMP"], oc["den"]["TMP"]) / len(seeds)
            mr += E.cell_crps(orr["num"]["TMP"], orr["den"]["TMP"], healthy) / len(seeds)
            del m
            if kind == "stg":
                mf = E.load_backbone(kind, sd, hub, rel=True)
                ocf = E.infer_nd(hub, mf, hs, bs=256)
                orf = E.infer_nd(hub, mf, hs, stress=stress, rel_mode="w12",
                                 mask_tail=12, bs=256)
                mf_c += E.cell_crps(ocf["num"]["TMP"], ocf["den"]["TMP"]) / len(seeds)
                mf_r += E.cell_crps(orf["num"]["TMP"], orf["den"]["TMP"], healthy) / len(seeds)
                del mf
        mine[kind] = dict(clean=mn, rand=mr)
        if kind == "stg":
            mine["frozen"] = dict(clean=mf_c, rand=mf_r)
    tol = 5e-3 if len(seeds) >= 3 else 6e-2
    worst = 0.0
    for kind, kc, kr in [("stg", "norel_clean", "norel_rand"),
                         ("s2t", "s2t_clean", "s2t_rand"),
                         ("gwnet", "gwnet_clean", "gwnet_rand")]:
        worst = max(worst, abs(mine[kind]["clean"] - anc[kc]),
                    abs(mine[kind]["rand"] - anc[kr]))
    worst = max(worst, abs(mine["frozen"]["clean"] - anc["frozen_clean"]),
                abs(mine["frozen"]["rand"] - anc["frozen_rand"]))
    return _ok("T2 历史锚点对齐（NA-100 Clean/Random30 TMP）", worst < tol,
               f"max|Δ|={worst:.2e} tol={tol:.0e} seeds={seeds}")


# ---------------------------------------------------------------- T3
def t3_idw_causal():
    hub = core.DataHub()
    hs = hub.h_te[:8]
    stress, healthy = core.outage_indices(hub)
    obs_c = hub.obs_causal_n.detach().cpu().numpy()
    obs2 = obs_c.copy()
    for h in hs:
        obs2[stress, h - 11:h + 1, :] = 1e6
        obs2[stress, h + 1:min(hub.T, h + 25), :] = 1e6
    worst = 0.0
    for kind in ("local", "global"):
        a = E.make_idw(hub, hs, stress, healthy, kind)
        b = E.make_idw(hub, hs, stress, healthy, kind, obs_c=obs2)
        worst = max(worst, float(np.abs(a - b).max()))
    # Healthy-70 输入与目标掩码零污染
    imp = dict(Loc=E.make_idw(hub, hs, stress, healthy, "local"),
               Glo=E.make_idw(hub, hs, stress, healthy, "global"))
    variants = {}
    base = E.batch_b5(hub, hs, stress, "w12", 12)
    variants["LOCF"] = base
    variants["ClimMean"] = E.batch_b5(hub, hs, stress, "w12", 12,
                                      imput=np.zeros((len(hs), len(stress), 12, 6), np.float32))
    variants["IDW-L8"] = E.batch_b5(hub, hs, stress, "w12", 12, imput=imp["Loc"])
    variants["IDW-G8"] = E.batch_b5(hub, hs, stress, "w12", 12, imput=imp["Glo"])
    variants["IDW-G8-m1"] = E.batch_b5(hub, hs, stress, "w12", 12, imput=imp["Glo"],
                                       mask_valid=True)
    worst_h = 0.0
    for nm, b in variants.items():
        worst_h = max(worst_h, float((b["x"][:, healthy] - base["x"][:, healthy]).abs().max()),
                      float((b["ym"][:, healthy] - base["ym"][:, healthy]).abs().max()))
    return _ok("T3 IDW 严格因果 + Healthy-70 零污染", worst == 0.0 and worst_h == 0.0,
               f"obs+1e6→IDW max|Δ|={worst:.1e} Healthy max|Δ|={worst_h:.1e}")


# ---------------------------------------------------------------- T4
def t4_frozen_property1():
    hub = core.DataHub()
    hs = hub.h_te[:4]
    stress, healthy = core.outage_indices(hub)
    pcounts = []
    for lr, sr in [(False, False), (True, False), (False, True), (True, True)]:
        pcounts.append(sum(x.numel() for x in M15.GeoSynSTGAbl(hub, lr, sr).parameters()))
    okp = all(p == 550204 for p in pcounts)
    norel = E.load_backbone("stg", SEEDS[0], hub, rel=False)
    dual = E.load_backbone("stg", SEEDS[0], hub, rel=True)
    A0 = E.sup_attn_series(hub, norel, hs, stress, mask_tail=12, use_rel=False)
    A1 = E.sup_attn_series(hub, dual, hs, stress, mask_tail=12, use_rel=True)
    mk = hub.mask.detach().cpu().numpy() > 0.5
    rel = np.zeros((len(hs), hub.N), np.float32)
    for bi, h in enumerate(hs):
        rel[bi] = mk[:, h - 11:h + 1, :].mean(axis=(1, 2))
        rel[bi, stress] = 0.0
    S, H, M, N = A0.shape
    PBm = A1[:, :, :, stress].sum(-1).mean(1)
    th = np.zeros((S, H, M), np.float32)
    for s in range(S):
        rr = rel[s] + 0.05
        for hh in range(H):
            w = A0[s, hh] * rr[None, :]
            a1 = w / w.sum(-1, keepdims=True)
            th[s, hh] = a1[:, stress].sum(-1)
    PBth = th.mean(1)
    diff = float(np.abs(PBm - PBth).max())
    del norel, dual
    return _ok("T4 冻结 2×2 参数量 + Property 1 机器精度", okp and diff < 1e-4,
               f"params={pcounts} theory_vs_measured max|Δ|={diff:.2e}")


# ---------------------------------------------------------------- T5
def t5_eps_boundaries():
    hub = core.DataHub()
    hs = hub.h_te[:2]
    stress, healthy = core.outage_indices(hub)
    b = E.batch_b5(hub, hs, stress, "w12", 12)

    def fwd(m):
        with torch.no_grad():
            return m(b["x"].float(), b["ea"], hub, b["rel"].float()).float()

    froz = E.load_backbone("stg", SEEDS[0], hub, rel=True)
    norel = E.load_backbone("stg", SEEDS[0], hub, rel=False)
    e05 = E.load_backbone("stg", SEEDS[0], hub, eps=0.05)
    einf = E.load_backbone("stg", SEEDS[0], hub, eps=float("inf"))
    d1 = float((fwd(e05) - fwd(froz)).abs().max())
    d2 = float((fwd(einf) - fwd(norel)).abs().max())
    del froz, norel, e05, einf
    torch.cuda.empty_cache()
    # OutageAug strict 加载
    try:
        ma = M15.GeoSynSTGAbl(hub, False, False).to(DEV)
        ma.load_state_dict(torch.load(os.path.join(B4_AUG, f"norel_aug_{SEEDS[0]}.pt"),
                                      map_location=DEV), strict=True)
        pa = sum(x.numel() for x in ma.parameters())
        okload = pa == 550204
        del ma
        torch.cuda.empty_cache()
    except Exception as e:  # noqa: BLE001
        okload = False
        pa = -1
    return _ok("T5 eps 边界恒等（fp32）+ OutageAug 严格加载",
               d1 < 1e-6 and d2 < 1e-6 and okload,
               f"eps0.05-frozen={d1:.2e} epsinf-norel={d2:.2e} aug_params={pa}")


# ---------------------------------------------------------------- T6
def t6_recovery_geometry():
    hub = core.DataHub()
    hs = hub.h_te[:4]
    stress, healthy = core.outage_indices(hub)
    # 恢复期 r=3 掩码几何
    b = E.batch_b5(hub, hs, stress, "w12", mask_tail=12, offset=3)
    b0 = E.batch_b5(hub, hs, stress, "w12", mask_tail=0)
    hist = torch.as_tensor(np.asarray(hs)[:, None] + np.arange(-47, 1)[None, :], device=DEV)
    oc = hub.obs_causal_n[:, hist, :].permute(1, 0, 2, 3)  # [B,N,48,6]
    ref = oc[:, stress, -16, :]  # -(12+3+1)
    dgeom = float((b["x"][:, stress, -15:-3, :6] - ref[:, :, None, :]).abs().max())
    drecent = float((b["x"][:, stress, -3:, :6] - b0["x"][:, stress, -3:, :6]).abs().max())
    dmask = float(b["x"][:, stress, -15:-3, 6:12].abs().max())
    # 无原生缺测站 rel 单调性（r=3）
    mk = hub.mask.detach().cpu().numpy() > 0.5
    cand = [j for j in healthy if mk[j, :, :].all()]
    j = cand[0] if cand else healthy[0]
    stress2 = np.array([j])
    r_w12 = E.batch_b5(hub, hs, stress2, "w12", mask_tail=12, offset=3)["rel"][:, j].mean()
    r_w6 = E.batch_b5(hub, hs, stress2, "w6", mask_tail=12, offset=3)["rel"][:, j].mean()
    r_e3 = E.batch_b5(hub, hs, stress2, "exp3", mask_tail=12, offset=3)["rel"][:, j].mean()
    okrel = abs(float(r_w12) - 0.25) < 1e-3 and abs(float(r_w6) - 0.50) < 1e-3 and \
        float(r_e3) > float(r_w6) > float(r_w12)
    # Clean 三种 rel_mode 各自窗口（用原生有缺测站验证 w12 != w6）
    miss = [j2 for j2 in healthy if (~mk[j2, :, :]).any()]
    okwin = True
    if miss:
        j2 = miss[0]
        c12 = E.batch_b5(hub, hs, None, "w12")["rel"][:, j2]
        c6 = E.batch_b5(hub, hs, None, "w6")["rel"][:, j2]
        okwin = bool((c12 != c6).any() or np.allclose(c12, 1.0))
    return _ok("T6 恢复期掩码几何 + rel 单调性", dgeom == 0.0 and drecent == 0.0 and
               dmask == 0.0 and okrel and okwin,
               f"geom={dgeom:.1e} recent={drecent:.1e} mask={dmask:.1e} "
               f"rel w12={float(r_w12):.3f} w6={float(r_w6):.3f} exp3={float(r_e3):.3f}")


# ---------------------------------------------------------------- T7
def t7_aqi_fix():
    E.ensure_aqi_loader()
    ah = D.AD.build(log=lambda *a, **k: None)
    m = D.AM.build_aqi("stg_norel", ah).to(DEV)
    m.load_state_dict(torch.load(os.path.join(B4_MAIN, f"stg_norel_{SEEDS[0]}.pt"),
                                 map_location=DEV), strict=True)
    m.eval()
    o = E.infer_aqi_nd(ah, m, ah.h_te[:16])
    num, den = o["num"], o["den"]
    total = float(num.sum() / max(den.sum(), 1e-9))
    snap = num.sum(1) / np.maximum(den.sum(1), 1e-9)
    wgt = float((snap * den.sum(1)).sum() / max(den.sum(1).sum(), 1e-9))
    # 旧版 24× Bug：先按 cell 归一化再除 den 之和
    cell = num / np.maximum(den, 1e-9)
    old_snap = cell.sum(1) / np.maximum(den.sum(1), 1e-9)
    ratio = float(old_snap.mean() / max(total, 1e-9))
    del m
    torch.cuda.empty_cache()
    return _ok("T7 AQI 修复版 snap 精确恒等（消灭 24× Bug）",
               abs(total - wgt) < 1e-6 and ratio < 0.2,
               f"total={total:.6f} weighted={wgt:.6f} |Δ|={abs(total-wgt):.1e} "
               f"old/fixed={ratio:.3f}")


# ---------------------------------------------------------------- T8
def t8_smoke():
    hub = core.DataHub()
    r = M5MOD.smoke(hub)
    E.ensure_aqi_loader()
    ah = D.AD.build(log=lambda *a, **k: None)
    m = D.AM.build_aqi("stg_norel", ah).to(DEV)
    m.load_state_dict(torch.load(os.path.join(B4_MAIN, f"stg_norel_{SEEDS[0]}.pt"),
                                 map_location=DEV), strict=True)
    o = E.infer_aqi_nd(ah, m, ah.h_te[:8])
    del m
    torch.cuda.empty_cache()
    ok = all(np.isfinite(float(v)) if isinstance(v, (int, float)) else True
             for v in r.values()) and o["num"].shape[0] == 8
    return _ok("T8 全模块 --quick 冒烟", ok, f"smoke={list(r.keys())} aqi_num={o['num'].shape}")


def run_pre(seeds):
    for fn, args in [(t1_isolation, ()), (t2_history, (seeds,)), (t3_idw_causal, ()),
                     (t4_frozen_property1, ()), (t5_eps_boundaries, ()),
                     (t6_recovery_geometry, ()), (t7_aqi_fix, ()), (t8_smoke, ())]:
        try:
            fn(*args)
        except Exception as e:  # noqa: BLE001
            _ok(fn.__name__, False, f"异常 {type(e).__name__}: {e}")
            traceback.print_exc()


def t9_quality():
    cols = ["m1_imputation_counterfactual.csv", "m2_frozen_2x2_random30.csv",
            "m2_frozen_2x2_regional25.csv", "m3_eps_sweep.csv",
            "m3_outage_aug_compose.csv", "m4_onset_trajectory.csv",
            "m4_recovery_trajectory.csv", "m5_aqi_main_fixed.csv",
            "m5_na100_per_seed_summary.csv", "m5_fig1_receptive_field.csv"]
    bad = []
    for c in cols:
        p = os.path.join(RES, c)
        if not os.path.isfile(p):
            bad.append(c + ":missing")
            continue
        d = pd.read_csv(p)
        num = d.select_dtypes(include=[np.number])
        if np.isfinite(num.values).all() is False or num.isna().values.any():
            bad.append(c + ":NaN/Inf")
    ok_label = True
    p = os.path.join(RES, "m1_imputation_counterfactual.csv")
    if os.path.isfile(p):
        d = pd.read_csv(p)
        ok_label = bool((d.n_labels_clean == d.n_labels_stress).all())
    return _ok("T9 结果数据质量（无 NaN/Inf + n_labels 配对相等）", len(bad) == 0 and ok_label,
               f"bad={bad[:3]} label_equal={ok_label}")


def t10_manifest():
    before = json.load(open(os.path.join(RES, "asset_manifest_before.json"), encoding="utf-8"))
    after = build_manifest()
    json.dump(after, open(os.path.join(RES, "asset_manifest_after.json"), "w",
                          encoding="utf-8"), ensure_ascii=False, indent=1)
    diff = [k for k in before if before[k] != after.get(k)]
    return _ok("T10 运行后 SHA-256 零变动", len(diff) == 0,
               f"checked={len(before)} changed={len(diff)}")


def main():
    os.makedirs(RES, exist_ok=True)
    post = "--post" in sys.argv
    quick = "--quick" in sys.argv
    seeds = [42] if quick else SEEDS
    if not post:
        run_pre(seeds)
        # T9/T10 预跑阶段标记为延后（全量后复核）
        _ok("T9 结果数据质量（延后至全量后 --post 复核）", True, "deferred")
        _ok("T10 SHA-256 零变动（延后至全量后 --post 复核）", True, "deferred")
    else:
        t9_quality()
        t10_manifest()
    payload = [dict(name=n, pass_=p, detail=d) for n, p, d in RESULTS]
    if post:
        jp = os.path.join(RES, "tests_b5_result.json")
        if os.path.isfile(jp):
            try:
                prev = json.load(open(jp, encoding="utf-8"))
                keep = [r for r in prev if not (r["name"].startswith("T9") or
                                                r["name"].startswith("T10"))]
                payload = keep + payload
            except Exception:  # noqa: BLE001
                pass
    json.dump(payload, open(os.path.join(RES, "tests_b5_result.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    n_pass = sum(1 for r in payload if r.get("pass_"))
    print(f"\n===== tests_b5: {n_pass}/{len(payload)} PASS =====")
    return n_pass == len(payload)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
