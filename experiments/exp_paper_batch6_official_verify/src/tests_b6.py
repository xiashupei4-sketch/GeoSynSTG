# -*- coding: utf-8 -*-
"""批次6 · 强制单元测试 T1–T8。"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

SRC = os.path.dirname(os.path.abspath(__file__))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import discover_b6 as D  # noqa: E402
import core              # noqa: E402
import eval_b6 as E      # noqa: E402

QUICK = False
RESULTS = []
DEV = D.DEV


def rec(name, ok, detail):
    RESULTS.append(dict(name=name, pass_=bool(ok), detail=str(detail)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    return ok


def _paths():
    return dict(res=D.RES, ckpt=D.CKPT)


# ================================================================ T1
def t1(hub):
    p = _paths()
    b = os.path.join(p["res"], "asset_manifest_before.json")
    a = os.path.join(p["res"], "asset_manifest_after.json")
    if not (os.path.isfile(b) and os.path.isfile(a)):
        return rec("T1", False, "asset_manifest_before/after.json 缺失")
    mb = json.load(open(b, encoding="utf-8"))
    ma = json.load(open(a, encoding="utf-8"))
    same_old = mb.get("old_assets") == ma.get("old_assets")
    v = ma.get("vendor", {})
    c1 = v.get("S2Transformer", {}).get("commit")
    c2 = v.get("weather5k", {}).get("commit")
    ok = same_old and c1 == D.S2T_COMMIT and c2 == D.W5K_COMMIT
    n = len(mb.get("old_assets", {}))
    return rec("T1", ok, f"旧资产 {n} 项哈希前后一致={same_old}；"
                         f"S2T commit={str(c1)[:10]} W5K commit={str(c2)[:10]}")


# ================================================================ T2
def t2(hub, bundle):
    import official_s2t as S2T
    import official_patchtst as PT
    hs = hub.h_te[:8]
    torch.manual_seed(0)
    m1 = S2T.S2TModel(type("C", (), dict(pred_len=24, seq_len=48)),
                      bundle.node_feature, DEV, bundle.patch, bundle.intra,
                      bundle.inter, hub.N, bundle.lonlat).to(DEV).eval()
    m2 = PT.build_model().eval()
    b1 = S2T.make_batch(hub, hs, 0)
    with torch.no_grad():
        p1 = m1(b1["x"], b1["marks"])
    q1 = PT.make_batch(hub, hs)
    with torch.no_grad():
        pp1 = PT._forward(m2, q1["x"])

    obs_backup = hub.obs.clone()
    with torch.no_grad():
        bad = hub.mask < 0.5
        hub.obs[bad] = 1e6
        b2 = S2T.make_batch(hub, hs, 0)
        with torch.no_grad():
            p2 = m1(b2["x"], b2["marks"])
        q2 = PT.make_batch(hub, hs)
        with torch.no_grad():
            pp2 = PT._forward(m2, q2["x"])
        hub.obs.copy_(obs_backup)
    dx = float((b1["x"] - b2["x"]).abs().max())
    dm = float((b1["marks"] - b2["marks"]).abs().max())
    dp = float((p1 - p2).abs().max())
    dq = float((q1["x"] - q2["x"]).abs().max())
    dpp = float((pp1 - pp2).abs().max())
    ok = max(dx, dm, dp, dq, dpp) == 0.0
    del m1, m2
    torch.cuda.empty_cache()
    return rec("T2", ok, f"S2T input/pred Δ={dx:.1e}/{dp:.1e}；"
                         f"PatchTST input/pred Δ={dq:.1e}/{dpp:.1e}（要求逐比特 0）")


# ================================================================ T3
def t3(hub, bundle):
    import official_s2t as S2T
    ck = os.path.join(D.CKPT, "official_s2t_TMP_42.pt")
    m1 = S2T.S2TModel(type("C", (), dict(pred_len=24, seq_len=48)),
                      bundle.node_feature, DEV, bundle.patch, bundle.intra,
                      bundle.inter, hub.N, bundle.lonlat).to(DEV)
    if os.path.isfile(ck):
        st = torch.load(ck, map_location=DEV)["state"]
    else:
        st = m1.state_dict()
    m1.load_state_dict(st, strict=True)
    m2 = S2T.S2TModel(type("C", (), dict(pred_len=24, seq_len=48)),
                      bundle.node_feature, DEV, bundle.patch, bundle.intra,
                      bundle.inter, hub.N, bundle.lonlat).to(DEV)
    m2.load_state_dict(st, strict=True)
    m1.eval(); m2.eval()
    n1 = int(sum(p.numel() for p in m1.parameters()))
    n2 = int(sum(p.numel() for p in m2.parameters()))
    hs = hub.h_te[:6]
    b = S2T.make_batch(hub, hs, 0)
    rel = torch.ones_like(b["rel"])
    with torch.no_grad():
        pa = m1(b["x"], b["marks"], rel=None)
        pb = m2(b["x"], b["marks"], rel=rel, eps=0.05)
    d = float((pa - pb).abs().max())
    ok = (n1 == n2) and d == 0.0 and set(m1.state_dict()) == set(m2.state_dict())
    del m1, m2
    torch.cuda.empty_cache()
    return rec("T3", ok, f"参数量 {n1}=={n2}；rel≡1 恒等最大偏差={d:.1e}")


# ================================================================ T4
def t4(hub):
    import official_patchtst as PT
    ck = os.path.join(D.CKPT, "official_patchtst_42.pt")
    m = PT.build_model()
    if os.path.isfile(ck):
        m.load_state_dict(torch.load(ck, map_location=DEV)["state"], strict=True)
    m.eval()
    hs = hub.h_te[:12]
    masks = E.build_masks(hub)
    regions, _ = E.build_regions(hub)
    out = []
    b0 = PT.make_batch(hub, hs)
    with torch.no_grad():
        p0 = PT._forward(m, b0["x"]).float()
    for name, st in [("Random30", masks["orig"]),
                     ("Regional-West", regions["West25"])]:
        b = PT.make_batch(hub, hs, stress=st)
        with torch.no_grad():
            p = PT._forward(m, b["x"]).float()
        healthy = np.setdiff1d(np.arange(hub.N), np.asarray(st))
        d = float((p[:, healthy] - p0[:, healthy]).abs().max())
        out.append(f"{name} Δ={d:.1e}")
        if d != 0.0:
            del m
            torch.cuda.empty_cache()
            return rec("T4", False, "；".join(out))
    del m
    torch.cuda.empty_cache()
    return rec("T4", True, "；".join(out) + "（要求逐比特 0）")


# ================================================================ T5
def t5(hub):
    masks = E.build_masks(hub)
    mm = E.mask_manifest(masks)
    man4 = json.load(open(os.path.join(D.BATCH4_DIR, "results", "mask_manifest.json"),
                          encoding="utf-8"))
    m4 = {x["mask_id"]: x for x in man4["masks"]}
    same = True
    for k in mm:
        if k == "orig":
            continue
        same &= (mm[k]["outage_hash"] == m4[k]["outage_hash"])
    regions, rings = E.build_regions(hub)
    ok_struct = True
    for r, ids in regions.items():
        ok_struct &= (len(ids) == 25)
    allreg = np.concatenate([regions[r] for r in regions])
    ok_struct &= (len(set(allreg.tolist())) == 75)
    for r, rr in rings.items():
        parts = [rr[k] for k in ["Outage-0Hop", "Healthy-1Hop",
                                 "Healthy-2Hop", "Healthy-Remote"]]
        union = np.concatenate(parts)
        ok_struct &= (len(union) == hub.N and len(set(union.tolist())) == hub.N)
        hall = np.sort(np.concatenate(parts[1:]))
        ok_struct &= bool(np.array_equal(np.sort(rr["Healthy-All"]), hall))
        ok_struct &= bool(np.all(rr["Outage-0Hop"] == np.sort(regions[r])))
        ok_struct &= (len(set(rr["Healthy-1Hop"]) & set(regions[r])) == 0)
    # 人工断报只改断报站历史窗
    hs = hub.h_te[:6]
    stress = masks["orig"]
    b = E.batch_outage(hub, hs, None)
    s = E.batch_outage(hub, hs, stress)
    healthy = np.setdiff1d(np.arange(hub.N), stress)
    dh = float((b["x"][:, healthy] - s["x"][:, healthy]).abs().max())
    dy = float((b["y"] - s["y"]).abs().max())
    dm = float((b["ym"] - s["ym"]).abs().max())
    # 断报站最近 12h 等于 t0-12 LOCF
    oc = hub.obs_causal_n
    ok_patch = True
    idx = torch.as_tensor(stress, device=DEV)
    hs_t = torch.as_tensor(hs, device=DEV)
    hist = hs_t[:, None] + torch.arange(-47, 1, device=DEV)[None, :]
    oc_h = oc[:, hist, :].permute(1, 0, 2, 3)
    refv = oc_h[:, idx, -13, :6]
    got = s["x"][:, idx, -12:, :6]
    ok_patch = float((got - refv[:, :, None, :]).abs().max()) == 0.0
    ok = bool(same and ok_struct and dh == 0 and dy == 0 and dm == 0 and ok_patch)
    return rec("T5", ok, f"10 掩码与 Batch4 哈希一致={same}；拓扑合法={ok_struct}；"
                         f"健康站历史Δ={dh:.1e}；未来标签Δ={dy:.1e}/{dm:.1e}；"
                         f"断报窗 LOCF 精确={ok_patch}")


# ================================================================ T6
def t6():
    eps = 0.05
    rho = eps / (1.0 + eps)
    devs = []
    for k in range(1, 10):
        logits = torch.zeros(10)
        rel = torch.ones(10)
        rel[:k] = 0.0
        w = torch.softmax(logits + torch.log(rel + eps), -1)
        pb = k / 10.0
        theory = rho * pb / (1 - pb + rho * pb)
        devs.append(abs(float(w[:k].sum()) - theory))
    dmax = max(devs)
    return rec("T6", dmax < 1e-5, f"Property 1 理论闭合式最大偏差={dmax:.2e}（<1e-5）")


# ================================================================ T7
def t7():
    p = os.path.join(D.RES, "anchor_check.json")
    if not os.path.isfile(p):
        return rec("T7", False, "anchor_check.json 缺失")
    a = json.load(open(p, encoding="utf-8"))
    ok_anchor = bool(a["pass_"]) and a["max_abs_dev"] < float(a.get("tolerance", 1e-4))
    # 同子集 Clean 分母：每行 dMAE == MAE - Clean_MAE，且 Clean_MAE 有限
    ok_den = True
    f = os.path.join(D.RES, "official_random30.csv")
    if os.path.isfile(f):
        d = pd.read_csv(f)
        ok_den &= bool(np.isfinite(d.Clean_MAE.values).all())
        ok_den &= bool(np.max(np.abs(d.dMAE - (d.MAE - d.Clean_MAE))) < 1e-9)
        ok_den &= bool(np.max(np.abs(d.dRMSE - (d.RMSE - d.Clean_RMSE))) < 1e-9)
    # 主表核心数值列无 NaN（削减率列对非冻结模型允许 NA）
    ok_nan = True
    checks = {
        "official_random30.csv": ["MAE", "RMSE", "Clean_MAE", "Clean_RMSE",
                                  "dMAE", "dRMSE"],
        "official_regional25.csv": ["MAE", "RMSE", "Clean_MAE", "Clean_RMSE",
                                    "dMAE", "dRMSE"],
        "official_10masks_summary.csv": ["median_MAE", "IQR", "min_MAE", "max_MAE"],
        "official_bootstrap.csv": ["mean_A", "mean_B", "mean_diff", "ci_lo",
                                   "ci_hi", "p_two_sided"],
    }
    for c, cols in checks.items():
        fp = os.path.join(D.RES, c)
        if os.path.isfile(fp):
            dd = pd.read_csv(fp)
            for x in cols:
                if x in dd.columns:
                    ok_nan &= bool(np.isfinite(dd[x].values.astype(float)).all())
    ok = ok_anchor and ok_den and ok_nan
    return rec("T7", ok, f"历史锚点 max|Δ|={a['max_abs_dev']:.2e}"
                         f"(<{float(a.get('tolerance', 1e-4)):.0e})={ok_anchor}；"
                         f"同子集 Clean 分母一致={ok_den}；主表无 NaN={ok_nan}")


# ================================================================ T8
def t8(hub, bundle):
    import official_s2t as S2T
    import official_patchtst as PT
    hs = hub.h_te[:8]
    m, _ = S2T.load_official_s2t(hub, bundle, "TMP", 42)
    with torch.no_grad():
        a = m(*_s2t_in(hub, hs, 0))
        b = m(*_s2t_in(hub, hs, 0))
    d1 = float((a - b).abs().max())
    del m
    torch.cuda.empty_cache()
    mp, _ = PT.load_official_patchtst(42)
    bp = PT.make_batch(hub, hs)
    with torch.no_grad():
        p1 = PT._forward(mp, bp["x"]).float()
        p2 = PT._forward(mp, bp["x"]).float()
    d2 = float((p1 - p2).abs().max())
    del mp
    torch.cuda.empty_cache()
    # 训练曲线与检查点
    ok_curve = True
    cv = os.path.join(D.RES, "train_curves.csv")
    if os.path.isfile(cv):
        c = pd.read_csv(cv)
        num = c.select_dtypes(include=[np.number])
        ok_curve &= bool(np.isfinite(num.values).all())
        if not QUICK:
            for (fam, var, s), g in c.groupby(["model_family", "variable", "seed"]):
                g = g.sort_values("epoch")
                if len(g) >= 2:
                    ok_curve &= bool(g.val_mse.iloc[-1] <= g.val_mse.iloc[0] * 1.5 + 1e-3)
    else:
        ok_curve = False
    need = []
    for v in D.V3:
        need.append(os.path.join(D.CKPT, f"official_s2t_{v}_42.pt"))
    need.append(os.path.join(D.CKPT, "official_patchtst_42.pt"))
    if not QUICK:
        for v in D.V3:
            for s in D.SEEDS:
                need.append(os.path.join(D.CKPT, f"official_s2t_{v}_{s}.pt"))
        for s in D.SEEDS:
            need.append(os.path.join(D.CKPT, f"official_patchtst_{s}.pt"))
    ok_ck = all(os.path.isfile(x) for x in need)
    ok = (d1 == 0.0 and d2 == 0.0 and ok_curve and ok_ck)
    return rec("T8", ok, f"eval 确定性 Δ={d1:.1e}/{d2:.1e}；曲线有限且不发散={ok_curve}；"
                         f"检查点 {len(need)} 份齐全={ok_ck}")


def _s2t_in(hub, hs, ch):
    import official_s2t as S2T
    b = S2T.make_batch(hub, hs, ch)
    return b["x"], b["marks"]


# ================================================================ 主
def main():
    global QUICK
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--s2t-repo", default=None)
    ap.add_argument("--w5k-repo", default=None)
    args = ap.parse_args()
    QUICK = bool(args.quick or os.environ.get("B6_QUICK") == "1")
    if QUICK:
        D.RES = os.path.join(D.ROOT, "results_quick")
        D.CKPT = os.path.join(D.ROOT, "checkpoints_quick")

    D.ensure_vendor(args.s2t_repo, args.w5k_repo)
    import official_s2t as S2T
    hub = core.DataHub()
    bundle = S2T.build_graph_bundle(hub)

    tests = [("T1", lambda: t1(hub)),
             ("T2", lambda: t2(hub, bundle)),
             ("T3", lambda: t3(hub, bundle)),
             ("T4", lambda: t4(hub)),
             ("T5", lambda: t5(hub)),
             ("T6", lambda: t6()),
             ("T7", lambda: t7()),
             ("T8", lambda: t8(hub, bundle))]
    for name, fn in tests:
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            rec(name, False, f"异常：{type(e).__name__}: {e}")
    os.makedirs(D.RES, exist_ok=True)
    json.dump(RESULTS, open(os.path.join(D.RES, "tests_b6_result.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=2)
    ok = all(r["pass_"] for r in RESULTS)
    print(f"\n===== T1–T8 {'ALL PASS' if ok else 'HAS FAILURE'} =====", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
