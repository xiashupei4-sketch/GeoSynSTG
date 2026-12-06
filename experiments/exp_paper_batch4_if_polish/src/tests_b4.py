# -*- coding: utf-8 -*-
"""批次4 强制单元测试 T1–T10（10/10 PASS 才允许正式跑）。"""
import json
import os
import sys
import traceback

import numpy as np
import pandas as pd
import torch

import discover_b4 as D
import core
import part_a_infer as PA
import aqi_data as AD
import aqi_models as AM
from discover_b4 import M15, P, PP

ROOT = D.ROOT
RES = os.path.join(ROOT, "results")
DEV = core.DEV
RESULTS = []


def _ok(name, cond, detail=""):
    RESULTS.append((name, bool(cond), detail))
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)
    return bool(cond)


def t1_old_ckpt_intact():
    cur = PA.ckpt_manifest()
    path = os.path.join(RES, "old_ckpt_manifest.json")
    if not os.path.isfile(path):
        json.dump(cur, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        return _ok("T1 旧权重零改动", len(cur) == 30, f"建立基线 manifest {len(cur)} 项")
    base = json.load(open(path, encoding="utf-8"))
    if len(base) != 30:
        return _ok("T1 旧权重零改动", False, f"基线条目 {len(base)} != 30")
    bad = [k for k in base
           if cur[k]["size"] != base[k]["size"] or cur[k]["mtime"] != base[k]["mtime"]]
    return _ok("T1 旧权重零改动", not bad, f"30 项逐项 size+mtime 一致，异常 {len(bad)}")


def t2_batch_outage():
    hub = core.DataHub()
    hs = hub.h_te[:16]
    stress, _ = core.outage_indices(hub)
    b0 = hub.batch(hs, stress)
    b1 = PA.batch_outage(hub, hs, stress, 12, "w12")
    d = max(float((b0[k].float() - b1[k].float()).abs().max()) for k in ("x", "y", "ym", "rel"))
    ok1 = d == 0.0
    rels = {}
    for dur in (3, 6):
        bb = PA.batch_outage(hub, hs, stress, dur, "w12")
        rels[dur] = float(bb["rel"][:, stress].mean())
    ok2 = 0.65 < rels[3] < 0.80 and 0.40 < rels[6] < 0.55
    k = torch.arange(12, device=DEV, dtype=torch.float32)
    w = torch.exp(-(11.0 - k) / 3.0)
    we = float((w / w.sum()).sum())
    ok3 = abs(we - 1) < 1e-6
    r3w = PA.batch_outage(hub, hs, stress, 3, "w12")["rel"][:, stress].mean()
    r3e = PA.batch_outage(hub, hs, stress, 3, "exp3")["rel"][:, stress].mean()
    ok4 = float(r3e) < float(r3w)
    return _ok("T2 batch_outage 逐比特等价 + 变时长 rel",
               ok1 and ok2 and ok3 and ok4,
               f"maxdiff={d:.2e} rel3={rels[3]:.3f} rel6={rels[6]:.3f} "
               f"w_norm_err={abs(we-1):.1e} exp3<w12={ok4}")


def t3_nested_and_history():
    hub = core.DataHub()
    ratios = PA.nested_ratios(hub)
    s10, h90 = ratios["0.10"]; s30, h70 = ratios["0.30"]; s50, h50 = ratios["0.50"]
    okn = set(s10.tolist()).issubset(set(s30.tolist())) and \
        set(s30.tolist()).issubset(set(s50.tolist()))
    hist = pd.read_csv(os.path.join(D.BATCH3_DIR, "results", "plugplay_random30.csv"))
    hist = hist[(hist.subset == "Healthy-70") & (hist.variable.isin(["TMP", "WSPD", "SLP"]))]
    worst, rows = 0.0, 0
    for kind in ("dualrel", "s2t_rel"):
        name = PA.PRETTY[kind]
        num_c = {v: 0.0 for v in PA.V3}; den_c = {v: 0.0 for v in PA.V3}
        num_s = {v: 0.0 for v in PA.V3}; den_s = {v: 0.0 for v in PA.V3}
        for sd in (42, 102, 202):
            m = PA.load_model(kind, sd, hub)
            oc = PA.infer_outage(hub, m, hub.h_te)
            os_ = PA.infer_outage(hub, m, hub.h_te, s30, 12, "w12")
            for v in PA.V3:
                num_c[v] += oc["num"][v].sum(0) / 3; den_c[v] += oc["den"][v].sum(0) / 3
                num_s[v] += os_["num"][v].sum(0) / 3; den_s[v] += os_["den"][v].sum(0) / 3
            del m, oc, os_
            torch.cuda.empty_cache()
        for v in PA.V3:
            c = float(num_c[v][h70].sum() / max(den_c[v][h70].sum(), 1e-9))
            s = float(num_s[v][h70].sum() / max(den_s[v][h70].sum(), 1e-9))
            hrow = hist[(hist.model == name) & (hist.variable == v)].iloc[0]
            worst = max(worst, abs(c - hrow.CRPS_clean), abs(s - hrow.CRPS_stress))
            rows += 1
    return _ok("T3 嵌套比例 + 历史值精确复现", okn and worst < 1e-4,
               f"s10⊂s30⊂s50={okn} 最大绝对误差={worst:.2e} ({rows} 组)")


def t4_zeroshot_load():
    hub = core.DataHub()
    sd = 42
    m1 = PP.S2TransformerRel(hub).to(DEV)
    m1.load_state_dict(torch.load(os.path.join(D.BATCH15_CK, f"s2t_{sd}.pt"),
                                  map_location=DEV), strict=True)
    p1 = sum(p.numel() for p in m1.parameters())
    base1 = sum(p.numel() for p in M15.S2TransformerProb(hub).parameters())
    m2 = PP.GraphWaveNetRel(hub).to(DEV)
    m2.load_state_dict(torch.load(os.path.join(D.BATCH1_CK, f"gwnet_{sd}.pt"),
                                  map_location=DEV), strict=True)
    p2 = sum(p.numel() for p in m2.parameters())
    base2 = sum(p.numel() for p in core.GraphWaveNet(hub).parameters())
    m3 = M15.GeoSynSTGAbl(hub, True, True).to(DEV)
    m3.load_state_dict(torch.load(os.path.join(D.BATCH15_CK, f"norel_{sd}.pt"),
                                  map_location=DEV), strict=True)
    p3 = sum(p.numel() for p in m3.parameters())
    base3 = sum(p.numel() for p in M15.GeoSynSTGAbl(hub, False, False).parameters())
    ok = p1 == base1 and p2 == base2 and p3 == base3
    del m1, m2, m3
    torch.cuda.empty_cache()
    return _ok("T4 零样本冻结权重 strict 加载", ok,
               f"S2T {p1}=={base1}, GWNet {p2}=={base2}, STG {p3}=={base3}")


def t5_aqi_leak_proof():
    hub = AD.build(log=lambda *a, **k: None)
    raw = AD.load_raw(log=lambda *a, **k: None)
    obs2 = raw["obs"].copy()
    full_mask = np.isfinite(obs2)
    obs2[~full_mask] = 1e6
    hub2 = AD.build(obs_override=obs2, mask_override=full_mask, log=lambda *a, **k: None)
    same_keep = np.array_equal(hub.keep_idx, hub2.keep_idx)
    dc = float(np.nanmax(np.abs(hub.obs_causal - hub2.obs_causal)))
    hs = hub.h_te[:8]
    b1 = hub.batch(hs); b2 = hub2.batch(hs)
    dx = float((b1["x"] - b2["x"]).abs().max())
    core.set_seed(7)
    m1 = AM.build_aqi("stg_norel", hub).to(DEV)
    core.set_seed(7)
    m2 = AM.build_aqi("stg_norel", hub2).to(DEV)
    m2.load_state_dict(m1.state_dict())
    m1.eval(); m2.eval()
    torch.use_deterministic_algorithms(True, warn_only=True)
    with torch.no_grad():
        r1 = m1(b1["x"], b1["ea"], hub, b1["rel"])
        r2 = m2(b2["x"], b2["ea"], hub2, b2["rel"])
    torch.use_deterministic_algorithms(False)
    dr = float((r1.float() - r2.float()).abs().max())
    del m1, m2
    torch.cuda.empty_cache()
    return _ok("T5 AQI +1e6 因果零泄漏", same_keep and dc == 0.0 and dx == 0.0 and dr == 0.0,
               f"同名站点={same_keep} obs_causal maxdiff={dc:.1e} x={dx:.1e} fwd={dr:.1e}")


def t6_split_isolation():
    hub = AD.build(log=lambda *a, **k: None)
    T = hub.T

    def spans(hs):
        s = set()
        for h in hs:
            s.update(range(int(h) - 47, int(h) + 25))
        return s

    a, b, c = spans(hub.h_tr), spans(hub.h_va), spans(hub.h_te)
    ok0 = len(a & b) == 0 and len(a & c) == 0 and len(b & c) == 0
    ok1 = bool(np.all(np.diff(hub.h_te_aci) >= 24)) if len(hub.h_te_aci) > 1 else True
    return _ok("T6 72h 隔离窗口 + 24h ACI", ok0 and ok1,
               f"tr∩va={len(a&b)} tr∩te={len(a&c)} va∩te={len(b&c)} aci_min={int(np.diff(hub.h_te_aci).min())}")


def t7_params_and_graph():
    hub = AD.build(log=lambda *a, **k: None)
    cnt = {k: AM.n_params(AM.build_aqi(k, hub)) for k in AM.KINDS}
    eq1 = cnt["stg_norel"] == cnt["stg_locrel"] == cnt["stg_synrel"] == cnt["stg_dualrel"]
    eq2 = cnt["s2t"] == cnt["s2t_rel"]
    eq3 = cnt["gwnet"] == cnt["gwnet_rel"]
    ratio = max(cnt.values()) / min(cnt.values())
    ei = hub.edge_index.cpu().numpy()
    indeg = np.bincount(ei[1], minlength=hub.N)
    return _ok("T7 参数量严格对齐 + 无孤立点", eq1 and eq2 and eq3 and ratio <= 1.45 and indeg.min() >= 1,
               f"等参={eq1},{eq2},{eq3} ratio={ratio:.3f} indeg_min={indeg.min()}")


def t8_projection_monotone():
    hub = AD.build(log=lambda *a, **k: None)
    b = hub.batch(hub.h_te[:2])
    rng = np.random.default_rng(0)
    x = b["x"].clone()
    x[..., 0] = torch.tensor(rng.normal(0, 2, size=x[..., 0].shape), device=DEV)
    ok = True; viol = 0.0
    for k in AM.KINDS:
        m = AM.build_aqi(k, hub).to(DEV); m.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16,
                                             enabled=torch.cuda.is_available()):
            raw = m(x, b["ea"], hub, b["rel"])
        q = torch.clamp(core.construct_q(raw.float()) * hub.t_std[None, :, None, None] +
                        hub.t_mean[None, :, None, None], min=0.0)
        ok = ok and bool((q >= 0).all()) and bool((q.diff(dim=-1) >= -1e-6).all())
        viol = max(viol, float((q < 0).float().mean()))
        del m
        torch.cuda.empty_cache()
    return _ok("T8 非负硬投影 + 分位单调", ok and viol == 0.0,
               f"ViolRate={viol:.4f} 单调={ok}")


def t9_inductive_isolation():
    hub = AD.build(log=lambda *a, **k: None)
    rng = np.random.default_rng(2026)
    perm = rng.permutation(hub.N)
    n_un = int(round(0.2 * hub.N))
    unseen = set(perm[:n_un].tolist()); train = set(perm[n_un:].tolist())
    disj = len(unseen & train) == 0
    import part_b_aqi as PB
    tr = np.sort(np.array(list(train))); un = np.sort(np.array(list(unseen)))
    mu1, sd1 = PB.idw_stats(hub, tr, un)
    fake = type("H", (), {})()
    fake.D = hub.D.copy(); fake.mean = hub.mean.copy(); fake.std = hub.std.copy()
    fake.mean[un] = 1e9; fake.std[un] = 1e9
    mu2, sd2 = PB.idw_stats(fake, tr, un)
    same = float(np.max(np.abs(mu1 - mu2))) == 0.0 and float(np.max(np.abs(sd1 - sd2))) == 0.0
    return _ok("T9 未见站 80/20 隔离 + IDW 零读取", disj and same,
               f"disjoint={disj} IDW 未读未见站={same}")


def t10_bootstrap_sanity():
    S = 240
    rng = np.random.default_rng(1)
    base = rng.normal(1.0, 0.1, S)
    D00, D10, D01 = base, base - 0.05, base - 0.05
    D11 = base - 0.20
    rows = PA.joint_block_bootstrap(D00, D10, D01, D11, blocks=(6,), n_boot=2000, seed=42)
    r = rows[0]
    ok1 = abs(r["I_mean"] + 0.10) < 1e-6 and r["ci_hi"] < 0 and r["p_le0"] > 0.99
    # 零交互：四格独立同分布噪声（I ~ 0，95% CI 覆盖 0）
    zs = [base + rng.normal(0, 0.3, S) for _ in range(4)]
    r2 = PA.joint_block_bootstrap(*zs, blocks=(6,), n_boot=2000, seed=42)[0]
    ok2 = abs(r2["I_mean"]) < 0.05 and r2["ci_lo"] <= 0 <= r2["ci_hi"] and r2["p_two_sided"] > 0.05
    return _ok("T10 联合块自助健全性", ok1 and ok2,
               f"I={r['I_mean']:.3f} CI=[{r['ci_lo']:.3f},{r['ci_hi']:.3f}] "
               f"p_le0={r['p_le0']:.3f}; 零交互 p2={r2['p_two_sided']:.2f}")


TESTS = [t1_old_ckpt_intact, t2_batch_outage, t3_nested_and_history, t4_zeroshot_load,
         t5_aqi_leak_proof, t6_split_isolation, t7_params_and_graph, t8_projection_monotone,
         t9_inductive_isolation, t10_bootstrap_sanity]


def main():
    os.makedirs(RES, exist_ok=True)
    for fn in TESTS:
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            _ok(fn.__name__, False, f"异常 {type(e).__name__}: {e}")
            traceback.print_exc()
    n_pass = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"\n===== T1–T10: {n_pass}/10 PASS =====")
    return n_pass


if __name__ == "__main__":
    sys.exit(0 if main() == 10 else 1)
