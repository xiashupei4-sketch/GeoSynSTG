# -*- coding: utf-8 -*-
"""批次3 十项强制断言（10/10 PASS 才允许启动训练）。"""
import os
import sys
import json
import glob

SRC = os.path.dirname(os.path.abspath(__file__))
if SRC not in sys.path:
    sys.path.insert(0, SRC)
import discover

import numpy as np
import torch

import core
import models_b15 as M15
import plugplay_and_phy as PP
import era5_unify as EU

ROOT = os.path.dirname(SRC)
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
OUT = []


def log(m):
    print(m, flush=True)
    OUT.append(str(m))


def fwd(model, hub, b):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16,
                                         enabled=torch.cuda.is_available()):
        return model(b["x"], b["ea"], hub, b["rel"]).float()


def fwd32(model, hub, b):
    with torch.no_grad():
        return model(b["x"], b["ea"], hub, b["rel"]).float()


# ---------------------------------------------------------------- T1
def t1_manifests():
    for base, n, fn in [(discover.BATCH1_DIR, 30, "b1_manifest.json"),
                        (discover.BATCH15_DIR, 18, "b15_manifest.json")]:
        files = sorted(glob.glob(os.path.join(base, "checkpoints", "*.pt")))
        man = [dict(name=os.path.basename(p), size=os.path.getsize(p),
                    mtime=round(os.path.getmtime(p), 3)) for p in files]
        assert len(man) == n, (base, len(man))
        json.dump(man, open(os.path.join(RES, fn), "w"), indent=2)
    log(f"T1 batch1=30 / batch1.5=18 权重清单已记录（最终运行结束核验零改动） PASS")


# ---------------------------------------------------------------- T2
def t2_era5_units_split():
    hub = EU.DataHub()
    assert hub.N == 525 and hub.T == 29220
    obs = hub.obs.cpu().numpy()
    assert np.isfinite(obs).all()
    tmp_med = float(np.median(obs[:, :, 0]))
    sp_med = float(np.median(obs[:, :, 5]))
    wmin = float(obs[:, :, 4].min())
    assert 10 < tmp_med < 25, tmp_med
    assert 950 < sp_med < 1025, sp_med
    assert wmin >= 0.0, wmin
    m = np.load(os.path.join(EU.CACHE, "meta.npz"))
    ts = __import__("pandas").to_datetime(np.array(m["ts_ns"]))
    h_tr = hub.h_tr
    assert set(np.unique(ts[h_tr].hour)) == {0, 6, 12, 18}
    cnt = {h: int((ts[h_tr].hour == h).sum()) for h in (0, 6, 12, 18)}
    assert (max(cnt.values()) - min(cnt.values())) / max(cnt.values()) < 0.01, cnt
    assert np.all(np.diff(hub.h_te) >= 4)
    assert np.all(np.diff(hub.h_va) == 4)
    assert len(h_tr) > 23000
    log(f"T2 ERA5 N=525 T=29220 TMP_med={tmp_med:.2f} SP_med={sp_med:.1f} "
        f"WSPD_min={wmin:.2f}; h_tr 四时次={cnt}; h_te 严格24h PASS")


# ---------------------------------------------------------------- T3
def t3_era5_models():
    hub = EU.DataHub()
    b = hub.batch(hub.h_tr[:2])
    for name in EU.MODEL_ORDER:
        model = EU.build(name, hub).to(EU.DEV)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        # 门控输出层零初始化：第一步只打开门控，第二步检验所有参数均已获得梯度
        for _ in range(2):
            opt.zero_grad()
            loss = EU.total_loss(model, hub, b)
            loss.backward()
            opt.step()
        dead = []
        for pn, p in model.named_parameters():
            if p.grad is None or float(p.grad.abs().sum()) == 0.0:
                dead.append(pn)
        assert not dead, (name, dead[:5])
        model.eval()
        raw = fwd(model, hub, b)
        qn = EU.construct_q(raw)
        q0 = qn * hub.std[None, :, None, :, None] + hub.mean[None, :, None, :, None]
        q = EU.quantile_phys(qn, hub)
        viol = float((q[..., 1, :] > q[..., 0, :] + 1e-6).float().mean())
        mono = float((q[..., 1:] - q[..., :-1] < -1e-5).float().mean())
        assert viol == 0.0 and mono == 0.0 and float(q[..., 4, :].min()) >= 0.0, (name, viol, mono)
        legal = (q0[..., 1, :] <= q0[..., 0, :]) & ((q0[..., 0, :] - q0[..., 1, :]) < 1.0)
        err = float((q[..., 1, :] - q0[..., 1, :])[legal].abs().max())
        assert err < 1e-6, (name, err)
        log(f"  T3 {name:<16s} no dead params, Viol=0, monotone, WSPD>=0, "
            f"legal-domain err={err:.1e}")
        del model
        torch.cuda.empty_cache()
    log("T3 5 个 ERA5 模型零死参数 & 零物理违背 PASS")


# ---------------------------------------------------------------- T4
def t4_param_identity():
    hub = core.DataHub()
    p1 = sum(p.numel() for p in M15.S2TransformerProb(hub).parameters())
    p2 = sum(p.numel() for p in PP.S2TransformerRel(hub).parameters())
    q1 = sum(p.numel() for p in core.GraphWaveNet(hub).parameters())
    q2 = sum(p.numel() for p in PP.GraphWaveNetRel(hub).parameters())
    assert p1 == p2, (p1, p2)
    assert q1 == q2, (q1, q2)
    log(f"T4 零新增参数：S2T {p1/1e3:.1f}k == {p2/1e3:.1f}k；"
        f"GWNet {q1/1e3:.1f}k == {q2/1e3:.1f}k（差值 0） PASS")


# ---------------------------------------------------------------- T5
def t5_causal_poison():
    hub = core.DataHub()
    h = [hub.h_te[0], hub.h_te[5]]
    b0 = hub.batch(h)
    for name, model in [("S2TransformerRel", PP.S2TransformerRel(hub).to(PP.DEV)),
                        ("GraphWaveNetRel", PP.GraphWaveNetRel(hub).to(PP.DEV)),
                        ("PhysicsFormerFix", PP.PhysicsFormerFix(hub).to(PP.DEV))]:
        model.eval()
        o0 = fwd32(model, hub, b0)
        orig = hub.obs.clone()
        hub.obs[hub.mask <= 0.5] += 1e6
        b1 = hub.batch(h)
        assert torch.equal(b0["x"], b1["x"]), (name, "poison changed input")
        assert torch.equal(b0["rel"], b1["rel"])
        d = float((fwd32(model, hub, b1) - o0).abs().max())
        hub.obs.copy_(orig)
        assert d < 1e-5, (name, d)
        log(f"  T5 {name:<20s} input bitwise identical, output residual={d:.1e}")
        del model
        torch.cuda.empty_cache()
    log("T5 +1e6 因果零泄漏 PASS")


# ---------------------------------------------------------------- T6
def t6_time_order():
    hub = core.DataHub()
    b = hub.batch([hub.h_tr[0], hub.h_tr[100]])
    for name in ["S2TransformerRel", "GraphWaveNetRel", "PhysicsFormerFix"]:
        model = getattr(PP, name)(hub).to(PP.DEV)
        model.eval()
        d = float((fwd(model, hub, b) - fwd(model, hub, {**b, "x": b["x"].flip(2)})).abs().max())
        assert d > 1e-2, (name, d)
        log(f"  T6 {name:<20s} |f(x)-f(flip_t)|={d:.4f}")
        del model
        torch.cuda.empty_cache()
    hub2 = EU.DataHub()
    b2 = hub2.batch(hub2.h_tr[:2])
    for name in EU.MODEL_ORDER:
        model = EU.build(name, hub2).to(EU.DEV)
        model.eval()
        d = float((fwd(model, hub2, b2) -
                   fwd(model, hub2, {**b2, "x": b2["x"].flip(2)})).abs().max())
        assert d > 1e-2, (name, d)
        log(f"  T6 {name:<16s} |f(x)-f(flip_t)|={d:.4f}")
        del model
        torch.cuda.empty_cache()
    log("T6 时间倒序敏感性（>1e-2） PASS")


# ---------------------------------------------------------------- T7
def t7_rel_support():
    hub = core.DataHub()
    A = hub.P_f
    rel1 = torch.ones((4, hub.N), device=PP.DEV)
    Arec = PP.GraphWaveNetRel._rel_support(A, rel1, A.dtype)
    err = float((Arec - A[None]).abs().max())
    assert err < 1e-6, err
    b = hub.batch([hub.h_te[0], hub.h_te[3]])
    for name in ["S2TransformerRel", "GraphWaveNetRel"]:
        model = getattr(PP, name)(hub).to(PP.DEV)
        model.eval()
        rel0 = b["rel"].clone()
        rel0[:, :5] = 0.0
        d = float((fwd(model, hub, b) - fwd(model, hub, {**b, "rel": rel0})).abs().max())
        assert d > 1e-3, (name, d)
        log(f"  T7 {name:<20s} rel=1 恒等还原 err={err:.1e}; 源站 rel=0 输出变化={d:.4f}")
        del model
        torch.cuda.empty_cache()
    log("T7 GWNet+Rel 恒等还原与源方向敏感性 PASS")


# ---------------------------------------------------------------- T8
def t8_phy_fix():
    hub = core.DataHub()
    ea = hub.est
    err = float((torch.sqrt(ea[:, 1] ** 2 + ea[:, 2] ** 2) - 1.0).abs().max())
    assert err < 1e-3, err
    b = hub.batch([hub.h_tr[0], hub.h_tr[50]])
    model = PP.PhysicsFormerFix(hub).to(PP.DEV)
    model.eval()
    o1 = fwd(model, hub, b)
    xb = b["x"].clone()
    g = torch.Generator(device=xb.device).manual_seed(0)
    xb[:, :10] = xb[:, :10] + torch.randn(xb[:, :10].shape, generator=g,
                                          device=xb.device, dtype=xb.dtype) * 0.5
    o2 = fwd(model, hub, {**b, "x": xb})
    d = float((o1[:, 10:] - o2[:, 10:]).abs().max())
    assert d > 1e-3, d
    log(f"T8 单位方向向量 max|norm-1|={err:.1e}；扰动前10站→后90站变化={d:.4f} PASS")
    del model
    torch.cuda.empty_cache()


# ---------------------------------------------------------------- T9
def t9_conv_spatial():
    hub = EU.DataHub()
    b = hub.batch(hub.h_tr[:2])
    model = EU.ConvNeXtProb().to(EU.DEV)
    model.eval()
    o1 = fwd(model, hub, b)
    m = np.load(os.path.join(EU.CACHE, "meta.npz"))
    ilon = m["ilon"]
    left = np.flatnonzero(ilon < 12)
    right = np.flatnonzero(ilon >= 13)
    xb = b["x"].clone()
    g = torch.Generator(device=xb.device).manual_seed(0)
    xb[:, left, :, :6] = xb[:, left, :, :6] + torch.randn(
        xb[:, left, :, :6].shape, generator=g, device=xb.device, dtype=xb.dtype) * 0.5
    o2 = fwd(model, hub, {**b, "x": xb})
    d = float((o1[:, right] - o2[:, right]).abs().max())
    assert d > 1e-3, d
    log(f"T9 ConvNeXt 左半区扰动→右半区变化={d:.4f} PASS")
    del model
    torch.cuda.empty_cache()


# ---------------------------------------------------------------- T10
def t10_conformal_schema():
    hub = EU.DataHub()
    assert np.all(np.diff(hub.h_te) >= 4)
    S, N, L = len(hub.h_te), hub.N, EU.L_OUT
    rng = np.random.default_rng(0)
    y = {v: rng.normal(0, 1, (S, N, L)).astype(np.float32) for v in EU.CVARS}
    mask = {v: np.ones((S, N, L), bool) for v in EU.CVARS}
    out = {v: dict(q05=y[v] - 1.0, q10=y[v] - 0.5, q50=y[v], q90=y[v] + 0.5,
                   q95=y[v] + 1.0) for v in EU.CVARS}
    q0 = EU.calibrate_era5(hub, out, y, mask)
    fixed = np.zeros((S, N, L), bool)
    rc = EU.causal_test_era5(hub, out, y, mask, q0, fixed=fixed)
    for meth in EU.METHODS:
        for v in EU.CVARS:
            r = rc[meth][v]
            for k in ["coverage", "exante", "fixed_winkler", "winkler", "width"]:
                assert np.isfinite(r[k]), (meth, v, k)
    hub2 = core.DataHub()
    assert np.all(np.diff(np.asarray(hub2.h_te)) >= 24)
    import conformal as BC
    S2, N2 = len(hub2.h_te), hub2.N
    y2 = {v: rng.normal(0, 1, (S2, N2, 24)).astype(np.float32) for v in BC.VARS}
    m2 = {v: np.ones((S2, N2, 24), bool) for v in BC.VARS}
    o2 = {v: dict(q05=y2[v] - 1.0, q10=y2[v] - 0.5, q50=y2[v], q90=y2[v] + 0.5,
                  q95=y2[v] + 1.0) for v in BC.VARS}
    q20 = BC.calibrate(hub2, o2, y2, m2)
    rc2 = BC.causal_test(hub2, o2, y2, m2, q20, fixed=np.zeros((S2, N2, 24), bool))
    assert np.isfinite(rc2["GlobalScaledACI"]["TMP"]["fixed_winkler"])
    # 无量纲固定风险 Winkler（与 WEATHER-5K 同口径）
    tr = hub2.is_train
    obs = hub2.obs.cpu().numpy()
    mk = hub2.mask.cpu().numpy() > .5
    sc = float(np.std(obs[:, :, 0][tr[None] & mk[:, :, 0]]))
    norm = rc2["GlobalScaledACI"]["TMP"]["fixed_winkler"] / sc
    assert np.isfinite(norm) and sc > 0
    log(f"T10 ERA5 h_te 24h 步长 & NA-100 h_te 24h 步长；校准字段完整 "
        f"norm_fixed_winkler={norm:.4f} PASS")


if __name__ == "__main__":
    t1_manifests()
    t2_era5_units_split()
    t3_era5_models()
    t4_param_identity()
    t5_causal_poison()
    t6_time_order()
    t7_rel_support()
    t8_phy_fix()
    t9_conv_spatial()
    t10_conformal_schema()
    log("ALL 10 MANDATORY TESTS PASSED")
    with open(os.path.join(RES, "tests_output.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")
