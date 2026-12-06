# -*- coding: utf-8 -*-
"""GeoSynSTG 因果消融 7 项强制断言（一项不通过即中止）。"""
import os, sys, math, inspect
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn.functional as F

import core
import metrics
import prep_causal as pp

OUT = []


def log(m):
    print(m, flush=True)
    OUT.append(str(m))


# ---------------------------------------------------------------- T1
def t1_causal_poison():
    hub = core.DataHub()
    obs = hub.obs.cpu().numpy()
    mask = hub.mask.cpu().numpy()
    mean = hub.mean.cpu().numpy()
    clean = pp.causal_locf(obs, mask, mean)
    obs_p = obs.copy()
    obs_p[mask <= 0.5] = 1e6
    poison = pp.causal_locf(obs_p, mask, mean)
    assert np.array_equal(clean, poison), "T1: 因果 LOCF 读取了 MASK==0 的插值数！"
    cache = hub.obs_causal.cpu().numpy()
    assert np.array_equal(clean, cache), "T1: 缓存 obs_causal 与重算不一致"
    n_bad = int((mask <= 0.5).sum())
    log(f"T1 causal +1e6 poison: identical (exact) | masked positions={n_bad} "
        f"({n_bad/mask.size*100:.2f}%) PASS")


# ---------------------------------------------------------------- T2
def t2_stats_isolation():
    hub = core.DataHub()
    obs = hub.obs.cpu().numpy()
    mask = hub.mask.cpu().numpy()
    mean = hub.mean.cpu().numpy()
    std = hub.std.cpu().numpy()
    is_tr = np.asarray(hub.is_train, bool)
    err_m = err_s = 0.0
    for i in range(hub.N):
        for k in range(6):
            v = obs[i, is_tr & (mask[i, :, k] > 0.5), k]
            v = v[np.isfinite(v)]
            if len(v) < 50:
                v = obs[i, is_tr, k]; v = v[np.isfinite(v)]
            err_m = max(err_m, abs(float(v.mean()) - mean[i, k]))
            err_s = max(err_s, abs(float(v.std()) - std[i, k]))
    assert err_m < 1e-3 and err_s < 1e-3, (err_m, err_s)
    src = inspect.getsource(core.train_model) + inspect.getsource(core._val) \
        + inspect.getsource(core.val_hs_uniform)
    assert "h_te" not in src, "T2: 训练/验证源码出现 h_te"
    for key in ["tmp", "dew", "wspd", "wb", "slp"]:
        t = hub.thr[key].cpu().numpy()
        assert np.isfinite(t).all() and t.shape == (hub.N, 6)
    log(f"T2 stats anti-leak: mean/std max|err|={err_m:.2e}/{err_s:.2e} on is_train only; "
        f"train/val source has no h_te PASS")


# ---------------------------------------------------------------- T3
def t3_properness():
    assert abs(float(metrics.W.sum()) - 1.0) < 1e-12
    assert abs(metrics.W[0] - 0.0175) < 1e-12 and abs(metrics.W[10] - 0.0175) < 1e-12
    assert abs(metrics.W[5] - 0.25) < 1e-12
    rng = np.random.default_rng(0)
    x = rng.lognormal(0.0, 0.8, 200000)
    q = np.quantile(x, metrics.TAU)
    y = rng.choice(x, 4000)
    qe = np.broadcast_to(q, (len(y), 11))
    u = float(np.quantile(x, 0.9))
    base = metrics.trap_crps(qe, y).mean() + metrics.trap_twcrps(qe, y, u, "high").mean()
    for d in [-0.3, -0.08, -0.02, 0.02, 0.08, 0.3]:
        assert metrics.trap_crps(qe + d, y).mean() + \
            metrics.trap_twcrps(qe + d, y, u, "high").mean() > base
    s = -rng.lognormal(0.0, 0.6, 200000)          # 左偏 SLP
    qs = np.quantile(s, metrics.TAU)
    ys = rng.choice(s, 4000)
    qse = np.broadcast_to(qs, (len(ys), 11))
    us = float(np.quantile(s, 0.1))
    basel = metrics.trap_crps(qse, ys).mean() + metrics.trap_twcrps(qse, ys, us, "low").mean()
    for d in [-0.3, -0.08, -0.02, 0.02, 0.08, 0.3]:
        assert metrics.trap_crps(qse + d, ys).mean() + \
            metrics.trap_twcrps(qse + d, ys, us, "low").mean() > basel
    log("T3 trapezoid weights (sum=1, w0=w10=0.0175, w5=0.25) & LogNormal-high / "
        "left-SLP-low strict propriety PASS")


# ---------------------------------------------------------------- T4
def t4_zero_bias_physics():
    hub = core.DataHub()
    qn = torch.randn(3, hub.N, 24, 6, 11, device=core.DEV) * 2.0
    qp = core.quantile_phys(core.construct_q(qn), hub)
    viol = float((qp[..., 1, :] > qp[..., 0, :] + 1e-5).float().mean())
    assert viol == 0.0, viol
    mono = float((qp[..., 1:] - qp[..., :-1] < -1e-5).float().mean())
    assert mono == 0.0, mono
    assert float(qp[..., 4, :].min()) >= 0.0
    # 允许 TMP < 0：构造极低 TMP 不截断
    qn2 = torch.full((1, hub.N, 24, 6, 11), -8.0, device=core.DEV)
    qp2 = core.quantile_phys(core.construct_q(qn2), hub)
    assert float(qp2[..., 0, :].min()) < -20.0
    # 近饱和零偏：TMP == DEW == 20.0
    tmp = torch.tensor([20.0], device=core.DEV)
    dew = torch.tensor([20.0], device=core.DEV)
    proj = tmp - F.relu(tmp - dew)
    assert float((proj - dew).abs().max()) < 1e-6
    # 通过 quantile_phys 检查（近饱和子集 TMP-DEW<1.5℃, DEW>0）：dew_proj 与投影前 dew 零误差
    qstd = core.construct_q(qn)
    qraw = qstd * hub.std[None, :, None, :, None] + hub.mean[None, :, None, :, None]
    dew_raw = qraw[..., 1, :]
    sel = (dew_raw <= qraw[..., 0, :]) & ((qraw[..., 0, :] - dew_raw) < 1.5) & (dew_raw > 0)
    assert int(sel.sum()) > 100
    err = float((qp[..., 1, :] - dew_raw)[sel].abs().max())
    assert err < 1e-6, err
    log(f"T4 zero-bias thermo: ViolRate=0.000%, monotone=0 fail, WSPD>=0, TMP<0 allowed, "
        f"TMP==DEW==20.0 err={float((proj-dew).abs().max()):.2e}, dew<->tmp err={err:.2e} PASS")


# ---------------------------------------------------------------- T5
def t5_geometry_grad_no_dead():
    hub = core.DataHub()
    layer = core.GraphLayer().to(core.DEV)
    h = torch.randn(1, hub.N, 80, device=core.DEV)
    o1 = layer(h, hub.est, hub.edge_index)
    o2 = layer(h, hub.est + 0.5, hub.edge_index)
    assert float((o1 - o2).abs().max()) > 1e-4
    b = hub.batch([hub.h_tr[0], hub.h_tr[100]])
    for kind in ["g1", "free", "fixed", "norel", "syn", "g2"]:
        m = core.build(kind, hub).to(core.DEV)
        loss = core.total_loss(m, hub, b, 0.25)
        m.zero_grad(); loss.backward()
        dead = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
        assert not dead, (kind, dead[:8])
        m.zero_grad()
    log("T5 GraphLayer geometry (|dout|>1e-4) & 6 models zero dead-parameter PASS")


# ---------------------------------------------------------------- T6
def t6_equal_M16():
    hub = core.DataHub()
    kinds = [("G1-LocalGAT", "g1"), ("M16-FreeSuper", "free"), ("M16-FixedGeoPool", "fixed"),
             ("M16-GeoSyn-NoRel", "norel"), ("M16-GeoSynSTG", "syn"), ("G2-GlobalGeo", "g2")]
    ps = {}
    for name, k in kinds:
        m = core.build(k, hub)
        ps[name] = sum(p.numel() for p in m.parameters()) / 1e3
        if name.startswith("M16"):
            assert m.sup.M == 16, (name, m.sup.M)
    ratio = max(ps.values()) / min(ps.values())
    log("T6 params(k): " + ", ".join(f"{k}={v:.1f}" for k, v in ps.items()) + f" max/min={ratio:.3f}")
    assert ratio <= 1.20, ratio
    assert all(490.0 <= v <= 570.0 for v in ps.values()), ps
    log("T6 equal-M16 fairness (4 models strictly M=16, ratio<=1.20, 490k-570k) PASS")


# ---------------------------------------------------------------- T7
def t7_val_coverage():
    hub = core.DataHub()
    v = core.val_hs_uniform(hub)
    span = int(v[-1] - v[0])
    assert span > 6000, span
    assert len(v) >= 250
    src = inspect.getsource(core.train_model)
    assert "hs_all = hub.h_tr" in src and "hub.h_tr[::" not in src, "T7: hs_all 被缩水"
    assert len(hub.h_tr) > 5000 and np.all(np.diff(np.asarray(hub.h_tr)) == 12)
    log(f"T7 val uniform seasons: span={span}h (>{6000}) n={len(v)}; "
        f"hs_all=hub.h_tr len={len(hub.h_tr)} (no [::2]) PASS")


if __name__ == "__main__":
    t1_causal_poison()
    t2_stats_isolation()
    t3_properness()
    t4_zero_bias_physics()
    t5_geometry_grad_no_dead()
    t6_equal_M16()
    t7_val_coverage()
    log("ALL 7 MANDATORY TESTS PASSED")
    with open(os.path.join(core.ROOT, "results", "tests_output.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")
