# -*- coding: utf-8 -*-
"""批次1 九项强制断言（任一失败即中止）。输出 results/tests_output.txt。"""
import os, sys, inspect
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


def t1_causal_poison():
    hub = core.DataHub()
    obs = hub.obs.cpu().numpy(); mask = hub.mask.cpu().numpy(); mean = hub.mean.cpu().numpy()
    clean = pp.causal_locf(obs, mask, mean)
    obs_p = obs.copy(); obs_p[mask <= 0.5] = 1e6
    poison = pp.causal_locf(obs_p, mask, mean)
    assert np.array_equal(clean, poison), "T1: 因果 LOCF 读取了 MASK==0 的插值数！"
    assert np.array_equal(clean, hub.obs_causal.cpu().numpy()), "T1: 缓存 obs_causal 不一致"
    n = int((mask <= 0.5).sum())
    log(f"T1 +1e6 poison: obs_causal identical (exact) | masked={n} ({n/mask.size*100:.2f}%) PASS")


def t2_stats_isolation():
    hub = core.DataHub()
    obs = hub.obs.cpu().numpy(); mask = hub.mask.cpu().numpy()
    mean = hub.mean.cpu().numpy(); std = hub.std.cpu().numpy()
    is_tr = np.asarray(hub.is_train, bool)
    em = es = 0.0
    for i in range(hub.N):
        for k in range(6):
            v = obs[i, is_tr & (mask[i, :, k] > 0.5), k]
            v = v[np.isfinite(v)]
            if len(v) < 50:
                v = obs[i, is_tr, k]; v = v[np.isfinite(v)]
            em = max(em, abs(float(v.mean()) - mean[i, k]))
            es = max(es, abs(float(v.std()) - std[i, k]))
    assert em < 1e-3 and es < 1e-3, (em, es)
    src_tv = inspect.getsource(core.train_model) + inspect.getsource(core._val) \
        + inspect.getsource(core.val_hs_uniform)
    assert "h_te" not in src_tv, "T2: 训练/验证源码出现 h_te"
    src_fr = inspect.getsource(core.fixed_risk)
    assert "hub.obs_causal" in src_fr and "hub.obs[" not in src_fr, "T2: fixed_risk 未严格使用 obs_causal"
    src_cl = inspect.getsource(core.clim_tables)
    assert "fb = di[mi & tr]" in src_cl, "T2: clim_tables fallback 未限定训练集"
    for key in ["tmp", "dew", "wspd", "wb", "slp"]:
        t = hub.thr[key].cpu().numpy()
        assert np.isfinite(t).all() and t.shape == (hub.N, 6)
    log(f"T2 stats anti-leak: mean/std max|err|={em:.2e}/{es:.2e}; no h_te in train/val; "
        f"fixed_risk uses obs_causal; clim fallback '& tr' PASS")


def t3_properness():
    assert abs(float(metrics.W.sum()) - 1.0) < 1e-12
    assert abs(metrics.W[0] - 0.0175) < 1e-12 and abs(metrics.W[10] - 0.0175) < 1e-12
    assert abs(metrics.W[5] - 0.25) < 1e-12
    rng = np.random.default_rng(0)
    x = rng.lognormal(0, .8, 200000)
    q = np.quantile(x, metrics.TAU); y = rng.choice(x, 4000)
    qe = np.broadcast_to(q, (len(y), 11)); u = float(np.quantile(x, .9))
    base = metrics.trap_crps(qe, y).mean() + metrics.trap_twcrps(qe, y, u, "high").mean()
    for d in [-0.3, -0.08, -0.02, 0.02, 0.08, 0.3]:
        assert metrics.trap_crps(qe + d, y).mean() + \
            metrics.trap_twcrps(qe + d, y, u, "high").mean() > base
    s = -rng.lognormal(0, .6, 200000)
    qs = np.quantile(s, metrics.TAU); ys = rng.choice(s, 4000)
    qse = np.broadcast_to(qs, (len(ys), 11)); us = float(np.quantile(s, .1))
    base2 = metrics.trap_crps(qse, ys).mean() + metrics.trap_twcrps(qse, ys, us, "low").mean()
    for d in [-0.3, -0.08, -0.02, 0.02, 0.08, 0.3]:
        assert metrics.trap_crps(qse + d, ys).mean() + \
            metrics.trap_twcrps(qse + d, ys, us, "low").mean() > base2
    log("T3 trapezoid W (sum=1, w0=w10=0.0175, w5=0.25) & LogNormal-high / left-SLP-low "
        "strict propriety PASS")


def t4_zero_bias_physics():
    hub = core.DataHub()
    qn = torch.randn(3, hub.N, 24, 6, 11, device=core.DEV) * 2.0
    qp = core.quantile_phys(core.construct_q(qn), hub)
    assert float((qp[..., 1, :] > qp[..., 0, :] + 1e-5).float().mean()) == 0.0
    assert float((qp[..., 1:] - qp[..., :-1] < -1e-5).float().mean()) == 0.0
    assert float(qp[..., 4, :].min()) >= 0.0
    qn2 = torch.full((1, hub.N, 24, 6, 11), -8.0, device=core.DEV)
    assert float(core.quantile_phys(core.construct_q(qn2), hub)[..., 0, :].min()) < -20.0
    tmp = torch.tensor([20.0], device=core.DEV); dew = torch.tensor([20.0], device=core.DEV)
    proj = tmp - F.relu(tmp - dew)
    assert float((proj - dew).abs().max()) < 1e-6
    qstd = core.construct_q(qn)
    qraw = qstd * hub.std[None, :, None, :, None] + hub.mean[None, :, None, :, None]
    dew_raw = qraw[..., 1, :]
    sel = (dew_raw <= qraw[..., 0, :]) & ((qraw[..., 0, :] - dew_raw) < 1.5) & (dew_raw > 0)
    assert int(sel.sum()) > 100
    err = float((qp[..., 1, :] - dew_raw)[sel].abs().max())
    assert err < 1e-6, err
    log(f"T4 zero-bias thermo: ViolRate=0.000%, monotone 0 fail, WSPD>=0, TMP<0 allowed, "
        f"TMP==DEW==20 err={float((proj-dew).abs().max()):.2e}, near-sat err={err:.2e} PASS")


def t5_all_models_no_dead():
    hub = core.DataHub()
    b = hub.batch([hub.h_tr[0], hub.h_tr[100]])
    amp = torch.cuda.is_available()
    for kind in core.KINDS:
        m = core.build(kind, hub).to(core.DEV)
        m.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            loss = core.total_loss(m, hub, b, 0.25)
        assert torch.isfinite(loss), (kind, float(loss))
        loss.backward()
        dead = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
        assert not dead, (kind, dead[:8])
        m.zero_grad(set_to_none=True)
        log(f"  T5 {core.NAMES[kind]:<20s} loss={float(loss):.4f} dead=0")
        del m
        torch.cuda.empty_cache()
    layer = core.GraphLayer().to(core.DEV)
    h = torch.randn(1, hub.N, 80, device=core.DEV)
    o1 = layer(h, hub.est, hub.edge_index)
    o2 = layer(h, hub.est + 0.5, hub.edge_index)
    assert float((o1 - o2).abs().max()) > 1e-4
    log("T5 GraphLayer geometry sensitive (|dout|>1e-4) & all 9 models zero-dead PASS")


def t6_param_fairness():
    hub = core.DataHub()
    ps = {}
    for kind in core.KINDS:
        m = core.build(kind, hub)
        ps[core.NAMES[kind]] = sum(p.numel() for p in m.parameters()) / 1e3
        del m
    ratio = max(ps.values()) / min(ps.values())
    log("T6 params(k): " + ", ".join(f"{k}={v:.1f}" for k, v in ps.items()) + f" max/min={ratio:.3f}")
    bad = {k: v for k, v in ps.items() if not (400.0 <= v <= 600.0)}
    assert not bad, bad
    assert ratio <= 1.38, ratio
    log("T6 parameter fairness (all 400k-600k, max/min<=1.38) PASS")


def t7_snapshots_seasons():
    hub = core.DataHub()
    v = core.val_hs_uniform(hub)
    span = int(v[-1] - v[0])
    assert span > 6000 and len(v) >= 250
    src = inspect.getsource(core.train_model)
    assert "hs_all = hub.h_tr" in src and "hub.h_tr[::" not in src
    assert len(hub.h_tr) > 5000
    log(f"T7 full snapshots len(h_tr)={len(hub.h_tr)} (no [::2]); val uniform span={span}h PASS")


def t8_causal_24h():
    hub = core.DataHub()
    d = np.diff(np.asarray(hub.h_te))
    assert np.all(d >= 24), d.min()
    log(f"T8 h_te strict 24h step: min diff={int(d.min())}h PASS")


def t9_outage_partition():
    hub = core.DataHub()
    stress, healthy = core.outage_indices(hub)
    assert len(stress) == 30 and len(healthy) == 70
    assert len(np.intersect1d(stress, healthy)) == 0
    assert np.array_equal(np.sort(np.concatenate([stress, healthy])), np.arange(hub.N))
    S = len(hub.h_te)
    n_all, n_out, n_hea = S * hub.N, S * len(stress), S * len(healthy)
    assert (n_all, n_out, n_hea) == (72700, 21810, 50890), (n_all, n_out, n_hea)
    log(f"T9 outage partition: |Outage|={len(stress)} |Healthy|={len(healthy)} "
        f"disjoint & union=100; n_cells {n_all}/{n_out}/{n_hea} PASS")


def t10_time_order():
    """封死时序顺序丢失/置换不变 BUG：x 与时间倒序 x.flip(2) 输出必须显著不同。"""
    hub = core.DataHub()
    b = hub.batch([hub.h_tr[0], hub.h_tr[100]])
    amp = torch.cuda.is_available()
    for kind in core.KINDS:
        m = core.build(kind, hub).to(core.DEV)
        m.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            o1 = m(b["x"], b["ea"], hub, b["rel"]).float()
            o2 = m(b["x"].flip(2), b["ea"], hub, b["rel"]).float()
        diff = float((o1 - o2).abs().max())
        assert diff > 1e-2, (core.NAMES[kind], diff)
        log(f"  T10 {core.NAMES[kind]:<20s} |f(x)-f(x.flip_t)|max={diff:.4f}")
        del m
        torch.cuda.empty_cache()
    # 形状断言：STGCN t2 / GraphWaveNet res,skip 的输入必须是 [B*N, c, 48]
    cap = {}
    st = core.build("stgcn", hub).to(core.DEV); st.eval()
    hk = st.blocks[0]["t2"].register_forward_pre_hook(
        lambda mod, inp: cap.__setitem__("stgcn", tuple(inp[0].shape)))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        st(b["x"][:1], b["ea"][:1], hub, b["rel"][:1])
    hk.remove()
    assert cap["stgcn"] == (1 * hub.N, st.c, 48), cap
    gw = core.build("gwnet", hub).to(core.DEV); gw.eval()
    cap2 = {}
    h1 = gw.res[0].register_forward_pre_hook(lambda mod, inp: cap2.__setitem__("res", tuple(inp[0].shape)))
    h2 = gw.skip[0].register_forward_pre_hook(lambda mod, inp: cap2.__setitem__("skip", tuple(inp[0].shape)))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        gw(b["x"][:1], b["ea"][:1], hub, b["rel"][:1])
    h1.remove(); h2.remove()
    assert cap2["res"] == (hub.N, gw.c, 48) and cap2["skip"] == (hub.N, gw.c, 48), cap2
    log(f"T10 STGCN t2 / GWNet res,skip inputs = [B*N, c, 48] "
        f"(STGCN c={st.c}, GWNet c={gw.c}) PASS")


def t11_locrel_effective():
    """LocRel 无死路径：把某站 rel 1.0 -> 0.0，输出必须显著变化。"""
    hub = core.DataHub()
    b = hub.batch([hub.h_tr[0], hub.h_tr[500]])
    m = core.build("syn", hub).to(core.DEV)
    m.eval()
    amp = torch.cuda.is_available()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        o1 = m(b["x"], b["ea"], hub, b["rel"]).float()
        rel0 = b["rel"].clone()
        rel0[:, 5] = 0.0
        o2 = m(b["x"], b["ea"], hub, rel0).float()
    diff = float((o1 - o2).abs().max())
    assert diff > 1e-3, diff
    log(f"T11 LocRel source-reliability path active: |d out| max={diff:.4e} (>1e-3) PASS")


if __name__ == "__main__":
    t1_causal_poison()
    t2_stats_isolation()
    t3_properness()
    t4_zero_bias_physics()
    t5_all_models_no_dead()
    t6_param_fairness()
    t7_snapshots_seasons()
    t8_causal_24h()
    t9_outage_partition()
    t10_time_order()
    t11_locrel_effective()
    log("ALL 11 MANDATORY TESTS PASSED")
    os.makedirs(os.path.join(core.ROOT, "results"), exist_ok=True)
    with open(os.path.join(core.ROOT, "results", "tests_output.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")
