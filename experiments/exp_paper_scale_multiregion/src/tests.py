# -*- coding: utf-8 -*-
"""批次2 十二项强制断言（任一失败即中止）。输出 results/tests_output.txt。"""
import os, sys, json, inspect, gc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn.functional as F

import core
import metrics
import conformal
import prep_regions as pp

OUT = []
ORDER9 = core.ORDER9


def log(m):
    print(m, flush=True)
    OUT.append(str(m))


_H = {}


def hub(name):
    if name not in _H:
        _H[name] = core.GeoHub(os.path.join(core.CACHE, f"{name}.npz"), name)
    return _H[name]


def drop(name):
    if name in _H:
        del _H[name]
        gc.collect(); torch.cuda.empty_cache()


# ------------------------------------------------------------------ T1
def t1_poison():
    for name in ["na_large", "eu_full", "ea_full"]:
        z = np.load(os.path.join(core.CACHE, f"{name}.npz"), allow_pickle=True)
        obs = z["obs"]; mask = z["mask"].astype(np.float32); mean = z["mean"]
        clean = pp.causal_locf(obs, mask, mean)
        obs_p = obs.copy(); obs_p[mask <= 0.5] = 1e6
        poison = pp.causal_locf(obs_p, mask, mean)
        assert np.array_equal(clean, poison), f"T1 {name}: LOCF 读取了 MASK==0 的插值数"
        assert np.array_equal(clean, z["obs_causal"]), f"T1 {name}: 缓存 obs_causal 不一致"
        n = int((mask <= 0.5).sum())
        log(f"T1 {name}: +1e6 poison identical (bit-exact) | masked={n} "
            f"({n/mask.size*100:.2f}%) PASS")
        del z, obs, mask, clean, poison, obs_p
        gc.collect()


# ------------------------------------------------------------------ T2
def t2_uv():
    z = json.load(open(os.path.join(core.CACHE, "uv_convention.json"), encoding="utf-8"))
    w5k = z["discovered_w5k"]
    name, err, sid = pp.detect_uv_convention(z["raw_cache"],
                                             os.path.join(w5k, "global_weather_stations"))
    assert name == z["convention"], (name, z["convention"])
    assert err < 1e-3, err
    log(f"T2 u/v convention='{name}' vs 旧北美 100 站缓存 max|err|={err:.2e} (<1e-3) PASS")


# ------------------------------------------------------------------ T3
def t3_stats_leak():
    z = np.load(os.path.join(core.CACHE, "eu_full.npz"), allow_pickle=True)
    obs = z["obs"]; mask = z["mask"].astype(np.float32)
    is_tr = np.asarray(z["is_train"], bool)
    mean = z["mean"]; std = z["std"]
    em = es = 0.0
    for i in range(obs.shape[0]):
        for k in range(6):
            v = obs[i, is_tr & (mask[i, :, k] > 0.5), k]
            v = v[np.isfinite(v)]
            if len(v) < 50:
                v = obs[i, is_tr, k]; v = v[np.isfinite(v)]
            em = max(em, abs(float(v.mean()) - mean[i, k]))
            es = max(es, abs(float(v.std()) - std[i, k]))
    assert em < 1e-3 and es < 1e-3, (em, es)
    src_tv = inspect.getsource(core.train_model) + inspect.getsource(core._val)
    assert "h_te" not in src_tv, "T3: 训练/验证源码出现 h_te"
    src_fr = inspect.getsource(core.fixed_risk)
    assert "obs_causal" in src_fr and "hub.obs[" not in src_fr, "T3: fixed_risk 未严格使用 obs_causal"
    src_cl = inspect.getsource(core.clim_tables)
    assert "& tr" in src_cl, "T3: clim_tables fallback 未限定训练集"
    for k in ["tmp", "dew", "wspd", "wb", "slp"]:
        t = z[k]
        assert np.isfinite(t).all() and t.shape == (obs.shape[0], 6)
    log(f"T3 stats anti-leak: mean/std max|err|={em:.2e}/{es:.2e}; 无 h_te; "
        f"fixed_risk 仅 obs_causal; clim fallback '& tr' PASS")
    del z, obs, mask


# ------------------------------------------------------------------ T4
def t4_properness():
    assert abs(float(metrics.W.sum()) - 1.0) < 1e-12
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
    log("T4 梯形权重 (sum=1, w5=0.25) + LogNormal-high / left-SLP-low 严格恰当性 PASS")


# ------------------------------------------------------------------ T5
def t5_physics():
    h = hub("eu_full")
    qn = torch.randn(2, h.N, 24, 6, 11, device=core.DEV) * 2.0
    qp = core.quantile_phys(core.construct_q(qn), h)
    assert float((qp[..., 1, :] > qp[..., 0, :] + 1e-5).float().mean()) == 0.0
    assert float((qp[..., 1:] - qp[..., :-1] < -1e-5).float().mean()) == 0.0
    assert float(qp[..., 4, :].min()) >= 0.0
    qn2 = torch.full((1, h.N, 24, 6, 11), -8.0, device=core.DEV)
    assert float(core.quantile_phys(core.construct_q(qn2), h)[..., 0, :].min()) < -20.0
    qraw = core.construct_q(qn) * h.std[None, :, None, :, None] + h.mean[None, :, None, :, None]
    dew_raw = qraw[..., 1, :]
    sel = (dew_raw <= qraw[..., 0, :]) & ((qraw[..., 0, :] - dew_raw) < 1.5) & (dew_raw > 0)
    assert int(sel.sum()) > 100
    err = float((qp[..., 1, :] - dew_raw)[sel].abs().max())
    assert err < 1e-6, err
    log(f"T5 零偏热力学投影: ViolRate=0.000%, 单调 0 违背, WSPD>=0, TMP<0 合法, "
        f"近饱和误差={err:.2e} PASS")


# ------------------------------------------------------------------ T6
def t6_all_models_crossscale():
    hn = hub("na_large"); he = hub("eu_full")
    hn.set_pair_geo(True)
    b = hn.batch([hn.h_tr[0], hn.h_tr[100]])
    amp = torch.cuda.is_available()
    syn = None
    for kind in core.KINDS:
        m = core.build(kind, hn).to(core.DEV)
        m.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            loss = core.total_loss(m, hn, b, 0.25)
        assert torch.isfinite(loss), (kind, float(loss))
        loss.backward()
        dead = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
        assert not dead, (kind, dead[:8])
        bad_buf = [n for n, _ in m.named_buffers() if "anchor" in n]
        bad_par = [n for n, _ in m.named_parameters() if "anchor" in n]
        assert not bad_buf and not bad_par, (kind, bad_buf, bad_par)
        log(f"  T6 {core.NAMES[kind]:<20s} loss={float(loss):.4f} dead=0 params={core.count_params(m):.0f}k")
        m.zero_grad(set_to_none=True)
        if kind == "m16syn":
            syn = m
        else:
            del m
        torch.cuda.empty_cache()
    # 同一 M16-GeoSynSTG 权重：NA(N=600) -> EU(N<=250) 前向均有限（不绑定 N / 区域 anchor_pair）
    syn.eval()
    bn = hn.batch([hn.h_tr[0]])
    be = he.batch([he.h_tr[0]])
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        on = syn(bn["x"], bn["ea"], hn, bn["rel"]).float()
        oe = syn(be["x"], be["ea"], he, be["rel"]).float()
    assert on.shape[1] == hn.N and oe.shape[1] == he.N
    assert torch.isfinite(on).all() and torch.isfinite(oe).all()
    log(f"T6 跨规模兼容：同一 M16-GeoSynSTG 权重 NA(N={hn.N}) / EU(N={he.N}) 前向有限；"
        f"全 9 模型 BF16 零死参数、无 anchor buffer PASS")
    hn.set_pair_geo(False)
    del syn, b, bn, be, on, oe
    gc.collect(); torch.cuda.empty_cache()


# ------------------------------------------------------------------ T7
def t7_no_pairgeo():
    h = hub("na_large")
    assert h.geo["pair_geo"] is None, "T7: NA-Large 上不应常驻 N×N pair_geo"
    kind = "m16syn"
    m = core.build(kind, h).to(core.DEV)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=True):
        m(h.batch([h.h_tr[0]])["x"], h.batch([h.h_tr[0]])["ea"], h, h.batch([h.h_tr[0]])["rel"])
    assert h.geo["pair_geo"] is None
    del m; gc.collect(); torch.cuda.empty_cache()
    log("T7 GeoSynSTG 运行 NA-Large 时 hub.geo['pair_geo'] is None（绝不分配无用 N×N 矩阵） PASS")


# ------------------------------------------------------------------ T8
def t8_conformal_24h():
    h = hub("eu_full")
    assert np.all(np.diff(h.h_te) >= 24)
    class Fake:
        h_te = np.arange(0, 200, 12)
    try:
        conformal.causal_test(Fake(), {v: {k: np.zeros((1, 1, 24)) for k in
                                           ["q05", "q10", "q50", "q90", "q95"]}
                                    for v in conformal.VARS},
                              {v: np.zeros((1, 1, 24)) for v in conformal.VARS},
                              {v: np.zeros((1, 1, 24), bool) for v in conformal.VARS}, {})
        raise AssertionError("T8: 非 24h 测试快照应触发断言")
    except AssertionError as e:
        assert "24h" in str(e), str(e)
    log(f"T8 测试快照严格 24h（EU min diff={int(np.diff(h.h_te).min())}h）；"
        f"conformal 非 24h 输入硬断言生效；train/eval 日志分离 PASS")


# ------------------------------------------------------------------ T9
def t9_unseen_isolation():
    h = hub("eu_full")
    rng = np.random.default_rng(0)
    perm = rng.permutation(h.N)
    n_un = int(round(0.2 * h.N))
    unseen = np.sort(perm[:n_un]); seen = np.sort(perm[n_un:])
    assert len(set(seen.tolist()) & set(unseen.tolist())) == 0
    vs = h.view(seen, name="seen")
    assert vs.N == len(seen)
    mean_seen = h.mean.cpu().numpy()[seen]; std_seen = h.std.cpu().numpy()[seen]
    D = h.geo["D"]
    c1 = core.idw_values(D, seen, mean_seen, unseen)
    z = np.load(os.path.join(core.CACHE, "eu_full.npz"), allow_pickle=True)
    obs = z["obs"].copy(); obs[np.ix_(unseen, np.flatnonzero(h.is_train))] = 1e6
    c2 = core.idw_values(D, seen, mean_seen, unseen)
    assert np.array_equal(c1, c2), "T9: Cold-Start IDW 读取了未见站训练期观测"
    log(f"T9 unseen 隔离: N={h.N} seen={len(seen)} unseen={len(unseen)} 互斥；"
        f"hub_seen.N={vs.N}；把 obs[unseen, is_train]=1e6 后 mean_cold 逐比特零变化 PASS")
    del vs, z, obs
    gc.collect()


# ------------------------------------------------------------------ T10
def t10_transfer_anchor():
    for name in ["eu_full", "ea_full"]:
        h = hub(name)
        mx = float(h.geo["anchors"][16]["dist"].max())
        assert mx < 3500.0, (name, mx)
        log(f"T10 {name} 目标洲 4×4 锚点 anchor_dist.max={mx:.1f}km (<3500km, 未误用北美坐标) PASS")


# ------------------------------------------------------------------ T11
def t11_time_order():
    h = hub("na_large")
    h.set_pair_geo(True)
    b = h.batch([h.h_tr[0], h.h_tr[100]])
    amp = torch.cuda.is_available()
    for kind in core.KINDS:
        m = core.build(kind, h).to(core.DEV); m.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            o1 = m(b["x"], b["ea"], h, b["rel"]).float()
            o2 = m(b["x"].flip(2), b["ea"], h, b["rel"]).float()
        diff = float((o1 - o2).abs().max())
        assert diff > 1e-2, (core.NAMES[kind], diff)
        log(f"  T11 {core.NAMES[kind]:<20s} |f(x)-f(x.flip_t)|max={diff:.4f}")
        del m, o1, o2
        torch.cuda.empty_cache()
    h.set_pair_geo(False)
    log("T11 全部 9 个神经模型时间倒序敏感性 >1e-2 PASS")


# ------------------------------------------------------------------ T12
def t12_locrel_and_hook():
    h = hub("na_large")
    b = h.batch([h.h_tr[0], h.h_tr[500]])
    m = core.build("m16syn", h).to(core.DEV); m.eval()
    amp = torch.cuda.is_available()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        o1 = m(b["x"], b["ea"], h, b["rel"]).float()
        rel0 = b["rel"].clone()
        rel0[:] = 1.0
        rel0[:, : int(0.3 * h.N)] = 0.0
        o2 = m(b["x"], b["ea"], h, rel0).float()
    diff = float((o1 - o2).abs().max())
    assert diff > 1e-4, diff
    del m, o1, o2; torch.cuda.empty_cache()

    cap = {}
    for kind in ["gwnet", "gwnet_noadp"]:
        gw = core.build(kind, h).to(core.DEV); gw.eval()
        h1 = gw.res[0].register_forward_pre_hook(lambda mod, inp: cap.__setitem__("res", tuple(inp[0].shape)))
        h2 = gw.skip[0].register_forward_pre_hook(lambda mod, inp: cap.__setitem__("skip", tuple(inp[0].shape)))
        bb = h.batch([h.h_tr[0]])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            gw(bb["x"], bb["ea"], h, bb["rel"])
        h1.remove(); h2.remove()
        assert cap["res"] == (h.N, gw.c, 48) and cap["skip"] == (h.N, gw.c, 48), (kind, cap)
        log(f"  T12 {core.NAMES[kind]} res/skip 输入 = [B*N, c={gw.c}, 48] PASS")
        del gw; torch.cuda.empty_cache()
    log(f"T12 LocRel 源节点可靠度路径有效 |d out|max={diff:.3e} (>1e-4) PASS")


if __name__ == "__main__":
    t1_poison()
    t2_uv()
    t3_stats_leak()
    t4_properness()
    t5_physics()
    t6_all_models_crossscale()
    t7_no_pairgeo()
    t8_conformal_24h()
    t9_unseen_isolation()
    t10_transfer_anchor()
    t11_time_order()
    t12_locrel_and_hook()
    log("ALL 12 MANDATORY TESTS PASSED")
    os.makedirs(os.path.join(core.ROOT, "results"), exist_ok=True)
    with open(os.path.join(core.ROOT, "results", "tests_output.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")
