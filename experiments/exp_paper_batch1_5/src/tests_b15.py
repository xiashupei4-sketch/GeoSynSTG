# -*- coding: utf-8 -*-
"""批次1.5 十项强制断言（先过测试再开训）。"""
import os, sys, json, inspect, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn.functional as F

import discover
import core
import models_b15 as M
import propagation as P

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
OUT = []
SIX = ["norel", "locrel", "synrel", "s2t", "hdtts", "phy"]


def log(m):
    print(m, flush=True)
    OUT.append(str(m))


def fwd(model, hub, b):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16,
                                         enabled=torch.cuda.is_available()):
        return model(b["x"], b["ea"], hub, b["rel"]).float()


def t1_batch1_intact():
    ck = os.path.join(discover.BATCH1_DIR, "checkpoints", "*.pt")
    files = sorted(glob.glob(ck))
    man = [dict(name=os.path.basename(p), size=os.path.getsize(p),
                mtime=round(os.path.getmtime(p), 3)) for p in files]
    assert len(man) == 30, len(man)
    json.dump(man, open(os.path.join(RES, "b1_manifest.json"), "w"), indent=2)
    hub = core.DataHub()
    b = hub.batch([hub.h_te[0], hub.h_te[10]])
    m_old = core.build("syn", hub).to(core.DEV)
    m_old.load_state_dict(torch.load(os.path.join(discover.BATCH1_DIR, "checkpoints", "syn_42.pt"),
                                     map_location=core.DEV), strict=True)
    m_new = M.GeoSynSTGAbl(hub, True, True).to(core.DEV)
    m_new.load_state_dict(torch.load(os.path.join(discover.BATCH1_DIR, "checkpoints", "syn_42.pt"),
                                     map_location=core.DEV), strict=True)
    m_old.eval(); m_new.eval()
    with torch.no_grad():
        err = float((m_old(b["x"], b["ea"], hub, b["rel"]) -
                     m_new(b["x"], b["ea"], hub, b["rel"])).abs().max())
    assert err < 1e-6, err
    log(f"T1 batch1 intact: 30 ckpt manifest saved; DualRel strict-load bitwise err={err:.2e} PASS")


def t2_poison():
    hub = core.DataHub()
    h = [hub.h_te[0], hub.h_te[5]]
    b0 = hub.batch(h)
    for k in SIX:
        m = M.build_b15(k, hub).to(core.DEV); m.eval()
        with torch.no_grad():
            o0 = m(b0["x"], b0["ea"], hub, b0["rel"]).float()
        orig = hub.obs.clone()
        hub.obs[hub.mask <= 0.5] += 1e6
        b1 = hub.batch(h)
        assert torch.equal(b0["x"], b1["x"]), (k, "poison changed model input!")
        assert torch.equal(b0["rel"], b1["rel"])
        with torch.no_grad():
            d = float((m(b1["x"], b1["ea"], hub, b1["rel"]).float() - o0).abs().max())
        hub.obs.copy_(orig)
        # 输入逐比特一致；输出残差仅为 GPU 原子 scatter 的 1-ulp 舍入
        assert d < 1e-5, (k, d)
        del m; torch.cuda.empty_cache()
    log("T2 +1e6 poison: model input bitwise identical; output residual <1e-5 "
        "(1-ulp atomic scatter) PASS")


def t3_params():
    hub = core.DataHub()
    ps = {}
    for k in ["norel", "locrel", "synrel", "dualrel"]:
        m = M.build_b15(k, hub); ps[k] = sum(p.numel() for p in m.parameters()); del m
    assert len(set(ps.values())) == 1, ps
    q = {}
    for k in ["s2t", "hdtts", "phy"]:
        m = M.build_b15(k, hub); q[k] = sum(p.numel() for p in m.parameters()) / 1e3; del m
    assert all(400.0 <= v <= 650.0 for v in q.values()), q
    log(f"T3 params: 4 ablations identical={ps['norel']/1e3:.1f}k; "
        f"new baselines { {M.NAMES[k]: round(v,1) for k,v in q.items()} } in [400k,650k] PASS")


def t4_time_order():
    hub = core.DataHub()
    b = hub.batch([hub.h_tr[0], hub.h_tr[100]])
    for k in SIX:
        m = M.build_b15(k, hub).to(core.DEV); m.eval()
        o1 = fwd(m, hub, b)
        o2 = fwd(m, hub, {**b, "x": b["x"].flip(2)})
        d = float((o1 - o2).abs().max())
        assert d > 1e-2, (k, d)
        log(f"  T4 {M.NAMES[k]:<24s} |f(x)-f(flip_t)|={d:.4f}")
        del m; torch.cuda.empty_cache()
    log("T4 time-order sensitivity (>1e-2) PASS")


def t5_spatial_path():
    hub = core.DataHub()
    b = hub.batch([hub.h_tr[0], hub.h_tr[100]])
    for k in ["s2t", "hdtts", "phy"]:
        m = M.build_b15(k, hub).to(core.DEV); m.eval()
        o1 = fwd(m, hub, b)
        xb = b["x"].clone()
        g = torch.Generator(device=xb.device).manual_seed(0)
        xb[:, :10] = xb[:, :10] + torch.randn(xb[:, :10].shape, generator=g,
                                              device=xb.device, dtype=xb.dtype) * 0.5
        o2 = fwd(m, hub, {**b, "x": xb})
        d = float((o1[:, 10:] - o2[:, 10:]).abs().max())
        assert d > 1e-3, (k, d)
        log(f"  T5 {M.NAMES[k]:<24s} remote(90) change={d:.4f}")
        del m; torch.cuda.empty_cache()
    log("T5 spatial interaction non-dead (>1e-3) PASS")


def t6_rel_isolation():
    hub = core.DataHub()
    b = hub.batch([hub.h_te[0], hub.h_te[5]])
    b0 = {**b, "rel": torch.zeros_like(b["rel"])}
    sub = {**b, "rel": b["rel"].clone()}
    sub["rel"][:, 5] = 0.0

    def run(m, bb):
        with torch.no_grad():
            return m(bb["x"], bb["ea"], hub, bb["rel"]).float()
    # NoRel: 任意 rel 变化均不得影响输出（只允许数值舍入）
    m = M.build_b15("norel", hub).to(core.DEV); m.eval()
    d0 = float((run(m, b) - run(m, b0)).abs().max())
    d0s = float((run(m, b) - run(m, sub)).abs().max())
    assert d0 < 1e-6 and d0s < 1e-6, (d0, d0s)
    del m; torch.cuda.empty_cache()
    # 各分支输出级隔离（绕过门控衰减，直接检验路径是否真正生效）
    for k in ["locrel", "synrel", "dualrel"]:
        m = M.build_b15(k, hub).to(core.DEV); m.eval()
        with torch.no_grad():
            h0 = m.enc(b["x"].reshape(-1, 48, 16)).view(b["x"].shape[0], hub.N, m.d)
            h0 = h0 + m.last(b["x"][:, :, -1, :])
            loc = m.g2(m.g1(h0, b["ea"], hub.edge_index,
                            b["rel"] if k != "synrel" else None),
                       b["ea"], hub.edge_index, b["rel"] if k != "synrel" else None)
            loc_s = m.g2(m.g1(h0, b["ea"], hub.edge_index,
                              sub["rel"] if k != "synrel" else None),
                         b["ea"], hub.edge_index, sub["rel"] if k != "synrel" else None)
            sup = m.sup(h0, hub, b["rel"] if k != "locrel" else torch.ones_like(b["rel"]))
            sup_s = m.sup(h0, hub, sub["rel"] if k != "locrel" else torch.ones_like(sub["rel"]))
        dl = float((loc - loc_s).abs().max())
        dsv = float((sup - sup_s).abs().max())
        dz = float((run(m, b) - run(m, b0)).abs().max())
        ds = float((run(m, b) - run(m, sub)).abs().max())
        if k == "locrel":
            assert dl > 1e-3 and ds > 1e-3, (k, dl, ds)
        elif k == "synrel":
            assert dsv > 1e-3, (k, dsv)
            assert dz < 1e-3          # 全 0 偏置在 softmax 中严格抵消
        else:
            assert dl > 1e-3 and dsv > 1e-3 and ds > 1e-3, (k, dl, dsv, ds)
        log(f"  T6 {M.NAMES[k]:<24s} dLoc={dl:.4f} dSup={dsv:.4f} "
            f"final_all0={dz:.4f} final_sub={ds:.4f}")
        del m; torch.cuda.empty_cache()
    # 拓扑隔离：West25 断报 + 超节点分支置 0 -> ≥3hop 站点输出差严格为 0
    west = P.regional_blocks_25(hub)["West25"]
    clean = hub.batch([hub.h_te[0]])
    stress = hub.batch([hub.h_te[0]], stress=west)
    rings, _ = P.directed_hop_rings(hub, west)
    rem = rings["Healthy_Remote_ge3Hop"]
    m = M.build_b15("dualrel", hub).to(core.DEV); m.eval()
    orig_sup = m.sup.forward

    def zero_sup(h0, hub_, rel, ret_attn=False):
        z = torch.zeros_like(h0)
        return (z, None, None) if ret_attn else z

    m.sup.forward = zero_sup
    with torch.no_grad():
        oc = m(clean["x"], clean["ea"], hub, clean["rel"]).float()
        os_ = m(stress["x"], stress["ea"], hub, stress["rel"]).float()
    d = float((oc[:, rem] - os_[:, rem]).abs().max())
    m.sup.forward = orig_sup
    assert d < 1e-5, d
    log(f"T6 reliability isolation: NoRel rel<1e-6; Loc/Syn/Dual subset-rel>1e-3; "
        f"|remote({len(rem)}) stress-clean| with sup=0 = {d:.1e} (<1e-5) PASS")
    del m; torch.cuda.empty_cache()


def t7_ring_integrity():
    hub = core.DataHub()
    blocks = P.regional_blocks_25(hub)
    for nm, out in blocks.items():
        rings, dist = P.directed_hop_rings(hub, out)
        n0 = len(rings["Outage_0Hop"]); n1 = len(rings["Healthy_1Hop"])
        n3 = len(rings["Healthy_Remote_ge3Hop"])
        assert n0 == 25 and n1 >= 8 and n3 >= 15, (nm, n0, n1, n3)
        union = np.sort(np.concatenate([rings["Outage_0Hop"], rings["Healthy_1Hop"],
                                        rings["Healthy_2Hop"], rings["Healthy_Remote_ge3Hop"]]))
        assert np.array_equal(union, np.arange(hub.N))
        log(f"  T7 {nm}: 0hop={n0} 1hop={n1} 2hop={len(rings['Healthy_2Hop'])} >=3hop={n3}")
    log("T7 regional rings: 25 stations, 1hop>=8, remote>=15, disjoint union=100 PASS")


def t8_physics():
    hub = core.DataHub()
    b = hub.batch([hub.h_te[0], hub.h_te[7]])
    for k in SIX:
        m = M.build_b15(k, hub).to(core.DEV); m.eval()
        q = core.quantile_phys(core.construct_q(fwd(m, hub, b)), hub)
        viol = float((q[..., 1, :] > q[..., 0, :] + 1e-6).float().mean())
        mono = float((q[..., 1:] - q[..., :-1] < -1e-5).float().mean())
        assert viol == 0.0 and mono == 0.0 and float(q[..., 4, :].min()) >= 0.0, (k, viol, mono)
        del m; torch.cuda.empty_cache()
    log("T8 zero physics violation: ViolRate=0, monotone, WSPD>=0 PASS")


def t9_causal():
    hub = core.DataHub()
    assert np.all(np.diff(np.asarray(hub.h_te)) >= 24)
    assert "hub.obs_causal" in inspect.getsource(core.fixed_risk)
    assert "hub.obs[" not in inspect.getsource(core.fixed_risk)
    log("T9 causal: h_te 24h step; fixed_risk uses obs_causal only PASS")


def t10_train_only():
    hub = core.DataHub()
    df, used = P.spatial_lag_train_only(hub)
    tr = np.asarray(hub.is_train, bool)
    assert len(used) == int(tr.sum())
    assert int((~tr)[used].sum()) == 0
    assert df.corr_mean.notna().all()
    log(f"T10 motivation figure train-only: used_idx={len(used)} all in is_train, "
        f"test leakage=0 PASS")


if __name__ == "__main__":
    t1_batch1_intact()
    t2_poison()
    t3_params()
    t4_time_order()
    t5_spatial_path()
    t6_rel_isolation()
    t7_ring_integrity()
    t8_physics()
    t9_causal()
    t10_train_only()
    log("ALL 10 MANDATORY TESTS PASSED")
    with open(os.path.join(RES, "tests_output.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")
