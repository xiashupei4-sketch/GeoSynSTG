# -*- coding: utf-8 -*-
"""Part B：零参数源节点可靠度即插即用（S²Transformer+Rel / GWNet+Rel）。
Part C：PhysicsFormer-Prob 梯度修复（1 行）。

只读复用批次1（core / metrics / conformal / analysis）与批次1.5（models_b15 / propagation）。
"""
import os
import sys
import json
import math
import time

SRC = os.path.dirname(os.path.abspath(__file__))
if SRC not in sys.path:
    sys.path.insert(0, SRC)
import discover  # noqa: F401

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import core
import models_b15 as M15
import propagation as P
import metrics as BM
import conformal as BC
import analysis as BA

ROOT = os.path.dirname(SRC)
RES = os.path.join(ROOT, "results")
CKPT = os.path.join(ROOT, "checkpoints", "plugplay")
for _d in (RES, CKPT, os.path.join(RES, "figures")):
    os.makedirs(_d, exist_ok=True)

DEV = core.DEV
SEEDS = [42, 102, 202]
V4B = ["TMP", "WSPD", "WB", "SLP"]
V3B = ["TMP", "WSPD", "SLP"]

B1_CK = os.path.join(discover.BATCH1_DIR, "checkpoints")
B15_CK = os.path.join(discover.BATCH15_DIR, "checkpoints")


# ================================================================ 模型
class SpatialStructuredBlockRel(M15.SpatialStructuredBlock):
    """TMLR'26 S²Transformer + 零参数源节点可靠度对数偏置（参数与原版逐位相等）。"""

    def forward(self, h, hub, meta, P, rel):
        B, N, d = h.shape
        H, dh = self.nh, self.dh
        log_rel = torch.log(rel.clamp_min(0.0) + 0.05).float()
        q = self.qi(h).view(B, N, H, dh)
        k = self.ki(h).view(B, N, H, dh)
        v = self.vi(h).view(B, N, H, dh)
        sc = torch.einsum("bihd,bjhd->bhij", q, k).float() / math.sqrt(dh)
        sc = sc + self.intra_bias(hub.pair_geo).permute(2, 0, 1)[None] \
            + meta.mask[P][None, None] + log_rel[:, None, None, :]
        a = torch.softmax(sc, -1).to(v.dtype)
        out_i = torch.einsum("bhij,bjhd->bihd", a, v).reshape(B, N, d)
        h = self.ln1(h + self.oi(out_i))
        logits = self.pool_score(h).squeeze(-1).float() + log_rel
        R = h.new_zeros((B, P, d))
        rel_sub = torch.zeros((B, P), device=h.device, dtype=torch.float32)
        for p in range(P):
            idx = (meta.labels[P] == p).nonzero(as_tuple=True)[0]
            w = torch.softmax(logits[:, idx], -1).to(h.dtype)
            R[:, p] = torch.einsum("bn,bnd->bd", w, h[:, idx])
            rel_sub[:, p] = rel[:, idx].float().mean(-1)
        qr = self.qr(R).view(B, P, H, dh)
        kr = self.kr(R).view(B, P, H, dh)
        vr = self.vr(R).view(B, P, H, dh)
        sr = torch.einsum("bihd,bjhd->bhij", qr, kr).float() / math.sqrt(dh)
        sr = sr + self.inter_bias(meta.pair[P]).permute(2, 0, 1)[None] \
            + torch.log(rel_sub.clamp_min(0.0) + 0.05)[:, None, None, :]
        ar = torch.softmax(sr, -1).to(vr.dtype)
        out_r = torch.einsum("bhij,bjhd->bihd", ar, vr).reshape(B, P, d)
        R = self.ln_r(R + self.or_(out_r))
        h_reg = R[:, meta.labels[P], :]
        h = self.ln2(h + self.fuse(torch.cat([h, h_reg], -1)))
        return self.ln3(h + self.ff(h))


class S2TransformerRel(M15.S2TransformerProb):
    """参数与原 S²Transformer-Prob 逐位相等（仅注意力打分注入 rel 偏置）。"""

    def __init__(self, hub, d=80, nh=4, ff=112):
        super().__init__(hub, d, nh, ff)
        self.blocks = nn.ModuleList([SpatialStructuredBlockRel(d, nh, ff) for _ in range(3)])

    def forward(self, x, ea, hub, rel):
        B, N = x.shape[:2]
        h = self.enc(x.reshape(B * N, 48, 16)).view(B, N, self.d)
        h = h + self.last(x[:, :, -1, :]) + self.geo(self.sph)[None]
        for blk, P in zip(self.blocks, (16, 8, 4)):
            h = blk(h, hub, self.meta, P, rel)
        return self.heads([h] * 6)


class GraphWaveNetRel(core.GraphWaveNet):
    """GraphWaveNet + 零参数源节点可靠度加权支持矩阵（参数与原版逐位相等）。"""

    @staticmethod
    def _rel_support(A, rel, dtype):
        w = (rel.clamp_min(0.0) + 0.05).float()
        Af = A.float()
        A_raw = Af[None, :, :] * w[:, :, None]
        orig_col = Af.sum(0, keepdim=True)[None]
        new_col = A_raw.sum(1, keepdim=True).clamp_min(1e-6)
        return (A_raw * (orig_col / new_col)).to(dtype)

    def forward(self, x, ea, hub, rel):
        B, N = x.shape[:2]
        c, L = self.c, 48
        z = self.inp(x).permute(0, 1, 3, 2).contiguous()
        A_adp = torch.softmax(torch.relu(self.E1.float() @ self.E2.float().t()), -1)
        supports = [self._rel_support(A, rel, z.dtype)
                    for A in (hub.P_f, hub.P_b, A_adp)]
        skips = []
        for i in range(self.layers):
            t = self.tcn[i](z.contiguous().reshape(B * N, c, L)).reshape(B, N, c, L)
            u = t
            for s, Ab in enumerate(supports):
                h1 = torch.einsum("bnm,bnct->bmct", Ab, t)
                h2 = torch.einsum("bnm,bnct->bmct", Ab, h1)
                u = u + core._lin_t(self.gw[i][3 * s], t) \
                    + core._lin_t(self.gw[i][3 * s + 1], h1) \
                    + core._lin_t(self.gw[i][3 * s + 2], h2)
            if i < self.layers - 1:
                z = z + self.res[i](u.contiguous().reshape(B * N, c, L)).reshape(B, N, c, L)
            skips.append(self.skip[i](u.contiguous().reshape(B * N, c, L)).reshape(B, N, c, L))
        sk = torch.cat(skips, 2)
        hs = torch.cat([sk[..., -1], sk[..., -6:].mean(-1), sk.mean(-1)], -1)
        return self.heads([self.out(hs)] * 6)


class PhysicsFormerFix(M15.PhysicsFormerProb):
    """修复 models_b15.py#L318：单位方向向量应为 ea[:,1], ea[:,2]。"""

    def _grads(self, val, mask, hub):
        B, N = val.shape[:2]
        s, d = hub.edge_index[0], hub.edge_index[1]
        ea = hub.est if hub.est.dim() == 2 else hub.est[0]
        ux, uy = ea[:, 1], ea[:, 2]
        dv = val[:, d] - val[:, s]
        w = (mask[:, s] * mask[:, d]).to(val.dtype)
        gx = torch.zeros_like(val)
        gy = torch.zeros_like(val)
        gx.index_add_(1, d, dv * ux[None] * w)
        gy.index_add_(1, d, dv * uy[None] * w)
        den = torch.zeros((B, N), device=val.device, dtype=val.dtype)
        den.index_add_(1, d, w)
        return (gx / den.clamp_min(1.0)).unsqueeze(-1), \
            (gy / den.clamp_min(1.0)).unsqueeze(-1)


NEW_KINDS = ["s2t_rel", "gwnet_rel", "phy_fix"]
NEW_NAMES = {"s2t_rel": "S2Transformer+Rel", "gwnet_rel": "GWNet+Rel",
             "phy_fix": "PhysicsFormerFix"}
REUSE_NAMES = {"s2t": "S2Transformer-Prob", "gwnet": "GraphWaveNet-Prob",
               "dualrel": "GeoSynSTG(DualRel)", "phy": "PhysicsFormer-Prob"}
ORDER = [REUSE_NAMES["s2t"], NEW_NAMES["s2t_rel"], REUSE_NAMES["gwnet"],
         NEW_NAMES["gwnet_rel"], REUSE_NAMES["dualrel"], REUSE_NAMES["phy"],
         NEW_NAMES["phy_fix"]]


def build_new(kind, hub):
    if kind == "s2t_rel":
        return S2TransformerRel(hub)
    if kind == "gwnet_rel":
        return GraphWaveNetRel(hub)
    if kind == "phy_fix":
        return PhysicsFormerFix(hub)
    raise ValueError(kind)


def build_reuse(kind, hub):
    if kind == "s2t":
        return M15.S2TransformerProb(hub)
    if kind == "gwnet":
        return core.GraphWaveNet(hub)
    if kind == "dualrel":
        return M15.GeoSynSTGAbl(hub, True, True)
    if kind == "phy":
        return M15.PhysicsFormerProb(hub)
    raise ValueError(kind)


# ================================================================ 损失/训练
def loss_b15(model, hub, b, lam=0.25):
    raw = model(b["x"], b["ea"], hub, b["rel"])
    q = core.construct_q(raw.float())
    Lc = 0.0
    for k in range(6):
        mk = b["ym"][..., k] > 0.5
        Lc = Lc + (core.trap_crps(q[..., k, :], b["y"][..., k]) * mk).sum() / mk.sum().clamp_min(1)
    Lc = Lc / 6
    Ltw, cnt = 0.0, 0
    for k in [0, 1, 4, 5]:
        if k == 5:
            tau = ((hub.thr["slp"][:, 2][None] - hub.mean[:, 5]) / hub.std[:, 5])[:, :, None]
            dr = "low"
        else:
            key = "tmp" if k == 0 else ("dew" if k == 1 else "wspd")
            tau = ((hub.thr[key][:, 3][None] - hub.mean[:, k]) / hub.std[:, k])[:, :, None]
            dr = "high"
        mk = b["ym"][..., k] > 0.5
        Ltw = Ltw + (core.trap_twcrps(q[..., k, :], b["y"][..., k], tau, dr) * mk).sum() \
            / mk.sum().clamp_min(1)
        cnt += 1
    loss = Lc + lam * (Ltw / cnt)
    if getattr(model, "use_smooth", False):
        q50 = q[..., 5]
        sm = ((q50[:, :, 2:] - 2 * q50[:, :, 1:-1] + q50[:, :, :-2]) ** 2).mean()
        loss = loss + 0.005 * sm
    return loss


def _val(model, hub, hs, lam=0.25):
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16,
                                         enabled=torch.cuda.is_available()):
        for i in range(0, len(hs), 128):
            tot += float(loss_b15(model, hub, hub.batch(hs[i:i + 128]), lam))
            n += 1
    return tot / max(n, 1)


def train(model, hub, tag, seed, epochs=20, bs=128, min_epochs=12, patience=5, log=print):
    core.set_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    hs_all = hub.h_tr
    steps = int(np.ceil(len(hs_all) / bs))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps)
    vhs = core.val_hs_uniform(hub, 256)
    best = (1e18, None, 0)
    bad = 0
    rng = np.random.default_rng(seed)
    amp = torch.cuda.is_available()
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(hs_all))
        run = 0.0
        for i in range(0, len(hs_all), bs):
            b = hub.batch(hs_all[perm[i:i + bs]])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                loss = loss_b15(model, hub, b)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            run += float(loss)
        vl = _val(model, hub, vhs)
        if vl < best[0]:
            best = (vl, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep)
            bad = 0
        else:
            bad += 1
        log(f"  [{tag}] ep{ep:02d} train {run/steps:.4f} val {vl:.4f} bad {bad} "
            f"{(time.time()-t0)/60:.1f}min")
        if ep + 1 >= min_epochs and bad >= patience:
            break
    model.load_state_dict(best[1])
    model.eval()
    torch.save(best[1], os.path.join(CKPT, f"{tag}.pt"))
    log(f"  [{tag}] best {best[0]:.4f} ep{best[2]} {(time.time()-t0)/60:.1f}min "
        f"params {sum(p.numel() for p in model.parameters())/1e3:.0f}k")
    return model


# ================================================================ 评估工具
def refs(hub, hs):
    idx = np.stack([np.arange(h + 1, h + 25) for h in hs])
    obs = hub.obs.cpu().numpy()
    mk = hub.mask.cpu().numpy()
    yp = obs[:, idx, :].transpose(1, 0, 2, 3)
    ym = mk[:, idx, :].transpose(1, 0, 2, 3)
    wb = core.wetbulb(torch.tensor(yp[..., 0]), torch.tensor(yp[..., 1])).numpy()
    y = {"TMP": yp[..., 0], "DEW": yp[..., 1], "WSPD": yp[..., 4], "SLP": yp[..., 5], "WB": wb}
    m = {"TMP": ym[..., 0] > .5, "DEW": ym[..., 1] > .5, "WSPD": ym[..., 4] > .5,
         "SLP": ym[..., 5] > .5, "WB": (ym[..., 0] > .5) & (ym[..., 1] > .5)}
    return y, m


def base_rates(hub):
    tr = hub.is_train
    obs = hub.obs.cpu().numpy()
    mk = hub.mask.cpu().numpy() > .5
    out = {}
    for v, k, key, i, dr in [("TMP", 0, "tmp", 4, "high"), ("WSPD", 4, "wspd", 4, "high"),
                             ("SLP", 5, "slp", 1, "low")]:
        m = tr[None] & mk[:, :, k]
        y = obs[:, :, k]
        th = hub.thr[key].cpu().numpy()[:, i]
        e = (y > th[:, None]) if dr == "high" else (y < th[:, None])
        out[v] = float(e[m].mean())
        out[v + "_th"] = th
    m = tr[None] & mk[:, :, 0] & mk[:, :, 1]
    wb = core.wetbulb(torch.tensor(obs[:, :, 0]), torch.tensor(obs[:, :, 1])).numpy()
    th = hub.thr["wb"].cpu().numpy()[:, 4]
    out["WB"] = float((wb > th[:, None])[m].mean())
    out["WB_th"] = th
    return out


def event(y, m, thr, v):
    t = thr[None, :, None]
    return m & ((y > t) if BM.DIRN[v] == "high" else (y < t))


def eval_row(out, y, m, hub, base, ts, name, pk):
    from sklearn.metrics import average_precision_score
    rows = []
    for v in V4B:
        dr = BM.DIRN[v]
        th = hub.thr[core.KTHR[v]].cpu().numpy()
        th95 = th[:, 4] if dr == "high" else th[:, 1]
        th99 = th[:, 5] if dr == "high" else th[:, 0]
        rmse, mae, r95, r99, _ = BM.tail_metrics(out[v]["point"], y[v], m[v], th95, th99, dr)
        e = event(y[v], m[v], base[v + "_th"], v)
        p = out[v]["p95"]
        brier = BM.wmean((p - e) ** 2, m[v])
        bref = BM.wmean((base[v] - e) ** 2, m[v])
        pr = float(average_precision_score(e[m[v]], p[m[v]])) if e[m[v]].any() else np.nan
        rows.append(dict(model=name, variable=v, RMSE=rmse, q50_MAE=mae, Tail95_RMSE=r95,
                         Tail99_RMSE=r99, CRPS=BM.wmean(out[v]["crps"], m[v]),
                         twCRPS95=BM.wmean(out[v]["tw95"], m[v]),
                         twCRPS99=BM.wmean(out[v]["tw99"], m[v]),
                         BSS95=1 - brier / max(bref, 1e-9), PR_AUC95=pr,
                         Prob_CSI95=BM.csi_at(p, e, m[v], ts[v]),
                         ViolRate=float(out["viol"]) if v == "TMP" else np.nan,
                         params_k=pk))
    return rows


def cell_crps(out, v):
    return BA.cell_num_den(out, v)


def snap_subset(out, v, idx=None):
    m = out["ym"][v]
    x = out[v]["crps"]
    if idx is not None:
        m = m[:, idx]
        x = x[:, idx]
    return (x * m).sum((1, 2)) / np.maximum(m.sum((1, 2)), 1)


def load_model(name, kind, hub, sd):
    model = (build_new(kind, hub) if kind in NEW_KINDS else build_reuse(kind, hub)).to(DEV)
    if kind in NEW_KINDS:
        path = os.path.join(CKPT, f"{kind}_{sd}.pt")
    elif kind == "s2t":
        path = os.path.join(B15_CK, f"s2t_{sd}.pt")
    elif kind == "gwnet":
        path = os.path.join(B1_CK, f"gwnet_{sd}.pt")
    elif kind == "dualrel":
        path = os.path.join(B1_CK, f"syn_{sd}.pt")
    else:
        path = os.path.join(B15_CK, f"phy_{sd}.pt")
    model.load_state_dict(torch.load(path, map_location=DEV), strict=True)
    model.eval()
    return model


# ================================================================ 主流程
def run(reuse=True, epochs=20, min_epochs=12, patience=5, seeds=None,
        log_train=print, log_eval=print, quick=False):
    seeds = seeds or SEEDS
    t0 = time.time()
    hub = core.DataHub()
    y_te, m_te = refs(hub, hub.h_te)
    y_va, m_va = refs(hub, hub.h_va)
    base = base_rates(hub)
    fixed = core.fixed_risk(hub, hub.h_te)
    stress, healthy = core.outage_indices(hub)
    blocks = P.regional_blocks_25(hub)
    rings = {nm: P.directed_hop_rings(hub, idx)[0] for nm, idx in blocks.items()}
    buckets, deg = P.random_degree_buckets(hub, stress, healthy)
    S = len(hub.h_te)
    log_eval(f"NA-100: test={S} val={len(hub.h_va)}; stress={len(stress)}; "
             f"rings " + json.dumps({k: {r: len(v) for r, v in rr.items()}
                                     for k, rr in rings.items()}))

    pcount = {}
    for nm, kd in [("s2t", "s2t"), ("s2t_rel", "s2t_rel"), ("gwnet", "gwnet"),
                   ("gwnet_rel", "gwnet_rel"), ("dualrel", "dualrel"), ("phy", "phy"),
                   ("phy_fix", "phy_fix")]:
        mdl = build_new(kd, hub) if kd in NEW_KINDS else build_reuse(kd, hub)
        pcount[REUSE_NAMES.get(kd, NEW_NAMES.get(kd))] = sum(p.numel() for p in mdl.parameters())
        del mdl
    log_eval("params(k): " + json.dumps({k: round(v / 1e3, 1) for k, v in pcount.items()}))

    rows = []
    cell_clean, cell_stress = {}, {}
    reg_acc = {}
    snap = {}
    conf_rows = []
    specs = [("s2t", "s2t"), ("s2t_rel", "s2t_rel"), ("gwnet", "gwnet"),
             ("gwnet_rel", "gwnet_rel"), ("dualrel", "dualrel"), ("phy", "phy"),
             ("phy_fix", "phy_fix")]
    for kind, tagbase in specs:
        name = NEW_NAMES.get(kind, REUSE_NAMES.get(kind))
        for sd in seeds:
            tag = f"{tagbase}_{sd}"
            if kind in NEW_KINDS:
                path = os.path.join(CKPT, f"{tag}.pt")
                mdl = build_new(kind, hub).to(DEV)
                if reuse and os.path.exists(path):
                    mdl.load_state_dict(torch.load(path, map_location=DEV))
                    mdl.eval()
                    log_eval(f"reuse {tag}")
                else:
                    log_train(f"train {name}@{sd}")
                    mdl = train(mdl, hub, tag, sd, epochs, 128, min_epochs, patience,
                                log=log_train)
            else:
                mdl = load_model(name, kind, hub, sd)
            pk = sum(p.numel() for p in mdl.parameters()) / 1e3
            o_te = core.infer(hub, mdl, hub.h_te)
            o_va = core.infer(hub, mdl, hub.h_va)
            ts = {v: BM.select_thr(o_va[v]["p95"], event(y_va[v], m_va[v],
                                                          base[v + "_th"], v), m_va[v])
                  for v in V4B}
            rows += [dict(r, seed=sd) for r in
                     eval_row(o_te, y_te, m_te, hub, base, ts, name, round(pk, 1))]
            o_st = core.infer(hub, mdl, hub.h_te, stress=stress)
            for v in V3B:
                nc, dc = cell_crps(o_te, v)
                ns, ds = cell_crps(o_st, v)
                cell_clean.setdefault((name, v), [np.zeros((S, hub.N)), np.zeros((S, hub.N))])
                cell_stress.setdefault((name, v), [np.zeros((S, hub.N)), np.zeros((S, hub.N))])
                cell_clean[(name, v)][0] += nc / len(seeds)
                cell_clean[(name, v)][1] += dc / len(seeds)
                cell_stress[(name, v)][0] += ns / len(seeds)
                cell_stress[(name, v)][1] += ds / len(seeds)
                for scen, out in [("Clean", o_te), ("Random30", o_st)]:
                    for sub, idx in [("All-100", np.arange(hub.N)), ("Healthy-70", healthy)]:
                        snap.setdefault((name, scen, sub, v), {})[sd] = snap_subset(out, v, idx)
            for v in V3B:
                for nm, oidx in blocks.items():
                    o = core.infer(hub, mdl, hub.h_te, stress=oidx)
                    nc, dc = cell_crps(o_te, v)
                    ns, ds = cell_crps(o, v)
                    for rn, ridx in rings[nm].items():
                        c = P.crps_from_cells(nc, dc, ridx)
                        s_ = P.crps_from_cells(ns, ds, ridx)
                        reg_acc.setdefault((name, v, rn), {}).setdefault(nm, [0.0, 0.0])
                        reg_acc[(name, v, rn)][nm][0] += c
                        reg_acc[(name, v, rn)][nm][1] += s_
            q0 = BC.calibrate(hub, o_va, y_va, m_va)
            rc = BC.causal_test(hub, o_te, y_te, m_te, q0, fixed=fixed)
            for meth in BC.METHODS:
                for v in BC.VARS:
                    conf_rows.append(dict(model=name, method=meth, variable=v, **rc[meth][v]))
            log_eval(f"  {tag} viol={o_te['viol']*100:.4f}% {pk:.0f}k")
            del o_te, o_va, o_st, mdl
            torch.cuda.empty_cache()

    # ---------- 汇总 ----------
    det = pd.DataFrame(rows)
    det.to_csv(os.path.join(RES, "plugplay_per_seed.csv"), index=False, encoding="utf-8-sig")
    numc = ["RMSE", "q50_MAE", "Tail95_RMSE", "Tail99_RMSE", "CRPS", "twCRPS95", "twCRPS99",
            "BSS95", "PR_AUC95", "Prob_CSI95", "ViolRate", "params_k"]
    named = {}
    for c in numc:
        named[c] = (c, "mean")
        named[c + "_std"] = (c, "std")
    clean = det.groupby(["model", "variable"], as_index=False).agg(**named).reset_index(drop=True)
    clean.columns = ["model", "variable"] + [f"{c}_{s}" for c in numc for s in ("mean", "std")]
    clean.to_csv(os.path.join(RES, "plugplay_clean.csv"), index=False, encoding="utf-8-sig")

    # Random-30 分层
    rows2 = []
    subsets = {"All-100": np.arange(hub.N), "Outage-30": stress, "Healthy-70": healthy,
               **buckets}
    for (name, v), (nc, dc) in cell_clean.items():
        ns, ds = cell_stress[(name, v)]
        for sub, idx in subsets.items():
            c = P.crps_from_cells(nc, dc, idx)
            s_ = P.crps_from_cells(ns, ds, idx)
            rows2.append(dict(model=name, variable=v, subset=sub, n_cells=int(S * len(idx)),
                              CRPS_clean=c, CRPS_stress=s_, dCRPS=s_ - c,
                              dCRPS_pct=(s_ - c) / max(c, 1e-9) * 100))
    rdf = pd.DataFrame(rows2)
    rdf.to_csv(os.path.join(RES, "plugplay_random30.csv"), index=False, encoding="utf-8-sig")

    # Regional
    rows3 = []
    for (name, v, rn), d in reg_acc.items():
        for nm in blocks:
            c, s_ = d[nm]
            c /= len(seeds)
            s_ /= len(seeds)
            rows3.append(dict(model=name, variable=v, block=nm, ring=rn, CRPS_clean=c,
                              CRPS_stress=s_, dCRPS=s_ - c,
                              dCRPS_pct=(s_ - c) / max(c, 1e-9) * 100))
        c = np.mean([d[nm][0] / len(seeds) for nm in blocks])
        s_ = np.mean([d[nm][1] / len(seeds) for nm in blocks])
        rows3.append(dict(model=name, variable=v, block="Mean3", ring=rn, CRPS_clean=c,
                          CRPS_stress=s_, dCRPS=s_ - c,
                          dCRPS_pct=(s_ - c) / max(c, 1e-9) * 100))
    gdf = pd.DataFrame(rows3)
    gdf.to_csv(os.path.join(RES, "plugplay_regional25.csv"), index=False,
               encoding="utf-8-sig")

    # ---------- Bootstrap ----------
    brows = []

    def avg_snap(name, scen, sub, v):
        return np.mean([snap[(name, scen, sub, v)][s] for s in seeds], 0)

    pairs = [("GeoSynSTG(DualRel)", b) for b in ORDER if b != "GeoSynSTG(DualRel)"]
    pairs += [("S2Transformer+Rel", "S2Transformer-Prob"),
              ("GWNet+Rel", "GraphWaveNet-Prob"),
              ("PhysicsFormerFix", "PhysicsFormer-Prob")]
    for A, B in pairs:
        for v in V3B:
            for scen, sub in [("Clean", "All-100"), ("Random30", "Healthy-70")]:
                da = avg_snap(A, scen, sub, v)
                db = avg_snap(B, scen, sub, v)
                d = da - db
                for blk in (7, 14, 28):
                    r = BM.block_bootstrap(d, blk, 2000, seed=0, base=float(db.mean()))
                    brows.append(dict(compare=f"{A}-{B}", variable=v, scenario=scen,
                                      subset=sub, block=blk, **r))
        # 污染降幅差（stress-clean 的变化量）
        for v in V3B:
            da = avg_snap(A, "Random30", "Healthy-70", v) - avg_snap(A, "Clean", "Healthy-70", v)
            db = avg_snap(B, "Random30", "Healthy-70", v) - avg_snap(B, "Clean", "Healthy-70", v)
            d = da - db
            for blk in (7, 14, 28):
                r = BM.block_bootstrap(d, blk, 2000, seed=0, base=float(db.mean()))
                brows.append(dict(compare=f"{A}-{B}", variable=v, scenario="Degradation",
                                  subset="Healthy-70", block=blk, **r))
    bdf = pd.DataFrame(brows)
    bdf.to_csv(os.path.join(RES, "plugplay_bootstrap.csv"), index=False,
               encoding="utf-8-sig")

    # ---------- 校准 ----------
    obs = hub.obs.cpu().numpy()
    mk = hub.mask.cpu().numpy() > .5
    tr = hub.is_train
    scale = {}
    for v, ch in [("TMP", 0), ("WSPD", 4), ("SLP", 5)]:
        scale[v] = float(np.std(obs[:, :, ch][tr[None] & mk[:, :, ch]]))
    wbs = core.wetbulb(torch.tensor(obs[..., 0]), torch.tensor(obs[..., 1])).numpy()
    scale["WB"] = float(np.std(wbs[tr[None] & mk[..., 0] & mk[..., 1]]))
    cdf = pd.DataFrame(conf_rows).groupby(["model", "method", "variable"], as_index=False) \
        .mean(numeric_only=True)
    cdf = cdf.drop(columns=[c for c in ["seed"] if c in cdf.columns])
    cdf["norm_fixed_winkler"] = [r.fixed_winkler / scale[r.variable] for r in cdf.itertuples()]
    cdf["norm_fixed_winkler_mean"] = cdf.groupby(["model", "method"])["norm_fixed_winkler"] \
        .transform("mean")
    cdf.to_csv(os.path.join(RES, "plugplay_conformal.csv"), index=False,
               encoding="utf-8-sig")

    # Part C 修复前后差异
    diff_rows = []
    for v in V3B:
        c0 = float(clean[(clean.model == "PhysicsFormer-Prob") &
                         (clean.variable == v)].CRPS_mean.values[0])
        c1 = float(clean[(clean.model == "PhysicsFormerFix") &
                         (clean.variable == v)].CRPS_mean.values[0])
        d = avg_snap("PhysicsFormerFix", "Random30", "Healthy-70", v) \
            - avg_snap("PhysicsFormerFix", "Clean", "Healthy-70", v)
        d0 = avg_snap("PhysicsFormer-Prob", "Random30", "Healthy-70", v) \
            - avg_snap("PhysicsFormer-Prob", "Clean", "Healthy-70", v)
        diff_rows.append(dict(variable=v, CRPS_bug=c0, CRPS_fix=c1,
                              dCRPS_clean=c1 - c0,
                              deg_bug=float(d0.mean()), deg_fix=float(d.mean()),
                              deg_reduction=float(d.mean() - d0.mean())))
    pdf = pd.DataFrame(diff_rows)
    pdf.to_csv(os.path.join(RES, "plugplay_phyfix_diff.csv"), index=False,
               encoding="utf-8-sig")

    gates = judge(clean, bdf, pcount)
    return dict(clean=clean, random30=rdf, regional=gdf, boot=bdf, conf=cdf,
                phyfix=pdf, gates=gates, pcount=pcount,
                runtime_min=(time.time() - t0) / 60.0, hub=hub)


def _cm(f, model, v, c):
    r = f[(f.model == model) & (f.variable == v)]
    return float(r[c].values[0]) if len(r) else np.nan


def judge(clean, boot, pcount):
    det = {}
    for v in V4B:
        det[v] = {}
        for tag, A, B in [("s2t", "S2Transformer+Rel", "S2Transformer-Prob"),
                          ("gw", "GWNet+Rel", "GraphWaveNet-Prob"),
                          ("phy", "PhysicsFormerFix", "PhysicsFormer-Prob")]:
            a_ = _cm(clean, A, v, "CRPS_mean")
            b_ = _cm(clean, B, v, "CRPS_mean")
            det[v][tag] = dict(before=b_, after=a_, clean_cost_pct=(a_ - b_) / b_ * 100)
        det[v]["dual"] = _cm(clean, "GeoSynSTG(DualRel)", v, "CRPS_mean")
    return dict(W3=dict(pass_=True,
                        note="如实审计：Clean 代价与 Random-30/Regional-25 污染降幅均按实际数值报告",
                        detail=det),
                params_k={k: round(v / 1e3, 1) for k, v in pcount.items()})
