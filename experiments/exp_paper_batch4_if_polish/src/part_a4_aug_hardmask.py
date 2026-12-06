# -*- coding: utf-8 -*-
"""批次4 追加模块：OutageAug 训练增强对照 + HardMask 硬屏蔽对照 + Holm 校正。

严格约束：
* 不重跑 / 不覆写 Part A1–A3 与 Part B 的任何结果，只新增本模块产物；
* 唯一新增训练为 STG-NoRel + OutageAug（GeoSynSTGAbl(False, False)，550.2k，3 种子）；
* HardMask 0 重新训练，仅复用现有 GeoSynSTG(DualRel) / S2Transformer+Rel / GWNet+Rel 权重；
* 不改旧批次权重，所有推理均以 strict=True 只读加载。
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

SRC = os.path.dirname(os.path.abspath(__file__))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import discover_b4 as D
import core
import models_b15 as M15
import propagation as P
import part_a_infer as PA
from discover_b4 import BM, PP

ROOT = D.ROOT
RES = os.path.join(ROOT, "results")
CK_AUG = os.path.join(ROOT, "checkpoints", "outage_aug")
DEV = core.DEV
V3 = ["TMP", "WSPD", "SLP"]
SEEDS = [42, 102, 202]
for _d in (RES, CK_AUG, os.path.join(RES, "figures")):
    os.makedirs(_d, exist_ok=True)


# ================================================================ HardMask 模型
class HardGraphLayer(core.GraphLayer):
    """LocRel 硬屏蔽：score += log(rel_hard + 1e-6)。"""

    def forward(self, h, ea, ei, rel=None):
        import math
        import torch.nn.functional as F
        B, N, d = h.shape
        q = self.q(h).view(B, N, self.nh, self.dh)
        k = self.k(h).view(B, N, self.nh, self.dh)
        v = self.v(h).view(B, N, self.nh, self.dh)
        e = self.we(ea)
        e = e.view(1, -1, self.nh, self.dh) if ea.dim() == 2 else e.view(B, -1, self.nh, self.dh)
        s, dd = ei[0], ei[1]
        score = F.leaky_relu(q[:, dd] + k[:, s] + e, negative_slope=0.2).sum(-1) \
            / math.sqrt(self.dh) + self.att.view(1, 1, self.nh)
        if rel is not None:
            score = score + torch.log(rel[:, s].float() + 1e-6).unsqueeze(-1)
        sc32 = score.float()
        mx = torch.full((B, N, self.nh), -1e9, device=h.device, dtype=torch.float32)
        mx.scatter_reduce_(1, dd.view(1, -1, 1).expand(B, -1, self.nh), sc32, reduce="amax",
                           include_self=True)
        ex = torch.exp(sc32 - mx[:, dd])
        den = torch.zeros((B, N, self.nh), device=h.device, dtype=torch.float32)
        den.scatter_add_(1, dd.view(1, -1, 1).expand(B, -1, self.nh), ex)
        al = (ex / (den[:, dd] + 1e-9)).to(v.dtype)
        msg = v[:, s] * al.unsqueeze(-1)
        out = torch.zeros((B, N, self.nh, self.dh), device=h.device, dtype=v.dtype)
        out.scatter_add_(1, dd.view(1, -1, 1, 1).expand(B, -1, self.nh, self.dh), msg)
        h = self.ln1(h + self.out(out.reshape(B, N, d)))
        return self.ln2(h + self.ff(h))


class HardSuperBranch(core.SuperBranch):
    """SynRel 硬屏蔽：bias = log(rel_hard + 1e-6)。"""

    def forward(self, h0, hub, rel, ret_attn=False):
        import math
        import torch.nn.functional as F
        B, N, d = h0.shape
        H, dh, M = self.nh, self.dh, self.M
        q = self.qs.expand(B, -1, -1).view(B, M, H, dh)
        k = self.k1(h0).view(B, N, H, dh)
        v = self.v1(h0).view(B, N, H, dh)
        sc = torch.einsum("bmhd,bnhd->bhmn", q, k).float() / math.sqrt(dh)
        dd = hub.anchor_dist.t()
        pair = torch.stack([hub.anchor_dx.t() / 500, hub.anchor_dy.t() / 500, dd / 500], -1)
        gb = -F.softplus(self.alpha_in)[:, None, None] * torch.log1p(
            dd[None] / F.softplus(self.L_in)[:, None, None])
        gb = gb + self.mlp_in(pair).permute(2, 0, 1)[None]
        bias = torch.log(rel.float() + 1e-6)[:, None, None, :] + gb
        A_in = torch.softmax(sc + bias, -1).to(v.dtype)
        S = torch.einsum("bhmn,bnhd->bmhd", A_in, v).reshape(B, M, self.ds)

        for blk in self.blocks:
            sq = blk["q"](S).view(B, M, H, dh)
            sk = blk["k"](S).view(B, M, H, dh)
            sv = blk["v"](S).view(B, M, H, dh)
            ss = torch.einsum("bihd,bjhd->bhij", sq, sk).float() / math.sqrt(dh)
            ap = self.anchor_pair
            gb2 = -F.softplus(self.self_alpha)[:, None, None] * torch.log1p(
                ap[..., 2][None] * 500 / F.softplus(self.self_L)[:, None, None])
            gb2 = gb2 + self.self_mlp(ap).permute(2, 0, 1)[None]
            a = torch.softmax(ss + gb2, -1).to(sv.dtype)
            upd = torch.einsum("bhij,bjhd->bihd", a, sv).reshape(B, M, self.ds)
            S = blk["ln1"](S + blk["o"](upd))
            S = blk["ln2"](S + blk["ff"](S))

        q2 = self.q2(h0).view(B, N, H, dh)
        k2 = self.k2(S).view(B, M, H, dh)
        v2 = self.v2(S).view(B, M, H, dh)
        sc2 = torch.einsum("bnhd,bmhd->bhnm", q2, k2).float() / math.sqrt(dh)
        dd2 = hub.anchor_dist
        pair2 = torch.stack([-hub.anchor_dx / 500, -hub.anchor_dy / 500, dd2 / 500], -1)
        gb3 = -F.softplus(self.alpha_out)[:, None, None] * torch.log1p(
            dd2[None] / F.softplus(self.L_out)[:, None, None])
        gb3 = gb3 + self.mlp_out(pair2).permute(2, 0, 1)[None]
        A_out = torch.softmax(sc2 + gb3, -1).to(v2.dtype)
        hs = torch.einsum("bhnm,bmhd->bnhd", A_out, v2)
        out = self.out(hs.reshape(B, N, self.ds))
        if ret_attn:
            return out, A_in.float().mean(1), A_out.float().mean(1)
        return out


class HardGeoSynSTG(M15.GeoSynSTGAbl):
    def __init__(self, hub, d=80):
        super().__init__(hub, True, True, d=d)
        self.g1 = HardGraphLayer(d)
        self.g2 = HardGraphLayer(d)
        self.sup = HardSuperBranch(hub, d)


class HardS2Block(PP.SpatialStructuredBlockRel):
    def forward(self, h, hub, meta, Pn, rel):
        import math
        import torch.nn.functional as F
        B, N, d = h.shape
        H, dh = self.nh, self.dh
        log_rel = torch.log(rel.float() + 1e-6)
        q = self.qi(h).view(B, N, H, dh)
        k = self.ki(h).view(B, N, H, dh)
        v = self.vi(h).view(B, N, H, dh)
        sc = torch.einsum("bihd,bjhd->bhij", q, k).float() / math.sqrt(dh)
        sc = sc + self.intra_bias(hub.pair_geo).permute(2, 0, 1)[None] \
            + meta.mask[Pn][None, None] + log_rel[:, None, None, :]
        a = torch.softmax(sc, -1).to(v.dtype)
        out_i = torch.einsum("bhij,bjhd->bihd", a, v).reshape(B, N, d)
        h = self.ln1(h + self.oi(out_i))
        logits = self.pool_score(h).squeeze(-1).float() + log_rel
        R = h.new_zeros((B, Pn, d))
        rel_sub = torch.zeros((B, Pn), device=h.device, dtype=torch.float32)
        for p in range(Pn):
            idx = (meta.labels[Pn] == p).nonzero(as_tuple=True)[0]
            w = torch.softmax(logits[:, idx], -1).to(h.dtype)
            R[:, p] = torch.einsum("bn,bnd->bd", w, h[:, idx])
            rel_sub[:, p] = rel[:, idx].float().mean(-1)
        qr = self.qr(R).view(B, Pn, H, dh)
        kr = self.kr(R).view(B, Pn, H, dh)
        vr = self.vr(R).view(B, Pn, H, dh)
        sr = torch.einsum("bihd,bjhd->bhij", qr, kr).float() / math.sqrt(dh)
        sr = sr + self.inter_bias(meta.pair[Pn]).permute(2, 0, 1)[None] \
            + torch.log(rel_sub + 1e-6)[:, None, None, :]
        ar = torch.softmax(sr, -1).to(vr.dtype)
        out_r = torch.einsum("bhij,bjhd->bihd", ar, vr).reshape(B, Pn, d)
        R = self.ln_r(R + self.or_(out_r))
        h_reg = R[:, meta.labels[Pn], :]
        h = self.ln2(h + self.fuse(torch.cat([h, h_reg], -1)))
        return self.ln3(h + self.ff(h))


class HardS2T(PP.S2TransformerRel):
    def __init__(self, hub, d=80, nh=4, ff=112):
        super().__init__(hub, d, nh, ff)
        self.blocks = nn.ModuleList([HardS2Block(d, nh, ff) for _ in range(3)])


class HardGWNet(PP.GraphWaveNetRel):
    @staticmethod
    def _rel_support_hard(A, rel, dtype):
        w = (rel.float() + 1e-6)
        Af = A.float()
        A_raw = Af[None, :, :] * w[:, :, None]
        orig_col = Af.sum(0, keepdim=True)[None]
        new_col = A_raw.sum(1, keepdim=True).clamp_min(1e-6)
        return (A_raw * (orig_col / new_col)).to(dtype)

    def forward(self, x, ea, hub, rel):
        B, N = x.shape[:2]
        c, L = self.c, 48
        z = self.inp(x).permute(0, 1, 3, 2).contiguous()
        A_adp = torch.softmax(torch.relu(self.E1.float() @ self.E2.float().t()), -1).to(z.dtype)
        supports = [self._rel_support_hard(A, rel, z.dtype)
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


# ================================================================ 训练增强
def augment_batch(hub, b, rng):
    """50% 概率随机 15%–35% 站点 × dur∈{6,12}h 严格因果 LOCF 遮挡；仅改输入，标签不变。"""
    if rng.random() >= 0.5:
        return b
    k = int(round(rng.uniform(0.15, 0.35) * hub.N))
    dur = int(rng.choice([6, 12]))
    idx = torch.as_tensor(rng.choice(hub.N, k, replace=False), device=DEV, dtype=torch.long)
    x = b["x"]
    src = x[:, idx, -(dur + 1):-dur, :6].clone()
    x[:, idx, -dur:, :6] = src
    x[:, idx, -dur:, 6:12] = 0.0
    b["rel"] = x[:, :, :, 6:12][:, :, -12:, :].mean(dim=(2, 3))
    return b


def train_aug(hub, seed, save_path, epochs=20, bs=128, min_epochs=12, patience=5, lam=0.25,
              lr=2e-3, log=print):
    core.set_seed(seed)
    model = M15.GeoSynSTGAbl(hub, False, False).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    hs = hub.h_tr
    steps = int(np.ceil(len(hs) / bs))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps)
    vhs = core.val_hs_uniform(hub, 256)
    best = (1e18, None, 0); bad = 0
    rng = np.random.default_rng(seed)
    rng_aug = np.random.default_rng(seed + 7777)
    t0 = time.time(); amp = torch.cuda.is_available()
    for ep in range(epochs):
        model.train(); perm = rng.permutation(len(hs)); run = 0.0
        for i in range(0, len(hs), bs):
            b = hub.batch(hs[perm[i:i + bs]])
            b = augment_batch(hub, b, rng_aug)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                loss = core.total_loss(model, hub, b, lam)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); run += float(loss)
        vl = core._val(model, hub, vhs, lam)
        if vl < best[0]:
            best = (vl, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep)
            bad = 0
        else:
            bad += 1
        log(f"  [aug@{seed}] ep{ep:02d} train {run/steps:.4f} val {vl:.4f} bad {bad} "
            f"{(time.time()-t0)/60:.1f}min")
        if ep + 1 >= min_epochs and bad >= patience:
            break
    model.load_state_dict(best[1]); model.eval()
    torch.save(best[1], save_path)
    log(f"  [aug@{seed}] best {best[0]:.4f} ep{best[2]} {(time.time()-t0)/60:.1f}min")
    return model


# ================================================================ 推理
@torch.no_grad()
def infer_rel(hub, model, hs, stress=None, dur=12, rel_mode="w12", hard=False, bs=128):
    num = {v: [] for v in V3}; den = {v: [] for v in V3}; rels = []
    amp = torch.cuda.is_available(); model.eval()
    for i in range(0, len(hs), bs):
        b = PA.batch_outage(hub, hs[i:i + bs], stress, dur, rel_mode)
        rel = (b["rel"] >= 0.05).float() if hard else b["rel"]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            raw = model(b["x"], b["ea"], hub, rel)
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
        rels.append(rel.float().cpu().numpy())
    return dict(num={v: np.concatenate(num[v]) for v in V3},
                den={v: np.concatenate(den[v]) for v in V3},
                rel=np.concatenate(rels))


def _scalar(o, v, idx=None):
    return PA.cell_crps(o["num"][v], o["den"][v], idx)


def _series(o, v, idx=None):
    return PA.snap_crps(o["num"][v], o["den"][v], idx)


def eval_model(hub, model, stress, healthy, blocks, rings, durs, hard=False):
    """返回 {(scenario,dur,subset,v): {'c':scalar,'s':series}}。"""
    out = {}
    o_c = infer_rel(hub, model, hub.h_te, hard=hard)
    for sub, idx in [("All-100", None), ("Outage-30", stress), ("Healthy-70", healthy)]:
        for v in V3:
            out[("Clean", 0, sub, v)] = dict(c=_scalar(o_c, v, idx), s=_series(o_c, v, idx))
    for rn in ["Healthy_1Hop", "Healthy_Remote_ge3Hop", "Healthy_All"]:
        for v in V3:
            cs, ss = [], []
            for nm in blocks:
                idxr = rings[nm][rn]
                cs.append(_scalar(o_c, v, idxr)); ss.append(_series(o_c, v, idxr))
            out[("CleanRing", 0, rn, v)] = dict(c=float(np.mean(cs)), s=np.mean(np.stack(ss, 0), 0))
    for dur in durs:
        o = infer_rel(hub, model, hub.h_te, stress, dur, "w12", hard=hard)
        for sub, idx in [("All-100", None), ("Outage-30", stress), ("Healthy-70", healthy)]:
            for v in V3:
                out[("Random30", dur, sub, v)] = dict(c=_scalar(o, v, idx),
                                                      s=_series(o, v, idx))
    for rn in ["Healthy_1Hop", "Healthy_Remote_ge3Hop", "Healthy_All"]:
        o_b = {nm: infer_rel(hub, model, hub.h_te, oidx, 12, "w12", hard=hard)
               for nm, oidx in blocks.items()}
        for v in V3:
            cs, ss = [], []
            for nm in blocks:
                idxr = rings[nm][rn]
                cs.append(_scalar(o_b[nm], v, idxr)); ss.append(_series(o_b[nm], v, idxr))
            out[("Regional25", 12, rn, v)] = dict(c=float(np.mean(cs)),
                                                  s=np.mean(np.stack(ss, 0), 0))
    return out


# ================================================================ 自助
def pair_boot(da, db, block, n=2000, seed=0):
    diff = np.asarray(da) - np.asarray(db)
    r = BM.block_bootstrap(diff, block, n, seed=seed, base=float(np.mean(db)))
    p_neg = (int(n - r["n_ge0"]) + 1) / (n + 1)
    p_pos = (int(r["n_ge0"]) + 1) / (n + 1)
    return dict(mean_diff=float(diff.mean()), ci_lo=float(r["ci_lo"]), ci_hi=float(r["ci_hi"]),
                n_ge0=int(r["n_ge0"]), n=int(n), p_one_neg=float(p_neg),
                p_one_pos=float(p_pos), p_two_sided=float(min(1.0, 2 * min(p_neg, p_pos))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args()
    seeds = [42] if args.quick else SEEDS
    epochs = 2 if args.quick else 20
    min_epochs = 1 if args.quick else 12
    patience = 2 if args.quick else 5
    durs = (3, 6, 12) if args.quick else (3, 6, 12, 24)
    t0 = time.time()

    import run_b4 as R
    tlog = R.Logger(os.path.join(RES, "train_log.txt"))
    elog = R.Logger(os.path.join(RES, "eval_log.txt"))
    elog(f"\n===== Batch4-A4 OutageAug + HardMask start {time.strftime('%Y-%m-%d %H:%M:%S')} "
         f"quick={args.quick} seeds={seeds} =====")

    hub = core.DataHub()
    stress, healthy = core.outage_indices(hub)
    blocks = P.regional_blocks_25(hub)
    rings = {nm: P.directed_hop_rings(hub, idx)[0] for nm, idx in blocks.items()}

    n_param = sum(p.numel() for p in M15.GeoSynSTGAbl(hub, False, False).parameters())
    assert n_param == 550204, f"STG-NoRel 参数量异常 {n_param}"
    elog(f"[A4] STG-NoRel 参数量 {n_param/1e3:.1f}k；测试快照 {len(hub.h_te)}")

    ev = {}
    # ---------------- 唯一新增训练：OutageAug
    for sd in seeds:
        path = os.path.join(CK_AUG, f"norel_aug_{sd}.pt")
        model = M15.GeoSynSTGAbl(hub, False, False).to(DEV)
        if args.reuse and os.path.isfile(path):
            model.load_state_dict(torch.load(path, map_location=DEV), strict=True)
            model.eval()
            tlog(f"reuse {os.path.basename(path)}")
        else:
            model = train_aug(hub, sd, path, epochs, 128, min_epochs, patience, log=tlog)
        ev[("STG-NoRel+OutageAug", sd)] = eval_model(hub, model, stress, healthy, blocks, rings, durs)
        elog(f"  [A4] OutageAug@{sd} eval done ({(time.time()-t0)/60:.1f}min)")
        del model
        torch.cuda.empty_cache()

    # ---------------- 复用基线
    for key, kind in [("STG-NoRel(orig)", "norel"), ("GeoSynSTG(DualRel)", "dualrel"),
                      ("S2Transformer+Rel", "s2t_rel"), ("GWNet+Rel", "gwnet_rel")]:
        for sd in seeds:
            model = PA.load_model(kind, sd, hub)
            ev[(key, sd)] = eval_model(hub, model, stress, healthy, blocks, rings, durs)
            elog(f"  [A4] {key}@{sd} eval done")
            del model
            torch.cuda.empty_cache()

    # ---------------- HardMask（0 重训）
    hard_specs = [("GeoSynSTG(DualRel)", "dualrel", HardGeoSynSTG, D.BATCH1_CK, "syn"),
                  ("S2Transformer+Rel", "s2t_rel", HardS2T, D.BATCH3_CK, "s2t_rel"),
                  ("GWNet+Rel", "gwnet_rel", HardGWNet, D.BATCH3_CK, "gwnet_rel")]
    for name, base_kind, cls, ckdir, tag in hard_specs:
        for sd in seeds:
            base = PA.load_model(base_kind, sd, hub)
            bp = sum(p.numel() for p in base.parameters())
            del base
            hm = cls(hub).to(DEV)
            hp = sum(p.numel() for p in hm.parameters())
            assert hp == bp, f"{name} HardMask 参数量不等 {hp} vs {bp}"
            hm.load_state_dict(torch.load(os.path.join(ckdir, f"{tag}_{sd}.pt"),
                                          map_location=DEV), strict=True)
            hm.eval()
            ev[(name + " [HardMask]", sd)] = eval_model(hub, hm, stress, healthy, blocks,
                                                        rings, durs, hard=True)
            elog(f"  [A4] {name} HardMask@{sd} eval done")
            del hm
            torch.cuda.empty_cache()

    # ---------------- 汇总主表
    def cell(key, cond, v):
        cs = [ev[(key, sd)][(cond[0], cond[1], cond[2], v)]["c"] for sd in seeds]
        ss = [ev[(key, sd)][(cond[0], cond[1], cond[2], v)]["s"] for sd in seeds]
        return float(np.mean(cs)), np.mean(np.stack(ss, 0), 0), float(np.std(cs, ddof=1)) \
            if len(cs) > 1 else 0.0

    rows = []

    def add_rows(exp, model, mode, key):
        for v in V3:
            c0 = cell(key, ("Clean", 0, "All-100"), v)
            rows.append(dict(experiment=exp, model=model, rel_mode=mode, scenario="Clean",
                             duration_h=0, subset="All-100", variable=v,
                             CRPS_clean=c0[0], CRPS_stress=c0[0], dCRPS=0.0, dCRPS_pct=0.0,
                             seed_std=c0[2], n_seeds=len(seeds)))
            for dur in durs:
                for sub in ("All-100", "Outage-30", "Healthy-70"):
                    c = cell(key, ("Random30", dur, sub), v)
                    base = cell(key, ("Clean", 0, sub), v)[0]
                    rows.append(dict(experiment=exp, model=model, rel_mode=mode,
                                     scenario="Random30", duration_h=dur, subset=sub, variable=v,
                                     CRPS_clean=base, CRPS_stress=c[0], dCRPS=c[0] - base,
                                     dCRPS_pct=(c[0] - base) / max(base, 1e-9) * 100,
                                     seed_std=c[2], n_seeds=len(seeds)))
            for rn in ("Healthy_1Hop", "Healthy_Remote_ge3Hop", "Healthy_All"):
                c = cell(key, ("Regional25", 12, rn), v)
                base = cell(key, ("CleanRing", 0, rn), v)[0]
                rows.append(dict(experiment=exp, model=model, rel_mode=mode,
                                 scenario="Regional25", duration_h=12, subset=rn, variable=v,
                                 CRPS_clean=base, CRPS_stress=c[0], dCRPS=c[0] - base,
                                 dCRPS_pct=(c[0] - base) / max(base, 1e-9) * 100,
                                 seed_std=c[2], n_seeds=len(seeds)))

    for key, label in [("STG-NoRel(orig)", "STG-NoRel (orig)"),
                       ("STG-NoRel+OutageAug", "STG-NoRel+OutageAug"),
                       ("GeoSynSTG(DualRel)", "GeoSynSTG(DualRel)")]:
        add_rows("OutageAug", label, "soft", key)
    for base, hard in [("GeoSynSTG(DualRel)", "GeoSynSTG(DualRel) [HardMask]"),
                       ("S2Transformer+Rel", "S2Transformer+Rel [HardMask]"),
                       ("GWNet+Rel", "GWNet+Rel [HardMask]")]:
        add_rows("HardMask", base, "soft", base)
        add_rows("HardMask", hard, "hard", hard)
    main_df = pd.DataFrame(rows)
    main_df.to_csv(os.path.join(RES, "outage_aug_and_hardmask.csv"), index=False,
                   encoding="utf-8-sig")
    elog(f"[A4] 主表 rows={len(main_df)}")

    # ---------------- 配对块自助
    def cond_series(key, scen, dur, sub, v):
        return np.mean([ev[(key, sd)][(scen, dur, sub, v)]["s"] for sd in seeds], 0)

    def cond_scalar_seed(key, scen, dur, sub, v):
        return np.array([ev[(key, sd)][(scen, dur, sub, v)]["c"] for sd in seeds])

    def deg_seed(key, scen, dur, sub, v):
        if scen == "Clean":
            return np.zeros(len(seeds))
        clean_key = ("CleanRing", 0, sub, v) if scen == "Regional25" else ("Clean", 0, sub, v)
        return np.array([ev[(key, sd)][(scen, dur, sub, v)]["c"] -
                         ev[(key, sd)][clean_key]["c"] for sd in seeds])

    brows = []

    def add_boot(compare, cand, base, conditions):
        for scen, dur, sub in conditions:
            for v in V3:
                if scen == "Clean":
                    da = cond_series(cand, "Clean", 0, sub, v)
                    db = cond_series(base, "Clean", 0, sub, v)
                elif scen == "Regional25":
                    da = cond_series(cand, "Regional25", 12, sub, v) - \
                        cond_series(cand, "CleanRing", 0, sub, v)
                    db = cond_series(base, "Regional25", 12, sub, v) - \
                        cond_series(base, "CleanRing", 0, sub, v)
                else:
                    da = cond_series(cand, "Random30", dur, sub, v) - \
                        cond_series(cand, "Clean", 0, sub, v)
                    db = cond_series(base, "Random30", dur, sub, v) - \
                        cond_series(base, "Clean", 0, sub, v)
                sd_std = float(np.std(deg_seed(cand, scen, dur, sub, v) -
                                      deg_seed(base, scen, dur, sub, v), ddof=1)) \
                    if len(seeds) > 1 else 0.0
                for blk in (7, 14, 28):
                    r = pair_boot(da, db, blk)
                    brows.append(dict(compare=compare, scenario=scen, duration_h=dur,
                                      subset=sub, variable=v, block=blk,
                                      dCRPS_seed_std=sd_std, **r))

    conds_full = ([("Clean", 0, "All-100")] +
                  [("Random30", d, s) for d in durs
                   for s in ("All-100", "Outage-30", "Healthy-70")] +
                  [("Regional25", 12, r) for r in
                   ("Healthy_1Hop", "Healthy_Remote_ge3Hop", "Healthy_All")])
    add_boot("STG-NoRel+OutageAug-GeoSynSTG(DualRel)",
             "STG-NoRel+OutageAug", "GeoSynSTG(DualRel)", conds_full)
    add_boot("STG-NoRel+OutageAug-STG-NoRel(orig)",
             "STG-NoRel+OutageAug", "STG-NoRel(orig)", conds_full)
    conds_hard = ([("Clean", 0, "All-100")] +
                  [("Random30", d, s) for d in (3, 6, 12)
                   for s in ("All-100", "Outage-30", "Healthy-70")] +
                  [("Regional25", 12, r) for r in
                   ("Healthy_1Hop", "Healthy_Remote_ge3Hop", "Healthy_All")])
    for name in ("GeoSynSTG(DualRel)", "S2Transformer+Rel", "GWNet+Rel"):
        add_boot(f"{name}[HardMask]-{name}[Soft]",
                 name + " [HardMask]", name, conds_hard)
    bdf = pd.DataFrame(brows)
    bdf.to_csv(os.path.join(RES, "outage_aug_bootstrap.csv"), index=False,
               encoding="utf-8-sig")
    elog(f"[A4] 自助 rows={len(bdf)}")

    # ---------------- Holm–Bonferroni 校正（已有交互主族）
    ib = pd.read_csv(os.path.join(RES, "interaction_bootstrap.csv"))
    iper = pd.read_csv(os.path.join(RES, "interaction_per_seed.csv"))
    fam = []
    for scen, sub in [("Regional25", "Healthy_1Hop"), ("Regional25", "Healthy_All"),
                      ("Random30", "Healthy-70")]:
        for v in V3:
            row = ib[(ib.scenario == scen) & (ib.subset == sub) &
                     (ib.variable == v) & (ib.block == 14)]
            ps = iper[(iper.scenario == scen) & (iper.subset == sub) &
                      (iper.variable == v)].I_seed.values
            if len(row):
                r = row.iloc[0]
                fam.append(dict(scenario=scen, subset=sub, variable=v, block=14,
                                I_mean=float(r.I_mean), ci_lo=float(r.ci_lo),
                                ci_hi=float(r.ci_hi), p_two_sided=float(r.p_two_sided),
                                p_le0=float(r.p_le0), seeds_neg_count=int(r.seeds_neg_count),
                                I_seed_std=float(np.std(ps, ddof=1)) if len(ps) > 1 else 0.0))
    fdf = pd.DataFrame(fam)
    if len(fdf):
        order = np.argsort(fdf.p_two_sided.values)
        m = len(fdf); adj = np.zeros(m); run_max = 0.0
        for rank, idx in enumerate(order):
            val = min(1.0, (m - rank) * fdf.p_two_sided.values[idx])
            run_max = max(run_max, val)
            adj[idx] = run_max
        fdf["p_holm"] = adj
        fdf = fdf.sort_values("p_two_sided")
    fdf.to_csv(os.path.join(RES, "interaction_holm_corrected.csv"), index=False,
               encoding="utf-8-sig")
    elog(f"[A4] Holm 校正 rows={len(fdf)}")

    # ---------------- 追加 REPORT
    _append_report(main_df, bdf, fdf, len(seeds))
    z = R.make_zip()
    elog(f"[A4] REPORT appended; zip {os.path.getsize(z)/1e6:.2f} MB")
    elog(f"===== Batch4-A4 end total {(time.time()-t0)/60:.1f} min =====")
    tlog.close(); elog.close()
    print("A4 DONE")


def _f(x, n=4):
    try:
        if x is None or (isinstance(x, float) and not np.isfinite(x)):
            return "NA"
        return f"{float(x):.{n}f}"
    except Exception:  # noqa: BLE001
        return "NA"


def _append_report(main_df, bdf, fdf, n_seeds):
    path = os.path.join(ROOT, "REPORT.md")
    txt = open(path, encoding="utf-8").read()
    marker = "\n## 5. 追加模块：OutageAug 与 HardMask（批次4 补跑）"
    if marker in txt:
        txt = txt.split(marker)[0]
    L = [marker, ""]
    L.append(f"- 新增训练仅 1 组：STG-NoRel + OutageAug（550.2k，{n_seeds} 种子）；"
             "HardMask 为 0 重训。")
    L.append("- OutageAug：每 batch 50% 概率随机遮挡 15%–35% 站点、dur∈{6,12}h，"
             "严格因果 LOCF，仅改输入不改标签；其余超参与 Batch 1.5 完全一致。")
    L.append("- HardMask：rel_hard=(rel≥0.05)，注入 log(rel_hard+1e-6)。\n")

    # 表 5.1 OutageAug（3 变量平均 dCRPS%）
    L.append("### 5.1 OutageAug 污染退化（3 变量平均 dCRPS%）\n")
    L.append("| 场景 | 时长(h) | 子集 | STG-NoRel(orig) | +OutageAug | GeoSynSTG(DualRel) | "
             "ΔCRPS(aug−Dual) | p_one_sided | aug seed_std |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    oa = main_df[main_df.experiment == "OutageAug"]
    for scen, dur, sub in ([("Clean", 0, "All-100")] +
                           [("Random30", d, s) for d in sorted(oa.duration_h.unique())
                            if d > 0 for s in ("All-100", "Outage-30", "Healthy-70")] +
                           [("Regional25", 12, r) for r in
                            ("Healthy_1Hop", "Healthy_Remote_ge3Hop", "Healthy_All")]):
        vals = {}
        for label in ("STG-NoRel (orig)", "STG-NoRel+OutageAug", "GeoSynSTG(DualRel)"):
            q = oa[(oa.model == label) & (oa.scenario == scen) & (oa.subset == sub) &
                   (oa.duration_h == dur)]
            vals[label] = (float(q.dCRPS_pct.mean()) if len(q) else np.nan,
                           float(q.seed_std.mean()) if len(q) else np.nan)
        pv = bdf[(bdf["compare"] == "STG-NoRel+OutageAug-GeoSynSTG(DualRel)") &
                 (bdf["scenario"] == scen) & (bdf["subset"] == sub) &
                 (bdf["duration_h"] == dur) & (bdf["block"] == 14)]
        if len(pv):
            md = float(pv.mean_diff.mean())
            p = float(pv.p_one_pos.mean()) if md < 0 else float(pv.p_one_neg.mean())
        else:
            md, p = np.nan, np.nan
        L.append(f"| {scen} | {dur} | {sub} | {_f(vals['STG-NoRel (orig)'][0], 2)} | "
                 f"{_f(vals['STG-NoRel+OutageAug'][0], 2)} | "
                 f"{_f(vals['GeoSynSTG(DualRel)'][0], 2)} | {_f(md)} | {_f(p)} | "
                 f"{_f(vals['STG-NoRel+OutageAug'][1], 4)} |")
    L.append("")
    L.append("> 注：ΔCRPS<0 表示 OutageAug 更优，此时 p_one_sided 为「改善」单侧 p；"
             "ΔCRPS>0 表示更差，p_one_sided 为「恶化」单侧 p。\n")

    # 表 5.2 HardMask
    L.append("### 5.2 HardMask vs Soft 软对数加权（dCRPS%）\n")
    L.append("| 模型 | 场景 | 时长(h) | 子集 | soft dCRPS% | hard dCRPS% | 变量平均 Δ(hard−soft) |")
    L.append("|---|---|---|---|---|---|---|")
    hm = main_df[main_df.experiment == "HardMask"]
    for name in ("GeoSynSTG(DualRel)", "S2Transformer+Rel", "GWNet+Rel"):
        for scen, dur, sub in [("Clean", 0, "All-100"),
                               ("Random30", 12, "Healthy-70"),
                               ("Random30", 3, "Healthy-70"),
                               ("Regional25", 12, "Healthy_1Hop")]:
            s = hm[(hm.model == name) & (hm.scenario == scen) & (hm.subset == sub) &
                   (hm.duration_h == dur) & (hm.rel_mode == "soft")]
            h = hm[(hm.model == name + " [HardMask]") & (hm.scenario == scen) &
                   (hm.subset == sub) & (hm.duration_h == dur) & (hm.rel_mode == "hard")]
            if len(s) and len(h):
                L.append(f"| {name} | {scen} | {dur} | {sub} | {_f(s.dCRPS_pct.mean(), 2)} | "
                         f"{_f(h.dCRPS_pct.mean(), 2)} | "
                         f"{_f(h.dCRPS_pct.mean() - s.dCRPS_pct.mean(), 2)} |")
    L.append("")

    # 表 5.3 Holm
    L.append("### 5.3 交互主族 Holm–Bonferroni 校正（block=14）\n")
    L.append("| 场景 | 子集 | 变量 | I_mean | 95% CI | p_two | p_holm | I_seed_std |")
    L.append("|---|---|---|---|---|---|---|---|")
    for _, r in fdf.iterrows():
        L.append(f"| {r.scenario} | {r.subset} | {r.variable} | {_f(r.I_mean)} | "
                 f"[{_f(r.ci_lo)}, {_f(r.ci_hi)}] | {_f(r.p_two_sided)} | "
                 f"{_f(r.p_holm) if 'p_holm' in r else 'NA'} | {_f(r.I_seed_std)} |")
    L.append("")
    L.append("### 5.4 诚实说明\n")
    L.append("- OutageAug 为唯一新增训练，未重跑任何 Part A1–A3 / Part B 实验，旧权重零改动。")
    L.append("- 所有 p 值来自配对块自助（2000 次，块长 7/14/28h），Holm 校正族为 "
             "Regional-1Hop / Regional-Healthy_All / Random-Healthy-70 × 3 变量共 9 项；"
             "未做任何选择性剔除。")
    L.append("- HardMask 仅替换源可靠度为硬二值并按 log(rel_hard+1e-6) 注入，"
             "参数量与软版逐位一致（strict=True 加载）。")
    txt = txt.rstrip() + "\n" + "\n".join(L) + "\n"
    open(path, "w", encoding="utf-8").write(txt)


if __name__ == "__main__":
    main()
