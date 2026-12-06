# -*- coding: utf-8 -*-
"""强制断言 T1–T7（补充核验批次）。"""
import os
import json
import hashlib

import numpy as np
import pandas as pd
import torch

import core
import models_b15 as M15
import part_a_outage_masks as PA
import part_b_timestamp as PB


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def asset_manifest(assets):
    """记录所有实际使用旧资产的路径、大小与 SHA-256。"""
    rec = {}
    def add(tag, p):
        if p and os.path.isfile(p):
            rec[tag] = dict(path=os.path.abspath(p), size=int(os.path.getsize(p)), sha256=sha256(p))
        else:
            rec[tag] = dict(path=p, size=None, sha256=None, status="MISSING")
    add("batch1_core", os.path.join(assets["batch1"], "src", "core.py"))
    add("batch1_discovery", os.path.join(assets["batch1"], "cache", "discovery.json"))
    for s in PA.SEEDS:
        add(f"batch1_syn_{s}", os.path.join(assets["batch1"], "checkpoints", f"syn_{s}.pt"))
    add("batch15_models", os.path.join(assets["batch15"], "src", "models_b15.py"))
    add("batch15_propagation", os.path.join(assets["batch15"], "src", "propagation.py"))
    for s in PA.SEEDS:
        add(f"batch15_norel_{s}", os.path.join(assets["batch15"], "checkpoints", f"norel_{s}.pt"))
    add("batch4_part_a_infer", os.path.join(assets["batch4"], "src", "part_a_infer.py"))
    add("batch4_zeroshot_csv", os.path.join(assets["batch4"], "results", "zeroshot_plugplay_compare.csv"))
    for f in ("data.npz", "meta.npz"):
        add(f"na100_{f}", os.path.join(assets["na100_cache"], f))
    for f in ("data_causal.npz", "stats_causal.npz", "causal_info.json"):
        add(f"causal_{f}", os.path.join(assets["causal_cache"], f))
    if assets.get("w5k"):
        add("w5k_meta", os.path.join(assets["w5k"], "meta_info.json"))
        try:
            sids = [str(x) for x in np.load(os.path.join(assets["na100_cache"], "meta.npz"),
                                            allow_pickle=True)["sid"]]
        except Exception:
            sids = []
        for sid in sids:
            add(f"w5k_csv_{sid}", os.path.join(assets["w5k"], "global_weather_stations", sid + ".csv"))
    return rec


def compare_manifest(before, after):
    diff = []
    for k in before:
        a, b = before.get(k, {}), after.get(k, {})
        if a.get("sha256") != b.get("sha256") or a.get("size") != b.get("size"):
            diff.append(dict(asset=k, before=a.get("sha256"), after=b.get("sha256")))
    return diff


def run_tests(hub, assets, cache_dir, res_dir, quick=False, log=print):
    """返回 {T1..T7: {status, detail}}。缺资产/缺前置产物时记 BLOCKED。"""
    res = {}

    # ---------------- T1 旧资产一致性
    p_before = os.path.join(res_dir, "asset_manifest.json")
    if os.path.isfile(p_before):
        before = json.load(open(p_before, encoding="utf-8"))
        after = asset_manifest(assets)
        diff = compare_manifest(before, after)
        res["T1"] = dict(status="PASS" if not diff else "FAIL", n_assets=len(before),
                         diff=diff[:10], note="运行前后旧资产哈希逐项一致")
    else:
        res["T1"] = dict(status="BLOCKED", note="缺少 results/asset_manifest.json")

    # ---------------- T2 六份检查点严格加载
    try:
        rec = {}
        ok = True
        for s in PA.SEEDS:
            ck_n = PA.ckpt_path("STG-NoRel", s, assets)
            ck_f = PA.ckpt_path("Frozen +Rel", s, assets)
            ck_d = PA.ckpt_path("Retrained DualRel", s, assets)
            mn = PA.build_variant("STG-NoRel", hub).to("cpu")
            mf = PA.build_variant("Frozen +Rel", hub).to("cpu")
            md = PA.build_variant("Retrained DualRel", hub).to("cpu")
            mn.load_state_dict(torch.load(ck_n, map_location="cpu"), strict=True)
            mf.load_state_dict(torch.load(ck_f, map_location="cpu"), strict=True)
            md.load_state_dict(torch.load(ck_d, map_location="cpu"), strict=True)
            pn = sum(p.numel() for p in mn.parameters())
            pf = sum(p.numel() for p in mf.parameters())
            pdv = sum(p.numel() for p in md.parameters())
            same_file = os.path.abspath(ck_n) == os.path.abspath(ck_f)
            rec[str(s)] = dict(norel_params=pn, frozen_params=pf, dualrel_params=pdv,
                               same_file=same_file)
            ok &= bool(same_file and pn == pf == pdv)
            del mn, mf, md
        res["T2"] = dict(status="PASS" if ok else "FAIL", detail=rec)
    except Exception as e:
        res["T2"] = dict(status="FAIL", error=repr(e))

    # ---------------- T3 掩码互补与站序/种子一致
    try:
        masks = PA.build_masks(hub)
        ok = (len(masks) == 11 and
              len({tuple(m["outage_ids"]) for m in masks}) == 11 and
              all(len(m["outage_ids"]) == 30 and len(m["healthy_ids"]) == 70 for m in masks) and
              all(sorted(m["outage_ids"] + m["healthy_ids"]) == list(range(hub.N)) for m in masks))
        same_h = np.array_equal(hub.h_te, np.load(os.path.join(assets["na100_cache"], "meta.npz"),
                                                  allow_pickle=True)["h_te"])
        res["T3"] = dict(status="PASS" if (ok and same_h) else "FAIL", n_masks=len(masks),
                         n_distinct=len({tuple(m["outage_ids"]) for m in masks}),
                         h_te_consistent=bool(same_h))
    except Exception as e:
        res["T3"] = dict(status="FAIL", error=repr(e))

    # ---------------- T4 人工 Stress 只改指定站点历史输入
    try:
        stress, healthy = core.outage_indices(hub)
        hs = hub.h_te[:4]
        b0 = PA.batch_outage(hub, hs, None)
        b1 = PA.batch_outage(hub, hs, stress)
        fut_same = all(torch.equal(b0[k], b1[k]) for k in ("y", "ym", "yp", "ea"))
        hidx = torch.as_tensor(np.asarray(healthy), device=core.DEV, dtype=torch.long)
        xh_same = torch.equal(b0["x"][:, hidx], b1["x"][:, hidx])
        idx = torch.as_tensor(stress, device=core.DEV, dtype=torch.long)
        hh = torch.as_tensor(np.asarray(hs), device=core.DEV, dtype=torch.long)
        hist = hh[:, None] + torch.arange(-47, 1, device=core.DEV)[None, :]
        oc = hub.obs_causal_n[:, hist, :].permute(1, 0, 2, 3)
        frozen_ok = torch.equal(b1["x"][:, idx, -12:, :6],
                                oc[:, idx, -13:-12, :].expand(-1, -1, 12, -1))
        mask0 = bool((b1["x"][:, idx, -12:, 6:12] == 0).all())
        rel0 = bool((b1["rel"][:, idx] == 0).all())
        res["T4"] = dict(status="PASS" if (fut_same and xh_same and frozen_ok and mask0 and rel0)
                         else "FAIL", future_identical=bool(fut_same),
                         healthy_input_identical=bool(xh_same), stress_frozen_ok=bool(frozen_ok),
                         stress_mask_zero=mask0, stress_rel_zero=rel0)
    except Exception as e:
        res["T4"] = dict(status="FAIL", error=repr(e))

    # ---------------- T5 CSV↔缓存对齐与 B1 分母
    p_align = os.path.join(res_dir, "timestamp_cache_alignment.csv")
    p_audit = os.path.join(res_dir, "timestamp_audit.csv")
    if os.path.isfile(p_align) and os.path.isfile(p_audit):
        al = pd.read_csv(p_align)
        au = pd.read_csv(p_audit)
        mm = int(pd.to_numeric(al.get("mask_mismatch"), errors="coerce").fillna(0).sum())
        dmax = float(pd.to_numeric(al.get("obs_maxabsdiff"), errors="coerce").fillna(0).max())
        row_all = au[au.scope == "all"]
        anchor_ok = False
        den_ok = False
        if len(row_all):
            r = row_all.iloc[0]
            anchor_ok = int(r.get("rows_pos_allvalid5", -1)) == 4964
            den_ok = int(r.get("total_station_hours", 0)) == 8764800
        res["T5"] = dict(status="PASS" if (mm == 0 and dmax < 1e-4 and anchor_ok and den_ok)
                         else "FAIL", mask_mismatch=mm, obs_maxabsdiff=dmax,
                         anchor_4964=bool(anchor_ok), denominator_8764800=bool(den_ok))
    else:
        res["T5"] = dict(status="BLOCKED", note="B1 对齐/审计产物缺失")

    # ---------------- T6 截断边界、污染哨兵、未受影响窗口一致
    p_td = os.path.join(cache_dir, "b1_td_valid.npz")
    if os.path.isfile(p_td):
        try:
            td = np.load(p_td)["td"]
            hs = hub.h_te[:4]
            aff, expo = PB.affected_snapshots(hub, hs, td)
            b0 = PA.batch_outage(hub, hs, None)
            bt = PB.build_batch(hub, hs, td, None)
            bp = PB.build_batch(hub, hs, td, None, poison=True)
            poison_ok = torch.equal(bt["x"], bp["x"]) and torch.equal(bt["rel"], bp["rel"])
            unaffected = (~torch.as_tensor(aff, device=core.DEV))
            if bool(unaffected.any()):
                unaff_ok = torch.equal(b0["x"][unaffected], bt["x"][unaffected])
            else:
                unaff_ok = True
            # 构造合成边界：单站最后一小时 td=+0.5 必须移除；td=0 必须保留
            td2 = td.copy()
            i0 = 3
            h0 = int(hs[0])
            td2[i0, h0] = 0.0
            keep = PB.build_batch(hub, hs, td2, None)["used"][0, i0, -1, :]
            td2[i0, h0] = 0.5
            drop = PB.build_batch(hub, hs, td2, None)["used"][0, i0, -1, :]
            orig_mask = (hub.mask[i0, h0] > 0.5)
            boundary_ok = bool(torch.equal(keep, orig_mask) and not drop.any())
            # t_obs == t0 保留、> t0 移除
            res["T6"] = dict(status="PASS" if (poison_ok and unaff_ok and boundary_ok) else "FAIL",
                             poison_invariant=bool(poison_ok), rel_invariant=bool(poison_ok),
                             unaffected_equal=bool(unaff_ok),
                             boundary_keep_zero_drop_positive=boundary_ok,
                             n_affected_snapshots=int(aff.sum()), n_snapshots=len(hs))
        except Exception as e:
            res["T6"] = dict(status="FAIL", error=repr(e))
    else:
        res["T6"] = dict(status="BLOCKED", note="缺少 b1_td_valid.npz")

    # ---------------- T7 CRPS 分子/分母/差值符号
    try:
        # 用真实 11 分位头构造
        raw = torch.zeros(4, 24, 11, device=core.DEV)
        raw[..., 5] = 1.0
        qq = core.construct_q(raw)
        y = torch.ones(4, 24, device=core.DEV)
        c = core.trap_crps(qq, y)
        num = torch.zeros(2, 3); den = torch.zeros(2, 3)
        num[0, 0] = 1.0; den[0, 0] = 1.0
        num[1, 1] = 2.0; den[1, 1] = 2.0
        a = PA.cell_crps(num.numpy(), den.numpy(), np.array([0]))
        b = PA.cell_crps(num.numpy(), den.numpy(), np.array([1]))
        z = PA.cell_crps(num.numpy(), den.numpy(), np.array([2]))
        res["T7"] = dict(status="PASS" if (float(c.mean()) >= 0 and abs(a - 1.0) < 1e-12
                                           and abs(b - 1.0) < 1e-12 and z == 0.0) else "FAIL",
                         crps_nonneg=bool(float(c.mean()) >= 0), cell_a=a, cell_b=b,
                         zero_denominator=z, diff_sign_note="D=stress-clean 为正表示退化")
    except Exception as e:
        res["T7"] = dict(status="FAIL", error=repr(e))

    json.dump(res, open(os.path.join(res_dir, "tests_addendum_result.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    for k in ("T1", "T2", "T3", "T4", "T5", "T6", "T7"):
        log(f"[TEST] {k}: {res[k]['status']}")
    return res
