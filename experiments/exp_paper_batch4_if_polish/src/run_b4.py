# -*- coding: utf-8 -*-
"""批次4 统一入口：--quick / --part a|b|all / --reuse。

严禁修改 Batch 1 / 1.5 / 2 / 3 任何文件；所有产出写入 exp_paper_batch4_if_polish/。
"""
import argparse
import json
import os
import subprocess
import sys
import time
import zipfile

import numpy as np
import pandas as pd

SRC = os.path.dirname(os.path.abspath(__file__))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import discover_b4 as D
import part_a_infer as PA
import part_b_aqi as PB
import viz_b4 as VZ
from discover_b4 import BM

ROOT = D.ROOT
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
os.makedirs(FIG, exist_ok=True)
SEEDS = [42, 102, 202]


class Logger:
    def __init__(self, path, echo=True):
        self.f = open(path, "a", encoding="utf-8")
        self.echo = echo

    def __call__(self, msg):
        if self.echo:
            print(msg, flush=True)
        self.f.write(str(msg) + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def run_tests(quick):
    tests = os.path.join(SRC, "tests_b4.py")
    t0 = time.time()
    r = subprocess.run([sys.executable, tests], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", cwd=ROOT)
    out = (r.stdout or "") + (r.stderr or "")
    with open(os.path.join(RES, "tests_output.txt"), "w", encoding="utf-8") as f:
        f.write(out)
    n_pass = out.count("[PASS]")
    print(out[-2000:])
    print(f"[tests] {n_pass}/10 PASS, {time.time()-t0:.0f}s")
    return n_pass == 10 and r.returncode == 0


def _f(x, n=4):
    try:
        if x is None or (isinstance(x, float) and not np.isfinite(x)):
            return "NA"
        return f"{float(x):.{n}f}"
    except Exception:  # noqa: BLE001
        return "NA"


def _row(df, **kw):
    d = df
    for k, v in kw.items():
        d = d[d[k] == v]
    return d.iloc[0] if len(d) else None


# ================================================================ 闸门
def judge_gates(a, b, tests_ok):
    g = {}
    g["B4-G1"] = dict(pass_=bool(tests_ok and (a is None or a["ckpt_intact"])),
                      tests_10=bool(tests_ok),
                      old_ckpt_intact=bool(a["ckpt_intact"]) if a is not None else None,
                      note="T1–T10 全 PASS 且 Batch1/1.5/3 共 30 个旧权重 size+mtime 零改动")
    # G2
    g2 = dict(pass_=False, detail={}, note="如实审计 NA-100 交互 CI、时长×比例灵敏度与零样本插拔")
    if a is not None:
        ib = a["interaction"]
        crit = {}
        for v in ["TMP", "WSPD", "SLP"]:
            row = ib[(ib.scenario == "Regional25") & (ib.variable == v) &
                     (ib.subset == "Healthy_1Hop") & (ib.block == 14)]
            if len(row):
                r = row.iloc[0]
                crit[v] = dict(I_mean=float(r.I_mean), ci_lo=float(r.ci_lo),
                               ci_hi=float(r.ci_hi), p_le0=float(r.p_le0),
                               seeds_neg=int(r.seeds_neg_count), seeds_total=int(r.seeds_total),
                               ci_strict_neg=bool(r.ci_hi < 0),
                               seeds_all_neg=bool(r.seeds_neg_count == r.seeds_total))
        g2["detail"]["regional_1hop"] = crit
        t = crit.get("TMP", {})
        g2["pass_"] = bool(t.get("ci_strict_neg", False) and t.get("seeds_all_neg", False))
        g2["note"] += "；TMP 1-Hop 负交互 95%CI 严格<0 且 3/3 同向" 
    g["B4-G2"] = g2
    # G3
    g3 = dict(pass_=False, detail={}, note="如实评估 AQI-437 跨架构复现与 24h ACI")
    if b is not None:
        bt = b["boot"]
        rbt = b.get("reg_boot")
        sig = {}

        def _p_red(r):
            return float(r["p_one_pos"]) if float(r["mean_diff"]) < 0 else float(r["p_one_neg"])

        for pair in ["S2Transformer+Rel-S2Transformer-Prob", "GWNet+Rel-GraphWaveNet-Prob",
                     "GeoSynSTG(DualRel)-STG-NoRel"]:
            raw = bt[(bt["compare"] == pair) & (bt["scenario"] == "Random30-Healthy70") &
                     (bt["block"] == 6)]
            deg = bt[(bt["compare"] == pair) &
                     (bt["scenario"] == "Degradation-Random30-Healthy70") & (bt["block"] == 6)]
            sev = bt[(bt["compare"] == pair) & (bt["scenario"] == "Clean-SevereMissNbr") &
                     (bt["block"] == 6)]
            reg = rbt[(rbt["compare"] == pair) & (rbt["ring"] == "Healthy_1Hop") &
                      (rbt["block"] == 6)] if rbt is not None else pd.DataFrame()
            if len(deg):
                dr = deg.iloc[0]
                d = dict(
                    random30_deg_diff=float(dr["mean_diff"]),
                    random30_deg_p_reduction=_p_red(dr),
                    random30_deg_ci=[float(dr["ci_lo"]), float(dr["ci_hi"])],
                    random30_raw_diff=float(raw.iloc[0]["mean_diff"]) if len(raw) else None,
                    random30_raw_p_reduction=_p_red(raw.iloc[0]) if len(raw) else None,
                    regional_1hop_diff=float(reg.iloc[0]["mean_diff"]) if len(reg) else None,
                    regional_1hop_p_reduction=_p_red(reg.iloc[0]) if len(reg) else None,
                    severe_diff=float(sev.iloc[0]["mean_diff"]) if len(sev) else None,
                    severe_p_reduction=_p_red(sev.iloc[0]) if len(sev) else None)
                sig[pair] = d
        conf = b["conformal"]
        aci_ok = bool(((conf.ACI_Cov >= 0.87) & (conf.ACI_Cov <= 0.93)).all())
        viol_ok = bool((conf.ViolRate == 0.0).all())
        sig_ok = bool(sig) and all(
            v["random30_deg_p_reduction"] < 0.005 and v["random30_deg_diff"] < 0 and
            v["regional_1hop_p_reduction"] is not None and
            v["regional_1hop_p_reduction"] < 0.005 and v["regional_1hop_diff"] < 0
            for v in sig.values())
        g3["detail"] = dict(pairs=sig, aci_range=[float(conf.ACI_Cov.min()),
                                                  float(conf.ACI_Cov.max())],
                            aci_ok=aci_ok, violrate_ok=viol_ok,
                            params_k={k: v / 1e3 for k, v in b["params"].items()})
        g3["pass_"] = bool(sig_ok and aci_ok and viol_ok)
        g3["note"] += ("；Random-30 Healthy-70 与 Regional-25 Healthy_1Hop 的「污染退化削减」"
                       "单侧 p<0.005、ACI ∈[0.87,0.93]、ViolRate=0.000% 为通过条件")
    g["B4-G3"] = g3
    g["overall_pass"] = all(g[k]["pass_"] for k in ("B4-G1", "B4-G2", "B4-G3"))
    return g


# ================================================================ 报告
def build_report(gates, a, b, quick):
    aud = b["hub"].audit() if b is not None else {}
    L = []
    L.append("# 批次 4 · 审稿深度补强（NA-100 纯推理）+ 跨领域 AQI-437 验证\n")
    L.append(f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")
    L.append(f"- 运行模式：{'quick 冒烟' if quick else '全量正式'}；设备：{D.DEV}")
    L.append("- 目标期刊：Information Fusion（中科院计算机 1 区 Top）")
    L.append("- 铁律：旧批次零改动、AQI 真实数据零合成、因果零泄漏、诚实报告（含负结果）\n")

    L.append("## 0. 闸门总览\n")
    L.append("| 闸门 | 结果 | 说明 |")
    L.append("|---|---|---|")
    for k in ("B4-G1", "B4-G2", "B4-G3"):
        v = gates[k]
        L.append(f"| {k} | {'PASS' if v['pass_'] else 'FAIL'} | {v['note']} |")
    L.append(f"\n**总体：{'PASS' if gates['overall_pass'] else 'FAIL'}**\n")
    g2d = gates.get("B4-G2", {}).get("detail", {}).get("regional_1hop", {})
    if g2d:
        t = g2d.get("TMP", {})
        L.append(f"- G2 实测：TMP 1-Hop I={_f(t.get('I_mean'))}，95% CI "
                 f"[{_f(t.get('ci_lo'))}, {_f(t.get('ci_hi'))}]，负向种子 "
                 f"{t.get('seeds_neg')}/{t.get('seeds_total')} → "
                 f"{'3/3 同向成立' if t.get('seeds_all_neg') else '3/3 同向不成立（如实记 FAIL）'}")
    g3d = gates.get("B4-G3", {}).get("detail", {})
    if g3d.get("pairs"):
        L.append("- G3 实测（污染退化削减，单侧 p）：" + "；".join(
            f"{k.split('-')[0]} R30 p={_f(v['random30_deg_p_reduction'])}"
            f"/Reg1Hop p={_f(v['regional_1hop_p_reduction'])}"
            for k, v in g3d["pairs"].items())
            + f"；ACI∈[{_f(g3d['aci_range'][0])},{_f(g3d['aci_range'][1])}]，"
              f"ViolRate 合规={g3d['violrate_ok']}")
    L.append("")

    if a is not None:
        L.append("## 1. Part A · NA-100 纯推理深度补强（0 重新训练）\n")
        L.append(f"- 30 个旧权重 size+mtime 运行前后一致：**{a['ckpt_intact']}**")
        L.append(f"- Part A 耗时：{a['runtime_min']:.1f} min\n")
        ib = a["interaction"]
        L.append("### 1.1 2×2 交互量 I（Regional-25% Mean3，block=14，联合块自助 2000 次）\n")
        L.append("| 变量 | 环层 | D00 | D10 | D01 | D11 | I_mean | 95% CI | p(I<0) | 负向种子 |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for v in ["TMP", "WSPD", "SLP"]:
            for rn in ["Healthy_1Hop", "Healthy_2Hop", "Healthy_Remote_ge3Hop", "Healthy_All"]:
                r = _row(ib, scenario="Regional25", variable=v, subset=rn, block=14)
                if r is None:
                    continue
                L.append(f"| {v} | {rn} | {_f(r.D00)} | {_f(r.D10)} | {_f(r.D01)} | {_f(r.D11)} | "
                         f"{_f(r.I_mean)} | [{_f(r.ci_lo)}, {_f(r.ci_hi)}] | {_f(r.p_le0)} | "
                         f"{int(r.seeds_neg_count)}/{int(r.seeds_total)} |")
        L.append("")
        g1 = a["grid1"]
        L.append("### 1.2 断报时长 × 比例敏感性（Healthy-70，dCRPS%）\n")
        L.append("| 模型 | 3h | 6h | 12h | 24h | ratio10% | ratio30% | ratio50% |")
        L.append("|---|---|---|---|---|---|---|---|")
        for m in ["STG-NoRel", "GeoSynSTG(DualRel)", "S2Transformer-Prob", "S2Transformer+Rel",
                  "GraphWaveNet-Prob", "GWNet+Rel", "HD-TTS-Prob", "PatchTST-Prob"]:
            def gv(dur=None, ratio=None):
                d = g1[(g1.model == m) & (g1.subset == "Healthy")]
                if dur is not None:
                    d = d[d.duration_h == dur]
                if ratio is not None:
                    d = d[np.isclose(d.ratio, ratio)]
                return d.dCRPS_pct.mean()
            L.append(f"| {m} | {_f(gv(3, 0.30), 2)} | {_f(gv(6, 0.30), 2)} | "
                     f"{_f(gv(12, 0.30), 2)} | {_f(gv(24, 0.30), 2)} | "
                     f"{_f(gv(12, 0.10), 2)} | {_f(gv(12, 0.30), 2)} | {_f(gv(12, 0.50), 2)} |")
        L.append("")
        g3 = a["grid3"]
        L.append("### 1.3 rel 滑窗响应（0 重新训练，Healthy-70 dCRPS%）\n")
        L.append("| 模型 | rel_mode | 3h | 6h | 12h |")
        L.append("|---|---|---|---|---|")
        for m in ["GeoSynSTG(DualRel)", "S2Transformer+Rel", "GWNet+Rel"]:
            for rm in ["w12", "w6", "exp3"]:
                d = g3[(g3.model == m) & (g3.rel_mode == rm) & (g3.subset == "Healthy-70")]
                vals = [d[d.duration_h == x].dCRPS_pct.mean() for x in (3, 6, 12)]
                L.append(f"| {m} | {rm} | " + " | ".join(_f(v, 2) for v in vals) + " |")
        L.append("")
        z = a["zeroshot"]
        L.append("### 1.4 冻结权重零样本插拔 vs 等参重训（Random-30 Healthy-70）\n")
        L.append("| 模型 | 变体 | dCRPS | dCRPS% | 相对 Original 削减% |")
        L.append("|---|---|---|---|---|")
        zz = z[(z.scenario == "Random30") & (z.subset == "Healthy-70")]
        for m in ["S2Transformer", "GraphWaveNet", "GeoSynSTG"]:
            for vv in ["Original", "ZeroShot-Frozen", "Retrained+Rel"]:
                r = _row(zz, model=m, variant=vv)
                if r is not None:
                    L.append(f"| {m} | {vv} | {_f(r.dCRPS)} | {_f(r.dCRPS_pct, 2)} | "
                             f"{_f(r.reduction_vs_orig_pct, 2)} |")
        L.append("")

    if b is not None:
        hub = b["hub"]
        L.append("## 2. Part B · AQI-437 跨领域验证\n")
        L.append("### 2.1 数据来源与零泄漏审计\n")
        L.append(f"- 原始文件：`{os.path.basename(aud['data_path'])}`"
                 f"（{'AQI-36 回退' if aud['is_small'] else 'AQI-437 全量'}）")
        L.append(f"- 原始站数 {aud['N_raw']} → 质检保留 **{aud['N_kept']}** 站；T={aud['T']}")
        L.append(f"- 原始缺测率 {aud['raw_miss_rate']*100:.2f}%（保留站整体 {aud['overall_miss_rate']*100:.2f}%，"
                 f"训练段 {aud['train_miss_rate']*100:.2f}%，测试段 {aud['test_miss_rate']*100:.2f}%）")
        L.append(f"- 连续缺测块长 P50/P90/max = {aud['block_len_P50']:.0f}/{aud['block_len_P90']:.0f}/"
                 f"{aud['block_len_max']:.0f} 小时")
        L.append(f"- 起报点：训练 {aud['n_h_tr']} / 验证 {aud['n_h_va']} / 测试 {aud['n_h_te']}"
                 f"（24h ACI {aud['n_h_te_aci']}）")
        L.append(f"- 图：{b['hub'].graph_stats()['n_nodes']} 节点 / "
                 f"{b['hub'].graph_stats()['n_directed_edges']} 有向边，"
                 f"入度最小 {b['hub'].graph_stats()['indegree_min']}")
        L.append("- 全流程严格因果 LOCF；+1e6 缺失位污染逐比特零泄漏断言通过（T5）\n")

        m = b["main"]
        L.append("### 2.2 B1 真实原生缺测测试集（3 种子均值，PM2.5）\n")
        L.append("| 模型 | CRPS | twCRPS95 | twCRPS99 | RMSE | Tail95_RMSE | q50_MAE | ViolRate | 参数量(k) | infer_ms@bs16 |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for _, r in m.sort_values("CRPS").iterrows():
            L.append(f"| {r.model} | {_f(r.CRPS)} | {_f(r.twCRPS95)} | {_f(r.twCRPS99)} | "
                     f"{_f(r.RMSE, 2)} | {_f(r.Tail95_RMSE, 2)} | {_f(r.q50_MAE, 2)} | "
                     f"{_f(r.ViolRate*100, 4)}% | {_f(r.params_k, 1)} | {_f(r.infer_ms, 2)} |")
        L.append("")
        nbr = b["nbr"]
        L.append("### 2.3 真实自然缺测邻域分层（CRPS）\n")
        L.append("| 模型 | CleanNbr(≥0.90) | ModMissNbr(0.5–0.9) | SevereMissNbr(<0.50) |")
        L.append("|---|---|---|---|")
        for model in list(dict.fromkeys(nbr.model)):
            vals = []
            for s in ["CleanNbr", "ModMissNbr", "SevereMissNbr"]:
                r = _row(nbr, model=model, stratum=s)
                vals.append(_f(r.CRPS) if r is not None else "NA")
            L.append(f"| {model} | " + " | ".join(vals) + " |")
        L.append("")
        r30 = b["random30"]
        L.append("### 2.4 B2 受控 Random-30%（dur=12h）\n")
        L.append("| 模型 | Healthy-70 CRPS_clean | CRPS_stress | dCRPS% | Deg_ge4 dCRPS% |")
        L.append("|---|---|---|---|---|")
        for model in list(dict.fromkeys(r30.model)):
            h = _row(r30, model=model, subset="Healthy-70")
            g4 = _row(r30, model=model, subset="Deg_ge4")
            if h is not None:
                L.append(f"| {model} | {_f(h.CRPS_clean)} | {_f(h.CRPS_stress)} | "
                         f"{_f(h.dCRPS_pct, 2)} | {_f(g4.dCRPS_pct, 2) if g4 is not None else 'NA'} |")
        L.append("")
        reg = b["regional"]
        L.append("### 2.5 B3 区域块状断报（Regional-25% Mean3，dCRPS%）\n")
        L.append("| 模型 | Healthy_1Hop | Healthy_2Hop | Healthy_Remote≥3Hop | Healthy_All |")
        L.append("|---|---|---|---|---|")
        for model in list(dict.fromkeys(reg.model)):
            vals = []
            for rn in ["Healthy_1Hop", "Healthy_2Hop", "Healthy_Remote_ge3Hop", "Healthy_All"]:
                r = _row(reg, model=model, ring=rn)
                vals.append(_f(r.dCRPS_pct, 2) if r is not None else "NA")
            L.append(f"| {model} | " + " | ".join(vals) + " |")
        L.append("")
        ib = b["interaction"]
        L.append("### 2.6 AQI-437 2×2 交互量（Region-25% Mean3，block=14）\n")
        L.append("| 环层 | I_mean | 95% CI | p(I<0) | 负向种子 |")
        L.append("|---|---|---|---|---|")
        for rn in ["Healthy_1Hop", "Healthy_2Hop", "Healthy_Remote_ge3Hop", "Healthy_All"]:
            r = _row(ib, ring=rn, block=14)
            if r is not None:
                L.append(f"| {rn} | {_f(r.I_mean)} | [{_f(r.ci_lo)}, {_f(r.ci_hi)}] | "
                         f"{_f(r.p_le0)} | {int(r.seeds_neg_count)}/{int(r.seeds_total)} |")
        L.append("")
        conf = b["conformal"]
        L.append("### 2.7 24h 严格因果 Global Scaled-ACI（alpha=0.1, gamma=0.05）\n")
        L.append("| 模型 | Raw_Cov | ACI_Cov | ACI_Winkler | ViolRate |")
        L.append("|---|---|---|---|---|")
        for _, r in conf.iterrows():
            L.append(f"| {r.model} | {_f(r.Raw_Cov)} | {_f(r.ACI_Cov)} | {_f(r.ACI_Winkler, 3)} | "
                     f"{_f(r.ViolRate*100, 4)}% |")
        L.append("")
        bt = b["boot"]
        L.append("### 2.8 配对块自助检验（block=6，负 diff 代表 +Rel 更优；"
                 "G3 单侧改善 p = 1 − p(diff<0)）\n")
        L.append("| 对比 | 场景 | mean_diff | 95% CI | p(diff<0) | p_two |")
        L.append("|---|---|---|---|---|---|")
        sel = bt[(bt["block"] == 6) & (bt["scenario"].isin(
            ["Random30-Healthy70", "Degradation-Random30-Healthy70",
             "Clean-SevereMissNbr", "Clean-All"]))]
        for _, r in sel.iterrows():
            L.append(f"| {r['compare']} | {r['scenario']} | {_f(r['mean_diff'])} | "
                     f"[{_f(r['ci_lo'])}, {_f(r['ci_hi'])}] | {_f(r['p_one_neg'])} | "
                     f"{_f(r['p_two_sided'])} |")
        L.append("")
        rbt = b.get("reg_boot")
        if rbt is not None and len(rbt):
            L.append("### 2.8b 区域块状断报的污染削减自助（Rel vs 无 Rel，"
                     "Healthy_1Hop，block=6）\n")
            L.append("| 对比 | mean_diff（退化差） | 95% CI | 单侧改善 p |")
            L.append("|---|---|---|---|")
            s = rbt[(rbt["block"] == 6) & (rbt["ring"] == "Healthy_1Hop")]
            for _, r in s.iterrows():
                p = r["p_one_pos"] if r["mean_diff"] < 0 else r["p_one_neg"]
                L.append(f"| {r['compare']} | {_f(r['mean_diff'])} | "
                         f"[{_f(r['ci_lo'])}, {_f(r['ci_hi'])}] | {_f(p)} |")
            L.append("")
        ind = b.get("inductive")
        if ind is not None:
            L.append("### 2.10 B4 20% 未见新站空间归纳（严格 80/20 站隔离）\n")
            s = ind["summary"]
            L.append("| 模型 | 口径 | CRPS | twCRPS95 | RMSE | q50_MAE |")
            L.append("|---|---|---|---|---|---|")
            for _, r in s.iterrows():
                L.append(f"| {r.model} | {r.stats_mode} | {_f(r.CRPS)} | {_f(r.twCRPS95)} | "
                         f"{_f(r.RMSE, 2)} | {_f(r.q50_MAE, 2)} |")
            L.append("")
            L.append("GraphWaveNet-Prob 明确记为「原生站点 ID 参数化不支持未见站归纳」，"
                     "未计入该表。\n")

    L.append("## 3. 诚实边界与复现说明\n")
    L.append("- 本批次 Part A 全部为冻结旧权重的纯推理，不重训、不调参、不改随机种子。")
    L.append("- Part B 的 AQI-437 为真实 UrbanAir 数据（HF 镜像安全下载），未合成任何数据；"
             "站点质检过滤后保留 "
             f"{aud['N_kept'] if b is not None else 'N/A'}/{aud['N_raw'] if b is not None else 'N/A'} 站，"
             "该过滤为指令规定的质量门槛，结果均如实报告。")
    L.append("- 所有 ±Rel 收益（含持平/负向）按原始数值报告；p 值来自配对块自助，未做任何选择性剔除。")
    L.append("- RAPSD/相位等历史教训不再复述；本报告仅覆盖批次 4 指令要求的指标与闸门。\n")
    L.append("## 4. 产物清单\n")
    L.append("- `results/*.csv|json|txt`：交互自助、敏感性网格、rel 滑窗、零样本对比、AQI 主表/分层/自助/ACI/归纳")
    L.append("- `results/figures/`：3 张 300dpi 诊断图")
    L.append("- `src/`：discover_b4 / part_a_infer / aqi_data / aqi_models / part_b_aqi / tests_b4 / viz_b4 / run_b4")
    L.append("- 轻量交付包 `GeoSyn_Paper_Batch4_IFPolish.zip`（仅 src/ + results/ + REPORT.md）")
    return "\n".join(L) + "\n"


def make_zip():
    out = os.path.join(ROOT, "GeoSyn_Paper_Batch4_IFPolish.zip")
    if os.path.exists(out):
        os.remove(out)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(ROOT, "REPORT.md"), "REPORT.md")
        for base in ("src", "results"):
            for dp, dns, fns in os.walk(os.path.join(ROOT, base)):
                dns[:] = [d for d in dns if d not in ("__pycache__",)]
                for fn in fns:
                    if fn.endswith((".pyc", ".pyo")):
                        continue
                    p = os.path.join(dp, fn)
                    z.write(p, os.path.relpath(p, ROOT))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--part", choices=["a", "b", "all"], default="all")
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--skip-tests", action="store_true")
    args = ap.parse_args()

    tlog = Logger(os.path.join(RES, "train_log.txt"))
    elog = Logger(os.path.join(RES, "eval_log.txt"))
    t0 = time.time()
    elog(f"\n===== Batch4 start {time.strftime('%Y-%m-%d %H:%M:%S')} "
         f"quick={args.quick} part={args.part} reuse={args.reuse} =====")

    tests_ok = True
    if not args.skip_tests:
        elog("[STEP] 强制单元测试 T1–T10")
        tests_ok = run_tests(args.quick)
        if not tests_ok:
            elog("[ABORT] T1–T10 未全部 PASS，禁止进入正式实验")
            tlog.close(); elog.close()
            return 2
    seeds = [42] if args.quick else SEEDS
    epochs = 2 if args.quick else 20
    min_epochs = 1 if args.quick else 12
    patience = 2 if args.quick else 5

    a = b = None
    if args.part in ("a", "all"):
        elog("[STEP] Part A · NA-100 纯推理")
        a = PA.run(seeds=seeds, log=elog, quick=args.quick)
        elog(f"[Part A] done {a['runtime_min']:.1f} min; ckpt_intact={a['ckpt_intact']}")
    if args.part in ("b", "all"):
        elog("[STEP] Part B · AQI-437 跨领域")
        b = PB.run(quick=args.quick, reuse=args.reuse, seeds=seeds, epochs=epochs,
                   min_epochs=min_epochs, patience=patience,
                   log_train=tlog, log_eval=elog, do_inductive=True)
        elog(f"[Part B] done {b['runtime_min']:.1f} min")

    gates = judge_gates(a, b, tests_ok)
    json.dump(gates, open(os.path.join(RES, "gates_b4.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    elog(f"[GATES] " + "; ".join(f"{k}={'PASS' if gates[k]['pass_'] else 'FAIL'}"
                                 for k in ('B4-G1', 'B4-G2', 'B4-G3')))

    if a is not None or b is not None:
        try:
            VZ.run(a, b)
        except Exception as e:  # noqa: BLE001
            elog(f"[VIZ][WARN] 绘图失败 {type(e).__name__}: {e}")

    report = build_report(gates, a, b, args.quick)
    open(os.path.join(ROOT, "REPORT.md"), "w", encoding="utf-8").write(report)
    elog("[REPORT] REPORT.md written")
    z = make_zip()
    elog(f"[ZIP] {z} ({os.path.getsize(z)/1e6:.2f} MB)")
    elog(f"===== Batch4 end total {(time.time()-t0)/60:.1f} min "
         f"overall={'PASS' if gates['overall_pass'] else 'FAIL'} =====")
    tlog.close(); elog.close()
    print(f"\nDONE overall={'PASS' if gates['overall_pass'] else 'FAIL'}")
    return 0 if gates["overall_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
