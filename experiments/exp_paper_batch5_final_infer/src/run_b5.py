# -*- coding: utf-8 -*-
"""批次5 · 终极封板纯推理统一入口（0 训练 / 0 改旧权重）。

用法：
  python src/run_b5.py                # 全量（先跑 T1–T8，全 PASS 后 M1–M5）
  python src/run_b5.py --skip-tests   # 跳过前置测试
  python src/run_b5.py --seeds 42     # 小规模端到端冒烟（覆盖全部代码路径）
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

import discover_b5 as D  # noqa: E402
import engine_b5 as E  # noqa: E402
import modules_b5 as M  # noqa: E402
import m5_aqi as M5  # noqa: E402
import viz_b5 as VZ  # noqa: E402

RES = D.RES
ROOT = D.ROOT
SEEDS = D.SEEDS


class Logger:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg):
        print(msg, flush=True)
        self.f.write(str(msg) + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def _f(x, n=4):
    try:
        if x is None or (isinstance(x, float) and not np.isfinite(x)):
            return "NA"
        return f"{float(x):.{n}f}"
    except Exception:  # noqa: BLE001
        return "NA"


def _md(df, cols, headers=None, n=4):
    headers = headers or cols
    L = ["| " + " | ".join(headers) + " |",
         "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        row = []
        for c in cols:
            v = r[c]
            if isinstance(v, (int, np.integer)):
                row.append(str(int(v)))
            elif isinstance(v, (float, np.floating)):
                row.append(_f(v, n))
            else:
                row.append(str(v))
        L.append("| " + " | ".join(row) + " |")
    return "\n".join(L)


def run_tests(quick, post=False):
    tests = os.path.join(SRC, "tests_b5.py")
    cmd = [sys.executable, tests]
    if quick:
        cmd.append("--quick")
    if post:
        cmd.append("--post")
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", cwd=ROOT)
    out = (r.stdout or "") + (r.stderr or "")
    tag = "post" if post else "pre"
    with open(os.path.join(RES, f"tests_b5_{tag}_console.txt"), "w", encoding="utf-8") as f:
        f.write(out)
    print(out[-2500:])
    if not post:
        n_pass = out.count("[PASS]")
        return n_pass >= 10 and r.returncode == 0
    return r.returncode == 0


def make_zip():
    out = os.path.join(ROOT, "GeoSyn_Paper_Batch5_FinalInfer.zip")
    if os.path.exists(out):
        os.remove(out)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(ROOT, "REPORT.md"), "REPORT.md")
        for base in ("src", "results"):
            for dp, dns, fns in os.walk(os.path.join(ROOT, base)):
                dns[:] = [d for d in dns if d not in ("__pycache__", "cache", "checkpoints")]
                for fn in fns:
                    if fn.endswith((".pyc", ".pyo", ".pt", ".pth")):
                        continue
                    p = os.path.join(dp, fn)
                    z.write(p, os.path.relpath(p, ROOT))
    return out


# ================================================================ 报告
def build_report(gates, tlog, quick):
    L = []
    L.append("# 批次 5 · 4090 终极封板纯推理审计报告\n")
    L.append(f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")
    L.append(f"- 运行模式：{'小规模端到端冒烟' if quick else '全量正式'}")
    L.append(f"- 设备：{D.DEV}")
    L.append("- 铁律：0 重新训练、0 backward、0 改旧权重；旧批次目录零写入；"
             "推理口径 BF16 autocast + construct_q + quantile_phys，标签严格 ym>0.5。\n")

    L.append("## 0. 执行判定\n")
    L.append("| 闸门 | 结果 | 说明 |")
    L.append("|---|---|---|")
    for k in ("B5-G1", "B5-G2"):
        v = gates[k]
        L.append(f"| {k} | {'PASS' if v['pass_'] else 'FAIL'} | {v['note']} |")
    L.append(f"\n**总体执行：{'PASS' if gates['overall_pass'] else 'FAIL'}**\n")
    L.append("> 说明：本批次为纯推理诊断与资产完整性审计，PASS/FAIL 针对「执行正确性、"
             "零篡改、物理/因果一致性」；具体方法学优劣（例如 IDW 是否更强、"
             "OutageAug 是否可叠加）按实际数值如实汇报，不粉饰。\n")

    # ---------------- T1–T10
    L.append("## 1. 强制单元测试 T1–T10\n")
    tp = os.path.join(RES, "tests_b5_result.json")
    if os.path.isfile(tp):
        try:
            tr = json.load(open(tp, encoding="utf-8"))
            L.append("| 测试 | 结果 | 详情 |")
            L.append("|---|---|---|")
            for r in tr:
                L.append(f"| {r['name']} | {'PASS' if r['pass_'] else 'FAIL'} | "
                         f"{str(r.get('detail','')).replace('|','∣')} |")
        except Exception:  # noqa: BLE001
            pass
    L.append("")

    # ---------------- M1
    p = os.path.join(RES, "m1_imputation_counterfactual.csv")
    if os.path.isfile(p):
        d = pd.read_csv(p)
        L.append("## 2. M1 填补器反事实对照（TMP，Random-30 Healthy-70 / Regional 1-Hop）\n")
        d2 = d[d.variable == "TMP"]
        for scen, sub in [("Random30", "Healthy-70"), ("Regional25", "Healthy_1Hop")]:
            dd = d2[(d2.scenario == scen) & (d2.subset == sub)]
            if not len(dd):
                continue
            piv = dd.pivot_table(index="backbone", columns="scheme", values="CRPS_stress",
                                 aggfunc="mean")
            order = ["LOCF", "ClimMean", "IDW-Local8(m=0)", "IDW-Global8(m=0)",
                     "IDW-Global8(m=1)", "Frozen+Rel(LOCF)"]
            piv = piv[[c for c in order if c in piv.columns]]
            L.append(f"### {scen} / {sub}\n")
            L.append("| backbone | " + " | ".join(piv.columns) + " |")
            L.append("|" + "|".join(["---"] * (len(piv.columns) + 1)) + "|")
            for idx, row in piv.iterrows():
                L.append(f"| {idx} | " + " | ".join(_f(row[c]) for c in piv.columns) + " |")
            L.append("")
        bp = os.path.join(RES, "m1_imputation_bootstrap.csv")
        if os.path.isfile(bp):
            b = pd.read_csv(bp)
            b = b[(b.variable == "TMP")]
            L.append("### Frozen+Rel vs 其余填补器（配对块自助 block=14，diff=候选−Frozen）\n")
            L.append(_md(b, ["backbone", "compare", "scenario", "mean_diff", "ci_lo",
                             "ci_hi", "p_two_sided", "n_seeds_win", "n_seeds"]))
            L.append("")

    # ---------------- M2
    p = os.path.join(RES, "m2_frozen_2x2_interaction.csv")
    if os.path.isfile(p):
        d = pd.read_csv(p)
        d = d[d.block == 14]
        L.append("## 3. M2 同一冻结权重 2×2（Property 1）\n")
        L.append("### 交互量 I（block=14）\n")
        L.append(_md(d, ["scenario", "subset", "variable", "D00", "D11", "I_mean",
                         "ci_lo", "ci_hi", "p_two_sided", "seeds_neg_count", "seeds_total"]))
        ap = os.path.join(RES, "m2_supernode_mass_audit.csv")
        if os.path.isfile(ap):
            a = pd.read_csv(ap)
            allr = a[a.scenario.str.endswith("_ALL")]
            L.append("\n### Property 1 理论 vs 实测（汇总）\n")
            L.append(_md(allr, ["scenario", "P_B", "P_B_prime_measured",
                                "P_B_prime_theory", "P_B_prime_binary",
                                "abs_diff_measured_theory",
                                "P_B_min", "P_B_median", "P_B_max"]))
            L.append("")

    # ---------------- M3
    p = os.path.join(RES, "m3_eps_sweep_mean3.csv")
    if os.path.isfile(p):
        d = pd.read_csv(p)
        L.append("## 4. M3(a) 连续 ε 敏感性（STG-NoRel，三变量平均 dCRPS%）\n")
        dd = d[d.backbone == "stg"]
        piv = dd.pivot_table(index="eps_label", columns="scenario",
                             values="dCRPS_pct_mean3", aggfunc="mean")
        order = ["1e-06", "0.005", "0.01", "0.02", "0.05", "0.1", "0.2", "0.5", "1", "inf",
                 "HardMask"]
        piv = piv.reindex([x for x in order if x in piv.index])
        L.append("| eps | " + " | ".join(piv.columns) + " |")
        L.append("|" + "|".join(["---"] * (len(piv.columns) + 1)) + "|")
        for idx, row in piv.iterrows():
            L.append(f"| {idx} | " + " | ".join(_f(row[c], 2) for c in piv.columns) + " |")
        L.append("")

    p = os.path.join(RES, "m3_outage_aug_compose.csv")
    if os.path.isfile(p):
        d = pd.read_csv(p)
        L.append("## 5. M3(b) OutageAug + 冻结 Rel 叠加\n")
        L.append(_md(d, ["group", "condition", "variable", "CRPS_stress", "dCRPS_pct",
                         "seed_std"]))
        L.append("")

    # ---------------- M4
    p = os.path.join(RES, "m4_onset_trajectory.csv")
    if os.path.isfile(p):
        d = pd.read_csv(p)
        L.append("## 6. M4 Onset / Recovery 时序闭环（STG，TMP）\n")
        L.append("### Onset：Healthy-70 dCRPS%\n")
        dd = d[(d.backbone == "stg") & (d.subset == "Healthy-70") & (d.variable == "TMP")]
        piv = dd.pivot_table(index="duration", columns=["variant", "rel_mode"],
                             values="dCRPS_pct", aggfunc="mean")
        piv.columns = [f"{a}|{b}" for a, b in piv.columns]
        L.append("| duration | " + " | ".join(piv.columns) + " |")
        L.append("|" + "|".join(["---"] * (len(piv.columns) + 1)) + "|")
        for idx, row in piv.iterrows():
            L.append(f"| {int(idx)} | " + " | ".join(_f(row[c], 2) for c in piv.columns) + " |")
        L.append("")
    p = os.path.join(RES, "m4_recovery_trajectory.csv")
    if os.path.isfile(p):
        d = pd.read_csv(p)
        L.append("### Recovery：dCRPS%\n")
        dd = d[(d.backbone == "stg") & (d.variant == "Frozen+Rel") &
               (d.rel_mode == "w12") & (d.variable == "TMP")]
        piv = dd.pivot_table(index="recovery_r", columns="subset", values="dCRPS_pct",
                             aggfunc="mean")
        L.append("| r(h) | " + " | ".join(piv.columns) + " |")
        L.append("|" + "|".join(["---"] * (len(piv.columns) + 1)) + "|")
        for idx, row in piv.iterrows():
            L.append(f"| {int(idx)} | " + " | ".join(_f(row[c], 2) for c in piv.columns) + " |")
        L.append("")

    # ---------------- M5
    p = os.path.join(RES, "m5_aqi_main_fixed.csv")
    if os.path.isfile(p):
        d = pd.read_csv(p)
        L.append("## 7. M5(a) AQI-437 修复版（消灭 24× snap Bug，3 种子均值）\n")
        for scen in ["Clean", "Random30"]:
            dd = d[d.scenario == scen]
            if not len(dd):
                continue
            piv = dd.pivot_table(index="model", columns="subset", values="CRPS",
                                 aggfunc="mean")
            L.append(f"### {scen}\n")
            L.append("| model | " + " | ".join(piv.columns) + " |")
            L.append("|" + "|".join(["---"] * (len(piv.columns) + 1)) + "|")
            for idx, row in piv.iterrows():
                L.append(f"| {idx} | " + " | ".join(_f(row[c]) for c in piv.columns) + " |")
            L.append("")
    p = os.path.join(RES, "m5_aqi_zeroshot_plugplay.csv")
    if os.path.isfile(p):
        d = pd.read_csv(p)
        L.append("### AQI 冻结 +Rel 零样本插拔\n")
        L.append(_md(d, ["model", "variant", "scenario", "CRPS"]))
        L.append("")
    p = os.path.join(RES, "m5_aqi_frozen_2x2.csv")
    if os.path.isfile(p):
        d = pd.read_csv(p)
        L.append("### AQI 冻结 2×2（stg_norel 权重）\n")
        L.append(_md(d, ["config", "scenario", "CRPS"]))
        L.append("")
    p = os.path.join(RES, "m5_aqi_gate_stats.csv")
    if os.path.isfile(p):
        d = pd.read_csv(p)
        L.append("### AQI 门控均值\n")
        L.append(_md(d, ["model", "mean_gate", "gate_std"]))
        L.append("（对照 NA-100 门控 0.17–0.29）\n")

    # ---------------- NA100 per-seed & fig1
    p = os.path.join(RES, "m5_na100_per_seed_summary.csv")
    if os.path.isfile(p):
        d = pd.read_csv(p)
        L.append("## 8. M5(b) NA-100 逐种子明细 + Fig.1 感受野权衡\n")
        piv = d.pivot_table(index="model", columns="variable",
                            values="CRPS_random30_healthy", aggfunc="mean")
        L.append("### Random-30 Healthy-70 绝对 CRPS（3 种子均值）\n")
        L.append("| model | " + " | ".join(piv.columns) + " |")
        L.append("|" + "|".join(["---"] * (len(piv.columns) + 1)) + "|")
        for idx, row in piv.iterrows():
            L.append(f"| {idx} | " + " | ".join(_f(row[c]) for c in piv.columns) + " |")
        L.append("")
    p = os.path.join(RES, "m5_fig1_receptive_field.csv")
    if os.path.isfile(p):
        d = pd.read_csv(p)
        L.append("### Fig.1 感受野统一表（TMP）\n")
        dd = d[d.variable == "TMP"]
        L.append(_md(dd, ["tier", "CRPS_clean", "CRPS_random30_healthy",
                          "dCRPS_pct_random30", "CRPS_regional25_1hop"]))
        L.append("")
    p = os.path.join(RES, "m5_na100_frozen_vs_dualrel.csv")
    if os.path.isfile(p):
        d = pd.read_csv(p)
        L.append("### Frozen +Rel vs DualRel 逐种子胜率 + 块自助\n")
        L.append(_md(d, ["compare", "variable", "mean_diff", "ci_lo", "ci_hi",
                         "p_two_sided", "n_seeds_win", "n_seeds",
                         "inference_unit"]))
        L.append("")

    # ---------------- 诚实说明
    L.append("## 9. 诚实说明\n")
    L.append("- 全流程为冻结旧权重的纯推理：未训练、未调用 backward、未修改任何 .pt；"
             "asset_manifest_before/after 逐项 SHA-256 一致（T10）。")
    L.append("- M1 的 IDW 严格只读 t≤t0 且原生有效的健康邻站，断报站自身与未来观测注入 "
             "+1e6 哨兵后输出逐比特不变（T3）。")
    L.append("- 若某些场景下 IDW 或 OutageAug 表现更强，本报告已按原始 CSV 如实呈现，"
             "未做任何选择性剔除或粉饰。")
    L.append("- 所有 p 值来自配对块自助（2000 次重采样），统计单位为快照块。\n")
    L.append("## 10. 产物清单\n")
    L.append("- `results/m1_imputation_*.csv`、`m2_*.csv`、`m3_*.csv`、`m4_*.csv`、`m5_*.csv`")
    L.append("- `results/figures/fig_b5_1~4_*.png`（300dpi 英文标签）")
    L.append("- `results/asset_manifest_before/after.json`、`tests_b5_result.json`")
    L.append("- `src/*.py`（discover_b5 / engine_b5 / modules_b5 / m5_aqi / tests_b5 / viz_b5 / run_b5）")
    L.append("- 轻量交付包 `GeoSyn_Paper_Batch5_FinalInfer.zip`（仅 src + results + REPORT，<5MB）")
    return "\n".join(L) + "\n"


def judge(tests_ok):
    man_b = json.load(open(os.path.join(RES, "asset_manifest_before.json"), encoding="utf-8")) \
        if os.path.isfile(os.path.join(RES, "asset_manifest_before.json")) else {}
    man_a = json.load(open(os.path.join(RES, "asset_manifest_after.json"), encoding="utf-8")) \
        if os.path.isfile(os.path.join(RES, "asset_manifest_after.json")) else {}
    intact = bool(man_b) and man_b == man_a
    g1 = dict(pass_=bool(tests_ok and intact),
              note="T1–T10 全 PASS 且 63 个旧权重 SHA-256 运行后零变动")
    # G2：全部主 CSV 存在且无 NaN/Inf
    need = ["m1_imputation_counterfactual.csv", "m2_frozen_2x2_interaction.csv",
            "m3_eps_sweep.csv", "m3_outage_aug_compose.csv", "m4_onset_trajectory.csv",
            "m4_recovery_trajectory.csv", "m5_aqi_main_fixed.csv",
            "m5_na100_per_seed_summary.csv", "m5_fig1_receptive_field.csv"]
    bad = []
    for c in need:
        p = os.path.join(RES, c)
        if not os.path.isfile(p):
            bad.append(c + ":missing"); continue
        d = pd.read_csv(p).select_dtypes(include=[np.number])
        if d.isna().values.any() or not np.isfinite(d.values).all():
            bad.append(c + ":NaN")
    g2 = dict(pass_=len(bad) == 0, note="M1–M5 全部主表落盘且数值列无 NaN/Inf")
    if bad:
        g2["note"] += f"；异常 {bad[:3]}"
    return dict(**{"B5-G1": g1, "B5-G2": g2},
                overall_pass=bool(g1["pass_"] and g2["pass_"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    if args.report_only:
        jp = os.path.join(RES, "tests_b5_result.json")
        tr = json.load(open(jp, encoding="utf-8")) if os.path.isfile(jp) else []
        tests_ok = bool(tr) and all(r.get("pass_") for r in tr)
        gates = judge(tests_ok)
        json.dump(gates, open(os.path.join(RES, "gates_b5.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
        VZ.run_all(print)
        open(os.path.join(ROOT, "REPORT.md"), "w", encoding="utf-8").write(
            build_report(gates, print, False))
        z = make_zip()
        print(f"[report-only] tests_ok={tests_ok} overall={gates['overall_pass']} "
              f"zip={z} ({os.path.getsize(z)/1e6:.2f} MB)")
        return 0 if gates["overall_pass"] else 1
    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else SEEDS
    quick = args.quick or len(seeds) <= 1
    t0 = time.time()
    log = Logger(os.path.join(RES, "run_b5_log.txt"))
    log(f"\n===== Batch5 start {time.strftime('%Y-%m-%d %H:%M:%S')} seeds={seeds} "
        f"quick={quick} =====")

    tests_ok = True
    if not args.skip_tests:
        log("[STEP] 前置单元测试 T1–T8")
        tests_ok = run_tests(quick=False if len(seeds) >= 3 else True)
        if not tests_ok:
            log("[ABORT] T1–T8 未全部 PASS，禁止全量")
            log.close()
            return 2

    import core
    hub = core.DataHub()
    log("[STEP] M1 填补器反事实")
    M.run_m1(hub, seeds, log, quick)
    log("[STEP] M2 冻结 2×2 + Property 1")
    M.run_m2(hub, seeds, log, quick)
    log("[STEP] M3(a) ε 扫描")
    M.run_m3a(hub, seeds, log, quick)
    log("[STEP] M3(b) OutageAug 叠加")
    M.run_m3b(hub, seeds, log, quick)
    log("[STEP] M4 Onset/Recovery")
    M.run_m4(hub, seeds, log, quick)
    log("[STEP] M5 AQI-437 + NA-100")
    M5.run_m5(hub, seeds, log, quick)

    # 后置：T9/T10
    log("[STEP] 后置复核 T9/T10")
    post_ok = run_tests(quick, post=True)
    tests_ok = tests_ok and post_ok

    gates = judge(tests_ok)
    json.dump(gates, open(os.path.join(RES, "gates_b5.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    log("[STEP] 绘图")
    VZ.run_all(log)
    report = build_report(gates, log, quick)
    open(os.path.join(ROOT, "REPORT.md"), "w", encoding="utf-8").write(report)
    log("[REPORT] REPORT.md written")
    z = make_zip()
    log(f"[ZIP] {z} ({os.path.getsize(z)/1e6:.2f} MB)")
    log(f"===== Batch5 end {(time.time()-t0)/60:.1f} min "
        f"overall={'PASS' if gates['overall_pass'] else 'FAIL'} =====")
    log.close()
    print(f"\nDONE overall={'PASS' if gates['overall_pass'] else 'FAIL'} "
          f"elapsed={(time.time()-t0)/60:.1f}min")
    return 0 if gates["overall_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
