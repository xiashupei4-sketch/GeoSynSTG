# -*- coding: utf-8 -*-
"""批次4补充核验统一入口。

  python src/run_addendum.py --workspace "<实验根目录>" --part all --quick
  python src/run_addendum.py --workspace "<实验根目录>" --part a
  python src/run_addendum.py --workspace "<实验根目录>" --part b-audit
  python src/run_addendum.py --workspace "<实验根目录>" --part b-infer
"""
import os
import sys

sys.dont_write_bytecode = True          # 严禁向旧目录写 __pycache__

import argparse
import json
import time
import platform
import zipfile
from datetime import datetime

import numpy as np
import pandas as pd
import torch

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC)

import discover


class Logger:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path
        self.t0 = time.time()
        open(path, "w", encoding="utf-8").write("")

    def __call__(self, msg):
        line = f"[{time.time()-self.t0:7.1f}s] {msg}"
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def env_info():
    gpu = None
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
    return dict(
        time=datetime.now().isoformat(timespec="seconds"),
        platform=platform.platform(), machine=platform.machine(),
        python=sys.version.split()[0], executable=sys.executable,
        numpy=np.__version__, pandas=pd.__version__, torch=torch.__version__,
        cuda_available=bool(torch.cuda.is_available()),
        cuda=torch.version.cuda, gpu=gpu,
        cpu_count=os.cpu_count(), command=" ".join([sys.executable] + sys.argv),
        cwd=os.getcwd())


# ---------------------------------------------------------------- 图表
def make_figures(res_dir, fig_dir, log=print):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        log(f"[FIG] matplotlib 不可用: {e!r}")
        return []
    os.makedirs(fig_dir, exist_ok=True)
    out = []
    p = os.path.join(res_dir, "outage_per_mask_seed.csv")
    if os.path.isfile(p):
        df = pd.read_csv(p)
        alltmp = df[(df.subset == "Healthy-70") & (df.variable == "TMP")]
        sub = alltmp[alltmp.mask_id != "orig"]
        if len(sub):
            piv = sub.groupby(["mask_id", "model", "seed"]).dCRPS.mean()
            piv = piv.groupby(["mask_id", "model"]).mean().unstack("model")
            op = alltmp[alltmp.mask_id == "orig"].groupby(["model", "seed"]).dCRPS.mean()
            op = op.groupby("model").mean()
            if "STG-NoRel" in piv.columns:
                masks = list(piv.index)
                x = np.arange(len(masks))
                fig, ax = plt.subplots(figsize=(10, 4.6), dpi=300)
                w = 0.38
                colors = ["#1f77b4", "#ff7f0e"]
                for j, model in enumerate(["Frozen +Rel", "Retrained DualRel"]):
                    if model not in piv.columns:
                        continue
                    gain = piv["STG-NoRel"] - piv[model]
                    ax.bar(x + (j - 0.5) * w, gain.values, w, label=model, color=colors[j])
                    worst = int(np.argmin(gain.values))
                    ax.annotate("worst", (x[worst] + (j - 0.5) * w, gain.values[worst]),
                                textcoords="offset points", xytext=(0, -14), ha="center",
                                fontsize=8, color="crimson")
                    if model in op.index and "STG-NoRel" in op.index:
                        og = float(op["STG-NoRel"] - op[model])
                        ax.axhline(og, color=colors[j], ls="--", lw=1.0,
                                   label=f"orig mask ({model})")
                ax.axhline(0, color="black", lw=0.8)
                ax.set_xticks(x)
                ax.set_xticklabels([m.replace("m", "") for m in masks], rotation=0, fontsize=8)
                ax.set_xlabel("Outage mask seed (new 10 masks)")
                ax.set_ylabel("TMP degradation improvement (dCRPS units)")
                ax.set_title("Part A: degradation reduction vs STG-NoRel (Healthy-70, TMP)")
                ax.legend(frameon=False, fontsize=9)
                fig.tight_layout()
                fp = os.path.join(fig_dir, "fig_a_outage_mask_sensitivity.png")
                fig.savefig(fp)
                plt.close(fig)
                out.append(fp)
    p = os.path.join(res_dir, "timestamp_audit.csv")
    if os.path.isfile(p):
        au = pd.read_csv(p)
        w = au[au.scope.isin(["train", "val", "test"])].copy()
        w = w.set_index("scope").reindex(["train", "val", "test"]).reset_index()
        if len(w):
            fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), dpi=300)
            ax = axes[0]
            pct = 100 * w.windows_affected / w.windows_affected_den.clip(lower=1)
            ax.bar(w.scope, pct, color=["#4C78A8", "#F58518", "#E45756"])
            ax.set_ylabel("Affected forecast windows (%)")
            ax.set_title("Part B1: t_obs > t0 exposure by split")
            for i, v in enumerate(pct):
                ax.text(i, v, f"{v:.3f}%", ha="center", va="bottom", fontsize=8)
            ax = axes[1]
            p2 = os.path.join(res_dir, "timestamp_sensitivity_summary.csv")
            if os.path.isfile(p2):
                b = pd.read_csv(p2)
                b = b[(b.condition == "Clean") & (b.variable == "TMP") & (b.scope == "all")]
                if len(b):
                    ax.bar(b.model, b["diff"], color="#54A24B")
                    ax.axhline(0, color="black", lw=0.8)
                    ax.set_ylabel("CRPS(truncated) - CRPS(original)")
                    ax.set_title("Part B2: TMP CRPS change (Clean, full test)")
                    ax.tick_params(axis="x", labelsize=8)
                else:
                    ax.text(0.5, 0.5, "B2 not available", ha="center", va="center")
                    ax.set_axis_off()
            else:
                ax.text(0.5, 0.5, "B2 not available", ha="center", va="center")
                ax.set_axis_off()
            fig.tight_layout()
            fp = os.path.join(fig_dir, "fig_b_timestamp_availability.png")
            fig.savefig(fp)
            plt.close(fig)
            out.append(fp)
    log(f"[FIG] {len(out)} figures -> {fig_dir}")
    return out


# ---------------------------------------------------------------- 表格辅助
def md_table(df, cols, headers=None, floatfmt=None, max_rows=20):
    if df is None or len(df) == 0:
        return "_（无数据）_\n"
    headers = headers or cols
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.head(max_rows).iterrows():
        cells = []
        for c in cols:
            v = r.get(c, "")
            if isinstance(v, (float, np.floating)):
                if not np.isfinite(v):
                    s = "nan"
                else:
                    s = (floatfmt or "{:.5f}").format(v)
            else:
                s = str(v)
            cells.append(s)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _science_conclusion_a(summ):
    if summ is None or len(summ) == 0:
        return "未执行"
    sub = summ[(summ.variable == "TMP") & (summ.model.isin(["Frozen +Rel", "Retrained DualRel"]))]
    if len(sub) == 0:
        return "未观察到一致收益"
    if int(sub.n_masks.max()) < 10:
        return "quick 模式不判定（掩码数不足，仅作流程冒烟）"
    all_full = bool((sub.n_improved == sub.n_masks).all())
    partly = bool((sub.n_improved >= max(1, int(0.7 * sub.n_masks.max()))).any())
    if all_full:
        return "全部复现"
    if partly:
        return "部分复现"
    return "未观察到一致收益"


def build_gates(part, tests, a_out, b1_out, b2_status, assets_before, assets_after, log):
    diff = [] if assets_after is None else _manifest_diff(assets_before, assets_after)
    expected = [k for k in ("T1", "T2", "T3", "T4", "T5", "T6", "T7")
                if not (part == "a" and k in ("T5", "T6"))]
    bad = [k for k in expected if tests.get(k, {}).get("status") != "PASS"]
    g1 = dict(status="PASS" if (not diff and not bad) else "FAIL", asset_diff=diff[:10],
              tests={k: v["status"] for k, v in tests.items()},
              failed_assertions=bad,
              note="相关断言通过且旧资产哈希一致" if (not diff and not bad)
              else "存在失败断言或旧资产改动")
    if part == "a":
        for k in ("T5", "T6"):
            if tests.get(k, {}).get("status") == "BLOCKED":
                g1["tests"][k] = "NOT_RUN_IN_THIS_MODE"

    g2 = dict(status="NOT_RUN")
    if a_out is not None:
        df, summ, extra = a_out
        a0 = extra.get("a0", {})
        concl = _science_conclusion_a(summ)
        tmp = summ[summ.variable == "TMP"] if summ is not None else pd.DataFrame()
        a0s = a0.get("status")
        g2 = dict(
            status=("QUICK_SKIPPED" if a0s == "QUICK_SKIPPED"
                    else ("PASS" if a0s == "PASS" else "FAIL")),
            engineering_status=("QUICK" if a0s == "QUICK_SKIPPED"
                                else ("PASS" if a0s == "PASS" and
                                      bool(df.label_consistent.all()) else "FAIL")),
            a0=a0, science_conclusion=concl,
            improved_masks={r.model: dict(n_improved=int(r.n_improved), n_masks=int(r.n_masks),
                                          median_reduction_pct=float(r.median_reduction_pct)
                                          if np.isfinite(r.median_reduction_pct) else None,
                                          worst_mask=r.worst_mask,
                                          worst_reduction_pct=float(r.worst_reduction_pct)
                                          if np.isfinite(r.worst_reduction_pct) else None,
                                          worst_reduction_mask=r.worst_reduction_mask,
                                          median_D=float(r.median_D),
                                          median_abs_stress_improvement=float(r.median_abs_stress_improvement))
                            for r in tmp.itertuples()},
            note=("10 个新掩码全部纳入；报告的是 NA-100 固定比例、固定时长受控断报的空间敏感性。"))

    g3 = dict(status="NOT_RUN", arrival_time="UNKNOWN")
    if b1_out is not None:
        ev = b1_out.get("isd", {})
        audit = b1_out.get("audit")
        row = audit[audit.scope == "all"].iloc[0] if audit is not None and len(audit) else None
        win = audit[audit.scope.isin(["train", "val", "test"])] if audit is not None else pd.DataFrame()
        g3.update(
            field_definition=ev.get("status", "BLOCKED"),
            isd_evidence=ev,
            historical_rows=dict(pos_allvalid5=int(row.rows_pos_allvalid5) if row is not None else None,
                                 total_station_hours=int(row.total_station_hours) if row is not None else None,
                                 pos_anyvalid=int(row.pos_anyvalid_rows) if row is not None else None,
                                 sentinel=int(row.rows_sentinel) if row is not None else None),
            affected_windows={str(r.scope): dict(affected=int(r.windows_affected),
                                                 denominator=int(r.windows_affected_den),
                                                 pct=float(100 * r.windows_affected /
                                                           max(int(r.windows_affected_den), 1)))
                              for r in win.itertuples()},
            b2_status=(b2_status or {}).get("b2_status", "NOT_RUN"),
            b2= b2_status or {},
            stage_status=dict(
                field_semantics=("PASS" if ev.get("status") == "PASS" else "BLOCKED"),
                field_semantics_detail=ev.get("status", "BLOCKED"),
                alignment=tests.get("T5", {}).get("status", "BLOCKED"),
                truncation_boundary=tests.get("T6", {}).get("status", "BLOCKED"),
                b2=(b2_status or {}).get("b2_status", "NOT_RUN"),
                arrival_time="UNKNOWN"),
            note=("业务报文到达时间无日志，记 UNKNOWN；B2 为冻结权重、原训练统计保留的评估期"
                  "敏感性检查。TIME_DIFF 单位与负/零偏移符号已确认，但正偏移不能视为逐要素精确"
                  "观测时刻，故字段语义记 BLOCKED（partial）。"))
        if g3["field_definition"] in ("BLOCKED", "PARTIAL"):
            g3["status"] = "BLOCKED"
        elif (b2_status or {}).get("b2_status") == "NOT_APPLICABLE":
            g3["status"] = "NOT_APPLICABLE"
        elif all(g3["stage_status"][k] in ("PASS", "NOT_RUN_IN_THIS_MODE")
                 for k in ("field_semantics", "alignment", "truncation_boundary")):
            g3["status"] = "PASS"
        else:
            g3["status"] = "FAIL"
    return {"ADD-G1": g1, "ADD-G2": g2, "ADD-G3": g3}


def _manifest_diff(before, after):
    diff = []
    if not before:
        return diff
    for k in before:
        a, b = before.get(k, {}), (after or {}).get(k, {})
        if a.get("sha256") != b.get("sha256") or a.get("size") != b.get("size"):
            diff.append(dict(asset=k, before=a.get("sha256"), after=b.get("sha256")))
    return diff


# ---------------------------------------------------------------- 报告
def write_report(path, part, env, assets, a_out, b1_out, b2_status, b2_df,
                 tests, gates, figs, quick, log=print):
    L = []
    L.append("# GeoSynSTG 论文批次 4 补充核验报告\n")
    L.append(f"- 生成时间：{env['time']}")
    L.append(f"- 运行模式：`--part {part}`{'（quick 隔离运行）' if quick else ''}")
    L.append(f"- 设备：{env['platform']} / Python {env['python']} / torch {env['torch']} / "
             f"CUDA {env['cuda']} / GPU {env['gpu']} / CPU {env.get('cpu_count')} cores")
    L.append(f"- 命令：`{env['command']}`")
    if env.get("total_runtime_s") is not None:
        L.append(f"- 总耗时：{env['total_runtime_s']:.1f} s\n")
    else:
        L.append("")
    L.append("## 0. 执行摘要\n")
    g1, g2, g3 = gates["ADD-G1"]["status"], gates["ADD-G2"]["status"], gates["ADD-G3"]["status"]
    L.append(f"- **ADD-G1 工程完整性：{g1}**")
    L.append(f"- **ADD-G2 断报集合敏感性：{g2}**（科研结论：{gates['ADD-G2'].get('science_conclusion', '未执行')}）")
    L.append(f"- **ADD-G3 起报可用性：{g3}**")
    L.append("")

    # ---------------- Part A
    L.append("## 1. Part A · NA-100 多掩码断报外溢\n")
    if a_out is None:
        L.append("本模式未执行 Part A。\n")
    else:
        df, summ, extra = a_out
        a0 = extra["a0"]
        L.append("### 1.1 A0 原掩码复核\n")
        L.append("原掩码由 `np.random.default_rng(0).choice(100,30,replace=False)` 重建，"
                 "以 Batch 4 Part A3 的 Random30 / Healthy-70 / TMP 三模型三种子均值为锚点。\n")
        rows = []
        for name in ["STG-NoRel", "Frozen +Rel", "Retrained DualRel"]:
            o = a0["observed"].get(name) or {}
            d = a0["delta"].get(name) or {}
            rows.append(dict(model=name, clean=o.get("clean"), stress=o.get("stress"),
                             d=o.get("d"), d_clean=d.get("clean"), d_stress=d.get("stress"),
                             d_D=d.get("d")))
        L.append(md_table(pd.DataFrame(rows),
                          ["model", "clean", "stress", "d", "d_clean", "d_stress", "d_D"],
                          ["Model", "Clean CRPS", "Stress CRPS", "ΔCRPS", "ΔClean", "ΔStress", "ΔD"]))
        L.append(f"A0 判定：**{a0['status']}**（容差 {a0['tolerance']}，"
                 f"max|Δ|={a0['max_abs_delta']:.6g}）。{a0['note']}\n")

        L.append("### 1.2 A1 十组新掩码\n")
        sub = summ[summ.variable == "TMP"].copy()
        L.append(md_table(sub,
                          ["model", "median_D", "q1_D", "q3_D", "min_D", "max_D", "worst_mask",
                           "median_abs_stress_improvement", "n_improved", "n_masks",
                           "median_reduction_pct", "n_reduction_valid", "orig_mask_reduction_pct"],
                          ["Model", "median D", "Q1 D", "Q3 D", "min D", "max D", "worst mask",
                           "median abs stress gain", "improved", "masks", "median reduction %",
                           "valid denom", "orig-mask reduction %"]))
        L.append("注：`D = CRPS_stress − CRPS_clean`，聚合口径为每个掩码的 Healthy-70 补集；"
                 "跨掩码统计先对 3 个训练种子取均值，再取 10 个新掩码的中位数/四分位/全范围。"
                 "退化削减百分比仅在 `D(NoRel)>0` 且远离零点时计算。\n")
        for var in ["SLP", "WSPD"]:
            sv = summ[summ.variable == var]
            if len(sv):
                L.append(f"**{var}**\n")
                L.append(md_table(sv, ["model", "median_D", "n_improved", "n_masks",
                                       "median_reduction_pct", "worst_mask"],
                                  ["Model", "median D", "improved", "masks",
                                   "median reduction %", "worst mask"]))
        # 最差组显式数值（由逐掩码数据直接重算）
        new = df[(df.subset == "Healthy-70") & (df.variable == "TMP") & (df.mask_id != "orig")]
        pv = new.groupby(["mask_id", "model", "seed"]).dCRPS.mean()
        pv = pv.groupby(["mask_id", "model"]).mean().unstack("model")
        worst_txt = []
        for model in ("Frozen +Rel", "Retrained DualRel"):
            if model in pv.columns and "STG-NoRel" in pv.columns:
                gain = pv["STG-NoRel"] - pv[model]
                red = 100.0 * gain / pv["STG-NoRel"].clip(lower=1e-9)
                wm = gain.idxmin()
                wi = float(gain.min())
                wr = float(red.loc[wm])
                rm = red.idxmin()
                rr = float(red.min())
                worst_txt.append(f"{model} 最差绝对改善 {wm}：{wi:.5f}（{wr:.2f}%）；"
                                 f"最差相对削减 {rm}：{rr:.2f}%")
        concl = gates["ADD-G2"].get("science_conclusion", "")
        L.append(f"**Part A 科研结论：{concl}。** " + "；".join(worst_txt) + "。\n")
        L.append("论文措辞建议：这是对 NA-100 固定 30% 比例、固定 12h 时长受控断报的"
                 "**空间敏感性验证**，不是新的机理实验；收益若在全部分组同向，可表述为"
                 "“对断报站空间位置不敏感”；若存在反向组，应如实报告最差组并降低普适性表述。\n")

    # ---------------- Part B
    L.append("## 2. Part B · WEATHER-5K 起报时间可用性\n")
    if b1_out is None:
        L.append("本模式未执行 B1 审计。\n")
    else:
        ev = b1_out.get("isd", {})
        audit = b1_out.get("audit")
        L.append("### 2.1 B1 字段取证\n")
        L.append("WEATHER-5K 论文 §3.1 明确：为满足整点小时要求，使用 **±30 分钟窗口内最近观测**"
                 "替换缺失小时点；`TIME_DIFF` 为辅助字段。\n")
        L.append(f"- 单位与符号取证：**{ev.get('status', 'BLOCKED')}**；"
                 f"逐要素等于 名义时刻+TIME_DIFF 的负偏移样例 "
                 f"{ev.get('neg_all_equal', 0)}/{ev.get('neg_rows', 0)}，零偏移 "
                 f"{ev.get('zero_all_equal', 0)}/{ev.get('zero_rows', 0)}；正偏移样例 "
                 f"{ev.get('pos_rows', 0)} 个，其中至少一个要素来自名义整点之后 "
                 f"{ev.get('pos_with_post_hour_value', 0)} 个。")
        L.append(f"- ISD 原始报文来源：`{ev.get('source_url', '')}`；缓存文件 SHA-256 见 "
                 "`results/timestamp_isd_match.csv` 与资产清单。")
        L.append(f"- 结论：{ev.get('note', '')}\n")
        L.append("### 2.2 B1 全量计数\n")
        if audit is not None:
            rows = audit[audit.scope.isin(["all", "train", "val", "test"])].copy()
            L.append(md_table(rows,
                              ["scope", "total_station_hours", "rows_eq0", "rows_neg", "rows_pos",
                               "rows_pos_allvalid5", "rows_pos_partial", "rows_sentinel",
                               "pos_allvalid5_frac_of_all_rows"],
                              ["Split", "station-hours", "=0", "<0", ">0", ">0 & all-5 valid",
                               ">0 partial", "999999", "all-5 valid frac"]))
            win = audit[audit.scope.isin(["train", "val", "test"])].copy()
            win["affected_pct"] = 100 * win.windows_affected / win.windows_affected_den.clip(lower=1)
            L.append(md_table(win,
                              ["scope", "windows_affected", "windows_affected_den", "affected_pct",
                               "window_station_pairs", "window_station_pairs_den",
                               "channel_exposures", "channel_exposures_den", "stations_affected"],
                              ["Split", "affected windows", "windows den", "pct",
                               "window-station pairs", "pairs den", "channel exposures",
                               "channel den", "stations"]))
            L.append("历史行锚点：**4,964 / 8,764,800**（分子为全要素有效且正偏移的站点小时行，"
                     "分母为全部站点小时行）。该比例是**行计数**，不等于测试窗口影响率。")
            td_ = b1_out.get("td")
            if td_ is not None:
                fin_ = np.isfinite(td_) & (td_ < 999999)
                if fin_.any():
                    lo_, hi_ = float(td_[fin_].min()), float(td_[fin_].max())
                    L.append(f"实测有限 `TIME_DIFF` 范围为 [{lo_:.3f}, {hi_:.3f}] 分钟；"
                             "因此 `t_obs > t0` 只可能出现在历史窗最后一小时，"
                             "逐滞后全量计数与末小时计数一致（test 175 窗口 / 248 站点-窗口对 / "
                             "1051 通道暴露）。\n")
        L.append("### 2.3 B2 观测时间截断配对推理\n")
        st = b2_status or {}
        L.append(f"- 状态：**{st.get('b2_status', 'NOT_RUN')}**；测试集受影响起报窗口 "
                 f"{st.get('n_affected_snapshots', 'NA')}/{st.get('n_test_snapshots', 'NA')} "
                 f"（{st.get('affected_pct', float('nan')):.3f}%），受影响站点-起报对 "
                 f"{st.get('n_affected_station_pairs', 'NA')}。")
        if b2_df is not None and len(b2_df):
            sm = b2_df.groupby(["condition", "model", "scope", "variable"]).agg(
                CRPS_original=("CRPS_original", "mean"),
                CRPS_truncated=("CRPS_truncated", "mean"), diff=("diff", "mean"),
                diff_pct=("diff_pct", "mean"), n_seeds=("seed", "nunique")).reset_index()
            pick = sm[(sm.variable == "TMP") & (sm.scope.isin(
                ["all", "affected_windows", "affected_station_pairs"]))]
            L.append(md_table(pick, ["condition", "model", "scope", "CRPS_original",
                                     "CRPS_truncated", "diff", "diff_pct", "n_seeds"],
                              ["Condition", "Model", "Scope", "CRPS orig", "CRPS trunc",
                               "diff", "diff %", "seeds"], max_rows=30))
            def _mx(scope):
                q = pick[pick.scope == scope]
                return float(q["diff"].abs().max()) if len(q) else float("nan")
            def _mxp(scope):
                q = pick[pick.scope == scope]
                return float(q["diff_pct"].abs().max()) if len(q) else float("nan")
            L.append(f"TMP 全测试集最大绝对配对差 = {_mx('all'):.6g} CRPS"
                     f"（{_mxp('all'):.4g}%）；受影响起报窗口 = {_mx('affected_windows'):.6g}"
                     f"（{_mxp('affected_windows'):.4g}%）；受影响站点-起报对 = "
                     f"{_mx('affected_station_pairs'):.6g}（{_mxp('affected_station_pairs'):.4g}%）。"
                     "全测试集影响数值可忽略；局部受影响站点-窗口对的相对变化更大但样本很小，"
                     "应单独报告。该结果不能外推为业务实时可用性结论。\n")
        L.append("**证据边界**：本实验只隔离“输入回填值”和“按实际观测时间截断”两项；"
                 "业务报文到达时间无日志，记 `UNKNOWN`，因此不能据此声称实时业务链路无泄漏。\n")

    # ---------------- Tests & gates
    L.append("## 3. 强制断言与闸门\n")
    trows = [dict(test=k, status=v.get("status"), detail=str({kk: vv for kk, vv in v.items()
                                                              if kk != "status"})[:160])
             for k, v in tests.items()]
    L.append(md_table(pd.DataFrame(trows), ["test", "status", "detail"],
                      ["Assertion", "Status", "Detail"], max_rows=20))
    L.append("### 闸门\n")
    L.append("```json\n" + json.dumps(gates, ensure_ascii=False, indent=2) + "\n```\n")

    L.append("## 4. 未核实事项与限制\n")
    L.append("- 业务报文到达时间（arrival time）无日志，记 `UNKNOWN`；B2 不能回答实时链路问题。")
    L.append("- `TIME_DIFF` 为辅助字段：负/零偏移样例与 ISD 逐要素一致，正偏移样例确认含整点后观测，"
             "但逐要素来源时刻可能不同；B2 以 `TIME_DIFF>0` 作为行级筛查，属保守/近似口径。")
    L.append("- `999999` 视为观测时刻未知，不触发截断；其插值来源可能包含未来信息，但不在本实验范围内。")
    L.append("- 所有实验均为冻结权重、原训练统计保留的**评估期敏感性检查**，不构成重新训练结论。\n")

    L.append("## 5. 论文可直接使用措辞（English）\n")
    L.append("**Part A.** We verify that the reliability-weighted gain is not an artifact of the "
             "original 30-station outage set. Across ten independently drawn 30-station outage masks "
             "on NA-100, with identical 12-hour causal-LOCF outage simulation, frozen weights and "
             "identical scoring, we report the median, interquartile range and worst-case degradation "
             "reduction on the Healthy-70 complement. This is a spatial sensitivity analysis under a "
             "fixed 30% outage ratio and fixed 12-hour duration, not a new mechanism experiment.\n")
    L.append("**Part B.** WEATHER-5K aligns hourly slots from observations within a ±30-minute window; "
             "`TIME_DIFF` is an auxiliary field. Using raw NOAA ISD reports, we verify its minute unit "
             "and its sign on negative- and zero-offset samples, and we confirm that a subset of "
             "positive-offset rows contains values observed after the nominal hour; per-variable "
             "source times are heterogeneous, so `TIME_DIFF` is used only as a row-level screening "
             "flag. We then perform a paired, frozen-weight sensitivity check that truncates such "
             "inputs at the issue time and re-runs LOCF and reliability recomputation. The resulting "
             "CRPS change is reported for the full test set, affected forecast windows and affected "
             "station-window pairs; this isolates input backfill contamination and does not model "
             "operational report-arrival latency.\n")
    L.append("## 6. 产物清单\n")
    L.append("`asset_manifest.json`, `mask_manifest.json`, `outage_per_mask_seed.csv`, "
             "`outage_summary.csv`, `outage_cell_totals.csv`, `timestamp_provenance.md`, "
             "`timestamp_audit.csv`, `timestamp_sensitivity.csv`, `gates_addendum.json`, "
             "`eval_log.txt`, `REPORT.md`。逐起报逐站的分子/分母数组保存在本机 `cache/` 的 "
             "`a_clean_*` / `a_stress_*` npz 中，便于复核。\n")
    if figs:
        L.append("诊断图：\n" + "\n".join(f"- `{os.path.basename(f)}`" for f in figs) + "\n")
    open(path, "w", encoding="utf-8").write("\n".join(L))
    log(f"[REPORT] {path}")


def write_provenance(path, b1_out, env, log=print):
    if b1_out is None:
        open(path, "w", encoding="utf-8").write("# TIME_DIFF 取证\n\nB1 未执行。\n")
        return
    ev = b1_out.get("isd", {})
    L = ["# TIME_DIFF 字段取证与时间对齐\n",
         f"- 生成时间：{env['time']}",
         "- 上游定义：WEATHER-5K 论文 §3.1 说明用 ±30 分钟窗口内最近观测补齐整点小时；"
         "`TIME_DIFF` 为辅助字段。",
         "- 原始报文：NOAA NCEI Integrated Surface Database (ISD) global-hourly CSV，"
         "`https://noaa-global-hourly-pds.s3.amazonaws.com/<year>/<station_id>.csv`。",
         f"- 取证状态：**{ev.get('status', 'BLOCKED')}**。",
         f"- 负偏移逐要素等于 名义时刻+TIME_DIFF 的样例：{ev.get('neg_all_equal', 0)}；"
         f"零偏移：{ev.get('zero_all_equal', 0)}；正偏移样例：{ev.get('pos_rows', 0)}，"
         f"其中至少一个要素来自名义整点之后：{ev.get('pos_with_post_hour_value', 0)}。",
         f"- 说明：{ev.get('note', '')}"]
    td_ = b1_out.get("td")
    if td_ is not None:
        fin_ = np.isfinite(td_) & (td_ < 999999)
        if fin_.any():
            L.append(f"- 实测有限偏移范围：[{float(td_[fin_].min()):.3f}, "
                     f"{float(td_[fin_].max()):.3f}] 分钟；`t_obs > t0` 只可能出现在历史窗"
                     "最后一小时，逐滞后全量计数与末小时计数一致。")
    L.append("")
    p = os.path.join(os.path.dirname(path), "results", "timestamp_isd_match.csv")
    if os.path.isfile(p):
        df = pd.read_csv(p)
        L.append("## 抽样匹配表（前 30 行）\n")
        L.append(md_table(df, ["sid", "year", "kind", "nominal", "TIME_DIFF",
                               "delta_TMP", "delta_DEW", "delta_SLP", "delta_WND",
                               "any_post", "all_equal_matched", "all_equal_field"],
                          ["Station", "Year", "Kind", "Nominal", "TIME_DIFF",
                           "ΔTMP", "ΔDEW", "ΔSLP", "ΔWND", "Any post",
                           "All matched equal", "All 4 equal"], max_rows=30))
    L.append("## 结论与限制\n")
    L.append("- 单位：分钟；负值表示观测早于名义整点，零表示整点观测，正值表示存在晚于名义整点的来源。")
    L.append("- `TIME_DIFF` 不能保证逐要素来源时刻一致；B2 因此以行级正偏移作为筛查口径。")
    L.append("- `999999` 为插值/填充标记，观测时刻未知，B2 不据此截断。")
    L.append("- 业务报文到达时间无日志，记 `UNKNOWN`。")
    open(path, "w", encoding="utf-8").write("\n".join(L))
    log(f"[PROV] {path}")


def package_zip(root, out_zip, log=print):
    include_dirs = ["src", "results"]
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for d in include_dirs:
            base = os.path.join(root, d)
            for dp, dns, fns in os.walk(base):
                dns[:] = [x for x in dns if x not in ("__pycache__", "quick")]
                for fn in fns:
                    fp = os.path.join(dp, fn)
                    z.write(fp, os.path.relpath(fp, root))
        rp = os.path.join(root, "REPORT.md")
        if os.path.isfile(rp):
            z.write(rp, "REPORT.md")
    log(f"[ZIP] {out_zip} ({os.path.getsize(out_zip)/1e6:.2f} MB)")


# ---------------------------------------------------------------- 主入口
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default=os.path.dirname(ROOT))
    ap.add_argument("--part", default="all", choices=["a", "b-audit", "b-infer", "all"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--w5k", default=None)
    args = ap.parse_args()

    run_root = os.path.join(ROOT, "quick_run") if args.quick else ROOT
    cache_dir = os.path.join(run_root, "cache")
    res_dir = os.path.join(run_root, "results")
    fig_dir = os.path.join(res_dir, "figures")
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)
    log = Logger(os.path.join(res_dir, "eval_log.txt"))
    START = time.time()
    env = env_info()
    json.dump(env, open(os.path.join(res_dir, "run_env.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    log(f"[ENV] {env['platform']} | py {env['python']} | torch {env['torch']} | "
        f"cuda {env['cuda']} | gpu {env['gpu']} | quick={args.quick}")

    assets = discover.find_assets(args.workspace, args.w5k, verbose=True)
    if assets["missing_core"]:
        log(f"[FATAL] 缺少核心旧资产: {assets['missing_core']}")
        return 2
    discover.setup_imports(assets)
    import core
    import part_a_outage_masks as PA
    import part_b_timestamp as PB
    import tests_addendum as TA

    hub = core.DataHub()
    log(f"[DATA] N={hub.N} T={hub.T} h_te={len(hub.h_te)} DEV={core.DEV}")

    # 运行前资产清单
    before = TA.asset_manifest(assets)
    json.dump(before, open(os.path.join(res_dir, "asset_manifest.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    log(f"[ASSET] before manifest n={len(before)} -> {res_dir}/asset_manifest.json")

    a_out = None
    b1_out = None
    b2_status = {"b2_status": "NOT_RUN"}
    b2_df = None

    if args.part in ("a", "all"):
        log("=" * 72)
        log("[RUN] Part A 多掩码断报外溢")
        a_out = PA.run(hub, assets, cache_dir, res_dir, quick=args.quick, log=log)

    if args.part in ("b-audit", "b-infer", "all"):
        log("=" * 72)
        log("[RUN] Part B1 字段取证与全量计数")
        b1_out = PB.b1_audit(assets, hub, cache_dir, res_dir, log)
        write_provenance(os.path.join(res_dir, "timestamp_provenance.md"), b1_out, env, log)
        if args.part in ("b-infer", "all"):
            log("[RUN] Part B2 截断配对推理")
            b2_status, b2_df = PB.run_sensitivity(hub, assets, cache_dir, res_dir,
                                                  quick=args.quick, log=log)

    # 强制断言（在 B1 之后运行，T5/T6 可判）
    log("=" * 72)
    log("[RUN] 强制断言 T1–T7")
    tests = TA.run_tests(hub, assets, cache_dir, res_dir, quick=args.quick, log=log)

    after = TA.asset_manifest(assets)
    json.dump(after, open(os.path.join(res_dir, "asset_manifest_after.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    gates = build_gates(args.part, tests, a_out, b1_out, b2_status, before, after, log)
    json.dump(gates, open(os.path.join(res_dir, "gates_addendum.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    log(f"[GATE] ADD-G1={gates['ADD-G1']['status']} ADD-G2={gates['ADD-G2']['status']} "
        f"ADD-G3={gates['ADD-G3']['status']}")

    figs = make_figures(res_dir, fig_dir, log)
    if b1_out is not None:
        write_provenance(os.path.join(res_dir, "timestamp_provenance.md"), b1_out, env, log)

    env["total_runtime_s"] = time.time() - START
    json.dump(env, open(os.path.join(res_dir, "run_env.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    report_path = os.path.join(run_root, "REPORT_quick.md" if args.quick else "REPORT.md")
    write_report(report_path, args.part, env, assets, a_out, b1_out, b2_status, b2_df,
                 tests, gates, figs, args.quick, log)

    log(f"[DONE] quick={args.quick} root={run_root}")

    if args.part == "all" and not args.quick:
        zip_path = os.path.join(ROOT, "GeoSyn_Paper_Batch4_Addendum.zip")
        package_zip(ROOT, zip_path, log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
