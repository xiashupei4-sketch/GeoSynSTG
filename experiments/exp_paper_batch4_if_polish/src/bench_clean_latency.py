# -*- coding: utf-8 -*-
"""批次4 纯净效率基准（0 训练，只读前向；NA-100 与 NA-Large 统一口径）。

口径：warmup=20，timed=100；每次前后 torch.cuda.synchronize()；BF16 autocast；
汇报 median_ms / IQR_ms / infer_peak_mem_GB（reset_peak_memory_stats + max_memory_allocated）。
NA-Large 额外补测训练步 10 次中位数 train_step_ms 与 train_peak_mem_GB。
"""
import importlib.util
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

SRC = os.path.dirname(os.path.abspath(__file__))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import discover_b4 as D

core = D.core
M15 = D.M15
PP = D.PP
ROOT = D.ROOT
RES = os.path.join(ROOT, "results")
DEV = core.DEV
os.makedirs(RES, exist_ok=True)
SEED = 42


# ================================================================ 批次2 core（独立命名导入）
def load_core_b2():
    p = os.path.join(D.WORKSPACE, "experiments", "exp_paper_scale_multiregion",
                     "src", "core.py")
    if not os.path.isfile(p):
        p = os.path.join(D.WORKSPACE, "exp_paper_scale_multiregion", "src", "core.py")
    spec = importlib.util.spec_from_file_location("core_b2", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["core_b2"] = mod
    spec.loader.exec_module(mod)
    return mod


# ================================================================ 环境审计
def smi(query):
    try:
        out = subprocess.run(["nvidia-smi", f"--query-{query}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20)
        return out.stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"ERROR:{e}"


def _util():
    try:
        return float(smi("gpu=utilization.gpu").splitlines()[0])
    except Exception:  # noqa: BLE001
        return 100.0


def _numeric_compute():
    apps_txt = smi("compute-apps=pid,process_name,used_gpu_memory")
    apps = [ln for ln in apps_txt.splitlines() if ln.strip()]
    numeric = []
    for ln in apps:
        parts = [x.strip() for x in ln.split(",")]
        mem = parts[-1] if parts else "N/A"
        if mem not in ("N/A", "[N/A]", ""):
            try:
                if float(mem) > 0:
                    numeric.append(ln)
            except ValueError:
                pass
    return apps, numeric


def wait_clean_window(max_wait=180):
    """等待连续 3 次采样 <5% 且无 CUDA 计算进程的净窗（桌面合成噪声会间歇抬升利用率）。"""
    t0 = time.time()
    hist = []
    while time.time() - t0 < max_wait:
        apps, numeric = _numeric_compute()
        u = _util()
        hist.append(u)
        if (len(hist) >= 5 and all(v < 5 for v in hist[-3:]) and len(numeric) == 0):
            return True, hist, apps, numeric, time.time() - t0
        time.sleep(0.4)
    return False, hist, apps, numeric, time.time() - t0


def env_record(samples, waited, ok):
    gpu = smi("gpu=name,driver_version,utilization.gpu,memory.used,memory.total")
    apps_txt = smi("compute-apps=pid,process_name,used_gpu_memory")
    apps = [ln for ln in apps_txt.splitlines() if ln.strip()]
    numeric = []
    for ln in apps:
        parts = [x.strip() for x in ln.split(",")]
        mem = parts[-1] if parts else "N/A"
        if mem not in ("N/A", "[N/A]", ""):
            try:
                if float(mem) > 0:
                    numeric.append(ln)
            except ValueError:
                pass
    parts = [x.strip() for x in gpu.split(",")]
    umed = float(np.median(samples)) if samples else np.nan
    rec = dict(timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
               gpu=parts[0] if parts else "NA",
               driver=parts[1] if len(parts) > 1 else "NA",
               utilization_pct=umed,
               utilization_samples=samples,
               utilization_min=float(np.min(samples)) if samples else np.nan,
               utilization_max=float(np.max(samples)) if samples else np.nan,
               clean_window_found=bool(ok),
               clean_window_wait_s=float(waited),
               memory_used_mib=float(parts[3]) if len(parts) > 3 else np.nan,
               memory_total_mib=float(parts[4]) if len(parts) > 4 else np.nan,
               nvidia_smi_listed_processes=len(apps),
               nvidia_smi_numeric_compute_processes=len(numeric),
               compute_process_lines=apps,
               torch_version=torch.__version__, cuda_version=torch.version.cuda,
               device_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               python=sys.version.split()[0])
    json.dump(rec, open(os.path.join(RES, "clean_efficiency_env.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("[ENV]", json.dumps({k: rec[k] for k in
                               ("timestamp", "gpu", "driver", "utilization_pct",
                                "utilization_min", "utilization_max", "clean_window_found",
                                "clean_window_wait_s", "nvidia_smi_listed_processes",
                                "nvidia_smi_numeric_compute_processes",
                                "torch_version", "cuda_version")}, ensure_ascii=False))
    return rec


# ================================================================ 计时
def time_forward(model, b, hub, warm=20, timed=100):
    x, ea, rel = b["x"], b["ea"], b["rel"]
    amp = torch.cuda.is_available()
    model.eval()
    with torch.no_grad():
        for _ in range(warm):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                _ = model(x, ea, hub, rel)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(timed):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                out = model(x, ea, hub, rel)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
        peak = torch.cuda.max_memory_allocated() / 1e9
        del out
    t = np.asarray(times, np.float64)
    return dict(median_ms=float(np.median(t)), iqr_ms=float(np.quantile(t, .75) -
                                                            np.quantile(t, .25)),
                infer_peak_mem_GB=float(peak), n_warmup=warm, n_timed=timed)


def time_train(model, hub, b, loss_fn, warm=3, timed=10):
    amp = torch.cuda.is_available()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    model.train()
    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            loss = loss_fn(model, hub, b)
        loss.backward()
        opt.step()
        return loss
    for _ in range(warm):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(timed):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        step()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    peak = torch.cuda.max_memory_allocated() / 1e9
    t = np.asarray(times, np.float64)
    return dict(train_step_ms=float(np.median(t)), train_iqr_ms=float(np.quantile(t, .75) -
                                                                     np.quantile(t, .25)),
                train_peak_mem_GB=float(peak), n_train_warmup=warm, n_train_timed=timed)


# ================================================================ NA-100
def na100_specs(hub):
    B1, B15, B3 = D.BATCH1_CK, D.BATCH15_CK, D.BATCH3_CK
    yield ("GeoSynSTG", core.build("syn", hub), os.path.join(B1, f"syn_{SEED}.pt"))
    yield ("S2Transformer-Prob", M15.S2TransformerProb(hub), os.path.join(B15, f"s2t_{SEED}.pt"))
    yield ("S2Transformer+Rel", PP.S2TransformerRel(hub), os.path.join(B3, f"s2t_rel_{SEED}.pt"))
    yield ("GraphWaveNet-Prob", core.GraphWaveNet(hub), os.path.join(B1, f"gwnet_{SEED}.pt"))
    yield ("GWNet+Rel", PP.GraphWaveNetRel(hub), os.path.join(B3, f"gwnet_rel_{SEED}.pt"))
    yield ("GWNet-NoAdp", core.GraphWaveNetNoAdp(hub), os.path.join(B1, f"gwnet_noadp_{SEED}.pt"))
    yield ("Corrformer-Prob", core.Corrformer(hub), os.path.join(B1, f"corrformer_{SEED}.pt"))
    yield ("HD-TTS-Prob", M15.HDTTSProb(hub), os.path.join(B15, f"hdtts_{SEED}.pt"))
    yield ("PhysicsFormerFix", PP.PhysicsFormerFix(hub), os.path.join(B3, f"phy_fix_{SEED}.pt"))
    yield ("STGCN-Prob", core.STGCN(hub), os.path.join(B1, f"stgcn_{SEED}.pt"))
    yield ("iTransformer-Prob", core.ITransformer(), os.path.join(B1, f"itrans_{SEED}.pt"))
    yield ("PatchTST-Prob", core.build("patchtst", hub), os.path.join(B1, f"patchtst_{SEED}.pt"))


def bench_na100():
    hub = core.DataHub()
    rows = []
    for name, model, path in na100_specs(hub):
        model = model.to(DEV)
        model.load_state_dict(torch.load(path, map_location=DEV), strict=True)
        pk = sum(p.numel() for p in model.parameters()) / 1e3
        for bs in (16, 128):
            b = hub.batch(hub.h_te[:bs])
            r = time_forward(model, b, hub)
            rows.append(dict(model=name, batch_size=bs, params_k=pk, **r))
            print(f"  [NA100] {name:22s} bs={bs:3d} median={r['median_ms']:.2f}ms "
                  f"IQR={r['iqr_ms']:.2f}ms peak={r['infer_peak_mem_GB']:.2f}GB", flush=True)
            del b
            torch.cuda.empty_cache()
        del model
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "clean_latency_na100.csv"), index=False, encoding="utf-8-sig")
    return df


# ================================================================ NA-Large (557)
NA557_ORDER = ["m16syn", "m25syn", "gwnet", "g2", "m16free", "gwnet_noadp", "g1",
               "itrans", "patchtst"]
NA557_NAMES = {"m16syn": "M16-GeoSynSTG", "m25syn": "M25-GeoSynSTG",
               "gwnet": "GraphWaveNet-Prob", "g2": "G2-GlobalGeo",
               "m16free": "M16-FreeSuper", "gwnet_noadp": "GWNet-NoAdp",
               "g1": "G1-LocalGAT", "itrans": "iTransformer-Prob",
               "patchtst": "PatchTST-Prob"}


def bench_na557():
    core_b2 = load_core_b2()
    path = os.path.join(core_b2.CACHE, "na_large.npz")
    hub = core_b2.GeoHub(path, name="na_large", pair_geo=True)
    rows = []
    for kind in NA557_ORDER:
        model = core_b2.build(kind, hub).to(core_b2.DEV)
        model.load_state_dict(torch.load(os.path.join(core_b2.CKPT, "na", f"{kind}_{SEED}.pt"),
                                         map_location=core_b2.DEV), strict=True)
        pk = sum(p.numel() for p in model.parameters()) / 1e3
        b = hub.batch(hub.h_te[:16])
        r = time_forward(model, b, hub)
        btr = hub.batch(hub.h_tr[:32])
        rtr = time_train(model, hub, btr, core_b2.total_loss)
        rows.append(dict(model=NA557_NAMES[kind], kind=kind, N=int(hub.N), params_k=pk,
                         batch_size=16, **r, train_bs=32, **rtr))
        print(f"  [NA557] {NA557_NAMES[kind]:20s} median={r['median_ms']:.2f}ms "
              f"peak={r['infer_peak_mem_GB']:.2f}GB train={rtr['train_step_ms']:.1f}ms "
              f"train_peak={rtr['train_peak_mem_GB']:.2f}GB", flush=True)
        del model, b, btr
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "clean_latency_na557.csv"), index=False, encoding="utf-8-sig")
    return df


def main():
    t0 = time.time()
    ok, samples, apps, numeric, waited = wait_clean_window(180)
    env = env_record(samples, waited, ok)
    if not ok:
        print(f"[ABORT] 180s 内未等到连续 3 次 <5% 且无 CUDA 计算进程的净窗；"
              f"采样={samples}，numeric={len(numeric)}")
        return 3
    print(f"[CLEAN] 净窗已确认：等待 {waited:.1f}s，最近采样={samples[-5:]}，"
          f"CUDA 计算进程=0")
    print("[MODE] warmup=20 timed=100, synchronize before/after, BF16 autocast; seed=42")
    print("[1/2] NA-100 核心模型 ...", flush=True)
    d1 = bench_na100()
    print("[2/2] NA-Large (557) 神经模型 ...", flush=True)
    d2 = bench_na557()
    import run_b4 as R
    z = R.make_zip()
    print(f"[DONE] {len(d1)} NA-100 rows, {len(d2)} NA-557 rows, "
          f"{time.time()-t0:.1f}s; zip={os.path.basename(z)} ({os.path.getsize(z)/1e6:.2f}MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
