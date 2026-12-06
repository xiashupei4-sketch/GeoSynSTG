# -*- coding: utf-8 -*-
"""Zero-data, zero-weight verification of the headline numbers in the paper.

The script only reads the authoritative CSVs shipped under experiments/*/results.
It uses the Python standard library so it can run in a bare environment.

Exit code 0 iff every assertion passes.
"""
import csv
import json
import os
import sys

sys.dont_write_bytecode = True

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(REPO, "experiments")
RESULTS = []


def read_csv(rel):
    path = os.path.join(EXP, rel)
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def num(row, key):
    return float(row[key])


def check(name, got, want, tol, note=""):
    ok = got is not None and abs(got - want) <= tol
    RESULTS.append((name, ok, got, want, tol, note))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: got={got} want={want} tol={tol} {note}")
    return ok


def get(rows, **conds):
    out = [r for r in rows if all(str(r.get(k, "")) == str(v) for k, v in conds.items())]
    return out


def one(rows, **conds):
    hit = get(rows, **conds)
    return hit[0] if hit else None


def main():
    # ---------------------------------------------------------------- manifests
    def count(rel):
        return len(read_csv(rel))

    n_na = count("exp_paper_batch1_5/results/na100_station_manifest.csv")
    n_aqi = count("exp_paper_batch4_if_polish/results/aqi_station_manifest.csv")
    n_census = count("exp_paper_scale_multiregion/results/global_station_census.csv")
    check("manifest NA-100 rows", n_na, 100, 0)
    check("manifest AQI-437 rows", n_aqi, 326, 0)
    check("manifest global census >= 557", n_census, 557, 10 ** 6)

    # ---------------------------------------------------------------- Fig. 1b / PatchTST 1.4181
    rows = read_csv("exp_paper_batch5_final_infer/results/m5_na100_per_seed_summary.csv")
    vals = [num(r, "CRPS_random30_healthy") for r in rows
            if r["model"] == "PatchTST-Prob" and r["variable"] == "TMP"]
    got = sum(vals) / len(vals) if vals else None
    check("NA-100 PatchTST TMP Random-30 Healthy-70 CRPS", got, 1.4181, 5e-5,
          f"n_seeds={len(vals)}")

    # ---------------------------------------------------------------- Table 1
    rows = read_csv("exp_paper_batch5_final_infer/results/m1_imputation_counterfactual.csv")

    def cf(scen, sub, scheme, var="TMP", backbone="stg"):
        r = one(rows, backbone=backbone, scheme=scheme, scenario=scen,
                subset=sub, variable=var)
        if r is None:
            raise KeyError(f"missing counterfactual row {backbone}/{scheme}/{scen}/{sub}/{var}")
        return r

    table1 = [
        ("LOCF", "Random30", "Healthy-70", 1.4210),
        ("LOCF", "Regional25", "Healthy_1Hop", 1.5174),
        ("IDW-Global8(m=0)", "Random30", "Healthy-70", 1.3006),
        ("IDW-Global8(m=0)", "Regional25", "Healthy_1Hop", 1.3570),
        ("Frozen+Rel(LOCF)", "Random30", "Healthy-70", 1.2583),
        ("Frozen+Rel(LOCF)", "Regional25", "Healthy_1Hop", 1.3641),
    ]
    for scheme, scen, sub, want in table1:
        check(f"Table 1 {scheme} {scen}/{sub} TMP", num(cf(scen, sub, scheme), "CRPS_stress"),
              want, 5e-5)

    # ---------------------------------------------------------------- Table 2 reductions
    def reduction(backbone, var):
        locf = cf("Random30", "Healthy-70", "LOCF", var, backbone)
        froz = cf("Random30", "Healthy-70", "Frozen+Rel(LOCF)", var, backbone)
        clean_locf = num(locf, "CRPS_clean")
        clean_froz = num(froz, "CRPS_clean")
        d0 = num(locf, "CRPS_stress") - clean_locf
        d1 = num(froz, "CRPS_stress") - clean_froz
        return 100.0 * (d0 - d1) / d0

    for backbone, var, want in [("stg", "TMP", 91.5), ("stg", "SLP", 93.4),
                                ("s2t", "TMP", 95.2), ("s2t", "SLP", 93.8),
                                ("gwnet", "TMP", 94.2), ("gwnet", "SLP", 90.5)]:
        check(f"Table 2 frozen reduction {backbone}/{var}", reduction(backbone, var),
              want, 0.06)

    # ---------------------------------------------------------------- NA-Large (557)
    rows = read_csv("exp_paper_scale_multiregion/results/na_main.csv")
    for var, want in [("TMP", 1.2806), ("WSPD", 0.9575), ("SLP", 1.1773), ("WB", 0.9702)]:
        r = one(rows, model="M25-GeoSynSTG", variable=var)
        check(f"NA-Large M25 {var} CRPS", num(r, "CRPS_mean") if r else None, want, 5e-5)

    eff = read_csv("exp_paper_batch4_if_polish/results/clean_latency_na557.csv")
    m25 = one(eff, model="M25-GeoSynSTG", N="557")
    gw = one(eff, model="GraphWaveNet-Prob", N="557")
    check("NA-Large M25 latency ms (bs=16)", num(m25, "median_ms") if m25 else None,
          19.77, 5e-3)
    check("NA-Large GWNet latency ms (bs=16)", num(gw, "median_ms") if gw else None,
          44.78, 5e-3)
    check("NA-Large M25 train peak GB", num(m25, "train_peak_mem_GB") if m25 else None,
          3.37, 5e-3)
    check("NA-Large GWNet train peak GB", num(gw, "train_peak_mem_GB") if gw else None,
          9.21, 5e-3)

    # ---------------------------------------------------------------- AQI-437 Table 5B
    rows = read_csv("exp_paper_batch5_final_infer/results/m5_aqi_frozen_2x2.csv")
    for scen, want in [("Clean", 0.3150), ("SevereMissNbr", 0.3397),
                       ("Random30-Healthy70", 0.3172), ("Regional25-1Hop", 0.3088)]:
        r = one(rows, config="(1,1)", scenario=scen)
        check(f"AQI-437 frozen GeoSynSTG {scen}", num(r, "CRPS") if r else None, want, 5e-5)

    # ---------------------------------------------------------------- Batch 6 official point forecasts
    rows = read_csv("exp_paper_batch6_official_verify/results/official_clean_compare.csv")

    def clean(model, var, col):
        r = one(rows, model=model, variable=var)
        return num(r, col) if r else None

    for model, var, mae, rmse in [
            ("OfficialS2T-Original", "TMP", 1.9279, 2.6723),
            ("OfficialPatchTST", "TMP", 2.7157, 3.6794)]:
        check(f"B6 clean {model}/{var} MAE", clean(model, var, "MAE_mean"), mae, 5e-5)
        check(f"B6 clean {model}/{var} RMSE", clean(model, var, "RMSE_mean"), rmse, 5e-5)

    r30 = read_csv("exp_paper_batch6_official_verify/results/official_random30.csv")

    def r30row(model, var, subset):
        return one(r30, model=model, variable=var, subset=subset)

    r = r30row("OfficialS2T-Original", "TMP", "All-100")
    check("B6 Random30 All-100 S2T-orig TMP MAE", num(r, "MAE") if r else None, 2.4984, 5e-5)
    check("B6 Random30 All-100 S2T-orig TMP RMSE", num(r, "RMSE") if r else None, 3.4267, 5e-5)

    r = r30row("OfficialS2T-Frozen0.05", "TMP", "Healthy-70")
    check("B6 Random30 Healthy-70 frozen S2T TMP MAE", num(r, "MAE") if r else None,
          1.9592, 5e-5)
    check("B6 Random30 Healthy-70 frozen S2T TMP RMSE", num(r, "RMSE") if r else None,
          2.7113, 5e-5)
    check("B6 Random30 Healthy-70 frozen S2T MAE reduction",
          num(r, "reduction_MAE_pct") if r else None, 87.51, 0.06)
    check("B6 Random30 Healthy-70 frozen S2T RMSE reduction",
          num(r, "reduction_RMSE_pct") if r else None, 89.24, 0.06)

    reg = read_csv("exp_paper_batch6_official_verify/results/official_regional25.csv")

    def regrow(model, var, subset):
        return one(reg, model=model, variable=var, subset=subset, scope="Mean3")

    r = regrow("OfficialS2T-Frozen0.05", "TMP", "Healthy-1Hop")
    check("B6 Regional25 1-Hop frozen S2T TMP MAE", num(r, "MAE") if r else None,
          2.0551, 5e-5)
    check("B6 Regional25 1-Hop frozen S2T TMP RMSE", num(r, "RMSE") if r else None,
          2.8308, 5e-5)
    check("B6 Regional25 1-Hop frozen S2T MAE reduction",
          num(r, "reduction_MAE_pct") if r else None, 53.90, 0.06)

    p = os.path.join(EXP, "exp_paper_batch6_official_verify/results/param_count.json")
    pc = json.load(open(p, encoding="utf-8"))
    check("B6 official S2T params", pc.get("OfficialS2T-Original"), 25893079, 0)
    check("B6 official PatchTST params", pc.get("OfficialPatchTST"), 6387736, 0)

    # ---------------------------------------------------------------- summary
    n_pass = sum(1 for x in RESULTS if x[1])
    print("\n" + "=" * 72)
    print(f"VERIFY SUMMARY: {n_pass}/{len(RESULTS)} assertions passed")
    bad = [x for x in RESULTS if not x[1]]
    if bad:
        for x in bad:
            print(f"  FAILED: {x[0]} got={x[2]} want={x[3]}")
        return 1
    print("ALL ARCHIVED HEADLINE NUMBERS MATCH.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
