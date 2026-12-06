# GeoSynSTG — When Spatial Fusion Hurts Healthy Stations

Official code and result release for the paper

> **When Spatial Fusion Hurts Healthy Stations: Reliability-Discounted Aggregation for
> Environmental Sensor Networks under Outages**
> *(submitted to Engineering Applications of Artificial Intelligence)*

The repository contains the full training/evaluation code of **GeoSynSTG**, the
zero-parameter **source-reliability discounting** operator, all baselines used in the
paper, and the authoritative CSV/JSON/PNG results that back every number and figure.
It does **not** redistribute any third-party raw data or derived data arrays.

---

## 1. What is in this repository

```
GeoSynSTG-EAAI-PublicRepo/
├── README.md
├── LICENSE                            MIT (code only)
├── requirements.txt
├── environment_verified.json          sanitized software/hardware snapshot
├── .gitignore
├── manifests/                         station lists (no observations)
│   ├── na100_station_manifest.csv
│   ├── global_station_census.csv
│   └── aqi_station_manifest.csv
├── scripts/
│   ├── run_reproduce.py               unified entry point
│   ├── verify_archived_results.py     zero-data / zero-weight verification
│   ├── make_figures.py                regenerates all 6 paper figures (PDF + 300-dpi PNG)
│   └── download_aqi.py                official AQI-437 download helper
├── figures/                           publication-ready Fig. 1–6 (PDF + 300-dpi PNG)
├── experiments/
│   ├── exp_geosyn_causal_ablation/    causal isolation + ablation
│   ├── exp_paper_main_baselines/      NA-100 main benchmark + 9 baselines
│   ├── exp_paper_batch1_5/            2×2 reliability ablation + 2024–26 baselines
│   ├── exp_paper_scale_multiregion/   NA-Large / EU / EA / unseen stations
│   ├── exp_paper_batch3_wrapup/       plug-and-play + physics-fix
│   ├── exp_paper_batch4_if_polish/    NA-100 10-mask audit + outage aug + AQI-437
│   ├── exp_paper_batch4_addendum/     mask sensitivity + timestamp audit
│   ├── exp_paper_batch5_final_infer/  frozen-weight inference audit (Batch 5)
│   └── exp_paper_batch6_official_verify/ official S²Transformer/PatchTST (Batch 6)
└── checkpoints_manifest/
    └── CHECKPOINTS_SHA256.json        paths/sizes/SHA-256 of released weights
```

Each experiment keeps its original `src/` and the authoritative `results/` files.
Long console/training logs, stale intermediate CSVs, ERA5-YRD material and all
`__pycache__` are intentionally removed.

Weights are **not** in this GitHub-sized tree. They are shipped separately in
`GeoSynSTG-EAAI-Checkpoints/` (see §6).

---

## 2. Environment

The paper experiments were run with:

| Component | Version |
|---|---|
| Python | 3.10.9 |
| PyTorch | 2.7.1 + CUDA 11.8 |
| NumPy | 1.26.4 |
| pandas | 2.3.3 |
| SciPy | 1.15.3 |
| matplotlib | 3.10.9 |
| scikit-learn | 1.7.2 |
| h5py | 3.16.0 |
| PyTables | 3.10.1 |
| GPU | NVIDIA RTX 4090 (48 GB / 49,140 MiB) |

Install:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux:   source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
# CUDA 11.8 build of PyTorch (recommended, matches the paper):
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
```

A CPU-only installation also runs the code and the zero-data checks, but a full
retraining campaign is only practical on a CUDA GPU. `torch.cuda.is_available()`
is used to select the device automatically.

---

## 3. Data access and licenses (read this first)

**No raw or derived data arrays are included in this repository.** You must obtain
the two datasets yourself.

### 3.1 WEATHER-5K (main benchmark)

* Source: Han et al. (2026), `taohan10200/WEATHER-5K`.
* License: **CC BY-NC-ND 4.0**. The license forbids redistribution of the raw
  observations and of derived data arrays. For this reason no `.csv`, `.npz`,
  `.npy` cache or `.nc` file is shipped here.
* Expected layout of the directory you pass to the code:

```
WEATHER-5K/
├── meta_info.json
└── global_weather_stations/
    ├── <station_id>.csv
    └── ...
```

Each station CSV has `DATE, LONGITUDE, LATITUDE, TMP, DEW, WND_ANGLE, WND_RATE,
SLP, MASK, TIME_DIFF`, hourly from 2014-01-01 to 2023-12-31 (87,648 rows).

Point the code at it with `--weather5k-dir` or `GEOSYN_WEATHER5K_DIR`.

### 3.2 AQI-437 (cross-domain benchmark)

* Source: Zheng et al. (2015); processed release by TorchSpatiotemporal
  (`TorchSpatiotemporal/ProcessedDatasets`, tag `v1.0.0`, asset
  `air/air_quality.zip`). The archive contains `full437.h5` and `small36.h5`.
* Official page:
  `https://huggingface.co/datasets/TorchSpatiotemporal/ProcessedDatasets`
* Download helper (official URL, optional mirror):

```bash
python scripts/download_aqi.py --out-dir ./data
# or: python scripts/download_aqi.py --out-dir ./data --mirror
```

Point the code at the file with `--aqi-h5` or `GEOSYN_AQI_H5`.

### 3.3 What is deliberately absent

* No `WEATHER-5K` CSV or `.npz/.npy` cache (CC BY-NC-ND 4.0).
* No `full437.h5`, `small36.h5` or `air_quality.zip`.
* No `.nc` file and no ERA5-YRD code/result/checkpoint (outside the EAAI scope).
* No training console logs, drafts, personal files or `__pycache__`.

---

## 4. Three levels of reproduction

All commands are run from the repository root.

### Level 0 — verify the paper numbers without any data (seconds)

```bash
python scripts/run_reproduce.py verify
```

This reads only `experiments/*/results/*.csv` and asserts 43 headline numbers
(Fig. 1b PatchTST anchor, Table 1 imputation counterfactual, Table 2 frozen
reductions, NA-Large efficiency, AQI-437 frozen rows). It must print
`43/43 assertions passed` and exit with code 0.

To regenerate all 6 publication figures (`Fig1_ranking_reversal` through
`Fig6_aqi_replication`, both vector PDF and 300-dpi PNG) directly from the
archived CSVs into `figures/`, or to verify the complete set of publication and
suite diagnostic figures:

```bash
python scripts/make_figures.py          # regenerates figures/Fig1..Fig6.{pdf,png}
python scripts/make_figures.py --check  # verifies paper figures + 24 suite PNGs
```

### Level 1 — frozen-weight inference audit (needs weights, no retraining)

1. Download `GeoSynSTG-EAAI-Checkpoints-v1.0.0.zip` from
   [GitHub Release `v1.0.0`](https://github.com/xiashupei4-sketch/GeoSynSTG/releases/tag/v1.0.0),
   unpack it, and merge `experiments/` into the repository root:

```bash
unzip GeoSynSTG-EAAI-Checkpoints-v1.0.0.zip
cp -r GeoSynSTG-EAAI-Checkpoints/experiments/* ./experiments/
```

2. Build the NA-100 causal cache (needed by the audit) from your WEATHER-5K copy:

```bash
python scripts/run_reproduce.py prep \
  --weather5k-dir /path/to/WEATHER-5K \
  --aqi-h5 /path/to/full437.h5 \
  --domains na100
```

3. Run the Batch-5 tests and the inference audit:

```bash
python scripts/run_reproduce.py infer-audit --quick \
  --weather5k-dir /path/to/WEATHER-5K \
  --aqi-h5 /path/to/full437.h5
```

This reproduces M1 (imputation counterfactual), M2 (frozen 2×2 / Property 1),
M3 (ε sweep and OutageAug composition), M4 (onset/recovery) and M5 (AQI-437,
NA-100 frozen-vs-dual reliability). It writes to
`experiments/exp_paper_batch5_final_infer/results/` and never modifies weights.

### Level 2 — retrain from raw data

```bash
# Build NA-100 plus NA-Large / EU-Full / EA-Full / EU-LowObs caches
python scripts/run_reproduce.py prep \
  --weather5k-dir /path/to/WEATHER-5K \
  --aqi-h5 /path/to/full437.h5 \
  --domains all

# One suite at a time (use --quick for a smoke run, --seeds N for seed count)
python scripts/run_reproduce.py run --suite exp_paper_main_baselines --quick --seeds 1
python scripts/run_reproduce.py run --suite exp_paper_batch1_5
python scripts/run_reproduce.py run --suite exp_geosyn_causal_ablation
python scripts/run_reproduce.py run --suite exp_paper_scale_multiregion
python scripts/run_reproduce.py run --suite exp_paper_batch3_wrapup --quick
python scripts/run_reproduce.py run --suite exp_paper_batch4_if_polish --quick
python scripts/run_reproduce.py run --suite exp_paper_batch4_addendum --quick
python scripts/run_reproduce.py run --suite exp_paper_batch5_final_infer --quick

# Batch 6 (official third-party models); see §5.1
python scripts/run_reproduce.py run-b6 --quick \
  --s2t-repo /path/to/S2Transformer --w5k-repo /path/to/WEATHER-5K
```

Notes:

* `prep --domains all` reads roughly one thousand station CSVs and is the longest
  preprocessing step. `--domains na100` is enough for the main benchmark and the
  Batch-5 audit.
* For `exp_paper_batch5_final_infer`, `--seeds` is a comma-separated list
  (`--seeds 42,102,202`); for the other suites it is a seed count.
* Each suite writes to its own `results/` and `checkpoints/`. `checkpoints/` is
  ignored by Git; the archived files in `results/` are not overwritten unless a
  run completes successfully.

---

## 5. Mapping from paper items to files

| Paper item | Authoritative result |
|---|---|
| Fig. 1b/c ranking reversal | `exp_paper_batch1_5/results/outage_random30_stratified.csv`, `outage_regional_block25.csv`; `exp_paper_batch5_final_infer/results/m1_imputation_counterfactual.csv`, `m5_na100_per_seed_summary.csv` |
| Table 1 imputation counterfactual | `exp_paper_batch5_final_infer/results/m1_imputation_counterfactual.csv`, `m1_imputation_bootstrap.csv` |
| Table 2 cross-backbone frozen & retrained discounting | `exp_paper_batch5_final_infer/results/m1_imputation_counterfactual.csv`, `exp_paper_batch3_wrapup/results/plugplay_{random30,regional25}.csv`, `exp_paper_batch4_if_polish/results/zeroshot_plugplay_compare.csv`, `exp_paper_batch4_addendum/results/outage_summary.csv` |
| Table 3 clean benchmark | `exp_paper_main_baselines/results/metrics_summary.csv`, `exp_paper_batch1_5/results/metrics_summary.csv`, `exp_paper_batch4_if_polish/results/clean_latency_na100.csv` |
| Fig. 3 Property 1 / path dissection | `exp_paper_batch5_final_infer/results/m2_supernode_mass_audit.csv`, `m2_frozen_2x2_interaction.csv` |
| Fig. 4 onset / recovery / ε | `exp_paper_batch5_final_infer/results/m4_onset_trajectory.csv`, `m4_recovery_trajectory.csv`, `m3_eps_sweep_mean3.csv` |
| Table 4 unseen stations | `exp_paper_scale_multiregion/results/inductive_unseen_summary.csv` |
| Fig. 5 NA-Large scaling | `exp_paper_scale_multiregion/results/na_main.csv`, `na_large_efficiency.csv`, `exp_paper_batch4_if_polish/results/clean_latency_na557.csv` |
| Table 5A EU-LowObs | `exp_paper_scale_multiregion/results/eu_lowobs_summary.csv` |
| Table 5B / Fig. 6 AQI-437 | `exp_paper_batch5_final_infer/results/m5_aqi_*fixed*.csv`, `m5_aqi_frozen_2x2.csv`, `m5_aqi_zeroshot_plugplay.csv` |
| 10-mask robustness | `exp_paper_batch4_addendum/results/outage_summary.csv`, `outage_per_mask_seed.csv` |
| Efficiency provenance | `exp_paper_batch4_if_polish/results/clean_latency_na100.csv`, `clean_latency_na557.csv` |
| Batch 6 official point forecasts (physical MAE/RMSE) | `exp_paper_batch6_official_verify/results/official_clean_compare.csv`, `official_random30.csv`, `official_regional25.csv`, `official_10masks_summary.csv` |
| Batch 6 attention-mass diagnostic | `exp_paper_batch6_official_verify/results/official_s2t_mass_audit.csv` (measured mass only; see §5.1 note) |

Publication figures live in `figures/` (`Fig1`–`Fig6`, regenerated via `scripts/make_figures.py`); suite-level diagnostic PNGs live under `experiments/*/results/figures/`.

---

## 5.1 Batch 6 — Official Third-Party Point-Forecast Verification on NA-100

Batch 6 re-runs the *official* upstream implementations under the same causal
NA-100 protocol, to separate "our re-implementation" from "the official model
itself". It reports **physical MAE / RMSE only** (never mixed with probabilistic
CRPS).

Official sources (locked):

| Repository | URL | Commit |
|---|---|---|
| S²Transformer | `https://github.com/hongyichenhitsz/S2Transformer.git` | `2f028c2247fffdade87fa3ec993461d82a4fcb5a` |
| WEATHER-5K (official PatchTST) | `https://github.com/taohan10200/WEATHER-5K.git` | `2a5f1a2f34aba98bb2c10298cdfff6c055a56cf8` |

These repositories are **not** redistributed. `experiments/exp_paper_batch6_official_verify/vendor_lock.json`
records both URLs, both commits and the SHA-256 of every official source file that
is imported. `discover_b6.py` shallow-clones the two locked commits on demand; in
an offline environment pass local checkouts explicitly:

```bash
python scripts/run_reproduce.py run-b6 --quick \
  --s2t-repo /path/to/S2Transformer \
  --w5k-repo /path/to/WEATHER-5K \
  --weather5k-dir /path/to/WEATHER-5K

# or through the generic suite runner
python scripts/run_reproduce.py run --suite exp_paper_batch6_official_verify \
  --quick --s2t-repo /path/to/S2Transformer --w5k-repo /path/to/WEATHER-5K
```

Three minimal engineering compatibility changes are applied and disclosed in the
`official_s2t.py` / `official_patchtst.py` module docstrings and in the vendor lock:

1. **C1 — graph parameterization.** `node_num=100`; the official spherical-harmonic
   positional encoding is evaluated from the l=0…3 real SH basis for the active
   100 stations.
2. **C2 — device/dtype/in-place fixes.** Legacy `.type(...)` calls become
   `.long()/.float()`, buffers are registered explicitly, attention bias is cloned
   before `masked_fill_`, softmax runs in FP32, and evaluation disables dropout
   (the upstream `torch.dropout(..., train=True)` would otherwise randomize
   inference and break determinism).
3. **C3/C4 — optional dependencies.** If `timm` is absent, a parameter-name-identical
   `LocalMlp` is used; if `metis` (C library) is absent, a deterministic balanced
   spectral partition of the same Gaussian-kernel graph (P=10, 10 stations per
   group, seed 2025) is used.

The 12 released official weights (9 S²Transformer + 3 PatchTST, ≈992 MiB) are in
`GeoSynSTG-EAAI-Checkpoints/experiments/exp_paper_batch6_official_verify/checkpoints/`.
The frozen reliability discount is inserted into the official S²Transformer at
three source-side attention/pooling sites without changing any parameter.

**Reading notes for Batch-6 CSVs:**
* In `official_10masks_summary.csv`, `median_reduction_pct` (e.g., `7.57%` on TMP) is
  the relative reduction in *total* MAE across the 10 masks, not the extra-degradation
  reduction (`87.5%` on Random-30 Healthy-70 in `official_random30.csv`).
* In `official_s2t_mass_audit.csv`, `P_B_prime_measured` reports actual post-discount
  outaged attention mass; the scalar `P_B_prime_theory` column applies a single-step
  mean-mass approximation and should not be cited as an exact multi-layer identity
  (exact single-step Property 1 verification is in Batch 5's `m2_supernode_mass_audit.csv`).
* In `official_bootstrap.csv`, `:degradation` rows store `0` as a placeholder in
  `n_seeds_A_better`; per-seed checks in `all_metrics_per_seed.csv` confirm 3/3 seeds
  improve across Random-30 and Regional-25 rings.

---

## 6. Released checkpoints

The 209 verified PyTorch checkpoints (≈1.32 GiB unpacked; ≈1.21 GiB compressed) are
hosted as a single archive (`GeoSynSTG-EAAI-Checkpoints-v1.0.0.zip`) on
[GitHub Release `v1.0.0`](https://github.com/xiashupei4-sketch/GeoSynSTG/releases/tag/v1.0.0)
([direct download](https://github.com/xiashupei4-sketch/GeoSynSTG/releases/download/v1.0.0/GeoSynSTG-EAAI-Checkpoints-v1.0.0.zip)):

* `exp_paper_main_baselines/checkpoints/` (32)
* `exp_paper_batch1_5/checkpoints/` (18)
* `exp_paper_scale_multiregion/checkpoints/` (105, including EA/EU/NA-Large and unseen-station runs)
* `exp_paper_batch3_wrapup/checkpoints/plugplay/` (9)
* `exp_paper_batch4_if_polish/checkpoints/aqi_main/` (30) and `outage_aug/` (3)
* `exp_paper_batch6_official_verify/checkpoints/` (12 official point-forecast models)

Unpack the archive and merge `experiments/` into the repository root:

```bash
unzip GeoSynSTG-EAAI-Checkpoints-v1.0.0.zip
cp -r GeoSynSTG-EAAI-Checkpoints/experiments/* ./experiments/
```

No ERA5-YRD and no deprecated `aqi_inductive` weights are included. Every file is
listed with size and SHA-256 in `checkpoints_manifest/CHECKPOINTS_SHA256.json`;
`SHA256SUMS.txt` in the checkpoint package can be checked with:

```bash
cd GeoSynSTG-EAAI-Checkpoints
# Linux/macOS
sha256sum -c SHA256SUMS.txt
# Windows PowerShell
Get-Content SHA256SUMS.txt | ForEach-Object {
  $h,$p = $_ -split '  ',2
  if ((Get-FileHash $p -Algorithm SHA256).Hash -ne $h.ToUpper()) { Write-Error $p }
}
```

The 63 weights used by the Batch-5 frozen audit correspond exactly to the
`asset_manifest_before.json` entries shipped in its `results/` folder.

---

## 7. Hardware and runtime reference

On a single RTX 4090 (BF16), the original campaign used 20 epochs / 3 seeds per
model. Representative wall-clock figures:

| Job | Approx. time |
|---|---|
| `verify` (no data, no GPU) | seconds |
| NA-100 cache preparation (100 CSVs) | a few minutes |
| Full multi-region preparation (~1,000 CSVs) | tens of minutes to a few hours (disk-bound) |
| One NA-100 suite, `--quick --seeds 1` | minutes |
| Full NA-100 suite, 3 seeds | a few hours |
| Batch-5 inference audit, `--quick` | tens of minutes |

Inference latency and peak memory in the paper were measured at batch size 128
(NA-100), 16 (NA-Large inference) and 32 (NA-Large training), with 20 warm-up and
100 timed steps; see `clean_latency_na100.csv` / `clean_latency_na557.csv`.

---

## 8. Portability and integrity notes

Compared with the internal experiment scripts, the public copies only changed
**path discovery**, never model mathematics or evaluation logic:

* `GEOSYN_WEATHER5K_DIR` and `GEOSYN_AQI_H5` are accepted by the prep scripts.
* Discovery no longer requires a pre-existing `cache/discovery.json`; only the
  source tree and the released checkpoint are needed.
* ERA5-YRD discovery is optional, so `exp_paper_batch3_wrapup --stage plugplay`
  does not import `era5_unify`.
* `scripts/run_reproduce.py` sets `PYTHONDONTWRITEBYTECODE=1` for every child
  process, so no `__pycache__` is written into the code tree.
* All paths are relative, resolved from `__file__`, or supplied by the user.

Determinism: `CUBLAS_WORKSPACE_CONFIG=:4096:8` is set by the launcher. Small
differences at the 1e-4 level can still appear across GPU/driver versions; use the
shipped CSVs as the authoritative record.

---

## 9. Citation

```bibtex
@article{geosynstg2026,
  title   = {When Spatial Fusion Hurts Healthy Stations: Reliability-Discounted
             Aggregation for Environmental Sensor Networks under Outages},
  journal = {Engineering Applications of Artificial Intelligence},
  year    = {2026},
  note    = {Under review}
}
```

If you use the code, please also cite WEATHER-5K (Han et al., 2026) and the
AQI-437 / TorchSpatiotemporal release (Zheng et al., 2015; Cini and Marisca, 2022).

## 10. License

The code in this repository is released under the MIT License (see `LICENSE`).
The datasets remain under their original licenses; nothing in this repository
grants rights to redistribute them.
