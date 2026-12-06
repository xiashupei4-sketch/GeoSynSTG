# -*- coding: utf-8 -*-
"""Unified reproduction entry point for the GeoSynSTG EAAI release.

Subcommands
-----------
verify       Re-check every headline number from the archived result CSVs.
             Needs no raw data and no checkpoints.
prep         Rebuild the NA-100 / NA-Large / EU-Full / EA-Full / EU-LowObs
             caches from a user-provided WEATHER-5K download, and validate AQI.
run          Train / evaluate one of the nine shipped suites.
run-b6       Batch-6 official-model smoke run + T1-T8 tests.
infer-audit  Run the Batch-5 frozen-weight inference audit and unit tests.

All paths are relative to this repository.  Raw data and weights are never
bundled: point GEOSYN_WEATHER5K_DIR / GEOSYN_AQI_H5 at your own downloads, and
unpack GeoSynSTG-EAAI-Checkpoints/ into experiments/ before infer-audit.

Examples
--------
python scripts/run_reproduce.py verify
python scripts/run_reproduce.py prep --weather5k-dir /path/to/WEATHER-5K \
       --aqi-h5 /path/to/full437.h5
python scripts/run_reproduce.py run --suite exp_paper_main_baselines --quick --seeds 1
python scripts/run_reproduce.py infer-audit --quick
"""
import argparse
import os
import subprocess
import sys

sys.dont_write_bytecode = True

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(REPO, "experiments")
PY = sys.executable

SUITES = {
    "exp_geosyn_causal_ablation": ("src/run_experiments.py", []),
    "exp_paper_main_baselines": ("src/run_experiments.py", []),
    "exp_paper_batch1_5": ("src/run_b15.py", []),
    "exp_paper_scale_multiregion": ("src/run_experiments.py", []),
    "exp_paper_batch3_wrapup": ("src/run_b3.py", ["--stage", "plugplay"]),
    "exp_paper_batch4_if_polish": ("src/run_b4.py", []),
    "exp_paper_batch4_addendum": ("src/run_addendum.py", ["--workspace", REPO]),
    "exp_paper_batch5_final_infer": ("src/run_b5.py", []),
    "exp_paper_batch6_official_verify": ("src/run_b6.py", ["--workspace", REPO]),
}
NO_SEEDS = {"exp_paper_batch6_official_verify"}


def _env(extra=None):
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["GEOSYN_WORKSPACE"] = REPO
    env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if extra:
        env.update({k: v for k, v in extra.items() if v})
    return env


def _run(cmd, cwd, env):
    print("[cmd]", " ".join(cmd))
    return subprocess.call(cmd, cwd=cwd, env=env)


def cmd_verify(args):
    return _run([PY, os.path.join(REPO, "scripts", "verify_archived_results.py")],
                REPO, _env())


def cmd_prep(args):
    w5k = os.path.abspath(args.weather5k_dir) if args.weather5k_dir else \
        os.environ.get("GEOSYN_WEATHER5K_DIR", "")
    aqi = os.path.abspath(args.aqi_h5) if args.aqi_h5 else \
        os.environ.get("GEOSYN_AQI_H5", "")
    if not w5k or not os.path.isfile(os.path.join(w5k, "meta_info.json")):
        raise SystemExit("--weather5k-dir must point to a WEATHER-5K root containing "
                         "meta_info.json and global_weather_stations/.")
    env = _env({"GEOSYN_WEATHER5K_DIR": w5k, "GEOSYN_AQI_H5": aqi})

    steps = [("NA-100 causal cache",
              [PY, os.path.join(EXP, "exp_paper_main_baselines", "src", "prep_causal.py"),
               "--weather5k-dir", w5k]),
             ("causal-ablation cache",
              [PY, os.path.join(EXP, "exp_geosyn_causal_ablation", "src", "prep_causal.py")])]
    if args.domains in ("all", "regions"):
        steps.append(("multi-region caches",
                      [PY, os.path.join(EXP, "exp_paper_scale_multiregion", "src",
                                        "prep_regions.py")]))
    for name, cmd in steps:
        print(f"\n=== prep: {name} ===")
        rc = _run(cmd, REPO, env)
        if rc != 0:
            return rc

    print("\n=== prep: AQI-437 ===")
    if aqi:
        if not (os.path.isfile(aqi) and os.path.getsize(aqi) > 1_000_000):
            print(f"[FAIL] GEOSYN_AQI_H5 is not a valid full437.h5: {aqi}")
            return 1
        print(f"[ok] AQI-437 file = {aqi}")
    else:
        print("[note] --aqi-h5/GEOSYN_AQI_H5 not given; AQI suites will require it.")
    print("\n[prep] done.")
    return 0


def cmd_run(args):
    if args.suite not in SUITES:
        raise SystemExit(f"unknown suite {args.suite}; choose from {sorted(SUITES)}")
    script, base = SUITES[args.suite]
    cwd = os.path.join(EXP, args.suite)
    cmd = [PY, os.path.join(cwd, script)] + list(base)
    if args.quick:
        cmd.append("--quick")
    if args.seeds and args.suite not in NO_SEEDS:
        cmd += ["--seeds", str(args.seeds)]
    if args.reuse:
        cmd.append("--reuse")
    if args.suite == "exp_paper_batch6_official_verify":
        if args.s2t_repo:
            cmd += ["--s2t-repo", os.path.abspath(args.s2t_repo)]
        if args.w5k_repo:
            cmd += ["--w5k-repo", os.path.abspath(args.w5k_repo)]
    if args.extra:
        cmd += args.extra
    env = _env({"GEOSYN_WEATHER5K_DIR": args.weather5k_dir,
                "GEOSYN_AQI_H5": args.aqi_h5,
                "GEOSYN_S2T_REPO": args.s2t_repo,
                "GEOSYN_W5K_REPO": args.w5k_repo})
    return _run(cmd, cwd, env)


def cmd_b6(args):
    b6 = os.path.join(EXP, "exp_paper_batch6_official_verify")
    env = _env({"GEOSYN_WEATHER5K_DIR": args.weather5k_dir,
                "GEOSYN_AQI_H5": args.aqi_h5,
                "GEOSYN_S2T_REPO": args.s2t_repo,
                "GEOSYN_W5K_REPO": args.w5k_repo})
    repos = []
    if args.s2t_repo:
        repos += ["--s2t-repo", os.path.abspath(args.s2t_repo)]
    if args.w5k_repo:
        repos += ["--w5k-repo", os.path.abspath(args.w5k_repo)]
    run = [PY, os.path.join(b6, "src", "run_b6.py"), "--workspace", REPO,
           "--part", args.part] + repos
    if args.quick:
        run.append("--quick")
    rc = _run(run, b6, env)
    if rc != 0:
        return rc
    tests = [PY, os.path.join(b6, "src", "tests_b6.py")] + repos
    if args.quick:
        tests.append("--quick")
    return _run(tests, b6, env)


def cmd_infer(args):
    b5 = os.path.join(EXP, "exp_paper_batch5_final_infer")
    env = _env({"GEOSYN_WEATHER5K_DIR": args.weather5k_dir,
                "GEOSYN_AQI_H5": args.aqi_h5})
    tests = [PY, os.path.join(b5, "src", "tests_b5.py")]
    if args.quick:
        tests.append("--quick")
    rc = _run(tests, b5, env)
    if rc != 0:
        print("[FAIL] Batch-5 unit tests failed.")
        return rc
    audit = [PY, os.path.join(b5, "src", "run_b5.py"), "--skip-tests"]
    if args.quick:
        audit.append("--quick")
    if args.seeds:
        audit += ["--seeds", str(args.seeds)]
    return _run(audit, b5, env)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("verify", help="zero-data assertion of archived results")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("prep", help="build caches from WEATHER-5K / AQI-437")
    p.add_argument("--weather5k-dir", default=None)
    p.add_argument("--aqi-h5", default=None)
    p.add_argument("--domains", choices=["all", "regions", "na100"], default="all",
                   help="na100 builds only the main benchmark; regions adds NA-Large/EU/EA")
    p.set_defaults(func=cmd_prep)

    p = sub.add_parser("run", help="train/evaluate one suite")
    p.add_argument("--suite", required=True, choices=sorted(SUITES))
    p.add_argument("--quick", action="store_true")
    p.add_argument("--seeds", type=int, default=0)
    p.add_argument("--reuse", action="store_true")
    p.add_argument("--weather5k-dir", default=None)
    p.add_argument("--aqi-h5", default=None)
    p.add_argument("--s2t-repo", default=None,
                   help="offline mirror of the official S2Transformer repository")
    p.add_argument("--w5k-repo", default=None,
                   help="offline mirror of the official WEATHER-5K repository")
    p.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                   help="extra arguments forwarded to the suite script")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("run-b6", help="Batch-6 official-model smoke run + T1-T8 tests")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--part", default="all", choices=["all", "s2t", "patchtst", "eval"])
    p.add_argument("--weather5k-dir", default=None)
    p.add_argument("--aqi-h5", default=None)
    p.add_argument("--s2t-repo", default=None)
    p.add_argument("--w5k-repo", default=None)
    p.set_defaults(func=cmd_b6)

    p = sub.add_parser("infer-audit", help="Batch-5 tests + frozen-weight inference audit")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--seeds", type=int, default=0)
    p.add_argument("--weather5k-dir", default=None)
    p.add_argument("--aqi-h5", default=None)
    p.set_defaults(func=cmd_infer)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
