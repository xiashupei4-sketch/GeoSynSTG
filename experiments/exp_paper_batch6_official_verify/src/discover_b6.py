# -*- coding: utf-8 -*-
"""批次6 · 官方开源实现同条件对照与冻结可靠度验证（NA-100）。

本模块只做两件事：
  1) 只读发现并 SHA-256 留痕所有历史批次资产（Batch 0/1/1.5/3/4/4-补充/5）与官方 vendor 仓库；
  2) 以只读方式把历史 src 挂载进 sys.path，供 official_*/eval_b6 复用 core.DataHub / models_b15 / propagation / metrics。

零硬编码绝对路径：全部基于 --workspace（默认本批次上一级）递归扫描。
严禁向旧目录写入（含 __pycache__）：顶层 sys.dont_write_bytecode = True。
"""
import hashlib
import json
import os
import subprocess
import sys
import zipfile

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)                    # exp_paper_batch6_official_verify
WORKSPACE = os.path.abspath(os.environ.get("GEOSYN_WORKSPACE") or os.path.dirname(ROOT))
RES = os.path.join(ROOT, "results")
CKPT = os.path.join(ROOT, "checkpoints")
CACHE = os.path.join(ROOT, "cache")
VENDOR = os.path.abspath(os.environ.get("GEOSYN_VENDOR_DIR") or os.path.join(ROOT, "vendor"))
VENDOR_LOCK = os.path.join(ROOT, "vendor_lock.json")
for _d in (RES, CKPT, CACHE):
    os.makedirs(_d, exist_ok=True)

SKIP_NAMES = {".git", "__pycache__", ".venv", "venv", "node_modules",
              "_release_tools", "checkpoints", "results", "vendor"}

SEEDS = [42, 102, 202]
V3 = ["TMP", "WSPD", "SLP"]
CH = {"TMP": 0, "WSPD": 4, "SLP": 5}
S2T_COMMIT = "2f028c2247fffdade87fa3ec993461d82a4fcb5a"
W5K_COMMIT = "2a5f1a2f34aba98bb2c10298cdfff6c055a56cf8"

S2T_REPO = os.path.abspath(os.environ.get("GEOSYN_S2T_REPO")
                           or os.path.join(VENDOR, "S2Transformer"))
W5K_REPO = os.path.abspath(os.environ.get("GEOSYN_W5K_REPO")
                           or os.path.join(VENDOR, "WEATHER-5K"))


# ================================================================ 文件遍历/定位
def _walk_dirs(base):
    base = os.path.abspath(base)
    for dp, dns, _ in os.walk(base):
        dns[:] = sorted(d for d in dns if d not in SKIP_NAMES)
        yield dp


def _find(pred, what, prefer=None):
    if prefer:
        cand = os.path.join(WORKSPACE, prefer)
        if os.path.isdir(cand):
            try:
                if pred(cand):
                    return cand
            except Exception:  # noqa: BLE001
                pass
    for dp in _walk_dirs(WORKSPACE):
        if dp == ROOT or dp == SRC:
            continue
        try:
            if pred(dp):
                return dp
        except Exception:  # noqa: BLE001
            continue
    raise FileNotFoundError(f"未找到 {what}")


def find_na100():
    import numpy as np

    env = os.environ.get("GEOSYN_NA100_DIR", "")
    if env:
        d, m = os.path.join(env, "data.npz"), os.path.join(env, "meta.npz")
        if os.path.isfile(d) and os.path.isfile(m):
            return os.path.abspath(env)
        raise FileNotFoundError(f"GEOSYN_NA100_DIR lacks data.npz/meta.npz: {env}")

    def _shape(npz, key):
        try:
            with zipfile.ZipFile(npz) as z:
                with z.open(key + ".npy") as f:
                    ver = np.lib.format.read_magic(f)
                    if ver == (1, 0):
                        return tuple(np.lib.format.read_array_header_1_0(f)[0])
                    if ver == (2, 0):
                        return tuple(np.lib.format.read_array_header_2_0(f)[0])
                    return tuple(np.lib.format._read_array_header(f, ver)[0])
        except Exception:  # noqa: BLE001
            return None

    def pred(dp):
        d, m = os.path.join(dp, "data.npz"), os.path.join(dp, "meta.npz")
        if not (os.path.isfile(d) and os.path.isfile(m)):
            return False
        shp = _shape(d, "obs")
        return shp is not None and len(shp) == 3 and shp[0] == 100 and shp[2] == 6

    return _find(pred, "NA-100 data.npz/meta.npz (100xT x6)",
                 prefer="exp_geosyn_causal_ablation")


BATCH1_DIR = _find(lambda dp: (
    os.path.isfile(os.path.join(dp, "src", "core.py"))
    and os.path.isfile(os.path.join(dp, "checkpoints", "syn_42.pt"))),
    "批次1", prefer="exp_paper_main_baselines")

BATCH15_DIR = _find(lambda dp: (
    os.path.isfile(os.path.join(dp, "src", "models_b15.py"))
    and os.path.isfile(os.path.join(dp, "src", "propagation.py"))
    and os.path.isfile(os.path.join(dp, "checkpoints", "norel_42.pt"))
    and os.path.isfile(os.path.join(dp, "checkpoints", "s2t_42.pt"))),
    "批次1.5", prefer="exp_paper_batch1_5")

BATCH3_DIR = _find(lambda dp: (
    os.path.isfile(os.path.join(dp, "src", "plugplay_and_phy.py"))
    and os.path.isfile(os.path.join(dp, "checkpoints", "plugplay", "s2t_rel_42.pt"))),
    "批次3", prefer="exp_paper_batch3_wrapup")

BATCH4_DIR = _find(lambda dp: (
    os.path.isfile(os.path.join(dp, "src", "part_a_outage_masks.py"))
    and os.path.isfile(os.path.join(dp, "results", "mask_manifest.json"))),
    "批次4-补充", prefer="exp_paper_batch4_addendum")

NA100_DIR = find_na100()

BATCH1_SRC = os.path.join(BATCH1_DIR, "src")
BATCH15_SRC = os.path.join(BATCH15_DIR, "src")
BATCH1_CK = os.path.join(BATCH1_DIR, "checkpoints")
BATCH15_CK = os.path.join(BATCH15_DIR, "checkpoints")


# ================================================================ 只读导入历史模块
for _p in (BATCH1_SRC, BATCH15_SRC):
    if _p not in sys.path:
        sys.path.insert(0, _p)
# 先导入 core（canonical 批次1），再导入 batch1.5 的模型
import core        # noqa: E402
import metrics     # noqa: E402
import analysis    # noqa: E402
import models_b15 as M15   # noqa: E402
import propagation as PROP # noqa: E402

DEV = core.DEV
_ = M15


# ================================================================ 哈希与 manifest
def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _git_head(repo):
    try:
        out = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=30)
        return out.stdout.strip() if out.returncode == 0 else "NA"
    except Exception:  # noqa: BLE001
        return "NA"


def _load_lock():
    if not os.path.isfile(VENDOR_LOCK):
        return {}
    return json.load(open(VENDOR_LOCK, encoding="utf-8"))


def _repo_spec(name):
    return _load_lock().get("repositories", {}).get(name, {})


def _key_files_ok(path, spec):
    files = spec.get("files") or {}
    return bool(files) and all(os.path.isfile(os.path.join(path, rel)) for rel in files)


def _git(args, cwd):
    r = subprocess.run(["git"] + args, cwd=cwd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout


def _clone_repo(name, path, spec):
    url, commit = spec.get("url"), spec.get("commit")
    if not (url and commit):
        raise RuntimeError(f"vendor_lock.json lacks url/commit for {name}")
    print(f"[vendor] cloning {name} @ {commit[:10]} -> {path}", flush=True)
    os.makedirs(path, exist_ok=True)
    if not os.path.isdir(os.path.join(path, ".git")):
        _git(["init", "-q"], path)
        _git(["remote", "add", "origin", url], path)
    _git(["fetch", "--depth", "1", "origin", commit], path)
    _git(["checkout", "--detach", "-q", "FETCH_HEAD"], path)


def ensure_vendor(s2t_repo=None, w5k_repo=None, log=print):
    """Resolve both official repositories; shallow-clone locked commits when absent.

    Offline mirrors can be supplied through --s2t-repo / --w5k-repo or through
    GEOSYN_S2T_REPO / GEOSYN_W5K_REPO.  Nothing is written into the source tree
    beyond the vendor cache directory.
    """
    global S2T_REPO, W5K_REPO
    pairs = [("S2Transformer", s2t_repo, S2T_REPO, "GEOSYN_S2T_REPO"),
             ("WEATHER-5K", w5k_repo, W5K_REPO, "GEOSYN_W5K_REPO")]
    for name, override, current, envk in pairs:
        spec = _repo_spec(name)
        path = os.path.abspath(override or os.environ.get(envk) or current)
        if not _key_files_ok(path, spec):
            if os.path.isdir(path) and not os.path.isdir(os.path.join(path, ".git")):
                raise FileNotFoundError(
                    f"{name} directory exists but is not a git checkout: {path}. "
                    f"Pass --{'s2t' if name == 'S2Transformer' else 'w5k'}-repo to an "
                    "offline mirror, or remove it so it can be cloned.")
            _clone_repo(name, path, spec)
        missing = [rel for rel in (spec.get("files") or {})
                   if not os.path.isfile(os.path.join(path, rel))]
        if missing:
            raise FileNotFoundError(f"{name}: missing key files after checkout: {missing}")
        lock = _repo_spec(name)
        if lock.get("commit"):
            head = _git_head(path)
            if head not in ("NA", lock["commit"]):
                log(f"[vendor][WARN] {name} HEAD={head[:10]} != locked "
                    f"{lock['commit'][:10]}; using the provided checkout as-is.")
        if name == "S2Transformer":
            S2T_REPO = path
        else:
            W5K_REPO = path
        log(f"[vendor] {name} = {path}")
    return S2T_REPO, W5K_REPO


def _vendor_commit(name, path):
    """Return git HEAD, or the locked commit if an offline mirror matches all hashes."""
    head = _git_head(path)
    if head != "NA":
        return head
    spec = _repo_spec(name)
    files = spec.get("files") or {}
    if files and all(os.path.isfile(os.path.join(path, rel)) and
                     sha256_file(os.path.join(path, rel)) == h
                     for rel, h in files.items()):
        return spec.get("commit", "NA")
    return "NA"


def _hash_dict(paths):
    out = {}
    for p in paths:
        out[os.path.relpath(p, WORKSPACE).replace("\\", "/")] = (
            sha256_file(p) if os.path.isfile(p) else "MISSING")
    return out


def old_asset_paths():
    disc = json.load(open(os.path.join(BATCH1_DIR, "cache", "discovery.json"),
                          encoding="utf-8"))
    p = [
        os.path.join(NA100_DIR, "data.npz"),
        os.path.join(NA100_DIR, "meta.npz"),
        os.path.join(disc["causal_dir"], "data_causal.npz"),
        disc["stats_path"],
        os.path.join(BATCH1_SRC, "core.py"),
        os.path.join(BATCH1_SRC, "metrics.py"),
        os.path.join(BATCH1_SRC, "analysis.py"),
        os.path.join(BATCH15_SRC, "models_b15.py"),
        os.path.join(BATCH15_SRC, "propagation.py"),
        os.path.join(BATCH3_DIR, "src", "plugplay_and_phy.py"),
        os.path.join(BATCH4_DIR, "results", "mask_manifest.json"),
    ]
    for k in ("syn", "patchtst", "gwnet"):
        for s in SEEDS:
            p.append(os.path.join(BATCH1_CK, f"{k}_{s}.pt"))
    for k in ("norel", "s2t"):
        for s in SEEDS:
            p.append(os.path.join(BATCH15_CK, f"{k}_{s}.pt"))
    return p


def vendor_files():
    s2t = [os.path.join(S2T_REPO, x) for x in (
        "models/S2Transformer.py", "models/Attention.py", "utils/graph_algo.py",
        "data_provider/data_loader.py", "exp/exp_main.py",
        "dataset/embedded_lonlat.npy")]
    w5k = [os.path.join(W5K_REPO, x) for x in (
        "models/PatchTST.py", "layers/Transformer_EncDec.py",
        "layers/SelfAttention_Family.py", "layers/Embed.py", "run.py",
        "scripts/weather-5k/PatchTST.sh")]
    return s2t, w5k


def asset_manifest():
    s2t, w5k = vendor_files()
    return dict(
        na100_dir=NA100_DIR,
        batch1_dir=BATCH1_DIR, batch15_dir=BATCH15_DIR,
        batch3_dir=BATCH3_DIR, batch4_dir=BATCH4_DIR,
        old_assets=_hash_dict(old_asset_paths()),
        vendor=dict(
            S2Transformer=dict(commit=_vendor_commit("S2Transformer", S2T_REPO),
                               expect_commit=S2T_COMMIT,
                               files=_hash_dict(s2t)),
            weather5k=dict(commit=_vendor_commit("WEATHER-5K", W5K_REPO),
                           expect_commit=W5K_COMMIT,
                           files=_hash_dict(w5k))),
        python=sys.version, torch=__import__("torch").__version__,
        device=DEV,
        device_name=(__import__("torch").cuda.get_device_name(0)
                     if __import__("torch").cuda.is_available() else "cpu"),
    )


def summary():
    return dict(na100=NA100_DIR, batch1=BATCH1_DIR, batch15=BATCH15_DIR,
                batch3=BATCH3_DIR, batch4=BATCH4_DIR,
                s2t_repo=S2T_REPO, w5k_repo=W5K_REPO, dev=DEV)


if __name__ == "__main__":
    for k, v in summary().items():
        print(f"[discover_b6] {k:10s} = {v}")
    print(json.dumps(asset_manifest(), ensure_ascii=False, indent=2)[:2000])
