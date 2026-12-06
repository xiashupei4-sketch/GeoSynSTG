# -*- coding: utf-8 -*-
"""Download the AQI-437 archive from the official TorchSpatiotemporal release.

This helper never writes into the code tree unless you ask it to.  It downloads
``air_quality.zip`` (containing ``full437.h5`` and ``small36.h5``) and extracts
``full437.h5`` into ``--out-dir`` (default: ./data).

Official source:
  https://huggingface.co/datasets/TorchSpatiotemporal/ProcessedDatasets
  release tag: v1.0.0, asset: air/air_quality.zip

If HuggingFace is unreachable in your region, pass ``--mirror`` or set
``GEOSYN_AQI_URL`` to a mirror serving the same immutable asset.
"""
import argparse
import os
import sys
import urllib.request
import zipfile

OFFICIAL = ("https://huggingface.co/datasets/TorchSpatiotemporal/ProcessedDatasets/"
            "resolve/v1.0.0/air/air_quality.zip")
MIRROR = ("https://hf-mirror.com/datasets/TorchSpatiotemporal/ProcessedDatasets/"
          "resolve/v1.0.0/air/air_quality.zip")


def download(url, dst):
    print(f"[download] {url}")
    with urllib.request.urlopen(url, timeout=120) as r, open(dst, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r[download] {done / total * 100:5.1f}%", end="", flush=True)
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(os.getcwd(), "data"))
    ap.add_argument("--mirror", action="store_true",
                    help="use the hf-mirror endpoint instead of huggingface.co")
    ap.add_argument("--keep-zip", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    target = os.path.join(a.out_dir, "full437.h5")
    if os.path.isfile(target) and os.path.getsize(target) > 1_000_000:
        print(f"[ok] already present: {target}")
        return 0
    url = os.environ.get("GEOSYN_AQI_URL") or (MIRROR if a.mirror else OFFICIAL)
    zp = os.path.join(a.out_dir, "air_quality.zip")
    try:
        download(url, zp)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"Download failed: {e}\nTry --mirror or set GEOSYN_AQI_URL.")
    with zipfile.ZipFile(zp) as z:
        names = [n for n in z.namelist() if n.endswith("full437.h5")]
        if not names:
            raise SystemExit("full437.h5 not found inside air_quality.zip")
        with z.open(names[0]) as src, open(target, "wb") as dst:
            dst.write(src.read())
    if not a.keep_zip:
        os.remove(zp)
    print(f"[ok] extracted {target}")
    print("Set GEOSYN_AQI_H5 to this file (or keep it at experiments/"
          "exp_paper_batch4_if_polish/data/full437.h5).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
