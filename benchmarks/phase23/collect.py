"""Regenerate Rotom rows in fresh interpreters. Run only after manifest freeze."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

from .design import CONFIG, ROOT, WHEEL, canonical, check, manifest, samples


def check_rotom():
    archive = ROOT.parent / "rotom21-src.tar.gz"
    check(archive, "rotom_archive")
    check(WHEEL,"tqdm_wheel")
    seen = set()
    with tarfile.open(archive) as tf:
        for item in tf:
            if item.isfile() and item.name.endswith(".py"):
                p = ROOT.parent / item.name
                if p.read_bytes() != tf.extractfile(item).read():
                    raise ValueError(f"external source changed: {p}")
                seen.add(p)
    if not seen or seen != set(ROOT.rglob("*.py")):
        raise ValueError("Rotom Python tree differs from archive")


def extract(row):
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH="", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    try:
        p = subprocess.run([sys.executable, "-m", "benchmarks.phase23.extract", row["id"]],
                           env=env, capture_output=True, text=True, timeout=CONFIG["worker_seconds"])
    except subprocess.TimeoutExpired:
        return [dict(id=row["id"], status="TIMEOUT", form="original", rolls=b)
                for b in CONFIG["layouts"]]
    if p.returncode:
        raise RuntimeError(row["id"] + ": " + p.stderr[-1400:])
    return json.loads(p.stdout)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest",type=Path)
    ap.add_argument("dest",type=Path)
    args = ap.parse_args()
    if json.loads(args.manifest.read_text()) != manifest():
        raise ValueError("manifest mismatch")
    check_rotom()
    rows = [s for s in samples() if s["split"] == "dev"]
    with ThreadPoolExecutor(max_workers=2) as pool, args.dest.open("x") as f:
        for i, cases in enumerate(pool.map(extract, rows)):
            for record in cases:
                print(canonical(record), file=f)
            if i%20 == 0:
                print(i+1, cases[0]["id"], cases[0]["status"],flush=True)
    print("development cases", len(rows))


if __name__ == "__main__":
    main()
