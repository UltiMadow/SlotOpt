"""Run the published studies sequentially in a fresh directory using this interpreter."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


def commands(root, model):
    """All paths are relative to the repository root unless supplied as absolute."""
    checkpoint = ["--model", str(model.resolve())]

    def job(module, relative, *args):
        return [sys.executable, "-u", "-m", f"benchmarks.{module}", *args,
                "--output", str(root / relative)]

    yield job("run", "phase2/pilot.csv")
    yield job("verify", "phase3/verification.json")
    for n, batch in ((16, 1), (64, 1), (64, 16)):
        yield job("search", f"phase4/n{n}-b{batch}", "--n", str(n), "--batch", str(batch))
    yield job("bert", "phase5/bert.csv", *checkpoint)
    for name in ("n64-b1", "n64-b16", "bert"):
        yield job("gather", "phase6", name, *checkpoint)
    yield job("hoist", "phase7/bert.csv", *checkpoint)
    yield job("storage", "phase8/storage.csv", *checkpoint)
    for name in ("n64-b1", "n64-b16", "bert"):
        yield job("tiles", "phase9", name, *checkpoint)
    yield job("storage", "phase9/storage.csv", "--tiles", *checkpoint)
    yield job("capacity", "phase10")
    yield job("joint", "phase11", *checkpoint)
    yield job("routes", "phase12/routes.csv", "--root", str(root), *checkpoint)
    yield job("stacked", "phase13", *checkpoint)
    yield job("routes", "phase15/routes.csv", "--controls", *checkpoint)
    yield job("projections", "phase16")
    yield job("audit", "report", "--root", str(root))


def require_studies(root, *, supplements=False):
    # The historical replication covers phases 2 through 13.
    required = list(range(2, 14)) + ([15, 16] if supplements else [])
    missing = [f"phase{i}" for i in required if not (root / f"phase{i}").is_dir()]
    if missing:
        raise ValueError(f"missing studies: {missing}")


def run(root, model):
    if root.exists():
        raise FileExistsError(f"choose a new output directory to preserve existing files: {root}")
    from benchmarks.bert import load_fixture
    load_fixture(model)  # Check digest, optional package and tensor names before the long run.
    root.mkdir(parents=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    jobs = list(commands(root, model))
    for i, cmd in enumerate(jobs, 1):
        if cmd[3] == "benchmarks.audit":
            require_studies(root, supplements=True)
        print(f"[{i}/{len(jobs)}] {cmd[3]} -> {cmd[-1]}", flush=True)
        subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/new"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/bert/model.safetensors"))
    args = parser.parse_args()
    run(args.output, args.model)
