"""Phase 27 pre-run lock. Listing templates here never invokes Rotom."""
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

from benchmarks.phase23.design import CONFIG as OLD
from benchmarks.phase26.cases import CFG, pinned
from slotopt.replay import load

HERE = Path("benchmarks/phase27")
DATA = Path("results/phase27")
P = load(HERE/"protocol.json")
H = CFG["held"]
LIMITS = load(Path("benchmarks/phase25/protocol.json"))["limits"]


def file_id(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def save(path, obj):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(obj, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")


def frame():
    for path, key in [("results/phase23/manifest.json", "manifest_sha256"),
                      ("benchmarks/phase26/protocol.json", "phase26_sha256"),
                      ("benchmarks/phase25/protocol.json", "phase25_sha256")]:
        if file_id(path) != P[key]:
            raise ValueError("frozen input changed: "+path)
    pinned()
    rows = [r for r in load("results/phase23/manifest.json")["samples"] if r["split"] == "held"]
    if (sorted(P["templates"]) != sorted(OLD["grid"]["held"]) or
            len(rows) != P["families"]*P["shapes"] or len({r["id"] for r in rows}) != len(rows)
            or any(sum(r["template"] == t for r in rows) != P["shapes"] for t in P["templates"])):
        raise ValueError("unexpected holdout")
    return rows


def spellings(row):
    return ["original", "split-index"]+(["integer-index"] if row["n"]//row["g"] == 2 else [])


def lock():
    paths = [*Path("slotopt").glob("*.py"), HERE/"protocol.json", Path("benchmarks/polynomials.py")]
    for phase in (23, 24, 25, 26):
        paths.extend(Path(f"benchmarks/phase{phase}").glob("*.py"))
    paths.extend(HERE/name for name in ("design.py", "capture.py", "audit.py"))
    return dict(protocol=P, held=H, limits=LIMITS, rotom=OLD["rotom"],
                files={str(p):file_id(p) for p in sorted(paths)}, rows=frame())


def verify(path=DATA/"lock.json"):
    if load(path) != lock():
        raise ValueError("pre-run lock changed")
    versions = P["versions"]
    if sys.version.split()[0].rsplit(".", 1)[0] != versions["python"] or any(
            version(k) != versions[k] for k in ("numpy", "openfhe")):
        raise ValueError("unexpected runtime")
    if any(os.environ.get(k) != str(H["threads"]) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")):
        raise ValueError("expected a single thread")
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("set PYTHONHASHSEED=0")


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True, parents=True)
    save(DATA/"lock.json", lock())
    print(file_id(DATA/"lock.json"), len(frame()), "held cases")
