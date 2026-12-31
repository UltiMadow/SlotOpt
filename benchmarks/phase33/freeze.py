"""Pre-capture protocol lock. No held tapes or answers are read here."""
from pathlib import Path

from benchmarks.phase28.calibrate import save
from benchmarks.phase28.design import checksum
from slotopt.replay import load
from .design import HERE,ROOT,SPEC,designs,GRAPHS


def manifest():
    def topology(name):
        links,outs = GRAPHS[name]
        return repr((links,outs))
    split = {group:[name for name,*_ in designs(group)] for group in ("dev","held")}
    families = {s:{topology(f) for k in ("rotom","packed") for f in SPEC[s][k]} for s in split}
    if families["dev"] & families["held"] or set(SPEC["dev"]["widths"]) & set(SPEC["held"]["widths"]):
        raise ValueError("development overlap")
    files = [*Path("slotopt").glob("*.py"),*Path("slotopt/shared").glob("*.py"),
             Path("slotopt/relayout/__init__.py"),Path("slotopt/contextual/__init__.py"),
             Path("benchmarks/polynomials.py"),HERE/"protocol.json",*HERE.glob("*.py"),
             Path("benchmarks/phase23/collect.py"),Path("benchmarks/phase23/design.py"),
             Path("benchmarks/phase23/protocol.json"),Path("results/phase32/capture/flat.json"),
             ROOT/"dev/flat.json",ROOT/"dev/reference.json",ROOT/"dev-blind/decisions.json"]
    return dict(split=split,files={str(f):checksum(f) for f in sorted(files)})


def verify():
    if load(ROOT/"lock.json")!=manifest():
        raise ValueError("experiment lock changed")


if __name__=="__main__":
    save(ROOT/"lock.json",manifest())
    print(checksum(ROOT/"lock.json"))
