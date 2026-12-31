"""Reproducible two-stage protocol. Never overwrite an earlier decision archive."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from benchmarks.phase23.design import canonical
from benchmarks.phase36.run import build
from .design import ROOT, SPEC, frame

TOOLS=Path("artifacts/lean-4.19.0-linux/bin")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def manifest():
    files=[]
    for folder in ("proofs","slotopt",*("benchmarks/phase"+str(i) for i in range(23,38))):
        files.extend(p for p in Path(folder).rglob("*") if p.suffix in (".lean",".py",".json"))
    files += [ROOT/"dev/seal.json",Path("docs/phases/37-plan.md"),Path("benchmarks/polynomials.py")]
    return dict(base=SPEC["base"],files={str(p):sha(p) for p in sorted(files)},
                held=list(map(list,frame("held"))))


def write(file,obj):
    with file.open("x") as f:
        print(canonical(obj),file=f)


def check():
    if json.loads((ROOT/"lock.json").read_text())!=manifest():
        raise ValueError("protocol or implementation changed")


def decide(split,out,tools):
    from .capture import generate
    from .blind import run
    if split=="held":
        check()
    if os.environ.get("PYTHONHASHSEED")!="0":
        raise ValueError("start with PYTHONHASHSEED=0")
    out.mkdir(parents=True)
    with TemporaryDirectory() as tmp:
        d=Path(tmp)
        build(d,tools.resolve())
        audit=subprocess.run([tools.resolve()/"lean","--root=proofs","-DwarningAsError=true",
                              "proofs/AuditSquares.lean"],check=True,stdout=subprocess.PIPE,
                             env=dict(os.environ,LEAN_PATH=str(d)))
        (out/"axioms.txt").write_bytes(audit.stdout)
        write(out/"cases.json",list(generate(split)))
        data=json.loads((out/"cases.json").read_text())
        with (out/"decisions.jsonl").open("x") as stream:
            for row in run(data,d,d/"check"):
                print(canonical(row),file=stream,flush=True)
    write(out/"seal.json",seal(split,out))


def seal(split,out):
    return dict(split=split,lock=sha(ROOT/"lock.json") if split=="held" else None,
                files={name:sha(out/name) for name in ("cases.json","decisions.jsonl","axioms.txt")})


def audit(split,out,dest,ckks):
    if split=="held":
        check()
    if json.loads((out/"seal.json").read_text())!=seal(split,out):
        raise ValueError("archive changed")
    from .audit import verify
    data=json.loads((out/"cases.json").read_text())
    if [(r["group"],r["family"],r["n"],r["depth"]) for r in data]!=list(frame(split)):
        raise ValueError("missing case")
    rows=[json.loads(line) for line in (out/"decisions.jsonl").read_text().splitlines()]
    dest.mkdir(parents=True)
    records=verify(data,rows,dest)
    if ckks:
        from .backend import execute
        execute(data,records,dest)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("command",choices=["decide","audit","freeze"])
    ap.add_argument("split",choices=["dev","held"],default="dev",nargs="?")
    ap.add_argument("--root",type=Path,default=ROOT)
    ap.add_argument("--dest",type=Path)
    ap.add_argument("--tools",type=Path,default=TOOLS)
    ap.add_argument("--ckks",action="store_true")
    args=ap.parse_args()
    folder=args.root/args.split
    if args.command=="decide":
        decide(args.split,folder,args.tools)
    elif args.command=="freeze":
        if (ROOT/"held").exists() or not (ROOT/"dev/audit/coverage.csv").exists():
            raise ValueError("freeze after development and before held capture")
        write(ROOT/"lock.json",manifest())
        print(sha(ROOT/"lock.json"))
    else:
        audit(args.split,folder,args.dest or folder/"audit",args.ckks)
