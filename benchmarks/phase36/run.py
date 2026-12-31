"""Rebuild the Lean checker, export fixtures and compare each actual return code."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from .export import export


def compare(folder,out):
    refs = (folder/"reference.csv").read_text().splitlines()
    results = (folder/"observed.csv").read_text().splitlines()
    rows = []
    seen = set()
    counts = Counter()
    with (folder/"input.jsonl").open("rb") as stream:
        for ref,actual,blob in zip(csv.DictReader(refs),results,stream,strict=True):
            key,status = actual.split(",")
            if (key in seen or key!=ref["key"] or key!=json.loads(blob)["key"] or
                    status!=ref["expected"] or sha256(blob).hexdigest()!=ref["sha256"]):
                raise ValueError((ref,actual))
            seen.add(key)
            counts[key.split("/")[0],status] += 1
            rows.append(dict(**ref,lean=status))
    if not rows:
        raise ValueError("empty run")
    with (out/"checked.csv").open("x") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with (out/"summary.csv").open("x") as f:
        f.write("group,status,count\n")
        for (group,status),count in sorted(counts.items()):
            f.write(f"{group},{status},{count}\n")
    print(len(rows),"independent comparisons agree")


def build(d,tools):
    env = dict(os.environ,LEAN_PATH=str(d))
    def invoke(*parts):
        return subprocess.run(parts,env=env,check=True,capture_output=True,timeout=180)
    def lean(*args):
        return invoke(tools/"lean","--root=proofs","-DwarningAsError=true",*args)
    version = invoke(tools/"lean","--version").stdout.decode()
    if "version 4.19.0," not in version:
        raise ValueError(version)
    modules = ("Ideal", "Squares", "Check")
    for name in modules:
        lean("-o",d/(name+".olean"),"-c",d/(name+".c"),"proofs/"+name+".lean")
    log = lean("proofs/Audit.lean").stdout
    if b"sorryAx" in log or b"native_decide" in log:
        raise ValueError("unchecked theorem")
    invoke(tools/"leanc","-O2","-o",d/"check",*(d/(m+".c") for m in modules))
    return log


def run(out,tools):
    with TemporaryDirectory() as tmp:
        d = Path(tmp).resolve()
        try:
            log = build(d,tools.resolve())
            folder = d/"corpus"
            export(folder)
            with (folder/"observed.csv").open("xb") as f:
                subprocess.run([d/"check",folder/"input.jsonl"],check=True,stdout=f,timeout=180)
        except subprocess.CalledProcessError as e:
            print(e.stdout,e.stderr)
            raise
        out.mkdir()
        compare(folder,out)
        (out/"axioms.txt").write_bytes(log)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("--tools",type=Path,default=Path("artifacts/lean-4.19.0-linux/bin"))
    args=p.parse_args()
    run(args.directory,args.tools)
