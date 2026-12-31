"""Recover without oracle access. Open reference cuts only after all decisions."""
import argparse
from copy import deepcopy
from pathlib import Path

from benchmarks.phase28.calibrate import save
from benchmarks.phase28.design import checksum
from benchmarks.phase28.report import table
from benchmarks.polynomials import difference
from slotopt.absorption.evidence import audit
from slotopt.contextual import digest
from slotopt.lowering import write_case
from slotopt.relayout import Prefixes, recover
from slotopt.replay import load
from slotopt.validation import validate
from .design import ROOT, SPEC, designs, source


def flat_cases():
    raw = load(ROOT/"capture/flat.json")
    names = dict(designs())
    if len(raw)!=SPEC["cases"] or list(names)!=list(raw):
        raise ValueError("unexpected capture inventory")
    for k,spec in names.items():
        src = source(*spec)
        if digest(src)!=raw[k]["source"]:
            raise ValueError("bad source")
        yield k,src,raw[k]["target"]


def perturb(case):
    _,t,b = case
    cut = b["blocks"][0]["end"]
    for kind in ("shift","mask","bypass","outputs","commute"):
        bad = deepcopy(t)
        ops = bad["ops"]
        if kind=="shift":
            ins = next(v for v in ops if v[0]=="rotate")
            ins[2] = ins[2]%(t["width"]-1)+1
        elif kind=="mask":
            v = next(v for v in ops if v[0]=="mask")[2]
            v[v.index(1)] = 0
        elif kind=="bypass":
            # Rewire every direct use by the *second* consumer.
            for op in ops[t["outputs"][0]:]:
                for i in range(1,3 if op[0]=="add" else 2):
                    if op[i]==cut:
                        op[i] = 0
        elif kind=="outputs":
            bad["outputs"].reverse()
        else:
            ins = next(v for v in ops if v[0]=="add")
            ins[1],ins[2] = ins[2],ins[1]
        yield kind,bad


def check_edits(name,triple,cache):
    src,t,b = triple
    for kind,bad in perturb(triple):
        wrong = difference(src,bad) is not None
        try:
            recover(src,bad,expected_source=digest(src),cache=cache,budget=SPEC["work"])
            status,reason = "ACCEPT",""
        except ValueError as exc:
            status,reason = "REJECT",str(exc)
        if wrong==(status=="ACCEPT") or wrong!=(kind!="commute"):
            raise ValueError((name,kind,wrong,status))
        yield dict(name=name,kind=kind,changed=wrong,status=status,detail=reason)
    bad = deepcopy(b)
    bad["blocks"][0]["end"] -= 1
    v = validate(src,t,bad)
    if v.status!="REJECT":
        raise ValueError("bad witness accepted")
    yield dict(name=name,kind="cut",changed=False,status=v.status,detail=v.detail)


def study(dest,example=None):
    rows,edits,records = [],[],{}
    cache = Prefixes(SPEC["cache"])
    for name,src,t in flat_cases():
        sid = digest(src)
        plan,triple = recover(src,t,expected_source=sid,cache=cache,budget=SPEC["work"])
        memo = validate(*triple,budget=SPEC["work"],strategy="memo")
        _,receipt = audit(triple,[1,2,3],expected_source=sid,budget=SPEC["work"])
        if memo.status!="ACCEPT" or difference(src,t) is not None:
            raise ValueError("checker disagreement")
        blocks = triple[2]["blocks"]
        records[name] = dict(ids=plan.ids,proof=triple[2],origin=digest(receipt))
        rows.append(dict(name=name,source=sid,program=plan.program_id,
                         witness=plan.witness_id,shared=blocks[0]["end"],
                         ops=len(t["ops"]),depth=plan.graph.counts().depth,
                         work=plan.work,memo=memo.work,trace=receipt["trace"]))
        edits.extend(check_edits(name,triple,cache))
        if example and name=="fork-00-0":
            write_case(example,triple)
    # Only after reconstructing every witness do we read the withheld middle.
    oracle = load(ROOT/"capture/oracle.json")
    recovered = {k:{a:b for a,b in v["proof"]["blocks"][0].items() if a!="tags"}
                 for k,v in records.items()}
    if recovered!=oracle:
        raise ValueError("recovered cut or layout differs from Rotom")
    dest.mkdir(parents=True,exist_ok=False)
    table(dest/"coverage.csv",rows)
    table(dest/"mutations.csv",edits)
    save(dest/"evidence.json",dict(capture=checksum(ROOT/"capture/flat.json"),records=records))
    print(len(rows),"matched",len(edits),"edits",len({r["source"] for r in rows}),"sources",
          len({r["program"] for r in rows}),"programs")


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest",type=Path)
    ap.add_argument("--example",type=Path)
    args = ap.parse_args()
    study(args.dest,args.example)
