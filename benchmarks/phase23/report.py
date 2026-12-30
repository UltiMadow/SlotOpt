"""Replay every exact single deletion and policy from the published physical graphs."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from benchmarks.polynomials import target_maps
from .analysis import optimize, decode, serial, study, wins
from .design import CONFIG, canonical, digest, manifest, polynomial_digest
from .figure import render


def checked(row):
    f = row["fixture"]
    if (row["target"] != digest(f["target"]) or
            row["interface"] != digest([f["src"]["input"], f["output"]]) or
            row["logical"] != polynomial_digest(target_maps(f["src"], f["target"]))):
        raise ValueError("invalid archived graph or logical digest")
    report = study(f)
    if canonical(row["counts"]) != canonical(report["policies"]["R"]["counts"]):
        raise ValueError("cost mismatch")
    return report


def index(rows):
    frozen = manifest()["samples"]
    pool = {s["id"]:s for s in frozen if s["split"]=="dev"}
    grouped = {i:[] for i in pool}
    for row in rows:
        grouped[row["id"]].append(row)
    for i, records in grouped.items():
        spec = pool[i]
        forms = ["original"]
        if spec["group"]=="grid" and spec["template"] in (
                "slice","square_slice","split_add","residual_slice"):
            forms.append("split-index")
            if spec["n"]//spec["g"] == 2:
                forms.append("integer-index")
        required = [(form,r) for form in forms for r in CONFIG["layouts"]]
        if [r["status"] for r in records] == ["TIMEOUT","TIMEOUT"]:
            required = required[:2]
        if [(r["form"],r["rolls"]) for r in records] != required:
            raise ValueError(f"missing, duplicate or reordered policy for {i}")
        # Precedence depends on feasibility only, never on a saving.
        chosen = next((r for r in records if r["status"] in ("EXACT","STRUCTURAL")), records[0])
        yield spec,records,chosen


def assess(spec, records, row):
    base = dict(id=row["id"],group=spec["group"],template=spec["template"],
                form=row["form"],rolls=row["rolls"],status=row["status"])
    if row["status"]!="EXACT":
        return base
    details = checked(row)
    other = [r for r in records if r is not row and r["status"]=="EXACT"]
    alternatives = [r for r in other if r["interface"] == row["interface"]
                    and r["source"]==row["source"] and r["logical"]==row["logical"]]
    different = [r for r in alternatives if r["kernels"] != row["kernels"]]
    p = details["policies"]
    controls = [p[k]["counts"] for k in ("R","Z","F","C","H") if k in p]
    for r in other:
        compare = checked(r)
        if r in alternatives:
            controls.extend(q["counts"] for k,q in compare["policies"].items() if k not in ("A","CA"))
    # An identical layout policy is a repeat, not a fresh control.
    eligible = bool(different or ("H" in p and p["H"]["digest"]!=p["R"]["digest"]))
    strong = any(all(wins(p[k]["counts"],c) for c in controls) for k in ("A","CA"))
    return base | details | dict(alternate_layouts=len(different),hand="H" in p,
                                 mismatched=len(other)-len(alternatives),eligible=eligible,
                                 beats_controls=strong,qualifies=strong and eligible)


def totals(cases):
    exact = [x for x in cases if x["status"]=="EXACT"]
    tests = [m for r in exact for m in r["masks"]]
    policies = [r["policies"] for r in exact]
    def changes(key):
        return sum(wins(p[key]["counts"],p["R"]["counts"]) for p in policies)
    return dict(attempted=len(cases), status=dict(Counter(r["status"] for r in cases)),
                original_exact=sum(r["form"]=="original" for r in exact),
                exact_cases_with_masks=sum(bool(r["masks"]) for r in exact),
                trial_masks=len(tests),sum_masks=sum("SUM" in t["kernels"] for t in tests),
                safe=sum(t["difference"] is None for t in tests),
                safe_sum=sum("SUM" in t["kernels"] and t["difference"] is None for t in tests),
                blocked=sum(t["difference"] is not None for t in tests),
                missed=sum(t["difference"] is None and t["conflict"] is not None for t in tests),
                improved={k:changes(k) for k in ("Z","F","C","A","CA")},
                same_A_C=sum(p["A"]["digest"]==p["C"]["digest"] for p in policies),
                distinct_layouts=sum(bool(r["alternate_layouts"]) for r in exact),
                hand=sum(r["hand"] for r in exact),
                hand_on_wins=sum(r["hand"] and bool(r["policies"]["A"]["edits"]) for r in exact),
                eligible=sum(r["eligible"] for r in exact), strong=sum(r["qualifies"] for r in exact))


def summary(cases):
    up = [r for r in cases if r["group"]!="grid"]
    grid = [r for r in cases if r["group"]=="grid"]
    families = {r["template"] for r in up if r.get("qualifies")}
    return dict(upstream=totals(up),grid=totals(grid),
                by_template={k:totals([r for r in grid if r["template"]==k])
                             for k in CONFIG["grid"]["dev"]},
                qualifying=sorted(families),
                gate="CONTINUE" if len(families)>=CONFIG["min_independent"] else "NOT_MET")


def csv_rows(cases):
    yield ["id","group","form","status","masks","safe","wrong","sum_masks","Z","F","C","A","CA",
           "H","A_equals_C","layout_changes","beats_controls","qualifies"]
    for r in cases:
        row = [r["id"],r["group"],r["form"],r["status"]]
        if r["status"]!="EXACT":
            yield row+[""]*14
            continue
        m,p = r["masks"],r["policies"]
        safe = sum(t["difference"] is None for t in m)
        yield row+[len(m),safe,len(m)-safe,sum("SUM" in t["kernels"] for t in m),
                   *[p[k]["counts"]["masks"] if k in p else "" for k in ("Z","F","C","A","CA","H")],
                   int(p["A"]["digest"]==p["C"]["digest"]),r["alternate_layouts"],
                   int(r["beats_controls"]),int(r["qualifies"])]


def produce(raw, dest):
    rows = [json.loads(line) for line in Path(raw).read_text().splitlines()]
    census = list(index(rows))
    cases = [assess(*entry) for entry in census]
    dest.mkdir(parents=True,exist_ok=False)
    def write(name,data):
        (dest/name).write_text(json.dumps(data,sort_keys=True,indent=2)+"\n")
    write("summary.json",summary(cases))
    (dest/"audit.jsonl").write_text("".join(canonical(r)+"\n" for r in cases))
    with (dest/"cases.csv").open("w",newline="") as f:
        csv.writer(f,lineterminator="\n").writerows(csv_rows(cases))
    # Complete, independently replayable traces for two upstream reductions.
    for spec,_,row in census:
        if spec["id"] in ("unary-sum-twice","regression-sum11-256") and row["status"]=="EXACT":
            f = row["fixture"]
            g = decode(f["target"])
            after,edits = optimize(g,f["src"]["input"],"A")
            write(spec["id"]+".json", dict(original=f,optimized=serial(after),edits=edits,
                 mask_tests=checked(row)["masks"],logical=row["logical"]))
    example = dest/"unary-sum-twice.json"
    if example.exists():
        (dest/"slot-demand.svg").write_text(render(json.loads(example.read_text())))
    print(canonical(summary(cases)["upstream"]))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw",type=Path)
    ap.add_argument("dest",type=Path)
    args = ap.parse_args()
    produce(args.raw,args.dest)
