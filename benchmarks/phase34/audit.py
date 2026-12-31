"""Recompute source-level counts and exact checks from the paired snapshots."""
import csv
import json
from pathlib import Path
import sys

from benchmarks.phase23.design import digest
from benchmarks.polynomials import difference
from .capture import boundaries, frame


def audit(path):
    data = [json.loads(line) for line in path.read_text().splitlines()]
    if [(r["name"],r["roll"]) for r in data]!=[(r["id"],b) for r,_ in frame() for b in (False,True)]:
        raise ValueError("capture frame changed")
    for off,on in zip(data[::2],data[1::2]):
        row = dict(name=off["name"],group=off["group"])
        for rec,mode in ((off,"off"),(on,"on")):
            for stage in ("before","after"):
                item = rec.get(stage,{})
                status = rec.get("error") or item.get("reason","exact")
                if status=="exact":
                    s,t = item["src"],item["target"]
                    if (digest(t)!=item["program"] or
                            digest([s["input"],s["outputs"][0]["slots"]])!=item["interface"] or
                            difference(s,t) or boundaries(s,t)!=item["internal"]):
                        raise ValueError((rec["name"],mode,stage))
                row[mode+"_"+stage] = status
            a,b = rec.get("before",{}),rec.get("after",{})
            row[mode+"_cleanup"] = (a["program"]!=b["program"]
                                    if "program" in a and "program" in b else "")
            ns = b.get("internal",[])
            row[mode+"_internal"] = len(ns) if "internal" in b else ""
            row[mode+"_absent"] = sum(not n["registers"] for n in ns) if "internal" in b else ""
        x,y = off.get("after",{}),on.get("after",{})
        for key in ("interface","program"):
            row["roll_changes_"+key] = x[key]!=y[key] if key in x and key in y else ""
        yield row


if __name__=="__main__":
    rows = list(audit(Path(sys.argv[1])))
    writer = csv.DictWriter(sys.stdout,fieldnames=rows[0],lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
