"""Post-decision only. No truth label is input to any of the six methods."""
from collections import Counter,defaultdict
import json
from pathlib import Path
from statistics import median

from benchmarks.phase23.design import digest,polynomial_digest
from benchmarks.phase27.audit import attempts,evidence
from benchmarks.phase35 import cases
from benchmarks.phase35.study import table
from benchmarks.polynomials import difference,source_maps
from slotopt.contextual import digest as source_id
from slotopt.regions import recover,replay
from .blind import variants
from .design import SPEC


def physical(t):
    ids=["input"]
    for op,a,*rest in t["ops"]:
        key=([op,sorted([ids[a],ids[rest[0]]])] if op=="add" else [op,ids[a],*rest])
        ids.append(digest(key))
    return digest([t["width"],[ids[r] for r in t["outputs"]]])


def signatures(s,t):
    topo=digest([[(v["op"],v["args"]) for v in s["nodes"]],[o["node"] for o in s["outputs"]]])
    interface=digest([s["features"],s["batch"],s["input"],[o["slots"] for o in s["outputs"]]])
    outputs=[]
    for o in s["outputs"]:
        n=max(i for i in o["slots"] if type(i) is int)+1
        outputs.append(dict(o,slots=list(range(n))))
    return dict(topology=topo,interface=interface,physical=physical(t),
                logical=polynomial_digest(source_maps(dict(s,outputs=outputs))))


def development():
    for _,_,c,_ in cases():
        if c:
            yield c[:2]
    for row,runs in attempts(Path("results/phase27/first")):
        for item in runs:
            if item.get("imported"):
                yield evidence(row,item)[:2]
    for split in ("dev","held"):
        path=Path("results/phase33")/split/"flat.json"
        for row in json.loads(path.read_text()).values():
            yield row["src"],row["target"]


def overlap():
    previous=defaultdict(set)
    for s,t in development():
        for k,v in signatures(s,t).items():
            previous[k].add(v)
    return previous


def stress_oracle(t):
    # Every intermediate has the form (sum of inputs in a support)^d times a
    # coefficient. Check the supports directly, without expanding all words.
    w=t["width"]
    regs=[[(frozenset([j]),1,1) for j in range(w)]]
    for kind,a,*rest in t["ops"]:
        first=regs[a]
        if kind=="rotate":
            k,=rest
            out=first[k:]+first[:k]
        elif kind=="square":
            out=[(u,d*2,c*c) for u,d,c in first]
        else:
            assert kind=="add"
            out=[]
            for (u,d,c),(v,e,h) in zip(first,regs[rest[0]],strict=True):
                if u==v and d==e:
                    out.append((u,d,c+h))
                elif d==e==1 and c==h and not (u&v):
                    out.append((u|v,1,c))
                else:
                    raise ValueError("outside independent reduction oracle")
        regs.append(out)
    return regs[t["outputs"][0]]


def truth(item,s,t):
    if item["group"] in ("pilot","stress"):
        n,k=item["n"],item["depth"]
        assert s["nodes"][0]["weights"]==[[1]*n] and len(s["nodes"])==1+k
        assert s["nodes"][0]["args"]==[0] and all(
            node==dict(op="square",args=[i]) for i,node in enumerate(s["nodes"][1:],1))
        assert s["input"]==list(range(n)) and s["outputs"]==[dict(node=k+1,slots=[0]*n)]
        assert s["batch"]==1 and s["features"]==n and len(t["outputs"])==1 and t["width"]==n
        values=stress_oracle(t)
        if values==[(frozenset(range(n)),2**k,1)]*n:
            return ""
        # The prescribed edit replaces the first square with a doubling.
        if all(0 in u and c!=1 for u,d,c in values):
            return "unit input 0: expected 1, got "+str(values[0][2])
        raise ValueError("unclassified stress edit")
    return str(difference(s,t) or "")


def verify(data,decisions,out):
    previous=overlap()
    by=defaultdict(list)
    seen=set()
    for r in decisions:
        tag = r["key"],r["variant"],r["method"]
        if (tag,r["trial"]) in seen:
            raise ValueError("duplicate trial")
        seen.add((tag,r["trial"]))
        by[tag].append(r)
    records,mutants,hashes,totals=[],[],[],[]
    for item in data:
        group,key=item["group"],item["key"]
        base=dict(key=key,group=group,family=item["family"])
        if "target" not in item:
            records.append(dict(**base,status=item["error"],detail=item["detail"]))
            continue
        s=item["src"]
        if group in ("upstream","tensor"):
            sigs=signatures(s,item["target"])
            hashes.append(dict(**base,**sigs,**{k+"_seen":v in previous[k] for k,v in sigs.items()}))
        results={}
        for variant,t in variants(s,item["target"]):
            delta=truth(item,s,t)
            if variant!="edit" and delta:
                raise ValueError((key,"original or swap disagrees",delta))
            for method in SPEC["methods"]:
                rows=by.pop((key,variant,method))
                reps=SPEC["repetitions"] if variant=="original" else 1
                if sorted(r["trial"] for r in rows)!=list(range(reps)) or any(
                        r["inputs"]!=digest([s,t]) for r in rows):
                    raise ValueError("missing trial or different input")
                statuses=set(r["status"] for r in rows)
                if delta and "accept" in statuses:
                    raise ValueError(("wrong acceptance",key,method,delta))
                status=rows[0]["status"] if len(statuses)==1 else "unstable"
                if variant!="original":
                    mutants.append(dict(**base,method=method,variant=variant,delta=delta,status=status))
                    continue
                results[method]=status
                if status=="accept" and method=="auto":
                    receipt,bound=recover(s,t,expected_source=source_id(s))
                    if any(r["receipt"]!=digest(receipt) for r in rows):
                        raise ValueError("different proof")
                    receipt["ids"][-1]="stale"
                    try:
                        replay(s,t,receipt,expected_source=source_id(s))
                    except ValueError:
                        pass
                    else:
                        raise ValueError("damaged evidence accepted")
                def mid(field):
                    return median(r[field] for r in rows) if all(field in r for r in rows) else ""
                totals.append(dict(**base,method=method,status=status,ns=mid("ns"),
                                   prep_ns=mid("prep"),replay_ns=mid("replay"),wall_ns=mid("wall"),
                                   max_kib=max(r["kib"] for r in rows),input_bytes=mid("input_bytes"),
                                   witness_bytes=mid("evidence")))
        records.append(dict(**base,status="imported",detail="",**results))
    if by:
        raise ValueError("unexpected rows")
    table(out/"coverage.csv",[{**dict.fromkeys(SPEC["methods"],""),**r} for r in records])
    table(out/"changes.csv",mutants)
    table(out/"profiles.csv",totals)
    if hashes:
        table(out/"overlap.csv",hashes)
    for group in sorted({r["group"] for r in records}):
        rows=[r for r in records if r["group"]==group]
        print(group,len(rows),Counter(r["status"] for r in rows),
              {m:sum(r.get(m)=="accept" for r in rows) for m in SPEC["methods"]})
    return records
