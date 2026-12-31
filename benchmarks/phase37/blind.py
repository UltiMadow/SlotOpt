"""One fresh, limited process per attempt. No oracle or previous decisions here."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter_ns

from benchmarks.phase23.design import canonical, digest
from benchmarks.phase36.export import source, target
from .design import SPEC


def variants(s,t):
    yield "original",t
    for k,op in enumerate(t["ops"]):
        if op[0]=="add" and op[1]!=op[2]:
            v=deepcopy(t)
            v["ops"][k][1:] = op[1:][::-1]
            yield "swap",v
            break
    for kind in ("square","mul","mask","rotate"):
        for k,op in enumerate(t["ops"]):
            if op[0]!=kind:
                continue
            v=deepcopy(t)
            if kind=="square":
                v["ops"][k]=["add",op[1],op[1]]
            elif kind in ("mul","mask"):
                v["ops"][k][-1][0]=int(not op[2][0])
            else:
                if t["width"]<=2:
                    continue
                v["ops"][k][-1]=op[2]%(t["width"]-1)+1
            yield "edit",v
            return


def python_worker(method,path):
    from slotopt.contextual import digest as source_id
    from slotopt.regions import recover, replay, Unknown, NoWitness
    s,t=json.loads(path.read_text())
    sid=source_id(s)
    start=perf_counter_ns()
    try:
        r,b=recover(s,t,expected_source=sid,mode=method,budget=SPEC["python_work"])
    except Unknown as e:
        status="unknown"
        reason=str(e)
    except (NoWitness,ValueError) as e:
        status="noWitness"
        reason=str(e)
    else:
        elapsed=perf_counter_ns()-start
        start=perf_counter_ns()
        if replay(s,t,r,expected_source=sid,budget=SPEC["python_work"]).ids!=b.ids:
            raise ValueError("stale proof")
        return dict(status="accept",reason=b.method,ns=elapsed,replay=perf_counter_ns()-start,
                    evidence=len(canonical(r).encode()),receipt=digest(r))
    return dict(status=status,reason=reason,ns=perf_counter_ns()-start)


def attempt(s,t,method,d,exe):
    lean=method in ("local","full","fallback")
    start=perf_counter_ns()
    obj=dict(key="case",src=source(s),dst=target(s,t),limit=SPEC["lean_gates"]) if lean else [s,t]
    blob=canonical(obj)+"\n"
    prep=perf_counter_ns()-start
    job=d/"job"
    job.write_text(blob)
    command=([str(exe),str(job),method] if lean else
             [sys.executable,"-m","benchmarks.phase37.blind",method,str(job)])
    rss=d/"rss"
    args=["/usr/bin/time","-o",str(rss),"-f","%M","prlimit",
          "--as="+str(SPEC["memory_mib"]*1024**2),"--cpu="+str(SPEC["cpu_seconds"]),
          "--core=0","--",*command]
    start=perf_counter_ns()
    # Each worker is CPU-only. The kernel CPU and address-space limits apply
    # to the child even if an external wall-clock limit expires.
    proc=subprocess.run(args,text=True,capture_output=True,timeout=SPEC["timeout"])
    wall=perf_counter_ns()-start
    if proc.returncode:
        err=proc.stderr.lower()
        if proc.returncode in (137,152) or any(v in err for v in ("out of memory","bad_alloc","memoryerror")):
            result=dict(status="resource",reason="limit")
        elif "stack overflow" in err or proc.returncode==139:
            result=dict(status="runtime",reason="stack" if "stack overflow" in err else "signal")
        else:
            raise RuntimeError((method,proc.returncode,err[-500:]))
    elif lean:
        name,status,ns=proc.stdout.strip().split(",")
        if name!="case" or status not in ("unknown","accept","unequalForms","invalid"):
            raise ValueError(proc.stdout)
        result=dict(status=status,ns=int(ns),reason="")
    else:
        result=json.loads(proc.stdout)
    result.update(kib=int(rss.read_text().splitlines()[-1]),wall=wall,prep=prep,
                  input_bytes=len(blob.encode()))
    return result


def run(data,work,exe):
    rng=random.Random(SPEC["seed"])
    for item in data:
        if "target" not in item:
            continue
        s=item["src"]
        for variant,t in variants(s,item["target"]):
            methods=SPEC["methods"].copy()
            repeats=SPEC["repetitions"] if variant=="original" else 1
            for k in range(repeats):
                rng.shuffle(methods)
                for method in methods:
                    result=attempt(s,t,method,work,exe)
                    yield dict(key=item["key"],variant=variant,trial=k,method=method,
                               inputs=digest([s,t]),**result)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("method",choices=["collapse","auto","blocks"])
    ap.add_argument("input",type=Path)
    args=ap.parse_args()
    print(json.dumps(python_worker(args.method,args.input)))
