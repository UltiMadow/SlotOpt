"""Rebuild Phase 29 summaries without a model download or homomorphic execution."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import median

from benchmarks.phase28.calibrate import SPEC as PREVIOUS, save
from benchmarks.phase28.design import checksum
from benchmarks.phase28.online import identity
from benchmarks.phase28.report import classify, interval, paired, representative, table
from slotopt.replay import load
from .freeze import records
from .history import replay
from .profiles import ROOT, SPEC

PAIRS = [tuple(SPEC["primary"]), ("latest","mean"), ("latest","margin"),
         ("latest","guard"), ("mean","robust"), ("margin","robust"), ("margin","guard"),
         *(("incumbent",k) for k in SPEC["policies"][1:])]


def measured(data,policies):
    keys = {identity(m) for m in policies.values()}
    times,ids = paired(data["samples"],keys)
    setup,plan,bind = {},{},{}
    if (len(data["setup"])!=len(keys)*SPEC["setup"] or len(data["bindings"])!=len(keys)
            or len(data["planning"])!=2*SPEC["planning"]):
        raise ValueError("extra or missing measurements")
    for k in keys:
        rows = [r for r in data["setup"] if r["key"]==k]
        setup[k] = representative(rows,SPEC["setup"],("context_ns","keys_ns","prepare_ns"))["total_ns"]
        b, = [r for r in data["bindings"] if r["key"]==k]
        if min(b["lower_ns"],b["verify_ns"],setup[k])<=0:
            raise ValueError("invalid one-time costs")
        bind[k] = b
    for p in ("latest","robust"):
        rows = [r for r in data["planning"] if r["policy"]==p]
        if sorted(r["trial"] for r in rows)!=list(range(SPEC["planning"])):
            raise ValueError("missing planning trial")
        plan[p] = median(r["search_ns"] for r in rows)
    return dict(times=times,ids=ids,setup=setup,plan=plan,bind=bind,
                worst=max(r["max_abs"] for r in data["samples"]))


def compare(runs,a,b,seed):
    online,service = [],[]
    for d in runs:
        delta = interval(d["times"][a],d["times"][b],seed)
        online.append(delta)
        fee = d["setup"][a]-d["setup"][b]
        service.append(tuple(fee+SPEC["calls"]*x for x in delta))
    out = {}
    for metric,values in (("online",online),("service",service)):
        out[metric] = classify(a==b,values)
        for repeat,ci in enumerate(values):
            for name,v in zip(("saving","lo","hi"),ci,strict=True):
                out[f"{metric}_{name}_{repeat}_ns"] = v
    return out


def prices(name,group,policies,rep,run):
    online = {k:median(t) for k,t in run["times"].items()}
    total = {k:run["setup"][k]+SPEC["calls"]*v for k,v in online.items()}
    for policy,m in policies.items():
        k = identity(m)
        guess = m["total"][-1]
        yield dict(name=name,group=group,repeat=rep,policy=policy,key=k,depth=m["depth"],
                   worst_predicted_regret=m["regret"],last_prediction_ns=guess,
                   online_ns=online[k],setup_ns=run["setup"][k],service_ns=total[k],
                   online_ape=abs(m["online"][-1]/online[k]-1),
                   setup_ape=abs(m["setup"][-1]/run["setup"][k]-1),
                   service_ape=abs(guess/total[k]-1),regret=total[k]/min(total.values())-1,
                   search_ns=run["plan"].get(policy),lower_ns=run["bind"][k]["lower_ns"],
                   verify_ns=run["bind"][k]["verify_ns"])


def summary(rows,comparisons,history):
    stats = {}
    for group in ("generated","bert"):
        stats[group] = {}
        for k in SPEC["policies"]:
            sample = [r for r in rows if r["group"]==group and r["policy"]==k]
            stats[group][k] = dict(mean_regret=sum(r["regret"] for r in sample)/len(sample),
                                   max_regret=max(r["regret"] for r in sample),
                                   median_ape=median(r["service_ape"] for r in sample))
            if k in SPEC["primary"]:
                stats[group][k].update(search_ns=median(r["search_ns"] for r in sample),
                                      verify_ns=median(r["verify_ns"] for r in sample))
    counts = {}
    for group in stats:
        counts[group] = {}
        for a,b in PAIRS:
            sample = [r for r in comparisons if (r["group"],r["base"],r["candidate"])==(group,a,b)]
            counts[group][f"{b}_vs_{a}"] = {
                key:dict(Counter(r[key] for r in sample)) for key in ("service","online")}
    prior = {}
    for k in SPEC["policies"]:
        changes = [r for r in history if r["policy"]==k and r["changed"]]
        prior[k] = dict(changes=len(changes),slower=sum(r["median_ns"]>r["base_ns"] for r in changes),
                        paired_slower=sum(r["saving_ns"]<0 for r in changes),
                        losses=sum(r["hi"]<0 for r in changes),wins=sum(r["lo"]>0 for r in changes))
    return dict(stats=stats,comparisons=counts,history=prior)

def report(dest,first=ROOT/"first",repeat=ROOT/"repeat"):
    if (SPEC["rounds"],SPEC["boot"],SPEC["tolerance"])!=(
            PREVIOUS["rounds"],PREVIOUS["bootstrap"],PREVIOUS["tolerance"]):
        raise ValueError("paired protocol mismatch")
    cases = records()
    rows,comparisons,coverage = [],[],[]
    folders = [first,repeat]
    for rep,folder in enumerate(folders):
        env = load(folder/"run.json")
        if (env["repeat"]!=rep or env["selection"]!=checksum(ROOT/"selection.json")
                or env["status"]!={k:"OK" for k in cases}):
            raise ValueError("incomplete or stale data")
    for i,(name,r) in enumerate(cases.items()):
        p = r["policies"]
        group = r["group"]
        runs = []
        for rep,folder in enumerate(folders):
            data = load(folder/(name+".json"))
            if data["name"]!=name or data["status"]!="OK":
                raise ValueError("failed or mislabeled case")
            run = measured(data,p)
            runs.append(run)
            rows.extend(prices(name,group,p,rep,run))
        if runs[0]["ids"]!=runs[1]["ids"]:
            raise ValueError("repeats have different inputs")
        coverage.append(dict(name=name,group=group,front=len(r["front"]),visits=r["visits"],
                            peak=r["peak"],pruned=r["pruned"],paths=r["oracle"].get("paths"),
                            snapshots=len(runs[0]["times"]),max_abs=max(d["worst"] for d in runs)))
        for a,b in PAIRS:
            ka,kb = identity(p[a]),identity(p[b])
            comparisons.append(dict(name=name,group=group,base=a,candidate=b,
                                    **compare(runs,ka,kb,SPEC["seed"]+i)))
    history = replay()
    result = summary(rows,comparisons,history)
    result.update(snapshots=sum(r["snapshots"] for r in coverage),
                  executions=2*(SPEC["rounds"]+1)*sum(r["snapshots"] for r in coverage),
                  max_abs=max(r["max_abs"] for r in coverage))
    dest.mkdir(parents=True,exist_ok=False)
    for k,values in (("coverage",coverage),("costs",rows),("paired",comparisons),("history",history)):
        table(dest/(k+".csv"),values)
    save(dest/"summary.json",result)
    print(result["history"])
    for g,c in result["comparisons"].items():
        print(g,c["robust_vs_latest"])
    print("executions",result["executions"],"max error",result["max_abs"])


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest",type=Path)
    ap.add_argument("--first",type=Path,default=ROOT/"first")
    ap.add_argument("--repeat",type=Path,default=ROOT/"repeat")
    args = ap.parse_args()
    report(args.dest,args.first,args.repeat)
