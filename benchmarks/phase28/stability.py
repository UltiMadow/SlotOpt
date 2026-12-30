"""Scheduled exploratory remeasurements on a fixed panel, never used for selection."""
import argparse
from datetime import datetime, timedelta, timezone
import fcntl
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

from slotopt.contextual import price
from slotopt.replay import load
from .calibrate import ROOT, runtime, save
from .design import checksum
from .freeze import bind, selection
from .online import identity
from .report import paired, interval
from .transfer import OUT, frozen
from .width_timing import run

BASE = Path("artifacts/phase28-night")
TZ = timezone(timedelta(hours=8))
FIRST = datetime(2026,12,31,1,45,tzinfo=TZ)
STOP = datetime(2026,12,31,9,43,tzinfo=TZ)
PANEL = ("fork-b1","pin-b1","residual-b1","bypass-b1","residual-32-32",
         "residual-64-32","residual-64-64","pinned-64-32")


def clock():
    return datetime.now(TZ)


def window(t):
    if t < FIRST or t >= STOP:
        return None
    return min(16,1+int((t-FIRST).total_seconds()//1800))


def inputs():
    _, cases = selection()
    cases.update(frozen())
    return {k:cases[k] for k in PANEL}


def calibration(configs):
    import json
    prices = {}
    for slots, depth in sorted(configs):
        raw = subprocess.check_output([sys.executable,"-m","benchmarks.phase28.calibrate",
                                      "unused","--worker",str(slots),str(depth)],timeout=90)
        prices[slots, depth] = json.loads(raw)
    return prices


def pick(record, prices):
    candidates = {}
    for m in record["policies"].values():
        key = identity(m)
        if key in candidates:
            continue
        plan = bind(record["artifacts"][m["ids"][1]],record["source"])
        if list(plan.ids) != m["ids"]:
            raise ValueError("bad snapshot")
        p = prices[plan.graph.width,m["depth"]]
        c = price(plan,p,100)
        candidates[key] = dict(total=c.total_ns,online=c.online_ns)
    return min(candidates,key=lambda k:candidates[k]["total"]),candidates


def describe(name, record, refresh, samples, index):
    opts = record["policies"]
    times,_ = paired(samples,{identity(v) for v in opts.values()})
    base, original = ("post","joint100") if "post" in opts else ("shallow","joint")
    a, b = identity(opts[base]),identity(opts[original])
    actual = {k:median(v) for k,v in times.items()}
    best = min(actual.values())
    diff,lo,hi = interval(times[a],times[b],28000+index)
    return dict(name=name,baseline=a,original=b,refresh=refresh,
                original_ns=actual[b],refreshed_ns=actual[refresh],best_ns=best,
                paired_ns=diff,lo_ns=lo,hi_ns=hi,share=diff/actual[a],
                changed=b!=refresh,regret=actual[b]/best-1,refreshed_regret=actual[refresh]/best-1,
                max_abs=max(r["max_abs"] for r in samples))


def block(folder, number):
    folder.mkdir(parents=True,exist_ok=False)
    save(folder/"start.json",dict(number=number,time=clock().isoformat(),env=runtime(),
         python_env=Path(sys.prefix).name,study=checksum(Path(__file__)),
         primary=checksum(ROOT/"selection.json"),supplement=checksum(OUT/"selection.json")))
    graphs = inputs()
    configs = {(len(next(iter(r["artifacts"].values()))[0]["input"]),m["depth"])
               for r in graphs.values() for m in r["policies"].values()}
    prices = calibration(configs)
    save(folder/"prices.json",list(prices.values()))
    frozen_picks = {name:pick(r,prices) for name,r in graphs.items()}
    save(folder/"picks.json",frozen_picks)
    rows = []
    for i,(key,r) in enumerate(graphs.items()):
        # Each process is bounded. OpenFHE evaluation key caches die with the process.
        idx = (number+1)*100+i
        data = run(r,idx,number+2)
        save(folder/(key+".json"),data)
        rows.append(describe(key,r,frozen_picks[key][0],data,idx))
    save(folder/"done.json",dict(end=clock().isoformat(),rows=rows))


def due(root, number):
    root.mkdir(parents=True,exist_ok=True)
    name = f"{number:02d}"
    with (root/"run.lock").open("a") as f:
        try:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print("already running")
            return
        if (root/name).exists():
            print("already recorded",name)
            return
        now = clock()
        if number and number != window(now):
            raise ValueError("cannot backfill a time window")
        if number and now+timedelta(minutes=6) >= STOP:
            print("too late to start")
            return
        result = subprocess.run([sys.executable,"-m","benchmarks.phase28.stability","--worker",
                                 str(number),"--root",str(root)],timeout=330)
        result.check_returncode()
        print("complete",name,clock().isoformat(),flush=True)


def summarize(root, export=None):
    graphs = inputs()
    done, partial, data = [], [], []
    for n in range(17):
        folder = root/f"{n:02d}"
        if not folder.exists():
            continue
        if not (folder/"done.json").exists():
            partial.append(n)
            continue
        meta = load(folder/"start.json")
        if (meta["number"] != n or meta["primary"] != checksum(ROOT/"selection.json")
                or meta["supplement"] != checksum(OUT/"selection.json")
                or meta["study"] != checksum(Path(__file__))
                or (n and n != window(datetime.fromisoformat(meta["time"])))):
            raise ValueError("wrong observation metadata")
        prices = {(p["slots"],p["depth"]):p for p in load(folder/"prices.json")}
        original = load(folder/"picks.json")
        rows = []
        for i,(key,r) in enumerate(graphs.items()):
            choice = pick(r,prices)
            if list(choice) != original[key]:
                raise ValueError("recalibration ranking changed")
            observations = load(folder/(key+".json"))
            rows.append(describe(key,r,choice[0],observations,(n+1)*100+i))
        if rows != load(folder/"done.json")["rows"]:
            raise ValueError("nonreproducible paired analysis")
        done.append(n)
        if n:
            data.extend(dict(slot=n, time=meta["time"], **v) for v in rows)
    observed = [i for i in done if i]
    info = dict(pilot=0 in done, observed=observed, partial=partial,
                missing=sorted(set(range(1,17))-set(observed)), by_case={})
    if data:
        for key in PANEL:
            v = [r for r in data if r["name"]==key]
            info["by_case"][key] = dict(median_share=median(r["share"] for r in v),
                 wins=sum(r["lo_ns"]>0 for r in v), losses=sum(r["hi_ns"]<0 for r in v),
                 same=sum(r["baseline"]==r["original"] for r in v),
                 refreshed_changes=sum(r["changed"] for r in v))
        info.update(median_regret=median(r["regret"] for r in data),
                    refreshed_regret=median(r["refreshed_regret"] for r in data),
                    max_abs=max(r["max_abs"] for r in data))
    if export is not None:
        import shutil
        from .report import table
        export.mkdir(parents=True,exist_ok=False)
        for n in done:
            folder = root/f"{n:02d}"
            target = export/folder.name
            target.mkdir()
            for name in (*PANEL,"prices","picks","start","done"):
                shutil.copyfile(folder/(name+".json"), target/(name+".json"))
        save(export/"summary.json",info)
        if data:
            table(export/"paired.csv",data)
    return info


def tick(root):
    n = window(clock())
    if n is None:
        print("outside observation window")
        return
    python = Path(".venv" if n%2 else "artifacts/fresh22")/"bin/python"
    subprocess.run([str(python),"-m","benchmarks.phase28.stability","--root",str(root),
                    "--slot",str(n)],check=True,timeout=345)


def watch(root):
    root.mkdir(parents=True,exist_ok=True)
    with (root/"watch.lock").open("a") as file:
        try:
            fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print("observer already running")
            return
        for i in range(1,17):
            target = FIRST+timedelta(minutes=30*(i-1))
            delay = (target-clock()).total_seconds()
            if delay > 0:
                time.sleep(delay)
            if window(clock()) != i:
                continue
            try:
                tick(root)
            except (OSError,subprocess.SubprocessError) as exc:
                print("observation failure", i, str(exc),flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=BASE)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--pilot",action="store_true")
    group.add_argument("--watch",action="store_true")
    group.add_argument("--due",action="store_true")
    group.add_argument("--summary",action="store_true")
    group.add_argument("--export",type=Path)
    group.add_argument("--slot",type=int,choices=range(1,17))
    group.add_argument("--worker",type=int,choices=range(17))
    args = ap.parse_args()
    if args.worker is not None:
        block(args.root/f"{args.worker:02d}",args.worker)
    elif args.watch:
        watch(args.root)
    elif args.due:
        tick(args.root)
    elif args.summary or args.export:
        print(summarize(args.root,args.export))
    else:
        due(args.root,args.slot or 0)
