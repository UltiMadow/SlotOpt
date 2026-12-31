"""Development replay. Use only each chronological prefix for ranking."""
from statistics import median

from benchmarks.phase28.report import interval, paired
from benchmarks.phase28.stability import PANEL, inputs, pick
from benchmarks.phase28.online import identity
from slotopt.replay import load
from slotopt.robust import switch, worst
from .profiles import HISTORY, SPEC


def rank(initial,columns):
    keys = list(columns[0])
    if any(set(row)!=set(keys) for row in columns):
        raise ValueError("candidate pool changed")
    vectors = {k:tuple(c[k] for c in columns) for k in keys}
    ideal = tuple(min(row.values()) for row in columns)
    latest = min(keys,key=columns[-1].get)
    robust = min(keys,key=lambda k:(worst(vectors[k],ideal),sum(vectors[k])))
    margin = switch(vectors[initial],vectors[latest],margin_percent=SPEC["margin_percent"])
    return dict(incumbent=initial,latest=latest,margin=latest if margin else initial,
                mean=min(keys,key=lambda k:sum(vectors[k])),robust=robust,
                guard=robust if switch(vectors[initial],vectors[robust]) else initial)


def replay():
    graphs = inputs()
    rows = []
    prefixes = {name:[] for name in PANEL}
    for i in range(1,17):
        folder = HISTORY/f"{i:02d}"
        profiles = {(p["slots"],p["depth"]):p for p in load(folder/"prices.json")}
        saved = load(folder/"picks.json")
        for j,name in enumerate(PANEL):
            record = graphs[name]
            opts = record["policies"]
            initial = identity(opts["joint100" if "post" in opts else "joint"])
            refreshed,prices = pick(record,profiles)
            if saved[name]!=[refreshed,prices]:
                raise ValueError("historical ranking mismatch")
            current = {k:c["total"] for k,c in prices.items()}
            prefixes[name].append(current)
            chosen = rank(initial,prefixes[name])
            if chosen["latest"]!=refreshed:
                raise ValueError("latest changed")
            times,_ = paired(load(folder/(name+".json")),set(prices))
            for policy,key in chosen.items():
                mid,lo,hi = interval(times[initial],times[key],SPEC["seed"]+i*100+j)
                rows.append(dict(window=i,name=name,policy=policy,choice=key,changed=key!=initial,
                                 predicted=1-current[key]/current[initial],
                                 median_ns=median(times[key]),base_ns=median(times[initial]),
                                 saving_ns=mid,lo=lo,hi=hi))
    return rows
