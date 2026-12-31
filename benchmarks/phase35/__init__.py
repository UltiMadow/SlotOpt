from pathlib import Path
from benchmarks.phase26.cases import inventory
from slotopt.replay import load
import json


def cases():
    for group,name,c,why in inventory(load(Path("results/phase26/rotom.json"))):
        if not c or len(c)!=3:
            yield group,name,None,why or "affine adapter only"
        else:
            yield group,name,c,None
    for line in Path("results/phase34/rotom.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["group"]=="weighted" and not row["roll"]:
            item = row["after"]
            if "internal" in item:
                yield "weighted",row["name"],(item["src"],item["target"],None),None
            else:
                yield "weighted",row["name"],None,item["reason"]
