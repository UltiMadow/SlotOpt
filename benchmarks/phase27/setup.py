"""Supplemental service costs under separate depth-3 and depth-2 deployments."""
import argparse
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns as clock

from benchmarks.phase26.study import output_csv
from slotopt.bridge import VerifiedPlan
from slotopt.ckks import Client
from slotopt.execution import CheckedRunner
from .analysis import break_even
from .design import DATA, H, P
from .online import frozen
from .report import read, check_trials


def setup(record, name, rng):
    pool = {tuple(item["ids"]):item["case"] for item in record["pool"]}
    plans = {}
    for key in ("seed", "J"):
        ids = tuple(record["policies"][key]["ids"])
        plan = VerifiedPlan.from_case(pool[ids], budget=H["budget"])
        if plan.ids != ids:
            raise ValueError("wrong snapshot")
        plans[key] = plan
    order = list(plans)
    for trial in range(P["key_repeats"]):
        rng.shuffle(order)
        for key in order:
            plan = plans[key]
            depth = plan.graph.counts().depth
            t0 = clock()
            c = Client(plan.graph.width, depth)
            c.ensure_keys(plan.graph)
            t1 = clock()
            runner = CheckedRunner(plan, c)
            t2 = clock()
            yield dict(name=name, policy=key, depth=depth, trial=trial, context_keys_ns=t1-t0,
                       prepare_ns=t2-t1, combined_ns=t2-t0)
            del runner, c


def service_costs(folder, analysis, sensitivity):
    costs = read(analysis/"costs.csv")
    comparisons = [r for r in read(sensitivity/"comparison.csv")
                   if r["baseline"] == "seed3" and r["alternative"] == "J2"]
    for rep in range(H["repeats"]):
        setups = read(folder/f"setup-{rep}.csv")
        for diff in comparisons:
            name = diff["name"]
            ledger = {r["policy"]:r for r in costs if r["name"] == name and int(r["repeat"]) == rep}
            row = dict(name=name, repeat=rep)
            for key, field in [("seed","base"), ("J","alternative")]:
                values = [r for r in setups if r["name"] == name and r["policy"] == key]
                check_trials(values, P["key_repeats"])
                backend = median(int(r["combined_ns"]) for r in values)
                common = sum(int(ledger[key][k+"_ns"]) for k in ("compile","import","evidence"))
                plan = int(ledger[key]["planning_ns"])
                row[key+"_backend_ns"] = backend
                row[key+"_setup_ns"] = common+plan+backend
                online = int(diff[f"{field}_ns_{rep}"])
                for n in P["amortize"]:
                    row[f"{key}_R{n}_ns"] = common+plan+backend+n*online
            cold = row["J_setup_ns"]-row["seed_setup_ns"]
            # Existing raw service retains the imported case, but no alternate keys or plan.
            switch = row["J_backend_ns"]+int(ledger["J"]["planning_ns"])
            saving = int(diff[f"paired_ns_{rep}"])
            lo = float(diff[f"lo_ns_{rep}"])
            yield dict(row, saving_ns=saving, cold_extra_ns=cold, switch_ns=switch,
                       cold_R=break_even(cold, saving), switch_R=break_even(switch, saving),
                       switch_R_lower=break_even(switch, lo))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--repeat", type=int, choices=(0,1))
    ap.add_argument("--analysis", type=Path, default=DATA/"analysis")
    ap.add_argument("--sensitivity", type=Path, default=DATA/"depth")
    args = ap.parse_args()
    if args.repeat is None:
        output_csv(args.dest/"service.csv", list(service_costs(args.dest, args.analysis, args.sensitivity)))
    else:
        args.dest.mkdir(parents=True, exist_ok=True)
        records = frozen(DATA/("first" if not args.repeat else "repeat"))
        rng = random.Random(H["seed"]+50000+args.repeat)
        rows = [r for name, rec in records.items() for r in setup(rec, name, rng)]
        output_csv(args.dest/f"setup-{args.repeat}.csv", rows)
