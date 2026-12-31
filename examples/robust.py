"""Export one independently checked DAG deployment from multiple timing scenarios."""
import argparse
from dataclasses import asdict
import json
from math import isclose
from pathlib import Path

import numpy as np

from slotopt.bridge import VerifiedPlan
from slotopt.contextual import digest
from slotopt.lowering import write_case
from slotopt.replay import load
from slotopt.robust import Settings, decide, worst


def deploy(src,days,output,*,widths,settings=Settings(),policy="robust",execute=False):
    sid = digest(src)
    front,choices = decide(src,days,widths=widths,settings=settings)
    opt = choices[policy]
    checked,triple = opt.materialize(expected_source=sid)
    files = write_case(output,triple)
    plan = VerifiedPlan.from_files(*files,expected_source=sid,budget=60_000_000)
    if plan.ids!=checked.ids:
        raise ValueError("snapshot changed")
    r = dict(policy=policy,ids=plan.ids,layout=opt.path.label(),depth=opt.depth,
             settings=asdict(settings),widths=list(widths),profiles=digest(days),
             total_ns=opt.costs,ideal_ns=front.ideal,
             worst_relative_regret=float(worst(opt.costs,front.ideal)),
             frontier=len(front.options),visits=front.visits,peak=front.peak)
    if execute:
        from importlib.metadata import version
        from slotopt.ckks import Client
        from slotopt.execute import check_final
        from slotopt.execution import CheckedRunner

        c = Client(plan.graph.width,opt.depth)
        p = opt.profiles[0]
        if (version("openfhe")!=p["openfhe"] or c.cc.GetRingDimension()!=p["ring"]
                or c.cc.GetScalingTechnique().name!=p["mode"]):
            raise ValueError("calibration and runtime differ")
        x = np.random.default_rng(29).uniform(-.1,.1,plan.shape)
        run = CheckedRunner(plan,c)(c.encrypt(plan.pack(x)))
        if (run.ids!=plan.ids or run.registers!=plan.graph.outputs or any(
                not isclose(s.scale,p["scales"][s.level],rel_tol=1e-12) for s in run.steps)):
            raise ValueError("execution mismatch")
        r["max_abs"] = check_final(c,run,plan.reference(x))
    with (output/"deployment.json").open("x") as f:
        json.dump(r,f,allow_nan=False,indent=2)
        f.write("\n")
    return r


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo",help="generated graph, e.g. mix-64")
    group.add_argument("--source",type=Path)
    ap.add_argument("--scenarios",type=Path,help="JSON array of arrays of Phase 28 profiles")
    ap.add_argument("--widths",nargs="+",type=int)
    ap.add_argument("--policy",default="robust",
                    choices=["incumbent","latest","margin","mean","robust","guard"])
    ap.add_argument("--calls",type=int,default=100)
    ap.add_argument("--key-cap",type=int)
    ap.add_argument("--reserve",type=int,default=0)
    ap.add_argument("--limit",type=int,default=1_000_000)
    ap.add_argument("--execute",action="store_true")
    args = ap.parse_args()
    if args.demo:
        from benchmarks.phase29.design import generated
        family,size = args.demo.split("-")
        src = generated(family,int(size))
    else:
        src = load(args.source)
    if args.scenarios:
        days = load(args.scenarios)
    else:
        from benchmarks.phase29.profiles import ROOT, scenarios
        days = scenarios(len(src["input"]),load(ROOT/"calibration.json"))
    widths = args.widths
    if widths is None:
        from benchmarks.phase29.profiles import SPEC
        widths = SPEC["widths"].get(str(src["features"]),[1])
    result = deploy(src,days,args.output,widths=widths,policy=args.policy,execute=args.execute,
                    settings=Settings(args.calls,args.reserve,args.key_cap,args.limit))
    print(json.dumps(result,indent=2,allow_nan=False))
