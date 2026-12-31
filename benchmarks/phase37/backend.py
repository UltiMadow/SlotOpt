"""Only unmodified targets accepted by the existing Python dispatch route."""
from collections import defaultdict
import numpy as np

from benchmarks.phase35.measure import expected
from benchmarks.phase35.study import table
from slotopt.ckks import Client
from slotopt.contextual import digest
from slotopt.execute import check_final
from slotopt.execution import CheckedRunner
from slotopt.regions import recover, replay
from .design import SPEC


def execute(data,records,out):
    rng=np.random.default_rng(SPEC["seed"])
    allowed={r["key"] for r in records if r.get("auto")=="accept"}
    groups=defaultdict(list)
    for item in data:
        if item["key"] in allowed:
            s,t=item["src"],item["target"]
            receipt,_=recover(s,t,expected_source=digest(s))
            bound=replay(s,t,receipt,expected_source=digest(s))
            plan=bound.plan
            groups[plan.graph.width,max(2,plan.graph.counts().depth)].append((item,plan))
    rows=[]
    for (width,depth),group in sorted(groups.items()):
        client=None
        for item,plan in group:
            n,b=plan.shape
            basis=np.zeros((n,b))
            basis[0,0]=.125
            cancel=(1-2*(np.arange(n)[:,None]%2))*np.ones((n,b))*.0625
            for typ,x in (("random",rng.uniform(-.03,.03,plan.shape)),
                          ("basis",basis),("cancel",cancel)):
                row=dict(key=item["key"],kind=typ,width=width,depth=depth,
                         source=digest(item["src"]),program=plan.program_id,
                         input=digest(x.tolist()),status="depth limit",max_abs="")
                rows.append(row)
                if depth>SPEC["ckks_depth_limit"]:
                    continue
                try:
                    if client is None:
                        client=Client(width,depth)
                    result=CheckedRunner(plan,client)(client.encrypt(plan.pack(x)))
                    if result.ids!=plan.ids or result.registers!=plan.graph.outputs:
                        raise ValueError("wrong execution binding")
                    error=check_final(client,result,expected(item["src"],x),SPEC["tolerance"])
                    row.update(status="ok",max_abs=error)
                except Exception as e:
                    row.update(status=type(e).__name__+" "+str(e)[:160])
    if rows:
        table(out/"ckks.csv",rows)
    print("CKKS",sum(r["status"]=="ok" for r in rows),"of",len(rows),
          "max",max((r["max_abs"] for r in rows if r["status"]=="ok"),default=None))
    if any(r["status"] not in ("ok","depth limit") for r in rows):
        raise ValueError("backend failure retained")
