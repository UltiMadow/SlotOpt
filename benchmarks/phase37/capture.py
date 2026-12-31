"""Generate the held programs only after verifying the development lock."""
from contextlib import redirect_stdout
import io
import random
import sys
import numpy as np

from benchmarks.phase23.collect import check_rotom
from benchmarks.phase23.design import CONFIG, ROOT, WHEEL
from benchmarks.phase23.extract import ids, serial, translate, Unsupported
from .design import controlled, frame, spec, tensor_case, upstream, SPEC


def external(group,name,n):
    from assignment.assignment import LayoutAssignment
    from backends.toy import Toy
    from frontends.tensor import TensorTerm
    from lower.lower import Lower
    from tests.test_util import get_default_args
    from util.layout_util import apply_layout

    np.random.seed(SPEC["seed"])
    random.seed(SPEC["seed"])
    term,x,w,roll,features,b,nodes = (upstream(name,TensorTerm,np) if group=="upstream"
                                      else tensor_case(name,n,TensorTerm,np))
    args=get_default_args()
    args.n,args.rolls,args.backend,args.skip_toy_eval_checks=w,roll,"toy",True
    k=LayoutAssignment(term,args).run()
    env=Lower(k).run()
    if not nodes:
        raise Unsupported("two independent secret inputs")
    if any(len(v)!=1 and op.layout.secret for op,v in env.items()):
        raise Unsupported("multiple ciphertexts")
    root,=env[k].values()
    toy=Toy(env,x,args)
    g,packed,_=translate(root,env,toy,args,x)
    dense=np.asarray(term.eval(x))
    output=ids(apply_layout(np.arange(1,dense.size+1).reshape(dense.shape),k.layout),dense.size)
    if len(output)!=w:
        raise Unsupported("wrong interface width")
    return spec(features,b,nodes,packed,output),serial(g)


def generate(split):
    if split=="held":
        check_rotom()
        if SPEC["rotom"]!=CONFIG["rotom"]:
            raise ValueError("wrong revision")
        sys.path[:0]=[str(ROOT.resolve()),str(WHEEL.resolve())]
    for group,name,n,k in frame(split):
        row=dict(group=group,family=name,n=n,depth=k,key=f"{group}-{name}-{n}-{k}")
        try:
            with redirect_stdout(io.StringIO()):
                case=(external(group,name,n) if group in ("tensor","upstream") else controlled(n,k))
            row.update(src=case[0],target=case[1])
        except Unsupported as e:
            row.update(error="unsupported",detail=str(e))
        except Exception as e:
            row.update(error=type(e).__name__,detail=str(e)[:180])
        yield row
