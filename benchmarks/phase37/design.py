"""Predeclared inputs. Cases are generated only for the requested split."""
from pathlib import Path
import json

HERE = Path(__file__).parent
ROOT = Path("results/phase37")
SPEC = json.loads((HERE/"protocol.json").read_text())


def frame(split):
    if split=="dev":
        yield from (("pilot","sum",w,d) for w,d in SPEC["pilot"])
        return
    if split!="held":
        raise ValueError(split)
    for name in SPEC["upstream"]:
        yield "upstream",name,0,0
    for name in SPEC["tensor"]:
        for m in SPEC["rows"]:
            yield "tensor",name,m,0
    for n in SPEC["widths"]:
        for k in SPEC["depths"]:
            yield "stress","sum",n,k
    yield "control","distribute",2,0


def linear(a,w):
    return dict(op="linear",args=[a],weights=w)


def square(a):
    return dict(op="square",args=[a])


def add(a,b):
    return dict(op="add",args=[a,b])


def spec(n,b,nodes,packed,out):
    return dict(version=1,features=n,batch=b,input=packed,nodes=nodes,
                outputs=[dict(node=len(nodes),slots=out)])


def controlled(n,k):
    if k:
        nodes = [linear(0,[[1]*n])]
        ops = []
        r = 0
        for shift in range(n.bit_length()-1):
            ops += [["rotate",r,2**shift],["add",r,r+1]]
            r += 2
        for _ in range(k):
            nodes.append(square(len(nodes)))
            ops.append(["square",len(ops)])
    else:
        # (a+b)^2+(a-b)^2 = 2(a^2+b^2), even with ordered products.
        nodes = [linear(0,[[1,1],[1,-1]]),square(1),linear(2,[[1,1]])]
        ops = [["square",0],["rotate",1,1],["add",1,2],["add",3,3]]
    return spec(n,1,nodes,list(range(n)),[0]*n), dict(
        version=1,width=n,ops=ops,outputs=[len(ops)])


def tensor_case(name,m,TensorTerm,np):
    # Frozen developer programs for the external compiler. The trusted matrix
    # is defined by logical coordinates, separate from the tensor expression.
    x = np.arange(8*m,dtype=float).reshape(m,4,2)%3-1
    t = TensorTerm.Tensor("x",list(x.shape),True)
    h = t.sum(1)
    rows = [[int(j//4==i) for j in range(4*m)] for i in range(m)]
    if name=="tower":
        z = h*h
        term = z*z+z
        nodes = [linear(0,rows),square(1),square(2),add(3,2)]
    elif name=="bypass":
        z = h+h*h
        term = z*z+h
        nodes = [linear(0,rows),square(1),add(1,2),square(3),add(4,1)]
    elif name=="moments":
        term = h*h+(t*t).sum(1)
        nodes = [linear(0,rows),square(1),square(0),linear(3,rows),add(2,4)]
    elif name=="energy":
        q = (t*t).sum(1)
        term = q*q+h*h
        nodes = [square(0),linear(1,rows),square(2),linear(0,rows),square(4),add(3,5)]
    else:
        raise ValueError(name)
    return term,{"x":x},8*m,False,4*m,2,nodes


def upstream(name,TensorTerm,np):
    # Re-express the exact fixture calls without importing torch or pytest.
    if name=="cumsum":
        x = np.arange(1,9,dtype=float).reshape(2,4)
        t = TensorTerm.Tensor("x",[2,4],True).cumsum(axis=1)
        w = [[int(j//4==i//4 and j<=i) for j in range(8)] for i in range(8)]
        return t,{"x":x},128,False,8,1,[linear(0,w)]
    if name=="tile":
        x = np.arange(16,dtype=float).reshape(2,1,8)
        t = TensorTerm.Tensor("x",[2,1,8],True).tile([1,4,1])
        w = [[int(j==8*(i//32)+i%8) for j in range(16)] for i in range(64)]
        return t,{"x":x},256,False,16,1,[linear(0,w)]
    if name=="concat":
        x = np.arange(32,dtype=float).reshape(2,2,8)
        t = TensorTerm.concat([TensorTerm.Tensor(k,[2,2,8],True) for k in ("x0","x1")],axis=1)
        return t,dict(x0=x,x1=x+1000),128,False,0,1,[]
    if name=="matvec":
        x = np.arange(16).reshape(4,4)
        b = np.arange(4)
        t = TensorTerm.Tensor("a",[4,4],True) @ TensorTerm.Tensor("b",[4],False)
        w = [[j%4 if j//4==i else 0 for j in range(16)] for i in range(4)]
        return t,dict(a=x,b=b),16,True,16,1,[linear(0,w)]
    raise ValueError(name)
