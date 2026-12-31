# Phase 33 之后的三项选题复核

[下一轮研究路线](roadmap-34-38.md) · 基准提交 [f56c90c](https://github.com/UltiMadow/SlotOpt/commit/f56c90ca39ddeb1fe712ecefde18df00e9f928c1)

三项复核都用开发数据和手算例子。目的在于确定强对照与排除重复工作。没有开启下一轮留出集，没有重新计时，也没有改变执行器的准入规则。在 SlotOpt 根目录启用已有 Linux 环境 `source .venv/bin/activate`。每段 Python 均可独立运行。

## 1. 带见证能验，去掉见证能否恢复

从 [Phase 26 档案](../results/phase26/rotom.json)和[原有适配器](../benchmarks/phase26/cases.py)复原原始三元组。先复验已有见证，再仅将可信源规格和实际程序送入 [Phase 33 恢复器](../slotopt/shared/__init__.py)。适配器曾读取前端记录，所以这里只能测已有源规格给定时恢复器的兼容性。

| 组别 | 登记 | 没有完整案例 | 专用仿射接口 | 标准三元组 | 已有提示可验 | 无提示可恢复 |
|---|---:|---:|---:|---:|---:|---:|
| 布局转换 | 39 | 2 | 0 | 37 | 37 | 37 |
| 上游案例 | 22 | 8 | 3 | 11 | 11 | 0 |
| 张量模板 | 84 | 8 | 0 | 76 | 76 | 0 |

“已有提示可验”和“无提示可恢复”均以标准三元组为分母。3 个专用仿射样本另行通过原有检查。87 次自动恢复均在解析源规格时返回 `Unknown("only identity transfers")`。这些样本中，62 个没有平方和明文权重乘法，24 个带平方，剩余 1 个是 `unary-sum-then-matmul`。24 个程序都恰有一条平方指令，其中 12 个还把平方前后的寄存器直接相加。这个观察只提供候选锚点，仍需核对左右输入和输出契约。

```python
from collections import Counter
import json
from benchmarks.phase26.cases import inventory
from benchmarks.phase26.diagnose import check
from slotopt.contextual import digest
from slotopt.shared import recover, Unknown, NoWitness
from benchmarks.polynomials import difference

counts = Counter()
shapes = Counter()
anchors = Counter()
for group, name, case, why in inventory(json.load(open('results/phase26/rotom.json'))):
    if not case:
        counts[group, 'no case'] += 1
        continue
    assert check(case).status == 'ACCEPT'
    if len(case) == 2:
        counts[group, 'affine'] += 1
        continue
    src, t, _ = case
    assert difference(src,t) is None
    profile = tuple(node['op'] for node in src['nodes'])
    weighted = any(op[0]=='mul' for op in t['ops'])
    shapes[group,len(profile)>1,'square' in profile,weighted] += 1
    ops = t['ops']
    sq = [i for i,op in enumerate(ops,1) if op[0]=='square']
    if sq:
        q, = sq
        r = ops[q-1][1]
        joins = [op for op in ops if op[0]=='add' and set(op[1:])=={r,q}]
        anchors[profile,len(sq),len(joins)] += 1
    try:
        recover(src,t,expected_source=digest(src))
        counts[group, 'recovered'] += 1
    except (Unknown, NoWitness) as e:
        counts[group, type(e).__name__, str(e)] += 1
for table in (counts, shapes, anchors):
    for k,v in sorted(table.items()):
        print(k,v)
```

## 2. 合并源端线性层能解决多少案例

对第一项中 62 个无平方、无显式权重乘法的单输出程序，用整数矩阵逐层组合源图的线性映射和分支加法。全部合成矩阵都是二值矩阵。没有读取任何中间切点、布局或标签。用两项独立义务检查完整等价链。

1. 原始源图和合并源图的公开输出多项式完全相同。
2. 合并源图和原始目标通过现有 v3 单块 `sum` 规则，公开槽和公开零都保留。

**62/62 通过**，其中上游 10 个、模板 52 个。22 个原来只有一个逻辑节点，40 个有多个逻辑节点，其中仅 2 个来自上游。不能将 62 次成功都算作跨层融合案例。源端合并不能给出原内部布局。当前 `VerifiedPlan` 对合并后的源验收也不能自动授予相对于原源规格的执行权限，研究原型还需要把上述两项义务和两份源绑定在一起。

```python
import json
from collections import Counter
from benchmarks.phase26.cases import inventory
from benchmarks.polynomials import source_maps
from slotopt.validation import validate

counts = Counter()
for group, name, case, _ in inventory(json.load(open('results/phase26/rotom.json'))):
    if not case or len(case)!=3 or group=='conversion':
        continue
    src,t,_ = case
    if any(n['op']=='square' for n in src['nodes']) or any(op[0]=='mul' for op in t['ops']):
        continue
    n = src['features']
    assert len(src['outputs']) == len(t['outputs']) == 1
    mats = [[[int(i==j) for j in range(n)] for i in range(n)]]
    for node in src['nodes']:
        args = [mats[i] for i in node['args']]
        if node['op']=='linear':
            m, = args
            mat = [[sum(a*b for a,b in zip(row,col,strict=True)) for col in zip(*m,strict=True)]
                   for row in node['weights']]
        else:
            assert node['op']=='add'
            mat = [[a+b for a,b in zip(x,y,strict=True)] for x,y in zip(*args,strict=True)]
        mats.append(mat)
    out, = src['outputs']
    matrix = mats[out['node']]
    assert all(v in (0,1) for row in matrix for v in row)
    flat = dict(src,nodes=[dict(op='linear',args=[0],weights=matrix)],
                outputs=[dict(out,node=1)])
    assert source_maps(src) == source_maps(flat)
    w = dict(version=3,blocks=[dict(end=t['outputs'][0],slots=out['slots'],tags=[],rule='sum')])
    verdict = validate(flat,t,w)
    counts[group,len(src['nodes'])>1,verdict.status] += 1
    if verdict.status!='ACCEPT':
        print(name,verdict.detail)
assert sum(counts.values())==62 and all(k[2]=='ACCEPT' for k in counts)
print(counts)
```

## 3. 哪种共享程序会难倒这个对照

令输入为 $(a,b)$，中间值 $z=(a+b,a-b)$。有序输出分别是 $y=(4z_0,6z_1)$ 和 $u=(10z_0,14z_1)$。所有标签采用当前 v2 见证格式，以 1 为起点，按行编号。对原始源和直接复合后的源，都用独立输出多项式验证目标。

| 物理实现 | 能完整表示 z 的寄存器 | 提交给现有 v2 检查器的义务 | 结果 |
|---|---|---|---|
| 先算 z，再分别加权 | r4 | 原源规格的三块见证 | 通过 |
| 两个分支直接从输入计算，共享旋转 | 无 | 合并源图的两块见证 | 通过 |
| 先算 2z，再把两个分支的权重减半 | 无 | 合并源图的两块见证 | 标签系数检查拒绝 |

在第三种实现里第一个物理乘数是 2，所提交的合并矩阵对应系数是 4。该拒绝只说明这份证据无效。给源图额外引入一个缩放节点或重新分解中间线性映射，也可能解决这个例子，应列为简单对照。样例中的三种程序都有非恒等线性节点，均超出 Phase 33 自动恢复的语法范围。

将第二个输出分支最后一个乘数从 7 改为 6，第二个公开向量的槽 1 对 a 的系数从 14 变成 12。输入 $(1,0)$ 即为反例。该例由我们构造，不能用来估计外部编译器中这种变换的频率。

```python
from copy import deepcopy
from benchmarks.polynomials import difference, target_maps
from slotopt.validation import validate
from slotopt.shared import recover, Unknown
from slotopt.contextual import digest

def lin(p, a, b, c, d):
    return dict(op="linear", args=[p], weights=[[a,b],[c,d]])
def model(nodes, ends):
    return dict(version=1, features=2, batch=1, input=[0,1], nodes=nodes,
                outputs=[dict(node=i, slots=[0,1]) for i in ends])
def tape(ops, ends):
    return dict(version=1,width=2,ops=ops,outputs=ends)
def pair(d, e):
    return [["mul",0,[d,-e]],["mul",1,[d,e]]]
def proof(*blocks):
    return dict(version=2, blocks=[dict(end=i, slots=[0,1], tags=t) for i,t in blocks])
src = model([lin(0,1,1,1,-1), lin(1,4,0,0,6), lin(1,10,0,0,14)], [2,3])
flat = model([lin(0,4,4,6,-6), lin(0,10,10,14,-14)], [1,2])
rot = [["rotate",0,1]]
def shared(k):
    return tape(rot+pair(k,k)+[["add",2,3],["mul",4,[4//k,6//k]],
                              ["mul",4,[10//k,14//k]]], [5,6])
direct = tape(rot+pair(4,6)+[["add",2,3]]+pair(10,14)+[["add",5,6]], [4,7])
tags = [[1,4],[2,3]]
original = proof((4,tags),(5,[[1,4]]),(6,[[1,4]]))
for name,t,cert in [("explicit",shared(1),original),
                    ("direct",direct,proof((4,tags),(7,tags))),
                    ("scaled",shared(2),proof((5,tags+[[1,4]]),(6,tags+[[1,4]])))]:
    assert difference(src,t) is None and difference(flat,t) is None
    regs = target_maps(src,dict(t,outputs=list(range(len(t["ops"])+1))))
    want = [{(0,):1,(1,):1},{(0,):1,(1,):-1}]
    hits=[i for i,r in enumerate(regs) if all(p in r for p in want)]
    verdict = validate(src if name=="explicit" else flat,t,cert)
    assert hits == ([4] if name=="explicit" else [])
    assert verdict.status == ("REJECT" if name=="scaled" else "ACCEPT")
    print(name,"z registers:",hits,"v2:",verdict)
    try:
        recover(src,t,expected_source=digest(src))
    except Unknown as e:
        print("Phase 33:",e)
bad = deepcopy(shared(2))
bad["ops"][-1][2][1] = 6
assert difference(src,bad)==(1,1,(0,),14,12)
print("changed u:",difference(src,bad))
```
