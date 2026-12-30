# 第二轮调研的复核记录

[研究问题](research-round2.md) · [阶段计划](roadmap-23-28.md) · [Phase 22 已发布数据](../results/phase22/selection.json)

基线为 [7c880df](https://github.com/UltiMadow/SlotOpt/commit/7c880dfb3dfddf07c34ee92d2abc866e12694b20)。以下是选题用的固定实例，全部属于开发集。未重新计时，未修改历史结果。使用 [Phase 22 环境](phase22-reproduction.md)，在仓库根目录激活虚拟环境后分别运行各段 Python。最后一段需要已固定的本地权重，其他段不依赖模型文件或 OpenFHE 密钥。

## 1. 能否只改见证就满足清零要求？

重新生成的三元组必须逐字节匹配历史摘要。替换两个私有边界的声明后，再次通过检查与绑定。输出为案例、每个边界替换的槽数、状态和两次检查的工作量单位。工作量单位与时间没有固定换算关系。

```python
import json
from pathlib import Path
from copy import deepcopy
from benchmarks.phase22.design import candidates
from slotopt.bridge import VerifiedPlan

data = json.loads(Path("results/phase22/selection.json").read_text())["cases"]
for name in ("copies8", "copies128", "union8"):
    case = next(c for p,c,*_ in candidates(name) if p == "demand")
    orig = VerifiedPlan.from_case(case)
    row = data[name]["demand"]
    assert orig.ids == tuple(row[k] for k in ("source","program","witness"))
    src, program, w = deepcopy(case)
    free = []
    for block in w["blocks"][:2]:
        free.append(block["slots"].count("any"))
        block["slots"] = ["zero" if x == "any" else x for x in block["slots"]]
    alt = VerifiedPlan.from_case((src, program, w))
    assert orig.ids[:2] == alt.ids[:2]
    print(name, free, "ACCEPT", orig.work, alt.work)
```

```text
copies8 [32, 32] ACCEPT 2413 2541
copies128 [2048, 2048] ACCEPT 1861729 1894497
union8 [0, 0] ACCEPT 4955 4955
```

## 2. 只改见证失败时，能否用相同指令数清零？

八维生产者保留六个偏移。权重已做 BSGS 巨步反向对齐，故明文位置 p 服务于结果位置 p − giant。清零要同时更新标签，标签 0 表示结构零。这里硬编码的偏移只适用于本例。

```python
from copy import deepcopy
import numpy as np
from slotopt.copies import export_copies
from slotopt.validation import validate
from slotopt.bridge import VerifiedPlan
from benchmarks.polynomials import difference

k = (np.arange(8)[None, :] - np.arange(8)[:, None]) % 8
W = np.isin(k, [0, 2, 3]).astype(int)
U = (k // 2 % 2 == 0).astype(int)
src, prog, cert = export_copies(W, [U], 1, 2, "shift4", relax=True)
zero = deepcopy(cert)
for block in zero["blocks"][:2]:
    block["slots"] = ["zero" if s == "any" else s for s in block["slots"]]
print('original',validate(src,prog,cert), 'relabel',validate(src,prog,zero))
folded = deepcopy(prog)
first = zero["blocks"][0]
ops = [op for op in folded["ops"][:first["end"]] if op[0] == "mul"]
for d, op, tags in zip([0, 2, 3, 4, 6, 7], ops, first["tags"], strict=True):
    giant = d - d % 2
    for p in range(32):
        if first["slots"][(p - giant) % 32] == "zero":
            op[2][p] = tags[p] = 0
for target, proof in [(prog, cert), (folded, zero)]:
    print(validate(src,target,proof))
    plan = VerifiedPlan.from_case((src,target,proof))
    print(plan.graph.counts(), difference(src, target))
```

直接重标在节点 1 的槽 8 被拒绝，寄存器 r3 从输入槽 10 引入非零路径。原程序与改写程序都通过检查及精确多项式对照。二者各有 8 次明密文乘法、7 次旋转、8 次加法、1 次平方，深度 3，6 个旋转偏移，显式掩码数为 0。

## 3. 稀疏模式改变时，乘法和旋转是否一起减少？

列中每对数字依次为明密文乘法数和旋转数。固定批量 1、baby width 2，各项均通过验证器与独立精确对照。

| 消费者的非零循环偏移 | periodic | shift2 | shift4 | 按需 shift4 |
|---|---:|---:|---:|---:|
| 0–3 和 8–11 | 11 / 6 | 10 / 7 | 16 / 12 | 10 / 8 |
| 0–11 | 15 / 8 | 14 / 9 | 16 / 12 | 13 / 10 |
| 0–15 | 19 / 10 | 14 / 9 | 16 / 12 | 16 / 12 |

```python
import numpy as np
from benchmarks.polynomials import difference
from slotopt.bridge import VerifiedPlan
from slotopt.copies import export_copies

n = 16
k = (np.arange(n)[None, :] - np.arange(n)[:, None]) % n
W = (k < 3).astype(int)
for name, support in [("even", k//4 % 2 == 0), ("three", k < 12), ("dense", k < 16)]:
    for layout, relax in [("periodic", False), ("shift2", False),
                          ("shift4", False), ("shift4", True)]:
        case = export_copies(W, [support.astype(int)], 1, 2, layout, relax=relax)
        assert difference(*case[:2]) is None
        c = VerifiedPlan.from_case(case).graph.counts()
        print(name, layout, relax, c.products, c.rotations)
```

## 4. 分组求和的正确例与错误例

四个输入周期复制到 16 个槽。两个逻辑特征经过平方后加权求和，所有返回槽都应等于同一标量。第二个消费者要求两个平方的普通和。变量编号从 0 开始。

```python
from copy import deepcopy
from benchmarks.polynomials import difference
from slotopt.dag import source_for
from slotopt.validation import validate

src = source_for(4, 1, [([[1,1,0,0],[0,0,1,1]], 0),
                       ("square", 1), ([[0.5,0.25]], 2)], [3])
src["outputs"][0]["slots"] = [0]*16
prog = dict(version=1, width=16, outputs=[8], ops=[
    ["rotate",0,1], ["add",0,1], ["square",2],
    ["mul",3,[0.5,0,0.25,0]*4], ["rotate",4,2],
    ["add",4,5], ["rotate",6,1], ["add",6,7]])
slots = [0,"any",1,"any"]*4
proof = dict(version=2, blocks=[
    dict(end=2, slots=slots, tags=[]),
    dict(end=3, slots=slots, tags=[]),
    dict(end=8, slots=[0]*16, tags=[[1,0,2,0]*4])])
strict = deepcopy(prog)
strict["ops"][2:] = [
    ["mask",2,[1,0,1,0]*4], ["square",3],
    ["mul",4,[0.5,0,0.25,0]*4], ["rotate",5,2],
    ["add",5,6], ["rotate",7,1], ["add",7,8]]
strict["outputs"] = [9]
assert difference(src, strict) is None
bad = deepcopy(prog)
bad["ops"][0][-1] = 3
print(difference(src,prog), difference(src,bad),validate(src,prog,proof))
two = deepcopy(src)
two["nodes"].append(dict(op="linear", args=[2], weights=[[1,1]]))
two["outputs"].append(dict(node=4, slots=[0]*16))
for t, sq in [(prog,3), (strict,4)]:
    both = deepcopy(t)
    e = len(both["ops"])
    both["ops"] += [["rotate",sq,2],["add",sq,e+1],
                     ["rotate",e+2,1],["add",e+2,e+3]]
    both["outputs"].append(e+4)
    print("two outputs", difference(two, both))
```

- 第一个输出的宽松程序与显式掩码程序均通过[独立多项式对照](../benchmarks/polynomials.py)。把第一次左旋 1 改为左旋 3 会使槽 0 的 x₀x₁ 系数从 1 变成 0。
- 现有 v2 检查器对正确的宽松程序返回 `REJECT`，理由为 `node 1: slot 0, r2, input slot 0: expected label 1, got None`。缺口位于无显式权重乘法的求和路径。这个结果不能用于授权后端执行。
- 加入第二个消费者后，宽松程序的第二个输出槽 0 中 x₀² 系数应为 1，实际为 2。显式掩码版本两个输出都正确。取 x=(1,0,0,0) 即可手算复现。

## 5. 固定模型中有多少精确零权重？

```python
import numpy as np
from safetensors import safe_open
from benchmarks.phase22.design import CONFIG, digest

path = "artifacts/bert/model.safetensors"
assert digest(path) == CONFIG["model"]
count = zeros = 0
with safe_open(path, framework="np") as f:
    for key in f.keys():
        if key.startswith("bert.encoder.layer.") and key.endswith(".weight"):
            a = f.get_tensor(key)
            if a.ndim == 2:
                count += 1
                zeros += int((a == 0).sum())
print(count, zeros)
```

输出为 `12 0`。这是两个编码器层的二维权重矩阵，未统计词嵌入和偏置。它们没有精确零，不能据此排除由填充、投影或布局产生的结构零。
