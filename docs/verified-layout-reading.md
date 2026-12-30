# SlotOpt 文献地图与代码复用清单

[研究路线](verified-layout-roadmap.md) · [两层可行性检查](packed-ffn-study.md)

本次检索围绕同态张量编译器、布局转换、翻译验证、未知槽位以及 CKKS 数值管理。优先使用论文、作者文档与代码。这里的差异是需要用实验确认的研究假设，不能据此声称首创。预印本、学生项目与学位论文单独标明。

## 一、最优先读的五篇

| 顺序 | 论文与入口 | 重点 | 读后要能回答的问题 |
|---|---|---|---|
| 1 | [Rotom，USENIX Security 2026](https://www.usenix.org/system/files/usenixsecurity26-chen-edward.pdf) · [CMU 讲解](https://www.cs.cmu.edu/~csd-phd-blog/2026/autovectorization-for-he/) | Algorithm 1、§§4–7。按拓扑顺序沿用前驱输出布局，生成并对齐候选核，以代价和启发式剪枝，使用 ApplyRoll | 一条具体 Rotate、Mask、Add 序列怎样证明实现了选中的高层布局？搜索时的对齐检查和降低后的独立核验分别覆盖什么？ |
| 2 | [HElayers，PoPETs 2023，§§4.4–4.5](https://petsymposium.org/popets/2023/popets-2023-0020.pdf#page=5) · [IBM Tile Tensors 文档](https://ibm.github.io/helayers/user/tile_tensors.html) | 已使用维度级未知标记，跟踪复制和未用位置。有的未知值后续会自然消失，可以延后清理 | 独立地从最终指令向后推导每个物理槽的需求，能否比维度级摘要更精确？何时两者会作出相同选择？ |
| 3 | [End-to-End Translation Validation for the Halide Language](https://storage.googleapis.com/gweb-research2023-media/pubtools/6569.pdf) · [Google Research 条目](https://research.google/pubs/translation-validation-of-tensor-programming-languages/) | 在 Halide 中由编译器提供对应关系，检查器独立确认低层赋值对源规格的精化 | 怎样把逻辑张量索引对应到密文寄存器和槽位？如果优化器提交的注释有错，检查器为什么仍能拒绝？ |
| 4 | [Porcupine，PLDI 2021](https://arxiv.org/pdf/2101.07841) | Quill、草图、求解器和合成。已有针对向量化 HE 的规格驱动合成与验证，文中的 Quill 面向 BFV | 如何把小规模求解器用作验证器自身的交叉检查？如何避免对 4096 个槽展开整张非线性图？ |
| 5 | [Fhelipe，PLDI 2024](https://people.csail.mit.edu/devadas/pubs/pldi24_fhelipe.pdf) | 图 3、图 9、图 10。布局衔接、回溯、转换前移及独立的 bootstrap 放置问题 | 哪些转换能上移到客户端，固定密文输入时哪些必须在线付费？布局转换前移和旋转分解复用是两种不同的 hoisting |

建议先读 CMU 博客与 IBM 文档，再看这五篇的指定章节。给每篇做一页笔记，包含源语义、物理布局、合法性条件、何时检查、检查失败行为和未覆盖的算子。

## 二、相关工作如何约束创新主张

| 文献 | 已有工作 | 对 SlotOpt 的影响 |
|---|---|---|
| [GAZELLE，USENIX Security 2018，图 6](https://www.usenix.org/system/files/conference/usenixsecurity18/sec18-juvekar.pdf#page=11) | 矩形扩展对角线与分块归约 | 把混合矩形核作为强基线。两层探针中的降维公式有直接前身 |
| [Viaduct-HE](https://arxiv.org/abs/2311.06142) | 枚举数组程序向量化调度，再用 equality saturation 优化电路 | 将合法性、搜索与代数优化解耦。任何改变最终图的重写都要纳入验证范围 |
| [HEIR 布局设计](https://heir.dev/docs/design/layout/) | 布局为槽位到张量索引的部分函数，可表达为 Presburger 关系。该设计要求未映射槽为零，提供算子核与布局测试工具 | 先实现固定形状数组映射。把未映射槽为零作为明确的对照语义，区分它与允许任意值的内部接口 |
| [Tensor Seeks Layout，预印本](https://arxiv.org/abs/2608.21555) | 一般 ML 编译器的全图布局选择，考虑每个张量所需的不同转换，在特定图类上做精确求解，并给出 MaxSAT 编码 | 共享转换的计费已有依据。研究重点放在密文槽位合法性、同源旋转以及层级状态 |
| [TensorRight](https://github.com/ADAPT-uiuc/TensorRight) · [MLIR-TV](https://github.com/aqjune/mlir-tv) · [Alive2](https://web.ist.utl.pt/nuno.lopes/pubs/alive2-pldi21.pdf) | 参数化张量重写验证与给定程序对的翻译验证是不同任务。后两者面向 MLIR、LLVM | 首版只承诺给定形状、给定编译结果的验证。不能把样本覆盖宣传成任意维度定理 |
| [ILA，CCS 2025](https://arxiv.org/abs/2509.11559) | 用类型系统跟踪噪声等量化条件并证明功能正确性，论文实例为 BGV、BFV 和 TFHE | 借鉴“显式前提、状态转移、正确性定理”的组织。不能将其结论直接套用到近似 CKKS |
| [ELASM，USENIX Security 2023](https://www3.cs.stonybrook.edu/~dongyoon/papers/SEC-23-ELASM.pdf) · [Orbit，USENIX Security 2026](https://www.usenix.org/conference/usenixsecurity26/presentation/zhou) | 前者研究 CKKS 误差与延迟的权衡，后者联合求解 rescale 与 bootstrap 放置 | 先用无 bootstrap 的固定深度模型。把层级、缩放状态纳入可行性，不把估算误差当成认证上界 |
| [ZonoPoly，SAIV 2025](https://aiverification.org/2025/talks/paper9/) | 对激活多项式替换导致的网络输出偏差给出界 | 与槽位等价、CKKS 近似误差分开评价。后续要切回 GELU 时再用 |
| [KeyMemRT，预印本](https://arxiv.org/abs/2601.18445) | 通过数据流分析管理旋转密钥的生存期 | 区分密钥集合的序列化大小与运行时峰值。不能声称首次感知密钥开销 |
| [Lean4FHE，学生研究项目](https://pps-lab.com/student-blogs/lean4fhe/) | 以 Lean 4 对布尔 NAND 电路到 GSW 的编译给出证明 | 若要进一步缩小可信计算基，可先证明槽位依赖引理，再做组合引理。方案和语义均不同 |
| [Yazi 与 Benmachiche，2026 年学位论文，§6.7](https://www.researchgate.net/publication/408634832_Large_Language_Models_for_Automatic_Code_Optimization_in_Fully_Homomorphic_Encryption_Compilers) | 讨论 FHE 重写验证，使用测试、符号多项式与 SMT，区分完整输出与投影比较 | 不能以“FHE 上使用 SMT、给出反例、只比较部分输出”为首创。应直接评测分段凭据和跨消费者依赖联合检查的增量价值 |

另外，OpenFHE 的[输出槽位安全说明](https://openfhe-development.readthedocs.io/en/latest/sphinx_rsts/intro/security.html)提醒开发者注意 EvalSum 等操作的非结果槽。内部不观察某个槽位，并不意味着可把它交给最终解密方。方案要求所有返回槽位具有被授权的物理含义。仅靠理想零值等价无法证明近似 CKKS 输出的完整隐私性质。

## 三、哪些代码能直接使用

以下许可来自仓库标示。复用源码时应核对相应版本的许可文件、依赖及署名要求。当前 SlotOpt 根目录没有项目级 LICENSE。准备对外发布可复用代码前，先确定自己的许可，不默认把外部源码并入仓库。

### A. 已在本地运行或可以直接采用的接口

- **现有 SlotOpt + [OpenFHE-Python](https://github.com/openfheorg/openfhe-python)（BSD-2-Clause）。** 沿用锁定版本 1.6.2.0.24.4。官方 [simple-real-numbers.py](https://github.com/openfheorg/openfhe-python/blob/main/examples/pke/simple-real-numbers.py) 给出 EvalMultKeyGen 和密文乘法。当前两层探针实际用这两个接口，复用 Client.prepare 与快旋转。正式接入要补 Square 的 IR、深度检查、执行和验证规则。
- **[Z3Py](https://github.com/Z3Prover/z3)（MIT）。** 通过 z3-solver 包使用 Solver、Int、Real、If 和 model。适合检查小规格下的越界、错误置换或两个索引表达式不等的可满足性。举例，约束合法的 $i,k,t$，询问是否存在跨块读取得到不同列号。SAT 需要回放，UNSAT 只证明当前编码，UNKNOWN 不能接受。第一版不把整个真实 FFN 编成非线性实数问题。
- **[OR-Tools CP-SAT](https://developers.google.com/optimization/cp/cp_solver)（[Apache-2.0](https://github.com/google/or-tools)）。** 可用 Python 的 CpModel、布尔变量与 CpSolver 做分支图选择。以微秒等整数单位表示成本，明确量化误差。只有 OPTIMAL 能报告该模型内的最优性，FEASIBLE 只意味着找到了可行解。链式图先用 Python DP。

后两项是建议的可选依赖，本次没有安装。对照首次需求分析和小图枚举的结果后再决定是否值得引入。

### B. 优先通过适配器复用 Rotom

核对的 [Rotom 版本](https://github.com/cmu-cryptosystems/Rotom/tree/e5823caf010690de425d0729f2f9b4bc4ac4af23) 与[论文归档](https://zenodo.org/records/17957734)应分开记录。源码使用 [BSD-3-Clause](https://github.com/cmu-cryptosystems/Rotom/blob/e5823caf010690de425d0729f2f9b4bc4ac4af23/LICENSE)。最有价值的是独立程序来源和对照执行器。

| 代码入口 | 可用方式 | 需要自己补什么 |
|---|---|---|
| [ir/layout.py](https://github.com/cmu-cryptosystems/Rotom/blob/e5823caf010690de425d0729f2f9b4bc4ac4af23/ir/layout.py) · [ir/roll.py](https://github.com/cmu-cryptosystems/Rotom/blob/e5823caf010690de425d0729f2f9b4bc4ac4af23/ir/roll.py) | 查看 Layout、from_string 和 Roll 表达，生成小型对照布局 | 独立枚举物理到逻辑映射。检查器不可复用同一段索引函数生成期望值 |
| [assignment/assignment.py](https://github.com/cmu-cryptosystems/Rotom/blob/e5823caf010690de425d0729f2f9b4bc4ac4af23/assignment/assignment.py) · [lower/lower.py](https://github.com/cmu-cryptosystems/Rotom/blob/e5823caf010690de425d0729f2f9b4bc4ac4af23/lower/lower.py) | 在其独立环境中使用 LayoutAssignment 和 Lower 得到候选电路 | 将张量规格、入口打包、实际指令和出口映射一并导出 |
| [ir/he.py](https://github.com/cmu-cryptosystems/Rotom/blob/e5823caf010690de425d0729f2f9b4bc4ac4af23/ir/he.py) · [backends/toy.py](https://github.com/cmu-cryptosystems/Rotom/blob/e5823caf010690de425d0729f2f9b4bc4ac4af23/backends/toy.py) | 在 HETerm、HEOp 层取样，Toy 做差分测试。该版本普通左旋对应 NumPy 负向 roll | 首批仅支持一密文、明文常量、旋转、掩码、加法。保留 PACK 的预旋转和常量来源，遇到未知操作应显式报告 |
| [circuit_serializer.py](https://github.com/cmu-cryptosystems/Rotom/blob/e5823caf010690de425d0729f2f9b4bc4ac4af23/lower/circuit_serializer.py) · [circuit_loader.py](https://github.com/cmu-cryptosystems/Rotom/blob/e5823caf010690de425d0729f2f9b4bc4ac4af23/lower/circuit_loader.py) | 提供文本指令、JSON 清单和解析入口 | 先检查往返是否保留所有常量、预旋转、掩码、输入和输出语义。缺字段时直接在内存 IR 导出侧补齐，不能假设现有清单就是证书 |
| [mlp_mnist_square.py](https://github.com/cmu-cryptosystems/Rotom/blob/e5823caf010690de425d0729f2f9b4bc4ac4af23/benchmarks/rotom_benchmarks/mlp_mnist_square.py) | 复用两层 MLP 的张量形状作外部测试 | 文件名中的 square 指矩阵形状。激活实际为 ReLU PolyCall，不能直接与平方激活的运行时间或输出比较 |

**环境冲突。** 此版 [requirements.txt](https://github.com/cmu-cryptosystems/Rotom/blob/e5823caf010690de425d0729f2f9b4bc4ac4af23/requirements.txt) 固定 OpenFHE 1.4.0.1.24.4，SlotOpt 使用 1.6.2.0.24.4。两套虚拟环境分开。第一步只导出最小目标图与公共测试输入，通过 Toy 和 SlotOpt 明文执行器对照。第二步在统一后端、参数及计时边界下再做速度对比。未完成导入前，不声称支持 Rotom 或发现其错误。

### C. 作为外部基线或后续接口

- **[Google HEIR](https://github.com/google/heir)（Apache-2.0）。** 该版本的 [Evaluate.h](https://github.com/google/heir/blob/de9e6dc0ae469af22103cc5a7f735863fd51ffa6/lib/Utils/Layout/Evaluate.h) 提供 evaluateLayout，输入 Presburger 关系及取值函数，输出按密文和槽位排列的容器。另见 [ArithmeticDag.h](https://github.com/google/heir/blob/de9e6dc0ae469af22103cc5a7f735863fd51ffa6/lib/Kernel/ArithmeticDag.h)、[KernelImplementation.h](https://github.com/google/heir/blob/de9e6dc0ae469af22103cc5a7f735863fd51ffa6/lib/Kernel/KernelImplementation.h)、[MatvecZeroDiagonalsFuzzTest.cpp](https://github.com/google/heir/blob/de9e6dc0ae469af22103cc5a7f735863fd51ffa6/lib/Kernel/MatvecZeroDiagonalsFuzzTest.cpp)。可作为独立的布局求值和变异用例来源。涉及 C++、MLIR 等依赖，先用小型导出器，不建议第一周移植。Rotom 已有 [HEIR 导出后端](https://github.com/cmu-cryptosystems/Rotom/blob/e5823caf010690de425d0729f2f9b4bc4ac4af23/backends/heir/README.md)，以后可减少重复工作。
- **[Fhelipe](https://github.com/fhelipe-compiler/fhelipe)（GPL-3.0）。** 用其论文案例和官方独立环境做对照，记录布局衔接与是否允许客户端预打包。暂不复制源码。
- **[Orbit](https://github.com/cmu-cryptosystems/Orbit)。** 可参考 cost_models、mlirs_input 和 tests 的拆分。仓库说明使用 Gurobi、DaCapo 和 Lattigo。本次查阅的根目录没有看到明确的代码许可文件，先限于阅读论文与设计，不把代码分发到 SlotOpt。
- **[TensorRight](https://github.com/ADAPT-uiuc/TensorRight) 和 [MLIR-TV](https://github.com/aqjune/mlir-tv)（均为 Apache-2.0）。** 前者使用 Haskell 与 Grisette，后者是 MLIR 验证框架。借鉴规格和错误报告，现阶段不预设支持 SlotOpt 或 HEIR 方言。

## 四、值得争取的差异

**首选主张。** 对固定形状的同态张量子语言，给出一种可重放的、由下游需求约束的翻译验证方法。它从实际槽位图推导消费者依赖，与逻辑来源、常量替换和分支接口联合检查。用独立实现接受安全省略的布局恢复，拒绝相同操作数但跨块读取错误的实现。

**最强反驳。** HElayers 已跟踪未知位置，Rotom 已沿图搜索并检查核布局对齐，HEIR 已有布局求值和测试，Porcupine 已使用验证，现有学位论文也尝试投影等价。仅仅把这些功能放在同一个工程中不构成足够的创新。

**证明差异的最低实验。** 先比较严格清零、按维度记录未知值的近似实现、逐槽反向需求三种策略。必须明确第二项是本地近似基线。选全满 4 块、3 块加 1 块空闲、同一维内稀疏未使用位置、分支需求冲突四类例子。加入能通过形状检查、零填充测试和单位输入的错误。至少提供一组外部生成的槽位程序，展示独立检查器不依赖自产模板。报告覆盖率、保守拒绝率、验证成本和节省的实际操作。如果精度或速度未提高，仍可检验诊断质量与可信边界是否带来独立研究价值。

CMU 方向最直接的交流问题是“能否让 Rotom 生成的一个小型张量电路，无需依赖原搜索与降低逻辑，单独检查每个输出槽位实现了哪些张量元素？”第二个问题才是“验证后的兼容性信息，能否扩大它可以安全搜索的转换空间？”
