# 从 PyTorch 计算图到设备内核

[← 使用与调试](02_usage.md) · [设计与依赖](design.md) · [架构图](architecture.html) · [算子边界](operators.md) · [下一篇 · 项目路线图](04_roadmap.md)

一次调用的主要优化目标是减少设备计算时间。先检查结果和副作用，再按完整分区的计算内核累计耗时选择方案。主机提交、编译和报告生成另行观察。

<a id="partitioning"></a>
<a id="planning-facts"></a>
<a id="index-producers"></a>

## 1. 保留原生调用的顺序

[入口](../src/torch_tilelang/backend.py)读取配置。对 PyTorch 捕获的每张 FX 图，[语义分析](../src/torch_tilelang/semantics/analysis.py)先检查调用目标、实参和已知张量规格。[原生算子推导](../src/torch_tilelang/semantics/native.py)仅使用已识别的内置调用和元数据。遇到未知的用户函数时，前后两个区域可以分别在实际执行时获取规格。

原生调用返回多个视图时，分别记录各结果的形状、步幅和偏移。例如 `split` 产生的列切片可能有行间空隙，读取它的乘法需要留给 PyTorch，后续读取紧凑乘积的加法仍可编译。无法直接推导原生输出时，分区器可以借助 FX 捕获的张量规格排除不支持的消费者。实际输入与捕获信息冲突时重新推导相关节点，每个分区在首次运行时仍要核对真实张量。

[索引依赖分析](../src/torch_tilelang/semantics/addresses.py)从行号和偏移反向追溯计算及可能改变它们的写入，让这些计算保留 Torch 精度。例如，`dest += x.sum(-1).long()` 可能通过共享存储改写后续查表的行号。即使查表没有直接使用这条语句的返回值，也要保留 PyTorch 的求和顺序，避免整数边界附近的舍入差异改变行号。[设备复验](../tests/ascend/test_partition_reuse.py)

独立存储上的写入不会阻止无关的计算参与融合。如果分析依赖不同输入之间的存储隔离，每次执行前都会重新检查这些输入对。发现重叠时，当次调用直接运行原图，防止重放写入。遇到可能重绑定存储的操作时，分析会保守地保留之前的写入依赖。[别名与重绑定测试](../tests/unit/test_index_producers.py)

[分区规则](../src/torch_tilelang/semantics/boundaries.py)保留写入、原生执行和读取当前属性的指令顺序。可编译的相邻调用被[抽成纯函数](../src/torch_tilelang/regions.py)，参数和返回值描述跨区域依赖。手工 FX 图从原模块读取当前参数和缓冲区，输出保留原图的列表、字典等容器。没有结果传出分区时也要检查本次输入的分派方式。普通张量可使用零内核计划，自定义分派仍会按顺序执行相应的 PyTorch 调用。[状态与回退测试](../tests/unit/test_fx_state.py)

<a id="input-contract"></a>
<a id="readonly-slice-inputs"></a>
<a id="readonly-matrix-transpose"></a>

## 2. 只为必要的结果分配存储

分区为新规格准备计划时，用真实参数再解析一次。[值图](../src/torch_tilelang/ir.py)描述张量规格、操作、参数及依赖。常量索引、维度、矩阵右侧是否转置等语义信息保存在节点中。用户提供的张量内容由调用方持有。

物理布局与逻辑形状分开。矩阵转置可以向设备传递连续的原始存储，内核自行映射索引。切片按有效指针判断向量对齐。只读输入允许共享存储，新计算的结果独立分配。高维线性投影使用二维运算后恢复形状，保留新分配输出可原位分离的行为。详见[视图](operators.md#views)。

[精度检查](../src/torch_tilelang/guards.py)同时作用于首次编译和复用。要求 FP32 矩阵乘时，如果当前 Cube 配置允许降低精度，分区保留原生计算。需要 autocast 隐式转换且计划不能保证相同舍入顺序时也保留原生调用。

<a id="fusion-candidates"></a>
<a id="zero-kernel-plan"></a>

## 3. 从写回位置逆推融合组

**同一个分区可以启动多个内核。** 编译器先在分区内对计算节点分组，再为每个计算组生成内核。要判断一条算子链能否合并，先看哪些中间结果必须写回，再看设备能否在一次启动中完成这组计算。最终是否采用，还要看整个分区的校验和计时结果。

[调用链](#fusion-stack) · [逆向分组算法](#fusion-algorithm) · [算子分类与纵向融合](#fusion-rules) · [横向融合](#fusion-horizontal) · [子图改写](#fusion-rewrites) · [排查未融合的原因](#fusion-diagnosis)

<a id="fusion-stack"></a>

### 3.1 从 `torch.compile` 追到融合判断

**捕图时**，Dynamo 把 FX 图交给 [`tilelang_backend`](../src/torch_tilelang/backend.py)。`make_backend` 返回的 `compile_graph` 调用 [`regions.split`](../src/torch_tilelang/regions.py)，根据 [`semantics.partition`](../src/torch_tilelang/semantics/boundaries.py) 的结果把连续的纯计算包装为 `Region`，返回可执行的 `run`。

**首次执行某个输入规格时**，`run` 按原顺序执行分区和原生调用。下面是一个有计算内核的分区在缓存未命中时的主要调用链，省略了重复的编译和校验步骤。

```text
run → invoke → Region.__call__ → Region._resolve
└── optimizer.prepare
    ├── semantics.trace                         用实参构建值图
    ├── planning.plan(graph)                    构造逐算子基线
    ├── selection.validate                      对照原始分区校验基线
    └── optimizer._candidates
        ├── optimizer._strategies               枚举分组策略和调度参数
        ├── planning.plan(graph, policy)        为每种策略分组
        │   ├── rewrite                         尝试改写子图
        │   ├── consumers                       统计改写后的消费者
        │   ├── _can_inline                     判断上游节点能否内联
        │   └── _group                          记录组的输入、计算和输出
        ├── KernelPool.lower → device.emit      为计算组生成设备函数
        ├── TorchGraphRunner → KernelPool.link  编译并绑定内核
        ├── selection.validate                  校验候选输出
        └── optimizer._select → selection.decide 比较完整分区的设备耗时
```

**复用时**，`Region._resolve` 检查精度并返回缓存的计划。若选中 TileLang，`Region.__call__` 直接调用 `TorchGraphRunner.execute`。调试分组时若断点没有命中，先确认是否已[复用计划](#partition-plans)，或分区已经交给 PyTorch 执行。

| 去哪里看 | 输入与结果 |
| --- | --- |
| [`semantics.trace`](../src/torch_tilelang/semantics/analysis.py) | 分区的 FX 图和实参 → 带张量规格的值图 |
| [`planning.plan`](../src/torch_tilelang/planning.py) | 值图和 `Policy` → 改写后的图与按执行顺序排列的计算组 |
| [`KernelPool.lower` 和 `TorchGraphRunner`](../src/torch_tilelang/runtime.py) | 计算组和调度参数 → `Program`，再绑定为可执行计划 |
| [`optimizer.prepare`](../src/torch_tilelang/optimizer.py) 和 [`selection.decide`](../src/torch_tilelang/selection.py) | 用原始分区验证各方案，根据配对样本选择计划并记录理由 |

### 3.2 从 FX 节点到一次内核启动

以[双分支示例](../examples/ascend/operators/partial_fusion.py)为例。假设 `x` 和 `y` 是形状相同的二维 FP32 张量。

```python
import torch

def compute(x, y):
    joined = torch.relu(torch.cat((x, y), dim=1))
    s = x + y
    scaled = torch.relu(s) * y
    return joined, scaled
```

[`ir.py`](../src/torch_tilelang/ir.py) 用 `Value` 表示输入和计算结果。每个值有一份 `Spec`，记录形状、类型、转置和对齐信息。`Graph` 从输出沿 `Value.parents` 就能追到输入。

```text
FX 调用与值依赖                      基线分组               融合候选
x, y → cat → relu → joined          [cat] [relu]          [cat] [relu]
x, y → add → relu → mul → scaled    [add] [relu] [mul]    [add, relu, mul]
                     ↑
                     y
```

每对方括号表示一个 `Group`。在第二条分支的融合候选里，`inputs` 是 `x, y`，`nodes` 按拓扑序包含 `add, relu, mul`，`outputs` 只有 `scaled`。内核可以直接用加法和激活的结果计算乘积，省去两次中间结果写回。

`Program` 把值图、计算组和生成的函数关联起来。基线按可达值物化中间结果。未使用的纯计算不会产生启动，视图组只调整张量元数据。若只返回输入或其视图，整份计划可以有零次启动。

<a id="fusion-algorithm"></a>

### 3.3 纵向融合如何决定在哪里停止

计划生成器从返回值逆向遍历。可达性分析、图改写和启动排序共用[显式栈遍历](../src/torch_tilelang/ir.py)，按参数顺序先处理依赖。共享依赖只处理一次，[长链图](../tests/unit/test_fusion.py)的遍历深度不受 Python 递归上限约束。

[`planning.plan`](../src/torch_tilelang/planning.py) 按逆拓扑序选取尚未分组的节点作为写回点 `root`。从这里向上游看，可以先知道谁还需要读取某个中间结果。以下伪代码只展示纵向分组。

```text
users = consumers(graph)
按逆拓扑序遍历尚未分组的 root：
    cluster = {root}
    pending = root 的所有直接输入
    当 pending 非空时：
        取出一个上游节点 node
        若它是图输入、已在 producer 中或已在 cluster 中，跳过
        若 users[node] 中存在组外消费者，跳过
        若 _can_inline(node, cluster, root, policy) 允许：
            将 node 加入 cluster，把它的直接输入加入 pending
    按拓扑序将 cluster 组成一个 Group，写回 root
    在 producer 中记录每个成员所属的 Group
```

关键判断是 **`users[node] <= cluster`**，即消费者集合必须是当前组的子集。只要有一个消费者在组外，就要保留这次写回。`consumers` 给每个分区输出额外加一个消费者 `None`，表示组外调用方也需要该值。

在[交互示例](architecture.html#fusion)中选择「融合候选」，再切换「同时返回中间结果 `s`」，可以观察同一条链的两种结果。

| 逆推步骤 | 只返回 `joined, scaled` | 额外返回 `s` |
| --- | --- | --- |
| 从 `mul` 检查 `relu` | 只有 `mul` 读取，加入组 | 同样加入组 |
| 从 `relu` 检查 `add` | 消费者为 `{relu}`，加入组 | 消费者为 `{relu, None}`，保留加法写回 |
| 加上第一条分支的两个组 | 基线 5 组，候选 3 组 | 基线 5 组，候选 4 组 |

<details>
<summary>在 CPU 上复现这两种分组</summary>

在已安装本仓及依赖的环境中，接着上面的 `compute` 定义运行以下代码。然后把返回语句改为 `return joined, scaled, s`，重新定义函数并再运行一次。这段代码直接调用内部规划器，只检查分组，跳过在线分区、设备编译和计时。

```python
from torch_tilelang import semantics
from torch_tilelang.planning import Policy, plan

inputs = (torch.randn(32, 65), torch.randn(32, 65))
gm = torch.fx.symbolic_trace(compute)
graph = semantics.trace(gm, inputs, matrix_matmul_only=True)
for policy in (Policy(), Policy(inline=True)):
    _, groups = plan(graph, policy)
    print(len(groups), [[v.op for v in group.nodes] for group in groups])
```

</details>

**有多个消费者也可能融合。** 若返回 `relu(s), s * y`，两个分支各自需要 `s`，加法不能只并入其中一支。若只返回 `relu(s) + sigmoid(s)`，两个消费者可以先进入同一组，随后加法也能加入。可对照[多消费者测试](../tests/unit/test_fusion.py)。

每种策略都贪心地扩展当前组。节点一旦分组，后续写回点就不会把它拆出来重新组合。这减少了需要编译和计时的候选数量，也意味着当前[没有穷举重叠分组的组合](04_roadmap.md#fusion-proposals)。

<a id="fusion-rules"></a>

### 3.4 哪些算子可以放进同一个内核

第一条分支中，只有 `relu` 读取 `cat` 的结果，为什么仍然有两次启动？因为依赖检查通过后，[`_can_inline`](../src/torch_tilelang/planning.py) 还要判断**上游算子能否与当前整组计算一起执行**。拼接只能与紧随其后的一次 FP32 转换合并。

本节列出当前规划器的纵向融合规则，用正反例说明边界。查询具体写法时，先按[算子支持表](operators.md#operators)确认这些调用能进入同一分区，再从输出向输入逐个判断。下文的「可合并」表示能形成候选，最终采用还要经过[设备编译](#scheduling)和[验证选优](#selection-timing)。

#### 先把 PyTorch 调用对应到值图算子

[`planning.py`](../src/torch_tilelang/planning.py) 按 `Value.op` 分类。下表列全三个集合，并按来源拆开 `MAP`。例如 [`square(x)`](../src/torch_tilelang/semantics/elementwise.py) 在值图中是 `mul(x, x)`，`-x` 是 `mul(x, -1.0)`。两者在 Softmax 前会得到不同的判断。

| 集合 | 来源 | 内部算子名 |
| --- | --- | --- |
| `MAP` | 在线逐元素计算与类型转换 | `add`、`sub`、`mul`、`div`、`relu`、`sigmoid`、`exp`、`sqrt`、`rsqrt`、`silu`、`gelu`、`cast` |
| `MAP` | [仅离线注册](operators.md#offline-export)的逐元素计算和重复操作 | `abs`、`reciprocal`、`sign`、`maximum`、`minimum`、`clamp`、`relu6`、`hardsigmoid`、`hardswish`、`leaky_relu`、`elu`、`selu`、`repeat` |
| `MAP` | [离线矩阵乘](../src/torch_tilelang/semantics/matrix.py)展开批次维度时生成 | `broadcast` |
| `REDUCE` | 归约与归一化 | `mean`、`sum`、`amax`、`softmax`、`rms_norm` |
| `MATRIX` | 矩阵乘与批量矩阵乘 | `mm`、`bmm` |

在线的 `x + bias` 可以直接在 `add` 中处理广播，无需单独的 `broadcast` 节点。[`fx_to_relax`](../src/torch_tilelang/frontend.py) 虽然能导入更多算子，但它构造的策略没有开启普通纵向内联或逐元素横向融合。

#### 从当前组向上游检查

只有 `policy.inline=True` 且满足[消费者约束](#fusion-algorithm)时才尝试内联。下表中的箭头按数据流方向书写，实际从右向左检查。反例表示整条链不能合为一组，其中一部分仍可能合并。

| 判断对象 | 可合并的条件与正例 | 停止条件与反例 |
| --- | --- | --- |
| [普通逐元素链](../src/torch_tilelang/device/vector.py) | 上游和组内都是 `MAP` 时可继续扩展，如 `sub → mul → sqrt → div`。规划器未设固定链长上限 | `add → view → relu` 不能跨过视图。视图本身无需启动内核 |
| [归约之前](../src/torch_tilelang/device/reduce.py) | 普通 `MAP` 可并入 `sum`、`mean`、`amax` 的输入计算，如 `mul → sum` | 组内已有任意 `REDUCE` 时不能再加入一次归约，如 `sum → mean` |
| 归约之后 | 上游为 `sum`、`mean` 或 `amax`，组输出与归约结果同形，如 `mul → sum → add → rsqrt`。也允许末轴保维归约广播回原输入形状，如 `x.sum(-1, keepdim=True) + x` | 三维输入沿非单例中间轴保维求和再加回原输入，或末轴归约后广播到其他形状，均不满足广播条件 |
| [Softmax](operators.md#reductions) | 组内有 `softmax` 时只接收与组输出 `Spec` 相同、只有一个张量操作数的 `mul`，如 `softmax(x * 0.5, dim=-1)` | `x * y` 即使 `y` 是零维张量也有两个张量操作数。`square(x)` 也有两个。两者都不能并入 Softmax，`softmax → add` 也分开 |
| RMSNorm | 单个 `rms_norm` 节点由[归约生成器](../src/torch_tilelang/device/reduce.py)完成内部计算和可选的权重乘法 | 两端都不接受普通内联，如 `add → rms_norm`、`rms_norm → mul` |
| [拼接](../src/torch_tilelang/device/segments.py) | 上游为 `cat` 时，当前组必须只有一个输出 FP32 的 `cast`，如 FP16 输入的 `cat → cast(float32)` | `cat → relu` 不匹配。若 `cast` 已和后面的 `relu` 成组，`cat` 也不能再加入 |

当组内已有 `mm`、`bmm`、`cat`、`gather`、`bag`、`normalize`、`indexed_dot` 或 `view` 时，规划器停止向上游内联。例如 `relu → mm` 不能把激活并入矩阵乘输入。三个集合之外，只有 `cat` 可以按上表的特殊条件作为上游加入内联组。`bag` 和 `gather` 的其他优化见[横向融合与子图改写](#fusion-horizontal)。

#### 矩阵乘能带哪些写回操作

当待加入的上游节点属于 `MATRIX` 时，还要求 `policy.matrix=True`。设 `p` 为矩阵乘结果，[矩阵乘生成器](../src/torch_tilelang/device/matrix.py)支持以下两条路径。

| 当前组 | 检查条件 | 可合并 | 不能整组合并 |
| --- | --- | --- | --- |
| 只有 `cast` | 乘积与组输出形状相同，允许连续转换 | `bmm → cast → cast` | `mm → add → cast` 混入了加法 |
| 只有 `add`、`relu` 中的操作 | 最多两个节点，乘积与组输出的 `Spec` 完全相同。有加法时还须通过下方检查 | `mm → relu`、`mm → relu → relu`、`mm → add → relu` | 连续三次 ReLU 超出上限。`mm → sigmoid` 和 `mm → mul` 超出操作范围 |

若组内有独立的 `add`，则每种操作最多出现一次。矩阵乘节点只能有左右两个操作数，不能再带内置偏置。加法必须直接读取 `p` 和另一个不同的张量值，两个输入类型都与乘积相同，且加法结果的 `Spec` 与乘积相同。

例如，同类型偏置 `b` 能广播到乘积形状时可以尝试 `relu(p + b)`。`p + 1.0` 缺少第二个张量，`p + p` 重复使用同一个值，`relu(p) + b` 的加法没有直接读取乘积，均不能按此规则合并。带内置偏置的 [`addmm`](operators.md#matrix) 仍可接 ReLU。

<a id="fusion-horizontal"></a>

### 3.5 横向融合和子图改写

[`plan`](../src/torch_tilelang/planning.py) 先改写子图，再将独立的分段求和分组，接着做纵向内联，最后尝试合并独立的逐元素组。这两种横向融合都保留各自的输出，但判断依赖层级的方法不同。

| 横向融合 | 哪些结果能共享一次启动 | 正例与反例 |
| --- | --- | --- |
| [分段求和](../tests/unit/test_horizontal.py) | `bags > 1` 时，按输入路径上最多经过多少个上游 `bag` 分层。普通操作不增加层级。同层按拓扑顺序分批，每批最多 `bags` 个 | 两个独立的 `embedding_bag(..., mode="sum")` 即使表宽不同也可以合并。若第二个直接或间接使用第一个的结果，层级就不同 |
| [逐元素组](../tests/unit/test_fusion.py) | `parallel_maps=True` 时，只收集全部节点都属于 `MAP` 的组。组根在改写后值图中的最长依赖深度相同，且输出元素总数相同，按拓扑顺序每批最多合并 8 组 | 同形输入的 `relu(x + y)` 和 `sigmoid(x - y)` 可以合并。`relu(x)` 和 `sigmoid(relu(y))` 深度不同，即使输出等大也分开 |

每批至少有两个成员时才会合并。例如 9 个同层、等规模的纯逐元素组中，前 8 个合并，最后 1 个单独执行。各策略在什么情况下启用见下节。

<a id="fusion-rewrites"></a>

#### 子图改写匹配什么计算

**索引点积**　开启 `sparse` 时，[`rewrite` 中的 `_dot`](../src/torch_tilelang/planning.py) 尝试将 `p = torch.bmm(x, y.transpose(1, 2))` 后的 `p[:, i, j]` 改为 `indexed_dot`，只计算选中的坐标。这里的 `gather` 指[成对索引](operators.md#indexing)。

- `x`、`y` 的形状分别为 `[B,M,K]`、`[B,N,K]`。右侧转置须[折叠进批量矩阵乘](operators.md#matrix)，乘积只能由这一次成对索引读取。
- 点积长度 `K > 1`。两个索引向量等长，长度 `L` 满足 `0 < L < M × N`。比较的是每个批次的索引对数，重复坐标也计入。
- 例如 `M=5, N=7, K=8` 时，取 4 对坐标可以改写。取 35 对、同时返回完整乘积，或直接使用未经转置的右操作数，都不会触发这项改写。参见[索引点积测试](../tests/unit/test_sparse_fusion.py)。

**交替归一化**　开启 `normalize` 时，`_normalization` 从除法向前匹配连续至少两步 `x = x / (x.sum(axis, keepdim=True) + eps)`，将符合条件的链段改为一个 `normalize` 节点。

- 各步输入与链段输出的 `Spec` 相同，类型为 FP32，末两轴长度各为 2 到 8。相邻两步沿末两轴交替求和。每步都用同一个有限标量 `eps`，取值范围为闭区间 `[2**-126, 3.4028235e38]`。
- 分子与求和输入必须是同一个值。求和结果只交给该步加法，分母只交给该步除法。链内每个中间结果只能供下一步求和与除法使用。遇到其他消费者时停止向前扩展，已匹配的两步或更长链段仍可改写。
- 例如输入形状为 `[2,3,4]`，先沿 `-1` 再沿 `-2`，都加 `1e-6`，可以改写。若两步沿同一轴、使用不同常量，或还要返回第一步结果，这两步就不能合并。在线还须符合[归约轴限制](operators.md#reductions)。二维输入沿第 0 轴求和可用 [`fx_to_relax(fuse_normalization=True)` 的默认导入路径](../tests/unit/test_normalization.py)验证。

### 3.6 如何生成和选择候选

[`optimizer.prepare`](../src/torch_tilelang/optimizer.py) 先用默认 `Policy()` 构建逐算子基线。调试时第一次进入 `plan` 会看到 `inline=False`。随后 `_strategies` 才为同一张图生成候选。以下字段属于内部规划策略。

| 策略 | 在线选优时的作用 |
| --- | --- |
| `inline`、`matrix` | 开启纵向内联和矩阵乘写回融合。若有矩阵乘，且图中有 `relu`、`add` 或直接读取乘积的 `cast`，还会尝试关闭矩阵乘融合 |
| `sparse`、`normalize` | 分别尝试索引点积和交替归一化改写 |
| `bags`、`parallel_maps` | 分区中有至少两个可达的 `bag` 时，尝试每组最多 32 个或 2 个的两种容量，不再尝试逐元素横向融合。其余有多个计算节点的分区会另试 `parallel_maps=True` |

[`device.alternatives`](../src/torch_tilelang/device/__init__.py) 还会提供改变线程数或访存宽度的调度方案。`_candidates` 跳过重复的分组与调度组合，以及生成相同函数序列的方案。

每个通过校验的候选都与同一份 TileLang 基线比较。`_select` 从达到[收益门槛](#selection-timing)的候选中选择设备耗时中位数最低的方案。计时覆盖整个分区，包括示例中仍分开执行的拼接和激活。没有候选达标时保留基线。只有开启 `compare_native` 才进一步与原生分区比速。

<a id="fusion-diagnosis"></a>

### 3.7 为什么两个算子没有融合

先在[调试报告](02_usage.md#debug)里找到两个 FX 节点，核对它们所在的分区和实际内核。报告记录已生成的方案和选优结果，不逐节点记录每次内联判断。

| 观察到的现象 | 下一步检查 |
| --- | --- |
| 两个节点不在同一分区 | 查 [`report.native_nodes` 和回退原因](02_usage.md#partition-report)，确认是否有原生调用、写入或输入限制 |
| 同一分区内没有预期的分组 | 在 `planning.plan` 查看 `root`、`users[node]` 和 `cluster`。若有组外消费者，先找出哪个分支或返回值还需要该结果 |
| 消费者都在组内，仍然分开 | 检查 `optimizer._strategies` 是否生成了对应策略，再看 `_can_inline` 的组合条件。横向分组和子图改写分别检查 `plan` 和 `rewrite` |
| 已经形成候选，但没有参与计时 | 查「分区选优与规格」中的构建和校验警告。若没有警告，检查 `_candidates` 是否已去重 |
| 有计时或决策记录，最终仍分开 | 在「分区选优与规格」中对比各候选耗时和最终内核的 FX 来源。计时不可用、收益不足，或有其他达标方案更快，都可能使预期组合落选 |

[`fusion_decision`](02_usage.md#partition-report) 记录分区级的 TileLang 选优结果，无法单独解释某一对节点为什么分开。开启原生比较后，还要查看 `backend_decision`，确认最终是否选择了 PyTorch。

<a id="scheduling"></a>
<a id="compile-targets"></a>

## 4. 生成并执行设备代码

[设备层](../src/torch_tilelang/device/)按组内操作选择生成器。逐元素访存根据对齐和广播维决定宽度。分核时限制小任务使用的核数以减少分发开销。归约按连续行或相邻列并行，矩阵乘按输出网格分块。只有轴长为 32 的 [FP32 跨列求和与均值](operators.md#reductions)会在准备计划时检查目标设备的加法顺序。长轴调度按静态规格选择连续行分组和相邻列访存方式。纯逐元素图有多个操作，且打包后至少能安排两轮满载工作时，可比较每个核 256 和 512 个线程的调度。较大的线程块减少循环轮数，但也可能增加寄存器压力，因此同样要做实测。

[目标适配](../src/torch_tilelang/compat/tilelang.py)通过 TileLang 解析 AscendC 或 PTO，使用对应目标代码生成器和执行适配器。内核 ID 来自实际目标和去掉调用名称的函数体，报告会逐次记录重复启动。ID 只用于定位，可能有碰撞。

在线路径直接执行计划。离线接口 `fx_to_relax` 将同一计划导出为静态 Relax 模块。内置调度生成可直接编译的 TIR，额外的[离线导出规则](operators.md#offline-export)经 Relax 合法化生成需要外部编译器的 TIR。可选参数 `fuse_bags`、`fuse_gather` 和 `fuse_normalization` 可显式启用相应改写。独立的 `build_runner` 会从静态绑定、元组及 `call_tir` [恢复执行依赖](../src/torch_tilelang/exchange.py)，在启动前检查缓冲区的数量、形状和类型。自定义 `kernel_compiler` 接收已经生成的 PrimFunc 及配置，按输入在前、输出在后的顺序使用调用方提供的缓冲区。返回的执行器通过 `output_reductions` 标记哪些输出依赖归约，包含矩阵乘、分段求和及这些计算的下游结果。

<a id="selection-timing"></a>
<a id="native-comparison"></a>

## 5. 验证和比较

[选择流程](../src/torch_tilelang/optimizer.py)对照原始纯函数，检查输出结构、形状、步幅、设备、类型、存储偏移、别名关系、数值、NaN 及零符号。候选构建或校验失败时保留已验证的计划，基线错误和设备运行异常直接抛出。不能安全重放的调用不参与试跑。

[计时器](../src/torch_tilelang/compat/profiler.py)使用 MSPTI，每个方案预热 10 次。常规选优采 3 轮，每轮 4 批，每批 8 次，轮换执行顺序，每次调用先加总全部内核耗时，再取该轮所有完整调用的中位数。偶数个样本取中间两次调用的平均值，避免少数极慢调用影响整批结果。原生比较每轮 8 批。采集记录按设备和流核对，按启动时间排序，缺失、顺序异常和无效耗时不能证明加速。

已知所有内核的启动序列并能识别设备流时，计时器在会话内复用独立流。校验和预热留在调用方的流上，避免把延迟送达的记录计入下一分区。工具链能实时交付完整记录时，同一会话可复用订阅。若要识别原生操作的未知启动序列，或短窗口的记录要到停止订阅时才交付，后端会用订阅的起止划分采集范围。若记录仍有歧义且能识别设备流，换流重测一次。

| 比较 | 采用条件 |
| --- | --- |
| 图结构不变，只换调度 | 各轮耗时降幅均超过 2% |
| 融合、重写或重新划分启动 | 与同一基线相比，降幅中位数至少 5%，每轮至少 3% |
| 开启 `compare_native` | 以原生分区为对照，平均降幅至少 3% 且每轮至少 1% 时采用 TileLang |

未开启原生比较时，Torch 只提供语义参考和回退。计时缺失时保留已通过校验的方案，暂时性故障按输入规格延后重测。调试额外采集的样本不参与选优。

<a id="partition-plans"></a>

## 6. 复用与诊断

分区按形状、步幅、类型、设备、偏移类别、指针对齐及精度条件选计划，最多保留 32 份，按最近使用顺序淘汰。每次运行都检查分派、物理格式和精度要求。执行器在当前流登记输入，只在当次调用首次使用时搬运主机索引，按最后一次读取释放中间结果。离线执行器会跨调用复用[冻结权重的设备副本](operators.md#offline-export)。独立运行器直接调用时也检查传入规格。

水平分组的调优提示可通过 `TORCH_TILELANG_AUTOTUNE_CACHE` 指定 SQLite 文件，空字符串关闭。最多记录 128 项。提示只影响搜索顺序，所有候选仍需重新校验和实测。调试时查看[执行报告](02_usage.md#debug)，正式验收参见[对照方法](benchmarks.md)。
