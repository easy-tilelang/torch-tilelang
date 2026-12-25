# 算子与能力速查

[项目概览](../README.md) · [输入范围](02_usage.md#scope) · [架构图解](architecture.html) · [参考资料](../README.md#references)

本页列出 `torch.compile(backend="tilelang")` 和 `make_backend` 在当前昇腾 NPU 实现下的支持范围。查一个调用能否编译时，先看参数写法，再核对类型、形状和布局。实际分区以[调试报告](02_usage.md#debug)为准。

开发参考 · [框架能力与限制](#features) · [准入规则](#operator-registry) · [新增算子](#add-operator) · [验证方法](#verification)

<a id="operators"></a>

## 算子支持表

[逐元素与广播](#elementwise) · [类型转换](#casts) · [视图与布局](#views) · [归约与归一化](#reductions) · [拼接与索引](#indexing) · [矩阵乘与线性投影](#matrix)

**通用条件**　浮点张量在同一张 NPU 上，类型为 FP16、BF16 或 FP32，各维大小为固定的正整数。默认使用连续、零偏移、线性存储的张量。梯度模式开启时，分区输入不能要求梯度。下文中 `F` 表示 `torch.nn.functional`，`nn` 表示 `torch.nn`。

<a id="elementwise"></a>

### 逐元素与广播

| 调用 | 可编译的写法 | 由 PyTorch 执行的例子 |
| --- | --- | --- |
| `+`、`-`、`*`、`/` | 两个操作数用位置参数，支持浮点张量广播和实数常量。加减要求 `alpha=1`，除法要求 `rounding_mode=None` | `torch.add(input=x, other=y)`、整数张量参与的算术 |
| `relu`、`sigmoid`、`exp`、`sqrt`、`rsqrt`、`square` | 用位置参数传入张量，如 `torch.relu(x)`。支持非原位的 `nn.ReLU` | `torch.relu(input=x)`、原位 ReLU |
| `pow(x, 2)`、`x ** 2` | 常量指数 2 展开为 `x * x` | `x ** 3` |
| `F.silu(x)`、`aten.silu.default` | 非原位调用，内核用 FP32 计算并转回输入类型 | `F.silu(x, inplace=True)`、`aten.silu.out` |
| `F.gelu(x)`、`nn.GELU()`、`aten.gelu.default` | `approximate="none"`。分区时能确认输入为 BF16，至少一维且最多 2³¹−1 个元素。用 FP32 计算后写回 BF16 | FP16、FP32、`approximate="tanh"` 或无法确认输入规格 |

四则运算也可写成 `add`、`sub` / `subtract`、`mul` / `multiply`、`div` / `divide` / `true_divide`。`sin`、`cos` 和 `tanh` 留给 PyTorch，前后的算子仍可分别编译。FP32 的 `sqrt` 遇到极小正数时，请核对[次正规数的结果差异](04_roadmap.md#known-limits)。

[参数约束](../src/torch_tilelang/capabilities/elementwise.py) · [逐元素调度](../src/torch_tilelang/schedules/ascend/elementwise.py) · [调度测试](../tests/ascend/test_schedule.py) · [GELU 测试](../tests/ascend/test_gelu_backend.py)

<a id="casts"></a>

### 浮点类型转换

- `x.float()`、`x.half()`、`x.bfloat16()` 和 `x.to(dtype)` 支持三种浮点类型之间的转换。用同设备的张量指定目标类型时，也可写成 `x.to(y)`、`x.to(tensor=y)`、`x.type_as(y)` 或 `x.type_as(other=y)`。
- `y.dtype` 可用于同一分区内的 `x.to(y.dtype)` 和 `x.softmax(-1, dtype=y.dtype)`。若图直接返回查询结果，或任一使用它的调用跨出分区，查询和所有使用者都留给 PyTorch。
- 显式指定设备、跨设备、转整数、要求复制或改变布局的调用由 PyTorch 执行。分区时已知的同类型转换和独立的纯转换片段也留给 PyTorch。`x.to(x.dtype)` 保留输入别名。导入后才消去的计算可能产生[零内核计划](03_compilation.md#zero-kernel-plan)。

[类型转换与查询](../src/torch_tilelang/capabilities/views.py) · [前端实现](../src/torch_tilelang/frontend.py)

<a id="views"></a>

### 视图与布局

| 输入或操作 | 使用条件 |
| --- | --- |
| `view`、`reshape` | 源张量连续且偏移为零，元素数和类型不变，能够证明共享存储。独立的视图片段留给 PyTorch |
| 非零偏移的连续切片 | 四则运算、非原位 ReLU 和 SiLU、BF16 精确 GELU、`exp`、`sqrt`、`rsqrt` 和平方可直接读取。每个直接读取切片的算子都要满足条件 |
| 二维 `t()`、`transpose` | 非原位 ReLU 和加法可以直接读取形状 `[M,N]`、步幅 `[1,M]`、偏移为零的转置视图，两维均须大于 1 |

使用切片或转置的分区要求其他连续输入也采用标准步幅，包括长度为 1 的维度。只读输入可以共享存储，计算结果使用独立存储。返回转置视图时，向视图写入仍会更新原张量。逐元素调度按输出规模、计算量和可用向量核数分配任务，满足对齐等条件时可用四路向量访存，否则用标量访存。

例如，给下面的函数传入 `cache` 和 `cache[1:]`。原位更新前的两个结果保持原值，最后一次加法会读到更新后的数据。

```python
import torch

def step(cache, overlapping):
    before = cache.square()         # TileLang
    view = overlapping[1:]          # PyTorch
    old_window = torch.relu(view)   # TileLang
    view.add_(1)                    # PyTorch
    after = cache + cache           # TileLang
    return before, after, view, old_window
```

[共享存储真机测试](../tests/ascend/test_backend.py)用长度为 65 的 FP32 向量验证这三个分区。[切片对齐](03_compilation.md#readonly-slice-inputs) · [转置读写](03_compilation.md#readonly-matrix-transpose) · [布局检查](../src/torch_tilelang/fx_ops.py) · [视图改写](../src/torch_tilelang/fx_views.py) · [别名测试](../tests/unit/test_reshape_views.py)

<a id="reductions"></a>

### 归约、Softmax 与 RMSNorm

归约沿单个静态轴进行，输入最多 2³¹−1 个元素。Softmax 需要显式指定轴。如需指定输出类型，写成 `torch.softmax(x, -1, dtype=torch.float32)`。把类型作为第三个位置参数传入时，[该调用留给 PyTorch](../tests/unit/test_runtime.py)。

| 输入 | 支持的轴和调用 | 由 PyTorch 执行的例子 |
| --- | --- | --- |
| 一维 | `sum`、`amax`、Softmax 和保留维度的 `mean`。例如 `x.sum()`、`x.amax(-1)`、`x.mean(-1, keepdim=True)` | 返回标量的 `x.mean()`、`x.mean(-1)` |
| 二维及以上 | `sum`、`mean`、`amax` 和 Softmax 均支持末轴 | 二维的 `x.sum(0)`、`x.sum()`、`x.softmax(0)` |
| 三维 `[B,M,N]` | 上述四种运算还支持中间轴 `1` 或 `-2` | 带索引输出的 `x.max(dim=1)` |
| 四维及以上 | 还支持倒数第二轴的浮点求和 | `x.mean(-2)`、`x.sum(-1, dtype=torch.int32)` |

**中间轴归约**　沿 M 求和、求均值或取最大值时，输出为 `[B,N]` 或 `[B,1,N]`。尾块只读有效元素，均值按完整的 M 缩放。`amax` 传递 NaN，全为负无穷时返回负无穷。M 为 1 时，`sum` 和 `mean` 会写入独立输出并保留负零。M 大于 1 时请复验[全负零列的符号](04_roadmap.md#known-limits)。

**单内核 Softmax**　对三维输入沿末轴计算且输入输出类型相同时，以下末轴长度可使用[专用调度](../src/torch_tilelang/schedules/ascend/softmax.py)。BF16 支持 128，FP32 支持 128、256、512 和 1024。最大值、指数、总和及归一化均用 FP32 计算。其他受支持的形状或类型走分解计算。

**RMSNorm**　`nn.RMSNorm(width)` 要求 `width` 等于末轴长度，整个输入最多 2³¹−1 个元素。输入和可选权重支持 FP16、BF16、FP32。平方、末轴均值、平方根倒数和权重乘法使用 FP32，最终转回输入类型。`eps` 可指定数值常量，默认 `None` 使用 FP32 的机器精度。通用归约每块最多处理 16384 个元素，宽度 32769 时分三块求和，分母仍为 32769。

**可融合的归约**　对于三维及以上紧凑输入 `[..., R, C]`，当 R 为 2 至 8、C 至少为 32，且 FP32 权重形状为 `[..., R, 1]`、前导维完全匹配时，[加权求和](../tests/ascend/test_penultimate_weighted_sum.py) `(values.float() * weights).sum(-2)` 可融合为一个内核。沿末两轴交替归一化也有[专用实现](../src/torch_tilelang/schedules/ascend/normalization.py)。

[归约约束](../src/torch_tilelang/capabilities/reduction.py) · [归约调度](../src/torch_tilelang/schedules/ascend/operators.py) · [Softmax 定义](../src/torch_tilelang/softmax.py) · [Softmax 测试](../tests/ascend/test_softmax_backend.py) · [RMSNorm 与归约测试](../tests/ascend/test_backend.py) · [边界测试](../tests/ascend/test_operators.py)

<a id="indexing"></a>

### 拼接、成对索引与分段求和

| 调用 | 输入要求 | 结果与边界 |
| --- | --- | --- |
| `torch.cat(tensors, dim)` | 浮点张量的秩、类型及非拼接维度相同。轴可用位置参数、`dim` 或 `axis` 指定 | 混合类型时由 PyTorch 提升类型并拼接。紧凑输入均为 FP16 或均为 BF16，且拼接后立即转为 FP32 时，可[融合拼接和转换](../tests/ascend/test_concat_cast.py) |
| `x[:, i, j]` | `x` 为 `[B,M,N]` 浮点张量。两个索引向量长度均为 L 且非空，取值范围分别是 `[-M,M)` 和 `[-N,N)` | 按位置成对取值，输出 `[B,L]`。普通整数下标由 PyTorch 执行 |
| `F.embedding_bag(indices, weight, offsets, mode="sum")` | 二维浮点表，索引数为 1 至 2³¹−1，至少一段。`padding_idx`、`per_sample_weights` 和 `max_norm` 都为 `None` | FP32 累加后写回表的类型。行号必须非负且小于表的行数，偏移从 0 开始、非递减且不超过索引总数，允许空段 |

索引和偏移都是一维 `int32` 或 `int64` 向量。它们可以在 CPU 上，运行器只在内核需要时复制。返回原向量或其视图时保留原设备和存储关系。

与 NPU Eager 一样，后端直接使用当前批次的索引和偏移，不在主机端额外检查取值。调用方须保证每批输入满足上表的取值约束。非法输入可能产生错误结果或触发设备错误，框架不保证在内核启动前抛出异常。

同一张 FX 图内生成索引或偏移时，分区器会让 PyTorch 执行决定取值的计算，避免浮点舍入差异改变读到的行或分段边界。详见[图内计算索引和偏移](03_compilation.md#index-producers)。

单表分段求和默认每个偏移对应一段。设置 `include_last_offset=True` 时至少需要两个偏移，分段数等于偏移数减一。在当前昇腾实现中，即使最后一个偏移小于索引总数，最后一段也会读到索引向量末尾。

<a id="concat-schedule"></a>

#### 拼接如何分配复制宽度和计算核

对匹配标准拼接语义的紧凑张量，[拼接调度](../src/torch_tilelang/schedules/ascend/concat.py)在一次启动中将各输入直接写入互不重叠的输出区间。调度只使用编译时已知的形状和资源参数，复用计划时无需读取设备上的数据来决定分工。

**每段复制多少个元素。** 普通拼接为每个输入分别选择满足对齐要求的最大宽度，候选为 4、2、1。宽度须整除输入末维长度。沿末维拼接时，还须整除该段在输出行内的起始偏移。如果有多行，还须整除输出行长。沿其他维度拼接时会整行搬运。融合转 FP32 或调度明确指定标量复制时，所有段都逐元素处理。普通拼接的标量段按每核轮数与 4 的最大公约数展开循环。即使一次展开 2 或 4 轮，内核仍逐元素读写，尾块保留越界保护。

例如，按末维拼接长度为 8 和 1 的两段时，只有一行就可以分别按 4 和 1 复制。若有多行，输出行长为 9，第二行起点无法保持对齐，两段都用标量。调度后的 TIR 用 `tl.graph_vector_width` 记录各段的最小宽度，宽度不同时再用 `tl.graph_vector_widths` 按输入顺序列出每段的宽度。

**每段分给哪些核。** 调度器将每段的元素数除以复制宽度和线程数，向上取整得到工作块数。[基础分配](../src/torch_tilelang/horizontal.py)优先给每段分配独立的核，段数超过核数时轮流分配。若负载不均，还会尝试共享计算核。这样即使输入数等于核数，大段也可以用多个核，小段在这些核上依次执行。

共享方案按预计搬运量从大到小为各段选择负载较轻的连续核区间。调度器按每段占总搬运量的比例估算所需核数，分别尝试向上取整和就近取整，避免多个大段占用过多核。

一个核执行某段的轮数等于该段工作块数除以分配核数后向上取整。每轮按满块估算搬运量，即线程数乘以该段的复制宽度。调度器累加每个核的搬运量和轮数，优先降低单核最大搬运量，其次降低单核最大轮数。两项都持平时保留基础分配。估算值用于编译时分配资源，实际收益需在设备上测量。

[复制宽度测试](../tests/unit/test_concat_schedule.py) · [分核测试](../tests/unit/test_horizontal.py) · [拼接与融合转换真机测试](../tests/ascend/test_concat_cast.py)

[拼接约束](../src/torch_tilelang/capabilities/concat.py) · [成对索引](../src/torch_tilelang/ops/indexing.py) · [分段求和参数](../src/torch_tilelang/fx_embedding_bag.py) · [分段求和测试](../tests/ascend/test_embedding_bag_execution.py)

<a id="producer-concat"></a>

#### 哪些计算能和拼接一起执行

对正尺寸、静态、紧凑的 FP32 拼接，编译器可以让上游 SIMT 计算直接把结果写入输出区间。普通输入仍在同一内核中复制。例如下面的广播加法与成对索引各自使用原始输入坐标，只在写回时加上对应的拼接偏移。

```python
def combine(x, bias, skip, scores, rows, cols):
    return torch.cat([x + bias, skip, scores[:, rows, cols]], dim=-1)
```

[支持的计算](../src/torch_tilelang/schedules/ascend/producer.py)包括逐元素与广播、已内联的逐元素链、成对索引、索引点积，以及单表和分组的求和型 EmbeddingBag。每段可以有不同的计算和复制宽度。索引、偏移和空分段仍由对应的计算读取和处理。

**变长计算如何分核**  对循环次数取决于输入值的任务，工作块数无法反映归约长度。工作块总数超过可用核数时，调度器分别给变长任务和定长任务分核，从两端分配，允许共享核。这样即使旁路复制很宽，也能为变长任务保留并行度。默认调度优先增加每核并行线程数，到达线程上限后由同一核连续处理相邻工作块，降低周期性长分段集中到少数核上的风险。显式指定的线程数保持不变。分工只依赖编译期信息，不回读偏移值。相同形状的输入仍可能因分段长度分布不同而有不同耗时。

**哪些分支会保留原计算**

- 一个生产调用的所有输出必须各用一次，且都流向同一个拼接。多输出可以重排，也可以穿插其他输入。
- 重复使用、另有消费者、作为图输出返回或经过视图变换的结果保留原计算。矩阵乘、跨线程归约等不支持直接写回的结果同样保留。只要有其他可吸收的计算，仍可尝试部分融合。
- [存活分析](../src/torch_tilelang/liveness.py)按分区内调用顺序估计同时存活的张量字节数。如果上游输入延迟释放后会超过原峰值，编译器先排除推高峰值的调用，其他分支仍可融合。分析计入新输出与最后一次使用的输入共存的时刻，视图和重复引用共享底层存储。多个拼接共用同一峰值预算。估算不含分配器取整、工作区和外部输入占用。
- 当前跳过带输入偏移对齐或转置布局约束的分区。低精度拼接和拼接后拓宽沿用原调度。
- [分区选优](03_compilation.md#selection-timing)通过后，调试报告中对应内核的调度名为 `producer_concat`。新计划在首次构建时编译和测量，后续调用复用静态计划。

[图改写](../src/torch_tilelang/concat_fusion.py) · [分段写回](../src/torch_tilelang/schedules/ascend/producer_concat.py) · [图与调度测试](../tests/unit/test_concat_fusion.py) · [分核测试](../tests/unit/test_concat_distribution.py) · [存活分析测试](../tests/unit/test_concat_liveness.py) · [设备测试](../tests/ascend/test_concat_fusion_execution.py)

<a id="matrix"></a>

### 矩阵乘与线性投影

操作数使用相同的浮点类型。下表中 K 为相乘的公共维度，B 为批量大小。每个矩阵乘输入和输出最多有 2³¹−1 个元素，批量矩阵乘按含批次的元素总数计算。

| 调用 | 输入与输出 | 额外条件 |
| --- | --- | --- |
| `mm`、`matmul`、`@` | 两个连续二维矩阵 `[M,K]` 和 `[K,N]`，输出 `[M,N]` | FP16 且 K 为 1 时用广播乘法保留乘积的零符号 |
| `torch.bmm`、`a.bmm(b)`、`aten.bmm.default` | `[B,M,K]` 和 `[B,K,N]`，输出 `[B,M,N]` | 批次大小须相同，B 为 1 时保留批次轴。K 为 1 时用逐元素乘法 |
| `torch.addmm`、`Tensor.addmm`、`aten.addmm.default` | FP32 矩阵和可广播的 FP32 偏置 | `alpha=1`，`beta` 为 0 或 1。为 0 时只校验偏置规格，不读取偏置值 |
| `F.linear(x, weight, bias)` | 输入 `[..., K]` 至少二维，权重为 `[N,K]`，输出 `[..., N]` | 三维及以上输入要求无偏置、K 大于 1，且能用视图合并前导维。带偏置的高维投影由 PyTorch 执行 |

- `mm`、`matmul` 和 `bmm` 要求新分配输出并使用默认输出类型。传入非空 `out` 或 `out_dtype` 时留给 PyTorch。autocast 需要隐式转换、FP32 乘法使用 HF32 等情况见[矩阵精度约束](03_compilation.md#input-contract)。
- Cube 路径用 FP32 累加，输出转回输入类型。输入的物理行跨度最多为 2³¹−1 字节。尾块依赖 TileLang 的 `AscendInsertOOBPadding`，沿 K 补零并只写回有效位置。匹配的二维矩阵乘可以融合偏置和 ReLU。
- 在 `torch.bmm(a, b.transpose(1, 2))` 中，若 `b` 连续、转置只供紧随其后的矩阵乘读取且 K 大于 1，后端可[折叠转置](../src/torch_tilelang/fx_views.py)。二维 FP32 线性投影的快速路径及 K 大于 1 的无偏置 FP16、BF16 投影也能直接读取 `[N,K]` 权重。

[矩阵运算约束](../src/torch_tilelang/capabilities/matrix.py) · [GEMM 调度](../src/torch_tilelang/schedules/ascend/operators.py) · [矩阵乘与融合测试](../tests/ascend/test_backend.py)

<a id="features"></a>

## 框架能力与限制

| 要核对的能力 | 当前行为 | 相关实现与测试 |
| --- | --- | --- |
| 编译入口与目标 | [后端选项](02_usage.md#options)可选择 AscendC 或 PTO。CPU 可做离线转换和测试，当前没有 CPU 或 CUDA 原生图执行路径 | [入口注册](../pyproject.toml) · [目标检查](../src/torch_tilelang/compat/tilelang.py) · [目标测试](../tests/unit/test_packaging.py) |
| 分区与回退 | [有序分区](../src/torch_tilelang/ordered.py)保留原生调用和写入的顺序。原位更新和 `out=` 写入交给 PyTorch，符合条件的[视图](#views)可进入分区 | [分区报告](02_usage.md#partition-report) · [分区测试](../tests/ascend/test_capability_execution.py) |
| 推理与执行 | 当前编译静态前向图。支持嵌套元组输出和跨调用保留结果。尚未生成反向图，也不支持动态 `relax.If`、`MatchCast` 绑定或直接传给内核的标量参数 | [执行器](../src/torch_tilelang/runtime.py) · [执行测试](../tests/unit/test_runtime.py) |
| 校验与选优 | 先校验，再按设备实测选择融合与[调度方案](03_compilation.md#scheduling)。可选的[原生比较](03_compilation.md#native-comparison)仅适用于能安全重放的分区 | [选优规则](../src/torch_tilelang/fusion.py) · [融合测试](../tests/unit/test_fusion.py) · [原生比较测试](../tests/ascend/test_native_selection.py) |
| 计划与内核缓存 | 分区可按不同静态规格复用多份[执行计划](03_compilation.md#partition-plans)。单个内核尚不支持任意动态形状 | [计划选择](../src/torch_tilelang/backend.py) · [PTO 缓存测试](../tests/ascend/test_pto_cache.py) |
| 调试报告 | 列出原始 FX、分区、内核和[设备计时](03_compilation.md#selection-timing) | [调试会话](../src/torch_tilelang/debug/session.py) · [会话测试](../tests/unit/test_debug_session.py) · [报告渲染测试](../tests/unit/test_debug_html.py) |

<a id="operator-registry"></a>

## 后端如何判断一个调用能否编译

分区时，[`check_node`](../src/torch_tilelang/capabilities/registry.py) 先识别调用及重载，再用已知的类型、形状和布局检查对应的 `RULES` 规则。导入分区时，`require_supported` 用实际输入和刚转换的中间值复核同一套规则。两个阶段共用 [`TensorSpec` 和 `Call`](../src/torch_tilelang/capabilities/core.py) 描述操作数与调用。

| 分区检查结果 | 处理方式 |
| --- | --- |
| `SUPPORTED` | 已知条件满足，可进入分区。后续调度仍须匹配生成的 TIR |
| `UNKNOWN` | 部分信息未知，暂时允许进入分区。若导入时仍无法确定静态规格，整个分区回退到 PyTorch |
| `UNSUPPORTED` | 由 PyTorch 在原位置执行，并记录原因。相邻调用可以分别编译 |

矩阵运算、归约、拼接、GELU 和类型转换共用[参数绑定规则](../src/torch_tilelang/fx_args.py)。支持关键字的 PyTorch 内置接口按参数角色绑定别名，如 `torch.matmul(x1=a, x2=b)`、`torch.mm(x=a, mat2=b)` 和 `torch.softmax(a=x, axis=-1)`。显式 ATen 重载按自身签名绑定。缺失操作数、参数重复或重载不支持时，分区器将调用留给 PyTorch。

缺少中间规格时，后端可在图副本上[推导类型、形状和布局](../src/torch_tilelang/capabilities/inference.py)，保留调用方的 FX 元数据。例如 `t[:, i.to(torch.int64) + 1, j]` 中，整数转换和加法由 PyTorch 执行，后面的成对索引仍可编译。[推导范围与限制](03_compilation.md#planning-facts)

独立调用 `fx_to_relax` 能生成的离线中间表示可能超出设备调度范围。基线和改写候选通过 `import_partition` 复核。基线不满足输入约束时走分区回退，已通过准入的基线若调度、编译或数值校验失败则直接报错。

<a id="add-operator"></a>

## 新增算子

1. **识别调用并登记约束。** 先看 `gm.graph` 中的实际调用。函数和 ATen 重载见 [`FUNCTION_NAMES` 和 `_ATEN_OVERLOADS`](../src/torch_tilelang/fx_ops.py)，方法和模块见 [`_METHODS` 和 `MODULES`](../src/torch_tilelang/capabilities/registry.py)。在对应算子族内检查操作数、形状、类型和参数，登记到 `RULES`，只推迟依赖未知信息的检查。
2. **表达计算语义。** 检查 [`_AscendFXImporter.create_convert_map`](../src/torch_tilelang/frontend.py) 继承的 TVM 转换是否保留 PyTorch 的类型和舍入规则。能分解为现有运算时可直接复用，例如 `_square_power` 将 `pow(x, 2)` 转成 `relax.multiply`。
3. **检查调度是否适用。** 新逐元素指令先核对 [`_SCALAR_INTRINSICS` 和 `_validate_scalar`](../src/torch_tilelang/schedules/ascend/elementwise.py)，归约与矩阵乘后处理看 [`try_schedule_reduction` 和 `try_schedule_gemm`](../src/torch_tilelang/schedules/ascend/operators.py)。引入新调度族时再到 [`schedule_primfunc`](../src/torch_tilelang/schedules/ascend/schedule.py) 登记。沿用 `call_tir` 张量接口可复用执行器。
4. **验证支持边界并更新[算子支持表](#operators)。** 对新算子分别验证允许编译的调用、保留给 PyTorch 的调用和导入时才触发的回退。

以三维中间轴归约为例，前端把 `dim` 传给 Relax，准入规则按输入秩检查轴，调度器从 `x[b,m,n]` 的下标识别归约变量。即使 M 和 N 相等，也要用不对称数据验证沿 M 和沿 N 的结果。

<a id="verification"></a>

### 如何验证

按[开发验证命令](01_install.md#verification)运行测试。先确认收集数和跳过原因，再检查以下三项。

| 验证层次 | 需要确认的结果 |
| --- | --- |
| [单元测试](../tests/unit/) | [准入与复核](../tests/unit/test_capabilities.py)覆盖有无 FX 元数据、输入规格变化和独立导入。部分测试需要启用 Ascend 的 TileLang |
| 目标源码 | [调度测试](../tests/ascend/test_schedule.py)和[归约与矩阵乘测试](../tests/ascend/test_operators.py)检查 AscendC 和 PTO 的代码生成及拒绝条件 |
| 真机执行 | 参考[首次编译示例](../examples/ascend/operators/quickstart.py)与 PyTorch eager 对照，核对编译目标、内核数和回退次数。混合图还要在 `graph_report.partitions` 中检查对应分区的 `targets` 是否包含新算子，避免把其他节点启动的内核计入 |

[真机验收脚本](../scripts/verify_npu.py) · [编译流程](architecture.html#pipeline) · [模块依赖图](architecture.html#modules) · [项目路线图](04_roadmap.md) · [回到算子支持表](#operators)
