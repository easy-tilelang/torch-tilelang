# 算子与能力速查

[项目概览](../README.md) · [输入范围](02_usage.md#scope) · [架构图解](architecture.html) · [参考资料](../README.md#references)

本页列出 `torch.compile(backend="tilelang")` 和 `make_backend` 在当前昇腾 NPU 实现下的支持范围。查一个调用能否编译时，先看参数写法，再核对类型、形状和布局。查多个调用能否共用一次内核启动，见[算子组合与融合规则](03_compilation.md#fusion-rules)。实际分区以[调试报告](02_usage.md#debug)为准。

开发参考 · [离线导出](#offline-export) · [框架能力与限制](#features) · [准入规则](#operator-registry) · [新增算子](#add-operator) · [验证方法](#verification)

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

四则运算也可写成 `add`、`sub` / `subtract`、`mul` / `multiply`、`div` / `divide` / `true_divide`。`sin`、`cos` 和 `tanh` 留给 PyTorch，前后的算子仍可分别编译。FP32 的 `sqrt` 对正次正规数使用尾数缩放，见[数值复验范围](04_roadmap.md#known-limits)。

<a id="casts"></a>

### 浮点类型转换

- `x.float()`、`x.half()`、`x.bfloat16()` 和 `x.to(dtype)` 支持三种浮点类型之间的转换。用同设备的张量指定目标类型时，也可写成 `x.to(y)`、`x.to(tensor=y)`、`x.type_as(y)` 或 `x.type_as(other=y)`。
- `y.dtype` 可用于同一分区内的 `x.to(y.dtype)` 和 `x.softmax(-1, dtype=y.dtype)`。若图直接返回查询结果，或任一使用它的调用跨出分区，查询和所有使用者都留给 PyTorch。
- 显式指定设备、跨设备、转整数、要求复制或改变布局的调用由 PyTorch 执行。分区时已知的同类型转换和独立的纯转换片段也留给 PyTorch。`x.to(x.dtype)` 保留输入别名。导入后才消去的计算可能产生[零内核计划](03_compilation.md#zero-kernel-plan)。

<a id="views"></a>

### 视图与布局

| 输入或操作 | 使用条件 |
| --- | --- |
| `view`、`reshape` | 源张量连续且偏移为零，元素数和类型不变，能够证明共享存储。独立的视图片段留给 PyTorch |
| 非零偏移的连续切片 | 四则运算、非原位 ReLU 和 SiLU、BF16 精确 GELU、`exp`、`sqrt`、`rsqrt` 和平方可直接读取。每个直接读取切片的算子都要满足条件 |
| 二维 `t()`、`transpose` | 非原位 ReLU 和加法可以直接读取形状 `[M,N]`、步幅 `[1,M]`、偏移为零的转置视图，两维均须大于 1 |

使用切片或转置的分区要求其他连续输入也采用标准步幅，包括长度为 1 的维度。只读输入可以共享存储，计算结果使用独立存储。返回转置视图时，向视图写入仍会更新原张量。逐元素调度按输出规模、线程数和可用向量核数分配任务，满足对齐等条件时可用四路向量访存，否则用标量访存。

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

<a id="reductions"></a>

### 归约、Softmax 与 RMSNorm

归约沿单个静态轴进行，输入最多 2³¹−1 个元素。Softmax 需要显式指定轴。如需指定输出类型，写成 `torch.softmax(x, -1, dtype=torch.float32)`。把类型作为第三个位置参数传入时，[该调用留给 PyTorch](../tests/unit/test_runtime.py)。

| 输入 | 支持的轴和调用 | 由 PyTorch 执行的例子 |
| --- | --- | --- |
| 一维 | `sum`、`amax`、Softmax 和保留维度的 `mean`。例如 `x.sum()`、`x.amax(-1)`、`x.mean(-1, keepdim=True)` | 返回标量的 `x.mean()`、`x.mean(-1)` |
| 二维及以上 | `sum`、`mean`、`amax` 和 Softmax 均支持末轴 | 二维的 `x.sum(0)`、`x.sum()`、`x.softmax(0)` |
| 三维 `[B,M,N]` | 上述四种运算还支持中间轴 `1` 或 `-2` | 带索引输出的 `x.max(dim=1)` |
| 四维及以上 | 还支持倒数第二轴的浮点求和 | `x.mean(-2)`、`x.sum(-1, dtype=torch.int32)` |

**中间轴归约**　沿 M 求和、求均值或取最大值时，输出为 `[B,N]` 或 `[B,1,N]`。尾块只读有效元素，均值按完整的 M 缩放。`amax` 传递 NaN，全为负无穷时返回负无穷。M 为 1 时，`sum` 和 `mean` 会写入独立输出并保留负零。FP32 短跨列归约保留全负零列的符号，更长归约仍需[按形状复验](04_roadmap.md#known-limits)。

**短轴求和与均值**　对 `[..., M, N]` 沿倒数第二轴归约且 N 大于 1 时，FP32 在 M 小于 32 时使用树形加法。M 为 32 时，整棵 32 行树和两棵 16 行树在大数抵消时可能给出不同结果。首次准备该规格的计划时，框架在目标 NPU 上用同形状临时张量检查这两种配对，读回两个标量并缓存判定结果。同一张量的各输出需要不同顺序或探测显存不足时，在线分区交给 PyTorch。该边界的[离线导出](#offline-export)需要实际 NPU 样例，无法确定统一顺序时抛出 `UnsupportedGraphError`。

**长轴跨列归约**　M 为 33 到 1024 时按相邻列并行累加。超过 1024 后，框架根据轴长、列宽和独立输出数量静态选择调度，无需在设备上探测加法顺序。FP16、BF16 和 FP32 输入都用 FP32 累加。

- 列宽和输出并行度充足且 M 不超过 16384 时，线程读取相邻列。求和、均值和 Softmax 分母先对连续 16 行做树形加法，再按每 16 组求部分和，尾组只读有效行。
- 其他长轴布局沿归约轴并行。求和与均值把相邻行划成连续组，先完成组内加法，再合并部分和。默认调度下，若 M 不超过 4096、列数为至少 32 的偶数、支持成对读取，且输出能按 16 列分成完整块并覆盖所有核，线程会成对读取相邻列，在片上共享内存中重排部分和，再按各列原有的顺序归约。最大值归约仍按相邻列并行。

**长行求和与均值**　末轴或只有一列的中间轴在长度超过 16384 时按每块最多 16384 项分块。对直接输入或仅融合一次输入类型转换的偶数长度行，满足对齐要求时，完整块和尾块分别循环，尾块只遍历剩余元素。每次读取 2 个 FP32，或按行长读取 2 或 4 个 FP16、BF16，按原顺序逐项做 FP32 加法。其他情况保留逐项检查边界的分块路径。

浮点加法次序会影响抵消、溢出和零符号，不能保证所有布局都与 PyTorch 逐位一致。[首次调用、换数据和混合布局测试](../tests/ascend/test_penultimate_sum.py)

**Softmax**　支持的行和列归约均可在单次启动内计算最大值、指数、总和与归一化。显式类型转换可能产生独立启动。行内缩放可参加融合选优。

**RMSNorm**　`nn.RMSNorm(width)` 要求 `width` 等于末轴长度，整个输入最多 2³¹−1 个元素。输入和可选权重支持 FP16、BF16、FP32。平方、末轴均值、平方根倒数和权重乘法使用 FP32，最终转回输入类型。`eps` 可指定数值常量，默认 `None` 使用 FP32 的机器精度。对长行按分块累加，分母使用完整行宽。

**可融合的归约**　对于三维及以上紧凑输入 `[..., R, C]`，当 R 为 2 至 8、C 至少为 32，且 FP32 权重形状为 `[..., R, 1]`、前导维完全匹配时，[加权求和](../tests/ascend/test_penultimate_weighted_sum.py) `(values.float() * weights).sum(-2)` 可融合为一个内核。沿末两轴交替归一化也有[专用实现](../src/torch_tilelang/device/normalize.py)。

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

每段先成对读取相邻行号，使两次查表有机会并行。浮点加法仍按索引顺序逐项累加，奇数长度单独处理最后一项，空段输出零。段长由本次调用的偏移决定。多个独立的求和可以共用一次启动，单表与多表使用同一套段内计算。

<a id="concat-schedule"></a>

#### 拼接如何分配复制宽度和计算核

对匹配标准拼接语义的紧凑张量，[拼接调度](../src/torch_tilelang/device/segments.py)在一次启动中将各输入直接写入互不重叠的输出区间。调度只使用编译时已知的形状和资源参数，复用计划时无需读取设备上的数据来决定分工。

段内按源地址对齐、连续复制长度、目标起始偏移和多行输出跨度选择 1、2 或 4 个元素的访存宽度。拼接和转换可以同时采用向量读写。各段依据工作量占比分配连续的核区间，边界上的计算核可以负责相邻的两段。具体实现见[分段内核](../src/torch_tilelang/device/segments.py)。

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
- 若矩阵乘或批量矩阵乘的输出仅供一条浮点转换链读取，调度器可以把转换合入结果写回。先按乘积的输出类型舍入，再逐级执行后续转换。乘积或中间转换结果同时需要返回时，保留相应的写回。[多次舍入和共享结果测试](../tests/ascend/test_matrix_cast.py)
- 在 `torch.bmm(a, b.transpose(1, 2))` 中，若 `b` 连续、转置只供紧随其后的矩阵乘读取且 K 大于 1，后端可[折叠转置](../src/torch_tilelang/semantics/elementwise.py)。二维线性投影也能直接读取 `[N,K]` 权重。

<a id="offline-export"></a>

## 离线导出

以上各节描述在线分区。`fx_to_relax` 还可以把一些静态纯计算交给指定的内核编译器。需要区分以下两类。

| 调用方式 | 额外覆盖的计算 | 主要限制 |
| --- | --- | --- |
| `build_runner(mod)` 可直接调度 | 绝对值、倒数、符号、两个张量的逐元素 `torch.max` 和 `torch.min`、标量 `clamp`、Hardtanh、ReLU6、LeakyReLU、HardSigmoid、HardSwish、ELU、SELU、`repeat` 和多维张量的全量求和与均值 | 输入为受支持的紧凑浮点张量。激活为非原位调用，重复因子为静态正整数。见[设备执行测试](../tests/ascend/test_offline_math.py) |
| `build_runner(mod, kernel_compiler=...)` 可传给外部编译器 | 三角函数与双曲函数及对应反函数、对数、erf、取整、Softplus、fmod、极值索引、乘积归约、二范数、方差、标准差、末轴 LogSoftmax、stack、常量填充与 LayerNorm | [导出规则](../src/torch_tilelang/offline.py)生成静态 Relax 计算。元素类型、形状、归约轴和常量参数须能在导出时确定。含未调度计算时，默认执行器在启动前抛出 `UnsupportedGraphError` 的子类。见[独立导出测试](../tests/unit/test_relax_export.py) |

同一个图内可以同时存在两类计算。外部编译器会收到全部待执行的 TIR 函数，需要处理每个函数的参数和输出缓冲区。导出成功只表明静态计算可表示，实际支持的设备和性能取决于编译器。在线遇到只支持离线导出的调用时，仍由 PyTorch 执行。

**LayerNorm**　离线导出使用 FP32 计算均值和总体方差。每个归一化区域先减去首项再求均值，然后计算偏离均值的平方和，避免对两个接近的大数做平方差。可选的缩放和偏置在归一化后生效，输出保留输入类型。[外部 C 编译器执行测试](../tests/unit/test_relax_export.py)

**离线模块与权重**　`fx_to_relax` 可直接导出 `torch.fx.symbolic_trace` 捕获的 `nn.Linear` 及其后续激活，也支持图中通过 `get_attr` 读取的注册参数和缓冲区。导出时会将它们的值复制为 Relax 常量，执行器仍按原图的输入顺序调用。首次在某个设备上执行时，执行器完成该设备的权重复制后再发布缓存。后续调用和通过 `rebind` 更换内核的执行器共享这份副本，并在使用时登记当前流。不同设备各保留一份副本，最后一个共享缓存的执行器释放后，设备存储可回收。修改原模块不会更新已导出的权重。需要每次读取最新值时，请把参数作为图输入传入，或使用在线编译入口。

调用默认执行器时，至少需要一个 NPU 输入来确定执行设备。比如冻结 `nn.EmbeddingBag` 的权重后，如果只剩索引和偏移两个输入，请将其中至少一个放到 NPU 上。两者都在 CPU 时，默认执行器会在启动内核前抛出 `UnsupportedGraphError`。通过 `kernel_compiler` 提供 CPU 内核时可使用全 CPU 输入。

受支持的子模块须使用标准前向方法且没有钩子。冻结的张量须有真实数据、连续存储和零偏移，不能直接返回该张量或其视图。`nn.RMSNorm` 子模块的权重仍须显式作为图输入。与函数形式相同，`nn.ReLU6`、`nn.Hardtanh`、`nn.LeakyReLU` 等非原位激活可[直接执行](../tests/ascend/test_offline_math.py)，`nn.Tanh`、`nn.Softplus`、`nn.LogSoftmax` 和 `nn.LayerNorm` 需[外部编译器](../tests/unit/test_relax_export.py)。

<a id="features"></a>

## 框架能力与限制

| 要核对的能力 | 当前行为 | 相关实现与测试 |
| --- | --- | --- |
| 编译入口与目标 | [后端选项](02_usage.md#options)可选择 AscendC 或 PTO。CPU 可做离线转换和测试，当前没有 CPU 或 CUDA 原生图执行路径 | [入口注册](../pyproject.toml) · [目标检查](../src/torch_tilelang/compat/tilelang.py) · [目标测试](../tests/unit/test_packaging.py) |
| 分区与回退 | [有序分区](../src/torch_tilelang/regions.py)保留原生调用和写入的顺序。原位更新和 `out=` 写入交给 PyTorch，符合条件的[视图](#views)可进入分区 | [分区报告](02_usage.md#partition-report) · [分区测试](../tests/ascend/test_capability_execution.py) |
| 推理与执行 | 当前编译静态前向图。支持嵌套元组输出和跨调用保留结果。尚未生成反向图，也不支持动态 `relax.If`、`MatchCast` 绑定或直接传给内核的标量参数 | [执行器](../src/torch_tilelang/runtime.py) · [执行测试](../tests/unit/test_runtime.py) |
| 校验与选优 | 先校验，再按设备实测选择融合与[调度方案](03_compilation.md#scheduling)。可选的[原生比较](03_compilation.md#native-comparison)仅适用于能安全重放的分区 | [选优规则](../src/torch_tilelang/selection.py) · [融合测试](../tests/unit/test_fusion.py) · [原生比较测试](../tests/ascend/test_native_selection.py) |
| 计划与内核缓存 | 分区可按不同静态规格复用多份[执行计划](03_compilation.md#partition-plans)。单个内核尚不支持任意动态形状 | [计划选择](../src/torch_tilelang/regions.py) · [PTO 缓存测试](../tests/ascend/test_pto_cache.py) |
| 调试报告 | 列出原始 FX、分区、内核和[设备计时](03_compilation.md#selection-timing) | [调试会话](../src/torch_tilelang/debug/__init__.py) · [会话测试](../tests/unit/test_debug_session.py) · [报告渲染测试](../tests/unit/test_debug_html.py) |

<a id="operator-registry"></a>

## 准入与扩展

按算子族登记[解析规则](../src/torch_tilelang/semantics/rules.py)。同一规则负责调用识别、参数合法性和输出规格，分区时使用已有元数据，准备计划时使用真实输入。未知元数据只能暂时延后检查，运行时仍无法证明合法的分区交给 Torch。

<a id="add-operator"></a>

新增算子时，在对应的[语义模块](../src/torch_tilelang/semantics/)内定义规则，并在[设备层](../src/torch_tilelang/device/)实现基础调度。需要合并时在[分组规则](../src/torch_tilelang/planning.py)中说明依赖、类型和布局约束。不要在入口按模型、节点名或单个样例选择路径。

<a id="verification"></a>

用[语义测试](../tests/unit/test_semantics.py)、[硬件测试](../tests/ascend/)和[新旧版本配对测量](benchmarks.md)分别确认推导、执行和收益。测试应覆盖相邻形状、精度、失配回退及同一执行计划读取第二批数据的行为。
