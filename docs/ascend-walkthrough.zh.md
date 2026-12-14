# Ascend 后端编译流程走读

本文跟踪 `torch.relu(x + bias) * bias` 从 Dynamo 捕获到 NPU 执行的过程。代码基线为 `main` 的 `8a8a84b`。第 4 节说明如何查看实际分区、内核调用和回退原因，第 8 节给出完整示例的运行命令。[示例源码](../examples/ascend/test_torch_compile.py) · [安装手册](install.zh.md)

## 1. 阅读前准备

示例使用同一 NPU 上的静态浮点张量。运行时需要已注册的 `tilelang` Dynamo 后端，以及支持所选 AscendC 或 PTO 路径的 TileLang 构建。只跟读 FX、Relax 和调度代码时，可以使用 CPU 或 Meta 样例生成 IR。

## 2. 系统定位与架构

### 2.1 定位

`torch-tilelang` 是一个 **PyTorch `torch.compile` 第三方后端**：

- 对 Dynamo 图中选中的 FX 分区做 TVM Relax/TIR 转换。
- 对静态的纯推理分区应用 Ascend 逐元素、专用 Softmax、归约或矩阵乘调度，按算子检查输入布局。
- 复用 TileLang 现有 AscendC（TVM-FFI）或 PTO（PTO adapter）编译、缓存与启动能力；
- 内核的中间张量和新输出由 Torch 分配和持有，转置视图与源张量共享存储。

### 2.2 分层

```
┌──────────────────────────────────────────────┐
│ 用户层   torch.compile(backend="tilelang")     │
├──────────────────────────────────────────────┤
│ 注册层   torch_dynamo_backends entry point     │
├──────────────────────────────────────────────┤
│ 后端层   backend.py（安全判定/分区/降级）        │
│ 前端层   frontend.py（FX → Relax → TIR）        │
│ 调度层   schedules/ascend/*（Ascend 调度）      │
│ 运行时   runtime.py（执行计划/内存生命周期）      │
├──────────────────────────────────────────────┤
│ 适配层   compat/tilelang.py, compat/profiler.py │
├──────────────────────────────────────────────┤
│ 依赖层   TileLang / TVM Relax / AscendC / PTO   │
└──────────────────────────────────────────────┘
```

### 2.3 组件职责

| 组件 | 文件 | 职责 |
| --- | --- | --- |
| 后端注册 | [pyproject.toml](../pyproject.toml) | 注册 `tilelang`、`torch_tilelang_ascend` 两个后端名 |
| 后端入口 | `backend.py` | 配置解析、安全判定、能力分区、分区编译、降级、报告 |
| 分区规则 | [fx_ops.py](../src/torch_tilelang/fx_ops.py)、[ordered.py](../src/torch_tilelang/ordered.py) | 算子身份与参数检查、有序分区边界 |
| 前端 | `frontend.py` | FX→Relax 转换、数值语义修正、输入契约校验 |
| 调度 | `schedules/ascend/` | 调度族选择、SIMT/VF、归约、GEMM+epilogue |
| 运行时 | `runtime.py` | IR 校验、kernel 编译、执行计划、Torch 张量生命周期 |
| 融合 | `fusion.py` | FuseTIR 候选、数值校验、实测融合选择 |
| 兼容层 | `compat/tilelang.py` | target/execution 组合解析、编译与缓存 |
| 计时 | `compat/profiler.py` | `do_bench` 封装、区分测量不可用与设备错误 |
| 配置 | `config.py` | 不可变 `GraphConfig` 与校验 |

---

## 3. 示例用例说明

```python
import torch

def model(x, bias):
    return torch.relu(x + bias) * bias
```

| 项 | 值 |
| --- | --- |
| 输入 `x` | `[7, 65]`，NPU，dtype ∈ {float16, bfloat16, float32} |
| 输入 `bias` | `[65]`，NPU，与 `x` 同 dtype |
| 编译调用 | `torch.compile(model, backend="tilelang", fullgraph=True, options=...)` |
| 选项 default | `{"strict": True}` |
| 选项 pto | `{"strict": True, "target": "pto"}`，带 `pytest.mark.pto` |
| 用例数量 | 2 选项 × 3 dtype = 6 |
| 断言 | `torch.testing.assert_close(compiled(x, bias), model(x, bias))` |

`fullgraph=True` 要求 Dynamo 完整捕获这个函数。`strict=True` 会传播整图无法分区、所选基线分区编译或校验失败等错误。图中仍可包含计划交给 Torch 执行的算子。

---

## 4. 端到端流程

### 4.1 阶段总览

| 阶段 | 触发点与产物 | 源码入口 |
| --- | --- | --- |
| 1 | pytest 创建输入并构造 `torch.compile` 包装函数 | [示例与 fixtures](../examples/ascend/conftest.py) |
| 2 | 首次调用包装函数时，Dynamo 捕获 FX 图，把图、示例输入及选项交给后端。后端解析目标与执行适配器 | [make_backend](../src/torch_tilelang/backend.py) |
| 3 | 后端在 FX 图中划出分区，返回带 `graph_report` 的可调用对象 | [分区与报告](../src/torch_tilelang/backend.py) |
| 4 | 分区首次收到实际输入时，转换 FX、调度并编译内核，再对照 eager 校验 | [_CompiledPartition](../src/torch_tilelang/backend.py) |
| 5 | 运行器在当前 NPU 流上执行内核并返回 Torch 张量 | [TorchGraphRunner](../src/torch_tilelang/runtime.py) |
| 6 | 示例用 `torch.testing.assert_close` 比较编译版与 eager 结果 | [test_torch_compile](../examples/ascend/test_torch_compile.py) |

### 4.2 阶段 1：测试入口与 fixture

示例默认用 `--device npu:0 --dtype all --seed 0`。pytest 按示例的 `SUPPORTED_DTYPES` 生成用例。`device` fixture 检查 TileLang 的 Ascend 构建、`torch_npu` 和可用设备，然后进入指定 NPU 的上下文。设备依赖缺失时用例会跳过，复核真机覆盖时应查看 pytest 的通过数与跳过原因。[fixtures](../examples/ascend/conftest.py)

### 4.3 阶段 2：后端解析与配置冻结

#### 4.3.1 后端解析

`torch.compile(backend="tilelang")` 通过 entry point 查到：

```toml
[project.entry-points."torch_dynamo_backends"]
tilelang = "torch_tilelang.backend:tilelang_backend"
torch_tilelang_ascend = "torch_tilelang.backend:tilelang_backend"
```

注册的入口是 `tilelang_backend = make_backend()`。

Dynamo 调用后端时把 `options` 作为关键字参数传入。配置解析过程如下。[后端工厂](../src/torch_tilelang/backend.py)

```python
def backend(gm, example_inputs, **kwargs):
    options = kwargs.pop("options", None) or {}
    local_config = GraphConfig(**options) if config is None else replace(config, **options)
    context = _resolve_graph_context(local_config)
    local_config = _resolved_config(local_config, context)
```

#### 4.3.2 配置对象

下表列出 `GraphConfig` 的默认选项。[配置定义](../src/torch_tilelang/config.py)

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `target` | `TILELANG_DEFAULT_TARGET` 或 `{"kind":"ascend","mcpu":"dav-3510"}` | 编译 target |
| `execution_backend` | `auto` | `auto/tvm_ffi/pto` |
| `tile_size` | 1024 | 逐元素调度每个 tile 的元素数 |
| `num_cores` | 32 | 最大逻辑核数 |
| `threads` | 128 | 每核 SIMT 线程数（1..1024） |
| `vector_width` | 0 | 0 自动 / 1 / 4 |
| `fusion` | `off` | `off/profile` |
| `min_speedup` | 0.05 | 融合接受阈值 |
| `max_regression` | 0.02 | 切换保守收益判断的波动率阈值，同时限制子图墙钟中位耗时回退 |
| `benchmark_repeats` | 3 | ≥3 |
| `benchmark_backend` | `event` | `event/msprof` |
| `strict` | `False` | 为 `True` 时传播整图拒绝和基线分区编译、校验错误 |
| `partition_policy` | `conservative` | `conservative` 使用能力分区器，`ordered` 保留 FX 顺序，`fusion` 按候选切分，`regional` 在连通区域内选择融合组 |

在 `fusion="profile"` 下，候选必须通过正确性校验，且每轮设备耗时都低于配对基线。分别计算基线和候选的设备、墙钟耗时波动率（极差除以中位数）。四组波动率均不超过 `max_regression` 时，按设备耗时中位数计算降幅。任一组超过阈值时，按 `1 - 候选最大设备耗时 / 基线最小设备耗时` 计算保守降幅。两条路径都要求降幅至少达到 `min_speedup`，且子图墙钟中位耗时回退不超过 `max_regression`。报告中的 `speedup` 始终为基线与候选的设备耗时中位数之比。

#### 4.3.3 backend context 解析

`resolve_graph_context` 检查目标与适配器的组合。[目标解析](../src/torch_tilelang/compat/tilelang.py)

1. 识别 target kind（JSON 或字符串），仅允许 `ascend/asc/ascendc/pto/auto`；
2. `"ascendc"` 字面量映射到默认 JSON target，且要求 execution 不是 `pto`；
3. 检查构建支持 Ascend（`Target.list_kinds()`、`tl.TargetIsAscend`）；
4. `create_backend_context(target, execution_backend=...)` 得到 `(module.name, execution_backend.name)`；
5. PTO 场景修正 `auto` 为 `pto`；
6. 校验 target kind 为 `ascend` 且对应 codegen 存在：
   - `("ascend","tvm_ffi") → target.build.tilelang_ascend`
   - `("pto","pto") → target.build.tilelang_pto_without_compile`
7. `resolved_config` 把 `target` 与 `execution_backend` 冻结进配置。

清除 `TILELANG_DEFAULT_TARGET` 后，本例的 default 参数组选择 `ascend + tvm_ffi`，显式 pto 参数组选择 `pto + pto`。

### 4.4 阶段 3：图捕获、安全判定与分区

#### 分区是什么意思？

**分区就是把计算图中的算子分成若干组，让各组交给合适的执行方式处理。** 本仓库把支持的算子组成 TileLang 子图，不支持但确认无副作用的算子可以留在 Torch 中执行，从而让同一张图混合使用两种执行方式。

例如，下面的模型在支持的 NPU 输入上运行：

```python
def model(x, bias, scale):
    a = x + bias
    b = torch.relu(a)
    c = torch.sin(b)
    return c * scale
```

加法、ReLU 和乘法在当前支持范围内；`sin` 被视为无副作用的 Torch 算子，但没有纳入 TileLang 编译范围。因此会形成以下执行流程：

```text
x、bias
   ↓
[分区 1：add → relu]    TileLang 执行
   ↓
sin                    Torch 执行
   ↓
[分区 2：mul]           TileLang 执行（同时读取 scale）
   ↓
y
```

分区之间传递的仍然是 Torch Tensor，整个模型按图中的依赖执行。这里划分的是计算图中的算子组，并不切分输入张量。对含写入、视图或未知调用的图，执行范围取决于所选分区策略。

**一个分区不一定对应一个 kernel。** 分区决定哪些算子作为一个子图交给 TileLang 编译；融合决定其中哪些算子能合成更少的 kernel。例如本文的 `add → relu → mul` 属于一个分区，但默认 `fusion="off"` 时生成三个 kernel。即使调用了 `fuse_partitions`，也只是把图节点封装成分区模块，不代表已经完成 kernel 融合。启用 `fusion="profile"` 后，融合候选还需通过调度、数值校验和性能检查，才可能被采用。

#### 代码中的分区流程

默认的 `partition_policy="conservative"` 先检查整图。可能写入输入、返回未支持别名、运行不透明 Python 代码或触发 forward hook 的图会走整图回退或报错。通过检查后，`CapabilityBasedPartitioner` 按算子身份、重载、输入布局和参数选择分区。标准 RMSNorm 模块可展开为带权重输入的函数调用。[_has_unsafe_effects、_SupportedOperators 与 make_backend](../src/torch_tilelang/backend.py)

`partition_policy="ordered"` 把受支持的连续节点合成分区，在原位置保留写入、第三方算子及其他原生边界。单独的视图或只含视图与类型转换的区域保留给 Torch。两种策略都会在建图时检查前向 hook。[有序分区实现](../src/torch_tilelang/ordered.py)

`partition_policy="fusion"` 以匹配到的候选为分区边界，跳过孤立算子。需要比较同一分区内的多个融合组时，可以设置 `partition_policy="regional"` 和 `fusion="profile"`。四种策略的默认值仍为 `conservative`。

**区域分区与候选选择**

1. [区域分区器](../src/torch_tilelang/regional.py) 沿 FX 顺序划出连续窗口。原生操作和状态读取会截断窗口。窗口内根据数据依赖和合法的横向融合关系划分连通区域。只共享外部输入的算子没有数据依赖。交错的独立分支保持原顺序。
2. 复合规则只授予匹配片段整体编译的能力。可独立编译的连续片段还能提供 Relax 候选。新增规则返回连续节点序列及构建函数，负责验证算子语义、纯度和输入约束。通用发现逻辑检查顺序和别名来源，保留重叠候选。
3. [选择器](../src/torch_tilelang/selection.py) 用相同输入比较候选与原生 FX 片段。通过校验和计时门槛后，以设备耗时中位数之差作为收益，按加权区间调度选择总收益最大的互不重叠组合。该估算假设局部收益可相加，因此还会对含原生间隔的完整执行计划复验。单个覆盖全区的候选可复用已有测量。
4. 整区复验失败时执行原生 FX。设备执行异常直接传播。Dynamo 守卫下全区实测淘汰后可直接走原生路径，已编译的执行计划仍按输入签名检查。`regional` 配合 `fusion="off"` 时只报告分区，执行原生图。

`PartitionReport.groups` 记录候选规则、节点、局部测量、最终是否入选和拒绝原因。局部 `decision.accepted` 只表示候选有竞争资格，统计实际采用的组请读取 `selected`。分区的 `kernel_count` 仅计入选计划中的 TileLang kernel。原生节点还包括分区内未被入选组覆盖的节点。设备 kernel 耗时之和、时间跨度和主机端延迟应分别测量。

**在分区内比较多种调度**

```python
options = dict(partition_policy="regional", fusion="profile",
               schedule_trials=4, benchmark_backend="msprof")
compiled = torch.compile(model, backend="tilelang", options=options, fullgraph=True, dynamic=False)
```

`schedule_trials` 是每个融合候选的试跑上限，包含当前配置。默认值 1 保留单调度路径。启用后，首次调用和输入签名变化时可能增加编译和测量时间。相同签名复用已选执行计划。没有备选调度的构建器仍然只测一次。

[Ascend 调度空间](../src/torch_tilelang/schedules/ascend/space.py) 根据实际设备的 Cube 和 Vector 核数生成备选配置。这里的 `num_cores` 和 `threads` 是首个配置的参数，搜索时可被替换。矩阵乘法会比较分块、线程数和尾部处理方式。只有 AscendC 可以尝试自动向量化 Select，显式指定 `vector_width=1` 时保留标量路径。短点积可以展开归约循环。独立 SIMT 区域会比较不同的网格和线程数。

[选择器](../src/torch_tilelang/tuning.py) 对每种调度独立执行原生对照、精度校验和计时检查。在通过检查的调度中选择设备耗时中位数最低的一项，平局保留先出现的配置。组内 `trials` 保存各调度的测量和拒绝原因，`schedule` 标识用于该组决策的配置。全部被拒绝时仍保留代表性结果供诊断。实际执行以 `selected` 为准。增加调度数量不会增加融合组计数。

**区域执行路径**

生成的 FX 图直接调用内部区域的 `forward`。用户模块保留正常的 Torch 调用语义。运行中注册全局前向 hook 时，后端仍切回原图。

对已编译且输入对齐、存储偏移为零的 NPU 区域，[输入检查](../src/torch_tilelang/layout.py) 可使用 Dynamo 的 TensorGuards 比较张量元数据，并逐次检查 NPU 物理格式、地址对齐、存储偏移和梯度模式。快速检查不适用或未命中时，仍按完整签名选择执行计划。已在执行器内复用物理格式检查的区域保留原有路径。

[间接寻址归约](../src/torch_tilelang/checked.py) 为每个独立检查范围写入一个字节的状态。每次调用都在返回结果前读取本次状态，保证越界错误先于后续原生写操作抛出。此处仍有设备到主机的同步开销，测量时应同时报告主机延迟和设备 kernel 耗时。

下面的片段可以独立运行。它保留后端回调的报告，用 `sin` 演示“图已完整捕获，但仍有一个原生节点”。有序策略填写 `native_nodes`。分区的 `node_names` 和 `targets` 记录 FX 来源。[报告结构](../src/torch_tilelang/backend.py)

```python
import torch
from torch_tilelang import GraphConfig, make_backend

def model(x, bias, scale):
    return torch.sin(torch.relu(x + bias)) * scale

reports = []
backend = make_backend(GraphConfig(target="ascendc", partition_policy="ordered", strict=True))

def capture(gm, inputs):
    run = backend(gm, inputs)
    reports.append(run.graph_report)
    return run

x = torch.ones((7, 65), device="npu")
bias = torch.ones(65, device="npu")
scale = torch.full_like(bias, 2)
compiled = torch.compile(model, backend=capture, dynamic=False, fullgraph=True)
torch.testing.assert_close(compiled(x, bias, scale), model(x, bias, scale))
report, = reports
print([node.target for node in report.native_nodes])
print([(p.kernel_count, p.compiled_calls, p.fallback_calls) for p in report.partitions])
for part in report.partitions:
    for owner in part.groups or [part]:
        for kernel in owner.kernels:
            print(part.name, owner.node_names, kernel.name, kernel.buffer_shapes, kernel.buffer_dtypes)
```

AscendC 编译时自动生成形如 `relu_3af1d272_kernel` 的设备名称。可将 msprof 的 `Op Name` 或 `kernel_details.csv` 的 `Name` 与 `kernel.name` 对照。`kernel_id` 取自调度后 PrimFunc（排除全局符号）、目标及执行后端的 SHA-256 前 8 位十六进制字符。它用于分析，同一实现可在多个位置复用，编译缓存仍由 TileLang 管理。升级后首次编译可能重新生成缓存。

`kernels` 按当前执行计划的调用顺序列出 TileLang 内核，保留重复调用，跳过原生回退与未采纳候选。形状和类型按内核参数顺序排列，包含输出及检查状态缓冲区。多内核分区中的 `node_names` 表示整个分区或选中组的来源，不能与内核列表逐项配对。区分同名调用时还需结合分区、组和调用顺序。

本例应看到一个 `sin` 原生节点，以及按执行顺序计数的两个分区 `[(2, 1, 0), (1, 1, 0)]`。若直接向 `make_backend` 提供已有 FX 图，应在建图前注册模块级 hook。后来替换根模块上的 buffer，或在分区编译后新加局部 hook 时，需要从更新后的 FX 模块重新构造运行器，旧运行器可能继续读取原 buffer 或跳过新 hook。

回到第 3 节的主示例，`add → relu → mul` 三节点全部受支持且相邻，形成 **1 个分区**。

### 4.5 阶段 4：首次调用的编译流程

调用 `compiled(x, bias)` 时，`_CompiledPartition.forward` 比较本次输入与上次签名。[运行器选择](../src/torch_tilelang/backend.py)

1. `_signature` 记录梯度状态以及各输入的形状、类型、设备、步幅、偏移是否为零、地址对齐类别、物理存储是否线性、负视图标记与 `requires_grad`。只改变非零切片起点且对齐类别相同时，可以复用运行器。
2. 每个分区只保存最近一次签名及对应的运行器或回退函数。首次调用或签名变化时，在锁内进入 `_prepare`。交替传入两种对齐类别会重复准备分区，即使底层内核已在 TileLang 缓存中。命中缓存时，运行器复用本次签名检查得到的物理存储格式。下次调用会重新查询，即便输入是同一个张量对象。

基线准备包括输入校验、FX 导入、执行计划构建、内核编译及对照 eager 的首轮校验。

#### 4.5.1 输入契约校验

前端用 `validate_inputs` 检查以下条件。

- 非空且全为 Tensor；
- device 为 `npu`（图转换阶段允许 CPU，用 `require_npu=False`）；
- 同一 device；
- dtype ∈ {float16, bfloat16, float32}；
- 直接传给内核的 NPU 张量须按逻辑轴顺序线性存储。默认配置会把使用 `FRACTAL_NZ` 权重的矩阵乘交回 Torch；
- 不需要梯度（`requires_grad and grad_enabled` 拒绝）；
- 无延迟取负标记。常规输入须连续。读取非零偏移切片或标准二维转置的分区，其他输入也须采用标准连续步幅或该分区支持的转置步幅。标准连续步幅的检查包含长度为 1 的维度。
- 每一维为正的静态整数。

<a id="readonly-slice-inputs"></a>

**只读连续切片的传参。** 如果调用方传入连续切片，已支持的四则运算、非原位 ReLU 和 SiLU、BF16 精确模式 GELU、`exp`、`sqrt`、`rsqrt` 及平方运算均可直接读取。每个直接读取该切片的分区内算子都须符合准入条件。算子原有的 dtype、参数和重载限制仍适用。归约、Softmax、RMSNorm、矩阵乘和可能返回输入别名的类型转换，均未开放直接读取非零偏移输入。[算子准入](../src/torch_tilelang/fx_ops.py)

例如，在通常按四个元素对齐的 Torch 分配上，`base[1:129] + base[8:136]` 的两个输入都是 128 个连续元素。第一个输入的有效地址偏移一个元素，内核使用标量访存。换成 `base[4:132] + base[8:136]`，两侧有效地址均为 `4 * element_size()` 字节的整数倍，形状也满足四路访存条件，可以使用四路向量。判断依据是切片首元素的 `data_ptr()`，存储偏移的单位是元素。两次加法各自产生独立输出。在 `ordered` 分区策略下，切片等未开放编译的视图及原位写入由 Torch 按原顺序执行。[真机用例](../tests/ascend/test_backend.py)

两条适配器都接收原始切片。真机测试分别检查内核输入指针、重叠切片的数值和输出的独立存储。[切片传参测试](../tests/ascend/test_backend.py)

<a id="readonly-matrix-transpose"></a>

**只读二维转置。** 非原位 ReLU 和加法可以接收形状为 `(M, N)`、步幅为 `(1, M)`、存储偏移为 0 的输入，M 和 N 均须大于 1。同一分区的 NPU 输入须按逻辑轴顺序线性存储；例如 `FRACTAL_NZ` 的矩阵即使报告相同步幅，底层也按块排列，交给 Torch 处理。加法沿用原有的标量、广播及重载规则。以下示例先在 Torch 中创建视图，再传给编译后的加法。

```python
import torch

base = torch.arange(12, device="npu", dtype=torch.float32).reshape(4, 3)
x = base.t()  # 形状 (3, 4)，步幅 (1, 3)
bias = torch.arange(4, device="npu", dtype=x.dtype)
add = torch.compile(torch.add, backend="tilelang", fullgraph=True, dynamic=False)
y = add(x, bias)
assert y[2, 1].item() == 6  # base[1, 2] + bias[1]
assert y.stride() == (4, 1)
```

运行器向两个原生适配器传入与 `x` 共享指针的紧凑视图，其形状为 `(4, 3)`。TIR 将逻辑读取 `x[i, j]` 改写为该视图的 `[j, i]`。输入无需复制，计算结果使用独立存储。在当前 NPU 上，ReLU 和加法的二维结果为行主序。CPU 注入测试及 Meta 推断按对应 eager 规则确定步幅，例如交换两个布局不同的加数可能改变 CPU 结果的步幅。[逐元素调度](../src/torch_tilelang/schedules/ascend/elementwise.py)

**在分区中返回共享视图。** 对两维均大于 1、零偏移的普通矩阵，`t()` 和交换两轴的 `transpose` 可以和后续计算一起进入分区。FX 导入器在 Relax 中标记 Torch 的视图语义，执行计划在原张量上创建视图。纯转置使用 `fx_to_relax` 和 `build_runner` 可执行零内核视图计划；在 `torch.compile` 中，只有视图的区域由 Torch 执行。若整图只有该区域，严格模式会报告没有受支持的分区。下例的分区有一个 ReLU 计算内核，两个返回值分别与输入共享存储、拥有独立存储。[执行计划](../src/torch_tilelang/runtime.py) · [两种分区策略的真机测试](../tests/ascend/test_backend.py)

```python
import torch

@torch.compile(backend="tilelang", fullgraph=True, dynamic=False)
def view_and_relu(x):
    view = x.t()
    return view, torch.relu(view)

x = torch.arange(12, device="npu", dtype=torch.float32).reshape(4, 3)
view, activated = view_and_relu(x)
view[2, 1] = 99
assert x[1, 2].item() == 99
assert activated[2, 1].item() == 5
```

**在图外检查 NPU 结果的步幅。** 当前环境中，如果在被编译的函数内对这些 ReLU 或加法的结果调用 `stride()` 或 `is_contiguous()`，Dynamo 可能在捕获 FX 图时按 Meta 布局提前计算该值。直接执行原 FX 图的后端 `lambda gm, inputs: gm.forward` 也能复现这种差异。示例中的 `y.stride()` 在编译调用返回后执行，读取的是实际 NPU 张量的步幅。

#### 4.5.2 FX → Relax

`fx_to_relax` 把分区转换为未调度的 Relax/TIR。[FX 导入器](../src/torch_tilelang/frontend.py)

1. 再次校验输入（`require_npu=False`），拒绝 forward hook；
2. 构造 `_AscendFXImporter`，扩展 `create_convert_map`：
   - 二维 `matmul/mm` 和同批次三维 `bmm` 使用 FP32 累加，并返回输入 dtype。
   - `sum/mean/amax/softmax`：fp32 归约与数值稳定 softmax；
   - 在 Ascend 上，FP16 或 BF16 张量与零维 FP32 张量执行 `add/sub/mul/div` 时先用 FP32 计算，再舍入到 PyTorch 的结果类型。CPU eager 的舍入时机可能不同。对于需要上述收窄的图，CPU 注入的参考运行器会在执行内核前拒绝这类图，原生后端只执行 NPU 输入。CPU 样例仍可用于导入随后在 NPU 上运行的图。
   - `pow`：仅支持常数指数 2；
   - `to/float/half/bfloat16/type_as`：仅 dtype 转换，不做布局/设备变更。
3. 检查显式 ATen 重载，为受支持的重载登记转换器。直接调用公开的 `fx_to_relax` 时，需先确认自定义函数目标。当前底层导入器可能把名为 `neg` 的自定义 Python 函数当作取负算子。
4. `importer.from_fx(...)` 生成 Relax 图，专用算子可直接产生 `call_tir`。
5. `LegalizeOps` 对 add/sub/mul/div 使用 `_legalize_binary`：**操作数含 0 标量常量时改用 `bb.call_te(topi.xxx)`**，防止 `x*0→0`、`x+0→x` 丢失 NaN/±0；
6. `AnnotateTIROpPattern` + `DeadCodeElimination`。

主示例生成 **3 个 `call_tir`**（add、relu、multiply），对应 `kernel_count = 3`。

#### 4.5.3 调度

`_compile_kernel` 调用 `schedule_primfunc`，依次尝试逐元素、专用 Softmax、通用归约、GEMM 调度。带有读对齐或转置缓冲区属性的内核如果逐元素规则匹配失败，会直接报调度错误。[调度分派](../src/torch_tilelang/schedules/ascend/schedule.py)

- **elementwise** 用于本例三个逐元素函数。
  - 检查静态紧凑缓冲区和输出写入块。对受支持的切片，传入指针指向切片首元素。
  - 内联 injective producer。对标准二维转置参数，`transform_layout` 同时交换物理参数形状和访问坐标。
  - 检查输出索引、输入访问边界和支持的标量表达式。
  - 低精度算术提升为 fp32 运算再 cast（`_LegalizeScalarArithmetic`）；
  - `relu` 将小于等于零的输入写为正零，并保留 NaN；
  - 决定向量宽度（`(7,65)` 末维 65 不满足 4 对齐 → **vector_width=1**）；
  - 生成 `blockIdx.x`（核）+ `SIMT_VF`（线程域）结构。
- **专用 Softmax**：连续、零偏移的 BF16 `[B,M,128]` 沿末轴归一化且输出 BF16 时使用单内核。[Softmax 调度](../src/torch_tilelang/schedules/ascend/softmax.py)
- **reduction**：支持末轴及三维输入的中间轴，sum/mean 使用 FP32 累加，max 显式处理 NaN 与全 `-inf`。一维 `mean(-1)` 返回标量时，当前调度可能拒绝 TVM 生成的终结块，导致整个分区回退。
- **gemm** 和 **batched_gemm** 共用 Cube 分块。三维 `bmm` 从输出块编号得到批次、行和列，分别读取该批次的两个输入。二维 GEMM 还可融合 bias、ReLU 和类型转换。[调度实现](../src/torch_tilelang/schedules/ascend/operators.py)

基线各规则都不匹配时会产生 `UnsupportedScheduleError`。默认配置下该分区回退，严格模式传播错误。

#### 4.5.4 kernel 编译

调度成功后，兼容层调用 TileLang 编译接口。[compile_kernel](../src/torch_tilelang/compat/tilelang.py)

```python
tilelang.compile(func, target=config.target, execution_backend=config.execution_backend, out_idx=[])
```

`out_idx=[]` 表示**输出缓冲由调用方提供**（Torch 负责分配）。

#### 4.5.5 执行计划

`TorchGraphRunner` 在构造时解析后端，检查 `main` 的输入与返回规格。执行器支持张量、嵌套元组、`relax.call_tir` 以及特定的 Torch 共享转置视图指令。[执行计划](../src/torch_tilelang/runtime.py)

1. 遍历 `main` 中可达的调用点，检查内核 ABI 为输入缓冲区后接输出缓冲区，收集输出规格和常量。
2. `_build_execution_plan` 把调用编成槽位操作，确定各调用需要的布局和对齐条件，并计算槽位最后一次使用的位置。
3. 按执行计划编译所需的内核变体。运行时常量通过 `source.to(device)` 装载，计算结果用 `torch.empty` 分配，转置视图共享源存储。

#### 4.5.6 数值校验

`validate_runner` 使用收到的实际输入校验当前分区。[基线与候选校验](../src/torch_tilelang/fusion.py)

- `no_grad` 下快照 eager 参考输出；
- 运行编译 runner；
- `_assert_outputs_close` 校验输出结构、dtype 容差、NaN、±0 符号位；
- 对含转置视图的图还检查输入与输出之间的存储共享关系，对转置输入或视图检查输出步幅与偏移。数值或输出契约不符时抛 `GraphValidationError`，默认配置让该分区执行 eager，`strict=True` 会传播错误。

**融合分支**：仅当 `fusion="profile"` 时，额外 `make_fusion_candidate`（FuseOps + FuseTIR）编译候选，并由 `select_fusion` 按“正确性 + 可重复设备加速 + 端到端不回退”选择 baseline 或 candidate。本例 `fusion="off"`，**不融合**。

### 4.6 阶段 5：执行

更新 `PartitionReport`（kernel_count、compiled、backend、融合决策）后执行所选运行器。缓存命中时直接进入 `_run_with_storage_formats`，复用本次调用的物理格式查询。[执行入口](../src/torch_tilelang/runtime.py)

1. 校验参数数量、类型、设备、形状、dtype、步幅、梯度和本执行计划允许的偏移与地址对齐条件。
2. `torch.npu.device(device)` 上下文；
3. 对输入 `record_stream`：自定义 FFI 启动绕过 Torch dispatcher，显式记录消费，防止外部输入被提前复用；
4. 按执行计划依次：分配新输出 → 启动 kernel → 释放 last-use 槽位；
5. 返回结果槽位。

**本例在缓存命中时每次前向启动 3 个内核**。首次调用还会额外执行一遍基线以校验结果。三个逐元素内核均为 1 核、128 线程、`tile_size=1024`，并用 `lane < 1024 && linear < 455` 做边界保护。

### 4.7 阶段 6：结果断言

`torch.testing.assert_close(compiled(x, bias), model(x, bias))`：

- 左：编译后端结果；
- 右：PyTorch eager 结果；
- 使用 PyTorch 默认容差。

---

## 5. 双后端（AscendC / PTO）

| 维度 | AscendC（default） | PTO |
| --- | --- | --- |
| target | `{"kind":"ascend","mcpu":"dav-3510"}` | `pto` |
| execution | `tvm_ffi` | `pto` |
| codegen | `target.build.tilelang_ascend` | `target.build.tilelang_pto_without_compile` |
| adapter | `TVMFFIKernelAdapter` | `PTOKernelAdapter` |
| 缓存 | TileLang 默认 | 支持磁盘缓存跨进程 reload（`tests/ascend/test_pto_cache.py`） |
| 调度 | 同一套 Ascend 调度 | 同一套，lowering 不同 |

通过命名后端编译时，显式 `options["target"]` 优先；省略时读取 `TILELANG_DEFAULT_TARGET`，缺省为 AscendC。使用 `make_backend(GraphConfig(...))` 时，配置对象已捕获其默认值，调用时传入的同名选项仍可覆盖。

---

## 6. 输入、数值与回退范围

### 6.1 图与输入

- 纯推理要求输入位于同一 NPU，形状静态。指定的逐元素算子可以读取非零偏移的连续切片，非原位 ReLU 和加法还可读取零偏移的标准二维转置输入。
- 仅 float16 / bfloat16 / float32；
- 进入 TileLang 的分区要求纯推理计算。有序策略可将写入、随机操作、`out=` 等边界留在原位置执行。整图和分区两种回退范围见下表。

### 6.2 数值语义

- 逐元素调度会为低精度浮点算术显式保留计算和舍入边界。归约使用 FP32 累加，按前端确定的输出 dtype 写回。
- 首次校验比较 NaN 和零的符号。同一签名的后续输入可能暴露新差异。在 Ascend 950PR 上，FP32 的 `y / torch.sqrt(x)` 用全 1 输入预热后，令 `x=1e-40`、`y=1`，两个后端都返回 `inf`，NPU eager 约为 `1e20`。对全为 `-0.0` 的 `(2,9,3)` 输入沿 `dim=1` 求和或均值，编译版得到 `+0.0`，eager 得到 `-0.0`。[归约测试中的符号位范围](../tests/ascend/test_backend.py) · [当前使用限制与复验方法](roadmap.zh.md#known-limits)
- 二元算子遇到零标量常量时，合法化步骤保留该操作数，以免代数化简改变 NaN 或零的符号。

### 6.3 内存与生命周期

- 计算内核的新输出和中间缓冲区由 Torch 分配，返回的视图可以与输入或中间张量共享存储。
- 执行计划按 last-use 释放槽位；
- 输入通过 `record_stream` 与当前 NPU stream 建立消费关系；
- 支持在另一 stream 上调用并保留旧输出（有对应测试）。

### 6.4 降级策略

| 场景 | 默认行为 | `strict=True` |
| --- | --- | --- |
| 目标或执行后端无法解析 | 预检报错 | 同左 |
| 保守策略发现不安全副作用，或任一策略找不到支持的分区 | 整图交回 Torch | 抛出异常 |
| 计划中的原生节点，图中还有可编译分区 | 按原图执行原生节点 | 同左 |
| 所选基线分区无法构建或数值校验不符 | 该分区执行原 FX 并记录原因 | 抛出异常 |
| 融合候选构建失败、校验不符、计时不可用或未达阈值 | 继续使用已编译基线，记录融合决策 | 同左 |
| 内核启动、设备同步或测量过程报告设备错误 | 传播设备异常 | 同左 |

---

## 7. 本例量化说明

| 指标 | 值 |
| --- | --- |
| 分区数 | 1 |
| Relax `call_tir` 数 | 3（add、relu、mul） |
| `kernel_count` | 3（`fusion="off"`） |
| 元素总数 | 7 × 65 = 455 |
| tiling | `tile_size=1024`，`num_tiles=1` |
| grid | `min(32, 1) = 1` 核 |
| threads | 128 |
| lane 循环 | `ceil(1024/(128×1)) = 8` |
| vector_width | 1（65 不整除 4） |
| 执行启动次数 | 稳态每次前向 3 次。首次签名在 `fusion="off"` 下另有 3 次基线校验启动，不含 eager 的设备任务 |

---

## 8. 运行前置条件与命令

### 前置条件

1. 已安装兼容的 `torch` + `torch_npu`；
2. 已安装**带 Ascend 后端**的 TileLang（`USE_ASCEND=ON`）及其 TVM/Relax；
3. 已安装本包（注册 entry point）：

```bash
python -m pip install --no-deps -e .
```

4. 已安装 CANN 与所选后端工具链（AscendC 的 bisheng；PTO 另需 PTODSL/ptoas）。

### 运行

```bash
# 主示例的全部六种组合，default 组使用 AscendC，pto 组显式指定 PTO
TILELANG_DEFAULT_TARGET=ascendc python examples/ascend/test_torch_compile.py

# 指定 AscendC，运行 default 参数组
TILELANG_DEFAULT_TARGET=ascendc python examples/ascend/test_torch_compile.py -m "not pto"

# 指定设备/dtype/seed
python examples/ascend/test_torch_compile.py --device npu:0 --dtype bfloat16 --seed 0
```

---

## 9. 常见失败与定位

| 现象 | 如何定位 |
| --- | --- |
| `InvalidBackend` | 在运行模型的解释器检查安装元数据及两个入口。[安装手册](install.zh.md) |
| `Ascend graph compilation is unavailable` 或 `requires native codegen` | 检查 TileLang 构建及对应目标的 codegen 注册。[resolve_graph_context](../src/torch_tilelang/compat/tilelang.py) |
| `Ascend graph inputs must …` | 核对设备、物理布局、形状及梯度状态。[输入契约](../src/torch_tilelang/frontend.py) · [布局检查](../src/torch_tilelang/layout.py) |
| `No Ascend graph schedule applies` | 在 `PartitionReport.fallback_reason` 查被拒绝的分区，然后查看对应调度族。[schedule_primfunc](../src/torch_tilelang/schedules/ascend/schedule.py) |
| `Graph contains mutation, aliases, or opaque effects` | 检查图中 hook、写入及未识别的调用，再核对所选分区策略。[make_backend](../src/torch_tilelang/backend.py) |
| 融合候选被拒绝 | 查看 `PartitionReport.fusion_decision.reason` 和可用的计时样本。[select_fusion](../src/torch_tilelang/fusion.py) |
| PTO 缓存未复用 | 核对两个进程的缓存目录、目标及工具链。[跨进程缓存测试](../tests/ascend/test_pto_cache.py) |

## 附录 A：关键代码索引

| 功能 | 源码与符号 |
| --- | --- |
| Dynamo 后端、分区与运行器缓存 | [backend.py](../src/torch_tilelang/backend.py) 的 `make_backend`、`_SupportedOperators`、`_CompiledPartition` |
| 有序分区、算子身份及输入布局 | [partition_in_order](../src/torch_tilelang/ordered.py) · [native_function_reason](../src/torch_tilelang/fx_ops.py) · [input_layout_reason](../src/torch_tilelang/layout.py) |
| FX → Relax | [frontend.py](../src/torch_tilelang/frontend.py) 的 `fx_to_relax`、`_AscendFXImporter` |
| 内核调度 | [分派](../src/torch_tilelang/schedules/ascend/schedule.py) · [逐元素](../src/torch_tilelang/schedules/ascend/elementwise.py) · [Softmax](../src/torch_tilelang/schedules/ascend/softmax.py) · [归约与 GEMM](../src/torch_tilelang/schedules/ascend/operators.py) |
| 编译、执行与验证 | [compile_kernel](../src/torch_tilelang/compat/tilelang.py) · [TorchGraphRunner](../src/torch_tilelang/runtime.py) · [validate_runner 与 select_fusion](../src/torch_tilelang/fusion.py) |

## 附录 B：术语

| 术语 | 含义 |
| --- | --- |
| Dynamo | PyTorch 图捕获前端 |
| FX GraphModule | Dynamo 产出的可分析图 |
| Partition（分区） | 按算子支持能力划出的子图，作为整体尝试编译；可包含多个 kernel，见第 4.4 节 |
| Relax | TVM 的图级 IR |
| PrimFunc / call_tir | 可调度 TIR 函数及其图级调用 |
| SIMT_VF | Ascend 向量/SIMT 执行域 |
| tvm_ffi / pto | 两种 kernel 执行适配后端 |
| epilogue | GEMM 输出后处理（bias/relu/cast） |
| fallback | 编译失败时回到 PyTorch eager |
