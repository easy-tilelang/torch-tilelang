# Ascend 后端编译流程走读

本文跟踪 `torch.relu(x + bias) * bias` 从 Dynamo 捕获到 NPU 执行的过程。第 4 节说明如何查看实际分区、内核调用和回退原因，第 8 节给出完整示例的运行命令。[示例源码](../examples/ascend/operators/test_torch_compile.py) · [安装手册](install.zh.md)

## 1. 阅读前准备

示例使用同一 NPU 上的静态浮点张量。运行时需要已注册的 `tilelang` Dynamo 后端，以及支持所选 AscendC 或 PTO 路径的 TileLang 构建。只跟读 FX、Relax 和调度代码时，可以使用 CPU 或 Meta 样例生成 IR。

### 一键查看编译诊断

在 `torch.compile` 中传入 `options={"debug": True}`，报告将写入当前工作目录下的 `torch_tilelang_debug`。也可以指定输出目录。

```python
compiled = torch.compile(
    model.eval(), backend="tilelang", dynamic=False,
    options={"debug": "./reports/example"},
)
with torch.inference_mode():
    output = compiled(*inputs)
```

第一次调用时，终端打印单图报告 `index.html` 和跨图索引 `graphs.html` 的路径。使用 `make_backend` 时可从 `run.graph_report.diagnostics_path` 获取单图入口。[整网示例](../README.md#如何判断优化是否有效)默认运行 Eager，传入 `--backend=tilelang --debug` 可生成对比报告。

`debug` 和 [`compare_native`](#native-comparison) 可以独立开启。`debug` 在选优完成后测量整张 FX 图相对 Eager 的性能，结果仅用于诊断。`compare_native` 让原生 Torch 参与分区选优，可能改变实际执行后端。

**从 msprof 反查 FX**　在浏览器打开根目录的 `graphs.html`，粘贴 Kernel 名称或末尾的 8 位 Hash。点击命中的 Kernel 可跳到分区内具体启动位置，点击“原始 FX”或“TIR”可查看代码。搜索还支持 Graph Hash、目录名、分区、模块路径和最终 Kernel 关联的 FX 节点。索引只收录最终执行计划，候选方案和回退原因见单图报告。拷贝到其他机器时保留根目录及子目录结构。

终端查询使用相同的匹配规则。省略查询词可列出报告，使用默认目录时可省略 `--root`。请将下例中的哈希或内核名替换为实际报告中的值。

```bash
python -m torch_tilelang.lookup d3e8373d --root ./reports/example
python -m torch_tilelang.lookup grouped_embedding_bag_d3e8373d_kernel --root ./reports/example
```

每次 Dynamo 提交图时创建 `graph-模块名-年月日-时分秒-GraphHash` 目录。名称来自根模块元数据，缺省为 `FX`。重名时追加序号。同一已编译图重复执行不会重复导出，分区重新编译时保留各版执行计划。

Graph Hash 取原始 FX 拓扑、算子、常用字面量和输入规格等信息的 SHA-256 前 8 位，完整摘要见 `report.json` 的 `graph_digest`。模型标签、时间、权重数值和融合策略不参与计算。该标识用于检索，不能证明两张图语义相同。捕获方式、设备或输入规格变化可能改变摘要。短 Hash 可能碰撞，同一 Kernel 也可能多次出现，查询会保留全部匹配项。跨图搜索只读取各图的 `summary.json`。

- **运行信息与算子耗时** 当一个已验证、可安全重放的 TileLang 分区覆盖整张 FX 图时，后端用同一批实际参数交替测量改写前的 PyTorch 计算和最终的 TileLang 计划。复用计划时不会重复计时。图中存在分区外的原生调用、多个分区、分区回退或实测选中 Torch 时，报告说明跳过整图对比的原因。没有计算内核、含动态索引检查、输入为非标准张量或带有自定义分派时也会跳过。
- **逐次启动与日志** `report.json` 的 `run` 保存整图与逐次启动的各轮毫秒样本。只有实测名称与启动顺序完全吻合才展示加速比和内核映射。同名内核按启动位置分开统计，融合内核只计一次。整图中位数由每轮累计值计算。页面中的「运行日志」与 `run.log` 对应，可搜索环境版本、编译事件、融合方案、内核、计时和失败原因。
- **分区融合与算子融合** 按分区和输入规格查看 FX 节点数、基线与最终方案的启动次数、融合组、选中策略和回退原因。点击融合组可查看同一次启动对应的算子、模块路径、调度后 TIR 和设备源码。多个 FX 调用对应同一启动也可能来自算子折叠。
- **编译阶段设备计算耗时** 对照原始 TileLang 基线与最终执行方案。基线已通过 Torch 参考校验，尚未参加融合选优。即使中途选中多个候选，基线也保持不变。每个分区取最近一次准备的规格，列出内核启动次数、每轮设备样本的中位数（μs）和加速比。合计为各分区中位数之和，加速比为两列合计之比。合计包括实测选用 Torch 的分区，排除分区外调用、主机开销和编译时间。
- **原始样本** `report.json` 的 `device_summary` 包含各分区和合计。调试模式为尚无样本的方案补测，基线与最终方案相同时只测一次。`versions[].device` 保存完整的毫秒样本或计时不可用的原因。若补测时内核启动或同步失败，报告在该版本的 `error` 中记录异常，页面显示失败原因，设备异常继续向上传播。任一分区缺少样本时，合计为 `null`。
- **FX 与分区断点** 展示 Dynamo 传给后端的节点、输入依赖、模块路径、源码栈和张量规格。模块路径和源码取决于 FX 元数据。点击 Kernel 名称可跳到对应启动位置。原生边界和编译回退分开记录。后端看不到 Dynamo 捕获前的代码或图间断点原因，排查图间中断可另开 `TORCH_LOGS=graph_breaks`。
- **执行计划** 原生方案胜出时，单图报告、跨图索引和命令行查询都按实测顺序展示每次启动的内核名称，保留重复启动和候选记录。原生内核关联所属分区的 FX 节点和模块，无法从计时数据确认的逐核节点对应关系、TIR 和缓冲区信息留空。选中 TileLang 时按启动顺序列出来源节点、实际符号、缓冲区 ABI、调度和 TIR。映射通过 FX 原始节点、导入时的 Relax 变量及融合前后数据依赖恢复。图中显式的共享存储视图单独列出。高维线性投影恢复输出形状时，来源节点归到投影内核。无法核对的映射保留为空。相同符号的多次启动分别展示。源码中相邻的算子未合并，并不能说明已尝试过该组合。
- **候选与调优记录** 可查看候选分组、失败的 PrimFunc、失败 IR、正确性与时间判定、缓存和最终选择。调优时间是分区测量结果，原始样本为毫秒，页面显示中位数微秒。通过收益阈值的方案可能在后续择优中被替换。未执行的候选没有测量值。
- **文件** 包括 `report.json`、原始及分区后的 FX 代码、各分区改写前后的 FX、基线与最终 Relax、融合前完整 IR 和调度前 IR。按启动编号保存的 `launch-*.tir.txt` 来自交给 TileLang 编译的调度后 PrimFunc，包含实际 global_symbol。对应的 `launch-*.asc` 或 `launch-*.py` 从最终选中的 AscendC 或 PTO 编译产物读取。无法获取源码时报告会显示原因，保留已有的 IR。下载离线报告时保留整个子目录以使用相对链接。

诊断默认关闭。开启后会增加文件写入、预热和重复测量的开销，补测结果不参与选优。报告可能包含本地路径、源码片段、形状及 IR 常量，分享前请检查内容。

## 2. 系统定位与架构

### 2.1 定位

`torch-tilelang` 是一个 **PyTorch `torch.compile` 第三方后端**：

- 对 Dynamo 图中选中的 FX 分区做 TVM Relax/TIR 转换。
- 对静态的纯推理分区应用 Ascend 逐元素、专用 Softmax、归约或矩阵乘调度，按算子检查输入布局。
- 复用 TileLang 为 AscendC 和 PTO 目标提供的编译、缓存与启动能力。
- 内核的中间张量和新输出由 Torch 分配和持有，转置视图与源张量共享存储。

### 2.2 分层

```
┌──────────────────────────────────────────────┐
│ 用户层   torch.compile(backend="tilelang")     │
├──────────────────────────────────────────────┤
│ 注册层   torch_dynamo_backends entry point     │
├──────────────────────────────────────────────┤
│ 后端层   backend.py（安全判定/分区/降级）        │
│ 算子准入 capabilities/（分区与导入共用）        │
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
| 后端入口 | `backend.py` | 配置解析、安全判定、有序分区、分区编译、降级、报告 |
| 有序分区 | [ordered.py](../src/torch_tilelang/ordered.py) | 按 FX 顺序组合相邻节点，记录原生边界 |
| FX 参数解析 | [fx_args.py](../src/torch_tilelang/fx_args.py)、[fx_ops.py](../src/torch_tilelang/fx_ops.py) | 识别调用目标，按重载绑定位置参数、关键字和别名 |
| 规格推导与算子准入 | [inference.py](../src/torch_tilelang/capabilities/inference.py)、[registry.py](../src/torch_tilelang/capabilities/registry.py) | 为下游推导逻辑形状和类型，分区和导入共用编译约束 |
| 前端 | `frontend.py` | FX→Relax 转换、数值语义修正、输入契约校验 |
| 调度 | `schedules/ascend/` | 调度族选择、SIMT/VF、归约、GEMM+epilogue |
| 运行时 | `runtime.py` | IR 校验、kernel 编译、执行计划、Torch 张量生命周期 |
| 融合 | `fusion.py` | FuseTIR 候选、数值校验、实测融合选择 |
| 兼容层 | `compat/tilelang.py` | 检查目标及代码生成能力，调用 TileLang 编译与缓存接口 |
| 计时 | `compat/profiler.py` | 计算内核耗时采集、区分测量不可用与设备错误 |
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
| 选项 default | `{}` |
| 选项 compare-native | `{"compare_native": True}`，开启[原生比较](#native-comparison) |
| 选项 pto | `{"target": "pto"}`，带 `pytest.mark.pto` |
| 用例数量 | 3 组选项 × 3 dtype = 9 |
| 断言 | `torch.testing.assert_close(compiled(x, bias), model(x, bias))` |

`fullgraph=True` 要求 Dynamo 完整捕获这个函数。后端仍可按原顺序保留由 Torch 执行的节点。

---

## 4. 端到端流程

### 4.1 阶段总览

| 阶段 | 触发点与产物 | 源码入口 |
| --- | --- | --- |
| 1 | pytest 创建输入并构造 `torch.compile` 包装函数 | [示例与 fixtures](../examples/ascend/conftest.py) |
| 2 | 首次调用包装函数时，Dynamo 捕获 FX 图，把图、示例输入及选项交给后端。TileLang 根据目标自动选择执行适配器 | [make_backend](../src/torch_tilelang/backend.py) |
| 3 | 后端在 FX 图中划出分区，返回带 `graph_report` 的可调用对象 | [分区与报告](../src/torch_tilelang/backend.py) |
| 4 | 分区首次收到实际输入时，转换 FX、调度并编译内核，校验后评估调度和融合候选。开启原生比较后再评估 Torch 方案 | [_CompiledPartition](../src/torch_tilelang/backend.py) |
| 5 | 按签名复用选中的执行方案，在当前 NPU 流上计算并返回 Torch 张量 | [TorchGraphRunner](../src/torch_tilelang/runtime.py) |
| 6 | 示例用 `torch.testing.assert_close` 比较编译版与 eager 结果 | [test_torch_compile](../examples/ascend/operators/test_torch_compile.py) |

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

Dynamo 通过 `options` 传递后端参数。直接用 `make_backend(GraphConfig(...))` 创建后端时，`options` 可覆盖同名字段，原配置保持不变。后端在解析目标前分离调试设置，确保报告目录不会影响调度和缓存。[后端工厂](../src/torch_tilelang/backend.py)

#### 4.3.2 配置对象

`GraphConfig` 与 `torch.compile` 的后端选项一一对应。[配置定义](../src/torch_tilelang/config.py)

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `target` | `TILELANG_DEFAULT_TARGET` 或 `{"kind":"ascend","mcpu":"dav-3510"}` | 编译目标，可用 `"ascendc"` 或 `"pto"` 选择后端 |
| `debug` | `False` | `True` 启用[整图性能对比和离线报告](#一键查看编译诊断)，也可指定目录字符串 |
| `compare_native` | `False` | 设为 `True` 时，[按分区比较 Torch 与 TileLang 的耗时](#native-comparison)并选择执行方案 |

#### 4.3.3 backend context 解析

选择后端只需设置 `target`。[`resolve_graph_context`](../src/torch_tilelang/compat/tilelang.py) 在分区前完成以下检查。

1. 从 JSON 或字符串读取目标类型，接受 `ascend`、`asc`、`ascendc`、`pto` 和 `auto`。将字面量 `"ascendc"` 映射到默认 JSON 目标。
2. 通过 `Target.list_kinds()` 和 `tl.TargetIsAscend` 检查当前 TileLang 构建是否支持 Ascend。
3. 调用 `create_backend_context(target)`，由 TileLang 自动选择执行适配器。
4. 确认解析后的目标类型为 `ascend`，代码生成模块为 `ascend` 或 `pto`，再检查[当前路径所需的代码生成函数](#compile-targets)。任一检查失败都会在编译前报错。

`resolved_config` 将解析后的目标写入不可变配置，供后续分区和内核编译使用。

### 4.4 阶段 3：图捕获、安全判定与分区

#### 分区是什么意思？

**分区就是把计算图中的算子分成若干组，让各组交给合适的执行方式处理。** 本仓库把支持的算子组成 TileLang 子图，其他算子由 Torch 在原位置执行，从而让同一张图混合使用两种执行方式。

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

分区之间传递 Torch Tensor，整个计算图按原有依赖执行。分区只对算子分组，输入张量保持完整。

**一个分区可以启动多个内核。** 本例的 `add → relu → mul` 在基线中启动三个内核。后端会尝试合并，候选通过调度、数值校验和设备耗时检查后才会被采用。

#### 代码中的分区流程

后端检查前向 hook，并将符合条件的标准 RMSNorm 模块展开为带权重输入的函数调用。[有序分区器](../src/torch_tilelang/ordered.py) 按 FX 顺序调用 [`check_node`](../src/torch_tilelang/capabilities/registry.py)，根据调用身份、参数、已知输入及输出信息检查[算子支持范围](architecture-v2.zh.html#operators)。

<a id="planning-facts"></a>

普通 `symbolic_trace` 图常缺少中间张量的元数据。分区器先为可信、无写入的调用[推导形状、类型和布局](../src/torch_tilelang/capabilities/inference.py)，再检查编译条件。即使调用留给 Torch，下游也能使用已知的输出规格。

例如，二维输入的 `x.to(torch.float32, copy=True).sum(0).relu()` 要求保留复制语义。分区器知道复制后仍是二维，因此能提前识别不支持的第 0 轴求和。Torch 负责复制和求和，ReLU 单独编译。分区器用临时 Meta 张量模拟这些操作，不复制或移动用户数据。

- **布局跟着实际读取位置走。** 对连续二维输入，`x[::2].relu() + bias` 中的隔行切片通常不连续。Torch 执行切片和 ReLU，加法可以读取 ReLU 新分配的连续结果。`x[1:]` 可以连续且带有偏移，调用 `.contiguous()` 后仍可能保留偏移。符合条件的逐元素算子可以直接读取它，求和则交给 Torch。复制是否消除间隔取决于原布局，默认 `clone()` 会保留稠密转置的步幅。若 NPU 上的实际结果与追踪得到的步幅不同，后端会在图副本上更新布局，沿受影响的视图和复制操作重新推导步幅、偏移。例如 `x.t().sin().permute(1, 0)` 中，NPU 上的 `sin` 返回行连续张量，后续换轴得到转置布局。
- **类型取决于执行环境。** 分区器优先读取 Dynamo 在算子所在混合精度上下文中记录的输出类型。普通 FX 缺少记录时，分区器和导入器共用 NPU autocast 规则。以 BF16 autocast 为例，未指定输出类型的 BF16 Softmax 会提升到 FP32，FP32 线性投影会降到 BF16。对 Softmax 和求和，作为 FX 输入传入的 `dtype=None` 与省略该参数遵循相同的混合精度规则。需要隐式转换的运算留在 Torch，后续 GELU 按转换后的类型判断能否编译。
- **设备转换仍由 Torch 执行。** 对 `x[::2].to(peer.device)`，分区器从已知操作数解析目标设备。同设备且未要求复制时保留原视图，确定发生跨设备传输时按复制结果推导布局。分区器也会读取已注册参数和缓冲区的设备信息，实际值在每次执行时读取。用张量指定目标的 `x.to(peer, True)`、`x.to(tensor=peer)` 和 `x.type_as(peer)` 共用这条规则。例如 CPU 上的 `x` 转到 NPU 上的 `peer` 所在设备时，Torch 执行传输和类型转换，后续 ReLU 可单独编译。[真机回归](../tests/ascend/test_planning_inference.py)
- **设备精度限制。** 部分 NPU 环境会把 `x.double()` 或 `x.to(torch.float64)` 的结果转为 FP32，FakeTensor 却记录为 FP64。后端在图副本中清除受影响的 FP64 提示，按可编译的 FP32 情况规划下游。显式指定设备、按另一张量转换或输入本身为 FP64 时不做这种类型替换。运行时若得到真正的 FP64 张量，分区输入校验仍会拒绝编译。[真机分区测试](../tests/ascend/test_capability_execution.py)

检查通过的相邻节点可以组成分区。原生调用、写入和只含视图或类型转换的区域留在原位置执行。分区器会在这些位置恢复原始 FX 调用及其参数。例如混合精度下由 Torch 执行的 `a.bmm(b.transpose(-1, -2))` 仍调用 `a.bmm`，只有编译分区能使用转置折叠后的形式。转置需要物化为拷贝时，拷贝必须和读取它的矩阵乘法在同一分区，避免跨分区传递的视图失去共享存储关系。若到导入时才发现实际操作数超出支持范围，运行器会用 Torch 执行整个分区，保留原有分区边界。详见[准入与复核](architecture-v2.zh.html#operator-registry)。

<a id="partition-report"></a>

下面的片段用 `sin` 演示图已完整捕获、其中仍有原生节点时的诊断结果。这样可以查看分区边界及其原因，不需要手写后端回调。[报告结构](../src/torch_tilelang/backend.py)

```python
import torch

def model(x, bias, scale):
    return torch.sin(torch.relu(x + bias)) * scale

x = torch.ones((7, 65), device="npu")
bias = torch.ones(65, device="npu")
scale = torch.full_like(bias, 2)
compiled = torch.compile(
    model, backend="tilelang", dynamic=False, fullgraph=True,
    options={"target": "ascendc", "debug": True},
)
torch.testing.assert_close(compiled(x, bias, scale), model(x, bias, scale))
```

本例的 `index.html` 会显示一个 `sin` 原生节点和两个分区。第一个分区根据选优结果启动 1 或 2 个内核，第二个分区启动 1 个内核。报告保留分区内部的设备计时，跳过带原生调用的整图重放。打开同目录下的 `report.json`，可通过 `native_nodes` 查阅原生节点及原因，通过 `partitions` 查看各分区的输入规格、内核和融合决策。

使用 `make_backend` 时，还可从 `run.graph_report.partitions` 读取各分区的 `target_backend`、`execution_backend` 和调用次数。按上例的默认选优设置执行一次，两个分区均有 `compiled_calls == 1`、`native_calls == 0`、`fallback_calls == 0`。分区外的 `sin` 不计入分区调用次数。`kernel_count` 只统计选中方案每次执行的启动次数，首次选优可能编译更多候选内核。

直接向 `make_backend` 提供已有 FX 图时，运行器在执行前核对图引用的属性、子模块、已折入图中的选项和前向 hook。原位更新 buffer 的值时仍可复用计划。替换根模块的 buffer、修改 ReLU 的 `inplace` 或新加局部 hook 时，执行当前原图并在报告中记录原因。还原这些状态后可以继续复用。要按新状态编译或更改 FX 图结构，需重新构造运行器。[状态回归测试](../tests/unit/test_fx_state.py)

回到第 3 节的主示例，`add → relu → mul` 三节点全部受支持且相邻，形成 **1 个分区**。

### 4.5 阶段 4：首次调用的编译流程

<a id="partition-plans"></a>

调用 `compiled(x, bias)` 时，`_CompiledPartition.forward` 查找可复用的分区执行计划。[运行器选择](../src/torch_tilelang/backend.py)

1. `_signature` 记录梯度状态、计算设备上的 autocast 目标类型（关闭时为 `None`）以及各输入的形状、类型、设备、步幅、偏移是否为零、地址对齐类别、物理存储是否线性、负视图标记与 `requires_grad`。只改变非零切片起点且对齐类别相同时，可以复用运行器。
2. 每个分区按最近访问顺序保留最多 16 个计划，涵盖 TileLang、实测胜出的 Torch 以及能力回退。查找时还要匹配计划依赖的矩阵精度模式和视图分派。准备成功后才替换原计划或淘汰最久未用的计划。稳定命中时复用本次签名检查得到的存储格式，下次调用重新查询。内核报告随计划复用。
3. [设备计时](#selection-timing)遇到可重试的故障时保留已校验方案，下一次相同规格调用重新准备。连续失败时每隔 2、4、8、16、32 次匹配重试，之后间隔保持 32 次。各规格独立计数。到期时若检测到外部采集，等采集结束后的首次匹配再重试。
4. 显式视图依赖按 FX 输入记录，即使视图只用于指定类型、在编译中被消除，也要检查该输入的自定义分派。隐式展平按运行器实际依赖的输入检查。其他输入上无关的视图方法不阻止命中。恢复标准分派后可复用普通计划。[分派用例](../tests/unit/test_dispatch_reuse.py)
5. 复用时，`PartitionReport` 显示当前计划的内核、后端和决策，三类调用次数继续累加。离线诊断记录每次准备的版本，命中已有计划时不重复导出。动态索引仍在每次执行时检查。[缓存测试](../tests/unit/test_partition_cache.py) · [真机回归](../tests/ascend/test_partition_reuse.py)

基线准备包括输入校验、FX 导入、执行计划构建、内核编译及对照 eager 的首轮校验。

<a id="zero-kernel-plan"></a>

**优化后没有计算内核时。** 普通 FX 图中的 `x.to(y.relu().dtype)` 只需要 ReLU 结果的类型。导入后可以消去 ReLU。若两个输入类型相同，转换也会消去，结果仍是 `x` 本身。这样的分区仍须通过首轮校验，之后按执行计划返回原张量或共享存储的视图，并在每次调用时执行保留下来的索引范围检查。后端跳过融合和计时，报告中 `compiled=True`、`kernel_count=0`，调用计入 `compiled_calls`。输入类型变化时按新签名查找计划，未命中才重新准备。[真机回归测试](../tests/ascend/test_capability_execution.py)

<a id="input-contract"></a>

#### 4.5.1 输入契约校验

[`validate_inputs`](../src/torch_tilelang/frontend.py) 检查分区输入，具体算子还会限制类型、形状和布局。

- 输入列表非空，每个输入都是张量，各维为正的静态整数。启用梯度时，输入不能要求梯度。
- 浮点输入支持 `float16`、`bfloat16` 和 `float32`，须在同一 NPU 上。离线转换允许使用 CPU 或 Meta 样例。
- 对 `linear`、`mm`、`matmul`、`bmm` 和 `addmm`，若 FX 记录的输出类型与操作数不同，后端将该运算留给 Torch。例如在 BF16 autocast 下，FP32 的 `F.linear(x, w) + residual` 需要先舍入操作数及线性层结果，再与 FP32 残差相加。即使最终输出为 FP32，也要保留这些舍入。直接调用 `fx_to_relax` 时，若需要隐式转换或在 autocast 下无法确认操作数类型，导入会抛出 `UnsupportedGraphError`。[精度准入测试](../tests/unit/test_gemm_precision.py)
- HF32 开关不改变图分区。构建执行计划时，若上述矩阵运算本身为 FP32（包括分区内部转为 FP32 的情况），且 `torch.npu.matmul.allow_hf32=True`，后端将所在分区交给 Torch。若显式设置了 `torch.npu.matmul.cube_math_type`，该选项优先，只有 `KEEP_DTYPE` 允许按普通 FP32 编译。即使首次调用就启用了 HF32，恢复兼容模式后，同一张图也会自动重建该分区的编译计划。切换 HF32 不影响其他独立分区的复用，包括使用 FP32 累加的 FP16、BF16 矩阵乘。
- 成对索引和 EmbeddingBag 的索引、偏移向量可用 `int32` 或 `int64`。`TorchGraphRunner` 在内核读取时才将主机向量复制到计算设备。同一次调用内复用该副本，图若同时返回原向量或其视图，仍保留 CPU 设备和共享存储关系。
- 直接传给内核的 NPU 张量须按逻辑轴顺序线性存储。使用 `FRACTAL_NZ` 权重的矩阵乘由 Torch 执行。
- 输入不能带有延迟取负标记。常规输入须连续。读取非零偏移切片或标准二维转置的分区，其他输入也须采用标准连续步幅或该分区支持的转置步幅。标准连续步幅的检查包含长度为 1 的维度。

<a id="readonly-slice-inputs"></a>

**只读连续切片的传参。** 如果调用方传入连续切片，已支持的四则运算、非原位 ReLU 和 SiLU、BF16 精确模式 GELU、`exp`、`sqrt`、`rsqrt` 及平方运算均可直接读取。每个直接读取该切片的分区内算子都须符合准入条件。算子原有的 dtype、参数和重载限制仍适用。归约、Softmax、RMSNorm、矩阵乘和可能返回输入别名的类型转换，均未开放直接读取非零偏移输入。[算子准入](../src/torch_tilelang/fx_ops.py)

例如，在通常按四个元素对齐的 Torch 分配上，`base[1:129] + base[8:136]` 的两个输入都是 128 个连续元素。第一个输入的有效地址偏移一个元素，内核使用标量访存。换成 `base[4:132] + base[8:136]`，两侧有效地址均为 `4 * element_size()` 字节的整数倍，形状也满足四路访存条件，可以使用四路向量。判断依据是切片首元素的 `data_ptr()`，存储偏移的单位是元素。两次加法各自产生独立输出。切片等未开放编译的视图及原位写入由 Torch 按原顺序执行。[真机用例](../tests/ascend/test_backend.py)

运行器将原始切片传给内核。真机测试在两个编译目标下分别检查内核输入指针、重叠切片的数值和输出的独立存储。[切片传参测试](../tests/ascend/test_backend.py)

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

运行器向内核传入与 `x` 共享指针的紧凑视图，其形状为 `(4, 3)`。TIR 将逻辑读取 `x[i, j]` 改写为该视图的 `[j, i]`。输入无需复制，计算结果使用独立存储。在当前 NPU 上，ReLU 和加法的二维结果为行主序。CPU 注入测试及 Meta 推断按对应 eager 规则确定步幅，例如交换两个布局不同的加数可能改变 CPU 结果的步幅。[逐元素调度](../src/torch_tilelang/schedules/ascend/elementwise.py)

**在分区中返回共享视图。** 对两维均大于 1、零偏移的普通矩阵，`t()` 和交换两轴的 `transpose` 可以和后续计算一起进入分区。FX 导入器在 Relax 中标记 Torch 的视图语义，执行计划在原张量上创建视图。纯转置使用 `fx_to_relax` 和 `build_runner` 可执行零内核视图计划；在 `torch.compile` 中，只有视图的区域由 Torch 执行。若整图只有该区域，后端会记录没有受支持的分区。下例的分区有一个 ReLU 计算内核，两个返回值分别与输入共享存储、拥有独立存储。[执行计划](../src/torch_tilelang/runtime.py) · [有序分区真机测试](../tests/ascend/test_backend.py)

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

基线和 FX 改写候选通过 [`import_partition`](../src/torch_tilelang/frontend.py) 导入。导入器用实际输入和中间值的类型、形状复核算子约束。若此时确认超出支持范围，基线分区执行原始 FX，改写候选则被放弃。单独调用 `fx_to_relax` 可表达更广的离线 IR，例如带批次广播的 `matmul`。成功导入 IR 不保证存在可用的 Ascend 调度。

1. 再次校验输入（`require_npu=False`），拒绝 forward hook；
2. 构造 `_AscendFXImporter`，扩展 `create_convert_map`：
   - 二维 `matmul/mm` 和同批次三维 `bmm` 使用 FP32 累加，并返回输入 dtype。
   - `F.linear` 用 FP32 累加并加上可选偏置，随后转回输入类型。即使下游紧接 `.float()`，也会保留 Linear 输出的舍入和溢出语义。二维及以上的紧凑无偏置输入 `[...,K]` 与同类型权重 `[N,K]` 在 `K > 1` 时，矩阵乘直接读取原权重，无需单独转置。三维及以上输入还会用共享存储的视图合并前导维度，计算后直接用内核分配的存储返回形状为 `[...,N]` 的独立结果。在 `torch.no_grad()` 下可以对该结果调用 `detach_()`，后续显式的 `view` 仍与它共享存储。支持 FP16、BF16、FP32，沿用矩阵规模、搬运跨度及精度检查。三维及以上仅适用无偏置投影，K 为 1 时保留原生执行，避免改变零的符号。[高维线性投影测试](../tests/ascend/test_batched_linear_kernel.py)
   - 同类型浮点张量的 `torch.cat` 解析位置参数、`dim` 和别名 `axis`，缺省时沿第 0 维拼接。若静态紧凑输入均为 FP16 或均为 BF16，拼接后立即转为 FP32，可在同一个内核中按段读取、转换并写回。其他类型组合或额外变换不走此候选。[拼接测试](../tests/ascend/test_concat_cast.py)
   - 张量索引支持三维输入的 `x[:, i, j]`，其中 `i` 和 `j` 是等长的一维整数向量。后端将 `x[0]` 这类张量整数索引留给 Torch。直接导入不支持的索引时抛出 `UnsupportedGraphError`。
   - 单表 `embedding_bag` 支持无填充、无逐样本权重的求和模式。按偏移分段，用 FP32 累加，最后一次性转回表的类型。按当前 Ascend 求和语义，`include_last_offset=True` 时袋数为偏移数减一，末袋读至索引向量末尾，即使末偏移小于索引总数。CPU eager 在这种情况下可能提前截断。[真机测试](../tests/ascend/test_embedding_bag_execution.py)
   - `torch.addmm`、`Tensor.addmm` 和 `aten.addmm.default` 使用相同的参数规则。矩阵与可广播的偏置均为 FP32、`alpha=1`、`beta` 为 0 或 1 时，后端可将其转换为矩阵乘和可选的偏置加法。`beta=0` 时仍校验偏置形状和类型，但不读取其数值，避免传播 NaN。
   - `addmm` 的其他缩放、显式输出类型和写入输出缓冲区的调用由 PyTorch 执行。`alpha=0, beta=1` 时必须广播并返回独立结果，直接返回偏置会导致后续原位写污染输入。较小的非零系数在 Ascend 原生操作与分步乘法中也可能产生不同结果。直接调用 `fx_to_relax` 遇到这些调用会抛出 `UnsupportedGraphError`。
   - 对 `torch.bmm(x, y.transpose(1, 2))` 及等价的 `transpose(-1, -2)` 写法，若连续的三维右操作数只在紧随其后的 BMM 中使用该转置，且收缩维度大于 1，后端可将最后两维的转置折入 `bmm_nt`。该内核直接读取 `y[b, j, k]`，无需转置拷贝。分区报告保留被折叠的 FX 节点。
   - 对普通 `view` 和 `reshape`，后端按实际重载和参数绑定判断能否共享存储。输入连续、存储偏移为零且类型、元素数不变时，运行器只更新形状。每次重新编译都按当前输入解析 `-1`。回退时，`view` 仍要求布局兼容，`reshape` 必要时可以复制。
   - `view_copy` 要求独立存储，`out=` 要写入指定缓冲区，`view(dtype)` 重新解释类型，`_unsafe_view` 与源张量使用不同的版本计数器。这些调用由 PyTorch 执行。直接调用 `fx_to_relax` 时，不支持的存储语义会触发 `UnsupportedGraphError`。
   - `sum/mean/amax` 采用 FP32 归约。分区和导入共用[参数绑定](../src/torch_tilelang/fx_ops.py)，Python 函数和张量方法接受 `axis`、`keepdims` 别名，空维度列表表示归约所有轴。ATen 按所选重载绑定。`torch.softmax` 和 `Tensor.softmax` 也可用 `axis` 指定归一化轴。
   - 在 Ascend 上，FP16 或 BF16 张量与零维 FP32 张量执行 `add/sub/mul/div` 时先用 FP32 计算，再舍入到 PyTorch 的结果类型。CPU eager 的舍入时机可能不同。对于需要上述收窄的图，CPU 注入的参考运行器会在执行内核前拒绝这类图，原生后端只执行 NPU 输入。CPU 样例仍可用于导入随后在 NPU 上运行的图。
   - `pow`：仅支持常数指数 2；
   - `to/float/half/bfloat16/type_as` 只支持保持设备和布局的浮点转换。可用重载及关键字写法见[算子支持表](architecture-v2.zh.html#operators)。
3. 核对函数身份和显式 ATen 重载，为受支持的重载登记转换器。直接调用 `fx_to_relax` 会拒绝与内置算子同名的外部函数、原位写入，以及无法保留复制或共享存储语义的 `clone`、`flatten`、`permute` 等调用。
   - 模块须使用标准 `forward`。依赖训练态随机采样的 Dropout 和会更新运行统计量的归一化模块不能直接导入。非原位 Dropout 在评估模式且概率为合法静态值时保留输入对象。
4. `importer.from_fx(...)` 生成 Relax 图，专用算子可直接产生 `call_tir`。导入器逐个核对有 FX 元数据的张量运算与对应 Relax 结果的类型和静态形状。按新输入形状重新特化时跳过已过期的形状信息。若这些检查发现不支持的输入或输出规格，导入器抛出 `UnsupportedGraphError`，图后端将该分区交给 Torch 执行。
   - 例如，NPU autocast 下的 BF16 输入执行 `x.sum(1).view(-1).float()` 时，求和应返回 FP32。若中间结果已舍入为 BF16，末尾的 `.float()` 无法恢复精度。即使预热输入全为零，导入阶段也能拒绝这条执行计划。
   - NPU autocast 开启时，导入器还会按当前上下文检查未指定输出类型的求和、Softmax 及需要 FP32 的逐元素计算，覆盖直接传入的无类型标注 FX 图。显式指定 `dtype`、显式转换和合法的混合类型提升仍按 Torch 的结果类型检查。[真机回归测试](../tests/ascend/test_backend.py)
   - `build_runner` 返回的固定计划在执行前复核图中记录的 NPU autocast 和 FP32 矩阵精度条件，包括从 CPU 样例离线导入的图。即使矩阵运算被改写为乘法或融合为索引点积，仍保留源运算的精度要求。若当前模式不兼容，固定计划和直接传入 NPU 样例的导入都会抛出 `UnsupportedGraphError`。恢复兼容模式后可继续使用原固定计划。
5. `LegalizeOps` 对 add/sub/mul/div 使用 `_legalize_binary`：**操作数含 0 标量常量时改用 `bb.call_te(topi.xxx)`**，防止 `x*0→0`、`x+0→x` 丢失 NaN/±0；
6. `AnnotateTIROpPattern` 标注计算模式。执行 `DeadCodeElimination` 时保留被删除计算的动态索引检查。例如 `type_as` 只需要索引结果的类型，`addmm(beta=0)` 不读取偏置的值，但上游索引越界仍须报错。若被删除的检查无法追溯到分区输入，则拒绝该转换。

主示例的基线包含 **3 个 `call_tir`**（add、relu、multiply）。最终内核数取决于后续融合选优。

#### 4.5.3 调度

`_compile_kernel` 调用 [`schedule_primfunc`](../src/torch_tilelang/schedules/ascend/schedule.py)。标记为分组 EmbeddingBag、Indexed Dot 或交替归一化的函数只走对应的专用调度，标记冲突或计算不匹配会报错。其余函数先尝试逐元素调度，带读对齐或转置缓冲区属性的函数必须在这一步匹配。其他函数再依次尝试拼接、单表 EmbeddingBag、成对索引、重排、Softmax、通用归约、GEMM 以及归约后处理和前处理。

- **elementwise** 用于本例三个逐元素函数。
  - 检查静态紧凑缓冲区和输出写入块。对受支持的切片，传入指针指向切片首元素。
  - 内联 injective producer。对标准二维转置参数，`transform_layout` 同时交换物理参数形状和访问坐标。
  - 检查输出索引、输入访问边界和支持的标量表达式。逐元素、归约和矩阵乘调度在内联或重建前拒绝无法保留条件的带谓词读写。
  - 对融合后可能相消的浮点减法，保留中间值的舍入与非有限值传播。对独立 FP32 乘法后接加减的逐元素表达式，在 AscendC 上禁止乘加收缩。[数值回归测试](../tests/ascend/test_numeric_semantics.py)
  - 低精度算术提升为 fp32 运算再 cast（`_LegalizeScalarArithmetic`）；
  - `relu` 将小于等于零的输入写为正零，并保留 NaN；
  - 决定向量宽度（`(7,65)` 末维 65 不满足 4 对齐 → **vector_width=1**）；
  - [自动分块](../src/torch_tilelang/schedules/ascend/elementwise.py) 结合输出元素数和设备向量核数确定并行度。设备信息未知时使用 32 核预算。普通计算每块 1024 个元素，单块用 128 线程，多块用 256 线程。整块输入优先在最少轮数内均分任务。如果只有多一轮才能均分，默认保留全部可用核，另将均分方案作为候选。显式指定的内部调度配置保留原值。
  - 若内联、精度处理后的表达式中浮点加减乘除和函数调用合计至少 8 个，且每核 256 线程一轮能覆盖所有元素，则每线程只算一个值。从 64、128、256 中选能覆盖输出的最小线程数。每核 256 线程需要 2 至 4 轮时，同一表达式还可比较每块 256 个元素和每块 1024 个元素的方案。若运算数达到轮数的 8 倍，优先使用小块分摊计算，否则优先使用大块。两种方案仍须通过原有的对齐和访问检查。[调度测试](../tests/ascend/test_schedule.py)
  - 生成 `blockIdx.x`（核）+ `SIMT_VF`（线程域）结构。
- **专用 Softmax**：连续、零偏移的三维输入沿末轴归一化且输入输出同类型时，BF16 宽度 128、FP32 宽度 128、256、512 或 1024 可使用单内核。其他受支持的形状、轴或类型组合沿用分解路径。[Softmax 调度](../src/torch_tilelang/schedules/ascend/softmax.py)
- **reduction** 中的 sum/mean 使用 FP32 累加，max 显式处理 NaN 与全 `-inf`。可编译的归约轴和标量输出限制见[算子支持表](architecture-v2.zh.html#operators)。
  - 对紧凑的 `[B,R,C]`，当 `2 ≤ R ≤ 8` 且 `C ≥ 32` 时，中间轴求和与均值让相邻线程读取相邻列，每个线程用平衡加法树对一列求和。四维及以上的紧凑浮点输入也支持沿倒数第二轴求和，可保留或移除该维。不限制末轴列数。归约长度为 1 时复制到独立输出，长度为 2 到 8 时逐列求和。只有一列时，归约轴连续，每轮将相邻元素配对相加，落单的尾项留到下一轮。多列时，按归约轴下标的奇偶递归分组求和。交替归一化的短轴求和也按这两种步长选择加法顺序。更长的轴使用通用分块归约，全负零输入可能得到正零。[短轴求和测试](../tests/ascend/test_penultimate_sum.py)
  - 框架自动对 `(values.float() * weights).sum(dim=-2)` 尝试融合。紧凑输入为三维及以上的 `[...,R,C]`，要求 `2 ≤ R ≤ 8`、`C ≥ 32`，权重须为 FP32 `[...,R,1]` 且前导维完全相同。输出为 FP32，支持保留归约维。后续降精度转换单独执行。调度检查广播索引和完整求和域。该候选在 AscendC 上关闭乘加收缩，保留各项乘积的 FP32 舍入。若工具链不支持相应编译选项，候选编译失败时保留已验证方案。[加权求和测试](../tests/ascend/test_fused_reduction.py) · [高维输入](../tests/ascend/test_penultimate_weighted_sum.py)
  - 对三维及以上紧凑 FP32 输入，后端可将 `x = x / (x.sum(dim, keepdim=True) + eps)` 沿最后两轴交替执行的连续步骤合成一个内核。每个线程在本地保存一整个小矩阵，按原顺序更新，最后写回。末两维各为 2 到 8，乘积不超过 32。每组 2 到 64 步，要求使用相同的正标量偏移，其值在 FP32 正规数范围内，组内中间结果没有其他消费者。前端核对依赖并按实际输入秩统一正负轴号。连续两步沿同一轴归一化时，从第二步开始新组。例如三维输入的 `(-1, -2, 1, 2)` 会分成两个两步组。调度器复核完整计算与缓冲区布局。候选须通过数值校验和性能选优，不满足要求时保留已有方案。报告以 `alternating_normalization(步数)` 标记该候选。[计算定义](../src/torch_tilelang/ops/normalization.py) · [真机测试](../tests/ascend/test_normalization_kernel.py)
- **gemm** 和 **batched_gemm** 通常使用 Cube 分块。无后处理的二维 FP32 矩阵乘法在输出仅一列且 `128 ≤ K ≤ 16384` 时，改由每行一个 SIMT 点积计算。线程先将收缩轴前后两半的乘积配对相加，再做并行归约。三维 `bmm` 从输出块编号得到批次、行和列，分别读取该批次的两个输入。二维 GEMM 还可融合 bias、ReLU 和类型转换。[调度实现](../src/torch_tilelang/schedules/ascend/operators.py)
  - 仅 Cube 路径在 M、N、K 任一维度不是 16 的倍数时依赖 TileLang 的 `AscendInsertOOBPadding`。缺少该能力时，调度器拒绝对应的 Cube 尾块并报告调度错误。单列 SIMT 点积不依赖这项能力。[调度测试](../tests/ascend/test_operators.py)
  - TileLang 在生成 GM 到 L1 的搬运指令时用有符号 32 位整数计算行跨度。每个稠密输入的物理末维乘以该输入的元素字节数必须小于 `2**31`。FP32 一行最多 536,870,911 个元素，FP16 和 BF16 最多 1,073,741,823 个元素。右矩阵以 `[K, N]` 存储时取 N，以 `[N, K]` 存储时取 K。批次数和 FP32 累加器不参与这项计算。
  - 分区器在布局已知时提前检查，超限的操作交给 PyTorch。调度器还会检查实际 TIR 输入缓冲区。收缩维度为 1 时，只有转换成逐元素乘法的 `bmm` 和二维 FP16 `mm/matmul` 跳过这项检查。[边界测试](../tests/unit/test_gemm_dma.py)

基线调度规则均不匹配时抛出 `UnsupportedScheduleError`。可通过调试报告查看失败的 PrimFunc 和对应 IR。

#### 4.5.4 kernel 编译

调度成功后，兼容层调用 TileLang 编译接口。[compile_kernel](../src/torch_tilelang/compat/tilelang.py)

```python
func = named_primfunc(func, config)
tilelang.compile(func, target=config.target, out_idx=[])
```

编译时，TileLang 也根据 `target` 自动选择执行适配器。`out_idx=[]` 表示**输出缓冲由调用方提供**（Torch 负责分配）。

编译前，`named_primfunc` 为调度后的 PrimFunc 设置 `global_symbol`。例如，msprof 中的 `relu_1234abcd_kernel` 包含算子语义、8 位十六进制 ID 和设备端后缀。ID 取 SHA-256 的前 32 位，输入为解析后的目标和去掉原符号的调度后 IR。FX 节点名、分区序号和调用次序不参与计算。短 ID 有碰撞可能，仅用于定位，编译缓存和内核复用仍使用各自的完整判据。

首次执行后，读取 `run.graph_report.partitions`。每个分区的 `node_names` 和 `targets` 标识 FX 边界，`kernels` 按最终方案的启动顺序列出 `name`、`kernel_id`、`buffer_shapes` 和 `buffer_dtypes`。缓冲区按物理参数顺序排列，包含输出。融合、视图和重复调用都会影响对应关系，请按分区和启动顺序核对，避免把节点与内核逐项配对。实测选择 Torch 或回退的分区没有 TileLang 启动记录。

#### 4.5.5 执行计划

`TorchGraphRunner` 在构造时解析编译目标，检查 `main` 的输入与返回规格。编译内核时，运行器核对内核的代码生成模块与分区目标是否一致，并从内核上下文读取实际执行适配器。执行器支持张量、嵌套元组、`relax.call_tir` 以及 Torch 的转置视图、形状视图和内核输出形状恢复指令。[执行计划](../src/torch_tilelang/runtime.py)

1. 遍历 `main` 中可达的调用点，检查内核 ABI 为输入缓冲区后接输出缓冲区，收集输出规格和常量。
2. `_build_execution_plan` 把调用编成槽位操作，确定各调用需要的布局和对齐条件，并计算槽位最后一次使用的位置。
3. 按执行计划编译所需的内核变体。运行时常量通过 `source.to(device)` 装载，计算结果用 `torch.empty` 分配。视图共享源存储，恢复输出形状的指令只接受新分配的内核结果。

[动态检查](../src/torch_tilelang/guards.py)随每次调用读取当前索引和偏移值，包括复用同一张量且原位更新的情况。成对索引允许各轴范围内的负下标，越界抛出 `IndexError`。单表和分组 EmbeddingBag 要求每个索引在对应表的非负行号范围内，偏移从零开始、非递减且不超过索引总数，违反时抛出 `RuntimeError`。在 NPU 上检查这些向量需要主机同步，普通计算分区不做这项同步。

#### 4.5.6 分区参考与输出校验

[分区参考](../src/torch_tilelang/fx_reference.py) 在改写前为工作图的节点记录来源序号。分区器完成切分后，框架按照各分区实际的输入和输出顺序，从原始 FX 图复制分区内的纯计算，生成独立的 Torch 参考。编译使用改写后的图，数值验证、原生计时、选中 Torch 后的实际执行和分区回退都使用这份参考。

- 单节点改写保留来源。多个调用折叠为一个节点时，用 `record_collapse` 声明原计算顺序和等价的结果。例如 `bmm_nt` 的参考保留原始转置与 BMM，ATen EmbeddingBag 的参考保留元组和所有主输出投影。
- 跨分区的值由当前调用传入。参考不会递归执行分区外的写入、随机算子或其他生产者。若来源不完整或包含不可重放的操作，框架在执行前报错。

[基线与候选校验](../src/torch_tilelang/fusion.py) 使用当前签名的实际输入。基线首次准备、逐元素调度候选、融合候选、水平调优以及水平调度参数缓存命中后的复验共用 `validate_runner`。

1. 在 `no_grad` 下运行参考和候选。有运行时索引检查的执行器先运行，避免非法索引先到达参考算子。
2. 克隆参考值前记录输出步长、存储偏移和共享存储关系。验证同时覆盖输入与输出、输出与输出之间的共享关系，即使两边都没有视图标记。
3. 比较输出结构、形状、dtype、步长、存储偏移、数值容差、NaN、零的符号位和共享存储关系。基线不符时抛出 `GraphValidationError`。错误候选不参与测速。设备执行异常直接传播。

同一签名下复用已完成选优的方案时不重跑参考。首次校验不能保证后续输入值合法，也不能替代数据相关的运行时检查。测试使用独立输入对照原始图，另行检查写入次数及输出修改对输入的影响。

更多待验证的融合方案见[项目路线图](roadmap.zh.md#fusion-proposals)。

**自动融合。** 基线至少包含两个内核时才尝试整分区融合。若 TVM 的 `FuseOps` 没有生成融合分组，框架跳过 `FuseTIR` 和重复候选的构建、校验与测速，只为基线图搜索调度。只要形成分组，即使仅部分算子可融合，候选也会按正常流程参与选优。整分区候选编译失败后，框架会尝试局部融合 Linear 和 ReLU。独立的 FX 改写和原生 Torch 比较仍按各自的条件执行。

[候选评估](../src/torch_tilelang/candidates.py) 在已验证的分区方案上尝试可用的 FX 改写。多条规则同时命中时，先评估组合方案。若组合编译失败、数值不符或未达到测速阈值，再依次与当前最佳方案比较单项候选。报告按实际调用点列出应用的规则，保留失败原因。即使内核数相同也会测速。设备执行异常直接向上传播。额外编译和采样会增加首次调用耗时。

[水平分组](../src/torch_tilelang/horizontal.py) 仅处理无副作用的单输出调用。规则提供目标函数，可选额外的组大小上限，算子转换器提供匹配和批量生成函数。分组时固定当前可用输入集合，遇到未就绪输入、不匹配的算子或参数就停止。分组器按原顺序分配结果，单个调用交回原转换器。增加新规则时可通过 `REWRITES` 注册候选的启用参数、匹配条件和 IR 属性，无需修改 Backend 的评估流程。

水平候选取设备向量核数和内部核预算（32）的较小值作为分组容量。设备未提供有效核数时使用内部预算。容量为 1 时沿用单算子路径。组数取覆盖连续调用所需的最少批次，各组大小最多相差 1。

框架自动尝试以下三类 FX 改写。

- `grouped_embedding_bag(N)` 将连续且输入均已就绪的 FP32 求和型 EmbeddingBag 分组，每组 N 张表合为一个内核。例如核预算为 32 时，9 张表合为一组，33 张表分成 17 和 16。调度在进入 SIMT 前按核号分派，每个向量函数只捕获一张表的参数并分配独立的局部累加器。每张表至少分配一个核，剩余核优先分给每核输出块数最多的表，分配总数不超过有效输出块数。支持一维整数索引和偏移，要求 `include_last_offset=False`。遇到依赖或不兼容调用时结束当前组，单个调用沿用原调度。每张表可使用不同的宽度、索引和偏移，输出按原顺序返回。若已生成的 IR 交给更小的核网格执行，同一个核可依次处理多张表。
- `indexed_dot` 适用于 `bmm_nt(x,y)[:, i, j]`。当 FP32 乘积没有其他消费者、收缩维度不超过 32、两个整数索引向量等长且选取数量不超过矩阵元素数时，直接计算指定的行向量点积，避免写回完整矩阵。
- `alternating_normalization(N)` 将小矩阵上交替执行的 N 步行、列归一化合并为一个内核。适用范围和分组条件见[调度](#453-调度)。

[水平融合调优](../src/torch_tilelang/autotune.py) 以资源自适应方案为起点，每次改变一个参数。候选包括组宽减半并向上取整、将核预算缩小到组宽的一半以测试核复用、线程数减半和加倍。线程候选取 32 的倍数，范围为 32 到 1024。基础搜索最多评估五种水平方案。若没有可执行且通过校验的方案，继续将组宽减半并向上取整，直到找到首个有效方案或两路也失败。核数和线程数覆盖仅作用于水平融合内核。

水平改写规则通过 `Rewrite.vector_width` 注册可选回调，依据单个 PrimFunc 和请求的宽度返回可用宽度。通用调优器按规则收集候选上限，应用候选时逐个内核检查。未注册回调的水平算子只接收核预算和线程数。新增算子的列数限制与缓冲区布局检查放在各自的调度模块中。

FX 导入器只对 FP32 且 `include_last_offset=False` 的 EmbeddingBag 分组。调度器按表决定每个线程负责的列数。维度是 4 的倍数时，向量路径用同一个索引读取连续 4 列，保持逐列累加顺序和数据类型。其他表保留标量路径。存在可向量化的表时，调优器还会尝试减半核预算和最多三种线程数的标量对照，常规方案合计最多九种。调优参数只覆盖参与分组的内核。

候选与同一分区的已验证方案比较。通过收益阈值后，按分区 Device 总耗时中位数排序。若更快方案相对较早方案的降幅不超过 2%，优先保留较早方案，默认方案排在首位。日志中的 `w/c/t/v` 分别表示组宽上限、核预算、每核线程数和向量宽度上限，`K` 表示整个分区的内核数。

基线、普通融合和水平融合候选共享同一分区的编译结果。[KernelPool](../src/torch_tilelang/runtime.py) 在应用对齐和转置属性后，按完整编译配置和 TIR 结构哈希查找内核。命中后再检查结构相等性。只有编译成功的内核可复用。改变线程数或核预算时直接复用已转换的 Relax 图，改变组宽时重新生成分组。报告中的 `kernel reuse` 是跳过编译入口的次数，`compiler calls` 包括可能命中 TileLang 自身编译缓存的请求。分区搜索结束后释放复用池。

[调度缓存](../src/torch_tilelang/schedule_cache.py) 在内存和 SQLite 中各保留最多 128 组参数。默认数据库为 `$XDG_CACHE_HOME/torch_tilelang/autotune.sqlite3`，未设置 XDG 路径时使用 `~/.cache`。用 `TORCH_TILELANG_AUTOTUNE_CACHE` 指定其他数据库文件，设为空字符串可关闭磁盘缓存。数据库只保存键摘要、组宽、核预算、线程数、向量宽度和写入时间。`schedule_params` 表将调度参数作为 JSON 数组保存。调优器只复用当前搜索空间中的完整参数组合。数据库损坏或不可写时仍可调优。

缓存键包含 IR、输入设备与布局、设备型号、向量核数、框架版本、编译配置、默认调度和缓存版本。改变调度语义、搜索空间或评分规则时应更新 `_CACHE_VERSION`。跨进程命中标记为 `disk cache hit`，进程内命中标记为 `memory cache hit`。只接受当前搜索空间内的参数。水平候选在 Relax 图转换后、内核编译前查询缓存。命中非默认调度时直接构建该方案。每组新输入首次选择方案时仍校验数值并与基线对测。编译失败、数值不符或收益不足时丢弃失效方案并重新搜索。计时证据不完整时保留原方案。

[分阶段比较](../src/torch_tilelang/fusion.py) 分别处理基线和普通融合图。若恰有两个可调内核，直接实测分别切换、同时切换和都不切换的方案，避免内核之间的影响干扰判断。若有更多可调内核，先短采样已验证的默认和备选计划。采集器按启动位置记录每轮耗时，同一内核的多次启动相加。按每个内核的配对样本选择调度，可在同一张图里保留部分默认分块并替换其他分块。混合方案重新校验后参加整图实测。每张图最多增加三个调度候选。诊断事件 `mixed schedule` 记录替换数量，`elementwise schedule` 记录整图比较。

通过验证的基线、普通融合、各自的调度候选和水平调优候选共用一轮整图采集。先选调度，再比较融合和水平候选。水平候选全部落选时保留第一阶段结果。调优参数缓存未达标时，重搜会复用已验证的可执行对象并重新采集时间。[调度选优测试](../tests/ascend/test_elementwise_selection.py)

<a id="native-comparison"></a>

**与原生分区比较。** `compare_native` 默认为 `False`。此时后端只在 TileLang 调度和融合方案之间实测选优，仍用 Torch 校验结果。超出编译支持范围的分区仍会回退到 Torch。

要让原生 Torch 也参与选优，可在编译时传入 `options={"compare_native": True}`，或使用 `make_backend(GraphConfig(compare_native=True))`。开启后，后端在相同输入上交替测量选出的 TileLang 方案与原始 Torch 分区。可安全重放的单内核基线若没有被其他改写替换，其主备调度与 Torch 在同一次采集中比较，省去独立的调度采样。零内核计划、含动态索引检查的计划、非标准张量和自定义分派输入跳过原生比较。

Torch 函数和模块可能间接调用用户代码。自定义张量子类（含主机索引）、自定义分派模式或普通 Tensor 和 Parameter 上相关的内置方法覆盖会使分区绕过普通计划，只执行一次原始分区并计为回退。普通附加元数据和内置默认设备上下文不影响复用。存在视图方法覆盖时跳过原生测速。

原生回退时，框架沿 FX 图追溯表、索引和偏移，按分区选择检查时机。分区内没有张量子类或自定义分派模式，且所有索引操作都不依赖被覆盖的 `view` 或 `reshape` 时，框架在执行用户方法前检查范围。只用于指定目标类型的视图不影响这项提前检查。

其他情况下，整个分区按原始调用顺序执行。Torch 每次读取前，框架按当前表的尺寸检查实际使用的普通索引和偏移。例如自定义视图把三行的表扩到四行后，行号 `3` 合法。若缩到两行，行号 `2` 就会越界。同一分区内有多次读取时，排在越界读取之前的用户方法可能已经执行。若访问仍由包装张量自己的分派接管，框架不直接读取包装对象的存储。[分派回归](../tests/ascend/test_native_replay.py) · [索引测试](../tests/unit/test_native_guards.py)

`PartitionReport.fusion_decision` 记录 TileLang 内部选择。`backend_decision` 以 Torch 为基线，候选为胜出的 TileLang 方案。未参与比较时该字段为 `None`。有有效样本时，`accepted=True` 表示 TileLang 达到收益阈值，否则使用原始 Torch 分区。计时不可用时保留已校验的 TileLang 方案，原因见 `reason`。选择 Torch 后按分区签名复用，`compiled=False`、`execution_backend="torch"`，调用计入 `native_calls`。`compiled_calls` 统计执行 TileLang 计划的次数，`fallback_calls` 专门统计不满足编译条件的回退。预热与计时调用不进入上述计数。[执行回归](../tests/ascend/test_native_selection.py)

<a id="selection-timing"></a>

**分区选优的计时与判定。** 数值校验通过后，[采集器](../src/torch_tilelang/compat/profiler.py) 预热每个方案 10 次，再交替采集三轮。每次调用只累加分区内计算内核的设备耗时。下表列出 MSPTI 每轮对每个方案的采样次数。

| 比较阶段 | 每轮执行次数 | 何时采用短采样结果 |
| --- | --- | --- |
| 常规调度、融合、FX 改写和水平调优搜索 | 4 批 × 8 次 | 直接分批采集 |
| 多内核混合调度预选 | 16 次 | 只用于提出混合方案，最终按整图实测决定 |
| 与原生 Torch 比较（仅在开启时） | 先 16 次，必要时另采 8 批 × 8 次 | 同一方案每轮相对其余各方案的耗时降幅均超过 7% |
| 水平调优缓存命中 | 先 16 次，必要时另采 8 批 × 8 次 | 缓存方案每轮相对其余各方案的耗时降幅均超过 7%，且各方案的轮间极差均不超过各自中位数的 2% |

短采样取每轮均值，未满足提前结束条件时只使用后续分批采集的结果。分批采集每批轮换起始方案，每轮取各批均值的中位数。多内核方案按整份计划的累计耗时排序，各内核取相同的两个中间批次。[预分配回放基准](benchmarks/launches.zh.md) 和[整图诊断](#一键查看编译诊断)使用 `raw=True`，每轮回放 64 次并取算术平均值。

每轮降幅为 `1 - 候选时间 / 基线时间`。仅调整同一张图的内核调度时，每轮降幅都须超过 2% 的计时噪声范围。所有调度候选与同一个默认方案配对，取通过门槛且中位耗时最低的方案。改变图结构时，降幅中位数须至少为 5%，每轮降幅至少为 3%。仅在启用原生比较且取得有效样本时，才以同一轮的原生 Torch 耗时为基线。若三轮降幅的算术平均值至少为 3%，且每轮降幅至少为 1%，则选用 TileLang，否则选用 Torch。

**并发与采集失败。** 框架在预热前检查 Torch 采集状态和已加载的 MSPTI 会话。检测到外部采集时，跳过选优预热和计时，首次准备仍执行正确性校验。若 CANN 缺少 `msptiIsTracingSessionRunning`，则在启动 MSPTI 时检查订阅冲突。

框架按编译方案的已知启动次数推导原生内核数，核对每次调用的内核数量、名称顺序和时长。[并发采集测试](../tests/ascend/test_partition_reuse.py) 覆盖两种情况。

- **多条流。** 框架通过 ACL 查询当前设备和硬件流，在校验前筛选 MSPTI 记录。若无法定位当前流或筛选后校验失败，本次比较跳过备用采集和重试。
- **多个线程共用一条流。** 若单流记录无法推导原生内核数、出现额外启动或内核顺序不一致，框架临时切换到另一条流，用 MSPTI 补测一次并做相同校验。补测结束后恢复调用方的流。

缺少 MSPTI 或单流记录缺少已知内核时，框架尝试用 `torch_npu.profiler` 重新采集。确认原生分区没有计算内核时跳过备用采集和重试，因为纯拷贝仍有开销，不能按零耗时评分。无法取得可靠样本时保留已校验方案，临时故障按[分区执行计划](#partition-plans)的规则重试。设备执行和同步错误直接抛出。

[固定设备回归矩阵](../tests/ascend/test_partition_matrix.py) 覆盖单路与双路计算、分块边界、FP16 / BF16 / FP32、切片及广播。缓存用例分别重放 9 种双输入切片对齐组合和 16 种输入形状，均应复用已有计划，无需重新测速。形状用例再访问第 1 种形状，然后插入第 17 种，验证第 1 种仍能命中、第 2 种因最久未用而被淘汰。可在 NPU 环境运行以下命令，检查矩阵、调度决策、分派语义与临时计划恢复。

```shell
python -m pytest -q tests/ascend/test_partition_matrix.py tests/ascend/test_elementwise_selection.py tests/ascend/test_native_replay.py tests/ascend/test_native_selection.py tests/ascend/test_partition_reuse.py
```

### 4.6 阶段 5：执行

更新 `PartitionReport` 中的内核数、编译状态、代码生成模块、执行适配器和融合决策后，执行所选运行器。原生 Torch 计划在当前流登记输入后执行原始 FX。TileLang 计划缓存命中时进入 `_run_with_storage_formats`，复用本次调用的物理格式查询，具体步骤如下。[执行入口](../src/torch_tilelang/runtime.py)

1. 校验参数数量、类型、设备、形状、dtype、步幅、梯度和本执行计划允许的偏移与地址对齐条件。
2. `torch.npu.device(device)` 上下文；
3. 使用 `record_stream` 在当前流上登记输入，防止内核读取结束前复用这些张量的存储。
4. 按执行计划依次：分配新输出 → 启动 kernel → 释放 last-use 槽位；
5. 返回结果槽位。

**本例的基线包含 3 个逐元素内核**，各用 1 核、128 线程、`tile_size=1024`，并用 `lane < 1024 && linear < 455` 做边界保护。首次调用会校验基线并评估候选，缓存命中后只执行选中的方案。

### 4.7 阶段 6：结果断言

`torch.testing.assert_close(compiled(x, bias), model(x, bias))`：

- 左：编译后端结果；
- 右：PyTorch eager 结果；
- 使用 PyTorch 默认容差。

---

<a id="compile-targets"></a>

## 5. 编译目标（AscendC / PTO）

| 维度 | AscendC（default） | PTO |
| --- | --- | --- |
| `target` | `"ascendc"` 或默认 JSON 目标 | `"pto"` |
| 代码生成模块 | `ascend` | `pto` |
| 缓存 | TileLang 默认 | 支持磁盘缓存跨进程 reload（`tests/ascend/test_pto_cache.py`） |
| 调度 | 同一套 Ascend 调度 | 同一套，lowering 不同 |

通过命名后端编译时，显式 `options["target"]` 优先。省略时读取 `TILELANG_DEFAULT_TARGET`，缺省为 AscendC。使用 `make_backend(GraphConfig(...))` 时，配置对象已捕获其默认值，调用时传入的同名选项仍可覆盖。

预检根据 TileLang 解析出的代码生成模块和编译能力确定所需的注册函数。下表中的 `<module>` 取上表的代码生成模块名。

| 调用路径 | 所需函数 |
| --- | --- |
| 运行内核，TileLang 选定的执行适配器声明 `enable_device_compile=True` | `target.build.tilelang_<module>` |
| 运行内核，适配器声明 `enable_device_compile=False` | `target.build.tilelang_<module>_without_compile` |
| 仅通过 `lower_for_source` 生成源码 | `target.build.tilelang_<module>_without_compile` |

TileLang 自动选择执行适配器，实际选择见[分区报告](#partition-report)。

---

## 6. 输入、数值与回退范围

### 6.1 图与输入

- 浮点张量、整数索引和偏移向量的设备、类型与布局要求见[输入契约校验](#input-contract)。
- 进入 TileLang 的分区要求纯推理计算。后端将写入、随机操作、`out=` 等边界留在原位置执行。整图和分区两种回退范围见下表。

### 6.2 数值语义

- 逐元素调度会为低精度浮点算术显式保留计算和舍入边界。归约使用 FP32 累加，按前端确定的输出 dtype 写回。短轴求和与单列点积通过配对相加缩短串行累加链。累加顺序仍可能与 eager 不同，长点积或正负项强烈相消时，建议用实际数据对照预热后各批次的误差。[相消回归测试](../tests/ascend/test_backend.py)
- 首次校验比较 NaN 和零的符号。同一签名的后续输入可能暴露新差异。在 Ascend 950PR 上，FP32 的 `y / torch.sqrt(x)` 用全 1 输入预热后，令 `x=1e-40`、`y=1`，两个后端都返回 `inf`，NPU eager 约为 `1e20`。对全为 `-0.0` 的 `(2,9,3)` 输入沿 `dim=1` 求和或均值，编译版得到 `+0.0`，eager 得到 `-0.0`。[归约测试中的符号位范围](../tests/ascend/test_backend.py) · [当前使用限制与复验方法](roadmap.zh.md#known-limits)
- 二元算子遇到零标量常量时，合法化步骤保留该操作数，以免代数化简改变 NaN 或零的符号。

### 6.3 内存与生命周期

- 计算内核的新输出和中间缓冲区由 Torch 分配，返回的视图可以与输入或中间张量共享存储。
- 执行计划按 last-use 释放槽位；
- 无论选中 Torch 还是 TileLang，每次执行计划都用 `record_stream` 登记当前流使用的设备输入。调用返回后即使释放输入，分配器也会等读取结束后再复用这块存储。[跨流复用测试](../tests/ascend/test_native_selection.py)
- 跨流调用时，调用方仍需用 `wait_stream` 或事件保证数据写完后再读取。登记输入只保护存储的生命周期。[执行流测试](../tests/ascend/test_backend.py)

### 6.4 降级策略

| 场景 | 行为 |
| --- | --- |
| 目标不可用、原始参考无法安全重建、基线编译失败或数值不符 | 抛出异常 |
| 图中存在前向 hook 或找不到可编译分区 | 执行原图并记录原因 |
| 开启原生比较后，计时有效但 TileLang 收益未达阈值 | 按签名复用 Torch 分区，记录 `backend_decision`，不计入回退 |
| 计划中的原生节点 | 在原位置执行，编译其前后可支持的连续区域 |
| 分区的实际输入、导入或运行模式超出支持范围 | 仅该分区执行原始 FX，记录拒绝原因 |
| 融合候选构建失败、校验不符、计时不可用或未达阈值 | 保留已经验证的 TileLang 方案，记录决策 |
| 内核启动、设备同步或测量过程中发生设备执行错误 | 传播设备异常 |

---

## 7. 本例量化说明

| 指标 | 值 |
| --- | --- |
| 分区数 | 1 |
| 基线 Relax `call_tir` 数 | 3（add、relu、mul） |
| 最终 `kernel_count` | 选中融合方案时为 1，保留基线时为 3。开启原生比较并选中 Torch 时为 3 |
| 元素总数 | 7 × 65 = 455 |
| tiling | `tile_size=1024`，`num_tiles=1` |
| grid | 1 个任务组 |
| threads | 128 |
| lane 循环 | `ceil(1024/(128×1)) = 8` |
| vector_width | 1（65 不整除 4） |
| 执行启动次数 | 缓存命中时等于最终 `kernel_count`，首次调用另有校验及采样开销 |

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
# 主示例的全部九种组合，default 和 compare-native 组使用 AscendC，pto 组显式指定 PTO
TILELANG_DEFAULT_TARGET=ascendc python examples/ascend/operators/test_torch_compile.py

# 指定 AscendC，运行 default 和 compare-native 参数组
TILELANG_DEFAULT_TARGET=ascendc python examples/ascend/operators/test_torch_compile.py -m "not pto"

# 指定设备/dtype/seed
python examples/ascend/operators/test_torch_compile.py --device npu:0 --dtype bfloat16 --seed 0
```

---

## 9. 常见失败与定位

| 现象 | 如何定位 |
| --- | --- |
| `InvalidBackend` | 在运行模型的解释器检查安装元数据及两个入口。[安装手册](install.zh.md) |
| `Ascend graph compilation is unavailable` 或 `requires native codegen` | 检查 TileLang 构建及对应目标的 codegen 注册。[resolve_graph_context](../src/torch_tilelang/compat/tilelang.py) |
| `Ascend graph inputs must …` | 核对设备、物理布局、形状及梯度状态。[输入契约](../src/torch_tilelang/frontend.py) · [布局检查](../src/torch_tilelang/layout.py) |
| `No Ascend graph schedule applies` | 在调试报告查失败的 PrimFunc 和 IR，核对[调度族](../src/torch_tilelang/schedules/ascend/schedule.py) |
| `Graph has no supported Ascend partitions` | 通过 `native_nodes` 查看各原生节点原因。[分区检查](../src/torch_tilelang/ordered.py) |
| 融合候选被拒绝 | 查看 `PartitionReport.fusion_decision.reason` 和可用的计时样本。[select_fusion](../src/torch_tilelang/fusion.py) |
| PTO 缓存未复用 | 核对两个进程的缓存目录、目标及工具链。[跨进程缓存测试](../tests/ascend/test_pto_cache.py) |

## 附录 A：关键代码索引

| 功能 | 源码与符号 |
| --- | --- |
| Dynamo 后端、分区与运行器缓存 | [backend.py](../src/torch_tilelang/backend.py) 的 `make_backend`、`_CompiledPartition` |
| 有序分区、算子准入及输入布局 | [partition_in_order](../src/torch_tilelang/ordered.py) · [check_node 与 require_supported](../src/torch_tilelang/capabilities/registry.py) · [input_layout_reason](../src/torch_tilelang/layout.py) |
| FX → Relax | [frontend.py](../src/torch_tilelang/frontend.py) 的 `import_partition`、`fx_to_relax`、`_AscendFXImporter` |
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
| 执行适配器 | TileLang 根据编译目标自动选择的内核调用实现 |
| epilogue | GEMM 输出后处理（bias/relu/cast） |
| fallback | 图或分区超出支持范围时，按原始 FX 执行并记录原因。详见[降级策略](#64-降级策略) |
