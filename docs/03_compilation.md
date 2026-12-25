# 编译原理

[← 使用与调试](02_usage.md) · 第 3 / 4 篇 · [项目路线图 →](04_roadmap.md)

回到[首次运行](01_install.md#first-run)的 `torch.relu(x + bias) * bias`。打开这次的 `index.html`，跟着文件链接看三个 FX 调用如何变成设备内核。若最终保留了三个内核，可对照「候选与调优记录」看融合在哪一步停下。

框架负责图分区、候选校验和执行计划选择。具体的内核调度、代码生成和设备计时取决于目标硬件。下面以当前的昇腾 NPU 实现为例。可在[交互式架构图](architecture.html#pipeline)中切换这六个阶段，查看模块依赖和源码。

```mermaid
flowchart TD
    A["Dynamo 捕获 FX 图"] --> B["按执行顺序分区"]
    B --> C["可编译分区"]
    B --> D["保留原生调用"]
    C --> E{"有可直接复用的执行计划？"}
    E -->|命中| J["执行分区计划"]
    E -->|未命中| F["用实际输入复核约束"]
    F -->|不支持| G["保留分区原始 FX"]
    F -->|支持| H["转换为 Relax 和 TIR，调度并编译基线"]
    H --> I["对照 PyTorch 校验，评估候选方案"]
    I --> J
    G --> J
    D --> K["按原图依赖传递 PyTorch 张量"]
    J --> K
```

<a id="partitioning"></a>

## 1. 从 FX 图划出分区

第一次调用 `compiled(x, bias)` 时，PyTorch 的图捕获组件 Dynamo 通过[注册入口](../pyproject.toml)把 FX 图和示例输入传给 [make_backend](../src/torch_tilelang/backend.py) 创建的后端。[图规范化](../src/torch_tilelang/fx_graph.py)只复制图结构，保留原模块和张量，避免复制权重。它将能证明安全的视图、成对索引和模块调用转换为分区器可识别的形式，并为每个分区保留原始 FX 参考。

点击「FX 与断点」，对照这两个文件。

- **原始 FX**（`original.fx.py`）依次执行 `add → relu → mul`。
- **分区后 FX**（`partitioned.fx.py`）将这三个调用替换为对 `tilelang_partition_0` 的一次调用。

[有序分区器](../src/torch_tilelang/ordered.py)只合并相邻且满足条件的节点，遇到原生调用、写入或属性读取就断开。在上篇的 `sin` 版本中，打开「分区后 FX」可以直接看到 `torch.sin` 留在两个分区调用之间。分区之间传递的仍是 PyTorch 张量。

<a id="index-producers"></a>

<details>
<summary>图内计算索引和偏移时，为什么上游算子会留给 PyTorch？</summary>

例如，`row = (x.sum(-1) * 8).long()` 决定了 `table[:, row, col]` 读取哪一行。如果两种归约顺序得到的浮点数分别略小于 8 和恰好等于 8，转成整数后就会分别读到下标 7 和 8 对应的两行。即使浮点误差在校验容差内，查表结果也可能完全不同。

[索引分区规则](../src/torch_tilelang/capabilities/indexing.py)从成对索引的两个下标和 `EmbeddingBag` 求和的行号、分段偏移反向追踪同一张 FX 图中的取值来源。追踪会穿过 `.long()` 等原生调用，让 PyTorch 在原设备上执行决定取值的计算。只为类型转换提供目标类型或设备的张量不受影响。查表及后续融合仍按各自的条件编译，包括成对索引与矩阵乘形成的索引点积。

这一步只分析图结构。直接传入的索引和偏移仍由执行计划读取，复用计划时无需为此回传数据或等待设备。若计算结果还供其他分支使用，共享的计算也会保留为原生调用。考虑到不同输入可能共享存储，分区器还会保守保留此前可识别的原位写入和 `out=` 写入所依赖的计算，可能减少融合机会。

分析范围限于当前图中可见的依赖，无法追溯图外计算或不透明调用内部的隐式写入。调用方仍须保证每批数据满足[索引与偏移的取值约束](operators.md#indexing)。[分区测试](../tests/unit/test_index_producers.py) · [设备重放测试](../tests/ascend/test_partition_reuse.py)

</details>

<a id="planning-facts"></a>

<details>
<summary>缺少中间张量信息时，如何确定边界？</summary>

[check_node](../src/torch_tilelang/capabilities/registry.py) 先识别调用身份和重载，再按已知的类型、形状、布局检查算子约束。普通 FX 图常缺少中间值信息。[规格推导](../src/torch_tilelang/capabilities/inference.py)用 Meta 张量模拟可信的无写入操作，保留下游可用的事实，不执行未知的用户函数。

例如，对二维输入执行 `x.to(torch.float32, copy=True).sum(0).relu()`。复制由 Torch 执行，但输出仍是二维，因此分区器可以提前识别当前不支持的第 0 轴求和，把最后的 ReLU 单独交给编译器。

步幅和偏移按实际读取位置推导。例如 `x[::2]` 通常不连续，后续原生 ReLU 新分配的结果却可以连续。跨设备传输由 Torch 执行，下游根据目标设备上的结果继续判断。[推导测试](../tests/ascend/test_planning_inference.py)

若仍缺少部分信息，节点可暂时进入分区，导入时再用实际输入复核。检查结果和回退条件见[算子准入规则](operators.md#operator-registry)。

直接传入手工构造的 FX 图时，运行前还会检查模块绑定、选项和前向钩子。替换绑定可能触发整图回退，原位更新参数的值仍可复用计划。[状态测试](../tests/unit/test_fx_state.py)

</details>

<a id="compile-targets"></a>

<details>
<summary>AscendC 和 PTO 在哪里分开？</summary>

后端在分区前[解析编译目标](../src/torch_tilelang/compat/tilelang.py)，将解析结果写入不可变配置。两个目标共用 Ascend 调度，代码生成模块分别为 `ascend` 和 `pto`。TileLang 选择执行适配器。默认 AscendC 目标为 `{"kind":"ascend","mcpu":"dav-3510"}`。

后端检查 `ascend` 目标类型、`tl.TargetIsAscend` 和当前路径需要的代码生成函数。下表中的 `<module>` 为上述模块名。

| 路径 | 需要注册的函数 |
| --- | --- |
| 执行适配器启用 `enable_device_compile` | `target.build.tilelang_<module>` |
| 适配器不编译设备代码，或仅用 `lower_for_source` 生成源码 | `target.build.tilelang_<module>_without_compile` |

命名入口在 Dynamo 调用后端时读取[默认配置](02_usage.md#options)。手工构造 `GraphConfig` 时就会读取默认值。两者都可由调用时的同名 `options` 覆盖。

</details>

<a id="input-contract"></a>

## 2. 从分区生成三次内核调用

分区第一次收到实际张量时，[计划选择器](../src/torch_tilelang/partition.py)先检查张量分派并读取设备、形状、类型及布局，未命中可复用的计划时再调用 [prepare_partition](../src/torch_tilelang/optimizer.py)。[`import_partition`](../src/torch_tilelang/frontend.py) 用分区实参和刚导入的中间值再次检查算子约束。此时若确定超出支持范围，整个分区使用原始 FX 执行。

通过检查后，前端用 TVM 的 **Relax** 表示图中各个计算之间的依赖，用 **TIR** 描述单个计算的循环、读写和算术操作。示例中的三个运算经 `LegalizeOps` 转换为三个 TIR 函数（`PrimFunc`）。在「执行计划」中打开「融合前 Relax」（`baseline.relax.txt`），能找到三次 `R.call_tir` 调用。省略类型标注后，数据流如下。

```text
a = R.call_tir(add,      (x, bias))
b = R.call_tir(relu,     (a,))
y = R.call_tir(multiply, (b, bias))
```

这就是报告里的**基线**。后端先把它编译成可执行的方案，再评估融合是否值得。

<details>
<summary>没有 NPU 时，如何查看这一层？</summary>

在已安装本包及兼容 TileLang 的环境里，`fx_to_relax` 可用 CPU 样例离线生成中间表示。下面的代码会打印包含三次 `R.call_tir` 的主函数。离线导入还接受带批次广播的矩阵乘等计算，能生成中间表示并不保证存在对应的设备调度。

```python
import torch
from torch_tilelang import fx_to_relax

def compute(x, bias):
    return torch.relu(x + bias) * bias

graph = torch.fx.symbolic_trace(compute)
mod = fx_to_relax(graph, [torch.empty(7, 65), torch.empty(65)])
print(mod["main"].script())
```

</details>

<details>
<summary>精度、矩阵乘与主机索引有哪些额外约束？</summary>

- 基本输入要求见[使用范围](02_usage.md#scope)。前端按算子检查实际计算和输出类型，保留中间舍入。例如混合精度下若求和应输出 FP32，先舍入到 BF16 再调用 `.float()` 已经丢失精度。需要隐式类型转换的运算可能交给 Torch。[精度测试](../tests/unit/test_gemm_precision.py)
- 对 FP32 矩阵乘，显式 `torch.npu.matmul.cube_math_type` 优先，只有 `KEEP_DTYPE` 允许普通 FP32 编译。没有显式设置时，开启 `allow_hf32` 会让相关分区使用 Torch。精度模式恢复后可重新选择计划。FP16、BF16 输入用 FP32 累加不受此限制。
- 传给内核的 NPU 张量须按逻辑轴线性存储。分块存储的权重即使步幅相同，也可能只能由 Torch 读取。输入不可带延迟取负标记。
- 成对索引和分段求和接受一维 `int32` 或 `int64` 索引、偏移。运行器仅在内核需要时复制主机向量，同一次调用内复用该副本。返回原向量或其视图时仍保留原设备和共享存储关系。

</details>

<a id="readonly-slice-inputs"></a>

<details>
<summary>连续切片有存储偏移，为什么仍可直接读取？</summary>

内核收到的指针已经指向切片首元素。只要每个直接读取它的算子都满足[布局约束](../src/torch_tilelang/fx_ops.py)，就可以按当前地址决定访存宽度。以按四个元素对齐的存储为例，`base[1:129]` 需要标量访存，`base[4:132]` 在其他条件也满足时可以使用四路向量访存。

部分逐元素算子可以直接读这样的切片，归约和矩阵乘等仍有额外限制。重叠只读输入可共享存储，新计算结果使用独立存储。[切片测试](../tests/ascend/test_backend.py)

</details>

<a id="readonly-matrix-transpose"></a>

<details>
<summary>矩阵转置如何避免复制并保留视图语义？</summary>

对形状 `(M, N)`、步幅 `(1, M)`、零偏移且两维均大于 1 的输入，非原位 ReLU 和加法可以直接读取转置视图。运行器传入共享指针的紧凑物理视图 `(N, M)`，调度器把逻辑访问 `[i, j]` 改为物理访问 `[j, i]`。

例如先计算 `v = x.t()`，再返回 `v, torch.relu(v)`。转置视图与输入共享存储，激活结果有自己的存储。`view` 和 `reshape` 也只有在能证明共享存储时才能作为视图进入计划。单独的视图区域由 Torch 执行。检查 NPU 结果步幅时，请在编译调用返回后读取，避免 Dynamo 捕获时依据 Meta 布局提前计算。[视图实现](../src/torch_tilelang/fx_views.py) · [别名测试](../tests/unit/test_reshape_views.py)

</details>

<a id="scheduling"></a>

## 3. 调度和编译内核

[build_runner](../src/torch_tilelang/runtime.py) 先从 Relax 主函数[构造静态执行计划](../src/torch_tilelang/execution_plan.py)。计划给输入、中间值和输出分配槽位，记录每个值最后一次使用的位置。在提交编译前，逐一核对 `call_tir` 的输入、输出和对应 TIR 缓冲区的数量、静态形状及类型。如果外部改写仅更新了 TIR，导致缓冲区与调用不一致，执行器会抛出 `UnsupportedGraphError`。对计划中需要的函数，[schedule_primfunc](../src/torch_tilelang/schedules/ascend/schedule.py) 决定怎样分块、分配线程和访问内存。

点击第 1 次启动旁的「完整 TIR 文件」（`launch-001.tir.txt`）。这里保存的是**最终选中的内核**。如果融合成功，看到的是包含三步计算的函数。保留基线时，看到的是加法函数。

要追踪生成过程，依次查看「融合前完整 IR」（`baseline.ir.txt`）、「调度前 IR」（`selected.ir.txt`）、调度后 TIR 和同一次启动的「设备源码文件」。报告直接从选中的编译产物读取 AscendC（`.asc`）或 PTO（`.py`）源码。读取失败时，页面会显示原因，已有的 IR 仍可查看。

两者处理的输出都有 `7 × 65 = 455` 个元素。按当前[逐元素调度](../src/torch_tilelang/schedules/ascend/elementwise.py)，一个 1024 元素的块就能覆盖输出。末维 65 不适合四路向量访存，128 个线程按标量处理。搜索 `threadIdx.x` 可以核对线程数，搜索 `455` 可以看到防止越界的条件。

调度后，[编译适配层](../src/torch_tilelang/compat/tilelang.py) 调用 `tilelang.compile(func, target=config.target, out_idx=[])`。输出缓冲区由 PyTorch 分配。内核名中的 8 位 ID 来自编译目标和调度后的 TIR，便于在[调试报告](02_usage.md#debug)与性能工具之间查找同一内核。

同一张图更换调度时，候选共享静态计划，分别绑定自己的内核启动表和报告。执行计划提前确定每次启动从哪些槽位读取输入、哪些输入要转置，以及每个输出的形状和类型。执行时读取本批张量，单个输出直接分配，多个输出按内核参数顺序传入。不同调用各自持有槽位和输出。

对仅接收张量、由调用方提供所有输出且没有主机映射参数的 Ascend TVM-FFI 内核，首次调用由 TileLang 完成加载和流交换初始化。随后复用该内核的可执行入口，仍传入本次的 Torch 张量并使用当前流。其他适配器、已包装的性能采集入口或缺少可执行入口的版本沿用原调用路径。

<details>
<summary>其他算子如何选择调度？</summary>

- 含分组求和、索引点积或交替归一化标记的函数只匹配对应的专用实现。调度器会核对计算、索引和缓冲区布局，标记冲突或不匹配时报错。
- 普通函数先尝试逐元素调度。带切片对齐或转置读取约束的函数必须在这里匹配。其他函数可以继续尝试拼接、索引、重排、[专用 Softmax](operators.md#reductions)、归约、矩阵乘及归约前后处理。
- [拼接](operators.md#concat-schedule)和分组求和共用分组内核的生成逻辑。拼接按各段的长度和复制宽度估算工作量，可让大段和小段共享计算核。分组求和沿用按表分配计算核的策略。
- [归约与矩阵乘](../src/torch_tilelang/schedules/ascend/operators.py)按形状选择并行方式。例如矩阵乘通常使用 Cube 分块，部分单列 FP32 输出可以直接计算行点积。Cube 尾块依赖 TileLang 的 `AscendInsertOOBPadding`，物理行跨度须能用有符号 32 位字节数表示。[跨度边界测试](../tests/unit/test_gemm_dma.py)
- 基线找不到适用规则会抛出 `UnsupportedScheduleError`。新算子应先判断现有调度能否覆盖其计算，再决定是否增加规则。[扩展步骤](operators.md#add-operator)

</details>

### 首次编译与耗时诊断

[执行器](../src/torch_tilelang/runtime.py)在调用线程完成布局特化和调度检查，将独立内核提交给线程池。每批最多使用 4 个工作线程，并受当前进程可用 CPU 数量限制。相同目标下结构相同的调度后 TIR 共享编译任务。任务完成顺序不影响内核启动顺序。编译异常在装配对应方案时抛出，后续请求可以重试。

水平调优命中常规的非默认参数时，将默认方案与缓存方案放在同一批编译和校验。命中默认参数或资源受限时的恢复方案时，只准备命中的方案。需要完整搜索时，常规候选共享一批编译任务，复用本次已经完成的编译和校验结果。只有常规候选全部不可用时才尝试恢复方案。

在首次调用前启用 Python 日志，可查看导入、基线构建、融合、调度替换、重写、单内核编译、验证、计时和报告保存的主机耗时。

```python
import logging

logging.basicConfig()
logging.getLogger("torch_tilelang.compile").setLevel(logging.INFO)
```

各阶段的 `wall_ms` 包含嵌套调用，并发内核的耗时会重叠，不能直接累加。`hits` 和 `misses` 统计分区内调度前的复用情况，二者之和为请求数。`submissions` 统计调度后去重的编译提交数，包含 TileLang 持久化缓存命中。使用支持 JIT 诊断的 TileLang 时，可在启动 Python 前设置 `TILELANG_JIT_DIAGNOSTICS=1`，结合 `cache.compile`、`lower` 和 `adapter` 日志区分实际编译和缓存加载。比较冷启动时为每个进程指定独立的空 `TILELANG_CACHE_DIR` 和新的 `TORCH_TILELANG_AUTOTUNE_CACHE` 文件路径，复测热缓存时沿用这两个路径。

<a id="fusion-candidates"></a>

## 4. 构建并校验融合候选

后端用同一组输入运行基线和[原始 PyTorch 分区](../src/torch_tilelang/fx_reference.py)，核对结果。原始分区只重放内部的纯计算，不重复执行上游写入或随机操作。

基线通过后，[通用融合](../src/torch_tilelang/fusion.py)用 `FuseOps` 查找可合并的计算组，`FuseTIR` 将组内计算合成一个函数。示例中加法和 ReLU 的结果都只被下一步读取，因此逐元素调度可以把它们内联到乘法里，省去两个中间张量的写回。这种沿数据依赖合并计算的方式叫**垂直融合**。融合候选的图级调用简化为一行。

```text
y = R.call_tir(fused_add_relu_multiply, (x, bias))
```

这个候选仍需经过调度、编译、校验和计时。打开「最终 Relax」（`selected.relax.txt`）核对结果。只有融合获选时，这里才会从三次调用变成一次。

多个互不依赖的同类计算也可能共享一次启动，这叫**水平融合**。例如，多张表各自做分段求和，后端可以把这些计算放进一个内核，仍按原顺序返回各表的结果。

<details>
<summary>一次校验能保证什么？</summary>

[validate_runner](../src/torch_tilelang/validation.py) 在 `no_grad` 下检查输出结构、形状、类型、步幅、存储偏移和输入输出之间的共享关系，同时核对数值容差、NaN 与零的符号。

前端还会保留计算语义。例如对 `x * 0` 保留零操作数，避免把包含 NaN 的结果化简为全零。低精度逐元素运算保留中间舍入，归约使用 FP32 累加。累加顺序可能与 PyTorch 不同。

首次校验只覆盖当前输入值。对强相消、次正规数和负零等敏感输入，应独立对照 PyTorch 验证。[数值用例](../tests/ascend/test_numeric_semantics.py) · [已知限制](04_roadmap.md#known-limits)

</details>

<details>
<summary>除了合并相邻算子，后端还会尝试哪些候选？</summary>

| 候选 | 如何产生 |
| --- | --- |
| 通用融合 | 基线有至少两个内核时尝试。没有形成融合组就跳过重复构建。调度拒绝部分融合组时，尝试重新展开这些组，保留其余融合。完整融合构建失败时，也会独立匹配线性投影与 ReLU。结构等价的重试方案只构建一次。通过校验的候选在同一次采集里分别与未融合图的优选调度比较，取达标且耗时中位数最小的方案。 |
| 调度替换 | 比较同一张图的分块方案。两个可调内核可以分别或同时替换，更多内核先短采样提出混合方案。每张图最多增加三个调度候选，再对完整分区校验和计时。 |
| FX 改写 | [REWRITES](../src/torch_tilelang/candidates.py) 登记匹配条件、导入选项和标记。多条规则命中时先评估组合，未成功再逐项比较。 |

例如，一个分区分别返回 `relu(cat((x, y), 1))` 和 `relu(x + y) * y`。基线启动 5 次，全部融合将形成 2 个组。若拼接内核不能同时实现激活，[局部融合](../src/torch_tilelang/fusion.py)按调度器返回的函数标识，在同一份分组图里重新展开拼接与激活，逐元素链仍可合并。得到的 3 次启动要作为一个完整分区，重新对照两个原始输出并计时。只有达到[收益门槛](#selection-timing)才采用。运行 [`python examples/ascend/operators/partial_fusion.py`](../examples/ascend/operators/partial_fusion.py) 可查看最终启动次数和决策原因。[真机回归](../tests/ascend/test_fusion_schedule_semantics.py)

当前的 [FX 改写](../src/torch_tilelang/lowering/rewrites.py)包括三类。

- **分组求和**把输入已就绪的多个独立 FP32 求和型 EmbeddingBag 放到同一个内核。要求 `include_last_offset=False`，各表可以有不同的宽度、索引和偏移。遇到依赖或不兼容的调用结束当前组，按原顺序返回结果。若 FX 形参交错出现在计算之间，导入器只在图副本中前置形参，不改变实参次序或计算次序。[水平分组](../src/torch_tilelang/horizontal.py)
- **索引点积**对 `torch.bmm(x, y.transpose(1, 2))[:, i, j]` 直接计算指定位置的点积。要求连续右操作数的转置只供紧随其后的矩阵乘读取，FP32 乘积只用于这次索引。收缩维度须为 2 至 32，两个索引向量等长，长度不超过每批输出矩阵的元素数。[转置折叠](../src/torch_tilelang/fx_views.py) · [索引改写](../src/torch_tilelang/lowering/rewrites.py)
- **交替归一化**沿最后两轴交替计算 `x = x / (x.sum(dim, keepdim=True) + eps)`。通过 `torch.compile` 进入分区时，输入至少三维。要求紧凑 FP32 输入，末两维各为 2 至 8 且乘积不超过 32。每组 2 至 64 步，使用相同的正标量 `eps`，其值在 FP32 正规数范围内，中间值没有其他消费者。[归约支持范围](../src/torch_tilelang/capabilities/reduction.py) · [匹配约束](../src/torch_tilelang/ops/normalization.py)

</details>

<a id="selection-timing"></a>

## 5. 怎样判定候选更快

分区选优要看**每一轮的收益是否稳定**。[采集器](../src/torch_tilelang/compat/profiler.py)先预热每个方案 10 次，再交替测量三轮。每轮用分区内全部计算内核的累计耗时计算降幅 `1 - 候选耗时 / 对照耗时`。调试报告顶部的[FX 图实测](02_usage.md#debug)在选优完成后单独采集，结果不参与选优。

| 比较 | [采用候选的条件](../src/torch_tilelang/scoring.py) |
| --- | --- |
| 同图更换调度 | 每轮降幅均超过 2% |
| 融合或改写图结构 | 三轮降幅中位数至少 5%，每轮至少 3% |
| 开启原生比较，以 Torch 为对照 | 三轮降幅平均值至少 3%，每轮至少 1% 才采用 TileLang |

<a id="native-comparison"></a>

**原生比较按分区进行。** 默认只在 TileLang 方案中选优。开启 [`compare_native`](02_usage.md#options) 后，满足安全重放条件的分区才与原始 Torch 分区比较。零内核计划和可能触发自定义分派的调用会跳过比较。计时有效但收益不足时选择 Torch，计时不可用时保留已验证的 TileLang 方案。[原生选择测试](../tests/ascend/test_native_selection.py)

[`debug` 的整图性能对比](02_usage.md#debug)在选优结束后执行。测量结果只写入调试报告，不改变后续批次的执行方案。单图调试在一次图执行结束时统一保存新增的分区规格。[整网调试](02_usage.md#model-report)跳过单图对比和分区补测，退出作用域时集中生成各图详情并更新索引。

<details>
<summary>采样次数、并发和重试</summary>

常规搜索用 MSPTI 每轮采集 4 批，每批执行 8 次，轮换方案顺序后取各批平均耗时的中位数。多内核方案按整份计划排序，保留同一批次中每次启动的贡献。

一次多分区 FX 图执行共享一个按需启动的 MSPTI 订阅。外层 [`tuning_session()`](02_usage.md#draft) 可跨图复用，最外层退出时停止。预热、校验和正常执行留在调用方的流上。已知内核序列的候选在独立 NPU 流上计时，只接收目标设备和流的计算内核记录。

每个计时窗口同步后先调用 `flush_all()` 交付主机端已解析的记录。若目标流的记录数量不足，部分数据可能仍在设备或 MSPTI 读取缓冲区中。采集器保持订阅和回调不变，按接口能力请求交付。

- 支持 `msptiActivityIsEnabled` 时，确认内核采集已开启后，临时停用该类活动，让 MSPTI 排空缓冲区，再调用 `flush_all()` 并恢复内核采集。
- 缺少该查询的旧版 MSPTI（如 26.0）停用活动时不会排空缓冲区。采集器尝试通过已加载的驱动接口 `halProfDataFlush` 刷新当前逻辑设备的 STARS SoC 日志通道（驱动头文件中的 `CHANNEL_STARS_SOC_LOG_BUFFER`，值为 50）。每个窗口最多请求一次，接口缺失或返回失败时继续等待 MSPTI 交付。

上述同步调用返回后，若仍缺记录，每隔 1 毫秒重试 `flush_all()`，最多轮询 100 毫秒。以目标流实际收到的记录为准，采齐后按启动时间排序，逐次核对内核名称、顺序和有效耗时。轮询超时、刷新或恢复采集失败、记录不匹配时，丢弃该窗口并单独启停 MSPTI 重测。无法识别硬件流、缺少 `flush_all()` 或启动序列未知（如原生 Torch 比较）时，直接使用独立采集。

混合调度预选、原生比较和只有一个有效候选的水平调优缓存验证可先每轮采集 16 次。预选仅用于提出混合方案。原生比较要求同一方案每轮领先其余方案超过 7% 才提前结束。缓存验证还要求缓存方案胜出，且各方案的轮间极差均不超过各自中位数的 2%。后两种比较未能提前结束时，每轮另采 8 批，每批 8 次。默认方案与缓存方案同时参选时直接进行完整采样。

检测到外部采集或其他线程持有订阅时，后端跳过选优计时。后端优先查询 MSPTI 会话状态，缺少该接口时查询内核活动状态。两种查询均缺失时，无法可靠识别外部订阅。多流记录若无法可靠分离，不采用本次样本。单流混入其他线程的启动时，可以切换流补测。缺少 MSPTI 等情况会尝试 `torch_npu.profiler`。设备执行或同步异常直接抛出。

临时测量故障可在下次匹配时重试，连续失败时重试间隔逐步增加到 32 次匹配。各输入规格独立计数。无法区分多流记录或原生分区只有复制操作时不重试。[并发与重试测试](../tests/ascend/test_partition_reuse.py)

</details>

<a id="partition-plans"></a>

## 6. 第二次调用会复用什么

再次调用 `compiled(x, bias)` 时，如果只改变输入数值，后端通常可以直接执行上次选中的计划，跳过编译、参考校验和计时。

如果把 `x` 从 7 行改成 8 行，示例中的 `dynamic=False` 可能让 Dynamo 重新捕获一张图，新图会创建自己的分区。在**同一张 FX 图内**，每个分区按最近使用顺序最多保留 [16 个静态执行计划](../tests/unit/test_partition_cache.py)。新规格需要单独准备，切回旧规格时仍可能命中先前的计划。

<details>
<summary>复用计划时怎样检查输入、管理设备流上的存储？</summary>

对于存储偏移为零且地址按 4 个元素对齐的输入，分区可以用 PyTorch 的批量张量检查复核最近计划的形状、步幅、类型、设备和梯度要求。每批仍检查偏移、实际指针对齐、负号标记和 NPU 物理格式。即使同一张量的形状和步幅不变，原地格式转换也可能改变存储布局。因此[布局检查](../src/torch_tilelang/layout.py)只复用查询函数，每次都读取当前格式。优先直接读取 Torch 注册算子返回的整数格式码，接口不可用时使用 `torch_npu.get_npu_format`。

批量检查不可用或未命中时，分区重新构造完整签名并查询计划缓存。命中已验证的计划后，执行器直接建立本次调用的槽位，省去再次逐个检查相同规格的开销。独立调用 `build_runner` 返回的执行器时仍完整检查输入。

[计划选择](../src/torch_tilelang/partition.py)还会区分类型、设备、梯度和混合精度状态、步幅、存储偏移是否为零、地址对齐类别及物理布局。例如同样长的两个连续切片可能需要不同的访存宽度。矩阵乘精度和视图分派只在计划依赖它们时检查。准备成功后才更新缓存。实测胜出的 Torch 计划和能力回退也可按相同条件复用。

索引值可以逐批变化，内核每次读取当前输入。编译和执行时，框架都不会为了检查索引范围或偏移顺序而把向量读回主机。具体取值约束见[成对索引与分段求和](operators.md#indexing)。

分区要求输入位于同一计算设备，允许整型索引和偏移向量留在 CPU 上。[TorchGraphRunner](../src/torch_tilelang/runtime.py) 每次在当前流上登记 NPU 输入，按需将 CPU 向量复制到计算设备。执行器按计划分配输出、启动内核，并在每个中间值最后一次使用后释放对应槽位。`record_stream` 保护存储生命周期，跨流读写依赖仍需调用方用事件或 `wait_stream` 保证。

</details>

<a id="zero-kernel-plan"></a>

<details>
<summary>为什么有的计划显示已编译，内核数却是零？</summary>

以普通 FX 图里的 `x.to(y.relu().dtype)` 为例，转换只需要 ReLU 结果的类型，计算本身可以消去。若两边类型相同，转换也会消去，最终返回 `x`。

这样的分区仍经过首次校验，保留必要的视图操作，跳过融合与计时。报告显示 `compiled=True`、`kernel_count=0`，调用计入 `compiled_calls`。[真机用例](../tests/ascend/test_capability_execution.py)

</details>

<details>
<summary>除了执行计划，哪些编译结果可以复用？</summary>

| 作用范围 | 复用内容 |
| --- | --- |
| 一次分区搜索 | [KernelPool](../src/torch_tilelang/runtime.py) 按编译配置与 TIR 结构复用已编译内核。搜索结束即释放，底层 TileLang 仍有自己的编译缓存。 |
| 水平融合调优 | [调优器](../src/torch_tilelang/autotune.py)搜索组宽、核数、线程数及可用的向量宽度。内存与 SQLite [各保存最多 128 组参数](../src/torch_tilelang/schedule_cache.py)。命中后仍须校验和实测，失效时重新搜索。 |

即使缓存的分组方案比未分组的基线快，也可能比默认分组慢。两种分组方案同时参选时，调优器交替测量整个分区的内核累计耗时。两者都达到改写收益门槛时，若缓存方案相对默认方案的耗时中位数降幅不超过 2%，则优先采用默认方案并更新缓存。缓存方案未通过校验或未达到收益门槛时重新搜索。复用已选定的执行计划时无需再次计时。

调优参数键包含计算图、输入规格、设备、编译目标、依赖版本与默认调度。默认数据库在 `$XDG_CACHE_HOME/torch_tilelang/autotune.sqlite3`，未设置时使用 `~/.cache` 作为缓存根目录。`TORCH_TILELANG_AUTOTUNE_CACHE` 可指定其他文件，空字符串关闭磁盘缓存。

</details>

---

**下一篇 · [项目路线图 →](04_roadmap.md)**　看两组首次校验未覆盖的输入，再了解动态批量和其他扩展的验收目标。
