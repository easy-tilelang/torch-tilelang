# 用 torch-tilelang 加速 PyTorch 推理

torch-tilelang 是面向昇腾 NPU 的 `torch.compile` 后端。你可以保留 PyTorch 模型的结构、权重和输入接口，**把算子融合、内核生成和性能选优交给编译器**。

当一串小算子反复读写中间张量时，框架会尝试把它们合成一个内核，减少启动和访存开销。它对照原生 PyTorch 校验结果，在设备上实测候选方案，并复用选定的执行计划。暂不支持的操作仍可由 PyTorch 执行。

<a id="results"></a>

## DLRM 设备侧加速比 2.45×

本次实测以原生 PyTorch（Eager）为基准，衡量 TileLang 在整网前向中的加速效果。两条路径使用相同输入，按 **NPU 计算内核累计耗时**配对统计。

- 设备为 Ascend950DT_9574，编译目标为 AscendC，推理精度为 FP32。
- 每批 256 条，共 1,024 条样本。逐批数值校验通过，最大绝对误差为 1.79e-7。

> 本次采集期间，TileLang 的端到端耗时高于 Eager。实际请求延迟还受主机提交、数据搬运和同步等待影响。

**阅读指引**　接入模型看第 1 节，理解编译原理看第 2 节。第 3 节介绍调试与测速，第 4 节介绍算子和内核扩展。

<a id="run"></a>

## 1. 接入已有模型

当前支持**静态形状的前向推理**。输入规格稳定、会反复执行且中间张量读写频繁的计算，最值得优先尝试。训练、反向传播和通用动态形状暂不支持。

### 准备环境

- 运行环境需要 Python 3.10 或更高版本、昇腾 NPU，以及相互匹配的 PyTorch、torch_npu 和 CANN。TileLang 需启用 `USE_ASCEND=ON` 构建，并使用配套 TVM。
- 默认使用 AscendC，目标架构为 `dav-3510`。加载 CANN 的 `set_env.sh` 后，确认终端可以找到 bisheng 编译器。
- 设备选优需要 MSPTI 采集库和 Python 模块 `mspti`。首次推理前请关闭其他性能采集器。

<details>
<summary>已验证的版本组合与 PTO 额外依赖</summary>

已验证的环境为 Python 3.12.16、PyTorch 2.12.0+cpu、torch_npu 2.12.0、CANN 9.3.0 和 TileLang 0.1.16（提交 `01b1ffb0`）。其中 torch_npu 提供 NPU 支持。

PTO 还需要 PTODSL 和 ptoas。此版本的 PTO 工具链仅支持 a5 架构，默认配置为 `PTO_ARCH=a5`。

</details>

### 安装并检查后端

在仓库根目录，用运行模型的 Python 安装后端，保留已有依赖。

```bash
python -m pip install \
  --no-deps -e .
```

用同一解释器新开进程，导入 `torch`、`torch_npu` 和 `torch_tilelang`。确认 `torch.npu.is_available()` 返回 True，且在 `torch._dynamo` 中调用 `lookup_backend("tilelang")` 能找到本仓后端。

<details>
<summary>遇到设备不可用或 InvalidBackend 时检查什么</summary>

- 设备不可用时，检查昇腾设备是否可见，CANN 环境是否加载，PyTorch 与 torch_npu 的版本是否匹配。
- `command -v bisheng` 可检查编译器路径。若无输出，重新加载 CANN 环境。
- 找不到后端时，检查运行和安装使用的解释器是否一致，确认 `torch_tilelang.__file__` 指向当前仓库的 `src/torch_tilelang/`。

</details>

### 配置推理入口

1. 将模型和浮点输入放到同一张 NPU，调用 `model.eval()`。在 `torch.inference_mode()` 下执行前向，避免梯度计算导致分区回退。
2. 统一两条路径的精度设置。使用 FP32 矩阵乘时，将 `torch.npu.matmul.allow_hf32` 设为 False。
3. 在请求循环外将模型传给 `torch.compile`，设置 `backend="tilelang"` 和 `dynamic=False`。后续按原来的参数调用返回的编译对象。

首次接入建议开启调试。下列选项通过 `torch.compile` 的 `options` 字典传入。

| 选项 | 作用 |
| --- | --- |
| `debug` | 设为 True 或指定目录，生成调试报告 |
| `target` | 选择 `ascendc` 或 `pto` |
| `compare_native` | 设为 True，将原生执行纳入分区选优 |

调试和原生性能比较默认关闭。省略目标时优先读取环境变量 `TILELANG_DEFAULT_TARGET`，未设置时使用 AscendC。

### 确认生效后再测速

**首次调用包含捕图、编译、校验和选优。** 用相同权重和输入对照 Eager 与编译后的模型输出。再换一批同规格、不同数值的输入，确认复用计划后结果仍与 Eager 一致。

打开终端打印的报告，在「执行计划」中确认目标计算标为「编译」或「融合」。正式推理时，用关闭调试的配置创建编译对象，预热后在请求间复用。

<a id="pipeline"></a>

## 2. 从模型到 NPU 内核

PyTorch 捕获计算图，TileLang 编译单个内核。**torch-tilelang 负责连接这两步**，决定哪些操作一起编译、哪些中间结果可以省掉，以及哪套执行计划更快。

```mermaid
flowchart TD
    model["PyTorch 前向"] -->|TorchDynamo 捕获| fx["FX 计算图"]
    fx --> plan["torch-tilelang 分区与分组"]
    plan --> tir["生成 TIR 函数"]
    tir -->|TileLang 编译| kernel["设备内核"]
    tir -.->|调试导出| relax["Relax"]
    classDef torch fill:#fff3e4,stroke:#bc7625,color:#783e09
    classDef backend fill:#e8f2ff,stroke:#4979bc,color:#123969
    classDef device fill:#e6f6ef,stroke:#378467,color:#14573f
    class model,fx torch
    class plan,tir backend
    class kernel device
    style relax fill:#f5f6f8,stroke:#8994a2,color:#334155
```

### 哪些操作可以一起编译

TorchDynamo 捕获前向中的 PyTorch 调用和依赖，把 FX 计算图（`GraphModule`）交给后端。框架将连续、无副作用且受支持的操作划成分区，其余调用保留在原位置由 PyTorch 执行。

首次执行分区时，框架根据真实输入推导中间张量的形状、类型和布局，记录每个结果的生产者和使用者，形成值图。

### 哪些中间张量可以省掉

**分区决定哪些操作一起编译，分组决定哪些操作共用一次内核启动。** 一个分区可以包含多个分组。规划器从必须写出的结果向上游追踪，寻找三类优化机会。

- **融合上下游计算。** 若中间结果的所有使用者都在同一组，且形状、类型和计算方式兼容，就可以在内核内部直接传递。分组外的操作或模型输出仍需要这个值时，必须保留它。
- **合并独立分支。** 互不依赖且计算规模、布局满足条件的分支可以共用一次启动，各自写出结果。
- **改写子图。** 当一段计算满足改写规则时，直接计算下游需要的部分，减少多余的计算和临时存储。

### TIR 如何变成设备内核

TIR 描述单个内核的线程分工、访存和计算步骤。框架为每个需要计算的分组生成 TIR 函数 `PrimFunc`，直接交给 `tilelang.compile`。只改变视图的分组可以复用原存储，无需启动内核。

编译缓存未命中时，TileLang 分离主机和设备代码。AscendC 直接编译、链接出设备二进制。PTO 会先生成临时目标文件 `.o`，再链接并提取设备二进制。两条路径最终都通过昇腾运行时 ACL 加载和启动内核。

**Relax 是可选的导出路径。** 在线编译直接使用 TIR。调试时，框架将已有计划导出为 Relax 模块，在主函数中用 `R.call_tir` 串联内核，展示张量如何在内核间传递。

<details>
<summary>查看两种编译目标的中间产物与离线导出方式</summary>

已验证的 TileLang 版本默认使用 `tvm_ffi` 执行后端。

- AscendC 由 bisheng 编译 `tl_kernel.asc`，再由 ld.lld 链接得到 `tl_kernel.aibin`。
- PTO 先将 `kernel.ptodsl.py` 转为 `kernel.pto`，再由 ptoas 生成 `kernel.fatobj.o`。bisheng 将其链接为 `lib_kernel.so`，工具链从中提取设备二进制。

离线接口 `fx_to_relax` 可从 FX 图和输入规格导出 Relax 模块，跳过在线测速选优。

</details>

### 首次选优与后续复用

减少启动次数也可能降低并行度。为判断融合究竟节省了多少时间，框架比较**整个分区的设备计算耗时**。

```mermaid
flowchart TD
    input["检查分区输入"] -->|新规格| choose["校验选优"]
    input -->|已缓存| reuse["复查精度"]
    choose -->|保存计划| run["按计划执行"]
    reuse -->|检查通过| run
    classDef backend fill:#e8f2ff,stroke:#4979bc,color:#123969
    classDef cached fill:#e6f6ef,stroke:#378467,color:#14573f
    class input,choose,run backend
    class reuse cached
```

1. 框架从逐算子的 TileLang 基线出发，尝试融合、改写子图或调整线程数和访存宽度。对照原始分区校验输出结构、数值、类型、步幅和存储共享关系，剔除构建或校验失败的优化候选。
2. 默认比较合格的 TileLang 方案，收益不足或不稳定时保留基线。启用 `compare_native` 后，若实测相对原生执行的加速不足，该分区会选用 PyTorch。
3. 输入形状、类型、步幅、设备、对齐等规格匹配，且精度检查通过时，运行时复用计算步骤和内核。每次执行都从当前张量读取数据。

<a id="debug"></a>

## 3. 调试与性能对比

### 在报告中确认实际执行路径

在 `torch.compile` 的 `options` 中将 `debug` 设为 True 或报告目录路径。执行一次前向后，打开终端打印的 `index.html`。默认报告保存在 `torch_tilelang_debug/` 下，每张 FX 图有独立目录。

在「执行计划」中搜索目标算子，展开对应行，核对 FX 节点、内核及执行路径。

| 路径 | 报告含义 |
| --- | --- |
| 编译 | 使用 TileLang 内核 |
| 融合 | 多个 FX 节点共用一次启动 |
| 视图 | 复用存储，无需计算内核 |
| 原生 | 分区外调用，或选优后采用 PyTorch |
| 回退 | 运行时检查未通过 |

看到「原生」时，若有「查看选优」且执行后端为 torch，说明框架实测后选择了 PyTorch。分区外的调用会列出未编译原因。遇到「回退」时，按提示核对梯度状态、矩阵乘精度和输入布局。

若找不到目标算子，先核对页面底部的「FX 源码」。如果图中缺少这段计算，启动进程前设置 `TORCH_LOGS=graph_breaks`，定位 TorchDynamo 中断捕获的位置。

### 定位耗时与融合问题

点击「设备耗时」排序，展开最慢的内核。横杠表示未单独采集。点击「查看选优」，在「分区选优与规格」中找到标为「当前」的规格，对照基线和选中方案的启动次数、设备耗时及采用原因。

- 没有融合候选时，检查中间结果是否还有组外使用者，以及形状、类型和布局是否兼容。
- 候选未被采用时，区分构建失败、校验失败和实测收益不足。
- 无法计时时，检查 MSPTI 是否可用，退出其他采集器后重新运行。

<details>
<summary>一次前向产生多张 FX 图时，如何汇总报告</summary>

开启调试，使用 `torch_tilelang.debug` 模块的 `model_report` 上下文管理器，传入报告标题，在上下文内完成编译和推理。退出后打开终端打印的 `graphs.html`，从汇总页进入各图的执行计划。

多图报告复用分区选优数据，跳过单图额外重放。分区耗时合计会漏掉分区外的计算。

</details>

<details>
<summary>深入排查时，如何对照原始记录与生成的内核</summary>

- 图目录下的 `fx.txt` 记录捕获的调用。`run.log` 记录候选决策和警告。
- `report.json` 中的 `native_nodes` 列出分区外调用，`fallback` 记录整图回退原因。
- 在 `status` 中按分区查看编译调用（`compiled_calls`）、选优后原生调用（`native_calls`）及回退调用（`fallback_calls`）的累计次数。`fallback_reason` 仅反映分区最近一次调用。
- 分区目录中的 `baseline.py` 和 `selected.py` 是两份 TileLang 计划的 Relax 表示。即使最终选择 PyTorch，这两份文件也可能存在。确认执行了 TileLang 后，按启动序号检查 `launch-*.tir` 和可用的设备源码 `launch-*.txt`。

</details>

<a id="your-model"></a>

### 比较性能前，先确定测量范围

- **分区选优**比较 TileLang 逐算子基线和优化候选，用于评估融合或调度的收益。
- **FX 图实测**比较同一张图的 Eager 与 TileLang。仅在一个编译分区覆盖全图、可安全重放且采集成功时显示。
- **整网测速**比较完整前向，计入仍由 PyTorch 执行的操作。判断接入收益请看这一项。

### 测量自己的模型

1. 固定权重、输入、设备、精度和初始状态。关闭调试，核对双方输出。完成编译和选优后，分别预热 Eager 和编译后的模型。
2. 用 `torch_npu.profiler` 交替采集两条路径的 NPU 活动。在设备时间线上标记每次前向的起止边界并同步，排除标记自身的耗时。
3. 在采集目录 `ASCEND_PROFILER_OUTPUT` 下打开 `task_time.csv`。按每次前向筛选 `kernel_type` 以 KERNEL 开头的记录，累加 `task_time(us)`。原生内核和同名内核的每次启动都要计入。

**设备侧加速比 = Eager 设备计算耗时 ÷ TileLang 设备计算耗时**

同一组输入下，加速比大于 1 表示设备计算加快。仓库脚本汇总多组测量时，先按组计算「TileLang 耗时 ÷ Eager 耗时」，取比值的中位数后求倒数。直接用两项独立的耗时中位数相除，结果可能不同。

### 读取仓库的整网测速结果

仓库的整网推理脚本将调试和测速分开运行。

- `--debug` 生成 HTML 执行报告。
- `--benchmark` 打印配对加速比和测速结果的保存位置。

**终端加速比对应测速目录下 `summary.json` 中的 `device_speedup`。**

静态前向按每组的平均耗时配对，单次前向数据见 `per_call_median`。有状态请求按计入阶段的累计耗时配对，先看 `scope` 确认是否包含预填充，再看 `total.per_request_median`。

<details>
<summary>设备计算加快，请求延迟为何没有下降</summary>

在同一统计范围内，对照 `eager` 和 `compiled` 两组数据。

| 字段 | 关注点 |
| --- | --- |
| `compute_ms` | 计算内核累计耗时是否下降 |
| `launches` | 计算内核启动次数是否减少 |
| `copies` | 是否引入额外拷贝 |
| `host_ms` | 主机提交是否变慢 |
| `end_to_end_ms` | 计入同步等待后是否仍有收益 |

评估实际服务延迟时，关闭性能采集，单独测量真实请求路径。

</details>

<a id="extend"></a>

## 4. 扩展算子和设备内核

先在报告中找到目标 FX 调用。框架不认识该调用时，从算子规则入手。若已经编译但耗时较长，优先检查分组和内核调度。

下面按开发目标列出改动范围。框架文件路径均相对于 `src/torch_tilelang/`，测试目录相对于仓库根目录。

### 为已有算子增加调用入口

在 `semantics/` 下找到对应规则，用 `@rule` 登记内部操作名和 FX 捕获的目标。函数和 ATen 重载传对象，Tensor 方法传方法名。核对参数顺序、默认值和输出语义。已有规则和内核都适用时，补齐入口即可进入验证。

<details>
<summary>按运算类型查找语义文件</summary>

| 职责 | 文件 |
| --- | --- |
| 逐元素运算 | `elementwise.py` |
| 归约运算 | `reductions.py` |
| 矩阵运算 | `matrix.py` |
| 索引操作 | `indexing.py` |
| 注册规则和参数绑定 | `rules.py` |
| 展开模块调用 | `modules.py` |

</details>

### 新增逐元素运算

1. 在 `semantics/elementwise.py` 用 `@rule` 注册入口，检查类型、形状、布局和参数限制，给出不支持的原因。若另建规则文件，需在 `semantics/analysis.py` 中导入。
2. 规则接收内部操作名和绑定后的参数，返回 `Value`。用 `Spec` 描述输出规格，`args` 保存输入依赖和参与计算的标量，`attrs` 保存静态属性。
3. 将内部操作名加入 `planning.py` 的 `MAP`，在 `device/vector.py` 的 `_OPERATIONS` 中登记表达式。向量内核负责索引和访存，按 `args` 顺序传入单个位置的 FP32 标量，再把结果转回输出类型。

> 支持转置输入或带非零偏移的切片时，还要核对 `semantics/layout.py` 的 `check_read`。确认内核能正确处理实际步幅、索引和地址对齐后，再放宽读取限制。

### 新增专用内核

新算子先完成入口注册和输出推导。分组由 `planning.py` 规划，`device/__init__.py` 中的 `emit` 按组内运算选择生成器。

| 分组条件 | 生成器 |
| --- | --- |
| 全为逐元素运算 MAP | `device/vector.py` |
| 含矩阵运算 MATRIX | `device/matrix.py` |
| 含归约运算 REDUCE | `device/reduce.py` |

在 `device/` 下新建模块，将生成器接入上述分派函数，避免落入默认的 segments 分支。生成器接收分组、可用核数、每块线程数和向量宽度，返回用 `@T.prim_func` 定义的内核。

<details>
<summary>实现生成器时的接口和缓存约定</summary>

- `emit` 的形参依次为 `group`、`cores`、`threads` 和 `width`。按 `group.nodes` 描述组内计算，用 `tl.graph_schedule` 标识调度。
- 先绑定 `group.inputs`，再绑定 `group.outputs`。运行时分配输出，内核读取本次调用传入的缓冲区。
- 影响代码生成的静态差异要体现在 `device/__init__.py` 的 `signature` 或 `Schedule` 中，防止不同规格误用同一内核。
- 涉及新归约操作时，核对 `runtime.py` 的 `_REDUCTIONS`。它用于跟踪哪些输出依赖归约，内核分派仍由设备模块负责。

</details>

### 扩展融合或改写子图

在 `planning.py` 中，`_can_inline` 判断上游计算能否并入当前分组。需要替换一段计算时，在 `rewrite` 中实现匹配和改写。检查输入约束和全部使用者，保留组外仍需读取的结果。

新增融合策略时，在同一文件的 `Policy` 中声明策略，在 `optimizer.py` 的 `_strategies` 中生成候选。保留原基线用于校验和性能对比。

### 优化已有内核的调度

如果只需调整线程数或访存宽度，在 `device/__init__.py` 的 `alternatives` 中增加候选并限定适用条件。让框架使用相同输入实测整个分区，检查新调度是否被采用、累计耗时是否下降。

<a id="verify"></a>

### 验证扩展

先用 `python -m pytest` 指定新增的测试文件，确认实际执行了目标路径。随后在仓库根目录运行回归测试，测试环境需安装 pytest 8 或更高版本。

```bash
python -m pytest tests/unit
python -m pytest tests/ascend
```

第二条命令覆盖 AscendC 和 PTO。按工具链选择测试范围，并用 `-ra` 查看跳过原因。

- `-m "not pto"` 排除 PTO 用例。
- `-m pto` 只运行 PTO 用例。

#### 通过标准

1. 在 `tests/unit/` 检查输出规格、分组和改写。覆盖符合条件的输入，也检查相邻形状、其他类型、额外依赖和不支持的布局。
2. 在 `tests/ascend/` 检查 TIR 和设备源码。用真机报告确认目标 FX 节点进入预期内核，对照 Eager 验证数值、形状、类型、步幅和存储共享关系。更换输入数据，验证计划复用。
3. 在相同条件下交替测量修改前后的默认路径。比较设备计算耗时、启动次数和拷贝次数，同时检查未命中新优化的负载有无退化。

---

对输入规格稳定、反复执行的模型，先保留原有写法，让框架寻找融合机会。**用执行报告确认哪些计算发生了变化，用整网测速判断实际收益。** 当瓶颈集中在特定计算上，再将优化写成同类模型也能复用的规则或内核。
