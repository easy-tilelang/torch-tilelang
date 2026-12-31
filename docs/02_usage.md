# 使用与调试

[← 安装与首次运行](01_install.md) · 第 2 / 4 篇 · [编译原理 →](03_compilation.md)

<a id="debug"></a>

## 1. 确认三个算子有没有融合

打开[上一步](01_install.md#first-run)生成的调试报告 `index.html`。页面顶部应显示 **3 个 FX 算子、1 个分区**。这说明 PyTorch 捕获的计算图（FX 图）里有三个调用，且都进入了同一个分区。接下来要看它们实际启动了几个内核。

| 在报告里找 | 如何判断 |
| --- | --- |
| 分区融合 | 在「分区选优与规格」中展开 `tilelang_partition_0`。「启动 3 → 1」表示融合成功，仍为 3 表示分开执行。 |
| 执行计划 | 筛选「融合」，展开第 1 次启动。若合并成功，「FX 节点」包含 `add`、`relu` 和 `mul`。可以查看上下游、缓冲区形状、设备源码和调度后 TIR。 |
| 候选与调优记录 | 如果没有融合，查看「算子融合」和警告，区分构建失败、校验未通过、计时不可用或收益不足。 |

**整图和分区采用不同的对照。** 两者都比较 NPU 计算内核的累计耗时，排除编译时间和主机提交间隙。加速比大于 1 表示最终方案更快。

- **FX 图实测**用原生 PyTorch（Eager）的耗时中位数除以最终 TileLang 方案的耗时中位数。两种实现使用同一批输入，各预热 10 次，交替测量 7 轮，每轮各执行 64 次，取每轮单次平均耗时的中位数。报告数据中的 launches 按启动顺序记录内核，同名内核分别统计，融合内核只计一次。
- **编译阶段设备计算耗时**用融合前的 TileLang 基线与该分区的最终方案比较。开启 [`compare_native`](#options) 后，最终方案也可能是原生 Torch。若显示「未测量」，仍可从启动列表确认是否融合。

只有一个通过校验且可安全重放的 TileLang 分区覆盖整张 FX 图时，才进行整图对比。Eager 和 TileLang 使用相同的输入。请确保[索引和偏移](operators.md#indexing)取值合法，并在重放期间保持输入不变。

遇到分区外调用、多个分区、回退、选中原生 Torch、零内核计划或自定义分派时，报告跳过整图重放。可在 `report.json` 中查看原生边界、分区状态及 `run.timing_error`。采集不可用或内核序列无法核对时，也会保留已生成的编译产物。

点击「运行日志」可搜索决策事件和警告，文本保存在同目录的 `run.log`。`report.json` 的 `run.timings` 保存整图及逐次启动的样本，`device_summary` 汇总分区耗时，各分区的原始样本保存在 `versions[].device` 中。

<a id="model-report"></a>

### 一次推理产生多张 FX 图时，如何查看整网报告

用 `model_report` 包住编译和实际推理。仍需通过 `debug` 开启图调试。每个调试根目录会为这次运行生成一份汇总，退出作用域时终端打印 `run-*/graphs.html` 的路径。

```python
from torch_tilelang.debug import model_report

with model_report("推理") as metrics:
    compiled = torch.compile(model, backend="tilelang", options={"debug": True})
    with torch.inference_mode():
        output = compiled(*inputs)
    metrics["设备"] = str(inputs[0].device)
```

终端打印的 `run-*/graphs.html` 与同目录下的 `run.json` 包含本次调用的图、分区数和应用写入 `metrics` 的信息。作用域内没有执行图时不生成新报告。运行中途抛出异常时，已完成的图和异常信息仍会保存。

根目录的 `graphs.html` 展示最近一次生成的总览。单图和整网报告都在写完新索引后原子替换旧索引。若同名文件没有本工具的索引标记，或该路径是符号链接，后端会保留原文件并发出警告。此时仍可通过终端打印的路径查看本次报告。

总览中的色块按各图的执行计划排列。紫色表示多个 FX 节点进入同一个内核，绿色表示独立编译的内核。Torch 原生分区按整体展示，分区外节点单列。点击色块可跳转并展开对应行，按名称搜索或通过「FX 依赖图」追踪上下游。再次点击同一链接会保留展开状态。点击行标题或箭头可以收起面板。浏览器允许会话存储时，在同一标签页刷新会恢复已展开的面板。`report.json` 中 `plan` 对应这些行，`edges` 用从 0 开始的下标连接它们。每个分区的 `current` 指向最后选中的规格，`versions` 保留历次编译记录。

「分区基线 → 最终调用」统计各分区最后选中的计划，包括选中原生分区时记录的内核。分区外节点、未捕获的计算和多次调用不计入该数字。查看整网实际启动次数和设备加速比请用 [`--benchmark`](#end-to-end)。

**执行计划的「设备耗时」按内核启动顺序展示。** 每行取该次启动在多轮 MSPTI 采样中的耗时中位数，单位为 µs。条形长度以本图最慢的已测内核为基准。点击列标题可按耗时排序，再点一次恢复启动顺序。同名内核按各自的启动位置分别统计。

整网 `--debug` 复用最终选中方案的选优样本，不额外重放或同步。若候选未被采用，展示基线的采样值。只有一个方案且没有计时、采集失败、原生执行或回退时，缺少独立内核耗时的行显示 `—`。缺少分区耗时的图不计算分区合计。单独使用 `debug=True` 时仍按上面的规则补测分区，若有整张 FX 图的重放结果则优先展示该次重放的内核耗时。

在 `report.json` 中，`versions[].device.launch_device_ms` 按轮次和启动位置保存分区样本，`plan[].ms` 保存页面使用的中位数，两者单位均为毫秒。各行中位数相加可能与分区总耗时的中位数略有差异。整网加速比请用 [`--benchmark`](#end-to-end) 测量。

<details>
<summary>从性能分析工具里的内核名反查 FX 节点和代码</summary>

打开调试报告根目录下的 `graphs.html`，搜索内核名或 TileLang 内核名中 `_kernel` 前的 8 位 ID。点击匹配项可跳到对应分区。也可按 FX 节点名或图的哈希查找。短 ID 可能重复，请结合图、分区和启动顺序核对。

在运行示例的目录执行以下命令。第一条列出报告，第二条搜索包含 `relu` 的记录。使用自定义目录时，将 `--root` 改为该目录。

```bash
python -m torch_tilelang.lookup
python -m torch_tilelang.lookup relu --root ./torch_tilelang_debug
```

跨图索引只收录每份计划最终选中的内核。候选与原始样本保存在单图目录的 `report.json` 里，设备样本使用毫秒，页面汇总使用微秒。分享报告前请检查本地路径、源码和常量，并保留相对目录结构。

</details>

## 2. 看一次原生调用如何改变分区

运行[混合分区示例](../examples/ascend/operators/partition.py)。它把[上一个例子](01_install.md#first-run)中的 ReLU 换成 `sin`，再用两组形状相同、数值不同的输入调用同一个编译函数。

```bash
python examples/ascend/operators/partition.py
```

打开新报告的「FX 与断点」，对照原生调用和各分区的「FX 来源」。

| 调用 | 所属位置 |
| --- | --- |
| `add` | `tilelang_partition_0` |
| `sin` | PyTorch 原生调用，报告列出未纳入编译的原因 |
| `mul` | `tilelang_partition_1` |

两份报告都有 3 个 FX 调用。`fullgraph=True` 要求 PyTorch 完整捕获函数，后端仍可以把这张图分成两段。

终端显示两个分区各执行了 2 次编译计划，回退次数都是 0。`sin` 在划分时就留给了 PyTorch。如果已划入分区的计算在运行时遇到不支持的输入或精度模式，整个分区会改用原始 PyTorch 计算，这才计为一次**分区回退**。

**两份报告中 `device_summary` 的合计不能直接比较。** 它只对各分区最新规格的耗时中位数求和，第二份报告里的 `sin` 在分区外，没有计入。要评估编译收益，请用同一个函数和相同输入对照原生 PyTorch，先核对输出，再分别预热并[测量全图的内核累计耗时](benchmarks.md)。

<a id="partition-report"></a>

<details>
<summary>从 Python 读取分区信息和调用次数</summary>

命中已有执行计划时，后端会更新调用计数和当前选中的规格。[混合分区示例](../examples/ascend/operators/partition.py)用 `capture` 包装 [make_backend](../src/torch_tilelang/backend.py) 返回的后端，保存运行器的 `graph_report`，在两次调用后读取最新计数。计数不含校验、预热和计时。

示例已启用 `debug=True`。在 `capture` 中可通过 `run.graph_report.debug_report_path` 读取该图的 `index.html` 路径，也可以在遍历 `reports` 时读取 `report.debug_report_path`。未开启调试模式时，该字段为 `None`。

| 现象 | 核对位置与含义 |
| --- | --- |
| 有分区外调用 | `report.native_nodes` 列出原生调用及原因。若要排查更早的 Dynamo 图捕获中断，可设置 `TORCH_LOGS=graph_breaks`。 |
| 整图执行原始 FX | 查看 `report.fallback_reason`，例如图上有前向钩子或没有可编译分区。 |
| 分区执行 TileLang 计划 | `compiled_calls` 增加。查看 `kernels`、`target_backend` 和 `execution_backend`。有些计算被消去后会生成[零内核计划](03_compilation.md#zero-kernel-plan)。 |
| 实测选中 Torch | `native_calls` 增加。`backend_decision` 记录与 Torch 的比较，`fusion_decision` 记录 TileLang 内部选择。 |
| 分区不满足编译条件 | `fallback_calls` 增加，查看该分区的 `fallback_reason`。 |

</details>

<a id="scope"></a>

## 3. 接入自己的计算

先选择一段可以重复运行的前向计算。建议从同一张 NPU 上的连续 FP16、BF16 或 FP32 张量开始。每一维的大小都应是固定的正整数。使用 `torch.inference_mode()` 可避免输入需要梯度时触发回退。具体算子、类型和布局限制见[算子与能力速查](operators.md#operators)。

假设 `module` 已放到 NPU 上，`inputs` 是传给它的位置参数元组。下面用原生 PyTorch 直接执行一次作为对照，这种执行方式也叫 eager。如有原位写入、随机操作或可变状态，请保证两次运行的初始状态一致。

```python
import torch

module.eval()
compiled = torch.compile(module, backend="tilelang", dynamic=False, options={"debug": True})
with torch.inference_mode():
    expected = module(*inputs)
    actual = compiled(*inputs)
    torch.testing.assert_close(actual, expected)
```

再用一组形状和类型相同、数值不同的输入调用同一个 `compiled`，重复对照。复用计划时后端通常跳过数值校验。如果计算依赖极小值或零的符号，请额外检查[极值和零符号的复验范围](04_roadmap.md#known-limits)。

<a id="end-to-end"></a>

### 运行整网推理示例

在仓库根目录运行以下命令。示例都用固定随机种子生成合成数据，无需下载数据或权重。[图文生成](#multimodal)运行一条有状态的请求，[Draft 整网测速](#draft)单独比较草稿网络和 Eager 的设备耗时。分类和推荐在 NPU 上做 FP32 推理，默认运行 **4 批，每批 256 条，共 1,024 条样本**。

四个示例共用[运行参数](../examples/ascend/end_to_end/_common.py)。无参数运行 Eager。单独指定 `--debug` 或 `--benchmark` 会自动选择 TileLang，两者互斥。分类和推荐用同一组权重、输入逐批对照 Eager，输出任务指标和最大绝对误差，超出容差会指出失败批次。

- **查看执行计划**用 `--debug`。推理结束后打印[整网报告](#model-report)的绝对路径。默认目录 `torch_tilelang_debug/` 已被 Git 忽略，可传 `--debug build/my-report` 指定目录。
- **测设备计算加速比**用 `--benchmark`。先校验结果并结束编译选优，再交替测量 Eager 和 TileLang。终端打印 `Device speedup (eager / TileLang)` 和 `summary.json` 绝对路径。默认在 `build/measurement/` 下创建独立目录，`--output DIR` 可指定尚不存在的目录。每轮的原始调用保存在 `round-*/calls.json`。

| 示例 | 采集方式 | 每轮每种实现的范围 |
| --- | --- | --- |
| 分类、推荐 | `torch_npu.profiler`，各预热 10 次，配对 8 轮 | 每轮 64 次前向，循环取已校验的批次，用设备标记划分每次调用，并交叉核对 CSV 和 trace |
| 独立 Draft | MSPTI，各预热 3 次，配对 8 轮 | 一次草稿请求，分别给出预填充、解码、请求合计 |
| 图文生成 | MSPTI，各预热 3 次，配对 8 轮 | 从各自的预填充快照恢复，只测主模型与草稿模型的两步解码 |

每轮统计同一范围内的 NPU 计算内核耗时，包含原生计算和重复启动。先求每轮 TileLang 耗时与 Eager 耗时之比，再取 8 轮比值中位数的倒数，写入 `device_speedup`。大于 1 表示设备计算变快。终端另列两边各自的耗时中位数，直接相除可能与配对统计略有差异。编译、校验、缓存恢复及主机提交间隙不计入设备计算。JSON 中另记拷贝、主机和带采集开销的端到端耗时。使用上述命令时请关闭其他性能采集器。

#### 分类

[分类脚本](../examples/ascend/end_to_end/classification.py)在 CPU 上训练三层全连接网络。调整每批样本数和推理批数不会改变训练后的权重。默认使用 1,024 条测试样本。若只需 256 条，脚本会取前 256 条。超过 1,024 条时，脚本按原分布补足样本。

```bash
python examples/ascend/end_to_end/classification.py --debug
python examples/ascend/end_to_end/classification.py --benchmark
python examples/ascend/end_to_end/classification.py --backend=tilelang --batch-size=128 --num-batches=2
```

汇总行显示分类准确率。启用编译后，「预测一致」显示与 Eager 预测类别相同的样本数 / 总样本数。

#### 推荐

[推荐脚本](../examples/ascend/end_to_end/recommendation_dlrm.py)把 13 个稠密特征映射成一个 16 维向量。每条样本还从 4 张嵌入表中各查 5 个 ID，用 `EmbeddingBag` 分别求和，得到另外 4 个 16 维向量。脚本取 5 个向量两两之间的 10 个点积，与稠密分支的 16 维输出拼接，再通过全连接层和 Sigmoid 生成一个分数。

```bash
python examples/ascend/end_to_end/recommendation_dlrm.py
python examples/ascend/end_to_end/recommendation_dlrm.py --debug
python examples/ascend/end_to_end/recommendation_dlrm.py --benchmark
python examples/ascend/end_to_end/recommendation_dlrm.py --backend=tilelang --batch-size=4
```

汇总行显示所有批次合计的输出形状 `(总样本数, 1)` 和分数的全局最小值、最大值。权重随机初始化，分数仅用于验证推理。

在调试报告中查看四次查表是否合并为 `fused_bag_*`，可在 TIR 中确认 `tl.graph_schedule` 为 `grouped_embedding_bag`。再检查矩阵乘和下三角索引是否合并为 `indexed_dot`。后续批次用新的查表索引验证输出。

<a id="multimodal"></a>

#### DeepSeek-V4.1-Flash 微缩图文生成

[生成脚本](../examples/ascend/end_to_end/deepseek_v41_flash.py)在单张 NPU 上运行 1 层视觉编码器、6 层文本主干和 3 层 DSpark 草稿模型。输入为 13 个图文 token，预填充生成第一个 token，随后用主模型自己的输出连续解码两步。每步还会生成 3 个草稿 token，供检查草稿前向。示例不执行推测解码的接受或拒绝流程，合成权重仅用于验证计算。

示例自带[模型和参考算子](../examples/ascend/end_to_end/_deepseek_v41_flash/)，使用 NumPy、SymPy 以及支持 FP4、FP8 和 E8M0 存储类型的 PyTorch。可用 PyTorch 2.12.0 和 `torch_npu` 2.12.0.post2 运行。使用 PTO 前请先[检查工具链](01_install.md#toolchain)。

```bash
python examples/ascend/end_to_end/deepseek_v41_flash.py
python examples/ascend/end_to_end/deepseek_v41_flash.py --debug
python examples/ascend/end_to_end/deepseek_v41_flash.py --benchmark
TILELANG_DEFAULT_TARGET=pto python examples/ascend/end_to_end/deepseek_v41_flash.py --backend=tilelang
```

**编译范围。** 视觉编码和预填充走 Eager。解码时，在主模型和草稿模型的每层注意力与前馈网络之前，编译 [`SublayerInput`](../examples/ascend/end_to_end/_deepseek_v41_flash/model.py) 的静态计算，涵盖混合系数投影、Sinkhorn 交替归一化、加权求和与 RMSNorm。量化、稀疏注意力、专家路由和 KV 更新仍由 PyTorch 执行。

**如何验收。** 位置 0、13、14 的主模型 logits 形状均为 `(1, 128)`。启用编译后，两个模型实例从同一组权重和输入出发，各自更新缓存。脚本逐步核对主模型和草稿的 token、logits、草稿置信度，以及滑窗、压缩、索引和 Engram 的有效缓存。超出容差会报告出错的位置与字段。

用 TileLang 时，两步解码中的主模型和草稿模型都必须实际执行 TileLang 内核。汇总行中的分区外节点只统计捕获的子图，计划内核数也只描述各分区当前的执行计划。`--debug` 生成一份[整网报告](#model-report)，可查看数值校验结果、各张图的融合和原生调用。

<a id="draft"></a>

#### 单独测量 Draft 整网加速比

[草稿网络脚本](../examples/ascend/end_to_end/deepseek_v41_draft.py)使用上面的微缩配置。主模型先按顺序生成每一步的 token 和隐藏状态，随后脚本只保留独立的三层 `Draft` 模块和输入。每轮从空的滑窗 KV 缓存开始，预填充写入 13 个位置，再从位置 13 开始连续解码，每步预测 3 个候选 token。默认解码两步，传入 `--decode-steps 16` 可覆盖位置 13～28，包括滑窗在位置 16 和 24 两次回绕。

```bash
python examples/ascend/end_to_end/deepseek_v41_draft.py --backend=tilelang
python examples/ascend/end_to_end/deepseek_v41_draft.py --backend=tilelang --decode-steps 16
python examples/ascend/end_to_end/deepseek_v41_draft.py --debug
python examples/ascend/end_to_end/deepseek_v41_draft.py --benchmark
TILELANG_DEFAULT_TARGET=pto python examples/ascend/end_to_end/deepseek_v41_draft.py --backend=tilelang
```

预填充和解码分别调用 `torch.compile`。解码时，编译图接收长度固定的位置张量，例如位置 13 传入 `[13, 14, 15, 16]`，第一项对应主模型，后三项对应草稿块。图内用它读取旋转位置编码，并用第一项对窗口大小取余，写入对应的 KV 槽位。滑窗已满时，各步共用同一组注意力索引。位置递增只改变张量的值。MoE 根据输入动态选择专家，仍允许 Dynamo 分图，专家收到的 token 数变化也可能触发新图编译。

`--benchmark` 的两种实现复用相同的预生成位置张量和注意力索引。两种实现使用相同的权重和主模型输入，逐步核对候选 token、logits、置信度和每层 KV 缓存。

TileLang 在一次多分区 FX 图执行中尽量复用 MSPTI。若设备只在停止订阅后交付记录，下一分区会重新订阅。像这个示例一样，预热会触发多张图编译时，可以用 [`tuning_session()`](../src/torch_tilelang/compat/profiler.py) 把同一线程上的选优采集延长到整个预热阶段。首次需要计时时才启动，命中已有计划不会启动采集。MSPTI 订阅由整个进程共享，请在退出作用域后再启动外部性能采集器。

通过 `ASCEND_RT_VISIBLE_DEVICES` 指定可见设备后，后端用 ACL 将 PyTorch 的设备编号和流句柄映射到 MSPTI 记录中的设备号和流号。检测到外部 PyTorch 性能分析器或其他 MSPTI 采集时，后端暂停选优计时，先使用已通过校验的方案，待外部采集结束后再择机重测。

```python
from torch_tilelang import tuning_session

compiled = torch.compile(model, backend="tilelang")
with tuning_session():
    for inputs in warmup_batches:
        compiled(*inputs)
```

`--benchmark` 统计草稿网络的原生算子、KV 更新和输出头，排除主模型和解码索引准备。`--debug` 只执行校验和整网报告，避免把独立测速计入调试调用次数。

已有的 `--backend=tilelang` 单独运行方式继续使用原来的 9 轮测速。该方式的 Eager 保留整数位置路径，终端「整网合计」取两边耗时中位数之比。请用同一条命令做跨版本比较。

#### 命令行参数

| 命令行参数 | 行为 |
| --- | --- |
| 不传参数 | 直接运行 Eager。也可显式指定 `--backend=` 或 `--backend=eager`。 |
| `--benchmark` | 对比 Eager 和 TileLang，不能与 `--debug` 一起使用。 |
| `--output DIR` | 仅适用于 `--benchmark`，目录已存在时会报错。 |
| `--target ascendc` 或 `--target pto` | 选择 TileLang 并覆盖环境变量中的编译目标。 |
| `--backend=名称` | 使用已注册的 `torch.compile` 后端，如 `tilelang`、`npugraph_ex`。 |
| `--debug` 或 `--debug=./reports` | 脚本将 `True` 或指定目录传给 TileLang 的 `debug` 选项。其他后端按原方式运行，并提示跳过调试报告。 |
| `--device npu:1` | 指定可见设备的逻辑编号，默认使用 `npu:0`。 |
| `--decode-steps 16` | 仅独立 Draft。默认解码 2 步。当前最大序列长度为 32，扣除 13 个提示位置和 3 个草稿位置后，可选 1～16 步。 |
| `--batch-size=4` | 仅分类和推荐。每批推理的样本数，须为正整数，默认 256。 |
| `--num-batches=2` | 仅分类和推荐。推理批数，须为正整数，默认 4。 |

<a id="options"></a>

## 4. 按需设置后端选项

`options` 对应 [GraphConfig](../src/torch_tilelang/config.py)。常规运行可以省略它。单图调试按需补测耗时，补测结果不参与选优。[整网调试](#model-report)仅复用选优数据。

| 后端选项 | 默认值 | 何时设置 |
| --- | --- | --- |
| `target` | 读取 `TILELANG_DEFAULT_TARGET`，未设置时为 AscendC | 显式传 `"ascendc"` 或 `"pto"` 可覆盖环境设置。`"ascendc"` 和未设置时均指定 `mcpu="dav-3510"`，传 `"ascend"` 则沿用 TileLang 对原始目标的解析。先检查[对应工具链](01_install.md#toolchain)。 |
| `debug` | `False` | 传 `True` 开启调试模式，记录日志、生成[调试报告](#debug)，并在满足条件时进行整图性能对比。默认在 `./torch_tilelang_debug` 下为每次图编译创建单独目录。也可直接传入输出目录字符串。 |
| `compare_native` | `False` | 传 `True` 让可安全重复执行的分区与原生 Torch 比较耗时。计时有效且 TileLang 收益不足时采用 Torch。[比较条件](03_compilation.md#native-comparison) |

目标不可用、基线编译或校验失败、设备执行异常都会直接报错。可选的优化方案若构建失败、校验不符或收益不足，后端会保留已验证的方案。用 `debug=True` 查看分区事件和警告，配合「融合前 Relax」和「选中方案 Relax」对比内核边界。

---

**下一篇 · [编译原理 →](03_compilation.md)**　回到第一份 ReLU 报告，沿着「原始 FX」「融合前 Relax」和「TIR」追踪同一段计算。
