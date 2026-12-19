# 使用与诊断

[← 安装与首次运行](01_install.md) · 第 2 / 4 篇 · [编译原理 →](03_compilation.md)

<a id="diagnostics"></a>

## 1. 确认三个算子有没有融合

打开[上一步](01_install.md#first-run)生成的 `index.html`。页面顶部应显示 **3 个 FX 调用、1 个分区、0 个分区外调用**。这说明 PyTorch 捕获的计算图（FX 图）里有三个调用，且都进入了同一个分区。接下来要看它们实际启动了几个内核。

| 在报告里找 | 如何判断 |
| --- | --- |
| 分区融合 | 看 `tilelang_partition_0` 这一行。基线启动 3 次，「最终启动数」为 1 表示融合成功，仍为 3 表示分开执行。 |
| 执行计划 | 点击融合组或查看「规格 1」下的「算子融合」。融合时，`add`、`relu` 和 `mul` 都列在第 1 次启动的「FX 来源 / 算子 / 模块」中。可在同一行查看调度后 TIR 和设备源码。 |
| 候选与调优记录 | 如果没有融合，查看「结果与原因」，区分构建失败、校验未通过、计时不可用或收益不足。 |

**两处加速比的基线不同。** 两者都比较 NPU 计算内核的累计耗时，排除编译时间和主机提交间隙。加速比大于 1 表示最终方案更快。

- **FX 图诊断实测**用原生 PyTorch（Eager）的耗时中位数除以最终 TileLang 方案的耗时中位数。两种实现使用同一批输入，各预热 10 次，交替测量 7 轮，每轮各执行 64 次，取每轮单次平均耗时的中位数。「算子耗时」按启动顺序列出内核，同名内核分别统计，融合内核只计一次。
- **编译阶段设备计算耗时**用融合前的 TileLang 基线与该分区的最终方案比较。开启 [`compare_native`](#options) 后，最终方案也可能是原生 Torch。若显示「未测量」，仍可从启动列表确认是否融合。

只有一个通过校验且可安全重放的 TileLang 分区覆盖整张 FX 图时，才进行整图对比。遇到分区外调用、多个分区、回退、选中原生 Torch、零内核计划、动态索引检查或自定义分派时，报告会说明跳过原因。采集不可用或内核序列无法核对时，也会保留已生成的编译产物。

点击「运行日志」可搜索编译事件、选优原因和计时摘要，文本保存在同目录的 `run.log`。`report.json` 的 `run.timings` 保存整图及逐次启动的样本，`device_summary` 汇总分区耗时，各分区的原始样本保存在 `versions[].device` 中。

<details>
<summary>从性能分析工具里的内核名反查 FX 节点和代码</summary>

打开诊断根目录的 `graphs.html`，搜索内核名或 TileLang 内核名中 `_kernel` 前的 8 位 ID。点击匹配项可跳到对应分区和启动位置。也可按 FX 节点名、模块路径或图的哈希查找。短 ID 可能重复，请结合图、分区和启动顺序核对。

在运行示例的目录执行以下命令。第一条列出报告，第二条搜索包含 `relu` 的记录。使用自定义目录时，将 `--root` 改为该目录。

```bash
python -m torch_tilelang.lookup
python -m torch_tilelang.lookup relu --root ./torch_tilelang_debug
```

跨图索引只收录每份计划最终选中的内核。候选与原始样本保存在单图目录的 `report.json` 里，设备样本使用毫秒，页面汇总使用微秒。分享报告前请检查本地路径、源码和常量，并保留相对目录结构。

</details>

## 2. 看一次原生调用如何改变分区

把[首次运行示例](01_install.md#first-run)中的返回语句改为 `return torch.sin(x + bias) * bias`，其余代码不变，重新运行。打开这次打印的新报告，点击「FX 与断点」，查看「分区 / 原生边界」一列。

| 调用 | 所属位置 |
| --- | --- |
| `add` | `tilelang_partition_0` |
| `sin` | PyTorch 原生调用，报告列出未纳入编译的原因 |
| `mul` | `tilelang_partition_1` |

两份报告都有 3 个 FX 调用。`fullgraph=True` 要求 PyTorch 完整捕获函数，后端仍可以把这张图分成两段。`sin` 在划分时就留给了 PyTorch。如果已划入分区的计算在运行时遇到不支持的输入或精度模式，整个分区会改用原始 PyTorch 计算，这才计为一次**分区回退**。

**两份报告的「合计」不能直接比较。** 它只对各分区最新规格的耗时中位数求和，第二份报告里的 `sin` 在分区外，没有计入。要评估编译收益，请用同一个函数和相同输入对照原生 PyTorch，先核对输出，再分别预热并[测量全图的内核累计耗时](benchmarks.md)。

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

再用一组形状和类型相同、数值不同的输入调用同一个 `compiled`，重复对照。复用计划时后端通常跳过数值校验。如果计算依赖极小值或零的符号，请额外检查[两类已知数值差异](04_roadmap.md#known-limits)。

<a id="end-to-end"></a>

### 运行整网分类示例

在仓库根目录运行[分类脚本](../examples/ascend/end_to_end/test_torch_compile_classification.py)。脚本用固定随机种子生成数据，在 CPU 上训练三层全连接网络，再在 NPU 上做 FP32 推理。无需下载数据或安装 pytest。

```bash
python examples/ascend/end_to_end/test_torch_compile_classification.py --backend=tilelang --debug
```

先看终端的准确率、最大绝对误差和 1,024 条样本中与 Eager 预测一致的条数。再看内核启动次数和加速比，打开终端打印的 `index.html` [核对融合效果](#diagnostics)。计时使用首批 256 条输入，后续同规格批次复用执行计划。

| 命令行参数 | 行为 |
| --- | --- |
| 省略 `--backend`、传 `--backend=` 或 `--backend=eager` | 直接运行 Eager，显示准确率。 |
| `--backend=名称` | 使用已注册的 `torch.compile` 后端，如 `tilelang`、`npugraph_ex`。用相同权重和输入对照 Eager 校验输出。 |
| `--debug` 或 `--debug=./reports` | 使用 TileLang 时启用性能对比、日志和报告。其他后端保留原执行方式并提示跳过诊断。 |
| `--device npu:1` | 指定可见设备的逻辑编号，默认使用 `npu:0`。 |

<a id="options"></a>

## 4. 按需设置后端选项

`options` 对应 [GraphConfig](../src/torch_tilelang/config.py)。常规运行可以省略它。诊断模式会写文件，必要时还会补测耗时，补测结果不参与选优。

| 后端选项 | 默认值 | 何时设置 |
| --- | --- | --- |
| `target` | 读取 `TILELANG_DEFAULT_TARGET`，未设置时为 AscendC | 显式传 `"ascendc"` 或 `"pto"` 可覆盖环境设置。先检查[对应工具链](01_install.md#toolchain)。 |
| `debug` | `False` | `True` 开启[整图性能对比与诊断报告](#diagnostics)，默认在 `./torch_tilelang_debug` 下为每次图编译创建单独目录。也可传入输出目录字符串。 |
| `compare_native` | `False` | 传 `True` 让可安全重复执行的分区与原生 Torch 比较耗时。计时有效且 TileLang 收益不足时采用 Torch。[比较条件](03_compilation.md#native-comparison) |

目标不可用、基线编译或校验失败、设备执行异常都会直接报错。可选的优化方案若构建失败、校验不符或收益不足，后端会保留已验证的方案。遇到 `No Ascend graph schedule applies` 时，用 `debug=True` 重新运行，在报告中找到「构建失败」的方案。如果有「失败方案 IR」链接，打开它可查看未能调度的函数。

<a id="partition-report"></a>

<details>
<summary>可选实验 · 从 Python 读取分区信息和调用次数</summary>

前面的 HTML 报告记录每次准备的方案，命中已有计划时不会重复导出。要在测试中核对实际执行次数，可用 [make_backend](../src/torch_tilelang/backend.py) 保存运行器的 `graph_report`。下面独立运行两次包含 `sin` 的计算，输入规格相同，数值不同。

```python
import torch
import torch_npu
from torch_tilelang import make_backend

def compute(x, bias):
    return torch.sin(x + bias) * bias

reports = []
backend = make_backend()

def capture(gm, example_inputs):
    run = backend(gm, example_inputs)
    reports.append(run.graph_report)
    return run

compiled = torch.compile(compute, backend=capture, fullgraph=True, dynamic=False)
with torch.inference_mode():
    bias = torch.randn(65, device="npu:0")
    for _ in range(2):
        x = torch.randn(7, 65, device="npu:0")
        torch.testing.assert_close(compiled(x, bias), compute(x, bias))

report, = reports
print([(node.name, node.reason) for node in report.native_nodes])
for p in report.partitions:
    print(p.node_names, p.kernel_count, p.compiled_calls, p.native_calls, p.fallback_calls)
```

第一行列出 `sin` 及保留原因。接下来两行分别对应加法和乘法，每行的四个数应为 `1 2 0 0`，表示每次启动一个内核，两次都执行编译计划。后三项是分区的累计调用次数，不含校验、预热和计时。内核和决策字段则对应当前计划。

| 现象 | 核对位置与含义 |
| --- | --- |
| 有分区外调用 | `report.native_nodes` 列出原生调用及原因。若要排查更早的 Dynamo 图捕获中断，可设置 `TORCH_LOGS=graph_breaks`。 |
| 整图执行原始 FX | 查看 `report.fallback_reason`，例如图上有前向钩子或没有可编译分区。 |
| 分区执行 TileLang 计划 | `compiled_calls` 增加。查看 `kernels`、`target_backend` 和 `execution_backend`。有些计算被消去后会生成[零内核计划](03_compilation.md#zero-kernel-plan)。 |
| 实测选中 Torch | `native_calls` 增加。`backend_decision` 记录与 Torch 的比较，`fusion_decision` 记录 TileLang 内部选择。 |
| 分区不满足编译条件 | `fallback_calls` 增加，查看该分区的 `fallback_reason`。 |

</details>

---

**下一篇 · [编译原理 →](03_compilation.md)**　回到第一份 ReLU 报告，沿着「原始 FX」「融合前 Relax」和「完整 TIR 文件」追踪同一段计算。
