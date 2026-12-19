# torch-tilelang

**用 PyTorch 表达计算，让编译器把适合一起执行的算子融合成高效的设备内核。**

`torch-tilelang` 是面向昇腾 NPU 推理的实验性 PyTorch `torch.compile` 后端。它从用户的 PyTorch 计算图中选出受支持的子图，通过 TileLang 编译为设备内核，并与其余 PyTorch 操作一起执行。目前主要支持静态形状的前向推理。

[安装与验证](docs/install.zh.md) · [编译流程走读](docs/ascend-walkthrough.zh.md) · [项目路线图](docs/roadmap.zh.md) · [文档索引](docs/README.md)

## 为什么做算子融合

垂直融合让连续算子共享片上中间结果，减少全局内存读写。水平融合让独立、相似的计算共享一次内核启动，减少启动开销。

## 四种 `torch.compile` 后端有什么区别

| 维度 | [`inductor`（默认）](https://docs.pytorch.org/docs/stable/generated/torch.compile.html) | [`npu`](https://gitcode.com/Ascend/torchair/blob/master/docs/zh/overview.md) | [`npugraph_ex`](https://gitcode.com/Ascend/torchair/blob/master/docs/zh/npugraph_ex/quick_start.md) | `tilelang` |
| --- | --- | --- | --- | --- |
| 技术路线 | 通用图编译 | 昇腾图编译 | 图捕获与回放 | 设备内核编译 |
| 核心技术 | TorchInductor | TorchAir + GE | ACL Graph + FX | TVM Relax + TileLang |
| 优化重点 | 算子融合与代码生成 | 图优化与执行 | 减少主机调度开销 | 算子融合与设备调度 |

## 为什么选择 torch-tilelang

- 用标准 PyTorch 表达计算，无需手写 TileLang 内核。
- 根据计算语义融合算子、消除冗余计算，按输入规格和硬件能力选择调度方案。
- 自动校验候选方案，按 NPU 计算内核的累计耗时选择执行方案。
- 通过[编译诊断](docs/ascend-walkthrough.zh.md#一键查看编译诊断)从内核名称反查 FX 节点、调度前后的 TIR 和融合决策。

## 什么场景适合尝试 torch-tilelang

| 使用场景 | 建议优先评估的后端 |
| --- | --- |
| 静态推理中有大量可融合的小算子 | `tilelang`、`inductor` |
| 自动生成 TileLang 内核，或扩展融合与调度规则 | `tilelang` |
| 主要耗时集中在厂商自定义算子 | `npu`、`npugraph_ex` |
| 设备经常等待主机下发任务 | `npugraph_ex` |
| 训练或反向传播 | `inductor` |

## 如何使用

按[安装手册](docs/install.zh.md)准备好昇腾环境和支持 Ascend 的 TileLang 后，即可对已有的 PyTorch 模块使用 `backend="tilelang"`。以下假设 `model` 和输入张量 `inputs` 已放在同一张 NPU 上。

```python
import torch

compiled = torch.compile(model.eval(), backend="tilelang")

with torch.inference_mode():
    output = compiled(*inputs)
```

首次调用时，后端按 FX 执行顺序划分连续区域，用原生 Torch 校验编译结果，默认只在 TileLang 的调度和融合方案之间实测选优。FX 图缺少中间张量信息时，后端会尝试[推导形状、类型和布局](docs/ascend-walkthrough.zh.md#planning-facts)，让已知不支持的调用留在 Torch，相邻算子仍可编译。交替使用多种输入规格时，每个分区最多复用 16 个[执行计划](docs/ascend-walkthrough.zh.md#partition-plans)。具体范围见[算子支持表](docs/architecture-v2.zh.html#operators)。

通过 `options` 可设置以下参数。

| 参数 | 默认值 | 用法 |
| --- | --- | --- |
| `target` | `TILELANG_DEFAULT_TARGET`，未设置时为 AscendC | `"pto"` 选择 PTO，`"ascendc"` 选择 AscendC。[编译目标](docs/install.zh.md#5-后端选择) |
| `debug` | `False` | `True` 启用与 Eager 的性能对比和[编译报告](docs/ascend-walkthrough.zh.md#一键查看编译诊断)，计时结果仅用于诊断。默认写入 `./torch_tilelang_debug`，也可指定目录字符串。 |
| `compare_native` | `False` | 传入 `options={"compare_native": True}`，让可安全重复执行的分区额外与原生 Torch 比较耗时。计时有效且 TileLang 未达到[收益阈值](docs/ascend-walkthrough.zh.md#native-comparison)时，执行原生 Torch 分区。 |

## torch-tilelang 架构设计

```mermaid
flowchart TD
    A["PyTorch 程序"] --> B["TorchDynamo 捕获 FX 计算图"]
    B --> C["补充中间张量规格，检查算子与读写依赖，按序分区"]
    C --> D["可编译分区"]
    C --> E["保留原生调用"]
    D --> L{"输入签名和运行条件匹配已有计划？"}
    L -->|是| I
    L -->|否| F["按实际操作数复核准入，转换为 TVM Relax 和 TIR"]
    F -->|明确超出支持范围| J["用 Torch 执行该分区的原始 FX"]
    F --> G["应用昇腾调度，通过 TileLang 编译内核"]
    G --> H["校验数值，实测调度与融合候选"]
    H --> M{"开启 compare_native 且分区可安全重放？"}
    M -->|否，默认| I["按图中依赖执行，分区间传递 PyTorch 张量"]
    M -->|是| K["对比整个分区的 TileLang 与 Torch 耗时"]
    K -->|选中 Torch| J
    K -->|保留 TileLang| I
    E --> I
    J --> I
```

**分区决定哪些计算交给编译器，融合决定哪些计算可以共享一次内核启动。** 一个分区可以生成多个内核。

用户自定义的 Python 函数或模块，只要能被捕获并展开成受支持的 PyTorch 算子，就可以参与编译。对于图中仍为不透明调用的自定义算子，框架保留其原有实现。后端在原位置执行这些调用，并分别编译其前后满足条件的连续区域。

## 如何判断优化是否有效

昇腾示例按用途分为[算子与子图验证](examples/ascend/operators/)和[整网推理](examples/ascend/end_to_end/)。按[安装手册](docs/install.zh.md)配置好环境后，在仓库根目录运行[三层全连接分类示例](examples/ascend/end_to_end/test_torch_compile_classification.py)。默认使用 Eager。要对比 TileLang 与 Eager 的性能并保存报告，运行以下命令。

```bash
python examples/ascend/end_to_end/test_torch_compile_classification.py --backend=tilelang --debug
```

示例是一个可独立运行的 Python 文件，使用固定种子生成合成数据，在 CPU 上训练，在 NPU 上推理。无需下载数据或安装 pytest。可用 `--backend` 选择当前环境中支持该计算的 `torch.compile` 后端，例如 `--backend=npugraph_ex`。

| 参数 | 行为 |
| --- | --- |
| 省略 `--backend`、`--backend=` 或 `--backend=eager` | 直接运行 PyTorch Eager，输出分类准确率。 |
| `--backend=名称` | 用指定后端编译整图，用相同权重和输入与 Eager 校验 1,024 条样本，显示准确率、误差和预测一致数。 |
| `--debug` | 使用 TileLang 时，对比内核启动次数和耗时，在终端显示条形图和加速比，同时保存日志、编译产物与离线报告。其他后端和 Eager 会提示并跳过 TileLang 诊断，保持所选执行方式。 |
| `--device npu:1` | 指定可见的逻辑设备，默认使用 `npu:0`。 |

调试时每次运行在 `./torch_tilelang_debug/` 下创建独立目录，也可用 `--debug=./reports` 指定根目录。打开终端打印的 `index.html`，可查看 `run.log`，从算子耗时或分区融合表跳转到对应的 FX 节点、TIR 和设备源码。报告记录 FX 图的数值校验和计时，示例在终端另外显示整个测试集的准确率、预测一致数和最大绝对误差。

示例的整图计时使用首批 256 条 FP32 输入。预热后交替测量 Eager 与 TileLang 共 7 轮，每轮每种实现执行 64 次，计算该轮每批的平均内核累计耗时，最后取 7 轮的中位数。加速比小于 1 表示本次 TileLang 较慢。发生回退或无法确认内核序列时，报告会说明原因并跳过加速比。

在自己的程序中，使用 `backend="tilelang"` 并传入 `options={"debug": True}` 即可生成同样的报告。「编译阶段设备计算耗时」单独列出每个分区的原始 TileLang 基线、最终方案、内核数和加速比。计时不可用时，报告会标明原因。参见[分区选优的采样、并发与重试规则](docs/ascend-walkthrough.zh.md#selection-timing)。

比较不同后端时，固定设备、输入和计算精度，先以 Eager 校验输出，再分别预热并重复测量。每次推理累加设备内核耗时，各组取中位数。**相对 Eager 的设备加速比 = Eager 中位数 ÷ 对应后端中位数**。这个指标不包含主机提交任务的间隙。评估图回放等调度优化时，还需单独测量端到端延迟。
