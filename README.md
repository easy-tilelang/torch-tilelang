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
- 开启 `fusion="profile"` 后，校验数值，按设备内核累计耗时比较融合与未融合的编译方案。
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

compiled = torch.compile(
    model.eval(),
    backend="tilelang",
    dynamic=False,
    options={"partition_policy": "ordered", "fusion": "profile"},
)

with torch.inference_mode():
    output = compiled(*inputs)
```

示例显式开启有序分区和融合选优。默认分区策略为 `conservative`，可选融合默认关闭。首次调用包含编译、校验和选优开销，后续相同输入规格的调用可以复用执行计划。

默认编译目标为 AscendC。在 `options` 中加入 `"target": "pto"` 可切换到 PTO。TileLang 根据目标自动选择执行适配器。详见[后端选择](docs/install.zh.md#5-后端选择)。

## torch-tilelang 架构设计

```mermaid
flowchart TD
    A["PyTorch 程序"] --> B["TorchDynamo 捕获 FX 计算图"]
    B --> C["检查算子、输入规格与读写依赖，划分子图"]
    C --> D["可编译分区"]
    C --> E["保留原生调用"]
    D --> F["转换为 TVM Relax 和 TIR"]
    F --> G["应用昇腾调度，通过 TileLang 编译内核"]
    G --> H["校验数值，按配置实测融合候选"]
    H --> I["按图中依赖执行，分区间传递 PyTorch 张量"]
    E --> I
```

**分区决定哪些计算交给编译器，融合决定哪些计算可以共享一次内核启动。** 一个分区可以生成多个内核。

用户自定义的 Python 函数或模块，只要能被捕获并展开成受支持的 PyTorch 算子，就可以参与编译。对于图中仍为不透明调用的自定义算子，框架保留其原有实现。`ordered` 策略在原位置执行这些调用，并分别编译其前后满足条件的连续区域。

## 如何判断优化是否有效

在 `options` 中加入 `"diagnostics": True`，检查耗时较高的计算是否进入编译分区、最终启动了哪些内核。内核数量减少本身不能保证加速。

比较不同后端时，固定设备、输入和计算精度，先以 Eager 校验输出，再分别预热并重复测量。每次推理累加设备内核耗时，各组取中位数。**相对 Eager 的设备加速比 = Eager 中位数 ÷ 对应后端中位数**。这个指标不包含主机提交任务的间隙。评估图回放等调度优化时，还需单独测量端到端延迟。
