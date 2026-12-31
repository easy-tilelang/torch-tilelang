# 使用说明

torch-tilelang 为 `torch.compile` 提供 `tilelang` 后端，可直接编译 PyTorch 模型，在昇腾 NPU 上推理。

## 从源码安装

使用 Python 3.10 及以上版本，预先安装相互匹配的 PyTorch、`torch_npu` 和支持昇腾的 TileLang。确保 NPU 可见，在仓库根目录执行以下命令，按实际安装位置调整 CANN 路径。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python -m pip install -e . --no-deps
python -c 'import torch, torch_npu, tilelang, torch_tilelang
print(torch.npu.get_device_name(0))'
```

安装会注册 `tilelang` 后端。`--no-deps` 保留现有依赖。最后一条命令应打印 NPU 型号。

## 编译并校验一次推理

```python
import torch
import torch_npu

def model(x, bias):
    return torch.relu(x + bias) * bias

x = torch.randn(7, 65, device="npu:0")
bias = torch.randn(65, device="npu:0")
run = torch.compile(model, backend="tilelang", dynamic=False)
with torch.inference_mode():
    y = run(x, bias)
    torch.testing.assert_close(y, model(x, bias))
    print(y.shape)  # torch.Size([7, 65])
```

使用自己的模型时，先调用 `model.eval().to("npu:0")`，并将输入放在同一设备上。首次推理会触发编译和选优，后续复用 `run`。

## DLRM 设备加速比约 2.4×

在 Ascend950PR 上，每批 512 个合成样本，每个样本含 13 个稠密特征和 4 路查表输入。示例使用 FP32 并关闭 HF32。测速前关闭其他性能采集器。

```bash
OMP_NUM_THREADS=2 python examples/ascend/end_to_end/recommendation_dlrm.py \
    --target ascendc --batch-size 512 --benchmark
```

脚本先逐批对照 eager 校验输出，再用相同输入配对测速。最大绝对误差为 1.79 × 10⁻⁷。每次前向的计算内核启动次数从 20 次降到 11 次，累计耗时中位数从 85.88 µs 降到 36.41 µs。

终端显示 **`Device speedup` 为 2.35×**。脚本对编译版与 eager 的设备计算耗时比取中位数，再取倒数。该指标不含主机提交及同步等待，本次端到端耗时未缩短。完整结果保存在 `build/measurement/` 下本次测速目录的 `summary.json` 中。

实测环境为 Python 3.12.3、PyTorch 2.12.0+cpu、torch_npu 2.12.0.post2、CANN 9.3.0、TileLang 0.1.16（`d0e9cb08`）和 torch-tilelang（`076623d`）。主机进程绑定 8 个逻辑核。

<div style="break-after: page; page-break-after: always;"></div>

# 实现原理

torch-tilelang 根据算子间的数据依赖决定哪些计算可以合并，再用设备实测结果选择执行方案。

## 从模型到 NPU

| 阶段 | 框架做了什么 |
| --- | --- |
| 模型 → FX 图 | 首次执行编译后的模型时，TorchDynamo 捕获前向计算，将记录算子、参数和依赖关系的 FX 图交给 `tilelang` 后端。 |
| FX 图 → 分区 | 后端检查算子语义、数据类型和布局，把连续且可安全编译的计算划为分区。其余节点留在原位置，由 PyTorch 执行。 |
| 分区 → 张量 IR | 收到实际输入后，框架用 `Value` 表示计算及其依赖，用 `Spec` 记录形状、类型和布局。规划器从输出反向遍历，按依赖分组，确定哪些中间结果需要写回内存。 |
| 张量 IR → TIR | 每个计算组生成一个 TIR 函数（`PrimFunc`），描述并行任务、访存和计算。只改变视图的操作无需单独启动内核。 |
| TIR → 设备代码 | 以 Ascend C 为例，`tilelang.compile` 对 TIR 做目标相关变换，由代码生成器（CodeGen）生成 Ascend C 源码，再由毕昇编译器编成设备二进制。 |
| 执行计划 → 结果 | 运行时按依赖顺序准备输出张量、启动选中的内核，把分区结果交回 FX 图。后续调用满足输入规格和精度约束时可复用计划。 |

**Relax 在哪里？** IR 是中间表示的统称。在线编译从张量 IR 直接生成 TIR。离线导出时，`fx_to_relax` 将静态计划写入 TVM 的 `IRModule`。其中，Relax 的 `main` 用 `call_tir` 描述调用顺序和张量传递，TIR 描述内核内部的计算。调试报告也用这种形式展示计划。

## DLRM 的 20 次内核启动如何降到 11 次

| 计算 | 可采用的优化 | 节省的开销 |
| --- | --- | --- |
| 5 组线性层和 ReLU | 中间结果没有其他用途时，在矩阵计算写回前完成激活。 | **10 → 5**，省去中间张量的读写。 |
| 4 路独立查表求和 | 将 4 路 `EmbeddingBag` 合并到一个内核，分别写出各路结果。 | **4 → 1**，减少 3 次启动。 |
| 批量矩阵乘和索引 | 5 个向量两两交互时，`indexed_dot` 只计算严格下三角对应的 10 个点积。若其他节点需要完整矩阵，则保留原计算。 | **2 → 1**，省去每个样本的 5 × 5 矩阵及其读写。 |

实测每批 512 个样本。两次拼接、最后一层线性计算和 Sigmoid 仍独立执行，共 4 次启动。

框架先对照原分区校验数值、布局和存储共享关系，再比较各方案执行整个分区的 NPU 计算内核累计耗时。收益不稳定时保留 TileLang 基线。默认选优只比较编译方案，整网与 eager 的差距需单独测速。

<div style="break-after: page; page-break-after: always;"></div>

# 调试方法

先确认数值校验通过，再从调试报告中找出耗时最高的内核，追溯到对应的 FX 节点。

## 生成并打开报告

在仓库根目录运行 DLRM 示例。指定 `--debug` 后，示例会自动选择 TileLang 后端。

```bash
python examples/ascend/end_to_end/recommendation_dlrm.py \
    --target ascendc --batch-size 512 --debug build/dlrm-debug
```

调试自己的模型时，将 `model` 设为推理模式，用同一 NPU 上的输入元组 `inputs` 执行一次。

```python
run = torch.compile(model, backend="tilelang", dynamic=False,
                    options={"debug": True})
with torch.inference_mode():
    result = run(*inputs)
```

`True` 默认写入 `torch_tilelang_debug/`，也可改为目录字符串。用浏览器打开终端 `TileLang HTML report` 后的路径。整网示例在 `run-*/graphs.html` 点击「查看执行计划」，单图直接打开 `graph-*/index.html`。

单图目录下，`fx.txt` 保存 FX 图，`report.json` 记录执行计划和回退原因。分区目录下，`baseline.py` 和 `selected.py` 展示选优前后的计划，`launch-N.tir` 和可选的 `launch-N.txt` 保存 TIR 和设备源码。

## 从现象定位瓶颈

| 观察到的现象 | 如何判断下一步 |
| --- | --- |
| 有原生执行或回退 | 「分区外 FX 节点」在划分时就交给 PyTorch，「分区回退调用」在运行时未能使用分区计划。展开对应行查看原因，再决定是否补规则或调整输入。 |
| 少数内核耗时高 | 点击「设备耗时」降序排列，展开最慢的行。对照 FX 节点、上下游和缓冲区形状查看 TIR 与设备源码。`—` 表示未单独采集，不能按零耗时计算。 |
| 融合后仍慢 | 点击「查看选优」，对照当前规格的基线、候选耗时和采用原因。若启动数减少但分区耗时未降，检查合并后是否增加了重复计算或访存。 |

**以点积交互为例。** 本次报告中 `indexed_dot` 耗时最高，约 10.62 µs。展开后可看到 `bmm` 和成对索引已合并，TIR 中输入为 `(512, 5, 16)`，输出为 `(512, 10)`。下一步可检查索引读取和点积归约的开销。若仍分两次启动，先看完整矩阵是否有其他用途，再查候选是否因收益不足被拒绝。

## 用测速结果验证判断

分区基线是 TileLang 的初始方案。要和 eager 比较，保持输入和目标一致，将 `--debug build/dlrm-debug` 换为 `--benchmark`，两者互斥。在测速目录的 `summary.json` 中，对照 `per_call_median` 下两组的 `compute_ms`、`launches` 和 `copy_ms`。若设备变快而 `end_to_end_ms` 未降，再查 `host_ms` 和同步等待。

若报 `Device records disagree`，说明性能采集器导出的任务表与时间线不一致。本次数据不能用于计算加速比，需重新采集并确认生成了完整的测速汇总。

<div style="break-after: page; page-break-after: always;"></div>

# 扩展方式

先把未支持的调用缩小到一个可复现的 FX 子图，记下 `op`、`target`、实参、输入规格和未编译原因。区分缺少入口、输入超出支持范围和缺少设备实现，按需修改对应层。以下源码路径均相对 `src/torch_tilelang/`。

## 优先复用已有计算

`semantics/elementwise.py` 将取负的几种调用形式统一转换为乘以 −1。

```python
@rule("neg", operator.neg, torch.neg, "neg", aten.neg.default)
def neg(op, x, /):
    return binary("mul", x, -1.0)
```

这里的 `binary` 已负责检查输入并推断输出规格，后续直接复用乘法内核。遇到可等价表达的新算子，先验证数据类型、广播和数值语义是否一致。

## 按缺失的能力选择修改位置

| 需要补什么 | 修改位置与做法 |
| --- | --- |
| 算子语义 | 在 `semantics/` 下按类别选择 `elementwise.py`、`reductions.py`、`matrix.py` 或 `indexing.py`。用 `@rule` 注册函数、方法名或 ATen 重载，通过 `tensor` 和 `check` 限定支持范围并说明拒绝原因。返回已有表达式或带输出 `Spec` 的 `Value`。新增规则文件需在 `semantics/analysis.py` 导入。 |
| 其他调用形式 | 需归一化关键字时，补充 `semantics/rules.py` 的 `bind`。若 FX 保留了 `call_module`，在 `semantics/modules.py` 登记模块并展开为已有函数调用，保留对钩子和自定义 `forward` 的检查。仅供离线导出的规则用 `@offline_rule`。 |
| 新的设备计算 | 逐元素原语加入 `planning.py` 的 `MAP`，并在 `device/vector.py` 的 `_OPERATIONS` 实现计算。归约和矩阵运算分别核对 `REDUCE`、`MATRIX` 与 `device/reduce.py`、`device/matrix.py`。新增计算类别时才扩展 `device/__init__.py` 的 `emit` 分派。 |
| 新融合方式 | 先验证独立内核。需要合并时，在 `planning.py` 检查依赖和融合条件，必要时在 `optimizer.py` 的 `_strategies` 中增加候选，沿用现有校验和选优流程。 |

## 扩展原则与回归验证

- **不做定制化扩展。** 用算子语义、形状、类型、布局或硬件能力描述条件，避免按模型名、节点名或某组样例数据分支。
- **不影响已有特性。** 支持范围内对照 eager 校验数值和布局，确认新内核确实执行。范围外保留原生执行或回退。例如将 BF16 GELU 从 `approximate="none"` 改为 `"tanh"` 后，GELU 交给 PyTorch，后续 ReLU 仍可编译。

安装 `pytest>=8` 后，在仓库根目录运行 GELU 单元测试和 Ascend C 设备测试。为新算子补充不同尺寸、边界输入和相邻子图的同类用例。

```bash
python -m pytest -q -m "not pto" tests/unit/test_gelu.py \
    tests/ascend/test_gelu_backend.py
```
