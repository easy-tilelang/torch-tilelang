# torch-tilelang

`torch-tilelang` 是基于 TileLang 的通用 PyTorch 图编译框架。它从 PyTorch 计算图中选出可以编译的部分，尝试融合算子并生成设备内核。其余调用仍由 PyTorch 按原顺序执行。

已有的 PyTorch 函数 `compute` 可以用 `torch.compile(compute, backend="tilelang")` 接入，无需手写设备内核。

## 从三个算子看它做了什么

以 `torch.relu(x + bias) * bias` 为例。先给 `x` 加上 `bias`，经过 ReLU 后再乘以同一个 `bias`。

- **分区**决定哪些计算一起编译。对支持的输入，这三个算子进入同一个分区。
- **融合**决定哪些计算能共享一次内核启动。这个例子有机会把三次启动合为一次，省去两个中间张量的写回。

首次调用时，后端用 PyTorch 校验计算结果，再比较候选方案的设备计算内核累计耗时。后续调用符合相同输入规格和运行条件时，可以复用选好的方案。

## 什么时候适合用

推理中有连续的小算子、广播运算或归约时，可以从一段典型计算开始验证。若大部分时间花在编译器无法展开的自定义算子上，融合机会主要在它前后的计算。

**当前阶段**聚焦静态形状的前向推理，尚未支持训练、反向传播和通用动态形状。项目在昇腾 NPU 上调测，已接入 AscendC 和 PTO 两种编译目标。GPU 属于后续可探索的方向，当前版本尚未接入。

## 对比 Eager 和查看融合

在已安装本仓的昇腾环境中，从仓库根目录执行以下命令。

```bash
python examples/ascend/end_to_end/recommendation_dlrm.py --benchmark
python examples/ascend/end_to_end/recommendation_dlrm.py --debug
```

第一条命令逐批校验后打印设备计算加速比和 `summary.json` 路径。第二条命令打印本次运行的 HTML 路径。打开总览，点击色块可查看每个内核合并的 FX 节点、上下游、TIR 和设备源码。分类、推荐、图文生成和独立草稿网络共用这两个入口，详见[整网示例和测速范围](docs/02_usage.md#end-to-end)。

## 阅读顺序

[需求与验收标准](docs/requirements.md)说明图优化要减少哪些设备开销、哪些语义必须保留，以及如何与旧版对照。

| 篇目 | 读完能做什么 |
| --- | --- |
| 01 · [安装与首次运行](docs/01_install.md) | 在 NPU 上跑通上面的例子，生成调试报告 |
| 02 · [使用与调试](docs/02_usage.md) | 看懂报告，把后端接入已有代码 |
| 03 · [编译原理](docs/03_compilation.md) | 从 PyTorch 计算图追到内核，理解方案选择和复用 |
| 04 · [项目路线图](docs/04_roadmap.md) | 了解已知限制、后续优先级和验收标准 |

<a id="references"></a>

## 参考资料

| 想了解什么 | 从这里查 |
| --- | --- |
| 如何配置环境和编译目标 | [工具链检查](docs/01_install.md#toolchain) · [后端选项](docs/02_usage.md#options) |
| 有哪些可直接运行的示例 | [首次编译](examples/ascend/operators/quickstart.py) · [混合分区](examples/ascend/operators/partition.py) · [整网分类](examples/ascend/end_to_end/classification.py) · [推荐推理](examples/ascend/end_to_end/recommendation_dlrm.py) · [DeepSeek-V4.1-Flash 微缩图文生成](docs/02_usage.md#multimodal) · [Draft 整网测速](docs/02_usage.md#draft) |
| 哪些输入和算子可以编译 | [输入范围](docs/02_usage.md#scope) · [算子支持表](docs/operators.md#operators) |
| 如何判断算子能否融合 | [调用链与分组算法](docs/03_compilation.md#fusion-candidates) · [交互示例](docs/architecture.html#fusion) · [排查未融合的原因](docs/03_compilation.md#fusion-diagnosis) |
| 如何从内核追到 PyTorch 代码 | [读调试报告](docs/02_usage.md#debug) · [用 Python 读取分区信息](docs/02_usage.md#partition-report) |
| 如何判断融合是否有效 | [性能验证与复现](docs/benchmarks.md) · [结果解读](docs/benchmarks.md#findings) |
| 哪个模块负责哪一步 | [设计与扩展](docs/design.md) · [交互式编译流程](docs/architecture.html#pipeline) · [模块依赖图](docs/architecture.html#modules) |
| 如何扩展算子 | [准入规则](docs/operators.md#operator-registry) · [新增算子](docs/operators.md#add-operator) · [验证命令](docs/01_install.md#verification) |
| 哪些边界需要特别验证 | [已知限制与复验方法](docs/04_roadmap.md#known-limits) · [真机用例](tests/ascend/) |

用浏览器打开本地的[架构图解](docs/architecture.html)，可以切换编译阶段、查看模块依赖和跳转到对应源码。保留仓库目录结构，方便从图中跳转到相关文档和测试。
