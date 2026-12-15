# torch-tilelang 文档

首次使用 `torch.compile(backend="tilelang")`，请先安装本包并验证 Dynamo 入口，再运行真机示例确认执行了所选后端的内核。[安装与验证](install.zh.md)

| 文档 | 说明 |
| --- | --- |
| [安装手册](install.zh.md) | 环境要求、editable 和 wheel 安装、Dynamo 注册、真机验证与 `InvalidBackend` 排障 |
| [Ascend 后端编译流程走读](ascend-walkthrough.zh.md) | 从加法、ReLU 与乘法示例跟踪 FX 捕获、分区、首次编译、缓存调用与回退 |
| [项目架构导览（HTML）](architecture.zh.html) | 浏览编译流程、模块依赖和 Ascend 推理示例 |
| [功能开发现状（HTML）](architecture-v2.zh.html) | 按支持程度筛选算子、布局、分区和运行时能力，查找边界与验证入口 |
| [Ascend 功能完善计划](roadmap.zh.md) | 查看已完成的里程碑、当前限制、后续优先级和验收标准 |
| [图执行归因与合并启动对照](benchmarks/launches.zh.md) | 对照实际内核调用、预分配回放与同步端到端耗时，复测融合选型 |
| [DLRM 编译融合实测](benchmarks/dlrm/README.zh.md) · [交互图解](benchmarks/dlrm/index.html) · [TIR 对照](benchmarks/dlrm/index.html#tir) | 跟踪 feat/support_extend 的 22 个 FX 计算节点如何映射到 11 个设备内核，逐行查看融合前后的 TIR，对比 Eager、关闭融合和开启融合的实测耗时 |
| [Transformer 子图基准](benchmarks/transformer/README.zh.md) | 按测量版本查看前馈层与注意力在 AscendC、PTO 上的分区、耗时和配对测量数据 |
| [Transformer 耗时归因](benchmarks/transformer/attribution.zh.md) | 查看转置加法、融合加法与 ReLU、前馈层的设备任务、主机探针及历史复现条件 |

离线阅读两份 HTML 导览时，请从 Git 检出中打开页面，以便访问相邻的源码和文档。`8a8a84b` 的源码发行包（sdist）只收录了文档中的 Markdown 和基准 JSON，未收录这两份 HTML。[发行清单](../MANIFEST.in)
