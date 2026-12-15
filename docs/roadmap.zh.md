# torch-tilelang 功能完善计划

下表列出 Ascend 推理的当前能力和待补项。历史测量在各节注明对应版本。[当前功能清单](architecture-v2.zh.html#features)

## 当前缺口

| 领域 | 已有能力 | 待补能力 |
| --- | --- | --- |
| 算子入口与融合 | 函数和已登记 ATen 重载的非原位 SiLU、BF16 精确模式 GELU，以及[满足形状和类型条件的 BF16、FP32 末轴 Softmax](ascend-walkthrough.zh.md#453-调度) 可用单内核。其他已支持的 Softmax 和单末轴标准 RMSNorm 可分解执行。融合候选可与基线实测择优 | 常用二元算子的关键字传参仍有覆盖缺口。GELU 的其他类型及 `tanh` 模式待开发。其他 Softmax 形状和类型可按热点测量决定是否特化。[FX 算子识别](../src/torch_tilelang/fx_ops.py) · [前端转换](../src/torch_tilelang/frontend.py) |
| 归约与矩阵乘 | `sum/mean/amax` 支持末轴及三维输入的中间轴，四维及以上的浮点输入还支持倒数第二轴求和，归约长度可超过 16384。二维 GEMM 和同批次三维 `bmm` 支持同类型 FP16/BF16/FP32 输入、FP32 累加和 M/N/K 尾块 | 一维 `mean(-1)` 的标量输出、其他非末轴、多轴归约、带索引的 `max(dim)`、带批次广播的 `matmul`。见 [Ascend 调度](../src/torch_tilelang/schedules/ascend/operators.py) |
| 输入与动态形状 | 支持静态浮点张量和指定算子的整数索引、偏移向量，详见[输入契约](ascend-walkthrough.zh.md#input-contract)。部分逐元素算子可直接读取非零偏移的连续切片，非原位 ReLU 和加法还可读取零偏移的标准二维转置 | 其他跨步布局、归约与矩阵乘直接读取带偏移或转置的输入、含零长度维度的张量、通用整数运算与量化输入，以及单内核接受符号维度。[输入校验](../src/torch_tilelang/layout.py) · [算子准入](../src/torch_tilelang/fx_ops.py) |
| 执行计划 | 静态 `relax.call_tir`、元组和多输出；算子表达式可含数值常量 | 运行时标量内核参数、`MatchCast`、`relax.If` 分支。见 [运行器](../src/torch_tilelang/runtime.py) |
| 原位写入与别名 | 分区可返回与输入共享存储的二维转置及符合条件的静态 `view/reshape`。原位写入可由有序分区保留给 Torch | 其他视图操作，以及由 TileLang 内核原生写回输入。[有序分区](../src/torch_tilelang/ordered.py) · [共享存储用例](../tests/ascend/test_backend.py) |
| 训练与设备 | 已有 AscendC + TVM-FFI、PTO + PTO 两条原生推理路径。CPU 可做 IR 转换和注入测试内核 | 反向图及梯度内核；CPU、CUDA 的原生图执行路径。见 [梯度检查](../src/torch_tilelang/frontend.py)、[目标解析](../src/torch_tilelang/compat/tilelang.py) |

<a id="known-limits"></a>

## 当前使用限制与复验方法

| 场景 | `8a8a84b` 的实测行为 | 复验或使用建议 |
| --- | --- | --- |
| FP32 极小输入的平方根 | 在 Ascend 950PR 上，用两份独立的全 1 张量预热 `y / torch.sqrt(x)`，再以相同签名传入 `x=1e-40`、`y=1`。AscendC 与 PTO 均得到 `inf`，同卡 eager 约为 `1e20`。 | 若输入可能包含 FP32 次正规数，对照 eager 检查后续调用的值和有限性。[逐元素调度](../src/torch_tilelang/schedules/ascend/elementwise.py) |
| 归约的符号位与标量输出 | 两个后端对全为 `-0.0` 的 FP32 `(2,9,3)` 沿中间轴求和、求均值时得到 `+0.0`，eager 得到 `-0.0`。在 AscendC 上，长度 7 的一维 FP32 输入执行 `(x+1).mean(-1)` 会令整个分区回退。 | 用 `signbit()` 检查零符号；分别测试 `keepdim=True/False` 和分区计数。现有中间轴回归豁免了全负零列的部分断言。[归约实现](../src/torch_tilelang/schedules/ascend/operators.py) · [真机测试](../tests/ascend/test_backend.py) |
| FX 入口和调用参数 | 使用 `torch.compile` 时，`relu(torch.add(input=x, other=y))` 在保守策略下整段回退，有序策略只编译 ReLU。 | 此加法用位置参数可编译两个内核。[前端](../src/torch_tilelang/frontend.py) · [有序分区](../src/torch_tilelang/ordered.py) |
| 签名复用与性能归因 | 分区仅保存最近一次签名，两种对齐类别交替时会反复准备。当前归因脚本在缓存命中时捕获不到 runner，首项工作负载即中止。 | 分别记录分区准备次数和实际内核数。重现已发布的归因数据请使用文中指定的源码与脚本版本。[运行器缓存](../src/torch_tilelang/backend.py) · [归因复现说明](benchmarks/transformer/attribution.zh.md) |

## 已交付的里程碑

| 顺序 | 建议交付 | 验收 |
| --- | --- | --- |
| P0　已完成：登记 ATen 重载并检查命名空间 | 两种分区策略会检查调用目标，外部算子可保留原实现。直接 FX 入口也核对调用身份，拒绝未支持的 ATen 重载与同名外部函数。[算子身份与重载检查](../src/torch_tilelang/fx_ops.py) | 已在 AscendC、PTO 上验证：当 `vendor::add(x,y)` 执行减法时，`aten.add.Tensor(vendor::add(x,y),y)` 的结果始终等于 `x`。两种策略都只编译标准加法。[回归用例](../tests/unit/test_runtime.py) |
| P1a　已完成：常见推理入口 | 非原位 SiLU 使用单内核。标准 `nn.RMSNorm` 使用 FP32 计算末轴统计量和可选的权重乘法。 | AscendC、PTO 均用三种浮点类型对照 eager。RMSNorm 覆盖有无权重、默认及显式 `eps`，以及首次编译后的权重更新。[真机用例](../tests/ascend/test_backend.py) · [RMSNorm 示例](../examples/ascend/test_torch_compile_rmsnorm.py) |
| P1b　已完成：扩展归约 | `sum/mean/amax` 支持长末轴和三维输入的中间轴。Softmax 复用这两种归约，单末轴 RMSNorm 复用长行均值。 | 两种分区策略均从 `torch.compile` 验证。中间轴用 `[2,16385,7]` 的单元素尾块及等长轴上的非对称数据检查寻址、均值分母和 `keepdim`。另覆盖 NaN、全负无穷、部分零符号组合和 RMSNorm 权重更新。[真机回归](../tests/ascend/test_backend.py) |
| P1c　已完成二维 GEMM 尾块和三维批量矩阵乘 | `torch.bmm`、`Tensor.bmm` 和 `aten.bmm.default` 支持 `[B,M,K] × [B,K,N] → [B,M,N]`。Cube 按批次读写有效行列并补齐 K 尾块。K 为 1 时，三维 `bmm` 以及二维 FP16 矩阵乘用逐元素乘法保留零的符号。 | AscendC 和 PTO 已覆盖二维尾块与 bias + ReLU，以及三维 B 为 1、3 的对齐和非对齐输入。`[3,17,33] × [3,33,19]` 的稀疏样例在三个批次的末行末列分别得到 10、16、22。[图执行测试](../tests/ascend/test_backend.py) · [直接内核测试](../tests/ascend/test_operators.py) |
| P1d　已完成 BF16 末轴 Softmax 热点 | 五种 PyTorch 入口共用参数解析。连续、零偏移的 BF16 `[B,M,128]` 沿末轴计算并输出 BF16 时，在一个内核中完成 FP32 归约和归一化。 | 两条后端上，`[4,128,128]` 的独立 Softmax 从 7 次内核调用降至 1 次，完整注意力从 14 次降至 8 次，保留单分区、两次编译的 `bmm` 和零回退。[真机用例](../tests/ascend/test_softmax_backend.py) · [配对计时](benchmarks/transformer/README.zh.md) |
| P1e　已完成 BF16 精确模式 GELU | 函数、模块和 ATen 入口共用准入条件。`approximate="none"` 的 BF16 GELU 复用逐元素调度。 | AscendC 和 PTO 上，前馈层从两个编译分区和一个 Torch GELU 变为一个编译分区，两次矩阵乘和 GELU 都进入 TileLang，回退次数为零。[真机用例](../tests/ascend/test_gelu_backend.py) · [配对计时](benchmarks/transformer/README.zh.md) |
| P2a　已完成只读连续切片输入 | 已支持的四则运算、ReLU、SiLU、BF16 精确 GELU、`exp/sqrt/rsqrt` 及平方（`square` 或 `pow(x, 2)`）可直接读取非零偏移切片。两个输入可共享或重叠存储，计算结果使用独立存储。 | AscendC/TVM-FFI 与 PTO 均已实测 FP16、BF16、FP32。基址按四个元素对齐时，从偏移 1 开始的加法切片使用标量，从偏移 4 开始且其他输入与形状均满足条件时可使用四路向量。[图执行测试](../tests/ascend/test_backend.py) · [传参说明](ascend-walkthrough.zh.md#readonly-slice-inputs) |
| P2b　已完成只读二维转置输入 | 非原位 ReLU、加法可读取形状 `(M,N)`、步幅 `(1,M)`、偏移为零且两维均大于 1 的张量。运行器传入共享指针的物理视图，内核访问时交换两轴。 | AscendC 和 PTO 用矩形矩阵验证混合布局、两个转置输入、广播向量和多次调用。与 NPU eager 核对结果及行主序步幅，并核对内核入参指针与原输入相同。[真机用例](../tests/ascend/test_backend.py) · [调用示例与 Dynamo 步幅查询限制](ascend-walkthrough.zh.md#readonly-matrix-transpose) |

## 16 项计划与第一个评审点

只读切片和转置输入在 `331ddd7` 归档，共享转置视图在 `a89f5a6` 加入。下表保留原 16 项计划的编号。

| 优先级 | 里程碑与状态 |
| --- | --- |
| 最高，已完成 | 1. 分区返回共享存储的二维转置。视图与 ReLU 可在同一分区执行；首次校验及融合验证检查输入、输出间的存储关系。[调用示例](ascend-walkthrough.zh.md#readonly-matrix-transpose) |
| 最高，已完成 | 2. 在 `331ddd7` 后端上完成转置加法、融合加法与 ReLU、完整前馈层的一轮性能归因。在同一设备对照 eager，同时记录宿主探针、实际设备任务和同步端到端耗时。[性能报告](benchmarks/transformer/attribution.zh.md) · [逐轮数据](benchmarks/transformer/graph-attribution.json) |
| 高，待开发 | 3. 跨步、偏移输入的加法、归约与矩阵乘。4. 空张量与空归约。5. 动态 batch 和标量 ABI。6. 扩展 GELU，评估另一种末轴 Softmax 宽度。 |
| 中，待开发 | 7. 更多归约轴与多轴归约。8. 整数索引输出和 `max(dim)`。9. 批次广播矩阵乘。 |
| 中，已完成 | 10. 二维 GEMM 与同批次三维矩阵乘支持 FP32 输入。[调度测试](../tests/ascend/test_operators.py) |
| 中，待开发 | 11. 单次原位写入。12. `MatchCast` 和受限 `relax.If`。 |
| 长期，单独立项 | 13. AOTAutograd 训练。14. INT8 量化推理。15. CPU 原生执行。16. CUDA 原生执行。 |

该次测量使用 `331ddd7` 和物理 5 号卡。转置加偏置与 ReLU 融合成单内核后，两个后端的设备任务仍需约 61–67 µs，eager 约为 16 µs。完整前馈层的八次内核提交也是可测量的开销，PTO 的预分配提交探针约为 60 µs。[配对测量与波动说明](benchmarks/transformer/attribution.zh.md)

布局优化计划先在转置加偏置上验证分块读取的设备耗时，再扩展覆盖。对当前实现做新一轮性能归因，需要先修正上述探针。验收用例包括 `x[:, ::2] + bias`、连续偏移切片的末轴求和，以及 `A @ B.T`，分别核对寻址、复制情况、数值及输出步幅。

<a id="fusion-proposals"></a>

## 待验证的通用算子融合方案

开启 `fusion="profile"` 后，框架按分区[评估组合和单项改写](../src/torch_tilelang/candidates.py)。归约调度已覆盖部分[乘积与加权求和](../src/torch_tilelang/schedules/ascend/reduction_prologue.py)以及[末轴归一化](../src/torch_tilelang/schedules/ascend/reduction_epilogue.py)。后续沿用现有分区、校验和调优流程，先验证端到端收益，再扩大融合范围。

### P1　评估端到端收益并选择多组融合

[PR #6](https://github.com/easy-tilelang/torch-tilelang/pull/6) 的实验表明，内核累计耗时下降时，主机调度、索引回读和同步仍可能使端到端耗时上升。后续用当前实现验证以下两项设计。

1. **单独测量合并启动的收益。** 参考[启动次数对照实验](https://github.com/easy-tilelang/torch-tilelang/blob/a07ea6fc756f96cef871251d29bddfa1ba24dcdb/scripts/benchmark_indexed_launches.py)，固定设备、输入、编译配置和归约实现，预分配输出，交替测量独立启动与合并启动。记录内核启动次数和设备累计耗时，再测量包含分区调度和动态检查的同步端到端耗时。首次编译与稳定执行分开报告，跨进程复测选型是否稳定。
2. **在同一区域内选择多个融合组。** 对无副作用的连续 FX 子图，以各候选相对基线节省的设备时间为权重，用[加权区间调度](https://github.com/easy-tilelang/torch-tilelang/blob/a07ea6fc756f96cef871251d29bddfa1ba24dcdb/src/torch_tilelang/selection.py#L41-L61)选出总收益最大的互不重叠组合。保留组间 Torch 算子的执行顺序，不跨越原位写入。组合后重新校验完整区域并计时。即使各组单独加速，若组合校验失败或端到端耗时回退超过阈值，仍保留原方案。

验收时，在两组 `Linear + ReLU` 之间保留一次由 Torch 执行的残差加法。用可控计时验证候选重叠、局部编译失败和组合后变慢时的选择与回退逻辑，用真机实测判断是否加速。

### P2　扩展低精度融合并补齐归约测试

- **低精度融合。** 当前分组 EmbeddingBag 和 Indexed Dot 融合仅支持 FP32。参考 [PR #6 的算子用例](https://github.com/easy-tilelang/torch-tilelang/blob/a07ea6fc756f96cef871251d29bddfa1ba24dcdb/tests/ascend/test_fusion_candidates.py#L32-L86)，验证共享索引、表宽不同的 FP16 与 FP32 表能否在同一内核中分别求和，覆盖空分段和输出顺序。再验证 FP16 矩形批量矩阵乘按坐标计算点积，覆盖重复坐标和负坐标。两类融合都要核对类型与舍入，并在预热后原位更新索引，检查越界报错。
- **归约测试。** 借鉴 [PR #5](https://github.com/easy-tilelang/torch-tilelang/pull/5) 的[用例设计](https://github.com/easy-tilelang/torch-tilelang/blob/2db9bd87f68e81129a84887288b39177afb7249b/tests/ascend/test_fused_reduction.py#L16-L100)，按归约轴、输入类型、广播关系和可选运算组织[回归测试](../tests/ascend/test_fused_reduction.py)。优先覆盖中间轴求均值后计算平方根倒数、低精度激活、无权重归一化和归一化后加残差。分别检查调度是否命中，以及预热后更换输入时结果是否与 PyTorch 一致。

### P3　按索引映射扩展归约融合

沿用 PR #5 的思路，从实际访存下标推导输入与输出坐标的对应关系，减少对特定形状和参数顺序的依赖。先验证输入对齐输出前几轴或后几轴的情况，长度为 1 的广播轴固定读取下标 0。用等长轴上的非对称数据区分不同映射。保留原表达式的运算顺序、类型转换和乘积舍入。无法证明寻址等价时放弃该候选，保留已验证的基线。

### 减少中间张量读写的候选组合

以下三种组合尚未实现。若中间结果仅由后续算子使用，可尝试将结果直接写入最终输出，减少中间张量的读写。

| 算子组合 | 融合方式 | 重点验证 |
| --- | --- | --- |
| 分组 EmbeddingBag + Cat | 将各表的求和结果直接写入拼接输出的对应区间 | 不同表宽、空分段和拼接顺序 |
| Indexed Dot + Cat | 将选定的点积直接写入拼接输出的对应区间 | 重复索引、负索引和写入偏移 |
| Linear + Sigmoid | 将 Sigmoid 融入矩阵乘内核，在加上可选偏置后计算 | 偏置广播、输出类型和舍入顺序 |

以未融合子图为基线，先对照 PyTorch 检查输出值和布局，再按上述 P1 方法评估完整调用的收益。

## 运行时与长期里程碑

| 方向 | 第一个可验收的交付 | 依赖与验收重点 |
| --- | --- | --- |
| P2　后续布局与别名 | 扩展跨步读取及归约、矩阵乘接受的输入布局。 | 每种物理布局单独验证；继续覆盖已实现的共享转置视图在双向修改、融合及后续调用中的行为。空维度另测空输出和归约语义。 |
| P2　符号形状与标量 ABI | 第一条链覆盖 `dynamic=True` 下只有 batch 可变的逐元素图。依次贯通 FX 符号维度、Relax 形状绑定、必要的运行时形参、输出分配和调度边界保护。 | 对同一守卫范围内的多个 batch（例如 2、3、8）统计编译次数，证明同一 kernel 复用；另测 batch 为 1 或不满足守卫时的行为，以及两条适配器的实参传递。静态签名缓存命中率单列统计。 |
| P2　控制流 | 在形状绑定和执行计划就绪后，先支持一个带 `MatchCast` 的绑定，再支持一个两支返回相同张量规格的 `relax.If`。 | 检查绑定失败、两个谓词取值、仅命中分支执行和返回值存活期。先以 Relax IR 验证，随后增加可由 PyTorch 入口产生的图。 |
| P2　原位写入 | 选一个契约明确的写入，如连续缓存片段的更新。先让首轮数值校验、融合试跑及计时使用隔离存储，并在副本中保留重叠视图关系，再开放写入调度。 | 每次用户调用只更新一次原始缓存；验证重叠输入、写前写后两次读取、跨调用持有旧输出及异常后无重放。复用[现有顺序与别名测试](../tests/unit/test_runtime.py)。 |
| P3　训练、更多数据类型和设备 | 分开立项。训练先接入 AOTAutograd，让一个无副作用子图的前向和反向都能编译。整数先覆盖索引输出。量化从限定表示和累加类型的算子开始。CPU/CUDA 各选一个逐元素图验证目标解析、调度和执行。 | 训练比较输出、输入和参数梯度；量化核对参考值与累加精度；新设备要求真实目标内核执行，并回归 AscendC/PTO。 |

## 各里程碑的验收口径

- 用同一输入对照 **PyTorch eager**，覆盖 dtype、形状边界、首次校验通过后同签名的新数据，以及声明支持范围以外的用例。对除法、平方根和归约，显式检查有限性、NaN 和零的符号。复用[单元测试](../tests/unit)和[真机测试](../tests/ascend)。
- 从 **`torch.compile` 入口**运行，分别验证 AscendC 和 PTO 的实际适配器、目标分区的 `kernel_count > 0`、`compiled_calls > 0` 和 `fallback_calls == 0`。在 `ordered` 下还要核对 `targets` 和 `native_nodes`，因为 `strict=True` 仍允许计划内的 Torch 节点。[现有端到端断言](../tests/ascend/test_backend.py)
- 对声称有加速的优化，用相同的输入、目标和运行条件记录**设备耗时和端到端耗时**。融合候选沿用现有至少三轮配对测量及可配置阈值，同时报告被拒绝的候选。[测量实现](../src/torch_tilelang/fusion.py)
- 使用 `scripts/verify_npu.py` 验收时，在运行前核对被测包的导入路径与待验提交。当前脚本单独记录 checkout 的 HEAD 和发行版版本，多个工作树共用 editable 环境时可能指向不同源码。使用普通 Python 解释模式运行；`-O` 或 `PYTHONOPTIMIZE=1` 会移除基准与 soak 校验中的 `assert`。[验收脚本](../scripts/verify_npu.py)
