# DLRM 在昇腾上的编译融合实测

[交互图解](index.html) · [融合前后 TIR 对照](index.html#tir) · [逐次测试](evidence/runs.csv) · [算子与内核对照](evidence/mapping.csv) · [分项实验](evidence/ablation.json)

> 在 Ascend950DT_9574 上运行 FP32、批大小为 4 的 DLRM 推理，torch-tilelang 将每批 NPU 计算内核累计耗时从 **39.360 μs 降至 16.030 μs**，耗时减少 **59.27%**，设备计算加速比约 **2.46×**。每批内核启动从 **20 次降至 11 次**。同一分区内的对照实验显示，四张嵌入表的水平融合贡献最大。

这个倍数仅衡量计算内核时长之和。同步计时的主机端每批平均耗时中位数从 0.5076 ms 增至 1.2699 ms，端到端仍慢于 Eager。设备端结果不能直接换算为用户请求延迟或吞吐量。

## 1. 先分清后端收益与融合收益

| 对照 | 基准 μs/批 | 优化后 μs/批 | 加速比 | 耗时降幅 | Kernel/批 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eager → TileLang `profile` | 39.360 | 16.030 | **2.46×** | **59.27%** | 20 → 11 |
| Eager → TileLang `off` | 39.322 | 29.933 | 1.31× | 23.88% | 20 → 20 |
| TileLang `off` → `profile` | 29.933 | 16.030 | **1.87×** | **46.45%** | 20 → 11 |

每种模式各启动 3 个独立进程，每次都在同一进程测 Eager 对照。每个模型采集 100 批，先取单次每批平均值，再取三个进程的中位数。前两行各用自己的 Eager 对照，因此基准略有差异。第三行比较两组 TileLang 中位数。加速比 = 基准耗时 ÷ 优化后耗时。降幅 = 1 − 优化后耗时 ÷ 基准耗时。均以未舍入值计算。

关闭可选融合后，后端已经能按原布局读取 Linear 权重、合并偏置、复用连续视图并折叠右侧转置。仅凭 20 → 11 无法解释全部 2.46× 收益。

## 2. 模型中的数据怎样流动

下面对应测试脚本中的小型 DLRM。B = 4，每个样本有 13 个稠密特征，每张嵌入表默认查 5 个索引。网络参数和输入都由脚本生成。

```mermaid
flowchart TD
  X["稠密输入 B×13"] --> BOT["底部 MLP · FX 00–05<br/>13 → 64 → 64 → 16<br/>每层 Linear 后接 ReLU"]
  S["4 组 indices 和 offsets"] --> EMB["嵌入分支 · FX 06–09<br/>4 个 EmbeddingBag 求和<br/>输出 4 份 B×16"]
  BOT -->|"x · B×16"| C1["Cat ① · FX 10<br/>B×80"]
  EMB --> C1
  C1 --> V["View · FX 11<br/>F 的形状 B×5×16"]
  V --> P["Transpose + BMM · FX 12–13<br/>F × Fᵀ → B×5×5"]
  P --> I["GetItem · FX 14<br/>严格下三角 → B×10"]
  I --> C2["Cat ② · FX 15<br/>B×26"]
  BOT -->|"复用 x · B×16"| C2
  C2 --> TOP["顶部 MLP · FX 16–21<br/>26 → 64 → 32 → 1<br/>前两层 ReLU，最后 Sigmoid"]
  TOP --> O["预测 B×1"]
```

| 前向阶段 | 叶子模块 | 参数量 | FX 计算节点 | Eager Kernel | off Kernel | profile Kernel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 底部 MLP | 6 | 6,096 | 6 | 6 | 6 | 3 |
| 嵌入表 | 4 | 80,000 | 4 | 4 | 4 | 1 |
| 特征交互，含两次拼接 | 0 | 0 | 6 | 4 | 4 | 3 |
| 顶部 MLP | 6 | 3,841 | 6 | 6 | 6 | 4 |
| **合计** | **16** | **89,937** | **22** | **20** | **20** | **11** |

- **模块数**按叶子模块计为 16 个，分别是 6 个 Linear、5 个 ReLU、4 个 EmbeddingBag 和 1 个 Sigmoid。加上根模块、2 个 Sequential 和 1 个 ModuleList，`model.modules()` 共 20 项。四张表的行数为 1000、1200、800、2000，列数均为 16。模型有 16 个参数张量和 2 个索引缓冲区。[模块清单](evidence/modules.json)
- **算子数**按原始前向计为 9 种、22 次。16 次模块调用之外，`forward` 还有 2 次 cat 以及 view、transpose、bmm、getitem 各 1 次。完整 FX 图共 50 个节点，含 27 个输入占位符、22 个计算节点和 1 个输出节点。占位符对应 9 个业务输入、16 个参数和 2 个索引缓冲区。[原始 FX](evidence/before.fx.txt)
- **融合后**，用户的 16 个叶子模块、89,937 个参数和 22 次逻辑计算都保留原有语义。转置折叠后，分区 FX 实际有 21 个计算节点，报告仍把已折叠的转置计入原来的 22 个。最终 Relax 主函数有 11 次 `call_tir` 和 1 次共享存储的 reshape，另有元组取值。报告里的 11 是设备计算内核启动次数。[分区 FX](evidence/partition.fx.txt) · [选中方案](evidence/profile.main.txt)

## 3. 从 torch.compile 到一个分区

```python
model.eval()
compiled = torch.compile(
    model, backend="tilelang", dynamic=False, fullgraph=True,
    options={"partition_policy": "ordered", "fusion": "profile"},
)
with torch.inference_mode():
    prediction = compiled(dense_x, sparse_indices, sparse_offsets)
```

脚本用 `torch._dynamo.lookup_backend("tilelang")` 包装同一后端，以便记录编译报告。分支默认关闭可选融合，此例显式指定 `profile`。

1. **Dynamo 捕获计算图。** `fullgraph=True` 要求一次捕获完整前向。后端仍会独立判断哪些连续区域可编译，捕获一张图不能保证只有一个分区。
2. **规范化并分区。** [backend.py](https://github.com/easy-tilelang/torch-tilelang/blob/8f61b00e2c49a819338290ea45f24c655ec51138/src/torch_tilelang/backend.py#L638-L674) 将紧邻 BMM、仅供右操作数使用的三维转置折入 `bmm_nt`，把连续 View 标记为共享存储的 reshape。[ordered.py](https://github.com/easy-tilelang/torch-tilelang/blob/8f61b00e2c49a819338290ea45f24c655ec51138/src/torch_tilelang/ordered.py#L163-L219) 按 FX 顺序检查算子支持、布局、设备、形状和副作用。遇原生节点就结束当前区域。本例全部通过，`off` 和 `profile` 均生成一个 `tilelang_partition_0`，覆盖原始 22/22 个计算节点，原生节点为 0。
3. **构建基线与候选。** [分区准备](https://github.com/easy-tilelang/torch-tilelang/blob/8f61b00e2c49a819338290ea45f24c655ec51138/src/torch_tilelang/backend.py#L304-L359) 将 FX 转为 Relax 和 TIR，先构建和校验基线。开启 profile 后尝试通用融合，在整组不能调度时可重试 Linear + ReLU。[候选生成](https://github.com/easy-tilelang/torch-tilelang/blob/8f61b00e2c49a819338290ea45f24c655ec51138/src/torch_tilelang/candidates.py#L76-L103) 也会在水平分组和索引点积方案上应用 Linear + ReLU 配对。日志只列出两项稀疏改写，最终 IR 中能看到五组配对。
4. **校验与设备择优。** [调优器](https://github.com/easy-tilelang/torch-tilelang/blob/8f61b00e2c49a819338290ea45f24c655ec51138/src/torch_tilelang/autotune.py#L135-L214) 在给定输入上校验各候选。按同轮整分区累计内核时间选择，默认要求每轮更快，中位降幅至少 5%，最小降幅至少 3%。三次主测试均选中 `w4/c32/t128`，含义为组宽上限 4、核预算 32、每核 128 线程。32 是预算上限。首轮决策里的约 25.495 μs 基准已经应用了普通融合，与 Eager 和关闭融合的基线不同。
5. **执行。** [运行器](https://github.com/easy-tilelang/torch-tilelang/blob/8f61b00e2c49a819338290ea45f24c655ec51138/src/torch_tilelang/runtime.py#L378-L414) 复用已编译执行计划，按依赖发起 Kernel、创建视图和取出元组成员。每个进程该分区累计调用 611 次（首次 1、预热 10、主机测量 500、设备采集 100），回退 0 次。`accepted fusion decisions=1/1` 表示一个分区选中一个融合方案。[off 报告](evidence/off.report.json) · [profile 报告](evidence/profile.report.json)

## 4. 22 个计算节点怎样映射到 11 个 Kernel

编号沿用脚本 `--verbose` 的 FX 顺序。K01–K11 按最终设备启动顺序编号。每行的 Eager 与 off 启动数一致。表中的函数名来自最终 IR，硬件事件名带 `_kernel` 后缀。

| FX | 模块位置 | 原计算 | 输出形状 | Eager / off → profile | 最终 Kernel |
| --- | --- | --- | --- | ---: | --- |
| 00–01 | `bottom.0–1` | Linear 13→64 + ReLU | 4×64 | 2 → 1 | K01 · `fused_linear_nt_relu` |
| 02–03 | `bottom.2–3` | Linear 64→64 + ReLU | 4×64 | 2 → 1 | K02 · `fused_linear_nt1_relu` |
| 04–05 | `bottom.4–5` | Linear 64→16 + ReLU | 4×16 | 2 → 1 | K03 · `fused_linear_nt2_relu1` |
| 06–09 | `embeddings.0–3` | 4 × EmbeddingBag (sum) | 4 份 4×16 | 4 → 1 | K04 · `grouped_embedding_bag` |
| 10–11 | `forward` | Cat ① → View | 4×80 → 4×5×16 | 1 → 1 | K05 · `concatenate` |
| 12–14 | `forward` | Transpose → BMM → GetItem | 4×10 | 2 → 1 | K06 · `indexed_dot` |
| 15 | `forward` | Cat ② | 4×26 | 1 → 1 | K07 · `concatenate1` |
| 16–17 | `top.0–1` | Linear 26→64 + ReLU | 4×64 | 2 → 1 | K08 · `fused_linear_nt3_relu` |
| 18–19 | `top.2–3` | Linear 64→32 + ReLU | 4×32 | 2 → 1 | K09 · `fused_linear_nt4_relu2` |
| 20 | `top.4` | Linear 32→1 | 4×1 | 1 → 1 | K10 · `linear_nt5` |
| 21 | `top.5` | Sigmoid | 4×1 | 1 → 1 | K11 · `sigmoid` |

**五组 Linear + ReLU，10 → 5。** K01–K03、K08–K09 在矩阵乘法加偏置后直接做 ReLU，避免为激活单独启动内核和读回中间结果。最后一层 Linear 与 Sigmoid 仍各执行一次。参见 [融合匹配](https://github.com/easy-tilelang/torch-tilelang/blob/8f61b00e2c49a819338290ea45f24c655ec51138/src/torch_tilelang/fusion.py#L52-L74) 和 [GEMM 调度](https://github.com/easy-tilelang/torch-tilelang/blob/8f61b00e2c49a819338290ea45f24c655ec51138/src/torch_tilelang/schedules/ascend/operators.py#L531-L630)。

**四张嵌入表，4 → 1。** K04 把输入已就绪、彼此独立的求和型 EmbeddingBag 放在一次启动中，按逻辑核分配不同表。各表仍使用各自的索引、偏移、权重和输出，产生四个独立的 4×16 张量。K05 再拼接这四个张量与稠密特征，View 只更新形状。参见 [水平分组](https://github.com/easy-tilelang/torch-tilelang/blob/8f61b00e2c49a819338290ea45f24c655ec51138/src/torch_tilelang/horizontal.py#L67-L116) 和 [分组调度](https://github.com/easy-tilelang/torch-tilelang/blob/8f61b00e2c49a819338290ea45f24c655ec51138/src/torch_tilelang/schedules/ascend/embedding_bag.py#L141-L173)。

**按索引直接算点积，2 → 1。** 每个样本有 5 个长度为 16 的向量。原实现先算 5×5 的交互矩阵，再用 `li, lj` 取严格下三角。K06 直接计算 `sum(F[b, li[t], k] * F[b, lj[t], k], k=0…15)`，每个样本只需 10 个点积，避免写回完整的 4×5×5 中间矩阵。K07 仍将 10 维交互结果与 16 维稠密输出拼接成 26 维。参见 [索引改写](https://github.com/easy-tilelang/torch-tilelang/blob/8f61b00e2c49a819338290ea45f24c655ec51138/src/torch_tilelang/frontend.py#L335-L362) 和 [点积调度](https://github.com/easy-tilelang/torch-tilelang/blob/8f61b00e2c49a819338290ea45f24c655ec51138/src/torch_tilelang/schedules/ascend/getitem.py#L102-L137)。

总共减少 **5 + 3 + 1 = 9** 次启动。Eager 的 View 和 Transpose 都没有独立计算内核。off 也已经使用视图和转置折叠，不能把它们再次计入节省量。[off 主函数](evidence/off.main.txt) · [逐次硬件事件统计](evidence/kernels.csv)

## 5. 哪项融合贡献最大

### 同一分区的五组对照

另外使用 MSPTI 对同一输入、同一分区的五个执行方案轮换计时。各预热 10 批，采集 5 轮，每轮每方案 64 批。下表取每轮批均值的中位数。A–D 为实验中显式构造的方案，E 是后端实际选中的方案。五组均与 Eager 核对输出。

| 方案 | 相对基线增加的优化 | Kernel/批 | μs/批 | 指定对照下节省 |
| --- | --- | ---: | ---: | ---: |
| A | 基线，含布局优化和偏置 | 20 | 30.337 | — |
| B | A + 五组 Linear / ReLU | 15 | 25.598 | 对 A 节省 4.740 μs |
| C | B + 四表水平融合 | 12 | 17.155 | 对 B 节省 8.443 μs |
| D | B + 索引点积 | 14 | 24.282 | 对 B 节省 1.315 μs |
| E | B + 四表水平融合 + 索引点积 | 11 | 16.026 | 对 C 节省 1.129 μs |

按 A → B → C → E 的顺序，合计节省 14.311 μs。四表水平融合贡献 8.443 μs，约占这条路径收益的 **59.0%**。D 是从 B 出发的独立对照。优化之间可能相互影响，不能重复相加。此处按未舍入值计算。该实验与主测试采用不同计时器、不同轮次，结果分开报告。[每轮数据与精度](evidence/ablation.json)

### 按网络阶段查看实际耗时

下表来自主测试的外部 Profiler。按每个 Kernel 在单批序列中的位置分组，取三个进程共 300 批的算术平均值，便于各项相加。Eager 使用与 profile 配对的三次。统计量与首页的进程中位数不同。

| 阶段 | Eager μs | off μs | profile μs | Eager → profile 节省 μs |
| --- | ---: | ---: | ---: | ---: |
| 底部 MLP | 8.673 | 6.309 | 3.760 | 4.913 |
| 嵌入表 | 12.974 | 11.318 | 2.873 | 10.100 |
| 特征交互 | 8.303 | 5.637 | 4.518 | 3.785 |
| 顶部 MLP | 9.221 | 6.660 | 4.884 | 4.338 |
| **全网均值** | 39.172 | 29.924 | 16.035 | 23.137 |

嵌入分支对比 Eager 共节省 10.100 μs，其中包含后端实现变化。隔离水平融合本身的边际收益应看上面 B → C 的 8.443 μs。

## 6. 测试记录与复现

| 进程日志 | Eager μs/批 | TileLang μs/批 | Device 加速比 | Eager ms/批（Host） | TileLang ms/批（Host） |
| --- | ---: | ---: | ---: | ---: | ---: |
| [profile1](evidence/profile1.log) | 39.35972 | 16.02517 | 2.456× | 0.5112 | 1.3093 |
| [off1](evidence/off1.log) | 39.36521 | 29.90468 | 1.316× | 0.4923 | 1.5349 |
| [off2](evidence/off2.log) | 39.32156 | 29.93293 | 1.314× | 0.5206 | 1.4741 |
| [profile2](evidence/profile2.log) | 39.37103 | 16.03027 | 2.456× | 0.4718 | 1.2693 |
| [profile3](evidence/profile3.log) | 38.78459 | 16.04979 | 2.417× | 0.5076 | 1.2699 |
| [off3](evidence/off3.log) | 39.30915 | 29.93550 | 1.313× | 0.5109 | 1.5828 |

- **环境**　Ascend950DT_9574，`npu:0`，FP32，Python 3.12.15，PyTorch 2.12.0+cpu，torch_npu 2.12.0.post2，TileLang 0.1.16+gitc61f2b13，AscendC / tvm_ffi。使用 cjuv312，本地 TileLang 的 `torch_bench.py` 存在跳过不支持的 L2 flush 的修改。主测试直接用 torch_npu Profiler，分项实验用 MSPTI，均未调用该计时路径。
- **版本**　torch-tilelang [feat/support_extend @ 8f61b00](https://github.com/easy-tilelang/torch-tilelang/commit/8f61b00e2c49a819338290ea45f24c655ec51138)，从 Git 导出的该版本源码加载。learn-lab 提交 `dd33b512ea96c6178d607e4d2cf63159bbc06b92`，脚本为 `topics/01_ai/02_network/01_dlrm/run_inference.py`。[版本、脚本 SHA-256 和未舍入结果](evidence/summary.json)
- **正确性**　脚本使用种子 0，每个主进程在首次编译后校验，容差 `rtol=1e-4, atol=1e-5`，六次最大绝对误差均为 `5.96046e-08`。另保留同一模型、权重和输入缓冲区，依次写入 10 批新数据，交替使用等长及含空袋的变长偏移。共调用同一分区 11 次，零回退，新批次最大绝对误差 `8.94070e-08`。这些测试衡量输出数值一致性，不代表真实推荐数据集的 AUC。
- **时长口径**　Host 计时先预热 10 批，交替顺序执行 5 轮 × 100 批，在每轮两端同步。Device 另行采集，每次汇总 Ascend Hardware 上 `Task Type` 以 `KERNEL` 开头的完整时长事件，除以 100。排除启动间隙、主机调度和首次编译。包含编译及选优的 profile 首次调用约 3.78–3.90 秒，可能命中已有 JIT 缓存。
- **采集核验**　Profiler 提示停止采集时可能有记录不完整。12 份时间线均按时间排序检查了单流、正时长、事件数及每批名称序列。每份 Eager 与 off 均 2,000 条，profile 每份 1,100 条，共 21,300 条。所有 TileLang 事件逐一匹配最终 IR 的调用顺序，重算耗时与脚本输出在显示精度内相同。保留全部六次运行，未筛选最快值。随文日志省略本机绝对路径与进度控制字符，原始日志见证据包。
- **适用范围**　结论限于该脚本、设备、批大小及输入分布。主测试用重复输入，Profiler 采集过程与生产服务不同。框架在其他算子组合上的正确性仍需单独验证。

在包含该提交的 torch-tilelang 仓库根目录执行下列命令。将 `LEARN_LAB` 环境变量设为 learn-lab 仓库路径，或直接将 `DLRM_SCRIPT` 指向证据包内的 `reproduce/run_inference.py`。运行前先确认 Dynamo 的后端路径指向导出的源码。

```bash
eval "$(euv init bash)"
euv activate cjuv312
export DLRM_SCRIPT="${DLRM_SCRIPT:-$LEARN_LAB/topics/01_ai/02_network/01_dlrm/run_inference.py}"
snapshot=$(mktemp -d)
git archive 8f61b00e2c49a819338290ea45f24c655ec51138 src/torch_tilelang | tar -x -C "$snapshot"
export PYTHONPATH="$snapshot/src${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_TILELANG_AUTOTUNE_CACHE=''
python -c 'import torch, torch_tilelang as tl; print(tl.__file__, torch._dynamo.lookup_backend("tilelang").__code__.co_filename)'
for mode in profile off off profile profile off; do
    python -B -u "$DLRM_SCRIPT" --device npu:0 --benchmark --verbose --fusion "$mode"
done
```

完整证据包另附原始压缩时间线、运行日志、五种方案的 IR 和采集脚本。主测试的采集脚本在编译时记录图和分区对象，在时间线导出后、临时目录清理前复制文件，未修改模型、框架源码或计时循环。

## 7. 从实际 TIR 核对三项融合

[在交互报告中左右对照](index.html#tir) · [采集版本、编译配置与 SHA-256](evidence/tir/capture.json)

**先确定优化前的基准。** Eager 由 PyTorch 原生算子执行，没有 torch-tilelang 的 TIR。这里的前后对照是同一分区关闭可选融合（A，off）与开启融合后实际选中的方案（E，profile）。要判断哪一步带来多少收益，使用第 5 节的分项对照。

| 方案 | 编译内容 | 不同 PrimFunc | 每批 call_tir | 调度前 IR（含 Relax 主函数） | 送入 TileLang 的 TIR |
| --- | --- | ---: | ---: | --- | --- |
| A | 基线 · off | 18 | 20 | [计算定义](evidence/tir/A.ir.txt) | [调度结果](evidence/tir/A.scheduled.txt) |
| B | 五组 Linear + ReLU | 15 | 15 | [计算定义](evidence/tir/B.ir.txt) | [调度结果](evidence/tir/B.scheduled.txt) |
| C | B + 四表水平融合 | 12 | 12 | [计算定义](evidence/tir/C.ir.txt) | [调度结果](evidence/tir/C.scheduled.txt) |
| D | B + 索引点积 | 14 | 14 | [计算定义](evidence/tir/D.ir.txt) | [调度结果](evidence/tir/D.scheduled.txt) |
| E | 全部融合 · profile | 11 | 11 | [计算定义](evidence/tir/E.ir.txt) | [调度结果](evidence/tir/E.scheduled.txt) |

1. **先数调用。** 在每份 IR 末尾的 Relax 主函数中查找 `R.call_tir`。A 有 18 个不同的 TIR 函数，其中同一份 `relu` 在第 274、276、288 行共调用三次，因此每批共启动 20 次。E 有 11 个函数和 11 次调用。A、E 的启动顺序与各自的 NPU 时间线逐批一致。
2. **再看计算。** `@T.prim_func` 描述缓冲区、循环和读写。`T.grid` 是逻辑计算范围。单个函数内部可以有多个计算块，既不能按块数推断启动数，也不能从临时张量直接推断实际显存流量。
3. **最后看调度。** `*.scheduled.txt` 把每个最终内核的 TIR 按首次调用顺序排列，每个定义只列一次。可以核对线程绑定、局部累加和写回表达式。这一步位于 [调度与编译的交界](https://github.com/easy-tilelang/torch-tilelang/blob/8f61b00e2c49a819338290ea45f24c655ec51138/src/torch_tilelang/runtime.py#L130-L134)，后续仍有 TileLang 的代码生成。

以下每段代码摘自标明的真实行号，移除行首缩进并跳过无关行。各组的耗时对比使用主测试各 300 批的算术均值，分项实验单独标注。

### K01 · 把 ReLU 放进矩阵乘法的最终写回

第一层先把 13 维输入映射到 64 维，再加偏置、做 ReLU。观察偏置结果从一个内核的输出变为同一函数内部的中间量。

**FX 00–01**　`linear_nt → relu` → `fused_linear_nt_relu`。每批启动 2 次 → 1 次，本组平均耗时 2.040 → 1.166 μs。

**计算定义 · off**　[A.ir.txt](evidence/tir/A.ir.txt) 第 123、232、234 行

```python
add[v_i, v_j] = matmul[v_i, v_j] + inp_2[v_j]
T.reads(lv[v_i0, v_i1])
relu[v_i0, v_i1] = T.Select(lv[v_i0, v_i1] <= T.float32(0.0), T.float32(0.0), lv[v_i0, v_i1])
```

**计算定义 · profile**　[E.ir.txt](evidence/tir/E.ir.txt) 第 142、156、162 行

```python
add_intermediate = T.sblock_alloc_buffer((T.int64(4), T.int64(64)))
add_intermediate[v_i, v_j] = matmul[v_i, v_j] + inp_2[v_j]
relu_intermediate[v_i0, v_i1] = T.Select(add_intermediate[v_i0, v_i1] <= T.float32(0.0), T.float32(0.0), add_intermediate[v_i0, v_i1])
```

**调度后 · off**　[A.scheduled.txt](evidence/tir/A.scheduled.txt) 第 44、72 行

```python
C[m_start + i, j] = accumulator_ub[i, j] + inp_2[T.Cast("int64", j)]
output_chunk[chunk_lane] = T.Select(lv_chunk[chunk_lane] <= T.float32(0.0), T.float32(0.0), lv_chunk[chunk_lane])
```

**调度后 · profile**　[E.scheduled.txt](evidence/tir/E.scheduled.txt) 第 44 行

```python
C[m_start + i, j] = T.Select(accumulator_ub[i, j] + inp_2[T.Cast("int64", j)] <= T.float32(0.0), T.float32(0.0), accumulator_ub[i, j] + inp_2[T.Cast("int64", j)])
```

A 中 linear_nt 把加偏置的值写到 C，另一个内核从输入 lv 读回并执行 ReLU。E 的第 44 行将比较、取零和输出合为一次写回。调度前出现的 add_intermediate 是逻辑中间量，不能据此推断物理存储位置。

全网共五对，K01–K03、K08–K09。分项实验 A → B 节省 4.740 μs/批，涵盖全部五对。K10 的 Linear 与 K11 的 Sigmoid 仍分开执行。

TIR 对照均为 TileLang 的 off 与 profile。Eager 没有这条后端的 TIR。调度前 IR 来自主测试，调度后 TIR 在同一提交补采。

### K04 · 一次启动处理四张表，四个结果仍各自独立

每张表有自己的索引、偏移量与权重。调度前看四个求和块归属哪个函数，调度后看 blockIdx.x 如何把工作分给四张表。

**FX 06–09**　`4 × embedding_bag` → `grouped_embedding_bag`。每批启动 4 次 → 1 次，本组平均耗时 11.318 → 2.873 μs。

**计算定义 · off**　[A.ir.txt](evidence/tir/A.ir.txt) 第 47、60、73、86 行

```python
with T.sblock("embedding_bag"):
with T.sblock("embedding_bag"):
with T.sblock("embedding_bag"):
with T.sblock("embedding_bag"):
```

**计算定义 · profile**　[E.ir.txt](evidence/tir/E.ir.txt) 第 166、169、177、185、193 行

```python
T.func_attr({"op_pattern": 4, "tirx.noalias": True, "tl.bag_group": 4})
with T.sblock("embedding_bag_0"):
with T.sblock("embedding_bag_1"):
with T.sblock("embedding_bag_2"):
with T.sblock("embedding_bag_3"):
```

**调度后 · off**　[A.scheduled.txt](evidence/tir/A.scheduled.txt) 第 203、228、253、278 行

```python
eb_core = T.launch_thread("blockIdx.x", 1)
eb_core = T.launch_thread("blockIdx.x", 1)
eb_core = T.launch_thread("blockIdx.x", 1)
eb_core = T.launch_thread("blockIdx.x", 1)
```

**调度后 · profile**　[E.scheduled.txt](evidence/tir/E.scheduled.txt) 第 147、151、167、183、199 行

```python
core = T.launch_thread("blockIdx.x", 4)
if core >= 0 and core < 1:
if core >= 1 and core < 2:
if core >= 2 and core < 3:
if core >= 3 and core < 4:
```

A 左侧摘录的四个同名块分属四个 PrimFunc。E 把四个块放进一个 PrimFunc，用四个互斥的 core 区间分别处理表 0–3。这里 32 是可用核预算，实际网格只有 4 个逻辑块。

分项实验 B → C 节省 8.443 μs/批。E 的主函数第 252–257 行先取得四份 4×16 输出，再单独调用 concatenate。少的是三次启动，求和与拼接均保留。

T.launch_thread 是 TIR 的线程轴绑定。启动次数由 Relax 的调用点和 NPU 时间线共同确认，不能按线程数、分支数或块数计算。

### K06 · 由索引决定计算哪些点积，省去完整交互矩阵

原先每个样本先生成 5 × 5 个点积，再选出 10 个。融合后直接为十对索引做长度为 16 的归约。比较两侧 T.grid 的维度。

**FX 12–14**　`bmm_nt → getitem` → `indexed_dot`。每批启动 2 次 → 1 次，本组平均耗时 2.715 → 1.582 μs。

**计算定义 · off**　[A.ir.txt](evidence/tir/A.ir.txt) 第 11、18、103 行

```python
for z, i, j, k in T.grid(T.int64(4), T.int64(5), T.int64(5), T.int64(16)):
matmul[v_z, v_i, v_j] = matmul[v_z, v_i, v_j] + lv11[v_z, v_i, v_k] * lv11_1[v_z, v_j, v_k]
getitem[v_b, v_t] = lv12[v_b, inp_19[v_t], inp_20[v_t]]
```

**计算定义 · profile**　[E.ir.txt](evidence/tir/E.ir.txt) 第 205、209、212 行

```python
for row, t, k in T.grid(T.int64(4), T.int64(10), T.int64(16)):
T.writes(indexed_dot[v_row, v_t])
indexed_dot[v_row, v_t] = indexed_dot[v_row, v_t] + lv12[v_row, inp_19[v_t] % T.int64(5), v_k] * lv12_1[v_row, inp_20[v_t] % T.int64(5), v_k]
```

**调度后 · off**　[A.scheduled.txt](evidence/tir/A.scheduled.txt) 第 326、348、357 行

```python
C = T.match_buffer(C_handle, (4, 5, 5), strides=(25, 5, 1))
T.ascend_copy(T.region(accumulator[0, 0], 1, 16, 16), T.region(C[batch, 0, 0], 2, 1, 16, 16))
gi_core = T.launch_thread("blockIdx.x", 1)
```

**调度后 · profile**　[E.scheduled.txt](evidence/tir/E.scheduled.txt) 第 250、256、258 行

```python
dot_acc = T.sblock_alloc_buffer((1,), scope="local")
if (T.Cast("int64", step) + T.Cast("int64", core)) * T.int64(128) + T.Cast("int64", lane) < T.int64(40):
for k in T.unroll(16):
```

A 的 C 是 4×5×5 的矩阵，getitem 另行取值。E 只写 4×10 个输出，局部累加器 dot_acc 通过 16 次乘加得到一项。按逻辑计算，每批从 100 个点积降至 40 个，省去一个 400 B 的 FP32 中间张量。

分项实验 C → E 节省 1.129 μs/批。D 是另一路对照。这里的 60% 指逻辑点积数量的降幅，400 B 是张量大小，实际显存流量未测量。

本例 li、lj 均为 0–4 的非负下标。TIR 中的取模表达式和调度结果仅用于解释此输入，不能据此推断越界或任意负索引的行为。

### 采集来源和复核方法

- A、E 的调度前 IR 直接取自主测试的 `off1` 与 `profile1`。每种模式的三份归档分别相同。B、C、D 是同一分区的分项对照。五种方案是可比较的编译方案，D 从 B 分出，不能当作依次执行的五个编译 Pass。
- 使用提交 `8f61b00`、同一脚本与环境补采了五种方案的调度结果，以及 B、C、D 的调度前 IR。记录送往 `compile_scheduled_kernel` 的函数，并按执行器最终持有的内核对象筛选，排除未选中的调优尝试。五种方案的主函数逐字节匹配原分项实验，A、E 的完整调度前 IR 还分别匹配原三次主测试。补采仅用于解释代码，不参与原性能统计。
- 复用已编译内核可能保留较早的局部变量名。按相同复用顺序在离线环境重放调度，五份可读调度文本均与补采逐字节相同。可读文本默认省略部分布局元数据，证据包的 `raw/tir/*.metadata.json` 保留带元数据的逐函数导出。采集和校验脚本详见包内 `VERIFY.zh.md`。
