# 图执行归因与合并启动对照

在已安装当前源码和 Ascend 依赖的环境中，从仓库根目录运行。下面用物理卡 0，按实际分配替换。跨进程比较时保持设备、CPU 亲和性和输入规格一致，避免多个任务同时在同一卡上计时。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

复测时请核对报告中的 `versions`。`tilelang` 是已安装的发行包版本，`tilelang_runtime` 是执行编译的进程实际加载的版本。通过 `PYTHONPATH` 使用源码时，两者可能不同。若能定位 Git 仓库，`tilelang_git` 和 `tvm_git` 还会记录对应提交。

## 合并启动能节省多少时间

[分组求和基准](../../scripts/benchmark_grouped_launches.py) 使用四张独立的 FP32 表，每张为 `1024 × 16`，默认每表 128 个包，每包 5 个索引。索引与偏移都在设备上，使用 int32。脚本在同一进程内比较两类方案。

| 对照 | 执行方式 | 能回答的问题 |
| --- | --- | --- |
| 固定分组 | `split` 每次启动处理两张表，`merged` 一次处理四张表 | 相同分组归约实现下，合并启动对设备和完整调用各有什么影响 |
| 实际选型 | PyTorch `eager`、`fusion="off"`、`fusion="profile"` | 用户打开融合后实际选中了哪个方案，耗时如何变化 |

单表调度与分组调度的线程分工、向量化方式不同。固定对照只在首次导入时指定分组宽度，两边都用[分组归约](../../src/torch_tilelang/schedules/ascend/embedding_bag.py)，保持相同的 32 核预算、128 个线程和 4 元素向量宽度。脚本读取实际生成的内核网格，按同形状表的数量均分，默认每张表分到 4 个核。合并后同时工作的核数会变化，耗时差包含表间并行度的影响，不能直接用作一次启动的固定开销。

```bash
bench_dir=$(mktemp -d)
for run in 1 2 3
do
    TORCH_TILELANG_AUTOTUNE_CACHE="$bench_dir/schedule-$run.db" \
        python scripts/benchmark_grouped_launches.py --target ascendc --rounds 5 \
        --output "$bench_dir/launches-$run.json"
done
```

每个进程都使用独立的空调优参数缓存，底层 TileLang 编译缓存仍可复用。实际选型沿用框架默认配置，只指定目标后端和融合模式。比较 `plans.profile.partition` 中的 `fusion_decision`、`kernel_count` 和各轮耗时，确认选型和收益能否复现。使用同一个调优参数缓存路径还可测量缓存复用。

- 调整 `--bags` 可以改变每表工作量。两种方案的每表核数不一致时，脚本会拒绝对照。
- 默认每张表使用独立索引与偏移。使用 `--target pto` 可测量 PTO。两端都用 int32，避免向量化归约在 PTO 上分配不支持的 int64 局部变量。
- 在 AscendC 上追加 `--shared-indices` 可以让四张表复用同一对索引和偏移。使用 TileLang `c61f2b13` 和 `--target pto` 时，该方案曾因重复的主机参数名而编译失败。脚本保留原始共享关系，编译失败时不输出比较结果。

脚本预热后原位更新随机索引，核对各方案的全部输出与步幅，检查实际分区、内核次数和多输出缓冲区。图执行回退、固定分组未命中或预分配回放的设备任务记录不完整时停止测量。只有经过校验的输入才会用于[预分配回放](../../scripts/kernel_replay.py)。

### 如何读 JSON

时间单位为毫秒。脚本按 `protocol.preparation_order` 依次准备 `split → merged → off → profile`。后面的方案可以直接命中前面方案编译过的内核，尤其是 `profile` 可能选中与 `merged` 相同的内核。`first_call_ms` 仅用于诊断本进程的准备开销，不能用来比较独立冷启动成本或推算调优成本的摊销次数。

`--rounds` 控制外部稳态测量轮数（`protocol.rounds`），默认 5 轮。框架内部自动选型的配置轮数 `protocol.selection_rounds` 沿用 `GraphConfig.benchmark_repeats`，默认 3 轮。`protocol.round_statistic` 按指标给出轮内统计方式，`protocol.across_rounds` 表示轮间取中位数。

分组候选未被选中时，`fusion_decision` 可能保留前一阶段的决策和样本。请用 `selection_measurement.status` 判断分组候选是否完成计时。缓存命中后若重新搜索，以最后一次采集为准。

| 状态 | 含义及对 `wall_speedup.off_over_profile` 的影响 |
| --- | --- |
| `measured` | 已取得分组候选的设备样本，`selection_measurement.rounds` 记录实际轮数。即使实测后保留基线，仍按下述稳定性规则计算耗时比。 |
| `unavailable` | 设备计时不可用，`selection_measurement.reason` 记录原因。保留各方案原始耗时，耗时比为 `null`。 |
| `not_run` | 未进入分组计时，例如没有候选通过编译与校验。保留各方案原始耗时，耗时比为 `null`。 |

| 字段 | 测量边界 |
| --- | --- |
| `plans.*.first_call_ms` | 从第一次调用编译图到设备同步，包含编译、校验及可能的调优，受已有缓存和执行顺序影响 |
| `timing.preallocated.*.kernel_ms` | 复用所有输入和输出缓冲区的设备内核累计耗时。每种方案先预热 10 次，再每轮回放 64 次，按调用求算术平均，排除内核之间的空隙 |
| `timing.preallocated.*.wall_ms` | 对同一组缓冲区执行适配器提交并同步，跳过图调度、动态检查和输出分配 |
| `timing.end_to_end.*.wall_ms` | 完整编译调用，包含分区调度、动态索引检查、分配和设备同步 |
| `timing.selection.*.wall_ms` | 同一输入下 eager、关闭融合和真实选型后的同步端到端耗时 |

[计时工具](../../scripts/transformer_timing.py) 逐轮交替执行顺序。`event_ms` 覆盖当前设备流的一次调用，包含提交间隙，每轮取 101 次采样的中位数。`wall_ms` 每轮取采样时间预算内的中位数。`wall_speedup` 记录按轮配对的耗时比，超过 1 表示分母方案更快。样本缺失、任一侧相对极差超过 2% 或加速方向不一致时为 `null`。不同测量范围可能重叠，不能简单相减来分摊开销。

## 查看分区与主机开销

[图执行归因探针](../../scripts/benchmark_graph_attribution.py) 依次在 AscendC 和 PTO 上测量转置加偏置、转置加偏置后接 ReLU 和包含两次矩阵乘的前馈计算，需要两个后端及 `torch_npu.profiler` 可用。

```bash
python scripts/benchmark_graph_attribution.py --source-revision HEAD --rounds 6 \
    --output /tmp/graph-attribution.json
```

`--source-revision` 校验已加载的包源码与指定提交一致。测量本地未提交的包改动时可省略。探针在分区命中缓存后捕获实际运行器、输入存储格式以及内核参数。用 `isolated_host_us` 分别观察签名生成、运行器入口、分配和预分配提交。

`--rounds` 控制主机探针和 event、wall 计时。设备跟踪单独采集每种方案的 6 次调用（`device_profile_calls`）。探针逐项核对编译计划与 `device_profile` 的任务名称和顺序，数量相同但名称或顺序不同也会拒绝生成报告。

每组测量前后的设备快照保存在 `device_before`、`device_after`。探针优先使用 `npu-smi` 查询 `proc-mem` 和 `usages`。命令缺失、超时、执行失败、返回空结果或输出无法解码时，改用 `asys info -r status -d <物理卡号>`，将原始输出保存在 `status`。快照的 `source` 标明实际使用的工具。两种工具都不可用时，`unavailable` 记录各自的失败原因，基准继续执行。仅凭 `asys` 提供的健康状态、利用率和 HBM 用量无法确认设备独占。
