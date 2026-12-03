# 转置加法、融合 ReLU 和前馈层的耗时归因

本报告对应 `torch-tilelang` 提交 `331ddd7`，使用驱动 25.9.0、CANN 9.3.0 和物理 5 号 Ascend 950PR。三个 BF16 工作负载在 AscendC 和 PTO 上都通过了数值、步幅和实际内核调用检查。六组的端到端耗时都在全部六轮中高于 PyTorch eager。该卡有一个约占 1103 MB 显存的其他进程，各组计时前后的利用率快照只反映采样瞬间。每组至少有一侧的端到端样本相对极差超过 2%，归档中的稳定耗时比均为 `null`。[逐轮数据、软件版本、实际内核名称与设备采样](graph-attribution.json)

| 后端 | 负载 | 同步端到端 µs，eager → 编译 | 流上 event µs，eager → 编译 | 设备任务耗时之和 µs，eager → 编译 |
| --- | --- | ---: | ---: | ---: |
| AscendC | 转置加行偏置 | 26.65 → 113.02 | 13.20 → 60.93 | 13.53 → 61.37 |
| AscendC | 转置加行偏置与 ReLU | 30.67 → 116.11 | 16.02 → 65.78 | 16.37 → 66.88 |
| AscendC | 完整前馈层 | 40.66 → 92.80 | 33.07 → 86.73 | 19.40 → 40.90 |
| PTO | 转置加行偏置 | 26.35 → 113.95 | 13.22 → 60.27 | 13.01 → 60.13 |
| PTO | 转置加行偏置与 ReLU | 30.14 → 114.63 | 16.03 → 60.48 | 16.25 → 60.66 |
| PTO | 完整前馈层 | 40.82 → 125.04 | 32.80 → 118.71 | 18.04 → 30.51 |

前两组使用预先生成的 `1024×1024` 稠密矩阵转置视图和长度 1024 的偏置。两条路径都从同一个视图读取，计时从模型调用开始。通过 `torch.compile` 的有序分区执行，分别确认一个 `add` 内核和一个 `fused_add_relu` 内核。融合样本在构建时固定使用 FuseTIR 的候选，比较同一输入上的单内核方案。完整前馈层沿用仓库的 `128×256 → 1024 → 256` 负载，保持默认关闭融合的基线。其两次矩阵乘、精确 GELU、偏置与残差均在一个分区内，共八次内核调用。所有图均无原生 FX 节点、零回退。[负载定义](../../../scripts/transformer_workloads.py) · [基准入口](../../../scripts/benchmark_graph_attribution.py)

## 主机端独立探针

每个数值是六轮中位数，单位 µs。每轮在空闲流上做 51 次单独的主机时钟测量，设备同步位于计时区间外。

| 后端 | 负载 | 分区签名 | 运行器入口 | 输出分配 | 预分配参数的内核提交 |
| --- | --- | ---: | ---: | ---: | ---: |
| AscendC | 转置加法 | 5.93 | 13.68 | 2.06 | 3.71 |
| AscendC | 融合加法与 ReLU | 5.81 | 13.58 | 2.06 | 3.54 |
| AscendC | 完整前馈层 | 6.41 | 13.18 | 16.82 | 29.53 |
| PTO | 转置加法 | 6.02 | 13.89 | 2.11 | 7.50 |
| PTO | 融合加法与 ReLU | 6.20 | 14.25 | 2.14 | 7.67 |
| PTO | 完整前馈层 | 6.47 | 13.14 | 16.81 | 60.11 |

分区签名探针实际调用缓存键函数。运行器入口探针执行输入校验、设备上下文、在流上登记输入及值槽位创建，随后直接返回第一个输入。输出分配探针按一次实际调用的各个输出形状、设备和类型分配新张量，并持有到该次采样计时结束。提交探针按原始调用顺序，使用捕获并保活的物理 ABI 实参提交全部内核，计至最后一次适配器调用返回。各探针独立运行，生产执行中的设备工作和宿主提交可以重叠，直接相加无法重建端到端耗时。

## 优先处理的开销

- **转置读取应先优化设备访存。** 即使已经融合为单内核，设备任务在两条后端仍需约 61–67 µs，eager 两次任务合计约 16 µs。优先在该转置矩阵和行偏置上试验分块转置读取，再配对复测整段 `relu(x.T + bias)`。现有数据支持保留这条原生路径用于功能覆盖，暂缓把该融合候选设为默认性能路径。
- **前馈层应优先减少中间张量和提交次数。** 编译图有八次设备任务，eager 有六次。PTO 的八次预分配提交约 60 µs，八个输出分配约 17 µs。优先验证将投影后的类型转换和偏置加法并入矩阵乘尾部。AscendC 的 GELU 单个任务中位数约 17.8 µs，也是明确的设备热点。评估改动时同时检查数值、任务数、端到端和设备任务耗时。

## 复测方法

配对计时在首轮编译和正确性核对完成后进行。eager 和编译图各预热 30 次，按轮交替执行顺序，共六轮。每轮的流上 event 包括等待主机继续提交的间隙。同步端到端从主机发起单次调用计至设备完成。以仓库的 2% 相对极差和配对方向检查决定是否报告稳定耗时比。[计时实现](../../../scripts/transformer_timing.py)

设备任务列来自单独运行的 `torch_npu.profiler`，每个变体采集六次调用。每次调用后额外提交一个单元素 `aclnnNeg`，用于在 CANN 导出记录中定位调用边界。脚本要求六个完整边界，将任务名含 `aclnnNeg` 的标记排除，核对每次实际任务的顺序，并检查编译版的任务数与真实适配器调用数一致。表中数据取每次调用内 `kernel_details.csv` 的 `Duration(us)` 求和后的中位数。标记只进入 profiler 采集，配对 event、同步端到端和主机探针均独立执行。[每个设备任务的原名和每次调用的原始时长](graph-attribution.json)

复现这份报告需要分别固定两份源码。归因脚本和辅助脚本取自发布报告的 `71c332f`，被测包取自 JSON 中的 `source_revision`（`331ddd7`）。在已配置 AscendC、PTO 和 profiler 的环境中，从仓库根目录运行以下命令。卡号和 CPU 亲和性沿用原测量，其他主机请按已分配的硬件调整。`--source-revision` 会校验实际导入的包源码摘要，结果写入临时目录。

```bash
bench_dir=$(mktemp -d)
git clone --quiet --no-checkout . "$bench_dir/driver"
git -C "$bench_dir/driver" switch --quiet --detach 71c332f
git archive 331ddd7 src/torch_tilelang | tar -x -C "$bench_dir"
ASCEND_RT_VISIBLE_DEVICES=5 OMP_NUM_THREADS=1 PYTHONPATH="$bench_dir/src${PYTHONPATH:+:$PYTHONPATH}" \
  taskset -c 112-115 python "$bench_dir/driver/scripts/benchmark_graph_attribution.py" \
  --source-revision 331ddd7 --rounds 6 --output "$bench_dir/graph-attribution.json"
```

对 `8a8a84b` 自身做归因时存在已复现的限制。预热后的分区命中缓存会直接调用运行器的 `_run_with_storage_formats`，脚本只在 `TorchGraphRunner.__call__` 上采集运行器。第一项 `ascendc transpose_add` 便会在 `capture_launches` 解包时得到 `ValueError: not enough values to unpack`。上面的命令用于复测历史包。若要测量 `8a8a84b` 的整图 event 和端到端耗时，可以使用 `scripts/benchmark_graph.py --workload ffn --bench` 或 `--workload attention --bench`，这两个入口也记录分区与内核数。[归因探针](../../../scripts/benchmark_graph_attribution.py) · [分区运行器](../../../src/torch_tilelang/backend.py) · [整图基准](../../../scripts/benchmark_graph.py)
