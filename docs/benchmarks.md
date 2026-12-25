# 性能验证与复现

[← 返回参考资料](../README.md#references)

先用相同输入对照 PyTorch 原生执行（eager），确认输出正确、目标分区实际执行且没有意外回退。再比较**每次调用中设备计算内核的累计耗时**，结合启动次数、额外拷贝和原生算子解释差异。

[新旧版本对照](#versions) · [设备与主机耗时](#attribution) · [合并启动对照](#launches) · [算子与子图对照](#subgraphs) · [分块与融合](#schedules) · [历史实验结论](#findings)

## 准备环境

按[安装与首次运行](01_install.md)配置环境。在仓库根目录执行以下命令，把 `0` 换成分配给你的物理卡号。在同一终端运行所选实验，报告和调优参数会写入临时目录。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
bench_dir=$(mktemp -d)
export TORCH_TILELANG_AUTOTUNE_CACHE="$bench_dir/schedule.db"
echo "$bench_dir"
```

复测时固定设备、CPU 亲和性、输入规格和软件版本，避免同卡并发计时。下面的基准都记录了实际加载的框架源码摘要 `source_sha256` 和 TileLang 版本 `versions.tilelang_runtime`。后者可能与安装包版本 `versions.tilelang` 不同。

<a id="versions"></a>

## 检查默认执行路径有无退化

[跨版本对照](../scripts/compare_device.py)在同一个 Python 进程中加载两份源码。先准备可信的基线快照，保留当前工作树。下面的命令对两种目标各跑两次独立进程。关闭分组调优的磁盘缓存，让两版从相同的空参数表开始搜索。底层 TileLang 编译缓存可以复用。

```bash
mkdir -p "$bench_dir/baseline"
git archive cda6c74 src | tar -x -C "$bench_dir/baseline"
for run in 1 2
do
    extra=()
    if [ "$run" = 1 ]; then extra=(--verify-tasks); fi
    for target in ascendc pto
    do
        TILELANG_DEFAULT_TARGET="$target" TORCH_TILELANG_AUTOTUNE_CACHE="" \
            python scripts/compare_device.py --baseline-src "$bench_dir/baseline/src" \
            --output "$bench_dir/$target$run.json" "${extra[@]}"
    done
done
```

两个版本各用同样的两批输入对照 eager，检查数值、输出步幅和完整编译覆盖。脚本仅测单个编译分区覆盖的整张 FX 图，不强制指定融合方案。预热各 10 次，再交替测量 8 轮，每轮每版执行 64 次。先按启动顺序核对内核名称和数量，再累计计算内核时间，除以 64 得到该轮每次调用的平均时间。任何一次出现意外原生节点、回退或启动序列不一致，都不能给出有效结果。

第一次运行另加 `--verify-tasks`，在计时结束后用 `torch_npu.profiler` 单独采集 3 次两版连续执行的设备任务。排除步骤标记后，要求每次导出的任务序列与两版计划完全一致。发现可见的额外复制或其他任务时会报错。

报告中 `baseline_sha256` 与 `source_sha256` 分别对应旧版和当前版。每个用例的 `samples_us` 记录逐轮设备微秒数，`median_us` 为各轮中位数。`paired_change_pct` 是每轮「新版耗时 / 旧版耗时 − 1」的中位数乘以 100，负数表示新版更快。结合 `launches` 和 `decision` 核对实际路径。该指标排除了主机耗时、启动间隙和非计算拷贝，不能据此推断端到端加速或额外拷贝的成本。

<a id="comparison-results"></a>

### 同卡对照结果

基线为 `cda6c74`，两版框架源码摘要前 12 位分别为 `a55c0422b6e6` 和 `80bcef348d0b`。设备为 Ascend950DT_9574，驱动为 7.0.t9.0.B827，CANN 9.3.0。使用 Python 3.12.16、PyTorch 2.12.0+cpu、torch_npu 2.12.0、实际加载的 TileLang 0.1.16+git01b1ffb0 和 TVM `de131ae4`。种子为 0，两个目标分别运行两次独立进程，按上面的命令采集。

**双分支图的累计计算时间下降 36.39% 到 39.55%，双矩阵乘图下降 12.52% 到 15.21%。** 表中显示旧版 → 新版每次调用的设备时间中位数，单位为微秒。括号内是配对变化，独立计算两个中位数再相除会略有不同。启动次数记录实际运行计划。

| 子图 | 每次启动 | AscendC 第一次 | AscendC 第二次 | PTO 第一次 | PTO 第二次 |
| --- | --- | --- | --- | --- | --- |
| 广播加、ReLU、乘 | 1 → 1 | 1.539 → 1.545（+0.34%） | 1.513 → 1.525（+1.02%） | 1.447 → 1.436（-0.59%） | 1.428 → 1.429（+0.19%） |
| 拼接与逐元素双分支 | 5 → 3 | 8.029 → 5.014（-37.60%） | 7.996 → 4.834（-39.55%） | 7.905 → 5.031（-36.39%） | 7.865 → 4.821（-38.63%） |
| 四路线性投影及独立加法 | 10 → 10 | 10.697 → 10.678（-0.11%） | 10.644 → 10.655（+0.07%） | 10.751 → 10.737（-0.05%） | 10.709 → 10.712（+0.05%） |
| 12 算子逐元素链 | 1 → 1 | 2.832 → 2.829（-0.07%） | 2.821 → 2.832（+0.32%） | 2.895 → 2.893（-0.08%） | 2.873 → 2.891（+0.38%） |
| 行均值与倒平方根 | 1 → 1 | 6.005 → 5.968（-0.17%） | 6.354 → 6.390（+0.27%） | 6.056 → 6.036（-0.36%） | 6.428 → 6.417（-0.04%） |
| 批量矩阵乘与 Softmax | 8 → 8 或 7 | 25.556 → 25.564（-0.01%） | 25.544 → 24.279（-4.97%） | 24.844 → 23.560（-5.13%） | 24.885 → 23.646（-5.00%） |
| 双矩阵乘、GELU 和残差 | 8 → 5 | 28.281 → 24.671（-12.75%） | 28.224 → 24.676（-12.52%） | 24.685 → 20.927（-15.21%） | 24.228 → 21.007（-13.25%） |
| 四表分段求和 | 1 → 1 | 2.717 → 2.720（+0.18%） | 2.677 → 2.677（+0.08%） | 2.562 → 2.564（-0.10%） | 2.505 → 2.501（-0.21%） |

四次运行的两批输出和步幅均通过 eager 对照，8 个用例均为单个完整编译分区。每种目标的首次运行还逐项对照了导出的任务序列，没有发现计划之外的任务。

- **两个可稳定获益的子图**有一个融合组超出调度范围，同时还有可合并的计算。双分支图保留拼接及其后的激活，将另一支的加法、ReLU 和乘法合为一次启动。双矩阵乘图保留第一段的 GELU，将第二次矩阵乘与结果转换、偏置和残差加法合并。两者都少了一部分中间结果的写回与重读。
- **带 Softmax 的子图**可把第二次批量矩阵乘与末尾类型转换合并。AscendC 第一次内部选优时收益未达门槛，保留 8 次启动，其他三次采用 7 次启动。表中的跨版本复测和编译时的三轮选优相互独立。
- **其余五图**的新旧内核名称与顺序一致。四路投影保留了原有的线性投影与 ReLU 融合，独立加法分支的局部融合没有取代它。四次对照的配对变化介于 -0.59% 与 +1.02% 之间。

AscendC 广播图的两个进程均有小幅上涨。为复核这个结果，保持相同条件，在新进程中向 AscendC 命令追加 `--rounds 32`，不启用任务导出。两版广播图仍调用同一个内核，设备时间中位数均为 1.539 微秒，配对变化为 -0.09%，没有复现先前的上涨。该次复测中，双分支图下降 39.65%，双矩阵乘图下降 12.67%。

<details>
<summary>输入和适用范围</summary>

- FP32 广播使用 `[7,65]` 与 `[65]`。双分支使用两个 `[32,65]`。四路投影使用两个 `[16,32]` 和四个 `[32,32]` 权重。逐元素链在 `[256,1024]` 上重复四次乘、加、ReLU。归约输入为非负 `[128,256]`。
- BF16 批量矩阵乘使用 `[4,128,64]`、`[4,64,128]` 和 `[4,128,64]`。双矩阵乘输入为 `[128,256]`，两层权重为 `[256,1024]`、`[1024,256]`，各有一维偏置，末尾加回输入。
- 分段求和使用四张 `[1024,16]` FP32 表。每张表有 128 段，每段 5 个索引，索引和偏移均为独立的 INT32 张量。
- 结论只适用于上述输入和环境。更深的重复激活链在内联后可能产生很大的表达式，未取得可比的设备样本。这里没有评估首次编译耗时、应用端到端延迟或所有合法形状。

</details>

<a id="attribution"></a>

## 时间花在设备计算还是主机提交

[图执行归因脚本](../scripts/benchmark_graph_attribution.py)需要 AscendC、PTO 和 `torch_npu.profiler`。脚本在两个目标上分别测量三个 BF16 子图，包括 `x.T + bias`、`relu(x.T + bias)` 和含两次矩阵乘的前馈计算。带 ReLU 的用例强制使用单内核候选，不能据此判断默认选型。

```bash
python scripts/benchmark_graph_attribution.py --rounds 6 \
    --output "$bench_dir/attribution.json"
```

在 `backends.<目标>.<用例>` 下按以下顺序查看结果。要核实被测包源码与当前提交一致，可追加 `--source-revision HEAD`。

1. 对比 `device_profile.eager` 和 `device_profile.compiled` 的 `median_summed_task_us`。脚本单独采集各 6 次调用，每次累加设备任务耗时后取中位数，单位为微秒。用 `names_in_launch_order` 核对任务和顺序。
2. 若设备计算更快，`timing.variants` 中的 `median_wall_ms` 却更高，再看 `isolated_host_us` 中的分区签名、运行器入口、输出分配和提交耗时。主机提交和设备执行可能重叠，不能直接相加。

<a id="launches"></a>

## 合并四张表的求和能否减少设备耗时

[分组求和脚本](../scripts/benchmark_grouped_launches.py)使用四张独立的 FP32 表，每张 `[1024, 16]`，默认每表 128 组，每组 5 个索引。索引和偏移均为设备上的 int32。脚本会原位更新索引，再次核对输出和步幅。

```bash
python scripts/benchmark_grouped_launches.py --target ascendc --rounds 5 \
    --output "$bench_dir/launches.json"
```

| 要验证什么 | 如何读报告 |
| --- | --- |
| 合并启动的影响 | 比较 `timing.preallocated` 下 `split`（每次两张表，共两次）和 `merged`（一次四张表）的 `median_kernel_ms`。两者每表核数相同，表间并行度会变化，差值不能视作一次启动的固定开销。 |
| 框架实际选中了什么 | 查看 `plans.optimized.partition` 中的 `kernel_count` 和 `fusion_decision`。只有 `selection_measurement.status` 为 `measured` 才能确认完成了候选计时。 |
| 完整调用的变化 | `timing.end_to_end` 对照上述两种固定分组，`timing.selection` 对照 eager、固定基线和自动选优。各方案在同一进程中共享编译缓存，`first_call_ms` 不适合比较冷启动成本。 |

设备计时先预热 10 次，每轮用预分配缓冲区回放 64 次，取各轮均值的中位数。可用 `--bags` 改变每表工作量，或用 `--target pto` 切换编译目标。换用新的调优缓存复测时，底层 TileLang 编译缓存仍可能命中。

<a id="subgraphs"></a>

## 单个算子的变化对整图有什么影响

[图基准](../scripts/benchmark_graph.py)的 `attention` 和 `ffn` 用例先用两组输入校验数值和分区，再分别测量整图和其中的算子。省略 `--bench` 可以只做校验。

```bash
for workload in attention ffn
do
    python scripts/benchmark_graph.py --workload "$workload" --target ascendc \
        --dtype bfloat16 --seed 0 --bench --repeats 5 --output "$bench_dir/$workload.json"
done
```

- `attention` 在两次批量矩阵乘之间执行缩放和末轴 Softmax。单独运行该用例时，追加 `--native-softmax-control` 可把局部测量换成 Torch Softmax 的整图对照，其中也包含分区切换的影响。
- `ffn` 将 `[128, 256]` 输入投影到 1024 维，经过精确 GELU 后投影回 256 维并加残差。改用 `--dtype float16` 时，GELU 由 PyTorch 执行，`local_operator.graph` 为 `null`。

先看 `graph` 和 `local_operator.graph`。原生 Softmax 对照用 `native_softmax_control` 代替局部报告。即使 `fusion_decision` 显示候选编译失败，分区仍可执行原有编译方案。用 [`compiled_calls` 和 `fallback_calls`](02_usage.md#partition-report) 确认实际执行路径。

再对比 `timing.scopes` 下各组的耗时。`event_ms` 包含流上等待提交的间隙，`wall_ms` 包含主机调度和同步，两者都不能代替计算内核累计耗时。

以上脚本测量 event 和 wall 时间时，每轮交换方案的执行顺序。样本缺失、任一侧相对极差（极差除以中位数）超过 2% 或各轮快慢方向不一致时，配对耗时比为 `null`。这项稳定性检查与编译器的[分区选优规则](03_compilation.md#selection-timing)各自独立。

<a id="schedules"></a>

## 如何区分分块和融合的影响

同一个图基准还支持 `--workload elementwise` 和 `--workload gemm_epilogue`，可用 `--rows`、`--cols` 和矩阵乘的 `--k` 调整形状。矩阵乘需指定 `--dtype bfloat16` 或 `--dtype float16`。

加上 `--bench` 后，比较 `variants` 下三组编译方案的计时。A 和 B 都不融合，只调整分块。B 和 C 对比融合前后，逐元素用例保持相同的分块和核分配。矩阵乘用例还改变了尾部调度，因此仅报告两项改动的合并收益。批量运行这两类用例可使用[验收脚本](01_install.md#verification)。

<a id="findings"></a>

## 历史实验结论

这些观察仅适用于表中的旧版本和输入。当前版本的性能请用上面的命令复测。

| 实验条件 | 当时的观察 |
| --- | --- |
| `8f61b00`，Ascend950DT_9574，AscendC，FP32，批量 4 | 同一分区依次融合线性投影与 ReLU、合并四表求和、按索引直接计算点积，内核启动从 20 次减至 11 次。四表合并节省的设备时间最多。整图的设备计算快于 eager，同步调用却更慢。 |
| `c348d13 → 9386f7e`，BF16 末轴 Softmax `[4, 128, 128]` | 独立算子的内核启动从 7 次减至 1 次，所在子图从 14 次减至 8 次。计时波动超过阈值。 |
| `9386f7e → 459f078`，BF16 精确 GELU `[128, 1024]` | GELU 参与编译后，两个投影合入同一分区。独立 GELU 慢于 eager，整图的同步耗时却在多组复测中下降。计时波动仍超过阈值。 |
| `331ddd7`，BF16 转置视图 `[1024, 1024]` 加偏置和 ReLU | 强制融合成单内核后，设备任务累计耗时仍高于 eager。遇到类似情况，应先检查转置读取的访存方式。 |

后三组使用 Ascend 950PR、CANN 9.3.0、TileLang `4b03a249`，分别测量 AscendC 和 PTO。

<details>
<summary>如何复测旧版本或找回原始数据</summary>

- **四表求和**可用当前分组脚本加 `--bags 4` 复测合并启动。复现旧版整图还需要外部 `learn-lab` 仓库的 `dd33b51`。当时用 MSPTI 对同一分区的候选方案轮换计时，预热 10 批后测 5 轮，每轮每方案 64 批。
- **Softmax 和 GELU** 采用同卡交替计时。这两项实验原用的脚本只在历史提交中保留。请在独立副本中分别检出 [Softmax](https://github.com/easy-tilelang/torch-tilelang/tree/9386f7e313e8ad7a512e5c4b0f28318ef1a47a67/scripts) 或 [GELU](https://github.com/easy-tilelang/torch-tilelang/tree/459f078b2788823b4135df8035ba5ae2371e8411/scripts) 对应的提交，按原报告中的命令与表中左侧的基线版本对照。
- **转置读取**使用 `71c332f` 的归因脚本，将 `PYTHONPATH` 指向 `331ddd7` 的 `src`，追加 `--source-revision 331ddd7` 核对源码。

[原报告、逐轮数据和复现命令](https://github.com/easy-tilelang/torch-tilelang/tree/b6f503091de89f4027e418512447c800a585d1c4/docs/benchmarks)保存在 Git 历史中。已有完整仓库历史时，可将这份快照解到上面的临时目录。

```bash
git archive b6f5030 docs/benchmarks | tar -x -C "$bench_dir"
```

</details>
