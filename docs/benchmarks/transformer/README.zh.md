# Transformer 子图在 Ascend 上的分区与耗时

本文记录 2026-12-02 的基线与 Softmax、GELU 对照实验。在 `c348d13` 和 `9386f7e` 之间，BF16 `[4,128,128]` 末轴 Softmax 在 AscendC 和 PTO 上均由 7 次内核调用减至 1 次，完整注意力由 14 次减至 8 次。在 `9386f7e` 和 `459f078` 之间，完整前馈层的 GELU 进入了 TileLang 分区。两组跨版本测量的波动均超过报告稳定加速比所用的 2% 阈值。[Softmax 原始数据](softmax-before-after.json) · [GELU 原始数据](gelu-before-after.json)

`c348d13` 的基线与原生 Softmax 对照使用 Ascend 950PR、驱动 25.9.0 和 CANN 9.2.2。后续 Softmax、GELU 跨版本测量记录的是 CANN 9.3.0。各组均使用 PyTorch 2.12.0+cpu、torch-npu 2.12.0.post2、BF16、种子 0、静态形状、有序分区和 `fusion="off"`。基线 JSON 记录的 TileLang 发行包版本为 `0.1.15+gitabaa21cb`，跨版本 JSON 还记录了实际源码提交 TileLang `4b03a249` 和 TVM `5fb5cb27e`。[基线环境](ascendc-attention.json) · [跨版本环境](softmax-before-after.json)

## 测量当前检出

在已配置 Ascend 的 Python 环境中，从仓库根目录运行。将物理卡号 `7` 替换为分配给当前进程的卡。以下命令测量完整注意力与独立 Softmax，也可将 `--workload` 改为 `ffn` 测量前馈层与 GELU。测 PTO 时使用 `--target pto --execution-backend pto`。[安装手册](../../install.zh.md) · [整图基准脚本](../../../scripts/benchmark_graph.py)

```bash
report_dir=$(mktemp -d)
ASCEND_RT_VISIBLE_DEVICES=7 OMP_NUM_THREADS=1 PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" \
  python scripts/benchmark_graph.py --workload attention --target ascendc --execution-backend tvm_ffi \
  --dtype bfloat16 --seed 0 --bench --repeats 5 --output "$report_dir/attention.json"
```

JSON 中的 `graph` 给出两次正确性验证的分区与回退计数，`local_operator` 给出局部算子的执行信息，`timing.scopes` 包含各轮 event 和端到端时间（毫秒）。下方历史表格统一换算为微秒。

当前的跨版本基准由各编译子进程上报[软件版本](../launches.zh.md)，汇总在 JSON 顶层的 `versions`。两版源码在 AscendC 和 PTO 上使用的软件版本必须一致，否则脚本会指出不一致的后端和版本组并停止对照。

## 优化前的两个子图

| 子图 | 输入和运算 | 每次执行的 TileLang 分区和内核 | 计划内的 Torch 节点 |
| --- | --- | --- | --- |
| 前馈层 | `[128,256]` 输入投影至 1024 维，经过精确 GELU，再投影回 256 维并加残差 | 两个分区分别调用 3 和 4 个内核 | 一个 GELU |
| 注意力核心 | Q、V 均为 `[4,128,64]`，K 已按 `[4,64,128]` 连续存放。依次执行 `bmm`、乘以 0.125、末轴 Softmax 和第二个 `bmm` | 一个分区调用 14 个内核，同形状的独立 Softmax 调用 7 个内核 | 0 |

每个子图用两组输入与 NPU eager 对照。前馈层第二次调用复用权重和偏置，注意力第二次调用更换 Q、K、V。两条后端均通过形状、类型与数值检查，分区回退次数为 0。JSON 中的 `compiled_calls` 是这两次正确性验证期间的分区调用次数，`kernel_count` 是每次前向执行的 TileLang 内核调用数。

## 优化前的五轮计时

下表单位为微秒。每个后端的每种负载各启动一个新进程，每格为该进程中五轮测量的中位数。事件时间覆盖当前 NPU 流上的一次调用，包括内核之间等待主机发射的间隙。端到端时间从主机发起一次调用起计至设备同步完成。两种计时均预热，保持热缓存，输入和权重已在设备上。局部 GELU 和 Softmax 使用对应子图的真实中间张量。[计时实现](../../../scripts/transformer_timing.py)

| 子图 | 后端 | 编译图事件 | eager 事件 | 编译图端到端 | eager 端到端 |
| --- | --- | ---: | ---: | ---: | ---: |
| 前馈层 | AscendC | 94.42 | 33.06 | 99.78 | 39.09 |
| 前馈层 | PTO | 118.01 | 30.89 | 126.26 | 38.74 |
| 注意力 | AscendC | 107.40 | 21.03 | 116.22 | 29.97 |
| 注意力 | PTO | 156.45 | 21.33 | 162.80 | 29.49 |

| 局部算子 | 后端 | TileLang 事件 | eager 事件 | TileLang 端到端 | eager 端到端 |
| --- | --- | ---: | ---: | ---: | ---: |
| GELU `[128,1024]` | AscendC 环境 | — | 6.83 | — | 14.74 |
| GELU `[128,1024]` | PTO 环境 | — | 6.76 | — | 14.60 |
| Softmax `[4,128,128]` | AscendC | 65.30 | 7.18 | 80.16 | 14.99 |
| Softmax `[4,128,128]` | PTO | 86.57 | 7.16 | 92.30 | 15.06 |

每轮交替安排编译图和 eager 的顺序。两边各自的五轮极差除以中位数均须在 2% 以内，且各轮比较方向一致，报告才给出耗时比。首轮实验中，AscendC 独立 Softmax 的端到端耗时满足条件，eager 与编译版的配对比值为 0.188。四组整图对比均超出波动阈值。原始样本、分区目标和原生执行原因保存在各次运行的 JSON 中。[AscendC 前馈层](ascendc-ffn.json) · [AscendC 注意力](ascendc-attention.json) · [PTO 前馈层](pto-ffn.json) · [PTO 注意力](pto-attention.json)

## 在同一注意力图中切换 Softmax

第二次独立运行中，基线编译整个注意力子图，对照组在两个 TileLang `bmm` 之间调用 Torch 的 `aten._softmax.default`。两组使用同一批输入，缩放操作也由 TileLang 执行。对照组的分区数由 1 变为 2，TileLang 内核数由 14 变为 7，另有一次 Torch Softmax。两种 Softmax 入口在两组输入上的 eager 数值完全相同，两种完整注意力图也均通过与原始 eager 的核对。

| 后端 | 基线事件（µs） | 对照事件（µs） | 基线端到端（µs） | 对照端到端（µs） |
| --- | ---: | ---: | ---: | ---: |
| AscendC | 111.07 | 87.97 | 117.96 | 97.70 |
| PTO | 160.14 | 114.13 | 165.53 | 123.51 |

两条路径各五轮的配对方向一致，部分样本的波动超过 2%，整图速度比保留为 `null`。这项对照同时包含 Softmax 实现和分区切换的开销。该基线中的前馈层 GELU 由 Torch 执行，局部测量只覆盖 GELU 自身的耗时。[AscendC 对照](ascendc-attention-control.json) · [PTO 对照](pto-attention-control.json)

## 复现基线

以下命令从包含这些历史提交的本仓库根目录执行，要求已经配置 AscendC 和 PTO 运行环境。示例沿用历史物理卡号与 CPU 亲和性，实际运行请替换成已分配的卡和可用 CPU。只暴露一张卡后，进程内设备为 `npu:0`。先建立独立的本地检出目录，后文的两组跨版本实验也使用这个目录。每段命令可以在完成这一步后独立运行。

```bash
bench_dir=$(mktemp -d)
git clone --quiet --no-checkout . "$bench_dir/repo"
```

基线使用 `c348d13` 的脚本与后端。显式设置包搜索路径，可避免共用 Python 环境中的 editable 安装加载另一份代码。输出写入 `$bench_dir`。

```bash
git -C "$bench_dir/repo" switch --quiet --detach c348d13
for target in ascendc pto; do
  adapter=tvm_ffi
  if [ "$target" = pto ]; then adapter=pto; fi
  for workload in ffn attention; do
    ASCEND_RT_VISIBLE_DEVICES=6 OMP_NUM_THREADS=1 PYTHONPATH="$bench_dir/repo/src${PYTHONPATH:+:$PYTHONPATH}" \
      taskset -c 112-115 python "$bench_dir/repo/scripts/benchmark_graph.py" \
      --workload "$workload" --target "$target" --execution-backend "$adapter" --dtype bfloat16 \
      --seed 0 --bench --repeats 5 --output "$bench_dir/$target-$workload.json"
  done
  ASCEND_RT_VISIBLE_DEVICES=6 OMP_NUM_THREADS=1 PYTHONPATH="$bench_dir/repo/src${PYTHONPATH:+:$PYTHONPATH}" \
    taskset -c 112-115 python "$bench_dir/repo/scripts/benchmark_graph.py" \
    --workload attention --native-softmax-control --target "$target" --execution-backend "$adapter" \
    --dtype bfloat16 --seed 0 --bench --repeats 5 --output "$bench_dir/$target-attention-control.json"
done
```

## 单内核 Softmax 的同卡配对结果

两版均使用物理 7 号 Ascend 950PR、驱动 25.9.0 和 CANN 9.3.0。两个独立的常驻进程分别加载 `c348d13` 和 `9386f7e`。两版使用同样的 BF16 输入和种子 0，先在两组输入上与 eager 对照，再交替执行五轮计时。下表是各版的五轮中位数，单位为微秒。

| 后端 | 范围 | 事件耗时（改前 → 改后） | 端到端耗时（改前 → 改后） |
| --- | --- | ---: | ---: |
| AscendC | 独立 Softmax | 87.72 → 38.97 | 91.09 → 53.76 |
| AscendC | 完整注意力 | 145.76 → 161.92 | 122.33 → 105.50 |
| PTO | 独立 Softmax | 94.97 → 35.68 | 104.77 → 45.63 |
| PTO | 完整注意力 | 175.94 → 110.80 | 175.63 → 115.11 |

两种后端的独立 Softmax 均由 7 个内核减至 1 个。完整注意力的 14 个内核减至 8 个，保持一个分区、两次编译的 `bmm`、零原生节点和零回退。计时波动超过预设的 2% 阈值，AscendC 完整注意力的事件耗时中位数还出现上升。各项速度比在报告中均记为 `null`。[五轮原始样本与分区记录](softmax-before-after.json)

复测表中两版代码时，先按“复现基线”建立 `$bench_dir/repo`。比较脚本从 Git 提取 `--before`，并将脚本所在检出的 `src` 当作改后版本。报告中的 `package_source_sha256` 可与归档 JSON 核对。

```bash
git -C "$bench_dir/repo" switch --quiet --detach 9386f7e
ASCEND_RT_VISIBLE_DEVICES=7 OMP_NUM_THREADS=1 PYTHONPATH="$bench_dir/repo/src${PYTHONPATH:+:$PYTHONPATH}" \
  taskset -c 112-115 python "$bench_dir/repo/scripts/benchmark_softmax_revisions.py" \
  --before c348d13 --rounds 5 --output "$bench_dir/softmax-before-after.json"
```

## 精确 GELU 与完整前馈层

在相同的 BF16 输入上比较 `9386f7e` 和引入精确 GELU 的 `459f078`。旧版分两段编译前馈层，分别执行 3 和 4 个 TileLang 内核，中间调用 Torch 的 `F.gelu(approximate="none")`。新版在一个分区内执行 8 个 TileLang 内核，编译目标包括两次矩阵乘和一次 GELU。两个后端都在两组输入上通过 eager 数值校验，均为零回退，新版的原生节点数为零。

两版使用同一张 Ascend 950PR 物理 7 号卡、驱动 25.9.0、CANN 9.3.0、相同的 PyTorch/TileLang 版本和随机种子 0。局部计时直接使用前馈层第一次投影加偏置产生的 BF16 `[128,1024]` 张量。旧版调用 Torch eager，新版调用经 `torch.compile` 编译的单个 GELU 内核。下表为五轮交替测量的中位数，单位为微秒。

| 后端 | 范围 | 事件耗时（改前 → 改后） | 端到端耗时（改前 → 改后） |
| --- | --- | ---: | ---: |
| AscendC | 独立 GELU | 6.92 → 32.18 | 12.51 → 46.63 |
| AscendC | 完整前馈层 | 97.59 → 82.93 | 104.84 → 85.03 |
| PTO | 独立 GELU | 7.22 → 34.41 | 15.35 → 41.18 |
| PTO | 完整前馈层 | 144.67 → 117.41 | 134.17 → 118.15 |

独立 GELU 的新版事件和端到端耗时在两个后端的五轮中均高于 Torch eager。完整前馈层的两项中位数均下降，AscendC 首轮的比较方向相反。所有对比均超过 2% 波动阈值，耗时比保留为 `null`。当时的实验记录提到计时期间存在共享用卡。五轮 JSON 保存了分区、耗时和软件版本，逐卡的设备进程采样见下方十轮复测。[分区记录、原始样本和软件版本](gelu-before-after.json)

```bash
git -C "$bench_dir/repo" switch --quiet --detach 459f078
ASCEND_RT_VISIBLE_DEVICES=7 OMP_NUM_THREADS=1 PYTHONPATH="$bench_dir/repo/src${PYTHONPATH:+:$PYTHONPATH}" \
  taskset -c 112-115 python "$bench_dir/repo/scripts/benchmark_transformer_revisions.py" \
  --workload ffn --before 9386f7e --rounds 5 --output "$bench_dir/gelu-before-after.json"
```

### 前馈层稳定性复测

在 7 号卡和 6 号卡上分别进行 10 轮配对测量，每轮交替新旧版顺序。基线仍为 `9386f7e`，新版源码指纹、软件版本、BF16 输入、随机种子和 CPU 亲和性均与前一次五轮实验相同。每组都通过数值和分区校验。表中耗时为完整前馈层的中位数，单位为微秒。相对极差为十轮中最大值与最小值之差除以中位数。

| 物理卡 | 后端 | 设备事件（旧 → 新） | 端到端（旧 → 新） | 新版端到端更快 | 端到端相对极差（旧 / 新） |
| --- | --- | ---: | ---: | ---: | ---: |
| 7 | AscendC | 96.00 → 79.86 | 103.43 → 86.42 | 10/10 | 88.1% / 5.4% |
| 7 | PTO | 164.03 → 249.14 | 1056.24 → 1250.41 | 3/10 | 311.7% / 183.2% |
| 6 | AscendC | 96.28 → 80.25 | 101.23 → 85.86 | 10/10 | 85.5% / 5.2% |
| 6 | PTO | 125.35 → 109.97 | 135.15 → 114.59 | 10/10 | 80.1% / 8.1% |

AscendC 在两张卡上每轮的端到端耗时均下降，PTO 在两张卡上的中位数变化方向不同。6 号卡上两个后端的中位数均下降约 15%，两版相对极差仍超过预设的 2% 门槛，各组正式加速比均为 `null`。独立 GELU 在两张卡、两条后端的每一轮都慢于 Torch eager。

约每半秒采样一次设备进程列表。7 号卡两个后端的计时阶段均观察到其他进程，PTO 阶段有两个不同的外部进程。6 号卡计时期间仅观察到一个常驻外部进程，它在这些采样点之间的累计 CPU 时间没有增长。首次尝试在 PTO 初始化阶段中止，表中采用完成全套测量的运行，每组十轮样本全部保留。复测计时时沿用上面的命令，将 `--rounds` 改为 `10`，为每张卡分别设置卡号和输出文件名。归档中的 `device_process_sampling` 来自单独的 `npu-smi` 采样，比较脚本本身只生成单卡计时报告。[两张卡的逐轮计时、源码指纹与设备采样记录](gelu-stability-retest.json)

### 物理 0、5、6 号卡的复测

逐卡运行 AscendC 和 PTO，每组交替测量新旧版本 10 轮。基线为 `9386f7e`，新版源码指纹与前次实验相同。每个进程只暴露本次测试的物理卡，设备进程采样也在该卡上观察到了计时进程。CPU 绑定到卡所在的 NUMA 节点，0 号卡使用 48–51，5、6 号卡使用 112–115。

| 物理卡 | 后端 | 完整前馈层端到端中位数，旧 → 新（µs） | 耗时降低 | 新版更快 | 端到端相对极差，旧 / 新 |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | AscendC | 99.20 → 82.73 | 16.6% | 10/10 | 5.0% / 3.4% |
| 0 | PTO | 131.33 → 116.11 | 11.6% | 10/10 | 102.8% / 9.5% |
| 5 | AscendC | 107.92 → 86.87 | 19.5% | 10/10 | 82.2% / 6.4% |
| 5 | PTO | 135.12 → 116.17 | 14.0% | 10/10 | 80.9% / 6.0% |
| 6 | AscendC | 105.81 → 88.21 | 16.6% | 10/10 | 81.2% / 6.5% |
| 6 | PTO | 138.68 → 120.66 | 13.0% | 10/10 | 6.5% / 3.2% |

完整前馈层的端到端和设备事件耗时在各自的 60 轮配对中均下降，独立 GELU 则在每轮都慢于 Torch eager。六组的端到端相对极差均超过 2% 门槛，因此无法给出稳定加速比。物理卡上可见其他进程的情况各异。5 号卡的 AscendC 计时窗口没有采到其他进程，该组新版的端到端相对极差仍为 6.4%。[三卡逐轮计时、分区与设备采样](gelu-stability-cards-0-5-6.json)

## 转置读取与前馈层耗时归因

物理 5 号卡上的配对计时和设备任务跟踪覆盖单次转置加法、融合的转置加法与 ReLU、完整前馈层。报告列出主机签名、输入校验与流登记、输出分配、适配器提交和设备任务时长。[耗时归因与优化优先级](attribution.zh.md) · [逐轮原始数据](graph-attribution.json)
