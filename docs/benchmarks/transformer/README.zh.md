# Transformer 子图在 Ascend 上的分区与耗时

在 AscendC 和 PTO 上，BF16 `[4,128,128]` 末轴 Softmax 已从 7 次 TileLang 内核调用降至 1 次。对应的注意力子图从 14 次降至 8 次，仍在一个分区内执行两次 `bmm`。文末给出了同卡配对测量，以下先列出 `c348d13` 的基线。

2026-12-02 的测量使用 Ascend 950PR、驱动 25.9.0 和 CANN 9.2.2。PyTorch 为 2.12.0，torch-npu 为 2.12.0.post2，本机 TileLang 源码为 `4b03a249`，TVM 源码为 `5fb5cb27e`。数据类型为 BF16，随机种子为 0。两个后端都使用 `torch.compile`、静态形状、有序分区和 `fusion="off"`。[工作负载实现](../../../scripts/transformer_workloads.py)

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

两条路径各五轮的配对方向一致，部分样本的波动超过 2%，整图速度比保留为 `null`。这项对照同时包含 Softmax 实现和分区切换的开销。前馈层的 GELU 仍由 Torch 执行，局部测量只覆盖 GELU 自身的耗时。[AscendC 对照](ascendc-attention-control.json) · [PTO 对照](pto-attention-control.json)

## 复现基线

在 `c348d13` 的仓库根目录执行以下命令，并确认 Python 从该目录加载 `torch_tilelang`。示例使用基线测量的物理 6 号卡，进程内可见设备为 `npu:0`。CPU 亲和性设为 112–115，其他主机可按实际拓扑调整。首次编译、输入构造和正确性验证均在计时前完成。

```bash
export ASCEND_RT_VISIBLE_DEVICES=6 OMP_NUM_THREADS=1
for target in ascendc pto; do
  for workload in ffn attention; do
    taskset -c 112-115 python scripts/benchmark_graph.py \
      --workload "$workload" --target "$target" --dtype bfloat16 \
      --seed 0 --bench --repeats 5 --output "/tmp/$target-$workload.json"
  done
  taskset -c 112-115 python scripts/benchmark_graph.py \
    --workload attention --native-softmax-control --target "$target" \
    --dtype bfloat16 --seed 0 --bench --repeats 5 --output "/tmp/$target-attention-control.json"
done
```

## 单内核 Softmax 的同卡配对结果

两版均使用物理 7 号 Ascend 950PR、驱动 25.9.0 和 CANN 9.3.0。脚本从 Git 提取 `c348d13`，用两个独立的常驻进程分别加载旧版与当前版。两版使用同样的 BF16 输入和种子 0，先在两组输入上与 eager 对照，再交替执行五轮计时。下表是各版的五轮中位数，单位为微秒。

| 后端 | 范围 | 事件耗时（改前 → 改后） | 端到端耗时（改前 → 改后） |
| --- | --- | ---: | ---: |
| AscendC | 独立 Softmax | 87.72 → 38.97 | 91.09 → 53.76 |
| AscendC | 完整注意力 | 145.76 → 161.92 | 122.33 → 105.50 |
| PTO | 独立 Softmax | 94.97 → 35.68 | 104.77 → 45.63 |
| PTO | 完整注意力 | 175.94 → 110.80 | 175.63 → 115.11 |

两种后端的独立 Softmax 均由 7 个内核减至 1 个。完整注意力的 14 个内核减至 8 个，保持一个分区、两次编译的 `bmm`、零原生节点和零回退。计时波动超过预设的 2% 阈值，AscendC 完整注意力的事件耗时中位数还出现上升。各项速度比在报告中均记为 `null`。[五轮原始样本与分区记录](softmax-before-after.json)

在待比较的新版仓库根目录执行以下命令。脚本会校验两版后端的导入位置，并记录源码指纹。

```bash
ASCEND_RT_VISIBLE_DEVICES=7 OMP_NUM_THREADS=1 taskset -c 112-115 \
  python scripts/benchmark_softmax_revisions.py --before c348d13 --rounds 5 \
  --output /tmp/softmax-before-after.json
```
