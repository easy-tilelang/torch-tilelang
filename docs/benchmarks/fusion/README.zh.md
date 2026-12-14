# AscendC 融合候选及设备耗时

在 Ascend 950PR 上，原始 FP16 DLRM 的 4 次查表归约可以合为一次启动。整网 Kernel 总耗时从 142.118 μs 降到 80.943 μs，但同步端到端耗时从 142.207 μs 增至 299.868 μs。部署前需要独立评估调用路径。

## 使用与边界

```python
model.eval()
with torch.inference_mode():
    run = torch.compile(
        model, backend="tilelang", dynamic=False, fullgraph=True,
        options=dict(partition_policy="fusion", fusion="profile",
                     benchmark_backend="msprof", max_regression=0.10),
    )
    y = run(*inputs)
```

- 默认配置保持不变。实验将 `max_regression` 从默认的 0.02 调为 0.10。该值限制子图墙钟中位耗时回退。设备或墙钟的轮间波动率超过此值时，候选最慢一轮的设备耗时也须比基线最快一轮至少降低 5%。否则按设备耗时中位数判断 5% 的降幅。使用默认 event 计时可能因为流上空闲和同步而拒绝同一候选。
- `ordered` 和 `fusion` 在 AscendC 的 profile 模式下启用下列候选，沿用已有受支持区域的 Relax 路径。`fusion` 额外将单个 FX 节点留给 Torch。关闭融合时不构造这些候选。PTO 保留原有路径。
- 匹配器仅提出相邻的纯计算区域。分区器在原位置提取互不重叠的区域，不跨未知调用移动运算。候选构建完成后，首次调用检查结果并与原生子图配对计时。运行错误向上传播。`fusion` 对已测量并拒绝的新候选直接继续执行原生子图，直到 Dynamo 重新捕获。已采用的候选继续按输入签名检查布局。
- 通过后端回调返回的 `graph_report` 查看 `native_nodes`、各分区的 `targets`、`kernel_count`、实际调用数、回退原因及 `fusion_decision`。存在候选不代表采用。共享设备的噪声可能改变选择。

| 候选 | 支持范围与语义 |
| --- | --- |
| 索引分段求和 | 相邻且互不依赖的 functional embedding_bag，含 Dynamo 展开的模块调用。二维 FP16/FP32 表，一维同类型 int32 或 int64 索引及 offsets，sum 模式。支持共享输入、不同表宽、不等长与空分段。排除 padding、重归一化、按样本加权和末尾哨兵。 |
| 矩阵乘与尾部计算 | 二维 FP16/BF16 functional linear 紧随单消费者非原位 ReLU。直接按 [N,K] 读取权重，FP32 累加及偏置加法后转换为输出精度。 |
| 按坐标采样的批量矩阵乘 | FP16 的 bmm 输出只有一个读取者，索引形式为全批次及两个等长的一维 int64 坐标。两个规约轴物理连续，坐标数小于结果平面大小。支持负坐标和重复坐标。 |

分段与采样共用一个独立计算域调度器和带校验的执行器。内核屏蔽非法地址，每次调用均回读状态，非法输入不会因首次校验成功被放行。回读会引入主机同步，限制异步执行。当前不支持将该路径捕获进设备图。一般浮点图的 dtype 约束未放宽。

## 设备归因

基线为 09060ce 上的本地开发改动。环境为 PyTorch 2.12.0、torch_npu 2.12.0.post2、TileLang 0.1.16+git02194495，物理 5 号卡。输入为未拆解 Linear 的 DLRM，batch 4096、四张表、维度 16、每袋 5 个索引。下表来自同一次运行。每条路径预热 20 次，交替计时 9 轮，每轮 100 次。另采集 5 次完整前向，检查 Kernel 序列一致后，取每次前向耗时的中位数。所有时间单位为 μs。

| 路径 | Kernel 数 | Kernel 总耗时 | 采集期间首尾跨度 | NPU Event | 同步墙钟 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eager | 20 | 142.118 | 215.536 | 141.185 | 142.207 |
| Fusion Off | 20 | 142.883 | 222.227 | 146.506 | 147.350 |
| Fusion Profile | 17 | 80.943 | 462.400 | 298.900 | 299.868 |

Off 在此图上全部走原生算子。Profile 选中 1 个分区，原生分段归约子图 87.94 μs，候选 26.35 μs。其余 5 个矩阵乘尾部候选和 1 个坐标采样候选均未取得稳定加速，保留原生执行。采样候选约 20.66 μs，原生约 9.23 μs。三条路径相对原网络的最大绝对误差均为零。Profile 首次调用约 32.44 秒，含编译和选择，受本地编译缓存影响。

Kernel 总耗时不覆盖主机提交间隙、校验同步及数据回读。首尾跨度受 profiler 影响。端到端对照应使用独立计时的墙钟数据。后续优先分析主机同步和分区调用成本，避免仅凭子图表现推断整网延迟。

### 分离横向融合收益

在框架仓库中运行以下命令。先确认目标卡空闲，使用当前分配的逻辑设备。

```bash
python scripts/benchmark_indexed_launches.py --batch 4096 --width 16 --length 5 --rows 1000 1200 800 2000
```

同一索引归约实现、相同数据和向量宽度，预分配输出和状态缓冲区，测量前检查输出及错误状态。三轮交替 msprof 采样，分别启动为 32.59、32.66、32.55 μs，合并启动为 26.49、26.50、26.50 μs。中位数比值 **1.23×**。整网 1.76× 的 Kernel 总耗时比值还包含归约实现变化。没有采集 HBM 字节计数器。

外部 DLRM 用例可在独立脚本所在目录运行。每次使用新的目录以避免混合不同轮次的数据。

```bash
python run_inference.py --device npu:0 --benchmark --dtype fp16 --batch-size 4096 \
  --partition-policy fusion --selection-timer msprof --max-regression 0.10 \
  --repeat 9 --verbose --trace-dir "$(mktemp -d)"
```
