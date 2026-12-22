# 安装与首次运行

[← 项目概览](../README.md) · 第 1 / 4 篇 · [使用与调试 →](02_usage.md)

本篇按当前的昇腾 NPU 调测环境安装后端，在第一张可见设备上跑通概览里的例子。生成的调试报告会用于下一篇的融合检查。

## 1. 安装后端

安装本包前，请先准备好以下依赖。

- Python 3.10 或更高版本，以及相互匹配的 PyTorch 和 `torch_npu`。
- 可用的昇腾 NPU 和配套 CANN 工具链。默认的 AscendC 目标需要 `bisheng`。
- 启用 `USE_ASCEND=ON` 构建的 TileLang 及其配套的 TVM。涉及 FP32 平方根、使用 PTO 或运行全量测试前，请核对[工具链要求](#toolchain)。

在包含 `pyproject.toml` 的仓库根目录执行安装命令。`--no-deps` 可避免 pip 替换已配置好的 PyTorch 和 TileLang，`-e` 让源码修改直接生效。

```bash
python -m pip install --no-deps -e .
```

<a id="first-run"></a>

## 2. 运行示例并生成调试报告

在仓库根目录运行[首次编译示例](../examples/ascend/operators/quickstart.py)。所有示例都可以直接用 Python 运行，无需安装 pytest。

```bash
python examples/ascend/operators/quickstart.py
```

示例中的 `compute` 函数计算 `torch.relu(x + bias) * bias`。输入有 7 行，共用一个长度为 65 的偏置向量。

调用 `torch.compile` 时，`backend="tilelang"` 指定编译后端，`fullgraph=True` 要求 PyTorch 完整捕获函数，`dynamic=False` 指定静态形状。启用 `debug=True` 后，后端会保存调试报告并在满足条件时[对比原生 PyTorch 与编译方案的耗时](02_usage.md#debug)。

**看到「数值校验通过」和 `torch.Size([7, 65])` 后，打开终端打印的 `index.html`。** 保留这份报告，下一篇会用它检查融合。`graphs.html` 用于搜索多份报告。

输出正确却找不到报告时，请检查当前目录的写入权限。如果出现 `InvalidBackend` 或设备错误，按下方对应步骤排查。

## 按需查阅

<a id="troubleshooting"></a>

<details>
<summary>安装失败或遇到 InvalidBackend</summary>

PyTorch 的图捕获组件 Dynamo 会缓存后端列表。用安装时的解释器新开 Python 进程，检查[注册的后端名](../pyproject.toml)。

```bash
python - <<'PY'
import sys
from torch._dynamo.backends.registry import lookup_backend

print(sys.executable)
backend = lookup_backend("tilelang")
print("tilelang", backend.__module__)
assert backend.__module__ == "torch_tilelang.backend"

import torch_tilelang
print(torch_tilelang.__file__)
PY
```

应输出 `tilelang torch_tilelang.backend`。按第 1 步安装后，最后一行应指向本仓库的 `src/torch_tilelang/__init__.py`。

- **找不到后端**。用 `python -m pip show torch-tilelang` 检查安装位置。Dynamo 读取安装时生成的入口元数据，仅切换到源码目录无法注册后端。修改入口、切换工作树或更换解释器后，重新安装并再次检查。
- **离线构建失败**。如果当前环境已安装 `setuptools>=77`，可在安装命令后追加 `--no-build-isolation`。

</details>

<a id="toolchain"></a>

<details>
<summary>检查 NPU、TileLang 和编译工具链</summary>

确认已加载 CANN 环境，检查可见设备、实际加载的库和代码生成函数。

```bash
command -v bisheng
python - <<'PY'
import torch, torch_npu, tilelang
from tilelang import tvm

for module in (torch, torch_npu, tilelang):
    print(module.__name__, module.__version__, module.__file__)
print("NPU", torch.npu.is_available())
print("Ascend target", "ascend" in tvm.target.Target.list_kinds())
print("tl.TargetIsAscend", tvm.get_global_func("tl.TargetIsAscend", allow_missing=True) is not None)
for target in ("ascend", "pto"):
    for suffix in ("", "_without_compile"):
        name = f"target.build.tilelang_{target}{suffix}"
        print(name, tvm.get_global_func(name, allow_missing=True) is not None)
PY
```

`NPU`、`Ascend target`、`tl.TargetIsAscend` 和[所选目标需要的代码生成函数](03_compilation.md#compile-targets)应为 `True`。若设备不可见，请检查 `ASCEND_RT_VISIBLE_DEVICES` 和 CANN 环境。若目标或函数缺失，请核对 TileLang 的加载路径及构建选项。

**FP32 平方根**　 AscendC 和 PTO 的 SIMT 内核都需要 [TileLang #5379](https://github.com/tile-ai/tilelang/pull/5379) 或等效修复，且需要关闭 fast math，才能保留正次正规数。缺少修复时，预热后换用极小正数，`sqrt(x)` 可能返回零，`y / sqrt(x)` 可能变成无穷。后端不会根据依赖版本自动回退。这项修复的范围不包括 `rsqrt`。

在 Ascend950DT_9574、CANN 9.3.0、Python 3.12.3、PyTorch 2.10.0+cpu、`torch_npu` 2.10.0 和 TileLang [`ca93283e`](https://github.com/tile-ai/tilelang/commit/ca93283eee1671c65cc47d081bf7720b540c36d0) 源码构建上，两种目标均通过了下方的[平方根与归约数值测试](#verification)。该提交单独使用时仍有下表的矩形 GEMM 问题。

要通过 [PTO 目标](02_usage.md#options)的完整验收，**TileLang 需要包含 [PR #4408](https://github.com/tile-ai/tilelang/pull/4408) 中的两项修复或等效实现**。默认 AscendC 目标不受这两个问题影响。

| 上游问题 | 受影响的计算 | 缺少修复时的表现 |
| --- | --- | --- |
| [#4013](https://github.com/tile-ai/tilelang/issues/4013) | GEMM 将列数大于行数的分块从 L0C 搬到 UB，例如 32 行、64 列 | 生成 PTO 源码时按列数检查源步长，误报 `source stride must be at least n_size` |
| [#4014](https://github.com/tile-ai/tilelang/issues/4014) | 嵌套 `Select` 的条件可在编译期求值，例如部分 FP16、BF16 计算中的 `isnan(0.0)` | PTODSL 编译时，`pto.select` 收到 Python 布尔值，无法作为 IR 的 `i1` 条件使用 |

在上述环境中，将 [#4408 的实现改动](https://github.com/tile-ai/tilelang/compare/3f01780f093cc5f6691d106da287a0eeb8e51ad3...abaa21cb134c4587d50e15985dcdf5ce176902dd) 应用到 `ca93283e` 并重新构建后，矩形 GEMM 源码生成和 PTO 条件表达式真机测试均通过。修复同时涉及 C++ 代码生成器和 Python 模块。请用 `USE_ASCEND=ON` 构建，确认两者来自同一份源码，并按[开发验证命令](#verification)复验。

另需确认 `ptoas` 可用，且 TileLang 能加载配套的 PTODSL 模块。

```bash
command -v ptoas
python -c "import ptodsl, tilelang.contrib.ptodsl; print(ptodsl.__file__)"
```

</details>

<details>
<summary>普通安装、构建 wheel 与卸载</summary>

普通安装可省略第 1 步的 `-e`。要在另一环境部署，先在仓库根目录构建 wheel。

```bash
wheel_dir=$(mktemp -d)
python -m pip wheel . --no-deps -w "$wheel_dir"
```

在同一终端切换到已准备好依赖的目标环境后执行以下命令。

```bash
python -m pip install --no-deps "$wheel_dir"/torch_tilelang-*.whl
```

在源码目录外[检查后端注册](#troubleshooting)，确认包来自目标环境的 `site-packages`，再[运行示例](#first-run)。可用 [check_installed.py](../scripts/check_installed.py) 另测 CPU 回退，该脚本还会检查旧版 `tilelang.graph` 和 `tilelang.ascend.graph` 命名空间是否残留。

卸载命令为 `python -m pip uninstall torch-tilelang`。

</details>

<a id="verification"></a>

<details>
<summary>开发验证命令</summary>

从仓库根目录运行。测试依赖需单独安装。部分单元测试和源码生成测试需要启用 Ascend 的 TileLang。检查 pytest 的收集数、通过数和跳过原因。

示例验收默认用 `npu-smi` 选择健康、空闲的卡。如果环境中没有该工具，且已分配物理卡，可用 `python scripts/verify_npu.py --stage examples --physical-device 0`，将 0 换成实际分配的物理卡号。若已设置 `ASCEND_RT_VISIBLE_DEVICES`，卡号须在其中。示例包含 [Draft 整网测速](02_usage.md#draft)，需要 MSPTI。

```bash
python -m pip install 'pytest>=8' ruff

# 无需执行 NPU 内核
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/unit -q -ra
python -m pytest tests/ascend -q -ra -m "not ascend and not pto"
python -m pytest tests/ascend -q -ra -m "pto and not ascend"

# 用 AscendC 验收全部示例，再用 PTO 运行首次编译示例
python scripts/verify_npu.py --stage examples
TILELANG_DEFAULT_TARGET=pto python examples/ascend/operators/quickstart.py

# 检查两种目标下的实际内核、分区与执行报告
python -m pytest -q -ra tests/ascend/test_backend.py::test_torch_compile_uses_ascend_kernels
```

下列命令在两种目标上检查[数值边界](04_roadmap.md#known-limits)，需要可用的 NPU。

```bash
python -m pytest -q tests/ascend/test_numeric_semantics.py -k 'sqrt_subnormal or sum_zero_sign'
```

直接运行 `python -m pytest tests` 会包含 PTO 用例。可先用以下命令分别验证 [#4408 的两项修复](#toolchain)。第二条命令禁用 TileLang 编译缓存，确保重新编译内核。若真机用例被跳过，仍需在可用的 NPU 上验证第二项修复。

```bash
# 检查矩形 GEMM 源码生成，无需执行 NPU 内核
python -m pytest -q \
  tests/ascend/test_operators.py::test_pto_rectangular_gemm_epilogue_uses_nz_source_stride

# 检查 PTO 条件表达式编译和数值正确性，需要 NPU
TILELANG_DISABLE_CACHE=1 python -m pytest -q -m pto \
  tests/ascend/test_schedule.py::test_injective_schedule_runtime_nan_and_infinity
```

`python scripts/verify_npu.py --stage regression` 运行 AscendC 回归。改为 `--stage all` 会一并运行示例、[长时间稳定性测试](../scripts/npu_soak.py)和[分块与融合基准](benchmarks.md#schedules)。只跑基准可选 `--stage benchmarks` 或 `--stage pto-benchmarks`，需要 `npu-smi` 确认设备状态。完整的 PTO 独立验收使用 `python scripts/verify_npu.py --stage pto`，因为 `--stage all --include-pto` 的总退出码只反映 AscendC 结果。请在普通 Python 模式下运行，避免 `-O` 移除断言。

[验收脚本](../scripts/verify_npu.py)的 `--physical-device` 使用物理卡号。省略卡号时，脚本会在可见范围内选择健康的空闲卡。

验收目录的 `environment.json` 里，`module_paths` 记录实际导入的 Python 模块路径，`uses_checkout` 表示 `torch_tilelang` 是否直接来自本仓的 `src`。验证安装包时请核对它指向预期环境的 `site-packages`。

从仓库根目录运行时，调试报告和验收结果都保存在 Git 忽略的 `torch_tilelang_debug/` 下。单图调试报告放在 `graph-*` 目录，[整网报告](02_usage.md#model-report)放在 `run-*` 目录，每次验收默认新建一个 `npu-*` 目录。终端会打印验收目录的完整路径，可在其中查看汇总报告 `report.json`、环境信息 `environment.json` 和运行日志。需要指定验收目录时，可用 `--output torch_tilelang_debug/my-run`，也可以指定仓库外的目录。

</details>

---

**下一篇 · [使用与调试 →](02_usage.md)**　沿用刚生成的报告，查看哪些算子得到融合，以及怎样判断融合是否有效。
