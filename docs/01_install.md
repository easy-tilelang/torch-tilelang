# 安装与首次运行

[← 项目概览](../README.md) · 第 1 / 4 篇 · [使用与诊断 →](02_usage.md)

本篇按当前的昇腾 NPU 调测环境安装后端，在第一张可见设备上跑通概览里的例子。生成的编译报告会用于下一篇的融合检查。

## 1. 安装后端

安装本包前，请先准备好以下依赖。

- Python 3.10 或更高版本，以及相互匹配的 PyTorch 和 `torch_npu`。
- 可用的昇腾 NPU 和配套 CANN 工具链。默认的 AscendC 目标需要 `bisheng`。
- 启用 `USE_ASCEND=ON` 构建的 TileLang 及其配套的 TVM。已有安装可按[工具链检查](#toolchain)确认。

在包含 `pyproject.toml` 的仓库根目录执行安装命令。`--no-deps` 可避免 pip 替换已配置好的 PyTorch 和 TileLang，`-e` 让源码修改直接生效。

```bash
python -m pip install --no-deps -e .
```

<a id="first-run"></a>

## 2. 运行示例并生成报告

在同一终端运行下面的命令。输入有 7 行，每行共用一个长度为 65 的偏置向量。`fullgraph=True` 要求 PyTorch 完整捕获函数，`dynamic=False` 指定静态形状，`debug=True` 让后端保存编译报告并在满足条件时[对比原生 PyTorch 与编译方案的耗时](02_usage.md#diagnostics)。

```bash
python - <<'PY'
import torch
import torch_npu

def compute(x, bias):
    return torch.relu(x + bias) * bias

torch.manual_seed(0)
x = torch.randn(7, 65, device="npu:0", dtype=torch.float32)
bias = torch.randn(65, device="npu:0", dtype=torch.float32)
compiled = torch.compile(
    compute, backend="tilelang", fullgraph=True, dynamic=False,
    options={"debug": True},
)

with torch.inference_mode():
    actual = compiled(x, bias)
    torch.testing.assert_close(actual, compute(x, bias))
    print(actual.shape)
PY
```

**看到 `torch.Size([7, 65])` 就表示本次输出通过了 PyTorch 数值对照。** 终端会提前打印两个路径，请等数值对照通过后再打开本次的 `index.html`。如果页面显示「等待首次执行」，刷新即可。`graphs.html` 用于搜索多份报告。

输出正确却找不到报告时，请检查当前目录的写入权限。如果出现 `InvalidBackend` 或设备错误，按下方对应步骤排查。

## 按需查阅

<a id="troubleshooting"></a>

<details>
<summary>安装失败或遇到 InvalidBackend</summary>

PyTorch 的图捕获组件 Dynamo 会缓存后端列表。用安装时的解释器新开 Python 进程，检查[两个注册名](../pyproject.toml)。

```bash
python - <<'PY'
import sys
from torch._dynamo.backends.registry import lookup_backend

print(sys.executable)
for name in ("tilelang", "torch_tilelang_ascend"):
    backend = lookup_backend(name)
    print(name, backend.__module__)
    assert backend.__module__ == "torch_tilelang.backend"

import torch_tilelang
print(torch_tilelang.__file__)
PY
```

两个名称都应输出 `torch_tilelang.backend`。按第 1 步安装后，最后一行应指向本仓库的 `src/torch_tilelang/__init__.py`。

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

切换到 [PTO 目标](02_usage.md#options)前，另需确认 `ptoas` 可用，且 TileLang 能加载配套的 PTODSL 模块。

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

从仓库根目录运行。用 pytest 验证[算子与子图](../examples/ascend/operators/)和[整网推理](../examples/ascend/end_to_end/)时，两类示例共用 `--device`、`--dtype` 和 `--seed`。测试依赖需单独安装。部分单元测试和源码生成测试需要启用 Ascend 的 TileLang。检查 pytest 的收集数、通过数和跳过原因。

```bash
python -m pip install 'pytest>=8' ruff

# 无需执行 NPU 内核
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/unit -q -ra
python -m pytest tests/ascend -q -ra -m "not ascend and not pto"
python -m pytest tests/ascend -q -ra -m "pto and not ascend"

# 真机示例，分别验证 AscendC 和 PTO
TILELANG_DEFAULT_TARGET=ascendc python -m pytest -q -ra examples/ascend/operators/test_torch_compile.py -m "not pto" --device npu:0
python -m pytest -q -ra examples/ascend/operators/test_torch_compile.py -m pto --device npu:0 --dtype bfloat16 --seed 0

# 检查两种目标下的实际内核、分区与执行报告
python -m pytest -q -ra tests/ascend/test_backend.py::test_torch_compile_uses_ascend_kernels
```

`python scripts/verify_npu.py --stage regression` 运行 AscendC 回归。改为 `--stage all` 会一并运行示例、[长时间稳定性测试](../scripts/npu_soak.py)和[分块与融合基准](benchmarks.md#schedules)。只跑基准可选 `--stage benchmarks` 或 `--stage pto-benchmarks`，需要 `npu-smi` 确认设备状态。PTO 独立验收使用 `--stage pto`，因为 `--stage all --include-pto` 的总退出码只反映 AscendC 结果。请在普通 Python 模式下运行，避免 `-O` 移除断言。

示例的 `--device` 使用逻辑编号，[验收脚本](../scripts/verify_npu.py)的 `--physical-device` 使用物理卡号。省略卡号时，脚本会在可见范围内选择健康的空闲卡。自定义报告目录 `--output` 应在源码目录外。

</details>

---

**下一篇 · [使用与诊断 →](02_usage.md)**　沿用刚生成的报告，查看哪些算子得到融合，以及怎样判断融合是否有效。
