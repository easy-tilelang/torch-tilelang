# torch-tilelang 安装手册

> 文档性质：安装与部署说明（开发者版）
> 适用对象：需要在 Ascend NPU 环境使用 `torch.compile(backend="tilelang")` 的开发者
> 支持 AscendC（默认）和 PTO 两种编译目标

本文说明如何在本仓库中安装 `torch-tilelang`、验证 Dynamo 后端注册，以及排查常见安装问题。

---

## 1. 前置条件

| 依赖 | 要求 | 说明 |
| --- | --- | --- |
| Python | ≥ 3.10 | 见 `pyproject.toml` 的 `requires-python` |
| setuptools | ≥ 77 | 源码构建时需要，由 pip 的构建隔离环境或当前构建环境提供 |
| torch | 与 `torch_npu` 匹配 | 本包只声明依赖，不锁定已验证版本范围 |
| torch_npu | 与 torch 匹配 | NPU 执行必需 |
| TileLang | 开启 `USE_ASCEND=ON` 的构建 | 使用该构建自带的 TVM/Relax、`tirx` 和相应目标的 codegen |
| CANN | 与设备/驱动匹配 | AscendC 需要 `bisheng`；PTO 另需 `PTODSL`、`ptoas` |

注意：

- 本包是 **纯 Python 包**，不包含 kernel 编译器；真正的编译、缓存与启动由已安装的 Ascend 版 TileLang 提供。
- `pyproject.toml` 声明 `dependencies = ["torch", "tilelang"]`，安装时应使用 `--no-deps`，避免 pip 从 PyPI 拉取并覆盖本地带 Ascend 支持的 TileLang。
- 本仓 `8a8a84b` 的 AscendC 和 PTO 示例已在 Ascend 950PR 上验证。该环境使用 Python 3.12、Torch `2.12.0+cpu`、NPU 插件 `torch-npu 2.12.0.post2`，实际导入的 TileLang 版本为 `0.1.16+git4b03a249`。核验其他环境时也应检查下节的模块路径和 codegen。

---

## 2. 环境自检

在安装前先确认解释器与依赖：

```bash
python -V
python -m pip -V
python -m pip show torch torch-npu tilelang
```

确认 TileLang 具备 Ascend 能力：

```bash
python - <<'PY'
import tilelang
from tilelang import tvm
print("tilelang:", tilelang.__version__, tilelang.__file__)
print("Target kinds:", tvm.target.Target.list_kinds())
print("TargetIsAscend:", tvm.get_global_func("tl.TargetIsAscend", allow_missing=True) is not None)
for module in ("ascend", "pto"):
    for suffix in ("", "_without_compile"):
        name = f"target.build.tilelang_{module}{suffix}"
        print(name, tvm.get_global_func(name, allow_missing=True) is not None)
PY
```

确认工具链：

```bash
which bisheng

# 使用 PTO 目标时额外检查工具链和 TileLang 的 Python 依赖
which ptoas
python -c "import ptodsl; print(ptodsl.__file__)"
python -c "import tilelang.contrib.ptodsl"
```

输出应包含 target kind `ascend`，且 `TargetIsAscend` 和[当前编译路径所需的代码生成函数](ascend-walkthrough.zh.md#compile-targets) 均为 `True`。其他路径的函数可以缺失。如果检查失败，先根据打印的 `tilelang.__file__` 确认加载位置，再安装或重建带 Ascend 支持的 TileLang。[目标解析](../src/torch_tilelang/compat/tilelang.py)

---

## 3. 安装方式

### 3.1 推荐：editable 安装

```bash
cd /path/to/torch-tilelang
python -m pip install --no-deps -e .
```

说明：

- `-e`（editable）：源码修改后无需重装即可生效；但 **entry point 变更（如后端名）仍需重装并新开进程**。
- `--no-deps`：跳过 `torch`、`tilelang` 依赖解析，确保使用当前环境中已验证的 Ascend 版 TileLang。
- 若在离线环境或构建隔离下载失败，可追加 `--no-build-isolation`（要求当前环境 `setuptools ≥ 77`）。

### 3.2 非 editable 安装

```bash
python -m pip install --no-deps .
```

### 3.3 构建并安装 wheel

```bash
wheel_dir=$(mktemp -d)
python -m pip wheel . --no-deps -w "$wheel_dir"
```

在同一 shell 切换到已准备好上述 Torch、TileLang 依赖的独立验证环境，安装这个 wheel，并在源码目录外检查包路径和两个入口：

```bash
python -m pip install --no-deps "$wheel_dir"/torch_tilelang-*.whl
(
  cd "$wheel_dir" || exit 1
  python - <<'PY'
from pathlib import Path
import sys
import torch
from torch._dynamo.backends.registry import lookup_backend

for name in ("tilelang", "torch_tilelang_ascend"):
    assert lookup_backend(name).__module__ == "torch_tilelang.backend"

import torch_tilelang
package = Path(torch_tilelang.__file__).resolve()
print("wheel package:", package)
assert package.is_relative_to(Path(sys.prefix).resolve())

def model(x):
    return torch.relu(x + 1)

x = torch.arange(-4., 4.)
compiled = torch.compile(model, backend="tilelang", fullgraph=True)
torch.testing.assert_close(compiled(x), model(x))
PY
)
```

CPU 调用验证 Dynamo 注册及 eager 回退。NPU 内核验证见第 4.3 节。仓库的 `scripts/check_installed.py` 另外断言 `tilelang.graph` 和 `tilelang.ascend.graph` 均无法被 Python 发现。依赖目录残留同名命名空间时，脚本会在该断言处中止，此时仍可用上面的步骤核验安装。使用 editable 安装时请运行第 4.1 节。[wheel 检查脚本](../scripts/check_installed.py)

### 3.4 开发/测试依赖（可选）

```bash
python -m pip install 'pytest>=8' ruff
```

注意：`pip install --no-deps -e ".[test]"` 中的 extras 同样会被 `--no-deps` 跳过，建议单独安装。

---

## 4. 安装验证

### 4.1 检查发行版与 entry point

安装后必须 **新开一个 Python 进程**（Dynamo 会缓存后端表）：

```bash
python - <<'PY'
from importlib.metadata import distribution
from pathlib import Path
from torch._dynamo.backends.registry import lookup_backend

dist = distribution("torch-tilelang")
print("dist:", dist.version)
for ep in dist.entry_points:
    if ep.group == "torch_dynamo_backends":
        print(ep.name, ep.value, lookup_backend(ep.name).__module__)
import torch_tilelang
print("loaded package:", Path(torch_tilelang.__file__).resolve())
PY
```

预期：

- `entry points` 中包含 `tilelang` 与 `torch_tilelang_ascend`，值均为 `torch_tilelang.backend:tilelang_backend`；
- 最后一列均为 `torch_tilelang.backend`。使用 editable 安装时，`loaded package` 应指向要验证的 checkout 下的 `src/torch_tilelang/__init__.py`。多份 checkout 共用一个环境时，发行版版本号可能相同。

### 4.2 CPU 单元测试与源码生成

从仓库根目录运行。部分单元测试会构造 Ascend 后端上下文，`tests/ascend` 也会先检查 TileLang 的 Ascend 构建能力。可在有该构建的主机上验证转换和源码生成。检查 pytest 的通过、跳过和实际收集数量。

```bash
# 单元测试：FX 转换、Relax 合法化、Torch 张量执行
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/unit -q -ra

# Ascend 源码生成（不执行设备 kernel）
python -m pytest tests/ascend -q -ra -m "not ascend and not pto"

# PTO 源码生成（可选）
python -m pytest tests/ascend -q -ra -m "pto and not ascend"
```

### 4.3 NPU 端到端验证

```bash
# 在可见设备中的第一张卡验证默认 AscendC
TILELANG_DEFAULT_TARGET=ascendc python -m pytest -q -ra examples/ascend/test_torch_compile.py -m "not pto" --device npu:0

# 验证显式 PTO，并指定 dtype 和随机种子
python -m pytest -q -ra examples/ascend/test_torch_compile.py -m pto --device npu:0 --dtype bfloat16 --seed 0

# 分别验证 AscendC 和 PTO 目标下的编译分区、内核数和执行报告
python -m pytest -q -ra tests/ascend/test_backend.py::test_torch_compile_uses_ascend_kernels
```

示例的 `--device` 接受可见设备的**逻辑编号**。验收脚本的 `--physical-device` 接受分配范围内的**物理卡号**，然后将该卡映射成子进程的 `npu:0`。省略卡号时，脚本在可见范围内选择健康的空闲卡。默认报告目录为 checkout 旁的 `torch-tilelang-artifacts/`，自定义 `--output` 须位于源码目录外。

运行 `python scripts/verify_npu.py --stage regression` 执行 AscendC 回归。选择 `--stage pto` 可独立执行 PTO 的源码生成、运行时、缓存、soak 和基准检查。`--stage all --include-pto` 分别写入两套结果，总退出码按 AscendC 计算。需要以 PTO 结果作门禁时，使用独立的 `--stage pto`。验收前用第 4.1 节确认被测包路径，并使用普通 Python 模式运行脚本，`-O` 会移除其中的验收断言。[验收脚本](../scripts/verify_npu.py)

---

## 5. 后端选择

选择编译目标只需指定 `target`。TileLang 根据该目标自动选择执行适配器。

| 目标 | 配置 |
| --- | --- |
| AscendC（默认） | 保持 `TILELANG_DEFAULT_TARGET` 未设置，或显式传 `options={"target": "ascendc"}` |
| PTO | `options={"target": "pto"}` 或 `TILELANG_DEFAULT_TARGET=pto` |

显式 `target` 优先于 `TILELANG_DEFAULT_TARGET`，默认目标为 `{"kind": "ascend", "mcpu": "dav-3510"}`。图后端在编译前检查目标和相应的代码生成能力。要查看 TileLang 实际选择的执行适配器，可读取[分区报告](ascend-walkthrough.zh.md#partition-report)。

```python
import torch

x = torch.tensor([-1., 2.], device="npu:0")
compiled = torch.compile(torch.relu, backend="tilelang", fullgraph=True,
                         options={"target": "pto", "strict": True})
torch.testing.assert_close(compiled(x), torch.relu(x))
```

---

## 6. 常见问题

### 6.1 `InvalidBackend: Invalid backend: 'tilelang'`

**现象**：

```text
torch._dynamo.exc.InvalidBackend: Invalid backend: 'tilelang'
```

**根因**：`torch-tilelang` 未安装到当前解释器，`torch_dynamo_backends` entry point 缺失，`lookup_backend("tilelang")` 无法解析。

**为什么在仓库根目录运行也不行**：

- 包采用 **src 布局**（`src/torch_tilelang/`），仓库根不在可导入 `torch_tilelang` 的 `sys.path` 位置；
- Dynamo 通过 **已安装发行版的 entry point 元数据** 发现后端，而不是扫描当前目录；
- 因此“源码就在当前目录”不等于“后端已注册”。

**诊断命令**：

```bash
python - <<'PY'
import importlib.util, importlib.metadata as md
print("find_spec:", importlib.util.find_spec("torch_tilelang"))
print("entry points:", list(md.entry_points(group="torch_dynamo_backends")))
PY
python -m pip show torch-tilelang
```

若 `find_spec` 为 `None`、entry point 为空、`pip show` 未找到，即可确认是未安装。

**解决**：

```bash
cd /path/to/torch-tilelang
python -m pip install --no-deps -e .
# 新开进程后重试
```

### 6.2 安装后仍报 `InvalidBackend`

按顺序排查：

1. **解释器不一致**：确认 `python -m pip` 与 `python -m pytest` 使用的是同一个 Python（可用 `which python`、`sys.executable` 核对）；
2. **进程未刷新**：Dynamo 会缓存后端表，必须新开进程；
3. **editable 切换/升级后未重装**：切换 checkout 或修改 `pyproject.toml` 的 entry point 后需重新安装；
4. **构建隔离失败**：离线环境追加 `--no-build-isolation`。

### 6.3 依赖被 PyPI 覆盖

如果安装时未加 `--no-deps`，pip 可能安装 PyPI 上的 `tilelang`，覆盖本地 Ascend 构建，导致后续报“Ascend 不可用”或 codegen 缺失。重新安装本地 TileLang，并始终使用：

```bash
python -m pip install --no-deps -e .
```

### 6.4 `Ascend graph compilation is unavailable ...`

说明当前 TileLang 构建未开启 Ascend（`USE_ASCEND=OFF` 或缺少 `tl.TargetIsAscend`）。需重新构建并安装带 Ascend 支持的 TileLang。

### 6.5 `... requires native codegen ...`

错误信息会指出当前编译目标和路径需要的注册函数。用[环境自检](#2-环境自检)核对该函数和 TileLang 加载路径。若函数缺失，请安装支持该目标并开启 `USE_ASCEND=ON` 的 TileLang 构建。只生成源码时，框架检查带 `_without_compile` 后缀的入口。执行内核时，入口取决于 TileLang 声明的[设备编译能力](ascend-walkthrough.zh.md#compile-targets)。

### 6.6 PTO 相关失败

使用 `target="pto"` 时，先按[环境自检](#2-环境自检)确认 PTO 代码生成函数已注册，`ptoas` 和匹配的 Bisheng 编译器可用。

即使 `import ptodsl` 成功，TileLang 依赖的子模块仍可能缺失。若 `import tilelang.contrib.ptodsl` 报错，例如找不到 `ptodsl._allreduce`，请核对当前解释器加载的 `ptodsl.__file__` 和 `tilelang.__file__`，确认 CANN 环境和 PTODSL 版本与该 TileLang 构建匹配。

缓存复用相关问题见[跨进程测试](../tests/ascend/test_pto_cache.py)。

### 6.7 融合计时的已知问题

- **NPU 冷缓存计时。** 较早的 Ascend 950PR 环境（x86 驱动 25.7.rc1、CANN 9.3.0）曾在 `fusion="profile"` 的 event 计时阶段返回 `aclrtDeviceL2CacheFlush failed: 207000`。实际处理取决于所安装的 TileLang 如何上报该错误。当它抛出 `ProfileUnavailableError` 时，融合选择器记录 `measurement unavailable` 并使用已编译的未融合版本。普通运行时错误继续抛出。默认 `fusion="off"` 会跳过候选计时。[计时适配](../src/torch_tilelang/compat/profiler.py) · [融合选择](../src/torch_tilelang/fusion.py)
- **可选的 msprof 计时。** 当已安装的 TileLang 缺少 `tilelang.profiler.errors.ProfileUnavailableError` 时，选择 `benchmark_backend="msprof"` 会让融合选择器记录 `measurement unavailable` 并沿用已编译的未融合版本。CPU 测试会跳过依赖该异常类型的用例，另有兼容测试验证这个行为。

用当前环境分别验证两种目标的融合选择和 profiler 异常适配。

```bash
python -m pytest -q tests/ascend/test_backend.py::test_profiled_torch_compile_records_fusion_decision
python -m pytest -q -rs tests/unit/test_compat.py
```

---

## 7. 卸载

```bash
python -m pip uninstall torch-tilelang
```

editable 安装卸载后会移除 entry point；如需保留源码，仅需重新执行安装命令即可恢复。

---

## 附录：关键环境变量

| 变量 | 作用 |
| --- | --- |
| `TILELANG_DEFAULT_TARGET` | 默认编译 target（`ascendc` / `pto` / JSON target）；显式 `options["target"]` 优先 |
| `TILELANG_CACHE_DIR` | TileLang 编译缓存目录 |
| `TILELANG_DISABLE_CACHE` | 是否禁用缓存（`1` 禁用） |
| `ASCEND_RT_VISIBLE_DEVICES` | 可见 NPU 设备列表 |
| `ASCEND_HOME_PATH` | CANN 安装路径 |
| `ASCEND_TOOLKIT_HOME` | CANN 工具链路径 |

---

依赖与入口声明见 [pyproject.toml](../pyproject.toml)，默认配置见 [GraphConfig](../src/torch_tilelang/config.py)。
