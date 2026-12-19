"""Source-only tests need Ascend codegen; runtime tests have additional markers."""

from collections import OrderedDict

import pytest
import torch
import tilelang.testing

if not tilelang.testing.ascend_backend_compiled():
    collect_ignore_glob = ["test_*.py"]


@pytest.fixture
def kernel_count_timer(monkeypatch, tmp_path):
    """Prefer fewer launches and record the plans compared by each measurement."""
    # Import both consumers before patching so teardown restores every binding.
    from torch_tilelang import autotune
    from torch_tilelang.compat import profiler

    calls = []

    def measure(runners, inputs, device, repeats, *, accept_short=None):
        counts = tuple(runner.kernel_count for runner in runners)
        calls.append(counts)
        return tuple((float(count),) * repeats for count in counts)

    monkeypatch.setattr(profiler, "measure_kernel_plans", measure)
    monkeypatch.setattr(autotune, "measure_kernel_plans", measure)
    monkeypatch.setattr(autotune, "_cache", OrderedDict())
    monkeypatch.setenv("TORCH_TILELANG_AUTOTUNE_CACHE", str(tmp_path / "autotune.sqlite3"))
    return calls


@pytest.fixture
def matmul_settings():
    settings = torch.npu.matmul
    if getattr(settings, "cube_math_type", None) is not None:
        pytest.skip("An explicit Cube mode overrides allow_hf32")
    initial = settings.allow_hf32
    try:
        yield settings
    finally:
        settings.allow_hf32 = initial
