"""Source-only tests need Ascend codegen; runtime tests have additional markers."""

import pytest
import torch
import tilelang.testing

if not tilelang.testing.ascend_backend_compiled():
    collect_ignore_glob = ["test_*.py"]


@pytest.fixture
def kernel_count_timer(monkeypatch, tmp_path):
    """Prefer fewer launches and record the plans compared by each measurement."""
    from torch_tilelang.compat import profiler

    calls = []

    capture = profiler.capture_kernel_plans

    def measure(runners, inputs, device, repeats, **kwargs):
        # Stub plan selection for both debug modes, leaving replay and native comparison intact.
        if kwargs or len(runners) < 2:
            return capture(runners, inputs, device, repeats, **kwargs)
        counts = tuple(runner.kernel_count for runner in runners)
        calls.append(counts)
        return profiler.KernelCapture((), tuple((float(count),) * repeats for count in counts))

    monkeypatch.setattr(profiler, "capture_kernel_plans", measure)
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
