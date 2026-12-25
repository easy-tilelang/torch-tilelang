"""Exercise plan reuse through real import, layout and runtime checks."""

import weakref

import pytest
import torch

from tests.unit._helpers import _cpu_backend, _cpu_kernel_compiler
from torch_tilelang import optimizer
from torch_tilelang.guards import fingerprint
from torch_tilelang.regions import Region


def test_partition_restores_compiled_after_fallback(monkeypatch):
    gm = torch.fx.symbolic_trace(lambda x: x.relu())
    x = torch.arange(-4.0, 4.0)
    run = _cpu_backend(monkeypatch)(gm, (x,))
    (part,) = run.graph_report.partitions
    torch.testing.assert_close(run(x), gm(x))
    decision = part.fusion_decision
    assert decision is not None
    for value in (x.double(), -x.double()):
        torch.testing.assert_close(run(value), gm(value))
        assert not part.compiled and part.fallback_reason and part.kernel_count == 0
        assert part.fusion_decision is part.backend_decision is None
        torch.testing.assert_close(run(-x), gm(-x))
        assert part.compiled and part.fallback_reason is None and part.kernel_count == 1
        assert part.fusion_decision is decision
    assert (part.compiled_calls, part.fallback_calls) == (3, 2)


def test_partition_cache_evicts_least_recent_plan_without_retaining_inputs(monkeypatch):
    compiled = []

    def compile_kernel(func, config):
        compiled.append(int(func.buffer_map[func.params[0]].shape[0]))
        return _cpu_kernel_compiler(func, config)

    limit = Region.PLAN_LIMIT
    gm = torch.fx.symbolic_trace(lambda x: x.relu())
    run = _cpu_backend(monkeypatch, compiler=compile_kernel)(gm, (torch.ones(1),))
    initial = list(range(1, limit + 1))
    refs = []
    # Refresh the first plan so the next insertion evicts the second.
    for size in (*initial, 1, limit + 1, 1, 2):
        value = torch.randn(size)
        refs.append(weakref.ref(value))
        torch.testing.assert_close(run(value), gm(value))
    del value
    assert compiled == [*initial, limit + 1, 2]
    assert all(ref() is None for ref in refs)


def test_reshape_dispatch_changes_do_not_displace_plain_plan(monkeypatch):
    gm = torch.fx.symbolic_trace(lambda x: torch.reshape(x, (-1,)).relu())
    x = torch.randn(2, 3)
    run = _cpu_backend(monkeypatch)(gm, (x,))
    (part,) = run.graph_report.partitions
    torch.testing.assert_close(run(x), gm(x))
    decision = part.fusion_decision
    assert decision is not None
    for _ in range(2):
        x.view = lambda *args: x
        torch.testing.assert_close(run(x), gm(x))
        assert "dispatch" in part.fallback_reason
        del x.view
        torch.testing.assert_close(run(x), gm(x))
        assert part.compiled and part.fusion_decision is decision
    assert (part.compiled_calls, part.fallback_calls) == (3, 2)


def test_cached_and_direct_runner_apply_layout_checks(monkeypatch):
    gm = torch.fx.symbolic_trace(lambda x, y: x + y)
    x, y = torch.randn(4, 4), torch.randn(4, 4)
    run = _cpu_backend(monkeypatch)(gm, (x, y))
    prepare = optimizer.prepare
    builds = []

    def count(*args):
        built = prepare(*args)
        builds.append(built.runner)
        return built

    monkeypatch.setattr(optimizer, "prepare", count)
    for inputs in ((y, y), (-x, y), (y, x)):
        torch.testing.assert_close(run(*inputs), gm(*inputs))
    assert len(builds) == 1
    with pytest.raises(ValueError, match="layout"):
        builds[0](x.t(), y)


def test_signature_tracks_input_shape_stride_dtype_and_logical_pointer():
    base = torch.arange(-12.0, 12.0)
    x = base[:16].view(4, 4)
    unaligned = torch.from_dlpack(base[1:17]).view_as(x)
    assert unaligned.storage_offset() == 0
    key = fingerprint((x,), x.device)
    assert key == fingerprint((x.clone(),), x.device)
    for changed in (unaligned, base[4:20].view_as(x), x.t(), x.view(2, 8), x.double()):
        assert fingerprint((changed,), x.device) != key
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert fingerprint((x,), x.device) != key
