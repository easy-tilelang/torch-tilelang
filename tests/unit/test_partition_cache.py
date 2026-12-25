"""Exercise plan reuse through real import, layout and runtime checks."""

import weakref

import pytest
import torch

from tests.unit._helpers import _cpu_backend, _cpu_kernel_compiler
from torch_tilelang import runtime
from torch_tilelang.partition import PartitionReport, CompiledPartition, input_signature
from torch_tilelang.config import GraphConfig


def test_partition_reuses_compiled_and_fallback_plans(monkeypatch):
    gm = torch.fx.symbolic_trace(lambda x: x.relu())
    x = torch.arange(-4., 4.)
    run = _cpu_backend(monkeypatch)(gm, (x,))
    part, = run.graph_report.partitions
    preparations = []
    prepare = CompiledPartition._prepare

    def observe(self, args, *rest):
        preparations.append(args[0].dtype)
        return prepare(self, args, *rest)

    monkeypatch.setattr(CompiledPartition, "_prepare", observe)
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
    assert preparations == [torch.float32, torch.float64]
    assert (part.compiled_calls, part.fallback_calls) == (3, 2)


def test_partition_cache_evicts_least_recent_plan_without_retaining_inputs(monkeypatch):
    compiled = []

    def compile_kernel(func, config):
        compiled.append(int(func.buffer_map[func.params[0]].shape[0]))
        return _cpu_kernel_compiler(func, config)

    limit = CompiledPartition._PLAN_LIMIT
    gm = torch.fx.symbolic_trace(lambda x: x + 1)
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
    part, = run.graph_report.partitions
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


def test_cached_partition_skips_duplicate_layout_validation_but_direct_runner_checks(monkeypatch):
    _cpu_backend(monkeypatch)
    gm = torch.fx.symbolic_trace(lambda x, y: x + y)
    part = CompiledPartition(gm, GraphConfig(), PartitionReport("add"))
    x, y = torch.randn(4, 4), torch.randn(4, 4)
    first = part(x, y)
    saved = first.clone()
    plan = part._reported_plan
    checks = []
    original = runtime.input_layout_reason

    def observe(value, **kwargs):
        checks.append(id(value))
        return original(value, **kwargs)

    monkeypatch.setattr(runtime, "input_layout_reason", observe)
    for inputs in ((y, y), (-x, y), (y, x)):
        torch.testing.assert_close(part(*inputs), gm(*inputs))
        assert part._reported_plan is plan
    assert not checks
    torch.testing.assert_close(first, saved)
    with pytest.raises(ValueError, match="layout"):
        plan.runner(x.t(), y)
    assert checks


def test_guarded_signature_tracks_live_storage_and_tensor_metadata(monkeypatch):
    _cpu_backend(monkeypatch)
    gm = torch.fx.symbolic_trace(lambda x: x.relu())
    part = CompiledPartition(gm, GraphConfig(), PartitionReport("relu"))
    base = torch.arange(-12., 12.)
    x = base[:16].view(4, 4)
    part(x)
    plan = part._reported_plan
    if plan.input_guard is not None:
        assert input_signature((x.clone(),), previous=plan) is plan.signature
    # DLPack rebases the slice to offset zero without aligning the physical pointer.
    unaligned = torch.from_dlpack(base[1:17]).view_as(x)
    assert unaligned.storage_offset() == 0
    for changed in (unaligned, base[4:20].view_as(x), x.t(), x.view(2, 8), x.double(), x._neg_view(), x.clone().requires_grad_()):
        assert input_signature((changed,), previous=plan) == input_signature((changed,)) != plan.signature
    with torch.no_grad():
        assert input_signature((x,), previous=plan) != plan.signature
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert input_signature((x,), previous=plan) != plan.signature
    x.set_(unaligned)
    torch.testing.assert_close(part(x), gm(x))
    assert part._reported_plan is not plan
