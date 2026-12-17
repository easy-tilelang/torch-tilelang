"""Exercise plan reuse through real import, layout and runtime checks."""

import weakref

import torch

from tests.unit.test_runtime import _cpu_backend, _cpu_kernel_compiler
from torch_tilelang.backend import _CompiledPartition


def test_partition_reuses_compiled_and_fallback_plans(monkeypatch):
    gm = torch.fx.symbolic_trace(lambda x: x.relu())
    x = torch.arange(-4., 4.)
    run = _cpu_backend(monkeypatch)(gm, (x,))
    part, = run.graph_report.partitions
    preparations = []
    prepare = _CompiledPartition._prepare

    def observe(self, args):
        preparations.append(args[0].dtype)
        return prepare(self, args)

    monkeypatch.setattr(_CompiledPartition, "_prepare", observe)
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

    limit = _CompiledPartition._PLAN_LIMIT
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
