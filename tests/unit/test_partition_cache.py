"""Exercise partition plan reuse through the FX importer and CPU execution."""

import weakref

import pytest
import torch

from tests.unit.test_runtime import _cpu_backend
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
        assert part.fusion_decision is None
        torch.testing.assert_close(run(-x), gm(-x))
        assert part.compiled and part.fallback_reason is None and part.kernel_count == 1
        assert part.fusion_decision is decision
    assert preparations == [torch.float32, torch.float64]
    assert (part.compiled_calls, part.fallback_calls) == (3, 2)


def test_full_cache_evicts_only_after_successful_preparation(monkeypatch):
    compiled = []

    def compile_kernel(func, config):
        compiled.append(int(func.buffer_map[func.params[0]].shape[0]))
        return lambda x, rows, cols, out: out.copy_(x[:, rows, cols])

    limit = _CompiledPartition._PLAN_LIMIT
    gm = torch.fx.symbolic_trace(lambda x, rows, cols: x[:, rows, cols])
    rows, cols = torch.tensor([0, 1]), torch.tensor([1, 2])
    run = _cpu_backend(monkeypatch, compiler=compile_kernel)(gm, (torch.randn(1, 3, 4), rows, cols))
    part, = run.graph_report.partitions
    refs = []

    def check(size):
        value = torch.randn(size, 3, 4)
        refs.append(weakref.ref(value))
        torch.testing.assert_close(run(value, rows, cols), gm(value, rows, cols))

    initial = range(1, limit + 1)
    for size in initial:
        check(size)
    latest = part.fusion_decision
    # The first call for a new shape fails validation before it can evict anything.
    with pytest.raises(IndexError, match="dimension 1"):
        run(torch.randn(limit + 1, 3, 4), rows + 2, cols)
    assert part.fusion_decision is latest and part.compiled_calls == limit
    # Refresh the oldest plan, then retry successfully. Only the second plan is evicted.
    for size in (1, limit + 1, 1, 2):
        check(size)
    assert compiled == [*initial, limit + 1, limit + 1, 2]
    assert all(ref() is None for ref in refs)
