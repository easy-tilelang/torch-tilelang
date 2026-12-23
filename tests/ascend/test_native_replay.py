"""User tensor methods must execute once even when Torch calls them indirectly."""

import pytest
import torch
import torch.nn.functional as F
from torch.utils._pytree import tree_map_only

import tilelang.testing
from tests.ascend._helpers import _capture_backend
from torch_tilelang import GraphConfig, make_backend


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("fn", [
    lambda x: F.softmax(x, dim=-1),
    torch.nn.Sequential(torch.nn.Softmax(dim=-1)),
], ids=["function", "module"])
def test_indirect_method_override_is_never_profiled(fn):
    x = torch.randn(1, 2, 128, device="npu")
    expected = fn(x)
    run = make_backend(GraphConfig(compare_native=True))(torch.fx.symbolic_trace(fn), (x,))
    part, = run.graph_report.partitions
    calls = []

    def activate(*args, **kwargs):
        calls.append(1)
        return torch.Tensor.softmax(x, *args, **kwargs)

    x.softmax = activate
    torch.testing.assert_close(run(x), expected, check_stride=True)
    assert len(calls) == part.fallback_calls == 1 and part.backend_decision is None

    del x.softmax
    torch.testing.assert_close(run(x), expected, check_stride=True)
    assert part.backend_decision is not None and part.fallback_reason is None

    x.softmax = activate
    torch.testing.assert_close(run(x), expected, check_stride=True)
    assert len(calls) == part.fallback_calls == 2 and part.backend_decision is None


@tilelang.testing.requires_ascend
def test_native_gather_runs_custom_activation_once_per_call():
    x = torch.arange(24, dtype=torch.float32, device="npu").reshape(2, 3, 4)
    index = torch.tensor([0, 1], device=x.device)
    gm = torch.fx.symbolic_trace(lambda x, i: x.relu()[:, i, i])
    run = make_backend()(gm, (x, index))
    initial = x.clone()

    def activate():
        result = x.square()
        x.add_(1)
        return result

    x.relu = activate
    for step in range(2):
        if step:
            index.fill_(-1)
        torch.testing.assert_close(run(x, index), (initial + step).square()[:, index, index])
        torch.testing.assert_close(x, initial + step + 1)
    part, = run.graph_report.partitions
    assert part.fallback_calls == 2


@tilelang.testing.requires_ascend
def test_restored_plan_respects_host_index_and_eliminated_view_dispatch():
    calls = []

    class CustomIndex(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            if func is torch.Tensor.__getitem__:
                calls.append("index")
                data, (sl, i, j) = args
                return data[sl, i.as_subclass(torch.Tensor) - 1, j]
            return super().__torch_function__(func, types, args, kwargs or {})

    class WrappedIndex(torch.Tensor):
        def __new__(cls, value):
            result = torch.Tensor._make_wrapper_subclass(cls, value.shape, dtype=value.dtype, device=value.device)
            result.inner = value
            return result

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            args, kwargs = tree_map_only(cls, lambda index: index.inner, (args, kwargs or {}))
            return func(*args, **kwargs)

    def reshape(*shape):
        calls.append("reshape")
        return torch.Tensor.reshape(x, *shape).half()

    gm = torch.fx.symbolic_trace(lambda x, y, i, j: y[:, i, j].to(x.reshape(-1)))
    x = torch.randn(2, 3, device="npu")
    y = torch.arange(24., device="npu").reshape(2, 3, 4)
    i, j = torch.tensor([0, 2]), torch.tensor([0, 1, 2])
    run = make_backend()(gm, (x, y, i, i))
    part, = run.graph_report.partitions
    torch.testing.assert_close(run(x, y, i, i), gm(x, y, i, i))
    first = part.fusion_decision
    torch.testing.assert_close(run(x, y, j, j), gm(x, y, j, j))
    reversed_rows = i.flip(0)
    expected = y[:, reversed_rows, i]
    torch.testing.assert_close(run(x, y, (reversed_rows + 1).as_subclass(CustomIndex), i), expected)
    torch.testing.assert_close(run(x, y, WrappedIndex(reversed_rows), i), expected)

    class OrdinaryIndex(torch.Tensor):
        pass

    torch.testing.assert_close(run(x, y, reversed_rows.as_subclass(OrdinaryIndex), i), expected)
    x.reshape = reshape
    torch.testing.assert_close(run(x, y, i, i), y[:, i, i].half())
    assert calls == ["index", "reshape"] and part.fallback_calls == 4
    del x.reshape
    torch.testing.assert_close(run(x, y, i, i), gm(x, y, i, i))
    assert part.compiled and part.fusion_decision is first


@tilelang.testing.requires_ascend
def test_zero_kernel_cast_observes_custom_dispatch_and_restores_plan():
    gm = torch.fx.symbolic_trace(lambda x, t, i: x.to(tensor=t[:, i, i]))
    x = torch.arange(4., device="npu")
    t = torch.randn(2, 3, 4, device="npu")
    i = torch.tensor([0, 1], device="npu")
    run = make_backend()(gm, (x, t, i))
    assert run(x, t, i) is x
    part, = run.graph_report.partitions
    assert part.compiled and part.kernel_count == 0
    calls = []

    class CastToHalf(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func is torch.Tensor.to:
                calls.append(1)
                return args[0].half()
            return func(*args, **(kwargs or {}))

    with CastToHalf():
        actual = run(x, t, i)
    torch.testing.assert_close(actual, x.half())
    assert calls == [1] and part.fallback_calls == 1
    i.fill_(-1)
    assert run(x, t, i) is x
    assert part.compiled_calls == 2 and part.kernel_count == 0


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("dynamo", [False, True], ids=["fx", "dynamo"])
@pytest.mark.parametrize("bag", [False, True], ids=["paired", "embedding_bag"])
@torch.inference_mode()
def test_native_indexing_uses_custom_table_view(dynamo, bag):
    def read(table, rows, aux):
        if bag:
            return F.embedding_bag(rows, table.view(-1, 4), aux, mode="sum")
        return table.reshape(2, -1, 4)[:, rows, aux]

    table = torch.arange(12 if bag else 24, dtype=torch.float32, device="npu")
    rows = torch.tensor([0, 2], device="npu")
    args = (table, rows, torch.tensor([0, 1], device="npu"))
    backend, reports = _capture_backend(GraphConfig())
    if dynamo:
        torch._dynamo.reset()
        run = torch.compile(read, backend=backend, fullgraph=True, dynamic=False)
    else:
        run = backend(torch.fx.symbolic_trace(read), args)
    initial = read(*args)
    torch.testing.assert_close(run(*args), initial)
    part, = reports[0].partitions
    assert part.compiled_calls == 1
    first = part.fusion_decision

    method = "view" if bag else "reshape"
    original = getattr(table, method)
    calls = []

    def resize(*shape):
        calls.append(height)
        value = original(*shape)
        if height == 2:
            return value[..., :2, :]
        return torch.cat((torch.full_like(value[..., :1, :], 99), value), dim=-2)

    setattr(table, method, resize)
    rows[1] = 1
    for height in (4, 2):
        expected = read(*args)
        calls.clear()
        torch.testing.assert_close(run(*args), expected)
        assert calls == [height]
    assert part.fallback_calls == 2

    delattr(table, method)
    rows[1] = 2
    torch.testing.assert_close(run(*args), initial)
    assert len(reports) == 1 and part.compiled_calls == 2 and part.fusion_decision is first
