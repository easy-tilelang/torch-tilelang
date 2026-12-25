"""Native indexing must respect user dispatch, errors and side effect order."""

import pytest
import torch
from torch.nn.functional import embedding_bag
from torch.utils._python_dispatch import TorchDispatchMode

from tests.unit._helpers import _cpu_backend


@pytest.mark.parametrize("source", ["input", "view", "computed", "eliminated"])
def test_native_dispatch_preserves_eager_side_effect_order(monkeypatch, source):
    def fn(data, indices):
        if source == "computed":
            indices = indices + 1
        elif source == "view":
            indices = indices.view(1, -1).reshape(-1)
        result = data.relu()[:, indices, indices]
        return data.square().type_as(result) if source == "eliminated" else result.square()

    x = torch.randn(2, 3, 5)
    index = torch.tensor([0, 1, -1])
    gm = torch.fx.symbolic_trace(fn)
    expected = gm(x, index)
    compiled = []
    calls = []

    def compile_kernel(func, config):
        compiled.append(str(func.attrs["global_symbol"]))
        return lambda *args: pytest.fail("The index consumer graph ran before native dispatch")

    def observe():
        calls.append(1)
        return torch.relu(x)

    run = _cpu_backend(monkeypatch, compiler=compile_kernel)(gm, (x, index))
    x.relu = observe
    torch.testing.assert_close(run(x, index), expected)
    assert not compiled and len(calls) == 1
    index[1] = 2 if source == "computed" else 3
    with pytest.raises(IndexError) as eager:
        fn(x.clone(), index)
    with pytest.raises(IndexError) as native:
        run(x, index)
    assert str(native.value).splitlines()[0] == str(eager.value)
    assert len(calls) == 2
    index[1] = 1
    torch.testing.assert_close(run(x, index), expected)
    assert not compiled and len(calls) == 3


def test_native_indexing_does_not_invoke_index_methods(monkeypatch):
    gm = torch.fx.symbolic_trace(lambda x, i: x[:, i, i])
    x = torch.randn(2, 3, 5)
    index = torch.tensor([0, 1])
    expected = gm(x, index)
    run = _cpu_backend(monkeypatch)(gm, (x, index))

    def unexpected(*args):
        pytest.fail("Native indexing invoked a user method")

    index.cpu = index.reshape = unexpected
    torch.testing.assert_close(run(x, index), expected)
    index[-1] = 3
    with pytest.raises(IndexError, match="index 3 is out of bounds"):
        run(x, index)


def test_native_indexing_observes_reshaped_input(monkeypatch):
    gm = torch.fx.symbolic_trace(lambda x, i, j: x.reshape(2, -1, 4).relu()[:, i, j])
    x = torch.arange(24.0)
    rows, cols = torch.tensor([0, 2]), torch.tensor([-5, 4])
    run = _cpu_backend(monkeypatch)(gm, (x, rows, cols))
    padded = torch.nn.functional.pad(x.reshape(2, 3, 4), (0, 1), value=99)
    x.reshape = lambda *shape: padded
    torch.testing.assert_close(run(x, rows, cols), padded[:, rows, cols])
    (part,) = run.graph_report.partitions
    assert part.fallback_calls == 1


@pytest.mark.parametrize(
    "fn",
    [
        lambda x, table, i: x.reshape(-1).to(tensor=table[:, i, i]),
        lambda x, table, i: table.to(x.reshape(-1))[:, i, i],
        lambda x, table, i: table.softmax(dim=-1, dtype=x.reshape(-1).dtype)[:, i, i],
    ],
    ids=["independent", "cast_target", "dtype_query"],
)
def test_view_executes_once_before_native_indexing(monkeypatch, fn):
    gm = torch.fx.symbolic_trace(fn)
    x, table = torch.randn(2, 2), torch.randn(2, 3, 4)
    index = torch.tensor([0, 1])
    expected = gm(x, table, index)
    run = _cpu_backend(monkeypatch)(gm, (x, table, index))
    calls = []

    def observe(*shape):
        calls.append(1)
        return torch.Tensor.reshape(x, *shape)

    x.reshape = observe
    index[1] = 3
    with pytest.raises(IndexError, match="index 3 is out of bounds"):
        run(x, table, index)
    assert calls == [1]
    index[1] = 1
    torch.testing.assert_close(run(x, table, index), expected)
    assert calls == [1, 1]


@pytest.mark.parametrize("override", ["reshape", "getitem", "instance"])
def test_native_index_dispatch_can_change_the_index_range(monkeypatch, override):
    calls = []

    def zero_based(rows):
        calls.append(1)
        return rows.as_subclass(torch.Tensor) - 1

    class OneBased(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            if override == "reshape" and func is torch.Tensor.reshape:
                return zero_based(args[0]).reshape(*args[1:])
            if override == "getitem" and func is torch.Tensor.__getitem__:
                data, (sl, rows, cols) = args
                return data[sl, zero_based(rows), cols]
            return super().__torch_function__(func, types, args, kwargs or {})

    gm = torch.fx.symbolic_trace(lambda x, i, j: x[:, i.reshape(-1), j])
    x = torch.arange(24.0).reshape(2, 3, 4)
    rows, cols = torch.tensor([0, 2]), torch.tensor([1, 0])
    run = _cpu_backend(monkeypatch)(gm, (x, rows, cols))
    custom = rows + 1
    if override == "instance":
        custom.reshape = lambda *shape: zero_based(custom).reshape(*shape)
    else:
        custom = custom.as_subclass(OneBased)
    torch.testing.assert_close(run(x, custom, cols), gm(x, rows, cols))
    (part,) = run.graph_report.partitions
    assert len(calls) == part.fallback_calls == 1


def test_native_indexing_respects_user_modes_across_errors(monkeypatch):
    calls = []

    class OneBased(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.index.Tensor:
                calls.append("index")
                x, (sl, i, j) = args
                return func(x, [sl, i - 1, j])
            return func(*args, **(kwargs or {}))

    class ShiftColumn(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func is torch.Tensor.__getitem__:
                calls.append("getitem")
                x, (sl, i, j) = args
                return x[sl, i, j - 1]
            return func(*args, **(kwargs or {}))

    gm = torch.fx.symbolic_trace(lambda x, i, j: x[:, i, j])
    x = torch.arange(24.0).reshape(2, 3, 4)
    i, j = torch.tensor([1, 3]), torch.tensor([4, 1])
    expected = gm(x, i - 1, j - 1)
    run = _cpu_backend(monkeypatch)(gm, (x, i, j))
    with ShiftColumn(), OneBased():
        with pytest.raises(IndexError, match="index 3 is out of bounds"):
            run(x, i + 1, j)
        torch.testing.assert_close(run(x, i, j), expected)
    assert calls == ["getitem", "index"] * 2


def test_native_bag_uses_transformed_rows_and_offsets(monkeypatch):
    class OneBased(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func is embedding_bag:
                i, w = args
                return func(i - 1, w, **{**kwargs, "offsets": kwargs["offsets"] - 1})
            return func(*args, **(kwargs or {}))

    gm = torch.fx.symbolic_trace(lambda i, w, o: embedding_bag(i, w, o, mode="sum"))
    i, w, o = torch.tensor([1, 3]), torch.arange(12.0).reshape(3, 4), torch.tensor([1, 2])
    run = _cpu_backend(monkeypatch)(gm, (i, w, o))
    with OneBased():
        torch.testing.assert_close(run(i, w, o), w[[0, 2]])
        torch.testing.assert_close(run(i.flip(0), w, o), w[[2, 0]])
        o.fill_(1)
        torch.testing.assert_close(run(i, w, o), torch.stack((torch.zeros_like(w[0]), w[0] + w[2])))
