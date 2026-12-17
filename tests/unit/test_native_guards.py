"""Native dispatch must check indices without compiling the consumer graph."""

import pytest
import torch

from tests.unit.test_runtime import _cpu_backend


@pytest.mark.parametrize("source", ["input", "view", "computed", "eliminated"])
def test_native_dispatch_checks_live_indices_before_side_effects(monkeypatch, source):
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
    with pytest.raises(IndexError, match="dimension 1"):
        run(x, index)
    assert len(calls) == 1
    index[1] = 1
    torch.testing.assert_close(run(x, index), expected)
    assert not compiled and len(calls) == 2


def test_native_checks_do_not_invoke_index_methods(monkeypatch):
    gm = torch.fx.symbolic_trace(lambda x, i: x[:, i, i])
    x = torch.randn(2, 3, 5)
    index = torch.tensor([0, 1])
    expected = gm(x, index)
    run = _cpu_backend(monkeypatch)(gm, (x, index))

    def unexpected(*args):
        pytest.fail("Reading index bounds invoked a user method")

    index.cpu = index.reshape = unexpected
    torch.testing.assert_close(run(x, index), expected)
    index[-1] = 3
    with pytest.raises(IndexError, match="dimension 1"):
        run(x, index)
