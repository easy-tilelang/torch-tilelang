"""Check custom Torch dispatch before importing or reusing a partition."""

import pytest
import torch

from tests.unit._helpers import _cpu_backend


@pytest.mark.parametrize("method", ["view", "reshape"])
def test_eliminated_view_still_controls_output_dtype(monkeypatch, method):
    def cast(x, y):
        target = x.float().view(-1) if method == "view" else x.reshape(-1)
        return y.type_as(target).relu()

    x, y = torch.randn(2, 3), torch.randn(4, dtype=torch.float16)
    gm = torch.fx.symbolic_trace(cast)
    run = _cpu_backend(monkeypatch)(gm, (x, y))
    (part,) = run.graph_report.partitions
    torch.testing.assert_close(run(x, y), cast(x, y))
    first = part.fusion_decision
    torch.testing.assert_close(run(x, y[:3]), cast(x, y[:3]))
    calls = []

    def custom(*shape):
        calls.append(shape)
        return torch.Tensor.reshape(x, *shape).half()

    setattr(x, method, custom)
    torch.testing.assert_close(run(x, y), y.relu())
    assert calls == [(-1,)] and part.fallback_calls == 1
    delattr(x, method)
    # Any overridden tensor method blocks specialization until it is restored.
    setattr(y, method, lambda *args: pytest.fail("Unexpected view of the value to cast"))
    torch.testing.assert_close(run(x, y), cast(x, y))
    assert part.fallback_calls == 2
    delattr(y, method)
    torch.testing.assert_close(run(x, y), cast(x, y))
    assert part.compiled and part.fusion_decision is first


@pytest.mark.parametrize("warm", [False, True])
def test_subclass_dispatch_not_replayed_or_bypassed(monkeypatch, warm):
    calls = []

    class CustomActivation(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            if func is torch.Tensor.relu:
                calls.append(1)
                return args[0].as_subclass(torch.Tensor).square()
            return super().__torch_function__(func, types, args, kwargs or {})

    x = torch.arange(-2.0, 3.0)
    gm = torch.fx.symbolic_trace(lambda x: x.relu())
    run = _cpu_backend(monkeypatch)(gm, (x,))
    if warm:
        torch.testing.assert_close(run(x), x.relu())
    torch.testing.assert_close(run(x.as_subclass(CustomActivation)), x.square())
    (part,) = run.graph_report.partitions
    assert part.fallback_calls == 1 and calls == [1]
    torch.testing.assert_close(run(x), x.relu())
    assert part.compiled_calls == 1 + warm
