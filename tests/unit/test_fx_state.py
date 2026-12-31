"""Manual FX runners must observe state changes that Dynamo normally guards."""

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.passes.fake_tensor_prop import FakeTensorProp

from tests.unit._helpers import _cpu_backend
from torch_tilelang import UnsupportedGraphError, fx_to_relax


def _prepare(monkeypatch, module):
    gm = torch.fx.symbolic_trace(module)
    x = torch.tensor([[-1.0, 0.0, 1.0]])
    FakeTensorProp(gm, mode=FakeTensorMode(allow_non_fake_inputs=True)).propagate(x)
    run = _cpu_backend(monkeypatch)(gm, (x,))
    torch.testing.assert_close(run(x), gm(x))
    assert any(part.compiled for part in run.graph_report.partitions)
    return gm, x, run


def test_manual_graph_distinguishes_rebinding_from_inplace_updates(monkeypatch):
    class AddBuffer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("bias", torch.ones(3))

        def forward(self, x):
            return torch.relu(x + self.bias)

    gm, x, run = _prepare(monkeypatch, AddBuffer())
    original = gm.bias
    gm.bias.add_(2)
    torch.testing.assert_close(run(x), gm(x))
    assert not run.graph_report.fallback_reason
    gm.bias = torch.full_like(x, 7.0)
    torch.testing.assert_close(run(x), gm(x))
    assert run.graph_report.partitions[0].compiled_calls == 3
    gm.bias = original
    torch.testing.assert_close(run(x), gm(x))
    assert not run.graph_report.fallback_reason


def test_live_attributes_preserve_mutable_output_containers(monkeypatch):
    class WithBuffer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("bias", torch.ones(3))

        def forward(self, x):
            return {"items": [x + self.bias]}

    gm, x, run = _prepare(monkeypatch, WithBuffer())
    gm.bias = torch.full_like(x, 2.0)
    out = run(x)
    assert type(out) is dict and type(out["items"]) is list
    out["items"].append(x)
    out["extra"] = 1
    torch.testing.assert_close(run(x), gm(x))


def test_module_fallback_observes_original_tensor_dispatch(monkeypatch):
    class CustomTensor(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            if func is torch.sigmoid:
                return args[0].as_subclass(torch.Tensor) + 3
            return super().__torch_function__(func, types, args, kwargs or {})

    gm, x, run = _prepare(monkeypatch, torch.nn.Sequential(torch.nn.Sigmoid()))
    custom = x.as_subclass(CustomTensor)
    torch.testing.assert_close(run(custom), gm(custom))
    assert run.graph_report.partitions[0].fallback_calls == 1


def test_unused_region_checks_dispatch_before_skipping_work(monkeypatch):
    def compute(x):
        x.relu()
        return x.sin().square()

    gm, x, run = _prepare(monkeypatch, compute)
    unused, live = run.graph_report.partitions
    assert unused.compiled and unused.kernel_count == 0
    original = x.clone()
    x.relu = lambda: x.add_(1)
    torch.testing.assert_close(run(x), (original + 1).sin().square())
    torch.testing.assert_close(x, original + 1)
    assert unused.fallback_calls == 1 and live.compiled_calls == 2


@pytest.mark.parametrize("root", [True, False])
def test_late_local_hook_and_removal(monkeypatch, root):
    gm, x, run = _prepare(monkeypatch, torch.nn.Sequential(torch.nn.ReLU()))
    module = gm if root else gm.get_submodule("0")
    calls = []

    def post(current, args, result):
        calls.append(current)
        return result + 5

    with module.register_forward_hook(post):
        torch.testing.assert_close(run(x), x.relu() + 5)
        assert calls == [module] and "hooks" in run.graph_report.fallback_reason
    torch.testing.assert_close(run(x), x.relu())
    assert not run.graph_report.fallback_reason


def test_module_options_and_replacement(monkeypatch):
    gm, x, run = _prepare(monkeypatch, torch.nn.Sequential(torch.nn.ReLU()))
    gm.get_submodule("0").inplace = True
    value = x.clone()
    assert run(value) is value
    torch.testing.assert_close(value, x.relu())
    gm.set_submodule("0", torch.nn.Sigmoid())
    torch.testing.assert_close(run(x), x.sigmoid())


def test_normalization_tracks_folded_options(monkeypatch):
    norm = torch.nn.RMSNorm(3, eps=0.25, elementwise_affine=False)
    gm, x, run = _prepare(monkeypatch, torch.nn.Sequential(norm))
    norm.eps = 1.5
    torch.testing.assert_close(run(x), gm(x))
    assert "configuration changed" in run.graph_report.fallback_reason


def test_direct_import_requires_standard_module_forward():
    gm = torch.fx.symbolic_trace(torch.nn.Sequential(torch.nn.ReLU()))
    gm.get_submodule("0").forward = lambda x: -x
    with pytest.raises(UnsupportedGraphError, match="overridden"):
        fx_to_relax(gm, (torch.ones(2, 3),))


def test_direct_import_rejects_running_statistics_updates():
    gm = torch.fx.symbolic_trace(torch.nn.Sequential(torch.nn.BatchNorm2d(3)))
    with pytest.raises(UnsupportedGraphError, match="unknown"):
        fx_to_relax(gm, (torch.ones(2, 3, 4, 4),))
