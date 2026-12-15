"""Manual FX runners must observe state changes that Dynamo normally guards."""

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.passes.fake_tensor_prop import FakeTensorProp

from tests.unit.test_runtime import _cpu_backend
from torch_tilelang import GraphConfig, UnsupportedGraphError, fx_to_relax


def _prepare(monkeypatch, module, policy, *, strict=False):
    gm = torch.fx.symbolic_trace(module)
    x = torch.tensor([[-1.0, 0.0, 1.0]])
    FakeTensorProp(gm, mode=FakeTensorMode(allow_non_fake_inputs=True)).propagate(x)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy, strict=strict))(gm, (x,))
    torch.testing.assert_close(run(x), gm(x))
    assert any(part.compiled for part in run.graph_report.partitions)
    return gm, x, run


@pytest.mark.parametrize("policy", ["ordered", "conservative"])
def test_manual_graph_distinguishes_rebinding_from_inplace_updates(monkeypatch, policy):
    class AddBuffer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("bias", torch.ones(3))

        def forward(self, x):
            return torch.relu(x + self.bias)

    gm, x, run = _prepare(monkeypatch, AddBuffer(), policy)
    original = gm.bias
    gm.bias.add_(2)
    torch.testing.assert_close(run(x), gm(x))
    assert not run.graph_report.fallback_reason
    gm.bias = torch.full_like(x, 7.0)
    torch.testing.assert_close(run(x), gm(x))
    assert "binding" in run.graph_report.fallback_reason
    gm.bias = original
    torch.testing.assert_close(run(x), gm(x))
    assert not run.graph_report.fallback_reason


@pytest.mark.parametrize("policy", ["ordered", "conservative"])
@pytest.mark.parametrize("root", [True, False])
def test_late_local_hook_and_removal(monkeypatch, policy, root):
    gm, x, run = _prepare(monkeypatch, torch.nn.Sequential(torch.nn.ReLU()), policy)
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


@pytest.mark.parametrize("policy", ["ordered", "conservative"])
def test_module_options_and_replacement(monkeypatch, policy):
    gm, x, run = _prepare(monkeypatch, torch.nn.Sequential(torch.nn.ReLU()), policy)
    gm.get_submodule("0").inplace = True
    value = x.clone()
    assert run(value) is value
    torch.testing.assert_close(value, x.relu())
    gm.set_submodule("0", torch.nn.Sigmoid())
    torch.testing.assert_close(run(x), x.sigmoid())


def test_strict_rejects_changed_module_before_any_effect(monkeypatch):
    gm, x, run = _prepare(monkeypatch, torch.nn.Sequential(torch.nn.ReLU()), "ordered", strict=True)
    gm.get_submodule("0").inplace = True
    with pytest.raises(UnsupportedGraphError, match="options changed"):
        run(x)
    assert x.min() < 0


def test_normalization_tracks_folded_options(monkeypatch):
    norm = torch.nn.RMSNorm(3, eps=0.25, elementwise_affine=False)
    gm, x, run = _prepare(monkeypatch, torch.nn.Sequential(norm), "ordered")
    norm.eps = 1.5
    torch.testing.assert_close(run(x), gm(x))
    assert "options changed" in run.graph_report.fallback_reason


def test_direct_import_requires_standard_module_forward():
    gm = torch.fx.symbolic_trace(torch.nn.Sequential(torch.nn.ReLU()))
    gm.get_submodule("0").forward = lambda x: -x
    with pytest.raises(UnsupportedGraphError, match="standard ReLU forward"):
        fx_to_relax(gm, (torch.ones(2, 3),))


def test_direct_import_rejects_running_statistics_updates():
    gm = torch.fx.symbolic_trace(torch.nn.Sequential(torch.nn.BatchNorm2d(3)))
    with pytest.raises(UnsupportedGraphError, match="running statistics"):
        fx_to_relax(gm, (torch.ones(2, 3, 4, 4),))
