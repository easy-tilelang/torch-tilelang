"""Exercise regional planning and composition without device timing noise."""

import pytest
import torch
from torch import fx

from torch_tilelang import GraphConfig, backend, fusion, regional, selection
from torch_tilelang.ordered import Proposal
from torch_tilelang.compat.tilelang import KernelReport


def test_interval_selection():
    assert selection.best_intervals(4, [(0, 2, 3), (1, 3, 4), (2, 4, 3)]) == [0, 2]
    assert selection.best_intervals(3, [(0, 2, 3), (0, 2, 3), (2, 3, -1)]) == [0]
    assert selection.best_intervals(1, []) == []


def _build(gm, args, config):
    gm.kernel_count = 1
    gm.kernel_reports = (KernelReport('test_kernel', 'test', (), ()),)
    return gm


def _clock(monkeypatch, reject_region=False):
    def benchmark(runner, inputs, device, method):
        count = getattr(runner, "kernel_count", 0)
        if count == 2 and reject_region:
            return 3.
        return 1. if count else 2.

    def select(*args):
        return fusion.select_fusion(*args, benchmark=benchmark)

    monkeypatch.setattr(selection, "select_fusion", select)


@pytest.mark.parametrize("reject", [False, True])
def test_overlapping_and_native_gap(monkeypatch, reject):
    _clock(monkeypatch, reject)

    def model(x, y):
        a = x + y
        b = torch.relu(a)
        c = b * y
        return a, torch.relu(c + x)

    gm = fx.symbolic_trace(model)
    proposals = (Proposal(0, 2, _build), Proposal(1, 4, _build), Proposal(3, 5, _build))
    config = GraphConfig(fusion="profile", partition_policy="regional")
    report = backend.PartitionReport("part", node_names=("a", "b", "c", "d", "e"))
    part = backend._CompiledPartition(gm, config, report, proposals=proposals)
    for size in (2, 2, 4):
        inputs = (torch.randn(size), torch.randn(size))
        torch.testing.assert_close(part(*inputs), gm(*inputs))
        assert report.kernel_count == len(report.kernels) == (0 if reject else 2)
        assert all(bool(g.kernels) == g.selected for g in report.groups)
        assert [g.selected for g in report.groups] == [not reject, False, not reject]
        assert "overlap" in report.groups[1].rejection
        assert report.fusion_decision.accepted != reject
    assert report.compiled_calls == (0 if reject else 3)


def test_compile_failure_is_local_and_device_error_propagates(monkeypatch):
    _clock(monkeypatch)
    gm = fx.symbolic_trace(lambda x: torch.relu(torch.relu(x + x) * x))
    report = backend.PartitionReport("p", node_names=("a", "b", "c", "d"))
    config = GraphConfig(fusion="profile", partition_policy="regional")

    def fail(*args):
        raise RuntimeError("build failure")

    def bad_kernel(*args):
        def run(x):
            raise RuntimeError("device error")
        return run

    inputs = (torch.randn(3),)
    proposals = (Proposal(0, 2, fail), Proposal(2, 4, _build))
    runner, reason = selection.select_region(gm, inputs, config, report, proposals)
    assert reason is None and runner.kernel_count == 1
    assert "build failure" in report.groups[0].rejection and report.groups[1].selected
    torch.testing.assert_close(runner(*inputs), gm(*inputs))
    with pytest.raises(RuntimeError, match="device error"):
        selection.select_region(gm, inputs, config, report, (Proposal(0, 4, bad_kernel),))


def test_dataflow_regions_respect_mutation_and_branches(monkeypatch):
    def model(x, y):
        a = torch.relu(x + y)
        b = torch.relu(x * y)
        x.add_(y)
        return a, b, torch.relu(x + a)

    gm = fx.symbolic_trace(model)
    inputs = (torch.ones(2), torch.ones(2))
    for n in gm.graph.nodes:
        n.meta["example_value"] = torch.ones(2)
    monkeypatch.setattr(regional, "validate_inputs", lambda *a, **kw: None)
    monkeypatch.setattr(regional, "build_relax_group", _build)
    _clock(monkeypatch)
    run = backend.make_backend(GraphConfig(fusion="profile", partition_policy="regional"))(gm, inputs)
    expected = gm(*(v.clone() for v in inputs))
    torch.testing.assert_close(run(*inputs), expected)
    assert inputs[0].tolist() == [2., 2.]
    assert [p.kernel_count for p in run.graph_report.partitions] == [1, 1, 1]
    assert [n.target for n in run.graph_report.native_nodes] == ["add_"]


def test_alias_mismatch_rejected_even_when_values_match(monkeypatch):
    _clock(monkeypatch)
    gm = fx.symbolic_trace(lambda x: torch.relu(torch.relu(x)))
    config = GraphConfig(fusion="profile", partition_policy="regional")
    report = backend.PartitionReport("p", node_names=("a", "b"))

    def alias(*args):
        return lambda x: x

    x = torch.ones(4)
    runner, reason = selection.select_region(gm, (x,), config, report, (Proposal(0, 2, alias),))
    assert reason and "aliasing" in report.groups[0].rejection
    assert runner(x).data_ptr() != x.data_ptr()


def test_regional_signature_cache_and_off(monkeypatch):
    gm = fx.symbolic_trace(lambda x: torch.relu(x + x))
    for node in gm.graph.nodes:
        node.meta["example_value"] = torch.ones(2)
    builds = []

    def build(gm, values, config):
        builds.append((values[0].shape, values[0].dtype))
        return _build(gm, values, config)

    monkeypatch.setattr(regional, "validate_inputs", lambda *a, **kw: None)
    monkeypatch.setattr(regional, "build_relax_group", build)
    _clock(monkeypatch)
    for mode in ("off", "profile"):
        run = backend.make_backend(GraphConfig(partition_policy="regional", fusion=mode))(gm, (torch.ones(2),))
        for x in (torch.ones(2), torch.zeros(2), torch.ones(4), torch.ones(4).half()):
            torch.testing.assert_close(run(x), gm(x))
        part, = run.graph_report.partitions
        assert part.compiled_calls == (4 if mode == "profile" else 0)
        if mode == "off":
            assert not builds
    assert builds == [((2,), torch.float32), ((4,), torch.float32), ((4,), torch.float16)]


def test_private_dispatch_keeps_late_hooks_on_original(monkeypatch):
    gm = fx.symbolic_trace(lambda x: torch.relu(x + x))
    x = torch.ones(4)
    for node in gm.graph.nodes:
        node.meta["example_value"] = x
    monkeypatch.setattr(regional, "validate_inputs", lambda *a, **kw: None)
    monkeypatch.setattr(regional, "build_relax_group", _build)
    _clock(monkeypatch)
    run = backend.make_backend(GraphConfig(partition_policy="regional", fusion="profile"))(gm, (x,))
    torch.testing.assert_close(run(x), 2 * x)
    calls = []

    def hook(module, args, output):
        calls.append(module)
        return output + 1

    with torch.nn.modules.module.register_module_forward_hook(hook):
        torch.testing.assert_close(run(x), 2 * x + 1)
        assert run.graph_report.fallback_reason
    assert calls == [gm]
    torch.testing.assert_close(run(x), 2 * x)
    assert run.graph_report.partitions[0].compiled_calls == 2
