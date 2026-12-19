"""Regression coverage for the representative transformer benchmark."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import sys
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from scripts import benchmark_graph, transformer_timing, transformer_workloads
from scripts import benchmark_transformer_revisions as revisions
from torch_tilelang import GraphConfig
from torch_tilelang.backend import GraphReport, NativeNodeReport, PartitionReport


def test_software_versions_distinguish_loaded_source_from_distribution(monkeypatch, tmp_path):
    loaded = SimpleNamespace(__version__="source", __file__=str(tmp_path / "tilelang" / "__init__.py"))
    monkeypatch.setitem(sys.modules, "tilelang", loaded)
    monkeypatch.setattr(revisions, "version", lambda name: "installed")
    versions = revisions.software_versions()
    assert versions["tilelang"] == "installed"
    assert versions["tilelang_runtime"] == "source"


@pytest.mark.parametrize("mismatch", [None, "ascendc/after", "pto/before"])
def test_revision_report_uses_consistent_worker_versions(monkeypatch, tmp_path, mismatch):
    @dataclass
    class HistoricalConfig:
        target: str
        partition_policy: str = "conservative"
        strict: bool = False
        fusion: str = "off"

    def prepare(source, target, workload, revision):
        config, policy = revisions._worker_config(HistoricalConfig if revision == "before" else GraphConfig, target)
        assert config.target == target
        if revision == "before":
            assert config.partition_policy == "ordered" and config.strict and config.fusion == "off"
        else:
            assert not config.compare_native
        runtime = "other" if f"{target}/{revision}" == mismatch else "worker"
        return "device", {}, {workload: {}}, {"tilelang": "installed", "tilelang_runtime": runtime}, policy

    output = tmp_path / "result.json"
    monkeypatch.setattr(sys, "argv", ["benchmark", "--rounds", "3", "--output", str(output)])
    monkeypatch.setitem(sys.modules, "transformer_timing", transformer_timing)
    monkeypatch.setattr(revisions, "subprocess", SimpleNamespace(check_output=lambda *a, **kw: "baseline", run=lambda *a, **kw: None))
    monkeypatch.setattr(revisions.shutil, "unpack_archive", lambda *args: None)
    monkeypatch.setattr(revisions, "ProcessPoolExecutor", lambda **kwargs: ThreadPoolExecutor(max_workers=1))
    monkeypatch.setattr(revisions, "software_versions", lambda: {"tilelang_runtime": "parent"})
    monkeypatch.setattr(revisions, "prepare", prepare)
    monkeypatch.setattr(revisions, "measure", lambda scope, method: 1.0)

    if mismatch:
        with pytest.raises(RuntimeError, match=mismatch):
            revisions.main()
        assert not output.exists()
    else:
        revisions.main()
        result = json.loads(output.read_text())
        assert result["versions"] == {"tilelang": "installed", "tilelang_runtime": "worker"}
        for backend in result["backends"].values():
            assert backend["policies"] == {
                "before": {"partition_policy": "ordered", "strict": True, "fusion": "off"},
                "after": {"partition_policy": "ordered", "fusion": "auto", "compare_native": False},
            }


@pytest.mark.parametrize("name", ["ffn", "attention"])
def test_operator_probe_receives_actual_intermediates_for_both_inputs(name):
    workload = transformer_workloads.make_workload(name, dtype=torch.bfloat16, device=torch.device("cpu"), seed=42)
    assert not torch.equal(workload.inputs[0], workload.second_inputs[0])
    if name == "ffn":
        for first, second in zip(workload.inputs[1:], workload.second_inputs[1:], strict=True):
            assert torch.equal(first, second)

    for inputs, (probe_arg,) in (
        (workload.inputs, workload.probe_inputs), (workload.second_inputs, workload.second_probe_inputs),
    ):
        if name == "ffn":
            x, w1, b1, w2, b2 = inputs
            activation = x @ w1 + b1
            assert activation.shape == (128, 1024)
            expected_probe = F.gelu(activation, approximate="none")
            expected = expected_probe @ w2 + b2 + x
        else:
            q, kt, v = inputs
            assert kt.is_contiguous()
            activation = torch.bmm(q, kt) * (q.shape[-1] ** -0.5)
            assert activation.shape == (4, 128, 128)
            expected_probe = torch.softmax(activation, dim=-1)
            expected = torch.bmm(expected_probe, v)
        torch.testing.assert_close(probe_arg, activation, atol=0, rtol=0)
        torch.testing.assert_close(workload.probe_model(probe_arg), expected_probe, atol=0, rtol=0)
        torch.testing.assert_close(workload.model(*inputs), expected, atol=0, rtol=0)


def _native_gelu_ffn_report():
    calls = {"compiled": True, "compiled_calls": 2, "target_backend": "pto", "execution_backend": "selected"}
    return GraphReport(
        partitions=[
            PartitionReport("input_projection", **calls, kernel_count=3, targets=("_operator.matmul", "_operator.add")),
            PartitionReport("output_projection", **calls, kernel_count=4, targets=("_operator.matmul", "_operator.add", "_operator.add")),
        ],
        native_nodes=[NativeNodeReport("gelu", "torch._C._nn.gelu", "native operator outside the TileLang capability set")],
    )


def test_model_report_snapshots_checked_calls_before_timing():
    report = _native_gelu_ffn_report()
    snapshot = transformer_workloads._snapshot_reports("ffn_native_gelu", [report], "pto")
    assert snapshot["kernel_count"] == 7
    assert snapshot["native_node_count"] == 1
    assert snapshot["native_targets"] == {"torch._C._nn.gelu": 1}
    assert snapshot["fallback_calls"] == 0
    assert snapshot["graphs"][0]["native_nodes"][0]["reason"] == report.native_nodes[0].reason
    assert snapshot["graphs"][0]["partitions"][0]["execution_backend"] == report.partitions[0].execution_backend
    report.partitions[0].compiled_calls += 1
    assert snapshot["graphs"][0]["partitions"][0]["compiled_calls"] == 2


@pytest.mark.parametrize(("field", "value"), [
    ("fallback_calls", 1), ("target_backend", "ascend"), ("kernel_count", 0), ("targets", ("_operator.add",)),
])
def test_model_report_rejects_partial_matrix_multiply_execution(field, value):
    report = _native_gelu_ffn_report()
    setattr(report.partitions[1], field, value)
    with pytest.raises(RuntimeError):
        transformer_workloads._snapshot_reports("ffn_native_gelu", [report], "pto")


def test_ffn_requires_both_projections_and_gelu_compiled_together():
    report = _native_gelu_ffn_report()
    with pytest.raises(RuntimeError):
        transformer_workloads._snapshot_reports("ffn", [report], "pto")
    first, second = report.partitions
    first.targets += ("torch._C._nn.gelu",) + second.targets
    first.kernel_count += 1 + second.kernel_count
    report.partitions.remove(second)
    report.native_nodes.clear()
    snapshot = transformer_workloads._snapshot_reports("ffn", [report], "pto")
    assert snapshot["kernel_count"] == 8 and snapshot["partition_count"] == 1
    assert snapshot["native_node_count"] == snapshot["fallback_calls"] == 0
    with pytest.raises(RuntimeError):
        transformer_workloads._snapshot_reports("ffn_native_gelu", [report], "pto")


@pytest.mark.parametrize("kernel_count", [8, 14], ids=["single-kernel-softmax", "decomposed-softmax"])
def test_attention_accepts_complete_partition_across_softmax_revisions(kernel_count):
    report = GraphReport(partitions=[PartitionReport(
        "attention", compiled=True, compiled_calls=2, target_backend="pto", kernel_count=kernel_count,
        targets=("torch.bmm", "_operator.mul", "torch.softmax", "torch.bmm"),
    )])
    result = transformer_workloads._snapshot_reports("attention", [report], "pto")
    assert result["kernel_count"] == kernel_count and result["native_node_count"] == 0


@pytest.mark.parametrize("fault", ["native_scale", "missing_scale", "split_partition", "extra_native"])
def test_attention_rejects_partial_partition(fault):
    calls = {"compiled": True, "compiled_calls": 2, "target_backend": "pto", "kernel_count": 2}
    scores = ("torch.bmm",) if fault in ("native_scale", "missing_scale") else ("torch.bmm", "_operator.mul")
    context = ("torch.softmax", "torch.bmm")
    if fault in ("native_scale", "split_partition"):
        parts = [PartitionReport("scores", **calls, targets=scores), PartitionReport("context", **calls, targets=context)]
    else:
        parts = [PartitionReport("attention", **calls, targets=scores + context)]
    native = [NativeNodeReport("scale", "_operator.mul", "native operator")] if fault in ("native_scale", "extra_native") else []
    with pytest.raises(RuntimeError, match="in one compiled partition"):
        transformer_workloads._snapshot_reports("attention", [GraphReport(partitions=parts, native_nodes=native)], "pto")


@pytest.mark.parametrize("fault", [None, "missing_bmm", "extra_native", "no_partitions"])
def test_attention_control_compiles_both_bmms_with_only_native_softmax(fault):
    calls = {"compiled": True, "compiled_calls": 2, "target_backend": "pto"}
    report = GraphReport(
        partitions=[
            PartitionReport("scores", **calls, kernel_count=3, targets=("torch.bmm", "_operator.mul")),
            PartitionReport("context", **calls, kernel_count=2, targets=("torch.bmm",)),
        ],
        native_nodes=[NativeNodeReport("probabilities", "aten._softmax.default", "native ATen overload")],
    )
    if fault == "missing_bmm":
        report.partitions[1].targets = ("_operator.add",)
    elif fault == "extra_native":
        report.native_nodes.append(NativeNodeReport("copy", "contiguous", "native method"))
    elif fault == "no_partitions":
        report.partitions.clear()
    if fault:
        with pytest.raises(RuntimeError):
            transformer_workloads._snapshot_reports("attention_control", [report], "pto")
    else:
        result = transformer_workloads._snapshot_reports("attention_control", [report], "pto")
        assert result["kernel_count"] == 5 and result["fallback_calls"] == 0
        assert result["native_targets"] == {"aten._softmax.default": 1}


def test_attention_control_checks_result_against_original_model(monkeypatch):
    workload = transformer_workloads.make_workload("attention", dtype=torch.bfloat16, device="cpu", seed=41)
    monkeypatch.setattr(transformer_workloads, "resolve_graph_context", lambda config: None)
    monkeypatch.setattr(torch, "compile", lambda model, **kwargs: model)
    monkeypatch.setattr(transformer_workloads, "_attention_control", lambda q, kt, v: torch.empty_like(q[:0]))
    with pytest.raises(AssertionError, match="shape"):
        transformer_workloads.compile_attention_control(workload, GraphConfig())


def test_paired_model_timings_keep_raw_samples_and_separate_local_eager():
    def compiled():
        return 4.0

    def eager():
        return 1.0

    def gelu():
        return 0.2

    observed = []

    def timer(fn, device, method):
        observed.append((fn, method))
        return fn() * (2 if method == "wall" else 1)

    cases = {"whole_graph": {"compiled": compiled, "eager": eager}, "gelu": {"eager": gelu}}
    result = transformer_timing.benchmark_callables(cases, torch.device("cpu"), 3, timer=timer)
    graph = result["scopes"]["whole_graph"]
    assert graph["variants"]["compiled"]["event_ms"] == [4.0] * 3
    assert graph["variants"]["eager"]["wall_ms"] == [2.0] * 3
    assert graph["eager_over_compiled"] == {"event": 0.25, "wall": 0.25}
    assert set(result["scopes"]["gelu"]["variants"]) == {"eager"}
    assert result["scopes"]["gelu"]["eager_over_compiled"] == {}
    event_order = [fn for fn, method in observed if method == "event" and fn in (compiled, eager)]
    assert event_order[:2] == event_order[2:4][::-1] == event_order[4:]


@pytest.mark.parametrize("unstable", [[1.0, 1.2, 1.0], [0.99, 1.001, 0.99]])
def test_model_timing_withholds_noisy_or_inconsistent_speedup(unstable):
    def compiled():
        return 1.0

    def eager():
        return 1.0

    samples = iter(unstable)

    def timer(fn, device, method):
        return next(samples) if fn is compiled and method == "event" else 1.0

    cases = {"whole_graph": {"compiled": compiled, "eager": eager}}
    graph = transformer_timing.benchmark_callables(cases, torch.device("cpu"), 3, timer=timer)["scopes"]["whole_graph"]
    assert graph["variants"]["compiled"]["event_ms"] == unstable
    assert graph["eager_over_compiled"]["event"] is None
    assert graph["eager_over_compiled"]["wall"] == 1.0


@pytest.mark.parametrize("isolated", [False, True], ids=["gemm_epilogue", "elementwise"])
def test_legacy_benchmark_keeps_retiling_and_fusion_attribution(isolated):
    result = {
        "performance_attribution": {"fusion_isolated": isolated},
        "variants": {
            name: {"event_ms": [ms] * 3, "wall_ms": [ms] * 3} for name, ms in (
                ("A_default_unfused", 3.0), ("B_candidate_tile_unfused", 1.5),
                ("C_candidate_tile_fused", 0.5), ("Torch_NPU_eager", 0.25),
            )
        },
    }
    benchmark_graph.summarize_measurements(result)
    assert result["retiling_speedup_A_over_B"] == 2.0
    assert result["fusion_speedup_B_over_C"] == (3.0 if isolated else None)
    if not isolated:
        assert result["combined_epilogue_speedup_B_over_C"] == 3.0
    eager = result["variants"]["Torch_NPU_eager"]
    assert eager["median_wall_ms"] == 0.25 and eager["timing_validity"]["wall"]["valid"]
