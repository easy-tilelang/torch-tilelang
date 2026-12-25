"""Validate graph benchmarks, operator probes, and paired timing."""

from importlib.metadata import PackageNotFoundError
import json
import sys
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from scripts import benchmark_graph
from scripts.benchmarks import environment, timing, workloads
from torch_tilelang import GraphConfig
from torch_tilelang.backend import GraphReport, NativeNodeReport, PartitionReport


@pytest.mark.parametrize("installed", ["installed", None], ids=["source-override", "source-only"])
def test_graph_report_records_loaded_source_and_distribution(monkeypatch, tmp_path, installed):
    def version(name):
        if name == "tilelang" and installed is None:
            raise PackageNotFoundError(name)
        return "installed"

    loaded = SimpleNamespace(__version__="source", __file__=str(tmp_path / "tilelang" / "__init__.py"))
    monkeypatch.setitem(sys.modules, "tilelang", loaded)
    monkeypatch.setattr(environment, "version", version)
    source = tmp_path / "src"
    package = source / "torch_tilelang"
    package.mkdir(parents=True)
    module = package / "__init__.py"
    module.write_text("value = 1")
    monkeypatch.setattr(environment.torch_tilelang, "__file__", str(module))

    output = tmp_path / "result.json"
    benchmark_graph.write_result({"workload": "elementwise"}, output)
    report = json.loads(output.read_text())
    assert report["workload"] == "elementwise"
    assert report["source_sha256"] == environment.source_hash(source)
    module.write_text("value = 2")
    assert report["source_sha256"] != environment.source_hash(source)
    versions = report["versions"]
    assert versions.get("tilelang") == installed
    assert versions["tilelang_runtime"] == "source"


@pytest.mark.parametrize("name", ["ffn", "attention"])
def test_operator_probe_receives_actual_intermediates_for_both_inputs(name):
    workload = workloads.make_workload(name, dtype=torch.bfloat16, device=torch.device("cpu"), seed=42)
    assert not torch.equal(workload.inputs[0], workload.second_inputs[0])
    if name == "ffn":
        for first, second in zip(workload.inputs[1:], workload.second_inputs[1:], strict=True):
            assert torch.equal(first, second)

    for inputs, (probe_arg,) in (
        (workload.inputs, workload.probe_inputs),
        (workload.second_inputs, workload.second_probe_inputs),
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


def test_graph_report_snapshots_checked_calls_before_timing():
    report = _native_gelu_ffn_report()
    snapshot = workloads._snapshot_reports("ffn_native_gelu", [report], "pto")
    assert snapshot["kernel_count"] == 7
    assert snapshot["native_node_count"] == 1
    assert snapshot["native_targets"] == {"torch._C._nn.gelu": 1}
    assert snapshot["fallback_calls"] == 0
    assert snapshot["graphs"][0]["native_nodes"][0]["reason"] == report.native_nodes[0].reason
    assert snapshot["graphs"][0]["partitions"][0]["execution_backend"] == report.partitions[0].execution_backend
    report.partitions[0].compiled_calls += 1
    assert snapshot["graphs"][0]["partitions"][0]["compiled_calls"] == 2


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("fallback_calls", 1),
        ("target_backend", "ascend"),
        ("kernel_count", 0),
        ("targets", ("_operator.add",)),
    ],
)
def test_graph_report_rejects_partial_matrix_multiply_execution(field, value):
    report = _native_gelu_ffn_report()
    setattr(report.partitions[1], field, value)
    with pytest.raises(RuntimeError):
        workloads._snapshot_reports("ffn_native_gelu", [report], "pto")


def test_ffn_requires_both_projections_and_gelu_compiled_together():
    report = _native_gelu_ffn_report()
    with pytest.raises(RuntimeError):
        workloads._snapshot_reports("ffn", [report], "pto")
    first, second = report.partitions
    first.targets += ("torch._C._nn.gelu",) + second.targets
    first.kernel_count += 1 + second.kernel_count
    report.partitions.remove(second)
    report.native_nodes.clear()
    snapshot = workloads._snapshot_reports("ffn", [report], "pto")
    assert snapshot["kernel_count"] == 8 and snapshot["partition_count"] == 1
    assert snapshot["native_node_count"] == snapshot["fallback_calls"] == 0
    with pytest.raises(RuntimeError):
        workloads._snapshot_reports("ffn_native_gelu", [report], "pto")


@pytest.mark.parametrize("kernel_count", [8, 14], ids=["single-kernel-softmax", "decomposed-softmax"])
def test_attention_accepts_both_softmax_schedules(kernel_count):
    report = GraphReport(
        partitions=[
            PartitionReport(
                "attention",
                compiled=True,
                compiled_calls=2,
                target_backend="pto",
                kernel_count=kernel_count,
                targets=("torch.bmm", "_operator.mul", "torch.softmax", "torch.bmm"),
            )
        ]
    )
    result = workloads._snapshot_reports("attention", [report], "pto")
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
        workloads._snapshot_reports("attention", [GraphReport(partitions=parts, native_nodes=native)], "pto")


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
            workloads._snapshot_reports("attention_control", [report], "pto")
    else:
        result = workloads._snapshot_reports("attention_control", [report], "pto")
        assert result["kernel_count"] == 5 and result["fallback_calls"] == 0
        assert result["native_targets"] == {"aten._softmax.default": 1}


def test_attention_control_checks_result_against_original_model(monkeypatch):
    workload = workloads.make_workload("attention", dtype=torch.bfloat16, device="cpu", seed=41)
    monkeypatch.setattr(workloads, "resolve_graph_context", lambda config: None)
    monkeypatch.setattr(torch, "compile", lambda model, **kwargs: model)
    monkeypatch.setattr(workloads, "_attention_control", lambda q, kt, v: torch.empty_like(q[:0]))
    with pytest.raises(AssertionError, match="shape"):
        workloads.compile_attention_control(workload, GraphConfig())


def test_paired_graph_timings_keep_raw_samples_and_separate_local_eager():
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
    result = timing.benchmark_callables(cases, torch.device("cpu"), 3, timer=timer)
    graph = result["scopes"]["whole_graph"]
    assert graph["variants"]["compiled"]["event_ms"] == [4.0] * 3
    assert graph["variants"]["eager"]["wall_ms"] == [2.0] * 3
    assert graph["eager_over_compiled"] == {"event": 0.25, "wall": 0.25}
    assert set(result["scopes"]["gelu"]["variants"]) == {"eager"}
    assert result["scopes"]["gelu"]["eager_over_compiled"] == {}
    event_order = [fn for fn, method in observed if method == "event" and fn in (compiled, eager)]
    assert event_order[:2] == event_order[2:4][::-1] == event_order[4:]


@pytest.mark.parametrize("unstable", [[1.0, 1.2, 1.0], [0.99, 1.001, 0.99]])
def test_graph_timing_withholds_noisy_or_inconsistent_speedup(unstable):
    def compiled():
        return 1.0

    def eager():
        return 1.0

    samples = iter(unstable)

    def timer(fn, device, method):
        return next(samples) if fn is compiled and method == "event" else 1.0

    cases = {"whole_graph": {"compiled": compiled, "eager": eager}}
    graph = timing.benchmark_callables(cases, torch.device("cpu"), 3, timer=timer)["scopes"]["whole_graph"]
    assert graph["variants"]["compiled"]["event_ms"] == unstable
    assert graph["eager_over_compiled"]["event"] is None
    assert graph["eager_over_compiled"]["wall"] == 1.0


@pytest.mark.parametrize("isolated", [False, True], ids=["gemm_epilogue", "elementwise"])
def test_schedule_benchmark_separates_retiling_and_fusion(isolated):
    result = {
        "performance_attribution": {"fusion_isolated": isolated},
        "variants": {
            name: {"event_ms": [ms] * 3, "wall_ms": [ms] * 3}
            for name, ms in (
                ("A_default_unfused", 3.0),
                ("B_candidate_tile_unfused", 1.5),
                ("C_candidate_tile_fused", 0.5),
                ("Torch_NPU_eager", 0.25),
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


def test_version_comparison_checks_launch_identity_and_pairs_rounds(monkeypatch):
    from scripts import compare_device
    from torch_tilelang.compat import profiler

    inputs = (torch.ones(4),)
    names = (("old", "old"), ("new",))
    samples = ((0.1, 0.2, 0.3, 0.4), (0.08, 0.16, 0.24, 0.32))

    def prepare(index, model, batches):
        part = SimpleNamespace(
            kernels=[SimpleNamespace(name=n, buffer_shapes=((4,),), buffer_dtypes=("float32",)) for n in names[index]],
            targets=("torch.relu",),
            target_backend="ascend",
            fusion_decision=SimpleNamespace(reason="selected"),
        )
        return model, part

    def capture(runners, args, device, rounds, *, raw):
        assert args is inputs and rounds == 4 and raw
        calls = (
            tuple((s, s, s) for s in samples[0]),
            tuple((s / 2, s / 2, s * 2) for s in samples[1]),
        )
        launches = (tuple((s / 4, s * 3 / 4) for s in samples[0]), tuple((s,) for s in samples[1]))
        return profiler.KernelCapture(observed, samples, launches=launches, calls=calls)

    monkeypatch.setattr(compare_device, "prepare", prepare)
    monkeypatch.setattr(profiler, "capture_kernel_plans", capture)
    tasks = ["old", "old", "new"]
    monkeypatch.setattr(compare_device, "profile_device", lambda fn, calls: {"names_in_launch_order": tasks})
    observed = names
    row = compare_device.compare((0, 1), torch.relu, (inputs,), 4, verify_tasks=True)
    assert row["verified_tasks"] == tasks
    assert row["current"]["median_us"] == pytest.approx(200)
    assert row["paired_change_pct"] == pytest.approx(-20)
    assert row["paired_call_median_change_pct"] == pytest.approx(-60)
    assert row["current"]["calls_us"][0] == pytest.approx([40, 40, 160])
    assert row["baseline"]["launch_means_us"][0] == pytest.approx([25, 75])
    assert row["baseline"]["buffers"][1] == {"shapes": ((4,),), "dtypes": ("float32",)}
    assert row["current"]["targets"] == ("torch.relu",)
    for key in ("baseline", "current"):
        assert list(map(sum, row[key]["launch_means_us"])) == pytest.approx(row[key]["samples_us"])
    tasks.insert(2, "copy")
    with pytest.raises(RuntimeError, match="Unexpected device tasks"):
        compare_device.compare((0, 1), torch.relu, (inputs,), 4, verify_tasks=True)
    observed = (names[0], ("unexpected",))
    with pytest.raises(RuntimeError, match="differ from current plan"):
        compare_device.compare((0, 1), torch.relu, (inputs,), 4)


def test_task_export_keeps_case_boundaries_and_repeated_launches(monkeypatch):
    from scripts import compare_device

    sequence = []
    cases = []
    for name in ("first", "second"):
        row = {"baseline": {"launches": ("a", "a")}, "current": {"launches": (name,)}}
        cases.append(((lambda arg: sequence.extend(("a", "a")), sequence.append), (name,), row))

    def capture(fn, calls):
        assert calls == 3
        fn()
        return {"names_in_launch_order": sequence}

    monkeypatch.setattr(compare_device, "profile_device", capture)
    compare_device._verify_launches(cases)
    assert cases[0][-1]["verified_tasks"] == ["a", "a", "first"]
    assert cases[1][-1]["verified_tasks"] == ["a", "a", "second"]
    sequence[:] = ["copy"]
    with pytest.raises(RuntimeError, match="Unexpected device tasks"):
        compare_device._verify_launches(cases)
