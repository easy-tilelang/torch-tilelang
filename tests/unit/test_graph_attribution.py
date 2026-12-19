"""Check warmed execution probes and complete profiler sequences."""

from functools import partial
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from scripts import benchmark_graph_attribution as attribution
from scripts.benchmark_graph_attribution import summarize_marked_tasks, summarize_tasks
from scripts.benchmarks import kernel_replay
from tests.unit.test_runtime import _cpu_backend
from torch_tilelang import build_runner


def test_warmed_partition_captures_fused_launch_and_storage_formats(monkeypatch):
    class FusedAddRelu:
        def __call__(self, x, bias, out):
            # The physical kernel ABI sees the dense input and output bases.
            out.copy_(torch.relu(x + bias[:, None]))

    batches = [(torch.randn(7, 5).t(), torch.randn(7)) for _ in range(2)]
    monkeypatch.setattr(attribution, "workload", lambda *_: (attribution.add_relu, batches))
    monkeypatch.setattr(attribution, "make_backend", lambda config: _cpu_backend(monkeypatch, config=config))
    monkeypatch.setattr(attribution, "build_runner", partial(build_runner, kernel_compiler=lambda *_: FusedAddRelu()))
    monkeypatch.setattr(kernel_replay, "JITKernel", FusedAddRelu)
    variants, report, _ = attribution.prepare("transpose_add_relu", "ascendc", torch.device("cpu"))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_available=lambda: False, synchronize=lambda: None), raising=False)

    launches, runner, inputs, formats = attribution.capture_partition(variants["compiled"])
    assert report.partitions[0].compiled_calls == 3
    assert len(launches) == runner.kernel_count == 1
    assert set(formats) == {id(value) for value in inputs}
    torch.testing.assert_close(launches[0][1][-1].t(), variants["eager"](), check_stride=True)
    attribution.host_probes(launches, runner, inputs, formats, rounds=1)
    torch.testing.assert_close(variants["compiled"](), variants["eager"]())


def test_device_snapshot_prefers_complete_process_and_usage_data(monkeypatch):
    run = Mock(side_effect=[subprocess.CompletedProcess([], 0, text, "") for text in ("processes\n", "usage\n")])
    monkeypatch.setattr(subprocess, "run", run)
    assert attribution.device_snapshot("3") == {"source": "npu-smi", "proc-mem": "processes", "usages": "usage"}
    assert [call.args[0] for call in run.call_args_list] == [
        ["npu-smi", "info", "-t", kind, "-i", "3"] for kind in ("proc-mem", "usages")
    ]


@pytest.mark.parametrize("responses", [
    [FileNotFoundError("npu-smi")],
    [UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")],
    [subprocess.CompletedProcess([], 0, "processes", ""), subprocess.CompletedProcess([], 1, "", "query failed")],
    [subprocess.TimeoutExpired("npu-smi", 10)],
])
def test_device_snapshot_falls_back_to_asys_for_same_physical_device(monkeypatch, responses):
    status = "| Device ID: 3 |\n| health | Healthy |"
    run = Mock(side_effect=[*responses, subprocess.CompletedProcess([], 0, status + "\n", "")])
    monkeypatch.setattr(subprocess, "run", run)
    assert attribution.device_snapshot("3") == {"source": "asys", "status": status}
    assert run.call_args.args[0] == ["asys", "info", "-r", "status", "-d", "3"]


@pytest.mark.parametrize(("response", "reason"), [
    (subprocess.CompletedProcess([], 0, "\n", "invalid device"), "invalid device"),
    (UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"), "invalid start byte"),
])
def test_device_snapshot_reports_both_tool_failures(monkeypatch, response, reason):
    run = Mock(side_effect=[FileNotFoundError("npu-smi"), response])
    monkeypatch.setattr(subprocess, "run", run)
    error = attribution.device_snapshot("3")["unavailable"]
    assert "npu-smi" in error and "asys" in error and reason in error


def test_missing_device_utilities_only_mark_snapshot_unavailable(monkeypatch):
    monkeypatch.setenv("PATH", "")
    error = attribution.device_snapshot("0")["unavailable"]
    assert "npu-smi" in error and "asys" in error


def test_profile_summary_uses_the_median_of_per_call_device_sums():
    rows = [
        {"Name": name, "Duration(us)": duration}
        for name, duration in (("gemm", 1), ("add", 10), ("gemm", 10), ("add", 1), ("gemm", 3), ("add", 2))
    ]
    result = summarize_tasks(rows, 3)
    assert result["names_in_launch_order"] == ["gemm", "add"]
    assert result["task_us_per_call"] == [[1, 10], [10, 1], [3, 2]]
    assert result["median_summed_task_us"] == 11


@pytest.mark.parametrize("names", [("relu", "add"), ("add", "mul")])
def test_consistent_profiler_sequence_must_match_partition(names):
    part = SimpleNamespace(kernel_count=2, kernels=[SimpleNamespace(name="add"), SimpleNamespace(name="relu")])
    profile = summarize_tasks([{"Name": name, "Duration(us)": 1} for name in names * 2], 2)
    with pytest.raises(RuntimeError, match="partition kernels in order"):
        attribution.validate_device_profile(profile, part)


@pytest.mark.parametrize("rows", [
    [],
    [("add", 1)],
    [("add", 1), ("relu", 1)],
    [("add", 1), ("add", float("nan"))],
])
def test_incomplete_or_changed_device_trace_is_rejected(rows):
    with pytest.raises(ValueError):
        summarize_tasks([{"Name": name, "Duration(us)": value} for name, value in rows], 2)


def test_markers_are_excluded_from_task_names_and_durations():
    rows = [
        {"Name": name, "Duration(us)": duration}
        for name, duration in (("actual/add", 3), ("step/aclnnNeg", 51), ("actual/add", 5), ("step/aclnnNeg", 97))
    ]
    result = summarize_marked_tasks(rows, 2)
    assert result["names_in_launch_order"] == ["actual/add"]
    assert result["task_us_per_call"] == [[3], [5]]
    assert result["median_summed_task_us"] == 4


@pytest.mark.parametrize("names", [
    ["add", "aclnnNeg", "add"],
    ["add", "aclnnNeg", "aclnnNeg"],
    ["add", "aclnnNeg", "add", "aclnnNeg", "add"],
])
def test_incomplete_profiler_step_is_rejected(names):
    with pytest.raises(ValueError):
        summarize_marked_tasks([{"Name": name, "Duration(us)": 1} for name in names], 2)
