"""Exercise the example CLI, backend coverage and per-launch measurements."""

import json

import pytest
import torch

from examples.ascend.end_to_end import test_torch_compile_classification as demo
from tests.unit.test_runtime import _cpu_backend, _cpu_kernel_compiler
from torch_tilelang import diagnostics
from torch_tilelang.compat import profiler
from torch_tilelang.compat.tilelang import describe_kernel, named_primfunc


def _run(*argv):
    model = torch.nn.Sequential(torch.nn.ReLU(), torch.nn.ReLU()).eval()
    inputs = torch.tensor([[1., -2.], [-1., 2.]])
    demo.infer(model, [inputs], torch.tensor([0, 1]), demo.parse_args(argv))


@pytest.mark.parametrize("flags", [
    [], ["--backend="], ["--backend", ""], ["--backend=eager"], ["--debug"], ["--backend", "--debug"],
])
def test_eager_needs_no_compiler_or_profiler(flags, monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch, "compile", lambda *args, **kwargs: pytest.fail("unexpected compilation"))
    _run(*flags)
    assert "Eager  |  准确率 100.00%" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("backend", ["npugraph_ex", "aot_eager"])
def test_other_backends_receive_no_tilelang_options(backend, monkeypatch, capsys, tmp_path):
    calls = []

    def compile_model(model, **kwargs):
        calls.append(kwargs)
        return model

    monkeypatch.setattr(torch, "compile", compile_model)
    _run("--backend", backend, "--debug", str(tmp_path))
    options, = calls
    assert options["backend"] == backend and options.get("options") is None
    output = capsys.readouterr().out
    assert "跳过诊断报告" in output and f"{backend}  |  准确率 100.00%" in output
    assert not list(tmp_path.iterdir())


def test_cpu_fallback_never_reports_a_speedup(capsys, tmp_path):
    _run("--backend=tilelang", "--debug", str(tmp_path))
    assert "加速比" not in capsys.readouterr().out
    report, = tmp_path.glob("*/report.json")
    run = json.loads(report.read_text())["run"]
    assert "requires NPU tensors" in run["timing_error"] and "speedup" not in run


@pytest.fixture
def compiled_kernel(monkeypatch):
    kernels = []

    def compiler(func, config):
        kernel = _cpu_kernel_compiler(func, config)
        kernel.prim_func = named_primfunc(func, config)
        kernels.append(describe_kernel(kernel).name)
        return kernel

    _cpu_backend(monkeypatch, compiler=compiler)
    return kernels


def test_backend_only_checks_outputs_without_timing(compiled_kernel, monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(diagnostics, "capture_kernel_plans", lambda *a, **kw: pytest.fail("unexpected profiling"))
    _run("--backend=tilelang")
    output = capsys.readouterr().out
    assert "预测一致 2/2" in output and "数值校验 通过" in output and "加速比" not in output
    assert not list(tmp_path.iterdir())


def test_debug_preserves_artifacts_if_profiling_is_unavailable(compiled_kernel, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _run("--backend=tilelang", "--debug")
    report, = (tmp_path / "torch_tilelang_debug").glob("*/report.json")
    data = json.loads(report.read_text())
    assert "NPU measurement unavailable" in data["run"]["timing_error"]
    assert "speedup" not in data["run"]
    part, = data["partitions"].values()
    assert all((report.parent / row["tir"]).is_file() for row in part["versions"][0]["launches"])


@pytest.mark.parametrize("backend, time_ms, ratio, change", [
    ("tilelang", 0.005, "2.000×", "-50.00%"),
    ("torch_tilelang_ascend", 0.015, "0.667×", "+50.00%"),
])
def test_debug_report_matches_terminal_and_preserves_duplicate_launches(
    backend, time_ms, ratio, change, compiled_kernel, tmp_path, monkeypatch, capsys,
):
    def measure(runners, inputs, device, repeats, *, raw):
        assert raw and repeats == 7
        assert tuple(r.kernel_count for r in runners) == (None, 2)
        torch.testing.assert_close(runners[0](*inputs), runners[1](*inputs))
        name = compiled_kernel[0]
        first = (time_ms * 0.4,) * repeats
        second = (time_ms * 0.6,) * repeats
        baseline = (0.010,) * (repeats - 1) + (0.090,)
        return profiler.KernelCapture(
            (("relu",), (name, name)), (baseline, (time_ms,) * repeats), ((baseline,), (first, second)),
        )

    monkeypatch.setattr(diagnostics, "capture_kernel_plans", measure)
    _run(f"--backend={backend}", "--debug", str(tmp_path))
    output = capsys.readouterr().out
    report, = tmp_path.glob("*/report.json")
    data = json.loads(report.read_text())
    summary = data["run"]
    assert summary["metrics"]["数值校验"] == "通过"
    assert summary["calls_per_round"] == profiler.CALLS_PER_ROUND
    html = report.with_name("index.html").read_text()
    assert f"每轮 {profiler.CALLS_PER_ROUND} 次" in html
    assert "10.000 µs" in output and ratio in output and change in output
    assert ratio in html and change in html
    log = report.with_name("run.log").read_text()
    assert data["log"] == log and ratio in log and compiled_kernel[0] in log
    assert 'href="run.log"' in html and 'id="log"' in html
    part, = data["partitions"].values()
    version, = part["versions"]
    rows = summary["timings"]["TileLang"]["kernels"]
    assert [r["anchor"] for r in rows] == [f"{version['directory']}-{i}" for i in (1, 2)]
    assert rows[0]["fx"] != rows[1]["fx"]
    assert [entry["median_us"] for entry in version["launches"]] == pytest.approx([400 * time_ms, 600 * time_ms])


def test_unmatched_sequence_has_no_speedup_or_guessed_mapping(compiled_kernel, monkeypatch, tmp_path):
    different = profiler.KernelCapture((("relu",), ("extra", "extra")), ((0.010,), (0.010,)))
    monkeypatch.setattr(diagnostics, "capture_kernel_plans", lambda *args, **kwargs: different)
    _run("--backend=tilelang", "--debug", str(tmp_path))
    report, = tmp_path.glob("*/report.json")
    data = json.loads(report.read_text())
    assert "speedup" not in data["run"] and data["run"]["timing_error"]
    part, = data["partitions"].values()
    assert all("median_us" not in row for row in part["versions"][0]["launches"])
