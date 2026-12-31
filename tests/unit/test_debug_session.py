"""Debugging a public graph must never add a user invocation."""

import json
from contextlib import nullcontext
from pathlib import Path

import pytest
import torch

from torch_tilelang import GraphConfig, make_backend
from torch_tilelang.debug import model_report
from torch_tilelang.compat.tilelang import named_primfunc
from tests.unit._helpers import _cpu_backend, _cpu_kernel_compiler


def compiler(fn, cfg):
    kernel = _cpu_kernel_compiler(fn, cfg)
    kernel.prim_func = named_primfunc(fn, cfg)
    kernel.get_kernel_source = lambda: "// device operation"
    return kernel


def report(run):
    index = Path(run.graph_report.debug_report_path)
    assert index.is_file() and index.name == "index.html"
    return index.parent, json.loads(index.with_name("report.json").read_text())


@pytest.mark.parametrize("enabled", [False, True])
def test_cpu_fallback_has_no_claim_of_speedup(tmp_path, enabled):
    config = GraphConfig(debug=str(tmp_path) if enabled else False)
    gm = torch.fx.symbolic_trace(lambda x: x.relu())
    x = torch.randn(4)
    run = make_backend(config)(gm, (x,))
    torch.testing.assert_close(run(x), gm(x))
    if enabled:
        _, data = report(run)
        assert "requires NPU tensors" in data["run"]["timing_error"]
        assert data["device_summary"]["selected_device_ms"] is None
    else:
        assert run.graph_report.debug_report_path is None and not list(tmp_path.iterdir())


@pytest.mark.parametrize("grouped", [False, True])
def test_debug_keeps_unrelated_index_and_publishes_report(tmp_path, grouped, capsys):
    page = tmp_path / "graphs.html"
    page.write_text("User report")
    gm = torch.fx.symbolic_trace(lambda x: x.sin())
    x = torch.ones(2)
    with pytest.warns(UserWarning, match="Refusing to overwrite unrelated"):
        with model_report("test") if grouped else nullcontext():
            run = make_backend(GraphConfig(debug=str(tmp_path)))(gm, (x,))
            torch.testing.assert_close(run(x), gm(x))
    assert page.read_text() == "User report"
    directory, _ = report(run)
    output = next(tmp_path.glob("run-*/graphs.html")) if grouped else directory / "index.html"
    assert output.is_file() and str(output) in capsys.readouterr().out


def test_calls_and_versions_are_distinct(tmp_path, monkeypatch):
    config = GraphConfig(debug=str(tmp_path))
    gm = torch.fx.symbolic_trace(lambda x: x.relu().relu())
    x = torch.randn(4)
    run = _cpu_backend(monkeypatch, config=config, compiler=compiler)(gm, (x,))
    for y in (x, -x, x[:2], x):
        torch.testing.assert_close(run(y), gm(y))
    root, data = report(run)
    assert run.graph_report.partitions[0].compiled_calls == 4
    (part,) = data["partitions"].values()
    assert len(part["versions"]) == 2
    assert part["current"] == 0
    assert data["status"][0]["compiled_calls"] == 4
    assert data["edges"] == [[0, 1]]
    assert [row["kernel"] for row in data["plan"]] == [row["kernel"] for row in part["versions"][0]["launches"]]
    assert data["selected_kernels"] == 2
    html = (root / "index.html").read_text()
    assert 'data-filter="compiled"' in html and "// device operation" in html
    assert "FX 依赖图" in html and 'href="#p-1"' in html
    assert "设备耗时 ↕" in html and "FX 节点 ↕" not in html
    assert html.count('title="未单独采集">—') == 2 and '<span class="meter ' not in html
    # Each launch and its nested code blocks must have independent controls.
    assert "<details" not in html and "<summary" not in html
    assert html.count('<button type="button" class="toggle grid">') == 2
    assert html.count('<div class="source"><button type="button" class="toggle">') == 5
    for version in part["versions"]:
        assert not version["warnings"]
        assert len(version["launches"]) == 2
        for row in version["launches"]:
            assert (root / row["tir"]).stat().st_size
            assert (root / row["source"]).read_text() == "// device operation"
        assert (root / version["folder"] / "baseline.py").exists()
    assert (root / "run.log").is_file()


def test_model_report_groups_distinct_runs_even_on_error(tmp_path, monkeypatch):
    gm = torch.fx.symbolic_trace(lambda x: x.relu())
    x = torch.randn(4)
    backend = _cpu_backend(monkeypatch, config=GraphConfig(debug=str(tmp_path)), compiler=compiler)
    with pytest.raises(RuntimeError, match="stopped"):
        with model_report("two calls") as metrics:
            metrics["NPU"] = "test"
            for _ in range(2):
                backend(gm, [x])(x)
            raise RuntimeError("stopped")
    (summary,) = tmp_path.glob("run-*/run.json")
    data = json.loads(summary.read_text())
    assert data["metrics"] == {"NPU": "test"} and data["graph_count"] == 2 and data["error"] == "stopped"
    assert len({g["directory"] for g in data["graphs"]}) == 2
    assert "stopped" in summary.with_name("graphs.html").read_text()
    assert f"{summary.parent.name}/run.json" in (tmp_path / "graphs.html").read_text()
    for graph in data["graphs"]:
        page = tmp_path / graph["directory"] / "index.html"
        assert f"../{summary.parent.name}/graphs.html" in page.read_text()


def test_hooks_are_not_replayed_for_debug(tmp_path):
    gm = torch.fx.symbolic_trace(lambda x: x.relu())
    calls = []
    gm.register_forward_hook(lambda *args: calls.append(args[0]))
    x = torch.randn(4)
    run = make_backend(GraphConfig(debug=str(tmp_path)))(gm, (x,))
    torch.testing.assert_close(run(x), x.relu())
    _, data = report(run)
    assert data["run"]["timings"] is None and calls == [gm]
    assert "hooks" in data["fallback"]


def test_model_report_without_graph_does_not_publish(tmp_path):
    with model_report("empty"):
        pass
    assert not list(tmp_path.iterdir())


def test_model_report_uses_final_counts_and_prints_one_default_path(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    gm = torch.fx.symbolic_trace(lambda x: x.relu().sin().relu())
    x = torch.randn(4)
    backend = _cpu_backend(monkeypatch, config=GraphConfig(debug=True), compiler=compiler)
    with model_report("多次执行"):
        run = backend(gm, (x,))
        for value in (x, -x):
            torch.testing.assert_close(run(value), gm(value))
    page = Path(run.graph_report.debug_report_path)
    data = json.loads(page.with_name("report.json").read_text())
    assert [p["kind"] for p in data["plan"]] == ["compiled", "native", "compiled"]
    assert data["edges"] == [[0, 1], [1, 2]]
    assert data["calls"] == {"compiled": 4, "native": 0, "fallback": 0}
    assert data["selected_kernels"] == 2 and data["native_count"] == 1
    assert all(p.get("ms") is None for p in data["plan"])
    root = tmp_path / "torch_tilelang_debug"
    (path,) = root.glob("run-*/graphs.html")
    out = capsys.readouterr().out
    assert str(path) in out and out.count(".html") == 1
    assert "最终调用 · 2" in path.read_text()
    assert (root / "graphs.html").is_file()
