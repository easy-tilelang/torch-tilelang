"""Debug sessions must not change execution or guess launch ownership."""

import json
from html import escape
from pathlib import Path

import pytest
import torch

from torch_tilelang import GraphConfig
from torch_tilelang.compat import profiler
from torch_tilelang.compat.tilelang import named_primfunc, resolve_graph_context
from torch_tilelang.debug import session
from torch_tilelang.frontend import UnsupportedGraphError
from tests.unit._helpers import _cpu_backend, _cpu_kernel_compiler, _require_native_ascend, _trace


def _compiler(func, config):
    assert config.debug is False
    kernel = _cpu_kernel_compiler(func, config)
    kernel.prim_func = named_primfunc(func, config)
    return kernel


def _load(run):
    path = Path(run.graph_report.debug_report_path)
    assert path.name == "index.html" and path.is_file()
    return path.parent, json.loads(path.with_name("report.json").read_text())


def _debug_relu_pair(tmp_path, backend="tilelang"):
    def fn(x):
        return x.relu().relu()

    x = torch.tensor([-1.0, 2.0])
    compiled = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False, options={"debug": str(tmp_path)})
    torch.testing.assert_close(compiled(x), fn(x))
    report, = tmp_path.glob("*/report.json")
    return report.parent, json.loads(report.read_text())


def test_cpu_fallback_never_reports_a_speedup(capsys, tmp_path):
    _require_native_ascend()
    _, data = _debug_relu_pair(tmp_path)
    assert "加速比" not in capsys.readouterr().out
    assert "requires NPU tensors" in data["run"]["timing_error"]
    assert "speedup" not in data["run"]


def test_model_report_publishes_tensor_metrics_as_text(tmp_path):
    from torch_tilelang.debug import model_report

    _require_native_ascend()
    with model_report("CPU") as metrics:
        compiled = torch.compile(lambda x: x.relu(), backend="tilelang", fullgraph=True, options={"debug": str(tmp_path)})
        score = compiled(torch.tensor([-1.0, 2.0])).sum()
        metrics["score <1>"] = score
        metrics["label"] = "<b>A & B</b>"

    directory, = tmp_path.glob("run-*")
    summary = json.loads((directory / "run.json").read_text())
    assert summary["graph_count"] == 1
    assert summary["metrics"] == {"score <1>": str(score), "label": "<b>A & B</b>"}
    page = (directory / "graphs.html").read_text()
    assert "score &lt;1&gt;" in page and str(score) in page
    assert "&lt;b&gt;A &amp; B&lt;/b&gt;" in page and "<b>A & B</b>" not in page
    assert f'href="{directory.name}/graphs.html"' in (tmp_path / "graphs.html").read_text()


@pytest.mark.parametrize("mismatch", [False, True], ids=["unavailable", "unmatched-launches"])
def test_failed_profiling_preserves_ir_without_guessing_timings(monkeypatch, tmp_path, mismatch):
    _cpu_backend(monkeypatch, compiler=_compiler)
    if mismatch:
        different = profiler.KernelCapture((("relu",), ("extra", "extra")), ((0.010,), (0.010,)))
        monkeypatch.setattr(session, "capture_kernel_plans", lambda *args, **kwargs: different)
    root, data = _debug_relu_pair(tmp_path)
    reason = "do not match" if mismatch else "NPU measurement unavailable"
    assert reason in data["run"]["timing_error"] and "speedup" not in data["run"]
    part, = data["partitions"].values()
    launches = part["versions"][0]["launches"]
    assert len(launches) == 2
    for launch in launches:
        assert (root / launch["tir"]).is_file()
        assert "median_us" not in launch


@pytest.mark.parametrize("backend, time_ms, ratio, change", [
    ("tilelang", 0.005, "2.000×", "-50.00%"),
    ("tilelang", 0.015, "0.667×", "+50.00%"),
], ids=["faster", "slower"])
def test_debug_report_matches_terminal_and_preserves_duplicate_launches(
    backend, time_ms, ratio, change, tmp_path, monkeypatch, capsys,
):
    def measure(runners, inputs, device, repeats, *, raw):
        assert raw and repeats == 7
        assert tuple(r.kernel_count for r in runners) == (None, 2)
        torch.testing.assert_close(runners[0](*inputs), runners[1](*inputs))
        name = runners[1].kernel_reports[0].name
        first = (time_ms * 0.4,) * repeats
        second = (time_ms * 0.6,) * repeats
        baseline = (0.010,) * (repeats - 1) + (0.090,)
        return profiler.KernelCapture(
            (("relu",), (name, name)), (baseline, (time_ms,) * repeats), ((baseline,), (first, second)),
        )

    _cpu_backend(monkeypatch, compiler=_compiler)
    monkeypatch.setattr(session, "capture_kernel_plans", measure)
    root, data = _debug_relu_pair(tmp_path, backend)
    output = capsys.readouterr().out
    summary = data["run"]
    assert summary["metrics"]["数值校验"] == "通过"
    assert summary["calls_per_round"] == profiler.CALLS_PER_ROUND
    html = (root / "index.html").read_text()
    assert f"每轮 {profiler.CALLS_PER_ROUND} 次" in html
    assert "10.000 µs" in output and ratio in output and change in output
    assert ratio in html and change in html
    log = (root / "run.log").read_text()
    assert data["log"] == log and ratio in log
    warning = summary["timing_warning"]
    assert "Eager 10.000–90.000 µs" in warning
    assert warning in output and warning in log and warning in html
    assert 'href="run.log"' in html and 'id="log"' in html
    part, = data["partitions"].values()
    version, = part["versions"]
    rows = summary["timings"]["TileLang"]["kernels"]
    assert rows[0]["name"] == rows[1]["name"] and rows[0]["name"] in log
    assert [r["anchor"] for r in rows] == [f"{version['directory']}-{i}" for i in (1, 2)]
    assert rows[0]["fx"] != rows[1]["fx"]
    assert [entry["median_us"] for entry in version["launches"]] == pytest.approx([400 * time_ms, 600 * time_ms])


def test_zero_kernel_plan_records_selected_ir_without_timing(tmp_path, monkeypatch):
    gm = torch.fx.symbolic_trace(lambda x: x.to(x.relu().dtype))
    x = torch.randn(2, 3)
    run = _cpu_backend(monkeypatch, config=GraphConfig(debug=str(tmp_path)))(gm, (x,))
    assert run(x) is x
    root, data = _load(run)
    part, = data["partitions"].values()
    version, = part["versions"]
    assert version["selected_plan"] == version["plans"][0]["id"]
    assert (root / version["files"]["selected"]).is_file()
    assert not version["launches"] and not version["warnings"] and "device" not in version
    assert data["run"]["timing_error"] and "speedup" not in data["run"]


def test_debug_compares_once_per_plan_and_keeps_user_call_counts(tmp_path, monkeypatch):
    measured = []

    def measure(runners, inputs, device, repeats, *, raw):
        assert raw
        reference, selected = runners
        measured.append(inputs[0].numel())
        torch.testing.assert_close(selected(*inputs), reference(*inputs))
        name = selected.kernel_reports[0].name
        eager, compiled = (0.004,) * repeats, (0.002,) * repeats
        return profiler.KernelCapture((("relu",), (name,)), (eager, compiled), ((eager,), (compiled,)))

    monkeypatch.setattr(session, "capture_kernel_plans", measure)
    gm = torch.fx.symbolic_trace(lambda x: torch.relu(x))
    backend = _cpu_backend(monkeypatch, compiler=_compiler)
    run = backend(gm, (torch.randn(4),), options={"debug": str(tmp_path)})
    for size in (4, 4, 8, 4):
        x = torch.randn(size)
        torch.testing.assert_close(run(x), gm(x))
    assert measured == [4, 8]
    assert run.graph_report.partitions[0].compiled_calls == 4
    root, data = _load(run)
    assert data["run"]["speedup"] == 2.0
    assert "timing_warning" not in data["run"]
    assert data["log"] == (root / "run.log").read_text()
    versions = next(iter(data["partitions"].values()))["versions"]
    assert [v["launches"][0]["median_us"] for v in versions] == [2.0, 2.0]
    assert data["run"]["timings"]["TileLang"]["kernels"][0]["anchor"] == versions[-1]["directory"] + "-1"

    # A later execution on unsupported inputs cannot inherit the old speedup.
    x = torch.arange(8)
    torch.testing.assert_close(run(x), gm(x))
    _, data = _load(run)
    assert measured == [4, 8] and run.graph_report.partitions[0].fallback_calls == 1
    assert "speedup" not in data["run"] and "int64" in data["run"]["timing_error"]


def test_debug_boundaries_and_repeated_calls(tmp_path, monkeypatch):
    monkeypatch.setattr(session, "capture_kernel_plans", lambda *a, **kw: pytest.fail("native graph replayed"))
    config = GraphConfig(debug=str(tmp_path))
    x = torch.randn(4)
    gm = _trace(lambda x: torch.relu(torch.sin(torch.relu(torch.relu(x)))), x)
    next(iter(gm.graph.nodes)).meta["stack_trace"] = "<script>bad()</script>"
    run = _cpu_backend(monkeypatch, config=config, compiler=_compiler)(gm, (x,))
    for size in (4, 4, 8):
        x = torch.randn(size)
        torch.testing.assert_close(run(x), gm(x))
    root, data = _load(run)
    assert data["config"]["target"]
    assert data["config"]["compare_native"] is False
    assert data["device_summary"]["total"] is None
    assert all("unavailable" in row["reason"] for row in data["device_summary"]["partitions"].values())
    assert "execution_backend" not in data["config"]
    assert len(data["partitions"]) == 2
    assert data["native_nodes"][0]["name"] == "sin" and data["native_nodes"][0]["reason"]
    assert data["run"]["timing_error"] == data["native_nodes"][0]["reason"]
    calls = []
    for part in data["partitions"].values():
        assert len(part["versions"]) == 2
        for version in part["versions"]:
            assert not version["warnings"] and not version["unmapped"]
            for launch in version["launches"]:
                assert launch["kernel"]["kernel_id"] in (root / launch["tir"]).read_text()
        calls.extend(part["versions"][0]["launches"])
    assert sorted(c["fx"] for c in calls) == [["relu"], ["relu_1"], ["relu_2"]]
    assert len({c["kernel"]["name"] for c in calls}) == 1
    html = (root / "index.html").read_text()
    assert "&lt;script&gt;bad()" in html and "<script>bad()" not in html


@pytest.mark.parametrize(("target", "suffix"), [("ascendc", ".asc"), ("pto", ".py")])
def test_device_source_saved_per_launch(tmp_path, monkeypatch, target, suffix):
    source = "// device code <script>text()</script>\n" if target == "ascendc" else "import pto\n"

    def compiler(func, config):
        kernel = _compiler(func, config)
        kernel.backend_context = resolve_graph_context(config)
        kernel.get_kernel_source = lambda: source
        return kernel

    gm = torch.fx.symbolic_trace(lambda x: torch.relu(torch.relu(x)))
    x = torch.randn(4)
    config = GraphConfig(target=target, debug=str(tmp_path))
    run = _cpu_backend(monkeypatch, config=config, compiler=compiler)(gm, (x,))
    torch.testing.assert_close(run(x), gm(x))
    root, data = _load(run)
    part, = data["partitions"].values()
    version, = part["versions"]
    first, second = version["launches"]
    assert first["kernel"] == second["kernel"] and first["source"] != second["source"]
    html = (root / "index.html").read_text()
    assert escape(source) in html and "<script>text()" not in html
    for launch in version["launches"]:
        path = root / launch["source"]
        assert path.suffix == suffix and path.parent == root / version["directory"]
        assert path.read_text() == launch["source_text"] == source
        assert launch["source"] in html
        assert (root / launch["tir"]).is_file()


def test_missing_device_source_preserves_tir_and_other_launches(tmp_path, monkeypatch):
    def compiler(func, config):
        kernel = _compiler(func, config)

        def source():
            if str(func.attrs["global_symbol"]).startswith("add"):
                raise OSError("device source missing from cache")
            return "  " if str(func.attrs["global_symbol"]).startswith("relu") else "device code"

        kernel.get_kernel_source = source
        return kernel

    gm = torch.fx.symbolic_trace(lambda x: torch.relu(x + 1) * x)
    x = torch.randn(4)
    run = _cpu_backend(monkeypatch, config=GraphConfig(debug=str(tmp_path)), compiler=compiler)(gm, (x,))
    torch.testing.assert_close(run(x), gm(x))
    root, data = _load(run)
    part, = data["partitions"].values()
    version, = part["versions"]
    missing, empty, saved = version["launches"]
    assert "missing from cache" in missing["source_error"] and "source" not in missing
    assert "empty" in empty["source_error"] and "source" not in empty
    assert (root / saved["source"]).read_text() == "device code"
    assert all((root / launch["tir"]).is_file() for launch in version["launches"])
    assert "missing from cache" in (root / "index.html").read_text()


def test_projection_owns_its_launch_and_preserves_explicit_view(tmp_path, monkeypatch):
    def project(x, weight):
        out = torch.nn.functional.linear(x, weight)
        return out, out.view(-1)

    def compiler(func, config):
        def kernel(x, weight, out):
            out.copy_(torch.nn.functional.linear(x, weight))

        kernel.prim_func = named_primfunc(func, config)
        return kernel

    args = torch.randn(2, 3, 7), torch.randn(5, 7)
    gm = _trace(project, *args)
    config = GraphConfig(debug=str(tmp_path))
    run = _cpu_backend(monkeypatch, config=config, compiler=compiler)(gm, args)
    with torch.no_grad():
        out, flat = run(*args)
        torch.testing.assert_close((out, flat), project(*args), check_stride=True)
        assert not out._is_view() and flat._base is out
        out.detach_()
        flat[0] = 123
        assert out[0, 0, 0] == 123
    _, data = _load(run)
    part, = data["partitions"].values()
    version, = part["versions"]
    launch, = version["launches"]
    assert launch["primitive"] == "linear_nt" and launch["fx"] == ["linear"]
    assert version["plans"][0]["operations"][0]["fx"] == ["linear"]
    assert version["views"] == ["view"]
    assert not version["warnings"] and not version["unmapped"]


def test_debug_disabled_or_unwritable(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(session, "capture_kernel_plans", lambda *a, **kw: pytest.fail("unexpected profiling"))
    gm = torch.fx.symbolic_trace(lambda x: torch.relu(x))
    x = torch.randn(4)
    run = _cpu_backend(monkeypatch)(gm, (x,))
    torch.testing.assert_close(run(x), gm(x))
    assert not list(tmp_path.iterdir()) and run.graph_report.debug_report_path is None
    file = tmp_path / "file"
    file.touch()
    config = GraphConfig(debug=str(file))
    run = _cpu_backend(monkeypatch, config=config)(gm, (x,))
    torch.testing.assert_close(run(x), gm(x))
    assert run.graph_report.debug_report_path is None


def test_debug_fallback_and_new_graph(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    backend = _cpu_backend(monkeypatch, config=GraphConfig(debug=True))
    gm = torch.fx.symbolic_trace(lambda x: x + 1)
    x = torch.arange(5)
    # A partition planned for floating inputs can receive a different signature.
    run = backend(gm, (x.float(),))
    torch.testing.assert_close(run(x), gm(x))
    root, report = _load(run)
    assert root.parent == tmp_path / "torch_tilelang_debug"
    version = next(iter(report["partitions"].values()))["versions"][0]
    assert "int64" in version["events"][-1]["fallback"]
    assert not version["launches"]
    other = backend(gm, (x,))
    root2, report2 = _load(other)
    assert root2 != root and report2["fallback_reason"]
    native, = report2["native_nodes"]
    assert "int64" in native["reason"]


def test_actual_fusion_dag_maps_all_inputs(tmp_path, monkeypatch):
    def compiler(func, config):
        if not str(func.attrs["global_symbol"]).startswith("fused"):
            return _compiler(func, config)

        def kernel(x, y, out):
            out.copy_(torch.relu(x + y) * y)

        kernel.prim_func = named_primfunc(func, config)
        kernel.get_kernel_source = lambda: "selected fused kernel"
        return kernel

    def measure(runners, args, device, repeats):
        return [(runner.kernel_count * 0.001,) * repeats for runner in runners]

    monkeypatch.setattr(profiler, "measure_kernel_plans", measure)
    config = GraphConfig(debug=str(tmp_path))
    gm = torch.fx.symbolic_trace(lambda x, y: torch.relu(x + y) * y)
    args = (torch.randn(8), torch.randn(8))
    run = _cpu_backend(monkeypatch, config=config, compiler=compiler)(gm, args)
    torch.testing.assert_close(run(*args), gm(*args))
    root, data = _load(run)
    version = next(iter(data["partitions"].values()))["versions"][0]
    assert version["strategy"] == "FuseOps + FuseTIR"
    files = version["files"]
    assert (root / files["baseline"]).is_file()
    assert (root / files["baseline_ir"]).read_text().count("@T.prim_func") == 3
    assert (root / files["lowered"]).read_text().count("@T.prim_func") == 1
    assert (root / version["launches"][0]["source"]).read_text() == "selected fused kernel"
    assert data["device_summary"]["total"] == dict(
        baseline_kernels=3, selected_kernels=1, baseline_us=3.0, selected_us=1.0, speedup=3.0,
    )
    assert version["device"]["baseline_device_ms"] == [0.003] * 3
    assert not version["warnings"]
    assert version["launches"][0]["fx"] == ["add", "relu", "mul"]


def test_failure_preserves_attempted_primitive_and_exception(tmp_path, monkeypatch):
    def reject(func, cfg):
        raise UnsupportedGraphError("forced schedule failure")

    config = GraphConfig(debug=str(tmp_path))
    gm = torch.fx.symbolic_trace(lambda x: torch.relu(x))
    x = torch.randn(4)
    run = _cpu_backend(monkeypatch, config=config, compiler=reject)(gm, (x,))
    with pytest.raises(UnsupportedGraphError, match="forced schedule failure"):
        run(x)
    root, report = _load(run)
    version = next(iter(report["partitions"].values()))["versions"][0]
    assert "forced schedule failure" in version["error"]
    plan, = version["plans"]
    assert plan["failed_primitive"] == "relu"
    assert plan["operations"] == [dict(primitive="relu", fx=["relu"])]
    assert (root / plan["ir"]).is_file()


def test_cache_key_is_independent_of_debug():
    from tilelang import tvm
    from torch_tilelang.autotune import LoweredPlan, Schedule, _key

    def key(setting):
        cfg = GraphConfig(debug=setting)
        plan = LoweredPlan(tvm.IRModule(), cfg, Schedule(4, 32, 128, 4))
        return _key(plan, (torch.ones(3),))

    assert key(True) == key(False) == key("custom")


def test_graph_identity_uses_structure_and_inputs():
    from torch_tilelang.debug.identity import graph_digest

    x = torch.rand(4)
    gm = torch.fx.symbolic_trace(lambda x: torch.relu(x + 1))
    other = torch.fx.symbolic_trace(lambda y: torch.relu(y + 1))
    digest = graph_digest(gm, (x,))
    assert digest == graph_digest(other, (torch.rand(4),))
    assert digest != graph_digest(other, (torch.rand(8),))
    assert digest != graph_digest(other, (x.double(),))
    assert digest != graph_digest(torch.fx.symbolic_trace(lambda x: torch.relu(x + 2)), (x,))
    assert digest != graph_digest(torch.fx.symbolic_trace(lambda x: torch.relu(x) + 1), (x,))


def test_graph_index_and_lookup(tmp_path, monkeypatch, capsys):
    from torch_tilelang.lookup import main

    backend = _cpu_backend(monkeypatch, config=GraphConfig(debug=str(tmp_path)), compiler=_compiler)
    x = torch.randn(4)
    gm = torch.fx.symbolic_trace(lambda x: torch.relu(x))
    next(iter(gm.graph.nodes)).meta["nn_module_stack"] = {"root": ("L['self']", "tests.Example")}
    broken = tmp_path / "graph-broken"
    broken.mkdir()
    (broken / "summary.json").write_text("{")
    run = backend(gm, (x,))
    run(x)
    path, data = _load(run)
    graph_hash = data["graph_hash"]
    assert graph_hash == data["graph_digest"][:8] and graph_hash in path.name
    assert path.name.startswith("graph-Example-")
    assert "../graphs.html" in (path / "index.html").read_text()
    again = backend(gm, (x,))
    again(x)
    second, report = _load(again)
    assert second.name.startswith("graph-Example-")
    assert second != path and report["graph_hash"] == graph_hash
    version = next(iter(data["partitions"].values()))["versions"][0]
    launch = version["launches"][0]
    html = (tmp_path / "graphs.html").read_text()
    assert f'href="{path.name}/index.html">调试报告</a>' in html
    assert f'{path.name}/index.html#{version["directory"]}-1' in html
    assert f'{second.name}/{launch["tir"]}' in html
    assert "graph-broken" not in html
    capsys.readouterr()
    for key in (launch["kernel"]["kernel_id"].upper(), launch["kernel"]["name"], graph_hash):
        assert main([key, "--root", str(tmp_path)]) == 0
        output = capsys.readouterr().out
        assert str(path / "original.fx.py") in output and str(second / launch["tir"]) in output
        assert "FX: relu" in output
    assert main(["no-such-kernel", "--root", str(tmp_path)]) == 1


@pytest.fixture
def native_backend(tmp_path, monkeypatch):
    from torch_tilelang import candidates
    from torch_tilelang.fusion import compare_native

    original_capture = profiler.capture_kernel_plans

    def capture(plans, args, device, repeats, **kwargs):
        if plans[-1].kernel_count is not None:
            return original_capture(plans, args, device, repeats, **kwargs)
        torch.testing.assert_close(plans[0](*args), plans[1](*args))
        names = (("first", "second"), ("native_activation", "native_activation"))
        return profiler.KernelCapture(names, ((0.004,) * repeats, (0.002,) * repeats))

    def choose(original, selected, args, config, *, reference, **kwargs):
        # Exercise the real native selection path on CPU for the first region.
        if selected.kernel_count == 2:
            compare_native(selected, reference, args, args[0].device)
        return selected

    monkeypatch.setattr(profiler, "capture_kernel_plans", capture)
    monkeypatch.setattr(candidates, "profile_rewrites", choose)
    cfg = GraphConfig(debug=str(tmp_path), compare_native=True)
    return _cpu_backend(monkeypatch, config=cfg, compiler=_compiler)


def test_native_winner_keeps_selection_evidence_without_tilelang_speedup(native_backend, monkeypatch):
    monkeypatch.setattr(session, "capture_kernel_plans", lambda *a, **kw: pytest.fail("native winner replayed"))
    gm = torch.fx.symbolic_trace(lambda x: x.relu().relu())
    x = torch.randn(8)
    run = native_backend(gm, (x,))
    torch.testing.assert_close(run(x), gm(x))
    _, data = _load(run)
    assert data["run"]["backend"] == "Torch"
    assert "Torch" in data["run"]["timing_error"] and "speedup" not in data["run"]
    assert data["device_summary"]["total"]["selected_us"] == 2.0
    assert run.graph_report.partitions[0].native_calls == 1


def test_input_view_override_excludes_debug_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(session, "capture_kernel_plans", lambda *a, **kw: pytest.fail("custom input replayed"))
    x = torch.randn(8)
    x.view = lambda *args: pytest.fail("unexpected view")
    gm = torch.fx.symbolic_trace(lambda x: x.relu())
    config = GraphConfig(debug=str(tmp_path))
    run = _cpu_backend(monkeypatch, config=config, compiler=_compiler)(gm, (x,))
    torch.testing.assert_close(run(x), gm(x))
    _, data = _load(run)
    assert run.graph_report.partitions[0].compiled_calls == 1
    assert "自定义张量" in data["run"]["timing_error"] and "speedup" not in data["run"]


def test_native_launches_keep_order_and_partition_scope(native_backend, tmp_path, capsys):
    from torch_tilelang.lookup import main

    x = torch.randn(8)
    gm = _trace(lambda x: x.relu().relu().sin().relu(), x)
    next(n for n in gm.graph.nodes if n.name == "relu").meta["nn_module_stack"] = {"root": ("block", "Activation")}
    run = native_backend(gm, (x,))
    torch.testing.assert_close(run(x), gm(x))
    path, data = _load(run)
    assert data["config"]["compare_native"] is True
    native, compiled = run.graph_report.partitions
    assert native.native_calls == compiled.compiled_calls == 1
    version, = data["partitions"][native.name]["versions"]
    assert not version["warnings"] and version["native_kernels"] == 2
    assert all(not launch["fx"] for launch in version["launches"])
    first, second, last = json.loads((path / "summary.json").read_text())["rows"]
    assert first["kernel"] == second["kernel"] == "native_activation"
    assert last["partition"] == compiled.name and last["tir"]
    assert "最终调用 · 3" in (tmp_path / "graphs.html").read_text()
    html = (path / "index.html").read_text()
    for row in (first, second):
        assert not row["kernel_id"] and not row["tir"]
        assert f'id="{row["anchor"]}"' in html
    assert first["anchor"] != second["anchor"]
    assert 'data-scope="relu block relu_1' in html
    assert f'href="#{version["directory"]}">Torch 原生分区' in html
    for key in ("native_activation", "relu_1", "block", native.name):
        assert main([key, "--root", str(tmp_path)]) == 0
        output = capsys.readouterr().out
        assert output.count("native_activation") == 2 and "所属分区 · relu, relu_1" in output
        assert "TIR:" not in output


def test_debug_times_only_unmeasured_plans_and_does_not_count_old_shapes(tmp_path, monkeypatch):
    calls = []

    def measure(runners, inputs, device, repeats):
        size = inputs[0].numel()
        calls.append((len(runners), size))
        return [(size / 1000,) * repeats]

    monkeypatch.setattr(profiler, "measure_kernel_plans", measure)
    x = torch.randn(4)
    gm = _trace(lambda x: torch.relu(torch.sin(torch.relu(x))), x)
    backend = _cpu_backend(monkeypatch, compiler=_compiler)
    plain = backend(gm, (x,))
    torch.testing.assert_close(plain(x), gm(x))
    assert calls == []
    run = backend(gm, (x,), options={"debug": str(tmp_path)})
    for size in (4, 4, 8):
        x = torch.randn(size)
        torch.testing.assert_close(run(x), gm(x))
    assert calls == [(1, 4), (1, 4), (1, 8), (1, 8)]
    root, data = _load(run)
    assert data["device_summary"]["total"] == dict(
        baseline_kernels=2, selected_kernels=2, baseline_us=16, selected_us=16, speedup=1,
    )
    assert "原始基线 μs" in (root / "index.html").read_text()


def test_debug_preserves_failure_during_supplemental_timing(tmp_path, monkeypatch):
    def measure(runners, inputs, device, repeats):
        if inputs[0].numel() == 4:
            return [(0.001,) * repeats]
        raise RuntimeError("device synchronization failed")

    monkeypatch.setattr(profiler, "measure_kernel_plans", measure)
    gm = torch.fx.symbolic_trace(lambda x: torch.relu(x))
    x = torch.randn(4)
    run = _cpu_backend(monkeypatch, config=GraphConfig(debug=str(tmp_path)), compiler=_compiler)(gm, (x,))
    torch.testing.assert_close(run(x), gm(x))
    with pytest.raises(RuntimeError, match="device synchronization failed"):
        run(torch.randn(8))

    root, data = _load(run)
    (name, part), = data["partitions"].items()
    previous, failed = part["versions"]
    assert "device" in previous and "device" not in failed
    assert "device synchronization failed" in failed["error"]
    assert data["device_summary"]["partitions"][name]["reason"] == failed["error"]
    assert data["device_summary"]["total"] is None
    assert failed["error"] in (root / "index.html").read_text()


def test_debug_preserves_original_baseline_across_rewrites(tmp_path, monkeypatch):
    from torch_tilelang import candidates
    from torch_tilelang.fusion import select_fusion

    def compiler(func, cfg):
        if not str(func.attrs["global_symbol"]).startswith("fused"):
            return _compiler(func, cfg)
        return lambda x, y, out: out.copy_(torch.relu(x + y))

    def rewrite(original, selected, args, config, *, comparison, **kwargs):
        first = comparison.finish(args)
        assert first.fusion_decision.accepted
        # A cached schedule can lose once and win when retimed in the search.
        from copy import copy

        candidate = copy(first.runner)
        assert not select_fusion(first.runner, candidate, args, reference=original).fusion_decision.accepted
        return select_fusion(first.runner, candidate, args, reference=original)

    samples = iter([(10., 7.), (7., 8.), (7., 4.)])
    monkeypatch.setattr(candidates, "profile_rewrites", rewrite)
    monkeypatch.setattr(profiler, "measure_kernel_plans", lambda *args: [(t,) * 3 for t in next(samples)])
    gm = torch.fx.symbolic_trace(lambda x, y: torch.relu(x + y))
    args = (torch.randn(4), torch.randn(4))
    run = _cpu_backend(monkeypatch, config=GraphConfig(debug=str(tmp_path)), compiler=compiler)(gm, args)
    torch.testing.assert_close(run(*args), gm(*args))
    _, data = _load(run)
    assert data["device_summary"]["total"]["speedup"] == 2.5


def test_model_report_groups_graphs_without_extra_replay(tmp_path, monkeypatch, capsys):
    from torch_tilelang.debug import model_report

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected supplemental profiling")

    monkeypatch.setattr(profiler, "measure_kernel_plans", unexpected)
    monkeypatch.setattr(session, "capture_kernel_plans", unexpected)
    backend = _cpu_backend(monkeypatch, config=GraphConfig(debug=str(tmp_path)), compiler=_compiler)
    x = torch.randn(4)
    single = _trace(lambda x: x.relu(), x)
    mixed = _trace(lambda x: x.relu().sin().relu(), x)
    with model_report("Inference") as metrics:
        metrics["batch"] = "1"
        run = backend(single, (x,))
        other = backend(mixed, (x,))
        for size in (4, 8, 4):
            x = torch.randn(size)
            torch.testing.assert_close(run(x), single(x))
            torch.testing.assert_close(other(x), mixed(x))
        assert not list(tmp_path.rglob("report.json"))
    directory, = tmp_path.glob("run-*")
    page = directory / "graphs.html"
    assert page.is_file() and capsys.readouterr().out.strip().endswith(str(page))
    summary = json.loads((directory / "run.json").read_text())
    assert (summary["graph_count"], summary["partition_count"]) == (2, 3)
    assert summary["metrics"] == {"batch": "1"}
    for fn in (run, other):
        path, data = _load(fn)
        assert path.parent == directory
        assert "timings" not in data["run"] and "timing_error" not in data["run"]
        assert data["device_summary"]["total"] is None
        assert all("跳过补测" in v["reason"] for v in data["device_summary"]["partitions"].values())
        assert all(len(p["versions"]) == 2 for p in data["partitions"].values())

    # Specializing a still-live callable must not mutate this completed run.
    x = torch.randn(16)
    torch.testing.assert_close(other(x), mixed(x))
    assert _load(other)[1] == data
    assert len(list(path.glob("tilelang_partition_*-*"))) == 4


def test_model_report_keeps_selection_samples_without_partial_total(native_backend, monkeypatch):
    from torch_tilelang.debug import model_report

    monkeypatch.setattr(profiler, "measure_kernel_plans", lambda *a, **kw: pytest.fail("unnecessary replay"))
    x = torch.randn(8)
    gm = _trace(lambda x: x.relu().relu().sin().relu(), x)
    with model_report("Selection"):
        run = native_backend(gm, (x,))
        torch.testing.assert_close(run(x), gm(x))
    _, data = _load(run)
    native, unmeasured = data["device_summary"]["partitions"].values()
    assert native["selected_us"] == 2.0 and native["speedup"] == 2
    assert "跳过补测" in unmeasured["reason"]
    assert data["device_summary"]["total"] is None


def test_model_report_flushes_on_failure_and_restores_ordinary_debug(tmp_path, monkeypatch):
    from torch_tilelang.debug import model_report

    def reject(func, cfg):
        raise UnsupportedGraphError("schedule failed")

    cfg = GraphConfig(debug=str(tmp_path))
    backend = _cpu_backend(monkeypatch, config=cfg, compiler=reject)
    x = torch.randn(4)
    gm = _trace(lambda x: x.relu(), x)
    with pytest.raises(UnsupportedGraphError, match="schedule failed"), model_report("Failed run"):
        failed = backend(gm, (x,))
        failed(x)
    directory, report = _load(failed)
    assert "schedule failed" in report["log"]
    assert "schedule failed" in (directory.parent / "run.json").read_text()

    native = backend(_trace(lambda x: torch.sin(x), x), (x,))
    assert _load(native)[0].parent == tmp_path


def test_ordinary_debug_publishes_all_new_partitions_in_one_save(tmp_path, monkeypatch):
    x = torch.randn(8)
    gm = _trace(lambda x: x.relu().sin().relu(), x)
    run = _cpu_backend(monkeypatch, config=GraphConfig(debug=str(tmp_path)), compiler=_compiler)(gm, (x,))
    saved = []
    original = session.DebugSession.save

    def save(self):
        saved.append([len(p["versions"]) for p in self.data["partitions"].values()])
        original(self)

    monkeypatch.setattr(session.DebugSession, "save", save)
    for size in (8, 8, 4):
        x = torch.randn(size)
        torch.testing.assert_close(run(x), gm(x))
    assert saved == [[1, 1], [2, 2]]
