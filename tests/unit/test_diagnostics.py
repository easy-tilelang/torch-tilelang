"""Compilation diagnostics must not change execution or guess launch ownership."""

import json
from html import escape
from pathlib import Path

import pytest
import torch
from torch.fx.passes.fake_tensor_prop import FakeTensorProp

from torch_tilelang import GraphConfig
from torch_tilelang.compat.tilelang import named_primfunc, resolve_graph_context
from torch_tilelang.frontend import UnsupportedGraphError
from tests.unit.test_runtime import _cpu_backend, _cpu_kernel_compiler


def _compiler(func, config):
    assert config.debug is False
    kernel = _cpu_kernel_compiler(func, config)
    kernel.prim_func = named_primfunc(func, config)
    return kernel


def _load(run):
    path = Path(run.graph_report.diagnostics_path)
    return path.parent, json.loads(path.with_name("report.json").read_text())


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
    from torch_tilelang.compat import profiler

    measured = []

    def measure(runners, inputs, device, repeats):
        reference, selected = runners
        measured.append(inputs[0].numel())
        torch.testing.assert_close(selected(*inputs), reference(*inputs))
        name = selected.kernel_reports[0].name
        eager = profiler.KernelTiming(("relu",), (0.004,) * repeats, ((0.004,) * repeats,))
        compiled = profiler.KernelTiming((name,), (0.002,) * repeats, ((0.002,) * repeats,))
        return eager, compiled

    monkeypatch.setattr(profiler, "benchmark_kernel_calls", measure)
    gm = torch.fx.symbolic_trace(lambda x: torch.relu(x))
    backend = _cpu_backend(monkeypatch, compiler=_compiler)
    run = backend(gm, (torch.randn(4),), options={"debug": str(tmp_path)})
    for size in (4, 4, 8):
        x = torch.randn(size)
        torch.testing.assert_close(run(x), gm(x))
    assert measured == [4, 8]
    assert run.graph_report.partitions[0].compiled_calls == 3
    root, data = _load(run)
    assert data["run"]["speedup"] == 2.0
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


def test_diagnostic_boundaries_and_repeated_calls(tmp_path, monkeypatch):
    from torch_tilelang.compat import profiler

    monkeypatch.setattr(profiler, "benchmark_kernel_calls", lambda *a, **kw: pytest.fail("native graph replayed"))
    config = GraphConfig(debug=str(tmp_path))
    gm = torch.fx.symbolic_trace(lambda x: torch.relu(torch.sin(torch.relu(torch.relu(x)))))
    x = torch.randn(4)
    FakeTensorProp(gm).propagate(x)
    next(iter(gm.graph.nodes)).meta["stack_trace"] = "<script>bad()</script>"
    run = _cpu_backend(monkeypatch, config=config, compiler=_compiler)(gm, (x,))
    for size in (4, 4, 8):
        x = torch.randn(size)
        torch.testing.assert_close(run(x), gm(x))
    root, data = _load(run)
    assert data["config"]["target"]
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
    gm = torch.fx.symbolic_trace(project)
    FakeTensorProp(gm).propagate(*args)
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


def test_diagnostics_disabled_or_unwritable(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    gm = torch.fx.symbolic_trace(lambda x: torch.relu(x))
    x = torch.randn(4)
    run = _cpu_backend(monkeypatch)(gm, (x,))
    torch.testing.assert_close(run(x), gm(x))
    assert not list(tmp_path.iterdir()) and run.graph_report.diagnostics_path is None
    file = tmp_path / "file"
    file.touch()
    config = GraphConfig(debug=str(file))
    run = _cpu_backend(monkeypatch, config=config)(gm, (x,))
    torch.testing.assert_close(run(x), gm(x))


def test_diagnostic_fallback_and_new_graph(tmp_path, monkeypatch):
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
    from torch_tilelang.compat import profiler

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


def test_cache_key_is_independent_of_diagnostics():
    from tilelang import tvm
    from torch_tilelang.autotune import LoweredPlan, Schedule, _key

    def key(setting):
        cfg = GraphConfig(debug=setting)
        plan = LoweredPlan(tvm.IRModule(), cfg, Schedule(4, 32, 128, 4))
        return _key(plan, (torch.ones(3),))

    assert key(True) == key(False) == key("custom")


def test_graph_identity_uses_structure_and_inputs():
    from torch_tilelang.diagnostic_identity import graph_digest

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


def test_debug_times_only_unmeasured_plans_and_does_not_count_old_shapes(tmp_path, monkeypatch):
    from torch_tilelang.compat import profiler

    calls = []

    def measure(runners, inputs, device, repeats):
        size = inputs[0].numel()
        calls.append((len(runners), size))
        return [(size / 1000,) * repeats]

    monkeypatch.setattr(profiler, "measure_kernel_plans", measure)
    gm = torch.fx.symbolic_trace(lambda x: torch.relu(torch.sin(torch.relu(x))))
    x = torch.randn(4)
    FakeTensorProp(gm).propagate(x)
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
    from torch_tilelang.compat import profiler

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
    from torch_tilelang.compat import profiler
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
