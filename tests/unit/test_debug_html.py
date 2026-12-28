"""User-provided graph names, source code and metrics are untrusted text."""

import pytest

from torch_tilelang.debug.render import detail, index


@pytest.mark.parametrize("payload", ["<script>bad()</script>", "</pre><script>bad()</script>", "<img onerror=bad>"])
def test_escaped_text_and_no_invented_speedup(tmp_path, payload):
    raw = dict(status=[], native_nodes=[dict(name=payload, reason=payload)], run={"timings": None}, fx=payload, graph_hash="abc")
    html = detail(raw)
    assert payload not in html and "&lt;" in html and "×" not in html
    index(tmp_path, [], payload, {"user": payload})
    assert payload not in (tmp_path / "graphs.html").read_text()


def test_latency_uses_median_of_invocations():
    raw = dict(
        status=[], native_nodes=[], run={"timings": dict(samples=[[0.005, 0.009, 0.065], [0.003, 0.004, 0.001]])}, fx="", graph_hash="abc"
    )
    text = detail(raw)
    assert "9.000 µs" in text and "3.000 µs" in text and "3.000×" in text


def test_origins_include_rewritten_nodes_and_stop_at_surviving_producers():
    from types import SimpleNamespace

    from torch_tilelang.debug.snapshot import launch_origins
    from torch_tilelang.ir import Group, Spec, Value

    spec = Spec((16,), "float32")
    x = Value("input", spec, name="x")
    a = Value("relu", spec, (x,), name="a")
    b = Value("sum", spec, (a,), name="b")
    c = Value("add", spec, (b, 1.0), name="c")
    d = Value("div", spec, (a, c), name="d")
    fused = Value("normalize", spec, (a,), name="d")

    def program(*values):
        return SimpleNamespace(groups=tuple(Group(v.parents, (v,), (v,)) for v in values))

    selected = program(a, fused)
    result = SimpleNamespace(
        baseline=SimpleNamespace(program=program(a, b, c, d)),
        runner=SimpleNamespace(program=selected, launches=lambda: zip(selected.groups, ("relu", "norm"), strict=True)),
    )
    assert list(launch_origins(result, ("a", "b", "c", "d"))) == [(("a",), "relu"), (("b", "c", "d"), "norm")]


def test_multikernel_plan_never_assigns_partition_total_to_each_launch():
    from torch_tilelang.debug.snapshot import snapshot

    version = dict(
        device=dict(selected_kernels=2, baseline_kernels=3, selected_device_ms=[0.1, 0.2]),
        launches=[dict(kernel="repeated", fx=["a", "b"]), dict(kernel="repeated", fx=["c"])],
    )
    part = dict(
        name="p",
        compiled=True,
        node_names=["a", "b", "c"],
        targets=["mul", "relu", "add"],
        execution_backend="ascend",
        kernel_count=2,
        fallback_reason=None,
        target_backend="ascendc",
        compiled_calls=1,
        native_calls=0,
        fallback_calls=0,
    )
    data = dict(
        status=[part], native_nodes=[], partitions=dict(p=dict(versions=[version], current=0)), run=dict(timings=None), fallback=None
    )
    inputs = {"a": (), "b": ("a",), "c": ("b",)}
    plan = snapshot(data, inputs)["plan"]
    assert [p["kind"] for p in plan] == ["fused", "compiled"]
    assert all(p["ms"] is None for p in plan)
    # Two calls to the same kernel have separate columns in the selected plan.
    version["device"]["launch_device_ms"] = [(0.08, 0.02), (0.09, 0.11), (0.05, 0.09)]
    assert [p["ms"] for p in snapshot(data, inputs)["plan"]] == [0.08, 0.09]
    # A standalone replay takes precedence over the selection samples.
    data["run"]["timings"] = dict(launches=[(), [(0.03, 0.01), (0.01, 0.03), (0.03, 0.01)]])
    assert [p["ms"] for p in snapshot(data, inputs)["plan"]] == [0.03, 0.01]
    data["run"]["timings"] = None
    version["device"]["launch_device_ms"][1] = (0.2,)
    assert all(p["ms"] is None for p in snapshot(data, inputs)["plan"])


def test_higher_rank_linear_attributes_the_anonymous_matrix_product_to_its_fx_call():
    from types import SimpleNamespace

    import torch

    from torch_tilelang import semantics
    from torch_tilelang.debug.snapshot import launch_origins
    from torch_tilelang.planning import plan

    gm = torch.fx.symbolic_trace(lambda x, w: torch.nn.functional.linear(x, w).relu())
    _, groups = plan(semantics.trace(gm, (torch.randn(2, 3, 16), torch.randn(32, 16))))
    launches = [(g, g.root.op) for g in groups if g.root.op != "view"]
    runner = SimpleNamespace(program=SimpleNamespace(groups=groups), launches=lambda: iter(launches))
    result = SimpleNamespace(baseline=None, runner=runner)
    assert list(launch_origins(result, ("linear", "relu"))) == [(("linear",), "mm"), (("relu",), "relu")]
