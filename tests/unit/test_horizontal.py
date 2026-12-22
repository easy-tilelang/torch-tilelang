"""Operator-independent grouping and measured rewrite selection."""

from collections import OrderedDict
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from tests.unit._helpers import _cpu_backend, _cpu_kernel_compiler, _trace
from torch_tilelang.config import _ScheduleConfig
from torch_tilelang import GraphConfig, autotune, build_runner, candidates
from torch_tilelang.fusion import FusionDecision, SelectedRunner
from torch_tilelang.horizontal import HorizontalGroups, HorizontalRule, core_ranges, vector_core_budget


@pytest.mark.parametrize("limit", [2, 3, 5, 8])
def test_resource_bound_preserves_order(limit):
    rule = HorizontalRule((torch.neg,), limit)
    for count in range(100):
        items = list(range(count))
        groups = [items[span] for span in rule.groups(count)]
        assert [x for group in groups for x in group] == items
        assert all(1 <= len(group) <= limit for group in groups)
        assert len(groups) == (count + limit - 1) // limit
        if limit > 2 and count > 1:
            assert all(len(group) > 1 for group in groups)


def test_invalid_resource_bound():
    with pytest.raises(ValueError):
        HorizontalRule((torch.neg,), 1)


def test_independent_negations_use_the_same_planner():
    def model(x, y, z):
        first = torch.neg(x)
        second = torch.neg(y)
        third = torch.neg(first)
        return first, second, third, torch.neg(z)

    gm = torch.fx.symbolic_trace(model)
    rule = HorizontalRule((torch.neg,), 3)
    planner = HorizontalGroups()
    inputs = [torch.randn(3) for _ in range(3)]
    env = dict(zip((n for n in gm.graph.nodes if n.op == "placeholder"), inputs, strict=True))
    launches = []

    def emit(values):
        launches.append(len(values))
        return torch.neg(torch.stack(values)).unbind()

    assert rule.applicable(tuple(gm.graph.nodes))
    for node in gm.graph.nodes:
        if rule.matches(node):
            env[node] = planner.lower(node, env, rule, lambda n: env[n.args[0]], emit)
    assert launches == [2, 2]
    assert not planner.outputs
    output = next(n for n in gm.graph.nodes if n.op == "output")
    torch.testing.assert_close(tuple(env[n] for n in output.args[0]), gm(*inputs))


def test_incompatible_call_cannot_be_skipped():
    gm = torch.fx.symbolic_trace(lambda x: (torch.neg(x), torch.neg(x), torch.neg(x)))
    rule = HorizontalRule((torch.neg,), 3)
    x, a, b, c, _ = gm.graph.nodes
    planner = HorizontalGroups()
    for call in (a, b, c):
        assert planner.lower(call, {x}, rule, lambda n: None if n is b else x, pytest.fail) is None


def _rules():
    return tuple(candidates.Rewrite(key, lambda _: True, key, str) for key in ("left", "right"))


@pytest.mark.parametrize("failure", ["compile", "measurement"])
def test_composition_failure_retries_against_best_runner(monkeypatch, failure):
    gm = torch.fx.symbolic_trace(lambda x: torch.neg(x))
    initial = SelectedRunner("initial", FusionDecision(False, "base"))
    comparisons = []

    def lower(gm, args, **options):
        if len(options) == 2 and failure == "compile":
            raise ValueError("unsupported composition")
        return tuple(options)

    def select(base, candidate, args, reference):
        assert reference is gm
        comparisons.append((base, candidate))
        accept = candidate == "left"
        return SelectedRunner(candidate if accept else base, FusionDecision(accept, "measured"))

    monkeypatch.setattr(candidates, "import_partition", lower)
    monkeypatch.setattr(candidates, "linear_relu_candidate", lambda _: None)
    monkeypatch.setattr(candidates, "_applied", lambda mod, plan: mod)
    monkeypatch.setattr(candidates, "build_runner", lambda mod, _, **kw: "+".join(mod))
    monkeypatch.setattr(candidates, "select_fusion", select)
    result = candidates.profile_rewrites(gm, initial, (), GraphConfig(), rules=_rules())
    assert comparisons[-2:] == [("initial", "left"), ("left", "right")]
    assert result.runner == "left"
    assert result.fusion_decision.accepted
    assert "right rejected" in result.fusion_decision.reason
    expected = "unsupported composition" if failure == "compile" else "left + right rejected"
    assert expected in result.fusion_decision.reason


def test_equal_kernel_count_is_measured_and_device_errors_propagate(monkeypatch):
    def model(idx, off, a, b):
        return tuple(torch.nn.functional.embedding_bag(idx, w, off, mode="sum") for w in (a, b))

    gm = torch.fx.symbolic_trace(model)
    args = (torch.arange(4), torch.arange(4), torch.randn(4, 2), torch.randn(4, 2))
    runner = SimpleNamespace(kernel_count=1)
    initial = SelectedRunner(runner, FusionDecision(True, "previous fusion"))
    monkeypatch.setattr(candidates, "build_runner", lambda mod, _, **kw: runner)

    def select(*args, **kwargs):
        raise RuntimeError("device fault")

    monkeypatch.setattr(autotune, "validate_runner", lambda *_: None)
    monkeypatch.setattr(autotune, "measure_kernel_plans", select)
    with pytest.raises(RuntimeError, match="device fault"):
        candidates.profile_rewrites(gm, initial, args, GraphConfig())


@pytest.mark.parametrize("case,expected", [("shared", 5), ("fanout", 3), ("distinct", 4)])
def test_grouped_bags_do_not_require_a_schedulable_linear_epilogue(monkeypatch, case, expected):
    from torch_tilelang.schedules.ascend import schedule_primfunc

    def model(idx, off, a, b, c):
        first, second, third = (torch.nn.functional.embedding_bag(idx, w, off, mode="sum") for w in (a, b, c))
        if case == "fanout":
            x = torch.nn.functional.linear(first, second)
            return x, torch.relu(x), third
        x = first + second + third
        return torch.relu(torch.nn.functional.linear(x, x if case == "shared" else third))

    widths = set()

    def bags(*args):
        width = len(args) // 4
        widths.add(width)
        for i, output in enumerate(args[-width:]):
            idx, off, weight = args[3 * i:3 * i + 3]
            output.copy_(torch.nn.functional.embedding_bag(idx, weight, off, mode="sum"))

    pairs = []

    def compile_cpu(func, config):
        name = str(func.attrs["global_symbol"])
        if name == "fused_linear_nt_relu":
            pairs.append(len(func.params))
        # FuseTIR deduplicates shared operands and retains live intermediates.
        # Both changes violate the GEMM schedule's buffer contract.
        schedule_primfunc(func, config)
        if name in ("embedding_bag", "grouped_embedding_bag"):
            return bags
        if name == "linear_nt":
            return lambda x, w, out: out.copy_(torch.nn.functional.linear(x, w))
        if name == "fused_linear_nt_relu":
            return lambda x, w, out: out.copy_(torch.nn.functional.linear(x, w).relu())
        return _cpu_kernel_compiler(func, config)

    def measure(runners, inputs, device, repeats):
        return [(float(runner.kernel_count),) * repeats for runner in runners]

    monkeypatch.setattr(candidates, "build_runner", partial(build_runner, kernel_compiler=compile_cpu))
    monkeypatch.setattr(autotune, "measure_kernel_plans", measure)
    monkeypatch.setattr(autotune, "_cache", OrderedDict())
    monkeypatch.setenv("TORCH_TILELANG_AUTOTUNE_CACHE", "")
    args = (torch.arange(4), torch.arange(4), *(torch.randn(4, 4) for _ in range(3)))
    run = _cpu_backend(monkeypatch, compiler=compile_cpu)(_trace(model, *args), args)
    torch.testing.assert_close(run(*args), model(*args))
    part, = run.graph_report.partitions
    assert part.fusion_decision.accepted and "grouped_embedding_bag(3)" in part.fusion_decision.reason
    assert {2, 3} <= widths  # A smaller group reimports the FX graph.
    assert part.kernel_count == expected
    if case == "shared":
        assert pairs == [2]
    if case == "fanout":
        assert pairs == [4]


@pytest.mark.parametrize("tiles,cores,widths", [
    ([1, 1, 1], 32, [1, 1, 1]),
    ([1, 8, 3], 6, [1, 3, 2]),
    ([2, 2, 10], 14, [2, 2, 10]),
    ([10, 10, 10], 5, [2, 2, 1]),
])
def test_core_ranges_assign_only_useful_cores(tiles, cores, widths):
    spans = core_ranges(tiles, cores)
    assert [len(span) for span in spans] == widths
    assert [core for span in spans for core in span] == list(range(min(cores, sum(tiles))))


@pytest.mark.parametrize("available,expected", [(56, 32), (6, 6), (0, 32), (None, 32)])
def test_vector_core_budget(monkeypatch, available, expected):
    device = SimpleNamespace(type="npu")
    props = SimpleNamespace(vector_core_num=available)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_device_properties=lambda _: props), raising=False)
    assert vector_core_budget(device, 32) == expected
    assert vector_core_budget(torch.device("cpu"), 32) == 32


def test_compile_pressure_reduces_actual_group_width(monkeypatch):
    def model(idx, off, a, b, c, d, e):
        return tuple(torch.nn.functional.embedding_bag(idx, w, off, mode="sum") for w in (a, b, c, d, e))

    gm = torch.fx.symbolic_trace(model)
    args = (torch.arange(4), torch.arange(4), *(torch.randn(4, 2) for _ in range(5)))
    attempted = []

    def build(mod, config, **kw):
        sizes = candidates._applied(mod, candidates.REWRITES)
        attempted.append(sizes)
        if len(attempted) == 1:
            raise ValueError("resource exhaustion")
        return SimpleNamespace(kernel_count=len(sizes), sizes=sizes)

    monkeypatch.setattr(candidates, "build_runner", build)
    monkeypatch.setenv("TORCH_TILELANG_AUTOTUNE_CACHE", "")
    monkeypatch.setattr(autotune, "_cache", OrderedDict())
    monkeypatch.setattr(autotune, "validate_runner", lambda *_: None)
    monkeypatch.setattr(autotune, "measure_kernel_plans", lambda runners, *_: [(10,) * 3] + [(7,) * 3] * (len(runners) - 1))
    initial = SelectedRunner("base", FusionDecision(False, "baseline"))
    result = candidates.profile_rewrites(gm, initial, args, GraphConfig())
    assert result.runner.sizes == ("grouped_embedding_bag(3)", "grouped_embedding_bag(2)")
    assert attempted[0] == ("grouped_embedding_bag(5)",)
    assert "resource exhaustion" in result.fusion_decision.reason


@pytest.mark.parametrize("columns,lanes", [(2, 1), (4, 4)])
def test_device_limit_only_changes_grouped_functions(monkeypatch, columns, lanes):
    from torch_tilelang.schedules.ascend import schedule_primfunc

    def model(idx, off, a, b):
        x = torch.nn.functional.embedding_bag(idx, a, off, mode="sum")
        y = torch.nn.functional.embedding_bag(idx, b, off, mode="sum")
        return x + y

    args = (torch.arange(4), torch.arange(4), torch.randn(4, columns), torch.randn(4, columns))
    monkeypatch.setattr(candidates, "vector_core_budget", lambda *_: 2)
    config = _ScheduleConfig(num_cores=32)
    plan, _ = candidates._compile_plan(torch.fx.symbolic_trace(model), args, config, candidates.REWRITES[:1])
    assert plan.config == config
    assert plan.default == candidates.Schedule(2, 2, config.threads, lanes)
    grouped = plan.mod["grouped_embedding_bag"]
    assert int(grouped.attrs["tl.horizontal_cores"]) == 2
    assert schedule_primfunc(grouped) is not None
    assert all(not f.attrs or not f.attrs.get("tl.horizontal_cores") for gv, f in plan.mod.functions.items()
               if gv.name_hint != "grouped_embedding_bag")
