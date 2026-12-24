"""Operator-independent grouping and measured rewrite selection."""

from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch

from torch_tilelang.config import _ScheduleConfig
from torch_tilelang import GraphConfig, autotune, candidates
from torch_tilelang.fusion import FusionDecision, SelectedRunner
from torch_tilelang.horizontal import HorizontalGroups, HorizontalRule, balanced_core_ranges, core_ranges, vector_core_budget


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


@pytest.mark.parametrize("cores,count", [(4, 4), (8, 13), (16, 6)])
def test_dominant_group_can_use_cores_also_needed_by_small_groups(cores, count):
    # Input order is fixed, even when the largest group is in the middle.
    tiles = [1] * count
    dominant = count // 2
    tiles[dominant] = cores * 128
    spans = balanced_core_ranges(tiles, cores, weights=[1] * len(tiles))
    assert spans[dominant] == range(cores)
    loads = [0] * cores
    for size, span in zip(tiles, spans, strict=True):
        assert 0 <= span.start < span.stop <= cores
        for core in span:
            loads[core] += (size + len(span) - 1) // len(span)
    assert max(loads) == (sum(tiles) + cores - 1) // cores


@pytest.mark.parametrize("tiles,cores", [
    ([1, 1, 1], 8),       # Spare cores cannot help.
    ([4, 4, 4, 4], 4),    # Already balanced.
    ([10, 10, 10], 5),    # Sharing would tie the original peak.
    ([3, 3, 3, 3], 6),    # Sharing would increase the peak.
])
def test_balanced_ranges_keep_original_without_strict_improvement(tiles, cores):
    assert balanced_core_ranges(tiles, cores, weights=[1] * len(tiles)) == core_ranges(tiles, cores)


def test_mixed_tile_weights_balance_transfer_volume_before_round_count():
    # Four groups of two tiles each. Sharing the two widest copies would
    # double the peak transfer volume with the same number of rounds.
    spans = balanced_core_ranges([2] * 4, 3, weights=[4, 2, 2, 4])
    assert spans[1] == spans[2]
    assert len({spans[0], spans[1], spans[3]}) == 3


def test_large_groups_leave_room_for_smaller_transfers():
    # Giving three out of five cores to the last group leaves too little
    # capacity for the first two. Two cores suffice for the last group.
    spans = balanced_core_ranges([2, 2, 6], 5, weights=[4, 2, 2])
    assert [len(span) for span in spans] == [2, 1, 2]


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
