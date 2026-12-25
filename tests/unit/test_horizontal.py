"""Dependency-safe segment grouping, device budgets and measured plan selection."""

from math import ceil
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from torch_tilelang import fx_to_relax, optimizer, semantics
from torch_tilelang.compat import profiler
from torch_tilelang.device import Schedule, emit
from torch_tilelang.device.segments import _partition
from torch_tilelang.errors import MeasurementUnavailableError
from torch_tilelang.ir import Graph, Spec, Value
from torch_tilelang.planning import Policy, plan
from torch_tilelang.runtime import KernelPool
from torch_tilelang.selection import FusionDecision
from tvm import tirx


def _bags(count, rows=4, columns=2):
    ids = Value("input", Spec((rows,), "int32"))
    offsets = Value("input", Spec((rows,), "int64"))
    weights = tuple(Value("input", Spec((rows, columns), "float32")) for _ in range(count))
    outputs = tuple(Value("bag", w.spec, (ids, w, offsets), (False,)) for w in weights)
    return Graph((ids, offsets, *weights), outputs)


@pytest.mark.parametrize("limit", [1, 2, 3, 5, 8])
def test_resource_bound_preserves_order(limit):
    for count in range(1, 100):
        graph = _bags(count)
        _, groups = plan(graph, Policy(bags=limit))
        assert [v for group in groups for v in group.outputs] == list(graph.outputs)
        assert all(1 <= len(group.outputs) <= limit for group in groups)
        assert len(groups) == ceil(count / limit)
        for group in groups:
            # All outputs read the same index vectors through two ABI arguments.
            assert set(graph.inputs[:2]) <= set(group.inputs)
            assert len(group.inputs) == 2 + len(group.outputs)


@pytest.mark.parametrize("limit", [-1, 0, True])
def test_invalid_resource_bound(limit):
    module = torch.fx.symbolic_trace(lambda x: x.relu())
    with pytest.raises(ValueError, match="horizontal_capacity"):
        fx_to_relax(module, (torch.ones(5),), fuse_bags=True, horizontal_capacity=limit)


def test_grouping_never_crosses_table_dependencies():
    def model(ids, offsets, a, b):
        x = F.embedding_bag(ids, a, offsets, mode="sum")
        y = F.embedding_bag(ids, b, offsets, mode="sum")
        return F.embedding_bag(ids, x, offsets, mode="sum"), y, x

    args = (torch.arange(4), torch.arange(4), torch.randn(4, 2), torch.randn(4, 2))
    graph = semantics.trace(torch.fx.symbolic_trace(model), args)
    _, (independent, dependent) = plan(graph, Policy(bags=3))
    last, y, x = graph.outputs
    assert independent.outputs == (x, y)
    assert dependent.outputs == (last,) and x in dependent.inputs
    assert last not in independent.inputs


def test_distinct_segment_types_keep_individual_storage_and_copy_widths():
    def model(i, o, a, b, c):
        return tuple(F.embedding_bag(i, table, o, mode="sum") for table in (a, b, c))

    tables = (torch.randn(8, 12), torch.randn(8, 3).half(), torch.randn(8, 6).bfloat16())
    args = (torch.arange(4), torch.arange(4), *tables)
    mod = fx_to_relax(torch.fx.symbolic_trace(model), args, fuse_bags=True)
    (kernel,) = (f for f in mod.functions.values() if isinstance(f, tirx.PrimFunc))
    assert tuple(map(int, kernel.attrs["tl.graph_vector_widths"])) == (4, 1, 2)
    assert [kernel.buffer_map[p].dtype for p in kernel.params[-3:]] == ["float32", "float16", "bfloat16"]


@pytest.mark.parametrize(
    "tiles,cores",
    [
        ([1, 1, 1], 32),
        ([1, 8, 3], 6),
        ([2, 2, 10], 14),
        ([10, 10, 10], 5),
        ([3, 3, 3, 3], 6),
        ([1] * 13, 5),
        ([2, 2, 6], 5),
        ([4, 4, 4, 4], 4),
    ],
)
def test_core_ranges_cover_every_copy_once(tiles, cores):
    counts = [32 * n - 1 for n in tiles]
    blocks, spans = _partition(counts, cores, 128)
    assert blocks == min(cores, sum(tiles))
    assert len(spans) == len(tiles)
    active = set()
    for count, (lo, hi, lanes, rounds) in zip(counts, spans, strict=True):
        assert 0 <= lo < hi <= blocks
        assert hi - lo <= ceil(count / 32)
        assert lanes % 32 == 0 and 32 <= lanes <= 128
        visited = []
        for r in range(rounds):
            for core in range(lo, hi):
                for lane in range(lanes):
                    item = (r * (hi - lo) + core - lo) * lanes + lane
                    if item < count:
                        visited.append(item)
                        active.add(core)
        assert visited == list(range(count))
    assert active == set(range(blocks))


@pytest.mark.parametrize("cores,count", [(4, 4), (8, 13), (16, 6)])
def test_dominant_group_can_use_cores_also_needed_by_small_groups(cores, count):
    items = [1] * count
    dominant = count // 2
    items[dominant] = 128 * cores * 32
    blocks, spans = _partition(items, cores, 128)
    assert blocks == cores and spans[dominant] == (0, cores, 128, 32)
    assert all(hi - lo == 1 for i, (lo, hi, _, _) in enumerate(spans) if i != dominant)


@pytest.mark.parametrize("columns,lanes", [(2, 2), (4, 4), (7, 1)])
def test_device_limit_and_width_reach_emitted_launch(columns, lanes):
    _, (group,) = plan(_bags(2, rows=257, columns=columns), Policy(bags=2))
    kernel = emit(group, Schedule(cores=2))
    extents = []

    def collect(node):
        if isinstance(node, tirx.For) and node.thread_binding is not None and node.thread_binding.thread_tag == "blockIdx.x":
            extents.append(int(node.extent))

    tirx.stmt_functor.post_order_visit(kernel.body, collect)
    assert extents == [2]
    assert int(kernel.attrs["tl.graph_vector_width"]) == lanes


def test_bag_widens_element_offsets_even_when_vector_count_fits_int32():
    _, (group,) = plan(_bags(1, rows=2**17, columns=2**15))
    kernel = emit(group, Schedule())
    writes = []

    def inspect(store):
        if isinstance(store, tirx.BufferStore) and store.buffer.scope() == "global":
            writes.append(store.indices[0].dtype)

    tirx.stmt_functor.post_order_visit(kernel.body, inspect)
    assert writes == ["int64"]


def test_large_horizontal_launch_has_a_smaller_independent_candidate():
    graph = _bags(5)
    sizes = set()
    for policy, _ in optimizer._strategies(graph, Schedule()):
        _, groups = plan(graph, policy)
        sizes.add(tuple(len(group.outputs) for group in groups))
        assert tuple(v for group in groups for v in group.outputs) == graph.outputs
    assert (5,) in sizes
    assert any(1 < max(row) < 5 for row in sizes)


def _options():
    graph = _bags(2, rows=24000)
    pool = KernelPool()
    baseline = pool.lower(*plan(graph), Schedule())
    grouped = plan(graph, Policy(bags=2))
    programs = [baseline, pool.lower(*grouped, Schedule()), pool.lower(*grouped, Schedule(threads=128))]
    candidates = [(i, SimpleNamespace(program=p, kernel_count=len(p.groups))) for i, p in enumerate(programs)]
    first = candidates[0][1]
    return optimizer.Result(first, FusionDecision(False, "baseline"), baseline=first), candidates


def test_equal_launch_counts_are_compared_to_the_same_baseline(monkeypatch):
    result, options = _options()

    def measure(runners, inputs, device, repeats):
        assert [r.kernel_count for r in runners] == [2, 1, 1]
        return [(us,) * repeats for us in (10, 8, 7)]

    monkeypatch.setattr(profiler, "measure_kernel_plans", measure)
    optimizer._select(result, options, (), torch.device("cpu"), cache_key=None)
    assert result.runner is options[2][1] and result.decision.accepted
    assert set(result.decision.baseline_device_ms) == {10}


def test_only_unavailable_measurement_preserves_baseline_on_error(monkeypatch):
    result, options = _options()

    def measure(*args):
        raise failure

    monkeypatch.setattr(profiler, "measure_kernel_plans", measure)
    failure = MeasurementUnavailableError("capture busy")
    optimizer._select(result, options, (), torch.device("cpu"), cache_key=None)
    assert result.runner is result.baseline and not result.decision.accepted
    failure = RuntimeError("device fault")
    with pytest.raises(RuntimeError, match="device fault"):
        optimizer._select(result, options, (), torch.device("cpu"), cache_key=None)
