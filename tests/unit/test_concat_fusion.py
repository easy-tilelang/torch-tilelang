"""Legality, call-site accounting and direct writes for SIMT producers of cat."""

import operator

import pytest
import torch

from tests._ir import nodes
from torch_tilelang import fx_to_relax
from torch_tilelang.concat_fusion import make_concat_candidate
from torch_tilelang.config import _ScheduleConfig
from torch_tilelang.fusion import kernel_count, reduction_flags
from torch_tilelang.fx_ops import bmm_nt
from torch_tilelang.layout import TIR_TRANSPOSE_ATTR
from torch_tilelang.schedules.ascend import UnsupportedScheduleError, schedule_primfunc
from torch_tilelang.schedules.ascend.producer_concat import MARKER
from tvm import relax, tirx


def _check_candidate(mod, before, after=1, fused=1):
    candidate = make_concat_candidate(mod)
    assert candidate is not None and relax.analysis.well_formed(candidate)
    assert (kernel_count(mod), kernel_count(candidate)) == (before, after)
    assert reduction_flags(candidate) == reduction_flags(mod)
    kernels = [schedule_primfunc(f) for f in candidate.functions.values() if isinstance(f, tirx.PrimFunc)]
    combined = [k for k in kernels if k.attrs.get("tl.graph_schedule") == "producer_concat"]
    assert len(combined) == fused
    for kernel in combined:
        output = kernel.buffer_map[kernel.params[-1]]
        writes = {store.buffer for store in nodes(kernel, tirx.BufferStore) if store.buffer.scope() == "global"}
        assert writes == {output}


@pytest.mark.parametrize("model, shapes, before", [
    # Two distinct calls of the same PrimFunc.
    (lambda x, y: torch.cat([torch.relu(x), torch.relu(y)], -1), [(7, 8), (7, 8)], 3),
    (lambda x, y: torch.cat([x, torch.sigmoid(y)], 0), [(7, 8), (3, 8)], 2),
    (lambda x, y, b: torch.cat([x, y + b], 1), [(2, 3, 5), (2, 1, 5), (5,)], 2),
])
def test_direct_write_across_axes(model, shapes, before):
    mod = fx_to_relax(torch.fx.symbolic_trace(model), [torch.randn(shape) for shape in shapes])
    _check_candidate(mod, before)


@pytest.mark.parametrize("prefix, widths", [((), (4, 1, 1)), ((7,), (1, 1, 1))])
def test_odd_copy_limits_vectorization_at_the_destination(prefix, widths):
    graph = torch.fx.symbolic_trace(lambda x, skip, y: torch.cat([torch.relu(x), skip, torch.relu(y)], -1))
    mod = fx_to_relax(graph, [torch.randn(*prefix, n) for n in (8, 1, 8)])
    config = _ScheduleConfig(num_cores=1, vector_width=4)
    candidate = make_concat_candidate(mod, config)
    (func,) = (f for f in candidate.functions.values() if isinstance(f, tirx.PrimFunc))
    kernel = schedule_primfunc(func, config)
    assert tuple(map(int, kernel.attrs["tl.graph_vector_widths"])) == widths


def test_heterogeneous_producers_with_shared_inputs_and_copy():
    graph = torch.fx.Graph()
    a, b, i, j, x, skip = [graph.placeholder(name) for name in ("a", "b", "i", "j", "x", "skip")]
    scores = graph.call_function(bmm_nt, (a, b))
    pairs, values = [graph.call_function(operator.getitem, (t, (slice(None), i, j))) for t in (scores, b)]
    activated = graph.call_function(torch.relu, (x,))
    joined = graph.call_function(torch.cat, ([pairs, skip, activated, values], -1))
    graph.output((joined, skip))
    inputs = [torch.randn(7, 3, 8), torch.randn(7, 6, 8), torch.tensor([0, -2, 2, 2]),
              torch.tensor([-1, 0, -1, 1]), torch.randn(7, 8), torch.randn(7, 3)]
    mod = fx_to_relax(torch.fx.GraphModule({}, graph), inputs, fuse_gather=True)
    assert reduction_flags(mod) == (True, (True, False))
    _check_candidate(mod, 4)


@pytest.mark.parametrize("escape", [False, True])
def test_reordered_tuple_must_move_as_a_whole(escape):
    def model(index, offsets, w, v, skip):
        first = torch.nn.functional.embedding_bag(index, w, offsets, mode="sum")
        second = torch.nn.functional.embedding_bag(index, v, offsets, mode="sum")
        result = torch.cat([second, skip, first], 1)
        return (result, first) if escape else result

    inputs = [torch.arange(12), torch.arange(6) * 2, torch.randn(16, 4), torch.randn(19, 12), torch.randn(6, 3)]
    mod = fx_to_relax(torch.fx.symbolic_trace(model), inputs, fuse_bags=True)
    if escape:
        assert make_concat_candidate(mod) is None
    else:
        _check_candidate(mod, 2)


@pytest.mark.parametrize("consume", [
    lambda a, y: (torch.cat([a, torch.sigmoid(y)], -1), a),
    lambda a, y: torch.cat([a, torch.sigmoid(a), y], -1),
    lambda a, y: torch.cat([a, torch.sigmoid(y), a], -1),
], ids=["returned", "dependent", "repeated"])
def test_keep_shared_result_and_fuse_only_its_sibling(consume):
    model = torch.fx.symbolic_trace(lambda x, y: consume(torch.relu(x), y))
    _check_candidate(fx_to_relax(model, [torch.randn(7, 8), torch.randn(7, 8)]), 3, after=2)


def test_chained_concats_remain_separate_launches():
    def model(x, y):
        first = torch.cat([torch.relu(x), y], -1)
        return torch.cat([first, torch.sigmoid(y)], -1)

    mod = fx_to_relax(torch.fx.symbolic_trace(model), [torch.randn(7, 8), torch.randn(7, 8)])
    _check_candidate(mod, 4, after=2, fused=2)


@pytest.mark.parametrize("activate", [False, True])
def test_only_simt_sibling_of_gemm_is_eligible(activate):
    def model(x, y):
        return torch.cat([x @ y, torch.relu(y) if activate else y], 1)

    mod = fx_to_relax(torch.fx.symbolic_trace(model), [torch.randn(8, 8), torch.randn(8, 8)])
    if activate:
        _check_candidate(mod, 3, after=2)
    else:
        assert make_concat_candidate(mod) is None


@pytest.mark.parametrize("case", ["copies", "repeated", "returned", "half", "unrelated"])
def test_no_removable_producer(case):
    def model(x, y):
        if case == "unrelated":
            return torch.relu(x + y)
        a = x if case == "copies" else torch.relu(x)
        result = torch.cat([a, y, a] if case == "repeated" else [a, y], 1)
        return (result, a) if case == "returned" else result

    dtype = torch.float16 if case == "half" else torch.float32
    mod = fx_to_relax(torch.fx.symbolic_trace(model), [torch.randn(7, 8, dtype=dtype) for _ in range(2)])
    assert make_concat_candidate(mod) is None


@pytest.mark.parametrize("fault", ["marker", "layout", "extra_write", "offset"])
def test_schedule_rechecks_the_logical_computation(fault):
    graph = torch.fx.symbolic_trace(lambda a, b: torch.cat([torch.relu(a), b], -1))
    candidate = make_concat_candidate(fx_to_relax(graph, [torch.randn(7, 8), torch.randn(7, 8)]))
    (func,) = (f for f in candidate.functions.values() if isinstance(f, tirx.PrimFunc))
    output = func.buffer_map[func.params[-1]]

    def corrupt(store):
        if fault == "extra_write" and not store.buffer.same_as(output):
            return tirx.SeqStmt([store, store])
        if fault == "offset" and store.buffer.same_as(output):
            row, col = store.indices
            return tirx.BufferStore(output, store.value, [row, col + 1])
        return store

    if fault == "marker":
        # Swap equal-shaped slices in the metadata only.
        (n, _, attrs), = func.attrs[MARKER]
        func = func.with_attr(MARKER, [(n, [1], attrs)])
    elif fault == "layout":
        func = func.with_attr(TIR_TRANSPOSE_ATTR, [0])
    else:
        func = func.with_body(tirx.stmt_functor.ir_transform(func.body, None, corrupt, ["tirx.BufferStore"]))
    with pytest.raises(UnsupportedScheduleError):
        schedule_primfunc(func)


def test_composite_roundtrip_and_skewed_core_allocation():
    from tilelang import tvm

    graph = torch.fx.symbolic_trace(lambda x, y: torch.cat([x.relu(), y, y, y], -1))
    candidate = make_concat_candidate(fx_to_relax(graph, [torch.randn(64, 4096), torch.randn(64, 4)]))
    (func,) = (f for f in candidate.functions.values() if isinstance(f, tirx.PrimFunc))
    restored = tvm.ir.load_json(tvm.ir.save_json(func))
    assert tvm.ir.structural_equal(func, restored) and tirx.analysis.verify_well_formed(restored)
    kernel = schedule_primfunc(restored, _ScheduleConfig(num_cores=4))
    # The large branch has 512 tiles. Even with as many branches as cores
    # it can use all four cores, sharing them with the short copies.
    rounds = [int(loop.extent) for loop in nodes(kernel, tirx.For) if loop.kind == tirx.ForKind.SERIAL]
    assert max(rounds) == 128
    assert tirx.analysis.verify_well_formed(kernel)
    assert not any(b.scope() == "global" for block in nodes(kernel, tirx.SBlock) for b in block.alloc_buffers)


@pytest.mark.parametrize("outcome, earlier_win", [
    ("faster", True), ("faster", False), ("slower", True), ("slower", False),
    ("unavailable", True), ("wrong", True), ("compile", True), ("execution", True),
])
def test_profile_preserves_winning_bindings_and_recovery(monkeypatch, outcome, earlier_win):
    from tests.unit._helpers import _cpu_kernel_compiler
    from torch_tilelang import build_runner, runtime
    from torch_tilelang.candidates import profile_concat
    from torch_tilelang.compat import profiler
    from torch_tilelang.errors import MeasurementUnavailableError
    from torch_tilelang.fusion import MEASUREMENT_ROUNDS, FusionDecision, SelectedRunner

    def model(x, y):
        shared = torch.relu(x)
        return torch.cat([shared, y + shared], 1), shared

    inputs = (torch.randn(5, 8), torch.randn(5, 8))
    previous = build_runner(fx_to_relax(torch.fx.symbolic_trace(model), inputs), kernel_compiler=_cpu_kernel_compiler)
    if earlier_win:
        initial = FusionDecision(True, "earlier schedule", (2.,) * MEASUREMENT_ROUNDS, (1.,) * MEASUREMENT_ROUNDS)
    else:
        initial = FusionDecision(False, "no fusion groups")
    selected = SelectedRunner(previous, initial)
    pool = runtime.KernelPool()
    attempts = []

    def submit(func, config):
        attempts.append(func)
        if outcome == "compile":
            raise ValueError("unavailable compiler")

        def run(y, shared, skip, out):
            if outcome == "execution":
                raise RuntimeError("device failure")
            out.copy_(torch.cat([skip, y + shared], 1))
            if outcome == "wrong":
                out.add_(1)
        return lambda: run

    def measure(plans, args, device, repeats):
        assert outcome in ("faster", "slower", "unavailable")
        base, trial = plans
        assert trial.kernels["relu"] is base.kernels["relu"]
        if outcome == "unavailable":
            raise MeasurementUnavailableError("no samples")
        return [(1.,) * repeats, ((0.7 if outcome == "faster" else 1.2),) * repeats]

    monkeypatch.setattr(runtime, "_resolve_graph_context", lambda config: None)
    monkeypatch.setattr(runtime.TorchGraphRunner, "_check_device", lambda self, device: None)
    monkeypatch.setattr(pool, "submit", submit)
    monkeypatch.setattr(profiler, "measure_kernel_plans", measure)
    if outcome == "execution":
        with pytest.raises(RuntimeError, match="device failure"):
            profile_concat(selected, inputs, reference=model, pool=pool)
        return
    result = profile_concat(selected, inputs, reference=model, pool=pool)
    assert len(attempts) == 1 and MARKER in attempts[0].attrs
    assert (result.runner is previous) == (outcome != "faster")
    assert result.measurement_pending == (outcome == "unavailable")
    decision = result.fusion_decision
    assert decision.accepted == (earlier_win or outcome == "faster")
    assert "producer_concat" in decision.reason
    if earlier_win:
        assert initial.reason in decision.reason
    if outcome == "faster":
        assert "no fusion groups" not in decision.reason
    else:
        reason = {
            "compile": "compilation failed: ValueError: unavailable compiler",
            "wrong": "failed correctness validation",
            "unavailable": "measurement unavailable: no samples",
            "slower": "kernel speedup is not repeatable",
        }[outcome]
        assert reason in decision.reason
    if earlier_win and outcome != "faster":
        assert decision.baseline_device_ms == initial.baseline_device_ms
        assert decision.candidate_device_ms == initial.candidate_device_ms
        if outcome == "slower":
            assert "baseline 1000.000us" in decision.reason and "candidate 1200.000us" in decision.reason
    else:
        assert decision.baseline_device_ms == (1.,) * MEASUREMENT_ROUNDS
        assert decision.candidate_device_ms == ((0.7 if outcome == "faster" else 1.2),) * MEASUREMENT_ROUNDS
    torch.testing.assert_close(result(*inputs), model(*inputs))
