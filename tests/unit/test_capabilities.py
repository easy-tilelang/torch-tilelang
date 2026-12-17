"""Check operator admission with traced metadata and with runtime operands alone."""

from functools import partial

import pytest
import torch
from torch.fx.passes.fake_tensor_prop import FakeTensorProp

from tests.unit.test_runtime import _cpu_backend
from torch_tilelang import UnsupportedGraphError, fx_to_relax
from torch_tilelang.capabilities.core import SupportStatus
from torch_tilelang.capabilities.registry import MODULES, RULES, _METHODS, check_node
from torch_tilelang.frontend import import_partition, validate_inputs
from torch_tilelang.fx_ops import FUNCTION_NAMES
from torch_tilelang.schedules.ascend.schedule import schedule_primfunc
from tvm import tirx


def test_every_resolved_operator_has_a_capability_rule():
    names = FUNCTION_NAMES | _METHODS | set(MODULES.values()) | {"dtype", "transpose_view"}
    assert names == RULES.keys()


def test_missing_output_defers_only_unresolved_constraints():
    gm = torch.fx.symbolic_trace(lambda x: x + 1)
    source, add, _ = gm.graph.nodes
    validate = partial(validate_inputs, require_npu=False)
    x = torch.arange(4.0)
    assert check_node(add, {}, {source: x}, validate).status is SupportStatus.UNKNOWN
    rejected = check_node(add, {}, {source: x.long()}, validate)
    assert rejected.status is SupportStatus.UNSUPPORTED and rejected.reason
    FakeTensorProp(gm).propagate(x)
    assert check_node(add, {}, {source: x}, validate).status is SupportStatus.SUPPORTED


def test_direct_import_rejects_mixed_concat_before_relax():
    gm = torch.fx.symbolic_trace(lambda x, y: torch.cat((x, y), -1))
    with pytest.raises(UnsupportedGraphError, match="dtype"):
        fx_to_relax(gm, (torch.ones(2, 3), torch.ones(2, 4, dtype=torch.float16)))


def test_partition_import_rechecks_biased_projection_of_intermediate():
    gm = torch.fx.symbolic_trace(lambda x, w, b: torch.nn.functional.linear(x.relu(), w, b))
    with pytest.raises(UnsupportedGraphError, match="bias"):
        import_partition(gm, (torch.randn(2, 3, 4), torch.randn(5, 4), torch.randn(5)))


@pytest.mark.parametrize("fn", [
    lambda x: torch.nn.functional.gelu(x.relu()),
    lambda x: torch.nn.functional.gelu(x.sin()).relu(),
], ids=["before", "after"])
def test_plain_fx_relu_still_compiles_next_to_unproven_gelu(monkeypatch, fn):
    x = torch.randn(2, 5)
    run = _cpu_backend(monkeypatch)(torch.fx.symbolic_trace(fn), (x,))
    torch.testing.assert_close(run(x), fn(x))
    part, = run.graph_report.partitions
    assert part.targets == ("relu",) and part.compiled_calls == 1 and not part.fallback_calls


@pytest.mark.parametrize("copy", [False, True])
def test_dtype_query_for_native_cast_does_not_escape_relu_partition(monkeypatch, copy):
    def convert(x):
        y = x.relu()
        return y, y.to(x.dtype, copy=copy)

    x = torch.randn(2, 5)
    gm = torch.fx.symbolic_trace(convert)
    if not copy:
        FakeTensorProp(gm).propagate(x)
    run = _cpu_backend(monkeypatch)(gm, (x,))
    y, converted = run(x)
    torch.testing.assert_close((y, converted), convert(x))
    assert (y is converted) == (not copy)
    part, = run.graph_report.partitions
    assert part.targets == ("relu",) and part.compiled_calls == 1 and not part.fallback_calls


@pytest.mark.parametrize("dtype,annotated", [(torch.float32, False), (torch.bfloat16, True)])
@pytest.mark.parametrize("op", ["linear", "cat"])
def test_native_operation_keeps_relu_consumer(monkeypatch, dtype, annotated, op):
    x = torch.randn(2, 3, 4, dtype=dtype)
    if op == "linear":
        gm = torch.fx.symbolic_trace(lambda x, w, b: torch.nn.functional.linear(x, w, bias=b).relu())
        args = x, torch.randn(5, 4, dtype=dtype), torch.randn(5, dtype=dtype)
    else:
        gm = torch.fx.symbolic_trace(lambda x, y: torch.cat((x, y), axis=-1).relu())
        args = x, torch.randn(2, 3, 2, dtype=torch.float16)
    if annotated:
        FakeTensorProp(gm).propagate(*args)
    run = _cpu_backend(monkeypatch)(gm, args)
    native, = run.graph_report.native_nodes
    assert native.target.endswith(f".{op}")
    torch.testing.assert_close(run(*args), gm(*args), check_stride=True)
    part, = run.graph_report.partitions
    assert part.targets == ("relu",) and part.compiled_calls == 1 and not part.fallback_calls


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_integer_arithmetic_stays_native_even_with_float_result(monkeypatch, dtype):
    gm = torch.fx.symbolic_trace(lambda i: (i + 1, torch.mul(i, i), i / 2))
    i = torch.tensor([0, 1, -1], dtype=dtype)
    FakeTensorProp(gm).propagate(i)
    run = _cpu_backend(monkeypatch)(gm, (i,))
    assert not run.graph_report.partitions
    torch.testing.assert_close(run(i), gm(i))


def test_plain_fx_computed_index_keeps_gather(monkeypatch):
    def compile_gather(func, config):
        assert schedule_primfunc(func, config).attrs["tl.graph_schedule"] == "getitem"
        return lambda x, rows, cols, out: out.copy_(x[:, rows, cols])

    x = torch.arange(40.0).reshape(2, 4, 5)
    i = torch.tensor([0, 2, 1])
    gm = torch.fx.symbolic_trace(lambda x, i: x[:, i + 1, i])
    run = _cpu_backend(monkeypatch, compiler=compile_gather)(gm, (x, i))
    for index in (i, i - 1):
        torch.testing.assert_close(run(x, index), gm(x, index))
    native, = run.graph_report.native_nodes
    assert native.target.endswith(".add")
    part, = run.graph_report.partitions
    assert part.compiled_calls == 2 and not part.fallback_calls


@pytest.mark.parametrize("fn,shape", [
    (lambda x: x.sum(0), (4, 5)),
    (lambda x: x.sum(), (4, 5)),
    (lambda x: x.softmax(0), (4, 5)),
    (lambda x: x.mean(-1), (7,)),
    (lambda x: torch.mean(input=x, axis=(0,)), (7,)),
])
def test_plain_fx_unsupported_reduction_stays_native(monkeypatch, fn, shape):
    x = torch.randn(shape)
    run = _cpu_backend(monkeypatch)(torch.fx.symbolic_trace(fn), (x,))
    assert not run.graph_report.partitions
    torch.testing.assert_close(run(x), fn(x))


def test_query_and_identity_cast_preserve_input_without_a_partition(monkeypatch):
    x = torch.randn(2, 3)
    gm = torch.fx.symbolic_trace(lambda x: x.to(x.dtype))
    run = _cpu_backend(monkeypatch)(gm, (x,))
    assert not run.graph_report.partitions
    for value in (x, x.half()):
        assert run(value) is value


def test_local_dtype_query_in_compute_partition_tracks_runtime_dtype(monkeypatch):
    gm = torch.fx.symbolic_trace(lambda x, y: x.relu().to(y.dtype))
    x, y = torch.randn(3, 4), torch.ones(1).half()
    run = _cpu_backend(monkeypatch)(gm, (x, y))
    for other in (y, y.float()):
        torch.testing.assert_close(run(x, other), gm(x, other))
    part, = run.graph_report.partitions
    assert not run.graph_report.native_nodes and part.compiled_calls == 2 and not part.fallback_calls


@pytest.mark.parametrize("shared", [False, True])
def test_local_softmax_dtype_query_stays_with_compute(monkeypatch, shared):
    def normalize(x, y):
        dtype = y.dtype
        result = x.softmax(-1, dtype=dtype).relu()
        return (result, x.to(dtype)) if shared else result

    x, y = torch.randn(3, 7, dtype=torch.float16), torch.ones(1)
    run = _cpu_backend(monkeypatch)(torch.fx.symbolic_trace(normalize), (x, y))
    torch.testing.assert_close(run(x, y), normalize(x, y))
    part, = run.graph_report.partitions
    assert not run.graph_report.native_nodes and part.compiled_calls == 1 and not part.fallback_calls


def test_shared_dtype_crossing_native_call_keeps_both_relu_partitions(monkeypatch):
    def normalize(x, y):
        dtype = y.dtype
        value = x.to(dtype).relu().sin()
        return torch.softmax(value, -1, dtype=dtype).relu()

    x, y = torch.randn(3, 7, dtype=torch.float16), torch.ones(1)
    run = _cpu_backend(monkeypatch)(torch.fx.symbolic_trace(normalize), (x, y))
    torch.testing.assert_close(run(x, y), normalize(x, y))
    report = run.graph_report
    assert [node.target.rsplit(".", 1)[-1] for node in report.native_nodes] == ["getattr", "to", "sin", "softmax"]
    assert len(report.partitions) == 2
    assert all(part.targets == ("relu",) and part.compiled_calls == 1 and not part.fallback_calls for part in report.partitions)


@pytest.mark.parametrize("fn,shapes,native_op", [
    (lambda x: x.relu().sum(0), [(3, 4)], "sum"),
    (lambda x, y: (x.half() + y).relu().sum(0), [(4,), (3, 1)], "sum"),
    (lambda x, w, b: torch.nn.functional.linear(input=x.relu(), weight=w, bias=b), [(2, 3, 4), (5, 4), (5,)], "linear"),
    (lambda x, y: torch.cat(tensors=(x.relu().half(), y), axis=-1), [(2, 3), (2, 4)], "cat"),
], ids=["rank", "broadcast-rank", "biased-projection", "promoting-concat"])
def test_plain_fx_inferred_intermediate_preserves_producer(monkeypatch, fn, shapes, native_op):
    args = tuple(torch.randn(shape) for shape in shapes)
    run = _cpu_backend(monkeypatch)(torch.fx.symbolic_trace(fn), args)
    torch.testing.assert_close(run(*args), fn(*args))
    native, = run.graph_report.native_nodes
    assert native.target.rsplit(".", 1)[-1] == native_op
    part, = run.graph_report.partitions
    assert part.compiled_calls == 1 and not part.fallback_calls


@pytest.mark.parametrize("fn", [
    lambda x: x.relu().to(torch.int64),
    lambda x: x.relu().sum(-1, dtype=torch.int32),
], ids=["cast", "reduction"])
def test_explicit_integer_output_preserves_float_producer(monkeypatch, fn):
    x = torch.randn(2, 4)
    run = _cpu_backend(monkeypatch)(torch.fx.symbolic_trace(fn), (x,))
    torch.testing.assert_close(run(x), fn(x))
    part, = run.graph_report.partitions
    assert part.targets == ("relu",) and part.compiled_calls == 1 and not part.fallback_calls


def test_known_strided_input_does_not_hide_compilable_consumer(monkeypatch):
    x = torch.randn(3, 8)[:, ::2]
    gm = torch.fx.symbolic_trace(lambda x: (x + 1).relu())
    run = _cpu_backend(monkeypatch)(gm, (x,))
    torch.testing.assert_close(run(x), gm(x), check_stride=True)
    part, = run.graph_report.partitions
    assert part.targets == ("relu",) and part.compiled_calls == 1 and not part.fallback_calls


@pytest.mark.parametrize("fn,valid,unsupported", [
    (lambda x: x + 1, (torch.arange(7.0),), (torch.arange(7),)),
    (lambda x: x.relu().sum(0), (torch.arange(7.0),), (torch.ones(2, 3),)),
    (lambda x: x.mean(-1), (torch.ones(2, 3),), (torch.arange(7.0),)),
    (lambda x, y: torch.cat((x, y), -1), (torch.ones(2), torch.ones(3)), (torch.ones(2), torch.ones(3).half())),
], ids=["integer", "intermediate-rank", "scalar-mean", "promotion"])
def test_partition_rechecks_changed_signature_and_recovers(monkeypatch, fn, valid, unsupported):
    run = _cpu_backend(monkeypatch)(torch.fx.symbolic_trace(fn), valid)
    part, = run.graph_report.partitions
    for args in (valid, unsupported, valid):
        torch.testing.assert_close(run(*args), fn(*args))
    assert part.compiled_calls == 2 and part.fallback_calls == 1
    assert part.compiled and part.fallback_reason is None


@pytest.mark.parametrize("fn,shapes", [
    (lambda x, w, b: torch.nn.functional.linear(x, w, b), [(3, 4), (5, 4), (5,)]),
    (lambda x, w: torch.nn.functional.linear(x, w), [(2, 3, 4), (5, 4)]),
    (lambda x: (x.sum(), x.amax(-1), x.mean(-1, keepdim=True)), [(7,)]),
    (lambda x: x.softmax(-1), [(4, 5)]),
    (lambda x, y: torch.cat((x, y), -1), [(2, 3), (2, 4)]),
    (lambda x: x + 1, [(7,)]),
    (lambda x, w, b: torch.cat(tensors=(torch.nn.functional.linear(input=x, weight=w, bias=b), x), dim=-1), [(3, 4), (5, 4), (5,)]),
], ids=["biased-matrix", "bias-free-batch", "vector-reductions", "softmax", "concat", "scalar-add", "keyword-projection-concat"])
def test_admitted_neighbors_have_real_ascend_schedules(monkeypatch, fn, shapes):
    args = tuple(torch.empty(shape, device="meta") for shape in shapes)
    gm = torch.fx.symbolic_trace(fn)
    report = _cpu_backend(monkeypatch)(gm, args).graph_report
    assert len(report.partitions) == 1 and not report.native_nodes
    mod = import_partition(gm, args)
    functions = [f for f in mod.functions.values() if isinstance(f, tirx.PrimFunc)]
    assert functions
    for func in functions:
        assert schedule_primfunc(func) is not None


@pytest.mark.parametrize("unary", [torch.sin, lambda x: x.cos()])
def test_native_unary_preserves_facts_for_keyword_linear(monkeypatch, unary):
    gm = torch.fx.symbolic_trace(lambda x, w, b: torch.nn.functional.linear(input=unary(x), weight=w, bias=b).relu())
    args = torch.randn(2, 3, 4), torch.randn(5, 4), torch.randn(5)
    run = _cpu_backend(monkeypatch)(gm, args)
    torch.testing.assert_close(run(*args), gm(*args))
    part, = run.graph_report.partitions
    assert part.targets == ("relu",) and part.compiled_calls == 1 and not part.fallback_calls


def test_dtype_query_for_integer_conversion_keeps_float_producer(monkeypatch):
    gm = torch.fx.symbolic_trace(lambda x, y: x.relu().to(y.dtype))
    args = torch.randn(2, 3), torch.arange(3)
    run = _cpu_backend(monkeypatch)(gm, args)
    torch.testing.assert_close(run(*args), gm(*args))
    part, = run.graph_report.partitions
    assert part.targets == ("relu",) and part.compiled_calls == 1 and not part.fallback_calls


def test_inference_does_not_call_opaque_function_or_mutate_input(monkeypatch):
    calls = []

    def sin(x):
        calls.append(x)
        return x.add_(1)

    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    value = graph.call_function(sin, (x,))
    graph.output(graph.call_method("relu", (value,)))
    gm = torch.fx.GraphModule({}, graph)
    data = torch.tensor([-2.0, 0.0])
    run = _cpu_backend(monkeypatch)(gm, (data,))
    assert not calls
    torch.testing.assert_close(data, torch.tensor([-2.0, 0.0]))
    torch.testing.assert_close(run(data), torch.tensor([0.0, 1.0]))
    assert len(calls) == 1 and calls[0] is data


def test_planning_meta_operations_are_invisible_to_dispatch_modes(monkeypatch):
    from torch.overrides import TorchFunctionMode
    from torch.utils._python_dispatch import TorchDispatchMode

    seen = []

    class RecordFunctions(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if args and isinstance(args[0], torch.Tensor) and args[0].is_meta:
                seen.append("meta")
            if func is torch.Tensor.relu:
                seen.append("function")
            return func(*args, **(kwargs or {}))

    class RecordDispatch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.relu.default:
                seen.append("dispatch")
            return func(*args, **(kwargs or {}))

    backend = _cpu_backend(monkeypatch)
    gm = torch.fx.symbolic_trace(lambda x: x.relu().sum(0))
    x = torch.randn(2, 3)
    with RecordFunctions(), RecordDispatch():
        run = backend(gm, (x,))
        assert not seen
        x.relu()
        assert seen == ["function", "dispatch"]
    part, = run.graph_report.partitions
    assert part.targets == ("relu",)
