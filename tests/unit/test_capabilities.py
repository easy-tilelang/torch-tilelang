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
], ids=["biased-matrix", "bias-free-batch", "vector-reductions", "softmax", "concat", "scalar-add"])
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
