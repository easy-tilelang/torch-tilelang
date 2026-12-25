"""Check operator admission with traced metadata and with runtime operands alone."""

import pytest
import torch
from torch.fx.passes.fake_tensor_prop import FakeTensorProp
from tvm import tirx

from tests.unit._helpers import _cpu_backend, _trace
from torch_tilelang import UnsupportedGraphError, fx_to_relax, semantics


def test_signatures_are_checked_without_annotated_outputs():
    gm = torch.fx.symbolic_trace(lambda x: x + 1)
    x = torch.arange(4.0)
    assert list(semantics.partition(gm, (x,)).values()) == [None]
    assert all(semantics.partition(gm, (x.long(),)).values())
    FakeTensorProp(gm).propagate(x)
    assert list(semantics.partition(gm, (x,)).values()) == [None]


def test_direct_import_rejects_mixed_concat_before_relax():
    gm = torch.fx.symbolic_trace(lambda x, y: torch.cat((x, y), -1))
    with pytest.raises(UnsupportedGraphError, match="dtype"):
        fx_to_relax(gm, (torch.ones(2, 3), torch.ones(2, 4, dtype=torch.float16)))


def test_partition_import_rechecks_biased_projection_of_intermediate():
    gm = torch.fx.symbolic_trace(lambda x, w, b: torch.nn.functional.linear(x.relu(), w, b))
    with pytest.raises(UnsupportedGraphError, match="bias"):
        fx_to_relax(gm, (torch.randn(2, 3, 4), torch.randn(5, 4), torch.randn(5)))


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: torch.nn.functional.gelu(x.relu()),
        lambda x: torch.nn.functional.gelu(x.sin()).relu(),
    ],
    ids=["before", "after"],
)
def test_plain_fx_relu_still_compiles_next_to_unproven_gelu(monkeypatch, fn):
    x = torch.randn(2, 5)
    run = _cpu_backend(monkeypatch)(torch.fx.symbolic_trace(fn), (x,))
    torch.testing.assert_close(run(x), fn(x))
    (part,) = run.graph_report.partitions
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
    (part,) = run.graph_report.partitions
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
    (native,) = run.graph_report.native_nodes
    assert native.target.endswith(f".{op}")
    torch.testing.assert_close(run(*args), gm(*args), check_stride=True)
    (part,) = run.graph_report.partitions
    assert part.targets == ("relu",) and part.compiled_calls == 1 and not part.fallback_calls


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_integer_arithmetic_stays_native_even_with_float_result(monkeypatch, dtype):
    i = torch.tensor([0, 1, -1], dtype=dtype)
    gm = _trace(lambda i: (i + 1, torch.mul(i, i), i / 2), i)
    run = _cpu_backend(monkeypatch)(gm, (i,))
    assert not run.graph_report.partitions
    torch.testing.assert_close(run(i), gm(i))


@pytest.mark.parametrize("convert", [lambda i: i, lambda i: i.to(torch.int64), lambda i: i.long()], ids=["identity", "to", "long"])
def test_plain_fx_computed_index_keeps_gather(monkeypatch, convert):
    def compile_gather(func, config):
        assert func.attrs["tl.graph_schedule"] == "gather"
        return lambda x, rows, cols, out: out.copy_(x[:, rows, cols])

    x = torch.arange(40.0).reshape(2, 4, 5)
    i = torch.tensor([0, 2, 1], dtype=torch.int32)
    gm = torch.fx.symbolic_trace(lambda x, i: x[:, convert(i) + 1, i])
    run = _cpu_backend(monkeypatch, compiler=compile_gather)(gm, (x, i))
    for index in (i, i - 1):
        torch.testing.assert_close(run(x, index), gm(x, index))
    assert run.graph_report.native_nodes[-1].target.endswith(".add")
    (part,) = run.graph_report.partitions
    assert part.targets == ("torch_tilelang.fx_ops.paired_index",)
    assert part.compiled_calls == 2 and not part.fallback_calls


@pytest.mark.parametrize(
    "fn,shape",
    [
        (lambda x: x.sum(0), (4, 5)),
        (lambda x: x.sum(), (4, 5)),
        (lambda x: x.softmax(0), (4, 5)),
        (lambda x: x.mean(-1), (7,)),
        (lambda x: torch.mean(input=x, axis=(0,)), (7,)),
    ],
)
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
    (part,) = run.graph_report.partitions
    assert not run.graph_report.native_nodes and part.compiled_calls == 2 and not part.fallback_calls


@pytest.mark.parametrize(
    "convert",
    [
        lambda x, y: x.to(tensor=y),
        lambda x, y: x.type_as(other=y),
        lambda x, y: x.type_as(x2=y),
    ],
    ids=["to-tensor", "type-as", "type-as-alias"],
)
def test_tensor_cast_rounding_survives_partition_reuse(monkeypatch, convert):
    def residual(x, y):
        return (x - convert(x.clone(), y).float()).relu()

    x, y = torch.ones(3, 4), torch.ones(1, dtype=torch.float16)
    run = _cpu_backend(monkeypatch)(torch.fx.symbolic_trace(residual), (x, y))
    for value in (x, torch.full_like(x, 2049)):
        torch.testing.assert_close(run(value, y), residual(value, y), rtol=0, atol=0)
    (part,) = run.graph_report.partitions
    assert [n.target for n in run.graph_report.native_nodes] == ["clone"]
    assert part.compiled_calls == 2 and not part.fallback_calls


@pytest.mark.parametrize(
    "convert,op",
    [
        (lambda x, y: x.to(y), "to"),
        (lambda x, y: x.to(tensor=y), "to"),
        (lambda x, y: x.type_as(other=y), "type_as"),
    ],
    ids=["to", "to-tensor", "type-as"],
)
def test_plain_fx_cast_uses_inferred_operand_devices(monkeypatch, convert, op):
    def activate(x, y):
        return convert(x.clone(), y.clone()).relu()

    # Both clones are inferred on Meta, even when the real operands differ.
    backend = _cpu_backend(monkeypatch)
    x = torch.ones(3, 4)
    for device, targets in (("cpu", (op, "relu")), ("meta", ("relu",))):
        peer = torch.empty(1, device=device, dtype=torch.float16)
        report = backend(torch.fx.symbolic_trace(activate), (x, peer)).graph_report
        (part,) = report.partitions
        assert part.targets == targets


@pytest.mark.parametrize(
    "fn,shapes",
    [
        (lambda a, b: torch.mm(mat2=b, x=a), [(3, 4), (4, 5)]),
        (lambda a, b: torch.bmm(a=a, mat2=b), [(2, 3, 4), (2, 4, 5)]),
        (lambda a, b: torch.matmul(x2=b, x1=a), [(3, 4), (4, 5)]),
        (lambda a, b: a.matmul(x2=b), [(3, 4), (4, 5)]),
        (lambda a: torch.softmax(x=a, axis=-1), [(3, 4)]),
        (lambda a, w, b: torch.nn.functional.linear(x=a, weight=w, bias=b), [(3, 4), (5, 4), (5,)]),
    ],
    ids=["mm", "bmm", "matmul", "method", "softmax", "linear"],
)
def test_keyword_aliases_bind_in_logical_order(monkeypatch, fn, shapes):
    args = tuple(torch.randn(shape) for shape in shapes)
    gm = torch.fx.symbolic_trace(fn)
    report = _cpu_backend(monkeypatch)(gm, args).graph_report
    assert len(report.partitions) == 1 and not report.native_nodes
    expected = fn(*args)
    info = fx_to_relax(gm, args)["main"].ret_struct_info
    assert tuple(map(int, info.shape.values)) == tuple(expected.shape)
    assert info.dtype == str(expected.dtype).removeprefix("torch.")


@pytest.mark.parametrize(
    "target,kwargs",
    [
        (torch.mm, lambda x: dict(input=x, a=x, mat2=x)),
        (torch.ops.aten.mm.default, lambda x: dict(x=x, mat2=x)),
        (torch.nn.functional.linear, lambda x: dict(weight=x)),
        (torch.softmax, lambda x: dict(input=x, axis=0, dim=-1)),
    ],
    ids=["repeated", "aten-alias", "missing", "duplicate-axis"],
)
def test_invalid_bindings_are_rejected_before_lowering(target, kwargs):
    graph = torch.fx.Graph()
    source = graph.placeholder("x")
    call = graph.call_function(target, kwargs=kwargs(source))
    graph.output(call)
    gm = torch.fx.GraphModule({}, graph)
    x = torch.ones(3, 3)
    assert semantics.partition(gm, (x,))[call]
    with pytest.raises(UnsupportedGraphError):
        fx_to_relax(gm, (x,))


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: torch.add(input=x, other=x),
        lambda x: x.mul(other=x),
        lambda x: torch.relu(x=x),
    ],
    ids=["binary", "method", "unary"],
)
def test_positional_only_converters_report_unsupported_keywords(monkeypatch, fn):
    gm = torch.fx.symbolic_trace(fn)
    x = torch.randn(2, 3)
    run = _cpu_backend(monkeypatch)(gm, (x,))
    torch.testing.assert_close(run(x), gm(x))
    assert not run.graph_report.partitions
    with pytest.raises(UnsupportedGraphError, match="argument"):
        fx_to_relax(gm, (x,))


@pytest.mark.parametrize(
    "convert",
    [
        lambda x: x.to("cpu"),
        lambda x: x.to(torch.device("cpu")),
        lambda x: x.to("cpu", dtype=torch.float16),
        lambda x: x.to(device="cpu", dtype=torch.float16),
    ],
    ids=["string", "device", "positional-with-dtype", "keyword-with-dtype"],
)
def test_device_overloads_keep_compilable_neighbor(monkeypatch, convert):
    gm = torch.fx.symbolic_trace(lambda x: convert(x.relu()))
    x = torch.randn(2, 5)
    run = _cpu_backend(monkeypatch)(gm, (x,))
    torch.testing.assert_close(run(x), gm(x))
    (part,) = run.graph_report.partitions
    assert part.targets == ("relu",) and part.compiled_calls == 1
    (native,) = run.graph_report.native_nodes
    assert native.target == "to" and "device" in native.reason
    with pytest.raises(UnsupportedGraphError, match="device"):
        fx_to_relax(gm, (x,))


@pytest.mark.parametrize(
    "fn",
    [
        lambda x, y: x.to((y + 1).dtype),
        lambda x, y: x.to(y.sum(-1)),
        lambda x, y: x.type_as(y.square()),
        lambda x, y: x.reshape(-1).to(y.exp().dtype),
        lambda x, y: x.to(dtype=y.softmax(-1).dtype).view(-1),
    ],
    ids=["add", "sum", "square", "view-before", "view-after"],
)
def test_metadata_only_computation_can_disappear_on_respecialization(monkeypatch, fn):
    x, y = torch.randn(3, 4), torch.randn(2, 4).half()
    run = _cpu_backend(monkeypatch)(torch.fx.symbolic_trace(fn), (x, y))
    (part,) = run.graph_report.partitions
    for other in (y, y.float(), y.float(), y):
        expected, actual = fn(x, other), run(x, other)
        torch.testing.assert_close(actual, expected, check_stride=True)
        assert (actual is x) == (expected is x)
        assert (actual.data_ptr() == x.data_ptr()) == (other.dtype == x.dtype)
        assert part.kernel_count == int(other.dtype != x.dtype)
    assert part.compiled_calls == 4 and not part.fallback_calls


def test_eliminated_index_needs_no_host_read_on_reuse(monkeypatch):
    gm = torch.fx.symbolic_trace(lambda x, t, i, j: x.to(t[:, i, j].dtype))
    x, t = torch.randn(3, 4), torch.randn(2, 3, 4)
    i, j = torch.tensor([0, 1]), torch.tensor([1, 2])
    run = _cpu_backend(monkeypatch)(gm, (x, t, i, j))
    assert run(x, t, i, j) is x
    (part,) = run.graph_report.partitions
    assert part.compiled and not part.kernel_count and not part.fallback_calls
    monkeypatch.setattr(torch.Tensor, "cpu", lambda *args: pytest.fail("Unused indices were read"))
    assert run(x, t, i - 2, j) is x
    assert part.compiled_calls == 2


@pytest.mark.parametrize("shared", [False, True])
def test_local_softmax_dtype_query_stays_with_compute(monkeypatch, shared):
    def normalize(x, y):
        dtype = y.dtype
        result = x.softmax(-1, dtype=dtype).relu()
        return (result, x.to(dtype)) if shared else result

    x, y = torch.randn(3, 7, dtype=torch.float16), torch.ones(1)
    run = _cpu_backend(monkeypatch)(torch.fx.symbolic_trace(normalize), (x, y))
    torch.testing.assert_close(run(x, y), normalize(x, y))
    (part,) = run.graph_report.partitions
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


@pytest.mark.parametrize(
    "fn,shapes,native_op",
    [
        (lambda x: x.relu().sum(0), [(3, 4)], "sum"),
        (lambda x, y: (x.half() + y).relu().sum(0), [(4,), (3, 1)], "sum"),
        (lambda x, w, b: torch.nn.functional.linear(input=x.relu(), weight=w, bias=b), [(2, 3, 4), (5, 4), (5,)], "linear"),
        (lambda x, y: torch.cat(tensors=(x.relu().half(), y), axis=-1), [(2, 3), (2, 4)], "cat"),
    ],
    ids=["rank", "broadcast-rank", "biased-projection", "promoting-concat"],
)
def test_plain_fx_inferred_intermediate_preserves_producer(monkeypatch, fn, shapes, native_op):
    args = tuple(torch.randn(shape) for shape in shapes)
    run = _cpu_backend(monkeypatch)(torch.fx.symbolic_trace(fn), args)
    torch.testing.assert_close(run(*args), fn(*args))
    (native,) = run.graph_report.native_nodes
    assert native.target.rsplit(".", 1)[-1] == native_op
    (part,) = run.graph_report.partitions
    assert part.compiled_calls == 1 and not part.fallback_calls


@pytest.mark.parametrize(
    "fn,native",
    [
        (lambda x: x.to(torch.int64).float().relu(), ["to", "float"]),
        (lambda x: x.to(dtype=torch.float32, copy=True).sum(0).relu(), ["to", "sum"]),
        (lambda x: x.to(torch.float16, False, True).sum(0).relu(), ["to", "sum"]),
        (lambda x: x.to("cpu", torch.float16).sum(0).relu(), ["to", "sum"]),
        (lambda x: x.to(x.device, dtype=torch.float16).sum(0).relu(), ["getattr", "to", "sum"]),
        (lambda x: x.to(tensor=x, copy=True).sum(0).relu(), ["to", "sum"]),
        (lambda x: x.to(x.dtype, copy=True).sum(0).relu(), ["getattr", "to", "sum"]),
        (lambda x: x.half(memory_format=torch.contiguous_format).sum(0).relu(), ["half", "sum"]),
        (lambda x: x.clone().sum(0).relu(), ["clone", "sum"]),
        (lambda x: torch.add(input=x, other=x).sum(0).relu(), ["add", "sum"]),
        (lambda x: torch.addmm(x, x, x, alpha=2).sum(0).relu(), ["addmm", "sum"]),
        (lambda x: torch.nn.functional.rms_norm(x, (4, 4)).sum(0).relu(), ["rms_norm", "sum"]),
    ],
    ids=[
        "integer",
        "copy",
        "positional-copy",
        "device",
        "device-query",
        "tensor",
        "dtype-query",
        "layout",
        "clone",
        "keyword",
        "scaled-matrix",
        "multi-axis-norm",
    ],
)
def test_native_calls_preserve_plain_fx_consumer_partition(monkeypatch, fn, native):
    x = torch.arange(-8.0, 8.0).reshape(4, 4)
    gm = torch.fx.symbolic_trace(fn)
    run = _cpu_backend(monkeypatch)(gm, (x,))
    for value in (x, -x):
        torch.testing.assert_close(run(value), fn(value), check_stride=True)
    assert [n.target.rsplit(".", 1)[-1] for n in run.graph_report.native_nodes] == native
    (part,) = run.graph_report.partitions
    assert part.targets == ("relu",) and part.compiled_calls == 2 and not part.fallback_calls
    with pytest.raises(UnsupportedGraphError):
        fx_to_relax(gm, (x,))


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: torch.ops.aten._to_copy.default(x, dtype=torch.int64).float().relu(),
        lambda x: torch.ops.aten.to.dtype(self=x, dtype=torch.int64).float().relu(),
        lambda x: torch.ops.aten.clone.default(x).sum(0).relu(),
    ],
    ids=["explicit-copy", "explicit-dtype", "explicit-clone"],
)
def test_native_aten_overloads_convey_specs_without_becoming_lowerable(monkeypatch, fn):
    x = torch.arange(-6.0, 6.0).reshape(3, 4)
    gm = torch.fx.symbolic_trace(fn)
    run = _cpu_backend(monkeypatch)(gm, (x,))
    torch.testing.assert_close(run(x), gm(x))
    (part,) = run.graph_report.partitions
    assert part.targets == ("relu",) and part.compiled_calls == 1 and not part.fallback_calls
    with pytest.raises(UnsupportedGraphError):
        fx_to_relax(gm, (x,))


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: x[0].sum(0).relu(),
        lambda x: x.sum(-1, dtype=x.dtype).sum(0).relu(),
    ],
    ids=["native-selection", "native-dtype-consumer"],
)
def test_native_rank_change_preserves_consumers(monkeypatch, fn):
    x = torch.arange(-12.0, 12.0).reshape(2, 3, 4)
    run = _cpu_backend(monkeypatch)(torch.fx.symbolic_trace(fn), (x,))
    torch.testing.assert_close(run(x), fn(x))
    (part,) = run.graph_report.partitions
    assert part.targets == ("relu",) and part.compiled_calls == 1 and not part.fallback_calls


@pytest.mark.parametrize(
    "fn,options",
    [
        (lambda x, d: x.to(dtype=d, copy=True).sum(0).relu(), (torch.float32, torch.float16)),
        (lambda x, d: x.to(d, dtype=torch.float16).sum(0).relu(), ("cpu", torch.device("cpu"))),
        (lambda x, d: x.to(d, copy=True).sum(0).relu(), (torch.device("cpu"), torch.float16, None)),
        (lambda x, c: x.to(torch.float32, copy=c).sum(0).relu(), (True, False)),
    ],
    ids=["dtype", "device", "positional", "copy"],
)
def test_native_cast_with_graph_options_preserves_consumer(monkeypatch, fn, options):
    x = torch.arange(-6.0, 6.0).reshape(3, 4)
    gm = torch.fx.symbolic_trace(fn)
    run = _cpu_backend(monkeypatch)(gm, (x, options[0]))
    for option in options:
        torch.testing.assert_close(run(x, option), fn(x, option))
    assert [n.target for n in run.graph_report.native_nodes] == ["to", "sum"]
    (part,) = run.graph_report.partitions
    assert part.targets == ("relu",) and part.compiled_calls == len(options) and not part.fallback_calls


def test_changed_native_result_dtype_invalidates_capture_for_its_consumers(monkeypatch):
    def activate(x, target):
        return x.to(dtype=target, copy=True).relu().square()

    x = torch.randn(3, 7)
    gm = _trace(activate, x, torch.float32)
    run = _cpu_backend(monkeypatch)(gm, (x, torch.bfloat16))
    for dtype in (torch.bfloat16, torch.float16):
        torch.testing.assert_close(run(x, dtype), activate(x, dtype))
    (native,) = run.graph_report.native_nodes
    (part,) = run.graph_report.partitions
    assert native.target == "to"
    assert part.targets == ("relu", "square") and part.compiled_calls == 2 and not part.fallback_calls


def test_input_respecialization_still_checks_unrelated_branch_metadata():
    x = torch.randn(2, 4)
    gm = _trace(lambda x, y: (x.relu(), y.sum(-1)), x, x)
    reduced = next(n for n in gm.graph.nodes if n.target == "sum")
    reduced.meta["val"] = torch.empty(2, dtype=torch.float16, device="meta")
    with pytest.raises(UnsupportedGraphError, match="sum.*dtype"):
        semantics.trace(gm, (torch.randn(4, 7), x))


def test_unknown_target_dtype_does_not_inherit_source_dtype(monkeypatch):
    gm = torch.fx.symbolic_trace(lambda x, y: torch.nn.functional.gelu(x.to(tensor=y.abs(), copy=True)))
    x, y = torch.ones(4, dtype=torch.bfloat16), torch.ones(1)
    run = _cpu_backend(monkeypatch)(gm, (x, y))
    torch.testing.assert_close(run(x, y), gm(x, y))
    assert not run.graph_report.partitions
    assert "bfloat16" in run.graph_report.native_nodes[-1].reason


def test_input_layout_rejection_does_not_hide_logical_result(monkeypatch):
    x = torch.arange(-8.0, 8.0).reshape(4, 4)[1:]
    gm = torch.fx.symbolic_trace(lambda x: x.half().sum(0).relu())
    run = _cpu_backend(monkeypatch)(gm, (x,))
    torch.testing.assert_close(run(x), gm(x))
    cast, reduce = run.graph_report.native_nodes
    assert "offset" in cast.reason and reduce.target == "sum"
    (part,) = run.graph_report.partitions
    assert part.targets == ("relu",) and part.compiled_calls == 1 and not part.fallback_calls


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: x.relu().to(torch.int64),
        lambda x: x.relu().sum(-1, dtype=torch.int32),
    ],
    ids=["cast", "reduction"],
)
def test_explicit_integer_output_preserves_float_producer(monkeypatch, fn):
    x = torch.randn(2, 4)
    run = _cpu_backend(monkeypatch)(torch.fx.symbolic_trace(fn), (x,))
    torch.testing.assert_close(run(x), fn(x))
    (part,) = run.graph_report.partitions
    assert part.targets == ("relu",) and part.compiled_calls == 1 and not part.fallback_calls


def test_known_strided_input_does_not_hide_compilable_consumer(monkeypatch):
    x = torch.randn(3, 8)[:, ::2]
    gm = torch.fx.symbolic_trace(lambda x: (x + 1).relu())
    run = _cpu_backend(monkeypatch)(gm, (x,))
    torch.testing.assert_close(run(x), gm(x), check_stride=True)
    (part,) = run.graph_report.partitions
    assert part.targets == ("relu",) and part.compiled_calls == 1 and not part.fallback_calls


@pytest.mark.parametrize(
    "fn,compiled",
    [
        (lambda x: x[::2].relu().sum(-1), ("sum",)),
        (lambda x: x[..., 1:].relu().sum(-1), ("sum",)),
        (lambda x: x[1:].relu().sum(-1), ("relu", "sum")),
        (lambda x: x[1:].contiguous().sum(-1).relu(), ("relu",)),
        (lambda x: x[1:].to(device=x.device).sum(-1).relu(), ("relu",)),
        (lambda x: x[::2].detach().sum(-1).relu(), ("relu",)),
        (lambda x: x[1:].to(torch.float32).sum(-1).relu(), ("relu",)),
        (lambda x: x[1:].to(torch.float32, copy=True).sum(-1).relu(), ("sum", "relu")),
        (lambda x: x.t().clone().sum(-1).relu(), ("relu",)),
        (lambda x: x[::2].clone().sum(-1).relu(), ("sum", "relu")),
        (lambda x: x.narrow(1, 1, 2).sum(-1).relu(), ("relu",)),
        (lambda x: x[0].expand(3, -1).sum(-1).relu(), ("relu",)),
        (lambda x: torch.ops.aten.slice.Tensor(x, 0, 0, 6, 2).sum(-1).relu(), ("relu",)),
    ],
    ids=[
        "step",
        "columns",
        "offset-pointwise",
        "already-contiguous",
        "same-device",
        "detach",
        "identity-cast",
        "copy",
        "clone-transpose",
        "clone-strided",
        "narrow",
        "expand",
        "aten-slice",
    ],
)
def test_plain_fx_layout_restrictions_stop_at_fresh_results(monkeypatch, fn, compiled):
    x = torch.arange(-12.0, 12.0).reshape(6, 4)
    run = _cpu_backend(monkeypatch)(torch.fx.symbolic_trace(fn), (x,))
    for value in (x, -x):
        torch.testing.assert_close(run(value), fn(value), check_stride=True)
    (part,) = run.graph_report.partitions
    assert part.targets == compiled and part.compiled_calls == 2 and not part.fallback_calls


@pytest.mark.parametrize(
    "fn,valid,unsupported",
    [
        (lambda x: x + 1, (torch.arange(7.0),), (torch.arange(7),)),
        (lambda x: x.relu().sum(0), (torch.arange(7.0),), (torch.ones(2, 3),)),
        (lambda x: x.mean(-1), (torch.ones(2, 3),), (torch.arange(7.0),)),
        (lambda x, y: torch.cat((x, y), -1), (torch.ones(2), torch.ones(3)), (torch.ones(2), torch.ones(3).half())),
    ],
    ids=["integer", "intermediate-rank", "scalar-mean", "promotion"],
)
def test_partition_rechecks_changed_signature_and_recovers(monkeypatch, fn, valid, unsupported):
    run = _cpu_backend(monkeypatch)(torch.fx.symbolic_trace(fn), valid)
    (part,) = run.graph_report.partitions
    for args in (valid, unsupported, valid):
        torch.testing.assert_close(run(*args), fn(*args))
    assert part.compiled_calls == 2 and part.fallback_calls == 1
    assert part.compiled and part.fallback_reason is None


@pytest.mark.parametrize(
    "fn,shapes",
    [
        (lambda x, w, b: torch.nn.functional.linear(x, w, b), [(3, 4), (5, 4), (5,)]),
        (lambda x, w: torch.nn.functional.linear(x, w), [(2, 3, 4), (5, 4)]),
        (lambda x: (x.sum(), x.amax(-1), x.mean(-1, keepdim=True)), [(7,)]),
        (lambda x: x.softmax(-1), [(4, 5)]),
        (lambda x, y: torch.cat((x, y), -1), [(2, 3), (2, 4)]),
        (lambda x: x + 1, [(7,)]),
        (lambda x, w, b: torch.cat(tensors=(torch.nn.functional.linear(input=x, weight=w, bias=b), x), dim=-1), [(3, 4), (5, 4), (5,)]),
    ],
    ids=["biased-matrix", "bias-free-batch", "vector-reductions", "softmax", "concat", "scalar-add", "keyword-projection-concat"],
)
def test_admitted_neighbors_have_real_ascend_schedules(monkeypatch, fn, shapes):
    args = tuple(torch.empty(shape, device="meta") for shape in shapes)
    gm = torch.fx.symbolic_trace(fn)
    report = _cpu_backend(monkeypatch)(gm, args).graph_report
    assert len(report.partitions) == 1 and not report.native_nodes
    mod = fx_to_relax(gm, args)
    functions = [f for f in mod.functions.values() if isinstance(f, tirx.PrimFunc)]
    assert functions
    for func in functions:
        assert func.attrs["tl.graph_schedule"]


@pytest.mark.parametrize("unary", [torch.sin, lambda x: x.cos()])
def test_native_unary_preserves_facts_for_keyword_linear(monkeypatch, unary):
    gm = torch.fx.symbolic_trace(lambda x, w, b: torch.nn.functional.linear(input=unary(x), weight=w, bias=b).relu())
    args = torch.randn(2, 3, 4), torch.randn(5, 4), torch.randn(5)
    run = _cpu_backend(monkeypatch)(gm, args)
    torch.testing.assert_close(run(*args), gm(*args))
    (part,) = run.graph_report.partitions
    assert part.targets == ("relu",) and part.compiled_calls == 1 and not part.fallback_calls


def test_dtype_query_for_integer_conversion_keeps_float_producer(monkeypatch):
    gm = torch.fx.symbolic_trace(lambda x, y: x.relu().to(y.dtype))
    args = torch.randn(2, 3), torch.arange(3)
    run = _cpu_backend(monkeypatch)(gm, args)
    torch.testing.assert_close(run(*args), gm(*args))
    (part,) = run.graph_report.partitions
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
    (part,) = run.graph_report.partitions
    assert part.targets == ("relu",)
