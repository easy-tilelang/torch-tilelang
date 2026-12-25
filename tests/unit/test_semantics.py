"""CPU checks for inferred metadata and use-dependent native boundaries."""

import operator

import pytest
import torch
from torch import fx, nn
from torch.nn import functional as F

from torch_tilelang import semantics
from torch_tilelang.errors import UnsupportedGraphError
from torch_tilelang.ir import leaves


def imported(fn, *inputs):
    gm = fx.symbolic_trace(fn)
    original = str(gm.graph)
    graph = semantics.trace(gm, inputs)
    assert str(gm.graph) == original
    for actual, expected in zip(leaves(graph.outputs), leaves(fn(*inputs)), strict=True):
        assert actual.spec.shape == expected.shape
        assert actual.spec.torch_dtype == expected.dtype
    return graph


def eligibility(fn, *inputs):
    gm = fx.symbolic_trace(fn)
    return [reason is None for reason in semantics.partition(gm, inputs).values()]


def test_arithmetic_reductions_and_casts():
    def fn(x, y, scalar):
        out = (x + y).square() - scalar
        return out.mean(1), out.amax(-1, keepdim=True), (out.sum(-1, dtype=torch.float32), x.softmax(-1, dtype=y.dtype))

    imported(fn, torch.rand(2, 1, 5, dtype=torch.float16), torch.randn(3, 5, dtype=torch.bfloat16), torch.randn(()))
    x = torch.rand(5, dtype=torch.float16)
    imported(lambda x, y: (x + y, x.mean(-1, True), x.sum(), x.amax()), x, torch.randn(()))
    imported(lambda x: (x.sum(-2), x.sum(dim=(-1,))), torch.rand((2, 3, 5, 7)))


def test_shape_normalization_and_aliases():
    graph = imported(lambda x: (x.to(x.dtype), x.view(2, -1), x.t(), x.t().relu()), torch.randn(3, 4))
    (x,) = graph.inputs
    identity, flattened, transpose, activated = graph.outputs
    assert identity is x
    assert flattened.op == transpose.op == "view"
    assert flattened.parents == transpose.parents == (x,)
    assert transpose.spec.transpose and not activated.spec.transpose
    assert transpose.spec.physical == x.spec.shape


def test_read_layout_checked_again_for_rebound_inputs():
    x = torch.randn(4, 3)
    imported(lambda x: (x + 1).relu(), x.t())
    imported(lambda x: F.silu(x), x[1:])
    graph = imported(lambda x: x.sigmoid(), x[:3])
    with pytest.raises(UnsupportedGraphError, match="offset"):
        semantics.check_layouts(graph, (x[1:],))
    unusual = torch.empty_strided((1, 3), (27, 1))
    with pytest.raises(UnsupportedGraphError, match="stride"):
        semantics.trace(fx.symbolic_trace(lambda x, y: x + y), (x[1:], unusual))


def test_lookup_shapes_and_dtypes():
    def fn(x, table, i, j):
        bags = F.embedding_bag(i, table, offsets=j, mode="sum", include_last_offset=True)
        return x[:, i, j], torch.cat((bags, bags), axis=-1).float()

    imported(fn, torch.rand(2, 3, 5), torch.rand(4, 7, dtype=torch.float16), torch.tensor([1, 0, 2]), torch.tensor([0, 0, 3]))


def test_projection_and_transposed_bmm():
    x = torch.randn(2, 3, 5)
    weight = torch.randn(7, 5)
    graph = imported(lambda x, w: F.linear(x, w), x, weight)
    assert graph.outputs.op == "view"
    assert graph.outputs.parents[0].op == "mm"
    y = torch.randn(2, 7, 5)
    graph = imported(lambda x, y: torch.bmm(x, y.transpose(1, 2)), x, y)
    assert graph.outputs.attrs == (True,)
    assert graph.outputs.parents == graph.inputs

    def shared(x, y):
        transposed = y.transpose(1, 2)
        return x.bmm(transposed), transposed

    assert eligibility(shared, x, y)[0] is False


def test_addmm_zero_beta_checks_bias_without_reading():
    def fn(bias, x, y):
        return torch.addmm(bias, x, y, alpha=1, beta=0)

    x, y = torch.randn(3, 4), torch.randn(4, 5)
    graph = imported(fn, torch.full((1, 5), float("nan")), x, y)
    assert graph.outputs.parents == graph.inputs[1:]
    with pytest.raises(UnsupportedGraphError, match="broadcast"):
        semantics.trace(fx.symbolic_trace(fn), (torch.rand(2), x, y))


@pytest.mark.parametrize(
    ("fn", "shape"),
    [
        (lambda x: torch.relu(input=x), (3, 4)),
        (lambda x: torch.add(input=x, other=x), (3, 4)),
        (lambda x: torch.mul(x, x, out=x), (3, 4)),
        (lambda x: F.relu(x, inplace=True), (3, 4)),
        (lambda x: torch.add(x, x, alpha=2), (3, 4)),
        (lambda x: torch.div(x, 3, rounding_mode="floor"), (3, 4)),
        (lambda x: x.to(dtype=torch.float16, copy=True), (3, 4)),
        (lambda x: x.to(device="cpu", dtype=torch.float16), (3, 4)),
        (lambda x: x.softmax(-1, torch.float32), (3, 4)),
        (lambda x: x.sum(0), (3, 4)),
        (lambda x: x.mean(-1), (5,)),
        (lambda x: x.mean(-2), (2, 3, 4, 5)),
        (lambda x: x.sum(-1, dtype=torch.int32), (3, 4)),
        (lambda x: F.gelu(x), (3, 4)),
        (lambda x: x.relu(), (3, 0)),
    ],
)
def test_unsupported_call_is_native_and_rejected_by_direct_import(fn, shape):
    x = torch.randn(shape)
    assert eligibility(fn, x) == [False]
    with pytest.raises(UnsupportedGraphError):
        semantics.trace(fx.symbolic_trace(fn), (x,))


def test_unknown_callable_never_used_for_shape_propagation():
    calls = []

    def user_function(x):
        calls.append(x)
        return x

    # A familiar name must not confer the semantics of a torch function.
    user_function.__name__ = "relu"
    graph = fx.Graph()
    x = graph.placeholder("x")
    user = graph.call_function(user_function, (graph.call_function(torch.exp, (x,)),))
    graph.output((graph.call_function(F.gelu, (user,)), graph.call_function(operator.mul, (user, x))))
    gm = fx.GraphModule({}, graph)
    result = semantics.partition(gm, (torch.randn(5, dtype=torch.bfloat16),))
    assert [r is None for r in result.values()] == [True, False, False, True]
    assert not calls


def test_dtype_queries_cannot_escape_or_straddle_a_native_call():
    def escapes(x, y):
        dtype = y.dtype
        return x.to(dtype).exp(), x.softmax(-1, dtype=dtype), dtype

    def crosses(x, y):
        dtype = y.dtype
        return x.to(dtype).exp(), x.sin(), x.softmax(-1, dtype=dtype)

    args = torch.randn(3), torch.randn(3, dtype=torch.float16)
    assert eligibility(escapes, *args) == [False, False, True, False]
    assert eligibility(crosses, *args) == [False, False, True, False, False]
    assert eligibility(lambda x, y: x.to(y.dtype).relu(), *args) == [True, True, True]
    assert eligibility(lambda x, y: x.to(y).view(-1), *args) == [False, False]


def test_computed_addresses_keep_eager_precision():
    def paired(x, i, j):
        return x.relu()[:, (i.exp() * 2).long(), j]

    def bags(i, weights, offsets):
        return F.embedding_bag((i + 1).int(), weights, offsets=(offsets * 2).long(), mode="sum")

    x, v = torch.randn(2, 3, 7), torch.rand(3)
    assert eligibility(paired, x, v, v.long()) == [True, False, False, False, True]
    assert eligibility(bags, v, x[0], v) == [False, False, False, False, True]


def test_module_parameters_remain_live_and_hooks_are_native():
    gm = fx.symbolic_trace(nn.Sequential(nn.Linear(4, 7), nn.ReLU(), nn.RMSNorm(7)))
    inputs = (torch.randn(2, 4),)
    calls = semantics.partition(gm, inputs)
    assert all(reason is None for reason in calls.values())
    linear, relu, norm = calls
    _, args, _ = semantics.expand_module(gm, linear)
    assert args[1:] == (semantics.ParameterRef("0.weight"), semantics.ParameterRef("0.bias"))
    gm.get_submodule("0").bias = None
    assert semantics.expand_module(gm, linear)[1][2] is None
    hook_calls = []
    hook = gm.get_submodule("1").register_forward_hook(lambda *args: hook_calls.append(args))
    try:
        calls = semantics.partition(gm, inputs)
        assert calls[relu] and calls[norm] is None and not hook_calls
    finally:
        hook.remove()


def test_large_meta_tensors_do_not_require_storage():
    x = torch.empty(65536, 65536, device="meta", dtype=torch.bfloat16)
    assert eligibility(lambda x: F.gelu(x), x) == [False]
    assert eligibility(lambda x: x.sum(-1), x) == [False]
    assert eligibility(lambda x: x.mm(x), x) == [False]


def test_autocast_sensitivity_respects_explicit_dtypes():
    def fn(x):
        return x.sum(-1), x.exp(), x.square(), x.rsqrt(), x.softmax(-1), x.sum(-1, dtype=torch.float16), torch.softmax(x, -1, torch.float16)

    graph = imported(fn, torch.rand((3, 7), dtype=torch.float16))
    assert [v.autocast_sensitive for v in graph.outputs] == [True] * 5 + [False] * 2


def test_native_projection_propagates_shape_and_dtype_through_concat():
    def fn(x, w, b, y):
        return torch.cat((F.linear(x, w, b), y), -1).relu()

    inputs = torch.rand(2, 3, 4), torch.nn.Parameter(torch.rand(5, 4)), torch.rand(5), torch.rand(2, 3, 2, dtype=torch.float16)
    assert eligibility(fn, *inputs) == [False, False, True]


@pytest.mark.parametrize("parts", [lambda x: x.split((3, 3), -1), lambda x: torch.chunk(x, 2, -1), lambda x: x.unbind(-1)])
def test_native_tuple_views_do_not_hide_strided_reads(parts):
    def fn(x, y):
        pieces = parts(x.flatten(-2))
        return pieces[1].relu(), y.square()

    # Taking columns out of multiple rows leaves gaps. The independent
    # operation must remain eligible even though the read stays in Torch.
    assert eligibility(fn, torch.randn(5, 2, 3), torch.randn(8)) == [False, False, False, False, True]


def test_native_result_metadata_excludes_complex_product_but_keeps_real_consumer():
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp

    def fn(x):
        z = torch.view_as_complex(x)
        return torch.view_as_real(z * z).relu()

    gm = fx.symbolic_trace(fn)
    x = torch.randn(3, 4, 2)
    FakeTensorProp(gm).propagate(x)
    decisions = semantics.partition(gm, (x,))
    assert [reason is None for reason in decisions.values()] == [False, False, False, True]


def test_tensor_metadata_override_is_never_run_during_planning():
    x = torch.ones(2, 3)
    x.is_contiguous = lambda: pytest.fail("custom metadata method ran")
    gm = fx.symbolic_trace(lambda x: x.relu())
    assert all(semantics.partition(gm, [x]).values())
    with pytest.raises(UnsupportedGraphError, match="is_contiguous"):
        semantics.trace(gm, [x])


def test_aten_mutation_can_write_an_alias_of_an_index():
    def fn(x, table, dest, i, j):
        torch.ops.aten.copy_.default(dest, x.sum(-1).long())
        return table[:, i, j]

    i = torch.arange(3)
    assert eligibility(fn, torch.rand(3, 2), torch.rand(2, 3, 4), i.view(-1), i, i) == [False, False, False, True]


def test_bag_primary_projection_cannot_escape_across_a_native_boundary():
    def fn(table, i, offsets):
        outputs = torch.ops.aten.embedding_bag.default(table, i, offsets)
        return table.sin(), outputs[0].relu()

    assert eligibility(fn, torch.rand(5, 4), torch.arange(4), torch.tensor([0, 2])) == [False, False, False, True]
