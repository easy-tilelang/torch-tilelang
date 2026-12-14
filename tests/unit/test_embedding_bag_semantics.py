"""CPU checks for EmbeddingBag binding, output contracts and FX rewrites."""

from unittest.mock import Mock

import pytest
import torch
from torch.fx.passes.fake_tensor_prop import FakeTensorProp

from torch_tilelang import GraphConfig, UnsupportedGraphError, fx_to_relax
from torch_tilelang.backend import _materialize_embedding_bag_outputs
from torch_tilelang.fusion import kernel_count
from torch_tilelang.fx_ops import embedding_bag_sum

from tests.unit.test_runtime import _cpu_backend


aten = torch.ops.aten


def _inputs(*, last=False):
    return torch.tensor([[2.0], [4.0]]), torch.tensor([0, 1]), torch.tensor([0, 2] if last else [0])


def _trace(model, args):
    gm = torch.fx.symbolic_trace(model)
    FakeTensorProp(gm).propagate(*args)
    return gm


def _assert_native(gm, args):
    original = str(gm.graph)
    _materialize_embedding_bag_outputs(gm)
    assert str(gm.graph) == original
    for grouped in (False, True):
        with pytest.raises(UnsupportedGraphError):
            fx_to_relax(gm, args, fuse_bags=grouped)


@pytest.mark.parametrize(("options", "expected"), [
    ({}, 3.0),
    ({"mode": "sum", "padding_idx": -1}, 2.0),
    ({"mode": "sum", "max_norm": 1.0}, 2.0),
])
def test_functional_options_cannot_be_reinterpreted_as_sum(options, expected):
    # symbolic_trace expands Functional defaults, so explicitly omit mode in FX.
    graph = torch.fx.Graph()
    w, i, o = (graph.placeholder(k) for k in ("w", "i", "o"))
    graph.output(graph.call_function(torch.nn.functional.embedding_bag, (i, w, o), options))
    gm = torch.fx.GraphModule({}, graph)
    args = _inputs()
    saved = args[0].clone()
    _assert_native(gm, args)
    torch.testing.assert_close(args[0], saved)
    torch.testing.assert_close(gm(*args), torch.tensor([[expected]]))


@pytest.mark.parametrize(("model", "expected"), [
    (lambda w, i, o: aten.embedding_bag.default(w, i, o, mode=1)[0], 3.0),
    (lambda w, i, o: aten._embedding_bag.default(w, i, o, False, 2)[0], 4.0),
    (lambda w, i, o: aten._embedding_bag.default(w, i, o, padding_idx=0)[0], 4.0),
    (lambda w, i, o: aten.embedding_bag.padding_idx(w, i, o, False, 0, False, None, False, -1)[0], 2.0),
])
def test_aten_non_sum_or_real_padding_keeps_eager_semantics(model, expected):
    args = _inputs()
    gm = _trace(model, args)
    _assert_native(gm, args)
    torch.testing.assert_close(gm(*args), torch.tensor([[expected]]))


def test_per_sample_weights_cannot_be_dropped():
    args = (*_inputs(), torch.tensor([3.0, 5.0]))
    gm = _trace(lambda w, i, o, p: aten.embedding_bag.default(w, i, o, per_sample_weights=p)[0], args)
    _assert_native(gm, args)
    torch.testing.assert_close(gm(*args), torch.tensor([[26.0]]))


@pytest.mark.parametrize("model", [
    lambda w, i, o: aten.embedding_bag.default(w, i, o)[0],
    lambda w, i, o: aten._embedding_bag.default(weight=w, indices=i, offsets=o, padding_idx=-1)[0],
    lambda w, i, o: aten._embedding_bag_forward_only.default(w, i, o)[0],
    lambda w, i, o: aten.embedding_bag.padding_idx(w, i, o, False, 0, False, None, False, None)[0],
])
def test_safe_aten_primary_lowers_by_overload(model):
    args = _inputs()
    gm = _trace(model, args)
    original = str(gm.graph)
    mod = fx_to_relax(gm, args)
    assert str(gm.graph) == original
    assert tuple(map(int, mod["main"].ret_struct_info.shape.values)) == (1, 1)
    _materialize_embedding_bag_outputs(gm)
    (call,) = [n for n in gm.graph.nodes if n.op == "call_function"]
    assert call.target is embedding_bag_sum
    torch.testing.assert_close(gm(*args), torch.tensor([[6.0]]))


def test_repeated_primary_projections_share_a_single_bag():
    def model(w, i, o):
        bag = aten.embedding_bag.default(w, i, o, include_last_offset=True)
        return bag[0], bag[0]

    args = _inputs(last=True)
    gm = _trace(model, args)
    mod = fx_to_relax(gm, args)
    assert kernel_count(mod) == 1
    assert [tuple(map(int, f.shape.values)) for f in mod["main"].ret_struct_info.fields] == [(1, 1), (1, 1)]
    _materialize_embedding_bag_outputs(gm)
    a, b = gm(*args)
    assert a is b
    torch.testing.assert_close(a, torch.tensor([[6.0]]))


@pytest.mark.parametrize("projection", [None, (1,), (0, 2)])
def test_observable_aten_auxiliary_outputs_keep_tuple_contract(projection):
    def model(w, i, o):
        bag = aten._embedding_bag.default(w, i, o)
        return bag if projection is None else tuple(bag[k] for k in projection)

    args = _inputs()
    _assert_native(_trace(model, args), args)


@pytest.mark.parametrize("target", [aten._embedding_bag.out, aten._embedding_bag_forward_only.out])
def test_out_overload_is_not_elided_even_if_only_primary_result_is_read(target):
    def model(w, i, o, a, b, c, d):
        return target(w, i, o, out0=a, out1=b, out2=c, out3=d)[0]

    out = torch.zeros(1, 1)
    args = (*_inputs(), out, *(torch.empty(n, dtype=torch.int64) for n in (0, 1, 1)))
    gm = _trace(model, args)
    _assert_native(gm, args)
    assert gm(*args) is out
    torch.testing.assert_close(out, torch.tensor([[6.0]]))


def test_opaque_function_named_embedding_bag_is_not_a_known_target():
    def embedding_bag(i, w, o, mode):
        return w + 1

    graph = torch.fx.Graph()
    w, i, o = (graph.placeholder(k) for k in ("w", "i", "o"))
    graph.output(graph.call_function(embedding_bag, (i, w, o), {"mode": "sum"}))
    _assert_native(torch.fx.GraphModule({}, graph), _inputs())


@pytest.mark.parametrize("policy", ["ordered", "conservative"])
def test_backend_preserves_aten_keyword_mean(monkeypatch, policy):
    args = _inputs()
    gm = _trace(lambda w, i, o: aten.embedding_bag.default(w, i, o, mode=1)[0], args)
    backend = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy, fusion="profile"))
    run = backend(gm, args)
    assert not run.graph_report.partitions
    for expected in (3.0, 4.0):
        torch.testing.assert_close(run(*args), torch.tensor([[expected]]))
        args[0].add_(1)


@pytest.mark.parametrize("policy", ["ordered", "conservative"])
def test_backend_renormalizes_weights_once_per_call(monkeypatch, policy):
    def model(w, i, o):
        return torch.nn.functional.embedding_bag(i, w, o, max_norm=1.0, mode="sum")

    args = _inputs()
    gm = _trace(model, args)
    renorm = Mock(wraps=torch.embedding_renorm_)
    monkeypatch.setattr(torch, "embedding_renorm_", renorm)
    backend = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy, fusion="profile"))
    run = backend(gm, args)
    assert not run.graph_report.partitions
    renorm.assert_not_called()
    torch.testing.assert_close(args[0], _inputs()[0])
    for count in (1, 2):
        torch.testing.assert_close(run(*args), torch.tensor([[2.0]]))
        assert renorm.call_count == count
        torch.testing.assert_close(args[0], torch.ones_like(args[0]))
        args[0].mul_(3)


@pytest.mark.parametrize("options", [
    {"include_last_offset": 1},
    {"padding_idx": -1},
    {"mode": False},
    {"unknown": True},
])
def test_noncanonical_aten_arguments_are_not_silently_dropped(options):
    gm = torch.fx.symbolic_trace(lambda w, i, o: aten.embedding_bag.default(w, i, o, **options)[0])
    _assert_native(gm, _inputs())


def test_false_is_not_an_exact_primary_output_selection():
    gm = torch.fx.symbolic_trace(lambda w, i, o: aten.embedding_bag.default(w, i, o)[False])
    _assert_native(gm, _inputs())


@pytest.mark.parametrize("operand", [0, 1, 2])
def test_tensor_roles_are_checked_before_lowering(operand):
    args = list(_inputs())
    args[operand] = args[operand].to(torch.int32 if operand == 0 else torch.float32)
    gm = torch.fx.symbolic_trace(lambda w, i, o: torch.nn.functional.embedding_bag(i, w, o, mode="sum"))
    _assert_native(gm, args)


def test_functional_keywords_and_aten_primary_can_share_a_group():
    def model(w, i, o):
        a = torch.nn.functional.embedding_bag(input=i, weight=w, offsets=o, mode="sum")
        b = aten.embedding_bag.default(weight=w, indices=i, offsets=o, sparse=True)[0]
        return a, b

    args = _inputs()
    gm = _trace(model, args)
    assert kernel_count(fx_to_relax(gm, args, fuse_bags=True)) == 1
    _materialize_embedding_bag_outputs(gm)
    torch.testing.assert_close(gm(*args), model(*args))


def test_bag_length_must_fit_the_scheduled_int32_loop():
    gm = torch.fx.symbolic_trace(lambda w, i, o: torch.nn.functional.embedding_bag(i, w, o, mode="sum"))
    w, _, o = _inputs()
    huge = torch.empty(2**31, dtype=torch.int64, device="meta")
    _assert_native(gm, (w, huge, o))


def test_unselected_operator_packet_is_not_a_single_tensor():
    gm = torch.fx.symbolic_trace(lambda w, i, o: aten.embedding_bag(w, i, o)[0])
    _assert_native(gm, _inputs())
