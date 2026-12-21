"""Exercise dynamic index checks in the real graph executor with CPU kernels."""

import operator

import pytest
import torch

from tests.unit._helpers import _cpu_kernel_compiler
from torch_tilelang import UnsupportedGraphError, build_runner, fx_to_relax
from torch_tilelang.fusion import make_fusion_candidate, validate_runner
from torch_tilelang.fx_ops import bmm_nt, reshape_contiguous
from torch_tilelang.guards import snapshot_replay_inputs


def _runner(gm, args, *, indexed_dot=False):
    launches = []

    def kernel(*operands):
        *data, rows, cols, out = operands
        launches.append((rows, cols))
        scores = bmm_nt(*data) if indexed_dot else data[0]
        out.copy_(scores[:, rows, cols])

    mod = fx_to_relax(gm, args, fuse_gather=indexed_dot)
    return build_runner(mod, kernel_compiler=lambda *_: kernel), launches


@pytest.fixture(params=["gather", "indexed_dot"])
def index_graph(request):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    args = [torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)]
    dot = request.param == "indexed_dot"
    if dot:
        y = graph.placeholder("y")
        args.append(torch.arange(40, dtype=torch.float32).reshape(2, 5, 4))
        x = graph.call_function(bmm_nt, (x, y))
    i, j = graph.placeholder("i"), graph.placeholder("j")
    graph.output(graph.call_function(operator.getitem, (x, (slice(None), i, j))))
    return torch.fx.GraphModule({}, graph), args, dot


@pytest.mark.parametrize("row_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("col_dtype", [torch.int32, torch.int64])
def test_recheck_both_axes_before_launch_and_recover(index_graph, row_dtype, col_dtype):
    gm, data, dot = index_graph
    rows, cols = data[0].shape[1], data[1].shape[1] if dot else data[0].shape[2]
    i = torch.tensor([0, 1, 1], dtype=row_dtype)
    j = torch.tensor([1, 2, 2], dtype=col_dtype)
    args = (*data, i, j)
    runner, launches = _runner(gm, args, indexed_dot=dot)
    assert runner.kernel_count == 1
    torch.testing.assert_close(runner(*args), gm(*args))

    # Reuse the same storage and change a non-leading index after warmup.
    for index, extent in ((i, rows), (j, cols)):
        index[0] = -extent
        index[1] = extent - 1
        limits = torch.iinfo(index.dtype)
        for invalid in (-extent - 1, extent, limits.min, limits.max):
            index[-1] = invalid
            launches.clear()
            with pytest.raises(IndexError):
                runner(*args)
            assert not launches
            index[-1] = -1
            torch.testing.assert_close(runner(*args), gm(*args))


def test_initial_validation_rejects_invalid_indices_before_reference(index_graph):
    gm, data, dot = index_graph
    args = (*data, torch.tensor([0, -4]), torch.tensor([0, 1]))
    runner, launches = _runner(gm, args, indexed_dot=dot)

    def reference(*inputs):
        pytest.fail("Invalid indices reached the reference implementation")

    with pytest.raises(IndexError):
        validate_runner(runner, reference, args)
    assert not launches


def test_shared_index_must_fit_both_axes():
    gm = torch.fx.symbolic_trace(lambda x, i: x[:, i, i])
    x = torch.randn(2, 3, 5)
    i = torch.tensor([-3, -1, 2])
    runner, launches = _runner(gm, (x, i))
    torch.testing.assert_close(runner(x, i), gm(x, i))
    launches.clear()
    i[-1] = 3  # Valid column but invalid row.
    with pytest.raises(IndexError):
        runner(x, i)
    assert not launches


@pytest.mark.parametrize("eliminated", [False, True])
def test_replay_snapshots_reshaped_indices_and_keeps_all_bounds(eliminated):
    def model(x, indices):
        i = indices.reshape(-1)
        gathered = x[:, i, i]
        return x.relu().type_as(gathered) if eliminated else gathered

    gm = torch.fx.symbolic_trace(model)
    x = torch.arange(30.).reshape(2, 3, 5)
    indices = torch.tensor([[-3, 0, 2]], dtype=torch.int32)
    mod = fx_to_relax(gm, (x, indices))
    replay = snapshot_replay_inputs(mod, (x, indices))
    assert replay[0] is x
    torch.testing.assert_close(replay[1], indices)
    indices[0, 1] = 3  # Valid for columns only, including when the gather was eliminated.
    assert replay[1][0, 1].item() == 0
    with pytest.raises(IndexError, match="dimension 1"):
        snapshot_replay_inputs(mod, (x, indices))


def test_host_views_and_kernel_operands_use_distinct_slots():
    # A meta tensor models the compute device without requiring hardware.
    gm = torch.fx.symbolic_trace(lambda x, i, j: (x[:, i, j], x[:, j, i], i, i.view(-1)))
    x = torch.empty((2, 3, 4), device="meta")
    i, j = torch.tensor([0, 1], dtype=torch.int32), torch.tensor([2, -1])
    launches = []

    def kernel(data, rows, cols, out):
        assert rows.device == cols.device == data.device == out.device == x.device
        launches.append((rows, cols))

    runner = build_runner(fx_to_relax(gm, (x, i, j)), kernel_compiler=lambda *_: kernel)
    _, _, original, view = runner(x, i, j)
    assert original is i and view is not i and view.data_ptr() == i.data_ptr()
    assert launches[0][0] is launches[1][1] and launches[0][1] is launches[1][0]
    view[0] = 3
    with pytest.raises(IndexError):
        runner(x, i, j)
    assert len(launches) == 2
    view[0] = 1
    runner(x, i, j)
    assert launches[0][0] is not launches[2][0]


def test_shared_kernel_checks_each_call_site():
    gm = torch.fx.symbolic_trace(lambda x, i, j, k: (x[:, i, j], x[:, i, k]))
    args = (torch.randn(2, 3, 5), torch.tensor([0, 1]), torch.tensor([0, 2]), torch.tensor([1, 3]))
    runner, launches = _runner(gm, args)
    assert runner.kernel_count == 2 and len(runner.kernels) == 1
    torch.testing.assert_close(runner(*args), gm(*args))
    for cols in args[2:]:
        launches.clear()
        cols[-1] = 5
        with pytest.raises(IndexError):
            runner(*args)
        assert all(j is not cols for _, j in launches)
        cols[-1] = -5
        torch.testing.assert_close(runner(*args), gm(*args))


def test_intermediate_index_checked_after_reshape():
    graph = torch.fx.Graph()
    x, i, j = [graph.placeholder(name) for name in ("x", "i", "j")]
    flat = graph.call_function(reshape_contiguous, (i, (3,)))
    graph.output(graph.call_function(operator.getitem, (x, (slice(None), flat, j))))
    gm = torch.fx.GraphModule({}, graph)
    args = (torch.randn(1, 3, 4), torch.tensor([[0, 2, -1]]), torch.tensor([1, -4, 2]))
    runner, launches = _runner(gm, args)
    torch.testing.assert_close(runner(*args), gm(*args))
    launches.clear()
    args[1][0, 1] = -4
    with pytest.raises(IndexError, match="dimension 1"):
        validate_runner(runner, lambda *_: pytest.fail("Invalid index reached reference"), args)
    assert not launches


@pytest.mark.parametrize("consumer", ["addmm", "to", "type_as"])
def test_dead_gather_keeps_input_checks_through_fusion(consumer):
    def model(x, i, j, a, b):
        value = x[:, i.reshape(-1), j]
        if consumer == "addmm":
            return torch.addmm(value, a, b, beta=0)
        return a.half().to(value).relu() if consumer == "to" else a.half().type_as(value).relu()

    gm = torch.fx.symbolic_trace(model)
    args = (torch.full((3, 4, 5), torch.nan), torch.tensor([[1, 2, 3]]), torch.tensor([0, -1, 4]), torch.eye(3), torch.eye(3))
    mod = fx_to_relax(gm, args)
    assert "getitem" not in mod
    runner = build_runner(mod, kernel_compiler=_cpu_kernel_compiler)
    torch.testing.assert_close(runner(*args), gm(*args))
    candidate = build_runner(make_fusion_candidate(mod), kernel_compiler=lambda *_: lambda *_: pytest.fail("Reached kernel"))
    for index, bad in ((args[1][0], 4), (args[2], -6)):
        index[1] = bad
        for plan in (runner, candidate):
            with pytest.raises(IndexError):
                validate_runner(plan, lambda *_: pytest.fail("Reached reference"), args)
        index[1] = -1
        torch.testing.assert_close(runner(*args), gm(*args))


@pytest.mark.parametrize("bag_first", [True, False])
@pytest.mark.parametrize("bag_live", [True, False])
def test_dead_and_live_accesses_check_inputs_in_source_order(bag_first, bag_live):
    def model(x, i, j, table, rows, offsets):
        if bag_first:
            bag = torch.nn.functional.embedding_bag(rows, table, offsets, mode="sum")
        gathered = x[:, i, j]
        if not bag_first:
            bag = torch.nn.functional.embedding_bag(rows, table, offsets, mode="sum")
        return bag.type_as(gathered) if bag_live else gathered.type_as(bag)

    args = (torch.randn(2, 3, 4), torch.tensor([3]), torch.tensor([1]), torch.randn(2, 4), torch.tensor([-1]), torch.tensor([0]))
    mod = fx_to_relax(torch.fx.symbolic_trace(model), args)
    runner = build_runner(mod, kernel_compiler=lambda *_: lambda *_: pytest.fail("Reached kernel"))
    assert runner.kernel_count == 1
    with pytest.raises(RuntimeError if bag_first else IndexError):
        runner(*args)


@pytest.mark.parametrize("i", [torch.tensor([0.0, 1.0]), torch.tensor([0]), torch.tensor([[0, 1]])])
def test_unsupported_index_pair_cannot_enter_specialized_lowering(i):
    gm = torch.fx.symbolic_trace(lambda x, i, j: x[:, i, j])
    with pytest.raises(UnsupportedGraphError, match="Paired indexing"):
        fx_to_relax(gm, [torch.randn(2, 3, 4), i, torch.tensor([0, 1])])


def test_fx_normalization_separates_paired_indices_from_tuple_projection():
    from torch_tilelang.backend import _normalize_paired_indexing
    from torch_tilelang.fx_ops import paired_index

    graph = torch.fx.Graph()
    pair, i, j = (graph.placeholder(name) for name in ("pair", "i", "j"))
    x = graph.call_function(operator.getitem, (pair, 0))
    scores = graph.call_function(operator.getitem, (x, (slice(None), i, j)))
    graph.output(scores)
    gm = torch.fx.GraphModule({}, graph)
    args = ((torch.arange(12).view(1, 3, 4),), torch.tensor([1, -1]), torch.tensor([-1, 0]))
    expected = gm(*args)
    _normalize_paired_indexing(gm)
    assert x.target is operator.getitem
    assert scores.target is paired_index and scores.args == (x, i, j)
    torch.testing.assert_close(gm(*args), expected)
