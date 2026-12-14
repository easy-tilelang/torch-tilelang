"""Exercise dynamic index checks in the real graph executor with CPU kernels."""

import operator

import pytest
import torch

from torch_tilelang import UnsupportedGraphError, build_runner, fx_to_relax
from torch_tilelang.fusion import validate_runner
from torch_tilelang.fx_ops import bmm_nt, reshape_contiguous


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
