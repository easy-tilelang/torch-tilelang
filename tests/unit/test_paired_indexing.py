"""Exercise paired indices in the graph executor with CPU and meta tensors."""

import operator

import pytest
import torch

from torch_tilelang import UnsupportedGraphError, build_runner, fx_to_relax, semantics
from torch_tilelang.planning import Policy, plan


def _runner(gm, args, *, indexed_dot=False):
    launches = []

    def kernel(*operands):
        if len(operands) == 3:
            x, rows, out = operands
            data, cols = (x,), rows
        else:
            *data, rows, cols, out = operands
        launches.append((rows, cols))
        scores = torch.bmm(data[0], data[1].transpose(1, 2)) if indexed_dot else data[0]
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
        x = graph.call_function(torch.bmm, (x, graph.call_method("transpose", (y, 1, 2))))
    i, j = graph.placeholder("i"), graph.placeholder("j")
    graph.output(graph.call_function(operator.getitem, (x, (slice(None), i, j))))
    return torch.fx.GraphModule({}, graph), args, dot


@pytest.mark.parametrize("row_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("col_dtype", [torch.int32, torch.int64])
def test_reuse_reads_live_indices_at_both_axis_boundaries(index_graph, row_dtype, col_dtype):
    gm, data, dot = index_graph
    rows, cols = data[0].shape[1], data[1].shape[1] if dot else data[0].shape[2]
    i = torch.tensor([0, 1, 1], dtype=row_dtype)
    j = torch.tensor([1, 2, 2], dtype=col_dtype)
    args = (*data, i, j)
    runner, launches = _runner(gm, args, indexed_dot=dot)
    assert runner.kernel_count == 1
    torch.testing.assert_close(runner(*args), gm(*args))

    # Mutate each vector in place after warmup, including both valid extremes.
    for index, extent in ((i, rows), (j, cols)):
        index[0] = -extent
        index[1] = extent - 1
        index[-1] = -1
        torch.testing.assert_close(runner(*args), gm(*args))
    assert len(launches) == 3


def test_device_indices_reach_kernel_without_host_readback(index_graph):
    gm, data, dot = index_graph
    # Meta tensors cannot be copied to CPU or read as Python scalars.
    args = tuple(t.to("meta") for t in (*data, torch.tensor([0, -1]), torch.tensor([0, 1])))
    runner, launches = _runner(gm, args, indexed_dot=dot)
    assert runner(*args).shape == (2, 2)
    ((i, j),) = launches
    assert i is args[-2] and j is args[-1]


def test_shared_index_is_passed_to_both_axes():
    gm = torch.fx.symbolic_trace(lambda x, i: x[:, i, i])
    x = torch.randn(2, 3, 5)
    i = torch.tensor([-3, -1, 2])
    runner, launches = _runner(gm, (x, i))
    torch.testing.assert_close(runner(x, i), gm(x, i))
    ((rows, cols),) = launches
    assert rows is cols is i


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
    view[0] = 1
    runner(x, i, j)
    assert len(launches) == 4
    assert launches[0][0] is not launches[2][0]


def test_shared_kernel_uses_distinct_operands_per_call():
    gm = torch.fx.symbolic_trace(lambda x, i, j, k: (x[:, i, j], x[:, i, k]))
    args = (torch.randn(2, 3, 5), torch.tensor([0, 1]), torch.tensor([0, 2]), torch.tensor([1, 3]))
    runner, launches = _runner(gm, args)
    assert runner.kernel_count == 2 and len(runner.kernels) == 1
    torch.testing.assert_close(runner(*args), gm(*args))
    for cols in args[2:]:
        cols[-1] = -5
        torch.testing.assert_close(runner(*args), gm(*args))
        assert launches[-2][1] is args[2] and launches[-1][1] is args[3]


def test_reshaped_index_tracks_input_storage():
    graph = torch.fx.Graph()
    x, i, j = [graph.placeholder(name) for name in ("x", "i", "j")]
    flat = graph.call_function(torch.reshape, (i, (3,)))
    graph.output(graph.call_function(operator.getitem, (x, (slice(None), flat, j))))
    gm = torch.fx.GraphModule({}, graph)
    args = (torch.randn(1, 3, 4), torch.tensor([[0, 2, -1]]), torch.tensor([1, -4, 2]))
    runner, launches = _runner(gm, args)
    torch.testing.assert_close(runner(*args), gm(*args))
    args[1][0, 1] = -3
    torch.testing.assert_close(runner(*args), gm(*args))
    assert launches[-1][0].data_ptr() == args[1].data_ptr()


@pytest.mark.parametrize("consumer", ["addmm", "to", "type_as"])
def test_dead_gather_is_eliminated_before_fusion(consumer):
    def model(x, i, j, a, b):
        value = x[:, i.reshape(-1), j]
        if consumer == "addmm":
            return torch.addmm(value, a, b, beta=0)
        return a.half().to(value).relu() if consumer == "to" else a.half().type_as(value).relu()

    gm = torch.fx.symbolic_trace(model)
    args = (torch.full((3, 4, 5), torch.nan), torch.tensor([[1, 2, 3]]), torch.tensor([0, -1, 4]), torch.eye(3), torch.eye(3))
    mod = fx_to_relax(gm, args)

    def compiler(func, _):
        op = str(func.attrs["tl.operation"])
        if op == "mm":
            return lambda a, b, out: out.copy_(a @ b)
        if op == "relu":
            return lambda x, out: out.copy_(x.relu())
        assert op == "cast"
        return lambda x, out: out.copy_(x)

    runner = build_runner(mod, kernel_compiler=compiler)
    torch.testing.assert_close(runner(*args), gm(*args))
    _, groups = plan(semantics.trace(gm, args), Policy(inline=True, sparse=True))
    assert all(node.op != "gather" for g in groups for node in g.nodes)


@pytest.mark.parametrize("bag_live", [True, False])
def test_only_live_index_operation_is_launched(bag_live):
    def model(x, i, j, table, rows, offsets):
        bag = torch.nn.functional.embedding_bag(rows, table, offsets, mode="sum")
        gathered = x[:, i, j]
        return bag.type_as(gathered) if bag_live else gathered.type_as(bag)

    tensors = (torch.randn(2, 3, 4), torch.tensor([2]), torch.tensor([1]), torch.randn(2, 4), torch.tensor([1]), torch.tensor([0]))
    args = tuple(t.to("meta") for t in tensors)
    mod = fx_to_relax(torch.fx.symbolic_trace(model), args)
    launches = []
    runner = build_runner(mod, kernel_compiler=lambda *_: lambda *inputs: launches.append(inputs))
    assert runner.kernel_count == 1
    runner(*args)
    (operands,) = launches
    assert operands[0] is (args[4] if bag_live else args[0])


@pytest.mark.parametrize("i", [torch.tensor([0.0, 1.0]), torch.tensor([0]), torch.tensor([[0, 1]])])
def test_unsupported_index_pair_cannot_enter_specialized_lowering(i):
    gm = torch.fx.symbolic_trace(lambda x, i, j: x[:, i, j])
    with pytest.raises(UnsupportedGraphError, match="expected|index|indices"):
        fx_to_relax(gm, [torch.randn(2, 3, 4), i, torch.tensor([0, 1])])


def test_fx_normalization_separates_paired_indices_from_tuple_projection():

    graph = torch.fx.Graph()
    pair, i, j = (graph.placeholder(name) for name in ("pair", "i", "j"))
    x = graph.call_function(operator.getitem, (pair, 0))
    scores = graph.call_function(operator.getitem, (x, (slice(None), i, j)))
    graph.output(scores)
    gm = torch.fx.GraphModule({}, graph)
    args = ((torch.arange(12).view(1, 3, 4),), torch.tensor([1, -1]), torch.tensor([-1, 0]))
    expected = gm(*args)
    reasons = semantics.partition(gm, args)
    assert reasons[x] and reasons[scores] is None
    assert x.target is scores.target is operator.getitem
    torch.testing.assert_close(gm(*args), expected)
