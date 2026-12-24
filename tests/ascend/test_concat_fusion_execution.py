"""Exercise the optional graph rewrite and execute its fused kernels directly."""

import json
import operator

import pytest
import torch

import tilelang.testing
from tests.ascend._helpers import _assert_exact_values, _assert_graph_kernels, _capture_backend, _capture_kernels
from tests.ascend._targets import assert_kernel_backends, runtime_targets
from torch_tilelang import GraphConfig, build_runner, fx_to_relax
from torch_tilelang.concat_fusion import make_concat_candidate
from torch_tilelang.fx_ops import bmm_nt


def _fused_runner(model, args, target, **options):
    graph = model if isinstance(model, torch.fx.GraphModule) else torch.fx.symbolic_trace(model)
    mod = fx_to_relax(graph, args, **options)
    runner = build_runner(make_concat_candidate(mod), GraphConfig(target=target))
    assert runner.kernel_count == 1
    (kernel,) = runner.kernels.values()
    assert_kernel_backends([kernel], target)
    assert kernel.prim_func.attrs["tl.graph_schedule"] == "producer_concat"
    return runner


@tilelang.testing.requires_ascend
@runtime_targets
@torch.inference_mode()
def test_profile_mixed_producers_and_reuse_live_indices(target, monkeypatch):
    def model(x, bias, skip, scores, rows, cols):
        return torch.cat([x + bias, skip, scores[:, rows, cols]], -1)

    torch._dynamo.reset()
    kernels = _capture_kernels(monkeypatch)
    backend, reports = _capture_backend(GraphConfig(target=target))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    rows = torch.tensor([0, 2, 2, 1, 0], device="npu")
    cols = torch.tensor([4, 1, 1, 3, 2], device="npu")
    args = [torch.randn(shape, device="npu") for shape in [(67, 8), (8,), (67, 3), (67, 3, 5)]]
    for step in range(2):
        if step:
            rows[0], cols[1] = -1, -5
            args[1].neg_()
        torch.testing.assert_close(compiled(*args, rows, cols), model(*args, rows, cols), rtol=0, atol=0)
    # The device timer can legitimately prefer the original plan.
    _assert_graph_kernels(reports, kernels, target, {"producer_concat"})


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("axis", [0, 1])
def test_same_function_two_calls_and_copy(target, axis):
    def model(a, skip, b):
        return torch.cat([torch.relu(a), skip, torch.relu(b)], axis)

    shape = [17, 3, 5]
    shape[axis] = 1
    args = [torch.randn(s, device="npu") for s in [(17, 3, 5), shape, (17, 3, 5)]]
    args[1][0, 0, :3].copy_(torch.tensor([0., -0., float("nan")], device="npu"))
    runner = _fused_runner(model, args, target)
    actual = runner(*args)
    assert actual.is_contiguous()
    _assert_exact_values(actual.cpu(), model(*args).cpu())


@tilelang.testing.requires_ascend
@runtime_targets
def test_reordered_group_with_unaligned_copy_and_empty_bags(target):
    def model(ids, offsets, a, b, skip):
        x = torch.nn.functional.embedding_bag(ids, a, offsets, mode="sum")
        y = torch.nn.functional.embedding_bag(ids, b, offsets, mode="sum")
        return torch.cat([y, skip, x], 1)

    ids = torch.tensor([7, 0, 0, 3, 4, 1], device="npu")
    offsets = torch.tensor([0, 0, 2, 5, 6], device="npu")
    args = [ids, offsets, *(torch.randint(-4, 5, s, device="npu").float() for s in [(8, 4), (9, 12), (5, 3)])]
    runner = _fused_runner(model, args, target, fuse_bags=True)
    torch.testing.assert_close(runner(*args), model(*args), rtol=0, atol=0)
    offsets.copy_(torch.tensor([0, 1, 4, 4, 4], device="npu"))
    ids.fill_(2)
    torch.testing.assert_close(runner(*args), model(*args), rtol=0, atol=0)


@tilelang.testing.requires_ascend
@runtime_targets
def test_single_bag_and_elementwise_use_local_rows(target):
    def model(ids, offsets, table, other):
        bags = torch.nn.functional.embedding_bag(ids, table, offsets, mode="sum", include_last_offset=True)
        return torch.cat([torch.relu(other), bags], 0)

    args = [torch.tensor([3, 2, 2, 1, 2], device="npu"), torch.tensor([0, 0, 3, 5], device="npu"),
            torch.randint(-4, 5, (4, 8), device="npu").float(), torch.randn(2, 8, device="npu")]
    runner = _fused_runner(model, args, target)
    for start in (3, 1):
        args[1][2] = start
        torch.testing.assert_close(runner(*args), model(*args), rtol=0, atol=0)


@tilelang.testing.requires_ascend
@runtime_targets
@torch.inference_mode()
def test_selected_rewrite_reuses_materialized_producer(target, kernel_count_timer, tmp_path):
    def model(x, y):
        shared = torch.relu(x)
        return torch.cat([shared, y + shared], 1), shared

    torch._dynamo.reset()
    backend, reports = _capture_backend(GraphConfig(target=target, debug=str(tmp_path)))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    for _ in range(2):
        args = [torch.randn(37, 8, device="npu") for _ in range(2)]
        torch.testing.assert_close(compiled(*args), model(*args), rtol=0, atol=0)
    (report,) = reports
    (part,) = report.partitions
    assert (3, 2) in kernel_count_timer
    assert part.kernel_count == 2 and part.compiled_calls == 2 and not part.fallback_calls
    assert "producer_concat" in part.kernels[-1].name
    path, = tmp_path.glob("graph-*/report.json")
    part, = json.loads(path.read_text())["partitions"].values()
    version, = part["versions"]
    assert not version["warnings"] and not version["unmapped"]
    assert [len(launch["fx"]) for launch in version["launches"]] == [1, 2]


@tilelang.testing.requires_ascend
@runtime_targets
def test_indexed_dot_with_shifted_vector_stores(target):
    graph = torch.fx.Graph()
    x, y, i, j, extra = [graph.placeholder(name) for name in ("x", "y", "i", "j", "extra")]
    scores = graph.call_function(bmm_nt, (x, y))
    pairs = graph.call_function(operator.getitem, (scores, (slice(None), i, j)))
    activation = graph.call_function(torch.relu, (extra,))
    graph.output(graph.call_function(torch.cat, ([pairs, activation], -1)))
    model = torch.fx.GraphModule({}, graph)
    # Six results per row shift the naturally aligned eight-wide branch by two lanes.
    args = [torch.randn(37, n, 8, device="npu") for n in (3, 5)]
    args += [torch.tensor([1, 1, -3, -1, 0, 0], device="npu"), torch.tensor([0, 0, -5, -2, 4, 3], device="npu"),
             torch.randn(37, 8, device="npu")]
    runner = _fused_runner(model, args, target, fuse_gather=True)
    (kernel,) = runner.kernels.values()
    assert tuple(map(int, kernel.prim_func.attrs["tl.graph_vector_widths"])) == (1, 2)
    for last in (0, -1):
        args[2][-1] = last
        reference = model(*(v.cpu() for v in args))
        torch.testing.assert_close(runner(*args).cpu(), reference, rtol=1e-4, atol=1e-5)
