"""Selective sum-bag and indexed batched dot fusion without device execution."""

import operator

import pytest
import torch

from torch_tilelang.frontend import fx_to_relax
from torch_tilelang.fusion import kernel_count
from torch_tilelang.fx_ops import bmm_nt


def test_grouped_bags_preserve_four_output_shapes():
    def model(a, b, c, d, idx, off):
        return tuple(torch.nn.functional.embedding_bag(idx, w, off, mode="sum") for w in (a, b, c, d))

    gm = torch.fx.symbolic_trace(model)
    inputs = [torch.randn(20 + i, i * 4) for i in range(1, 5)] + [torch.arange(8), torch.arange(4) * 2]
    base = fx_to_relax(gm, inputs)
    grouped = fx_to_relax(gm, inputs, fuse_bags=True)
    assert kernel_count(base) == 4
    assert kernel_count(grouped) == 1
    assert len(grouped["embedding_bag4"].params) == 16
    assert [tuple(map(int, info.shape.values)) for info in grouped["main"].ret_struct_info.fields] == [
        (4, 4), (4, 8), (4, 12), (4, 16)
    ]


def test_include_last_offset_keeps_separate_bags():
    def model(a, b, c, d, idx, off):
        return tuple(torch.nn.functional.embedding_bag(idx, w, off, mode="sum", include_last_offset=True)
                     for w in (a, b, c, d))

    gm = torch.fx.symbolic_trace(model)
    inputs = [torch.randn(12, 4) for _ in range(4)] + [torch.arange(8), torch.arange(5) * 2]
    assert kernel_count(fx_to_relax(gm, inputs, fuse_bags=True)) == 4


@pytest.mark.parametrize("shared,width,expected", [(False, 16, 1), (True, 16, 2), (False, 64, 2)])
def test_indexed_dot_requires_single_use_small_contraction(shared, width, expected):
    graph = torch.fx.Graph()
    lhs, rhs, ii, jj = [graph.placeholder(name) for name in ("lhs", "rhs", "ii", "jj")]
    product = graph.call_function(bmm_nt, (lhs, rhs))
    pairs = graph.call_function(operator.getitem, (product, (slice(None), ii, jj)))
    graph.output((product, pairs) if shared else pairs)
    gm = torch.fx.GraphModule({}, graph)
    args = [torch.randn(4, 5, width), torch.randn(4, 7, width), torch.arange(4), torch.arange(4)]
    assert kernel_count(fx_to_relax(gm, args)) == 2
    mod = fx_to_relax(gm, args, fuse_gather=True)
    assert kernel_count(mod) == expected
    assert ("indexed_dot" in mod) == (expected == 1)
