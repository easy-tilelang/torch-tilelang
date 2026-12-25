"""Producer motion must fit the original partition's peak temporary storage."""

import pytest
import torch

from torch_tilelang import fx_to_relax
from torch_tilelang.concat_fusion import make_concat_candidate
from torch_tilelang.fusion import kernel_count
from torch_tilelang.fx_ops import bmm_nt
from torch_tilelang.schedules.ascend.producer_concat import MARKER
from tvm import relax


@pytest.mark.parametrize("sibling", [False, True])
def test_independent_gathers_do_not_pin_their_source_matrices(sibling):
    def model(a, b, c, d, w, i, j, skip):
        parts = [torch.bmm(x, w)[:, i, j] for x in (a, b, c, d)]
        if sibling:
            parts.append(torch.relu(skip))
        return torch.cat(parts, 1)

    inputs = [*(torch.randn(4, 64, 32) for _ in range(4)), torch.randn(4, 32, 64),
              torch.tensor([0, 2]), torch.tensor([1, 3]), torch.randn(4, 2)]
    mod = fx_to_relax(torch.fx.symbolic_trace(model), inputs)
    notes = []
    candidate = make_concat_candidate(mod, notes=notes)
    assert len(notes) == 1 and "skipped 4" in notes[0] and "peak live bytes" in notes[0]
    # Even moving only the final gather retains its matrix across the larger
    # cat output allocation. The independent activation can still write directly.
    if sibling:
        assert kernel_count(candidate) == kernel_count(mod) - 1
        assert "relu" not in candidate and "getitem" in candidate
    else:
        assert candidate is None


@pytest.mark.parametrize("shared", [False, True])
def test_gather_through_a_view_tracks_the_underlying_storage(shared):
    def model(x, w, i, j, skip):
        scores = torch.bmm(x, w).view(4, 32, 128)
        other = scores[:, j, i] if shared else skip
        return torch.cat([scores[:, i, j], other], 1)

    inputs = [torch.randn(4, 64, 32), torch.randn(4, 32, 64),
              torch.tensor([0, 2]), torch.tensor([1, 3]), torch.randn(4, 2)]
    candidate = make_concat_candidate(fx_to_relax(torch.fx.symbolic_trace(model), inputs))
    if shared:
        # Two gathers share one allocation. The cat replaces both small outputs.
        assert kernel_count(candidate) == 2 and "getitem" not in candidate
    else:
        assert candidate is None


def test_overlapping_extensions_at_different_concats_share_one_budget():
    def model(x, y, z, i, j, skip):
        retained = z.relu().sum(-1)
        first = x.relu()[:, i, j]
        second = y.relu()[:, i, j]
        return torch.cat([first, skip], 1), torch.cat([second, skip], 1), retained

    # Per row, the reduction establishes a peak of 33 + 1 floats. Moving
    # either gather alone fits. Moving both needs 16 + 16 + 2 + 1 at cat #1.
    inputs = [torch.randn(4, 4, 4), torch.randn(4, 4, 4), torch.randn(4, 33),
              torch.tensor([0]), torch.tensor([1]), torch.randn(4, 1)]
    mod = fx_to_relax(torch.fx.symbolic_trace(model), inputs)
    candidate = make_concat_candidate(mod)
    assert kernel_count(candidate) == kernel_count(mod) - 1


def test_grouped_outputs_then_indexed_dot_share_the_original_peak():
    def model(x, ids, starts, a, b, i, j):
        x = torch.relu(x)
        bags = [torch.nn.functional.embedding_bag(ids, table, starts, mode="sum") for table in (a, b)]
        features = torch.cat([x, *bags], 1).view(4, 3, 8)
        pairs = bmm_nt(features, features)[:, i, j]
        return torch.cat([x, pairs], 1)

    graph = torch.fx.Tracer(autowrap_functions=(bmm_nt,)).trace(model)
    inputs = [torch.randn(4, 8), torch.arange(8), torch.arange(4) * 2, torch.randn(11, 8),
              torch.randn(12, 8), torch.tensor([1, 2, 2]), torch.tensor([0, 0, 1])]
    mod = fx_to_relax(torch.fx.GraphModule({}, graph), inputs, fuse_bags=True, fuse_gather=True)
    candidate = make_concat_candidate(mod)
    assert relax.analysis.well_formed(candidate)
    assert (kernel_count(mod), kernel_count(candidate)) == (5, 3)
    assert sum(1 for func in candidate.functions.values() if func.attrs and MARKER in func.attrs) == 2
