"""Input identities and names must both survive composition and serialization."""

import torch

from tests._ir import nodes
from tilelang import tvm
from torch_tilelang import fx_to_relax
from torch_tilelang.concat_fusion import make_concat_candidate
from torch_tilelang.schedules.ascend import schedule_primfunc
from tvm import relax, tirx


def _check_abi(model, args, **options):
    mod = fx_to_relax(torch.fx.symbolic_trace(model), args, **options)
    candidate = make_concat_candidate(mod)
    assert candidate is not None and relax.analysis.well_formed(candidate)
    func, = (f for f in candidate.functions.values() if isinstance(f, tirx.PrimFunc))
    restored = tvm.ir.load_json(tvm.ir.save_json(func))
    assert tvm.ir.structural_equal(func, restored) and tirx.analysis.verify_well_formed(restored)
    kernel = schedule_primfunc(restored)
    assert kernel.attrs["tl.graph_schedule"] == "producer_concat"
    assert tirx.analysis.verify_well_formed(kernel)
    aliases = {}
    for i, param in enumerate(kernel.params):
        buf = kernel.buffer_map[param]
        for name in (param.name, buf.name, buf.data.name):
            assert aliases.setdefault(name, i) == i
    inputs = [kernel.buffer_map[p] for p in kernel.params[:-1]]
    reads = {load.buffer for load in nodes(kernel, tirx.BufferLoad) if load.buffer.scope() == "global"}
    assert reads == set(inputs)
    return [tuple(map(int, b.shape)) for b in inputs]


def test_repeated_calls_and_copies_have_independent_slots():
    def combine(x, y):
        return torch.cat([x.relu(), x, y.relu(), x], 1)

    args = [torch.randn(4, 8), torch.randn(4, 8)]
    assert _check_abi(combine, args) == [(4, 8)] * 4


def test_different_shapes_of_constants_from_separate_calls():
    class AddConstants(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("a", torch.randn(4, 8))
            self.register_buffer("b", torch.randn(4, 12))

        def forward(self, x, y):
            return torch.cat([x + self.a, y + self.b], 1)

    args = [torch.randn(4, 8), torch.randn(4, 12)]
    assert _check_abi(AddConstants(), args) == [(4, 8), (4, 8), (4, 12), (4, 12)]


def test_grouped_indirect_reads_keep_shared_indices_in_argument_order():
    def combine(ids, offsets, a, b):
        first = torch.nn.functional.embedding_bag(ids, a, offsets, mode="sum")
        second = torch.nn.functional.embedding_bag(ids, b, offsets, mode="sum")
        return torch.cat([second, first], 1)

    args = [torch.arange(12), torch.arange(6) * 2, torch.randn(16, 4), torch.randn(19, 12)]
    assert _check_abi(combine, args, fuse_bags=True) == [(12,), (6,), (16, 4), (12,), (6,), (19, 12)]
