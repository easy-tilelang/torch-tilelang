"""Variable-length work retains its own core budget inside a mixed launch."""

import pytest
import torch

from tests._ir import nodes
from tilelang import tvm
from torch_tilelang import fx_to_relax
from torch_tilelang.concat_fusion import make_concat_candidate
from torch_tilelang.config import _DeviceConfig, _ScheduleConfig
from torch_tilelang.schedules.ascend import schedule_primfunc
from torch_tilelang.schedules.ascend.producer_concat import _task_ranges
from tvm import tirx


def test_copy_volume_does_not_serialize_independent_variable_tasks():
    # A wide copy may share cores, but cannot take cores from either reduction.
    dynamic = _task_ranges([40, 24], 16, {0, 1})
    mixed = _task_ranges([40, 512, 24], 16, {0, 2})
    assert [mixed[0], mixed[2]] == dynamic
    assert mixed[1] == range(16)
    assert _task_ranges([2, 3, 1], 8, {1}) == [range(2), range(2, 5), range(5, 6)]


@pytest.mark.parametrize("config, threads, rounds", [
    (_DeviceConfig(vector_cores=8), 256, 1),
    (_DeviceConfig(vector_cores=1), 1024, 2),
    (_ScheduleConfig(num_cores=8, threads=128), 128, 2),
])
def test_variable_work_concurrency_and_consecutive_tail_tiles(config, threads, rounds):
    def model(ids, offsets, w, skip):
        bags = torch.nn.functional.embedding_bag(ids, w, offsets, mode="sum")
        return torch.cat([bags, skip], dim=1)

    # 15 full tiles and a partial one at 128 threads and 4 lanes.
    batch = 497
    inputs = [torch.arange(batch), torch.arange(batch), torch.randn(batch, 16), torch.randn(batch, 48)]
    candidate = make_concat_candidate(fx_to_relax(torch.fx.symbolic_trace(model), inputs), config)
    func, = (f for f in candidate.functions.values() if isinstance(f, tirx.PrimFunc))
    kernel = schedule_primfunc(func, config)
    bag, copy = (b for b in nodes(kernel, tirx.SBlock) if b.name_hint == "SIMT_VF")

    def thread_axis(block):
        return next(a for a in nodes(block, tirx.AttrStmt)
                    if a.attr_key == "thread_extent" and a.node.thread_tag == "threadIdx.x")

    axis = thread_axis(bag)
    assert int(axis.value) == threads and int(thread_axis(copy).value) == 128
    step = nodes(bag, tirx.For)[-1]
    assert int(step.extent) == rounds
    core = kernel.body.node.var
    row = next(s.indices[0] for s in nodes(bag, tirx.BufferStore) if s.buffer.scope() == "global")
    # Consecutive per-core rounds avoid revisiting the same phase of a
    # grid-periodic distribution of long rows.
    analyzer = tvm.arith.Analyzer()
    for block in range(int(kernel.body.value)):
        for i in range(rounds):
            args = {core: block, step.loop_var: i, axis.node.var: 0}
            start = analyzer.simplify(tirx.stmt_functor.substitute(row, args))
            assert int(start) == (block * rounds + i) * threads // 4
