"""Construct explicit comparison plans without changing the public backend."""

from torch_tilelang import semantics, build_runner
from torch_tilelang.device import Schedule
from torch_tilelang.exchange import write
from torch_tilelang.planning import plan, Policy
from torch_tilelang.runtime import KernelPool
from torch_tilelang.selection import validate


def build(gm, inputs, config, *, fused=False, tile=1024):
    schedule = Schedule(threads=max(32, tile // 4))
    graph, groups = plan(semantics.trace(gm, inputs), Policy(inline=fused))
    return build_runner(write(KernelPool().lower(graph, groups, schedule)), config)


def validate_runner(runner, model, inputs):
    validate(runner(*inputs), model(*inputs), inputs)
