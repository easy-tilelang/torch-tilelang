"""Inspect or execute an explicit fusion proposal, independent of timing."""

import torch
import tilelang

from torch_tilelang import GraphConfig, semantics
from torch_tilelang.device import Schedule
from torch_tilelang.planning import Policy, plan
from torch_tilelang.runtime import KernelPool, TorchGraphRunner


def lower(fn, samples, schedule=Schedule(), *, normalize=False):
    gm = fn if isinstance(fn, torch.fx.GraphModule) else torch.fx.symbolic_trace(fn)
    graph = semantics.trace(gm, samples, fuse_normalization=normalize)
    graph, groups = plan(graph, Policy(inline=True, normalize=normalize))
    return KernelPool().lower(graph, groups, schedule)


def single(fn, samples, schedule=Schedule(), *, normalize=False):
    program = lower(fn, samples, schedule, normalize=normalize)
    (kernel,) = (f for f in program.functions if f is not None)
    return kernel


def executable(program, target):
    return TorchGraphRunner(program, GraphConfig(target=target), KernelPool())


def source(kernel, target):
    return tilelang.lower(kernel, target=target).kernel_source
