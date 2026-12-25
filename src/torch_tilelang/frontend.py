"""Offline export. The same semantic analysis and kernel emitters run online."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from tilelang import tvm

from . import semantics
from . import offline  # noqa: F401  Register additional export-only operators.
from .device import Schedule
from .errors import UnsupportedGraphError as UnsupportedGraphError
from .exchange import write
from .guards import check_storage, check_precision
from .ir import reachable
from .planning import MATRIX
from .planning import Policy, plan
from .runtime import KernelPool


def fx_to_relax(
    gm: torch.fx.GraphModule,
    example_inputs: Sequence[torch.Tensor],
    *,
    matrix_matmul_only: bool = False,
    fuse_bags: bool = False,
    fuse_gather: bool = False,
    fuse_normalization: bool = False,
    horizontal_capacity: int = 32,
) -> tvm.IRModule:
    if type(horizontal_capacity) is not int or horizontal_capacity <= 0:
        raise ValueError("horizontal_capacity must be a positive integer")
    graph = semantics.trace(gm, example_inputs, offline=True, matrix_matmul_only=matrix_matmul_only, fuse_normalization=fuse_normalization)
    for tensor in example_inputs:
        if tensor.device.type == "npu" and type(tensor) in (torch.Tensor, torch.nn.Parameter):
            check_storage(tensor)
            check_precision({v.spec.dtype for v in reachable(graph) if v.op in MATRIX}, tensor.device)
    policy = Policy(bags=horizontal_capacity if fuse_bags else 1, sparse=fuse_gather, normalize=fuse_normalization)
    graph, groups = plan(graph, policy)
    alignments = tuple(
        (4 if ref.spec.alignment == 4 else 1) if tensor.storage_offset() else 0
        for ref, tensor in zip(graph.inputs, example_inputs, strict=True)
    )
    return write(KernelPool().lower(graph, groups, Schedule()), offset_alignments=alignments)
