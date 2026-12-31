"""Offline export. The same semantic analysis and kernel emitters run online."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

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
    frozen = {}
    graph = semantics.trace(gm, example_inputs, frozen=frozen, matrix_matmul_only=matrix_matmul_only, fuse_normalization=fuse_normalization)
    device = None
    for tensor in example_inputs:
        if tensor.device.type == "npu" and type(tensor) in (torch.Tensor, torch.nn.Parameter):
            device = tensor.device
            check_storage(tensor)
            check_precision({v.spec.dtype for v in reachable(graph) if v.op in MATRIX}, tensor.device)
    policy = Policy(bags=horizontal_capacity if fuse_bags else 1, sparse=fuse_gather, normalize=fuse_normalization)
    graph, groups = plan(graph, policy)
    alignments = tuple(
        (4 if ref.spec.alignment == 4 else 1) if tensor.storage_offset() else 0
        for ref, tensor in zip(graph.inputs[: len(example_inputs)], example_inputs, strict=True)
    )
    schedule = Schedule().for_device(reachable(graph), device)
    program = KernelPool().lower(graph, groups, schedule)
    if frozen:
        # DLPack shares memory. Own a compact copy even for an existing CPU tensor.
        constants = tuple(
            (ref, tvm.runtime.from_dlpack(x.detach().to("cpu", copy=True, memory_format=torch.contiguous_format)))
            for ref, x in frozen.items()
        )
        program = replace(program, constants=constants)
    return write(program, offset_alignments=alignments)
