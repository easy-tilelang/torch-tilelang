"""Discover single-use matrix products with pure, in-order epilogues."""

import torch
from torch.nn import functional as F

from .compat.tilelang import gemm_dma_reason
from .schedules.ascend.space import gemm_schedules
from .tuning import Tunable
from .frontend import UnsupportedGraphError, fx_to_relax, validate_inputs
from .fusion import make_fusion_candidate
from .fx_ops import example_value, is_plain_tensor
from .runtime import build_runner


def _compatible(inputs):
    if not all(is_plain_tensor(x) for x in inputs):
        return False
    x, weight, *bias = inputs
    if x.ndim != 2 or weight.ndim != 2 or x.dtype not in (torch.float16, torch.bfloat16):
        return False
    if any(t.dtype != x.dtype or not t.is_contiguous() for t in inputs):
        return False
    if x.shape[1] != weight.shape[1] or x.shape[1] == 1 or (bias and bias[0].shape != (weight.shape[0],)):
        return False
    return gemm_dma_reason(x.shape, weight.shape) is None


def _build(gm, inputs, config):
    validate_inputs(inputs)
    if not _compatible(inputs):
        raise UnsupportedGraphError("Unsupported dense product inputs")
    mod = fx_to_relax(gm, inputs, matrix_matmul_only=True)
    candidate = build_runner(make_fusion_candidate(mod), config)
    if candidate.kernel_count != 1:
        raise UnsupportedGraphError("The epilogue did not fuse into the matrix product")
    return candidate


def linear_regions(graph, placeholders):
    for node in graph.nodes:
        if node.op != "call_function" or node.target is not F.linear or len(node.users) != 1:
            continue
        if node.kwargs or len(node.args) not in (2, 3):
            continue
        user = node.next
        if (user not in node.users or not user.users or user.op != "call_function"
                or user.target not in (F.relu, torch.relu) or user.args != (node,)
                or user.kwargs.get("inplace", False) is not False or user.kwargs.keys() - {"inplace"}):
            continue
        operands = node.args[:2] if node.args[-1] is None else node.args
        if not all(isinstance(n, torch.fx.Node) for n in operands) or len(set(operands)) != len(operands):
            continue
        inputs = [example_value(n, placeholders) for n in operands]
        if not all(is_plain_tensor(t) for t in inputs):
            continue
        try:
            validate_inputs(inputs)
        except UnsupportedGraphError:
            continue
        if _compatible(inputs):
            yield (node, user), Tunable(_build, gemm_schedules)
