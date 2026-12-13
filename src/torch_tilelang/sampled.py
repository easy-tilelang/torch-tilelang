"""Prune an unobserved batched product to a list of requested coordinates."""

import operator

import torch
from torch import fx
from torch.utils import _pytree

from .checked import CheckedReduction, input_buffers
from .schedules.ascend.space import sampled_schedules
from .tuning import Tunable
from .frontend import UnsupportedGraphError
from .fx_ops import example_value, is_plain_tensor
from .layout import input_layout_reason


def _operands(product, read):
    if (product.op != "call_function" or product.target is not torch.bmm or product.kwargs
            or len(product.args) != 2 or len(product.users) != 1 or read not in product.users):
        return None
    if read.op != "call_function" or read.target is not operator.getitem or not read.users:
        return None
    key = read.args[1]
    if not isinstance(key, tuple) or len(key) != 3 or key[0] != slice(None):
        return None
    nodes = (*product.args, *key[1:])
    if all(isinstance(n, fx.Node) for n in nodes) and len(set(nodes)) == len(nodes):
        return nodes
    return None


def _compatible(a, b, rows, cols):
    if not all(is_plain_tensor(t) for t in (a, b, rows, cols)) or a.device.type != "npu":
        return False
    if a.ndim != 3 or b.ndim != 3 or rows.ndim != 1 or cols.ndim != 1:
        return False
    # Both contracted axes must be physically contiguous. Treat the right
    # operand as a [batch, columns, K] view without materializing a copy.
    for t in (a, b.transpose(1, 2), rows, cols):
        if (t.device != a.device or (torch.is_grad_enabled() and t.requires_grad)
                or not all(type(v) is int and v > 0 for v in t.shape)
                or t.numel() >= 2**31 or input_layout_reason(t, allow_storage_offset=False) is not None):
            return False
    return (a.dtype == b.dtype == torch.float16 and a.size(0) == b.size(0) and a.size(2) == b.size(1)
            and a.size(2) > 1 and rows.dtype == cols.dtype == torch.int64 and rows.shape == cols.shape
            and rows.numel() < a.size(1) * b.size(2) and a.size(0) * rows.numel() < 2**31)


class _SampledProduct(CheckedReduction):
    def __call__(self, a, b, rows, cols):
        return super().__call__(a, b.transpose(1, 2), rows, cols)


def _build(gm, inputs, config):
    from .schedules.ascend.sampled import schedule_sampled_product

    result = next(n.args[0] for n in gm.graph.nodes if n.op == "output")
    (read,), structure = _pytree.tree_flatten(result)
    nodes = _operands(read.args[0], read)
    if nodes != tuple(n for n in gm.graph.nodes if n.op == "placeholder") or not _compatible(*inputs):
        raise UnsupportedGraphError("Unsupported sampled product layout")
    a, b, rows, cols = inputs
    buffers = input_buffers((a, b.transpose(1, 2), rows, cols))
    func = schedule_sampled_product(buffers, config)
    return _SampledProduct(func, config, [(0, (a.size(0), rows.numel()))], rows.numel(), structure)


def sampled_regions(graph, placeholders):
    for product in graph.nodes:
        args = _operands(product, product.next)
        if args and _compatible(*(example_value(n, placeholders) for n in args)):
            yield (product, product.next), Tunable(_build, sampled_schedules)
