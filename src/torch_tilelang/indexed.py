"""FX semantics of an indirect read followed by a segmented sum."""

from __future__ import annotations

import inspect

import torch
from torch import fx
from torch.utils import _pytree
from torch.nn import functional as F

from .fx_ops import example_value, is_plain_tensor
from .layout import input_layout_reason
from .frontend import UnsupportedGraphError
from .checked import CheckedReduction, input_buffers


def operands(node: fx.Node):
    """Bind the functional calls produced by both Dynamo and nn.EmbeddingBag."""
    if node.op != "call_function" or node.target is not F.embedding_bag:
        return None
    try:
        bound = inspect.signature(node.target).bind(*node.args, **node.kwargs)
    except TypeError:
        return None
    bound.apply_defaults()
    args = bound.arguments
    if (not isinstance(args["mode"], str) or args["mode"] != "sum" or args["max_norm"] is not None or args["padding_idx"] is not None
            or args["per_sample_weights"] is not None or args["include_last_offset"] is not False
            or args["scale_grad_by_freq"] is not False or args["sparse"] is not False):
        return None
    inputs = args["weight"], args["input"], args["offsets"]
    return inputs if all(isinstance(x, fx.Node) for x in inputs) else None


def compatible(table, indices, offsets):
    tensors = (table, indices, offsets)
    if not all(is_plain_tensor(t) for t in tensors):
        return False
    if table.ndim != 2 or indices.ndim != 1 or offsets.ndim != 1:
        return False
    if table.dtype not in (torch.float16, torch.float32) or indices.dtype != offsets.dtype:
        return False
    if indices.dtype not in (torch.int32, torch.int64):
        return False
    return all(
        t.device == table.device and not (torch.is_grad_enabled() and t.requires_grad)
        and all(type(d) is int and d > 0 for d in t.shape)
        and t.numel() < 2**31 and input_layout_reason(t, allow_storage_offset=False) is None
        for t in tensors
    )


def match(node, placeholders):
    inputs = operands(node)
    if inputs is None:
        return False
    values = [example_value(n, placeholders) for n in inputs]
    return compatible(*values) and values[0].device.type == "npu"


def build_indexed_sums(gm, inputs, config):
    """Bind the scheduled outputs in FX return order, including shared inputs."""
    from .schedules.ascend.indexed import schedule_indexed_sums

    buffers = input_buffers(inputs)
    slots = {node: i for i, node in enumerate(n for n in gm.graph.nodes if n.op == "placeholder")}
    result = next(n.args[0] for n in gm.graph.nodes if n.op == "output")
    nodes, structure = _pytree.tree_flatten(result)
    groups = [tuple(slots[n] for n in operands(node)) for node in nodes]
    if any(not compatible(*(inputs[i] for i in g)) for g in groups):
        raise UnsupportedGraphError("Incompatible indexed reduction input")
    outputs = [(w, (inputs[o].numel(), inputs[w].size(1))) for w, _, o in groups]
    count = sum(shape[0] for _, shape in outputs)
    func = schedule_indexed_sums(buffers, groups, config)
    return CheckedReduction(func, config, outputs, count, structure)
