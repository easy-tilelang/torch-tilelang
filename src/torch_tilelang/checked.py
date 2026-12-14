"""Shared execution contract for kernels with data-dependent addressing."""

import torch
from torch.utils import _pytree

from .compat.tilelang import compile_kernel, describe_kernel
from .frontend import UnsupportedGraphError
from .fx_ops import is_plain_tensor
from .layout import input_offset_alignment


def input_buffers(inputs):
    from tvm import tirx

    if (not all(is_plain_tensor(t) for t in inputs) or inputs[0].device.type != "npu"
            or any(t.device != inputs[0].device for t in inputs)):
        raise UnsupportedGraphError("Expected plain tensors on one NPU")
    if any(input_offset_alignment(t) == 1 for t in inputs):
        raise UnsupportedGraphError("Unaligned indirect input")
    return [tirx.decl_buffer(tuple(t.shape), str(t.dtype).removeprefix("torch."), name=f"input{i}")
            for i, t in enumerate(inputs)]


class CheckedReduction:
    """Caller-owned outputs and one status byte per independent index range."""

    kernel_count = 1
    has_reduction = True

    def __init__(self, func, config, outputs, error_count, structure):
        self.outputs = outputs
        self.error_count = error_count
        self.structure = structure
        self._flat_tuple = structure.type is tuple and structure.num_nodes == structure.num_leaves + 1
        self.kernel = compile_kernel(func, config)
        report = describe_kernel(self.kernel)
        self.kernel_reports = (report,) if report is not None else ()

    def __call__(self, *inputs):
        outputs = [inputs[slot].new_empty(shape) for slot, shape in self.outputs]
        errors = inputs[0].new_empty(self.error_count, dtype=torch.uint8)
        self.kernel(*inputs, *outputs, errors)
        # Mask addresses on device. Never trust a previous invocation's indices.
        if errors.cpu().any().item():
            raise IndexError("Invalid offsets or index outside tensor bounds")
        if self.structure.is_leaf():
            return outputs[0]
        if self._flat_tuple:
            return tuple(outputs)
        return _pytree.tree_unflatten(outputs, self.structure)
