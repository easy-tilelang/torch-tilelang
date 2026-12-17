"""Checks that need Torch dispatch, physical storage or output layout information."""

import torch

from ..fx_ops import (
    accepts_offset_input, accepts_transpose_input, addmm_partition_reason, example_value, is_plain_tensor, transpose_view_input,
)
from ..layout import LINEAR_NPU_STORAGE_ERROR, has_compact_strides, has_linear_npu_storage, input_layout_reason, is_dense_transpose


_GET_DATA_ATTR = getattr(torch._C._autograd, "_get_data_attr", None)


def input_reason(node, submodules, placeholders, operands):
    if node.op == "call_method" and node.target == "addmm":
        if reason := addmm_partition_reason(node, placeholders):
            return reason
    source = transpose_view_input(node)
    for operand in node.all_input_nodes:
        if operand.op == "call_function" and operand.target is _GET_DATA_ATTR:
            # A .data alias's fake metadata cannot prove the physical format.
            sources = operand.all_input_nodes
            tensor = placeholders.get(sources[0]) if len(sources) == 1 and sources[0].op == "placeholder" else None
            if type(tensor) not in (torch.Tensor, torch.nn.Parameter) or tensor.device.type == "meta":
                return "Cannot determine physical storage for Tensor.data input"
            if not has_linear_npu_storage(tensor):
                return LINEAR_NPU_STORAGE_ERROR
        value = example_value(operand, placeholders)
        if value is None and operand in operands:
            # Never expose internal Meta tensors to user dispatch modes.
            with torch._C.DisableTorchFunction(), torch._C._DisableTorchDispatch():
                value = operands[operand].value
                reason = input_layout_reason(value, allow_storage_offset=True, allow_transpose=True)
                reason = reason or _consumer_reason(node, submodules, source, value)
        else:
            reason = _consumer_reason(node, submodules, source, value)
        if reason:
            return reason
    return None


def _consumer_reason(node, submodules, source, value):
    if source is not None and value is not None and not is_plain_tensor(value):
        return "Matrix transpose views require a standard Torch tensor"
    if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
        return None
    offset = value.storage_offset()
    if type(offset) is not int:
        return "Ascend graph inputs require a static storage offset"
    if source is not None:
        if (value.ndim != 2 or any(type(size) is not int or size <= 1 for size in value.shape)
                or offset or not (has_compact_strides(value) or is_dense_transpose(value))):
            return "Matrix transpose views require a non-degenerate zero-offset dense matrix"
        return None
    if offset and not accepts_offset_input(node, submodules):
        return "Nonzero storage offset requires a read-only elementwise input"
    if is_dense_transpose(value) and not accepts_transpose_input(node, submodules):
        return "Dense 2D transpose inputs require add or out-of-place ReLU"
    return None


def output_reason(node, inputs, output):
    if transpose_view_input(node) is not None:
        return None
    if output.storage_offset() != 0:
        return "TileLang kernels require fresh zero-offset outputs"
    if not has_compact_strides(output) and not (is_dense_transpose(output) and any(is_dense_transpose(arg) for arg in inputs)):
        return "output stride differs from TileLang's contiguous allocation"
    return None
