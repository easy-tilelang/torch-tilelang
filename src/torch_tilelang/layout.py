"""Torch input layout facts carried from FX specialization to Ascend scheduling."""

from __future__ import annotations

import torch
from torch._subclasses.fake_tensor import FakeTensor


OFFSET_ALIGNMENT_ATTR = "torch_tilelang.input_offset_alignments"
KERNEL_ALIGNMENT_ATTR = "torch_tilelang.read_alignment"
TRANSPOSE_INPUTS_ATTR = "torch_tilelang.transposed_inputs"
TRANSPOSE_OUTPUTS_ATTR = "torch_tilelang.transposed_outputs"
CPU_TRANSPOSE_OUTPUTS_ATTR = "torch_tilelang.cpu_transposed_outputs"
TRANSPOSE_LAYOUT_ERROR_ATTR = "torch_tilelang.transpose_layout_error"
TIR_TRANSPOSE_ATTR = "torch_tilelang.transposed_buffers"
TRANSPOSE_VIEWS_ATTR = "torch_tilelang.has_transpose_views"
TRANSPOSE_VIEW_SYMBOL = "torch_tilelang.transpose_view"
_LINEAR_FORMATS = (0, 2, 30, 35, 47)
LINEAR_NPU_STORAGE_ERROR = "Ascend graph inputs require linear NPU storage"


def is_transpose_view_call(expr) -> bool:
    """Identify the graph executor's explicit storage-sharing instruction."""
    from tvm import relax

    return (
        isinstance(expr, relax.Call) and getattr(expr.op, "name", None) == "relax.call_pure_packed"
        and len(expr.args) == 2 and isinstance(expr.args[0], relax.ExternFunc)
        and expr.args[0].global_symbol == TRANSPOSE_VIEW_SYMBOL
    )


def is_dense_transpose(value: torch.Tensor) -> bool:
    """Recognize the zero-offset transpose of an ordinary dense matrix."""
    if value.layout != torch.strided or value.ndim != 2 or any(type(size) is not int or size <= 1 for size in value.shape):
        return False
    offset = value.storage_offset()
    strides = value.stride()
    return type(offset) is int and offset == 0 and all(type(s) is int for s in strides) and strides == (1, value.shape[0])


def has_linear_npu_storage(value: torch.Tensor) -> bool:
    """Torch strides describe raw addresses only for unblocked, axis-ordered storage."""
    if value.layout != torch.strided:
        return False
    if value.device.type != "npu" or isinstance(value, FakeTensor):
        return True
    # The format query itself goes through Torch dispatch. A subclass can
    # override it even when ordinary arithmetic on the tensor works.
    if type(value) not in (torch.Tensor, torch.nn.Parameter):
        return False
    from torch_npu import get_npu_format

    # ACL NCHW, ND, NCDHW, NC and NCL all store logical axes in order.
    # FRACTAL_NZ, for example, reports the very same Torch shape and stride.
    return int(get_npu_format(value)) in _LINEAR_FORMATS


def make_static_guard(inputs):
    """Fast cache hit for aligned NPU tensors. Misses use the full signature path."""
    if not inputs or not all(
        type(t) in (torch.Tensor, torch.nn.Parameter) and t.device.type == "npu"
        and t.layout == torch.strided and not t.storage_offset() and not t.is_neg()
        and input_offset_alignment(t) == 0 for t in inputs
    ):
        return None
    # Dynamo checks tensor class, dispatch keys, dtype, device, sizes and
    # strides in C++. Physical NPU format and pointer alignment are separate.
    try:
        from torch._C._dynamo.guards import TensorGuards

        check = TensorGuards(*inputs, dynamic_dims_sizes=None, dynamic_dims_strides=None).check
    except (ImportError, TypeError):
        return None

    import torch_npu

    grad = torch.is_grad_enabled()
    alignment = tuple(4 * t.element_size() for t in inputs)

    def matches(args):
        if len(args) != len(alignment) or torch.is_grad_enabled() != grad or not check(*args):
            return False
        for t, width in zip(args, alignment):
            if (type(t) not in (torch.Tensor, torch.nn.Parameter) or t.storage_offset() or t.data_ptr() % width
                    or torch_npu.get_npu_format(t) not in _LINEAR_FORMATS):
                return False
        return True

    return matches


def _linear_storage_for_call(value: torch.Tensor, linear_storage_by_id: dict[int, bool] | None) -> bool:
    if linear_storage_by_id is None:
        return has_linear_npu_storage(value)
    # The caller holds all inputs alive for the lifetime of this dictionary.
    key = id(value)
    if key not in linear_storage_by_id:
        linear_storage_by_id[key] = has_linear_npu_storage(value)
    return linear_storage_by_id[key]


def has_compact_strides(value: torch.Tensor) -> bool:
    """Check the canonical dense strides, including size-one axes."""
    stride = 1
    for size, actual in zip(reversed(value.shape), reversed(value.stride())):
        if actual != stride:
            return False
        stride *= size
    return True


def input_layout_reason(
    value: torch.Tensor, *, allow_storage_offset: bool, require_compact_strides: bool = False, allow_transpose: bool = False,
    linear_storage_by_id: dict[int, bool] | None = None,
) -> str | None:
    """Check the input layout shared by FX admission and the runner."""
    if value.layout != torch.strided:
        return "Ascend graph inputs must be contiguous"
    if not _linear_storage_for_call(value, linear_storage_by_id):
        return LINEAR_NPU_STORAGE_ERROR
    if value.is_neg():
        return "Ascend graph inputs cannot have a lazy negative bit"
    if allow_transpose and is_dense_transpose(value):
        return None
    if not value.is_contiguous():
        return "Ascend graph inputs must be contiguous"
    offset = value.storage_offset()
    if type(offset) is not int:
        return "Ascend graph inputs require a static storage offset"
    if offset and not allow_storage_offset:
        return "Nonzero storage offset requires a read-only elementwise input"
    if (offset or require_compact_strides) and not has_compact_strides(value):
        return "Ascend graph slice inputs must have canonical contiguous strides"
    return None


def input_offset_alignment(value: torch.Tensor) -> int:
    """Return 0 for ordinary storage, or the safe lane width for a view read."""
    if value.layout != torch.strided:
        # Layout validation owns the fallback for non-strided tensors; a
        # sparse tensor has no single data pointer to inspect for the cache.
        return 0
    offset = value.storage_offset()
    if value.device.type == "meta" or isinstance(value, FakeTensor):
        return 1 if offset else 0
    # Imported storage can itself start at an unaligned address, even when
    # Torch reports a zero offset. Both native ABIs see the logical data_ptr.
    if value.data_ptr() % (4 * value.element_size()):
        return 1
    return 4 if offset else 0
