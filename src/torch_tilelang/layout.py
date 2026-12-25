"""Tensor layout and precision contracts shared by FX lowering and execution."""

from __future__ import annotations

from functools import cache

import torch
from torch._subclasses.fake_tensor import FakeTensor


ASCEND_SCALAR_ROUNDING_ATTR = "torch_tilelang.requires_ascend_scalar_rounding"
NPU_AUTOCAST_ATTR = "torch_tilelang.npu_autocast_dtype"
FP32_MATMUL_ATTR = "torch_tilelang.requires_fp32_matmul"
OFFSET_ALIGNMENT_ATTR = "torch_tilelang.input_offset_alignments"
KERNEL_ALIGNMENT_ATTR = "torch_tilelang.read_alignment"
TRANSPOSE_INPUTS_ATTR = "torch_tilelang.transposed_inputs"
TRANSPOSE_OUTPUTS_ATTR = "torch_tilelang.transposed_outputs"
CPU_TRANSPOSE_OUTPUTS_ATTR = "torch_tilelang.cpu_transposed_outputs"
TRANSPOSE_LAYOUT_ERROR_ATTR = "torch_tilelang.transpose_layout_error"
TIR_TRANSPOSE_ATTR = "torch_tilelang.transposed_buffers"
TRANSPOSE_VIEWS_ATTR = "torch_tilelang.has_transpose_views"
RESHAPE_VIEW_SYMBOL = "torch_tilelang.reshape_view"
RESHAPE_OUTPUT_SYMBOL = "torch_tilelang.reshape_output"
TRANSPOSE_VIEW_SYMBOL = "torch_tilelang.transpose_view"
RESHAPE_SYMBOLS = (RESHAPE_VIEW_SYMBOL, RESHAPE_OUTPUT_SYMBOL)
STORAGE_SYMBOLS = (*RESHAPE_SYMBOLS, TRANSPOSE_VIEW_SYMBOL)
LINEAR_NPU_STORAGE_ERROR = "Ascend graph inputs require linear NPU storage"


def compute_device(inputs) -> torch.device | None:
    """Host index vectors may precede the tensors that determine the compute device."""
    for value in inputs:
        if isinstance(value, torch.Tensor) and value.dtype.is_floating_point:
            return value.device
    return next((v.device for v in inputs if isinstance(v, torch.Tensor)), None)


def accepts_input_device(value: torch.Tensor, device: torch.device) -> bool:
    """Only host index and offset tensors may reside off the compute device."""
    return value.device == device or (value.device.type == "cpu" and value.dtype in (torch.int32, torch.int64))


def storage_op(expr) -> str | None:
    """Identify a Torch view or the logical shape of a fresh kernel result."""
    from tvm import relax

    if (
        isinstance(expr, relax.Call) and getattr(expr.op, "name", None) == "relax.call_pure_packed"
        and len(expr.args) == 2 and isinstance(expr.args[0], relax.ExternFunc)
    ):
        symbol = expr.args[0].global_symbol
        if symbol in STORAGE_SYMBOLS:
            return symbol
    return None


def is_dense_transpose(value: torch.Tensor) -> bool:
    """Recognize the zero-offset transpose of an ordinary dense matrix."""
    if value.layout != torch.strided or value.ndim != 2 or any(type(size) is not int or size <= 1 for size in value.shape):
        return False
    offset = value.storage_offset()
    strides = value.stride()
    return type(offset) is int and offset == 0 and all(type(s) is int for s in strides) and strides == (1, value.shape[0])


# ACL NCHW, ND, NCDHW, NC and NCL store logical axes in order. FRACTAL_NZ,
# for example, can report the very same Torch shape and stride.
_LINEAR_FORMATS = frozenset((0, 2, 30, 35, 47))


@cache
def _npu_format_query():
    """Resolve the integer Torch operator once, never cache a tensor's format."""
    from torch_npu import get_npu_format

    # The Python API may wrap the same dispatcher result in a Format enum.
    # Older integrations can still use that API without a registered packet.
    packet = getattr(torch.ops.npu, "get_npu_format", None)
    return getattr(packet, "op", get_npu_format)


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
    return int(_npu_format_query()(value)) in _LINEAR_FORMATS


def make_input_guard(inputs):
    """Fast match for validated, aligned strided inputs. Never retain a live tensor."""
    if any(value.device.type not in ("cpu", "npu") or input_offset_alignment(value) for value in inputs):
        return None
    try:
        # Dynamo checks type, dispatch keys, device index, dtype, requires_grad,
        # shape and all strides. Other builds can still use the full signature.
        check = torch._C._dynamo.guards.TensorGuards(*inputs, dynamic_dims_sizes=None, dynamic_dims_strides=None).check
    except (AttributeError, TypeError):
        return None
    alignment = tuple(4 * value.element_size() for value in inputs)
    npu_indices = tuple(i for i, value in enumerate(inputs) if value.device.type == "npu")
    query = _npu_format_query() if npu_indices else None

    def matches(args):
        if len(args) != len(alignment) or not check(*args):
            return False
        # Even unchanged objects and Torch strides can acquire new storage.
        for value, width in zip(args, alignment):
            if value.storage_offset() or value.data_ptr() % width or value.is_neg():
                return False
        if query is None:
            return True
        tensors = args if len(npu_indices) == len(args) else (args[i] for i in npu_indices)
        return _LINEAR_FORMATS.issuperset(map(query, tensors))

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
