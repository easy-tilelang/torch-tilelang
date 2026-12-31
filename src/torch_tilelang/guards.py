"""Checks on physical storage and runtime state, outside operator semantics."""

from __future__ import annotations

from math import gcd

import torch

from .errors import UnsupportedGraphError


def plain(inputs):
    return (
        not torch.overrides.has_torch_function(tuple(inputs))
        and all(type(x) in (torch.Tensor, torch.nn.Parameter) for x in inputs)
        and not torch._C._is_torch_function_mode_enabled()
        and not torch._C._len_torch_dispatch_stack()
    )


def alignment(x):
    return gcd(4, x.data_ptr() // x.element_size())


def validate_inputs(inputs, *, require_npu=True):
    if not plain(inputs):
        raise UnsupportedGraphError("custom dispatch or non-tensor input")
    devices = set()
    for x in dict.fromkeys(inputs):
        if any(hasattr(torch.Tensor, name) for name in vars(x)):
            raise UnsupportedGraphError("overridden tensor method requires native dispatch")
        if x.layout != torch.strided or x.is_neg() or x.is_conj() or x.is_quantized:
            raise UnsupportedGraphError("expected ordinary strided tensors")
        if torch.is_grad_enabled() and x.requires_grad:
            raise UnsupportedGraphError("inputs require gradients")
        if x.device.type == "npu":
            check_storage(x)
        elif require_npu and not (x.device.type == "cpu" and x.dtype in (torch.int32, torch.int64)):
            raise UnsupportedGraphError("Ascend graph compilation requires NPU tensors")
        if x.device.type != "cpu" or x.is_floating_point():
            devices.add(x.device)
    if len(devices) > 1:
        raise UnsupportedGraphError("all floating inputs must be on the same device")
    if require_npu and not devices:
        raise UnsupportedGraphError("Ascend graph execution requires at least one NPU input to select the device")
    return next(iter(devices), torch.device("cpu"))


def precision(device):
    if device.type != "npu":
        return False, torch.get_autocast_dtype("cpu") if torch.is_autocast_enabled("cpu") else None
    import torch_npu

    settings = torch_npu.npu.matmul
    mode = getattr(settings, "cube_math_type", None)
    reduced = bool(settings.allow_hf32) if mode is None else int(mode) != 0
    return reduced, torch.get_autocast_dtype("npu") if torch.is_autocast_enabled("npu") else None


def fingerprint(inputs, device):
    autocast = torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type) else None
    return (
        autocast,
        torch.get_default_dtype(),
        tuple((tuple(x.shape), x.dtype, x.device, tuple(x.stride()), bool(x.storage_offset()), alignment(x)) for x in inputs),
    )


def check_precision(matrix_types, device):
    if not matrix_types:
        return
    hf32, autocast = precision(device)
    if hf32 and "float32" in matrix_types:
        raise UnsupportedGraphError("FP32 matmul requires HF32 disabled (allow_hf32=False)")
    if autocast and any(getattr(torch, dtype) != autocast for dtype in matrix_types):
        raise UnsupportedGraphError("autocast changes matrix precision")


def check_storage(x):
    import torch_npu

    if int(torch_npu.get_npu_format(x)) not in (0, 1, 2, 30):
        raise UnsupportedGraphError("layout requires linear NPU storage")
