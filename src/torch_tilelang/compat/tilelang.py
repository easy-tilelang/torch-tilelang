"""Resolve existing TileLang targets and use its shared compiler/cache."""

from copy import copy
from dataclasses import dataclass, replace
from hashlib import sha256
import json

import tilelang
from tilelang import tvm
from tvm.target import Target

from ..config import DEFAULT_ASCEND_TARGET, GraphConfig
from ..errors import UnsupportedGraphError


def gemm_stride_reason(a_shape, b_shape, element_bytes: int) -> str | None:
    """Check dense, same-dtype input row strides in their physical layouts."""
    # TileLang converts the row stride to bytes in signed int32. The right
    # operand's physical width is N for NN and K for NT, even for batched GEMM.
    if max(a_shape[-1], b_shape[-1]) * element_bytes > 2**31 - 1:
        return "GEMM input row stride exceeds the signed 32-bit byte limit"
    return None


def supports_cube_tiles(m: int, n: int, k: int) -> bool:
    """Only partial Cube tiles require bounded GM-to-L1 copies and zero padding."""
    if all(size % 16 == 0 for size in (m, n, k)):
        return True
    return tvm.get_global_func("tl.transform.AscendInsertOOBPadding", allow_missing=True) is not None


def resolve_graph_context(config: GraphConfig, *, source_only: bool = False):
    """Validate the target and the device codegen entry point used by TileLang."""
    from tilelang.backend import create_backend_context

    target = config.target.strip()
    kind = json.loads(target).get("kind") if target.startswith("{") else target.split()[0]
    if kind not in ("ascend", "asc", "ascendc", "pto", "auto"):
        raise UnsupportedGraphError(f"Unsupported TileLang graph target {kind!r}; supported targets are 'ascendc' and 'pto'")
    if target == "ascendc":
        target = DEFAULT_ASCEND_TARGET
    if "ascend" not in Target.list_kinds() or tvm.get_global_func("tl.TargetIsAscend", allow_missing=True) is None:
        raise UnsupportedGraphError("Ascend graph compilation is unavailable in this TileLang build; rebuild with USE_ASCEND=ON")
    context = create_backend_context(target)
    if context.target.kind.name != "ascend" or context.module.name not in ("ascend", "pto"):
        raise UnsupportedGraphError(f"Unsupported resolved TileLang graph target {context.target} ({context.module.name})")
    codegen = f"target.build.tilelang_{context.module.name}"
    if source_only or not context.execution_backend.enable_device_compile:
        codegen += "_without_compile"
    if tvm.get_global_func(codegen, allow_missing=True) is None:
        raise UnsupportedGraphError(
            f"Graph backend {context.module.name!r} requires native codegen {codegen!r}; rebuild TileLang with USE_ASCEND=ON"
        )
    return context


def resolved_config(config: GraphConfig, context) -> GraphConfig:
    """Keep the normalized target for later partition and kernel compilation."""
    return replace(config, target=str(context.target))


@dataclass(frozen=True)
class KernelReport:
    """One scheduled launch. Buffer metadata follows the physical kernel ABI."""

    name: str
    kernel_id: str
    buffer_shapes: tuple[tuple[int, ...], ...]
    buffer_dtypes: tuple[str, ...]


def named_primfunc(func, config: GraphConfig):
    """Use scheduled IR and the compilation target, independent of FX call sites."""
    semantic = str(func.attrs.get("global_symbol", "main")) if func.attrs is not None else "main"
    # Keep the symbol itself out of the digest. TileLang retains its full cache key.
    ir = func.without_attr("global_symbol").script(show_meta=True)
    payload = json.dumps([config.target, ir], separators=(",", ":"))
    kernel_id = sha256(payload.encode()).hexdigest()[:8]
    return func.with_attr("global_symbol", f"{semantic}_{kernel_id}")


def describe_kernel(kernel) -> KernelReport | None:
    # Injected compilers may return plain Python functions without a device symbol.
    func = getattr(kernel, "prim_func", None)
    if func is None or func.attrs is None or "global_symbol" not in func.attrs:
        return None
    symbol = str(func.attrs["global_symbol"])
    buffers = [func.buffer_map[param] for param in func.params if param in func.buffer_map]
    return KernelReport(
        name=f"{symbol}_kernel",
        kernel_id=symbol.rsplit("_", 1)[-1],
        buffer_shapes=tuple(tuple(int(dim) for dim in buf.shape) for buf in buffers),
        buffer_dtypes=tuple(str(buf.dtype) for buf in buffers),
    )


def compile_kernel(func, config: GraphConfig):
    """Compile a scheduled PrimFunc with caller-owned output buffers."""
    func = named_primfunc(func, config)
    return _bind_graph_kernel(tilelang.compile(func, target=config.target, out_idx=[]))


def _bind_graph_kernel(kernel):
    """Bind the preallocated tensor ABI without mutating TileLang's cached kernel."""
    try:
        from tilelang.engine.host_mapped import get_host_mapped_params
        from tilelang.jit.adapter import TVMFFIKernelAdapter
        from tilelang.jit.kernel import JITKernel
    except ImportError:
        return kernel

    if type(kernel) is not JITKernel or type(kernel.adapter) is not TVMFFIKernelAdapter:
        return kernel
    adapter, original = kernel.adapter, kernel.torch_function
    get_executable = getattr(adapter, "get_exportable_executable", None)
    if not callable(get_executable) or not isinstance(getattr(kernel, "target", None), Target) or kernel.target.kind.name != "ascend":
        return kernel
    # Preserve instrumentation, including TileLang's optional Torch host ranges.
    if original is not adapter.func or hasattr(original, "__wrapped__"):
        return kernel
    if getattr(adapter, "result_idx", None) != [] or not getattr(adapter, "params", None):
        return kernel
    arity = len(adapter.params)
    if kernel.prim_func is None or len(kernel.prim_func.buffer_map) != arity or get_host_mapped_params(kernel.prim_func):
        return kernel
    executable = None

    def submit(*buffers):
        nonlocal executable
        if len(buffers) != arity or buffers[0].device.type != "npu":
            return original(*buffers)
        if executable is None:
            # The first call loads the binary and installs Torch's stream exchange.
            result = original(*buffers)
            executable = get_executable()
            return result
        # The runner already provides every input and output in physical ABI order.
        # Raw Torch tensors let TVM-FFI query the current stream for each launch.
        executable(*buffers)
        return []

    bound = copy(kernel)
    bound.torch_function = submit
    return bound


def lower_for_source(func, config: GraphConfig):
    """Generate source using the same target variant as graph execution."""
    context = resolve_graph_context(config, source_only=True)
    with context.target:
        return tilelang.lower(func, target=context.target)
