"""Function targets whose FX calls have known Ascend graph semantics."""

import inspect
import math
import operator
from typing import NamedTuple

import torch
from torch._subclasses.fake_tensor import FakeTensor

from .errors import UnsupportedGraphError
from .fx_embedding_bag import BAG_NAMES, BAG_SUM_TARGETS, EmbeddingBagSpec, embedding_bag_sum as embedding_bag_sum


_BINARY = ("Tensor", "Scalar")
_ATEN_OVERLOADS = {
    "add": _BINARY,
    "sub": _BINARY,
    "subtract": _BINARY,
    "mul": _BINARY,
    "multiply": _BINARY,
    "div": _BINARY,
    "divide": _BINARY,
    "true_divide": _BINARY,
    "relu": ("default",),
    "sigmoid": ("default",),
    "cat": ("default",),
    "gelu": ("default",),
    "silu": ("default",),
    "rms_norm": ("default",),
    "sum": ("default", "dim_IntList"),
    "mean": ("default", "dim"),
    "amax": ("default",),
    "softmax": ("int",),
    "matmul": ("default",),
    "mm": ("default",),
    "bmm": ("default",),
    "linear": ("default",),
    "addmm": ("default",),
    "rsqrt": ("default",),
    "sqrt": ("default",),
    "exp": ("default",),
    "square": ("default",),
    "pow": ("Tensor_Scalar",),
}
FUNCTION_NAMES = frozenset(_ATEN_OVERLOADS) | BAG_NAMES | {
    "truediv",
    "bmm_nt",
    "transpose_contiguous",
    "getitem",
    "paired_index",
    "reshape_contiguous",
}

# The generic FX converters may turn a view into a copy, or remove a
# required copy. Explicit view instructions have separate storage proofs.
_UNSUPPORTED_STORAGE_OPS = frozenset({
    "as_strided", "broadcast_to", "chunk", "clone", "contiguous", "detach", "expand", "expand_as",
    "flatten", "meshgrid", "narrow", "permute", "select", "split", "squeeze", "unbind", "unsqueeze",
})
_INPLACE_OPERATORS = frozenset({
    operator.iadd, operator.isub, operator.imul, operator.itruediv, operator.ifloordiv, operator.imod,
    operator.ipow, operator.iand, operator.ior, operator.ixor, operator.ilshift, operator.irshift,
    operator.imatmul, operator.setitem,
})


def tensor_effect_reason(node: torch.fx.Node) -> str | None:
    """Reject unmodeled storage effects before dispatch by function or method name."""
    target = node.target
    name = target if node.op == "call_method" else function_name(target)
    if node.kwargs.get("out") is not None:
        return "explicit output buffer"
    if name in _UNSUPPORTED_STORAGE_OPS:
        return f"Unsupported tensor layout or storage semantics for {name}"
    if (name.endswith("_") and not name.startswith("__")) or name == "__setitem__" or target in _INPLACE_OPERATORS:
        return "native in-place operation"
    if node.kwargs.get("inplace", False) is not False:
        return "native in-place operation"
    if inspect.isfunction(target):
        try:
            bound = inspect.signature(target).bind_partial(*node.args, **node.kwargs)
        except (TypeError, ValueError):
            pass
        else:
            if bound.arguments.get("inplace", False) is not False:
                return "native in-place operation"
    return None


def reshape_contiguous(x, shape, *, require_view=False):
    """Shared-storage marker with the original Torch behavior on fallback."""
    return x.view(tuple(shape)) if require_view else x.reshape(tuple(shape))


def getitem_reason(node):
    """Admit ``x[:, i, j]`` and the primary output of a multi-output producer."""
    if node.op != "call_function" or len(node.args) != 2 or node.kwargs:
        return "native getitem"
    index = node.args[1]
    if isinstance(index, int) and not isinstance(index, bool):
        base = node.args[0]
        value = base.meta.get("example_value", base.meta.get("val")) if isinstance(base, torch.fx.Node) else None
        if isinstance(value, (tuple, list)):
            return None if index == 0 else "secondary multi-output getitem is native"
        return "integer getitem on a tensor stays native"
    if not (isinstance(index, tuple) and len(index) == 3):
        return "getitem requires a three-part index"
    head, first, second = index
    if not (isinstance(head, slice) and head.start is None and head.stop is None and head.step is None):
        return "getitem supports a full leading slice only"
    if not isinstance(first, torch.fx.Node) or not isinstance(second, torch.fx.Node):
        return "getitem requires two tensor index operands"
    return None


def paired_index(x, rows, cols):
    """Tensor advanced indexing, distinct from selecting a tuple result."""
    return x[:, rows, cols]


def paired_index_args(node):
    """Bind only the supported tensor syntax, including before FX normalization."""
    if node.target is paired_index:
        return node.args
    if node.target is operator.getitem and getitem_reason(node) is None and isinstance(node.args[1], tuple):
        x, (_, rows, cols) = node.args
        return x, rows, cols
    return None


def bmm_nt(lhs, rhs):
    """Dense batched product with a logically transposed right operand."""
    return torch.bmm(lhs, rhs.transpose(1, 2))


def transpose_contiguous(x):
    """Materialize a contiguous last-two-axis transpose of a rank-3 tensor.

    Inserted by the backend so a rank-3 ``transpose(x, 1, 2)`` feeding a matmul
    becomes a dense operand. The importer lowers it to a copy kernel; the eager
    body here keeps validation and fallback numerically identical.
    """
    return x.transpose(1, 2).contiguous()


GEMM_NAMES = {"mm", "matmul", "bmm", "bmm_nt"}
_MATRIX_OPS = GEMM_NAMES | {"linear", "addmm"}
_FRESH_ELEMENTWISE = frozenset({
    "add", "sub", "subtract", "mul", "multiply", "div", "divide", "true_divide", "truediv",
    "relu", "gelu", "silu", "rsqrt", "sqrt", "exp", "square", "pow", "__pow__",
})
_RMS_NORM_SIGNATURE = inspect.signature(torch.nn.functional.rms_norm)


class ReductionArgs(NamedTuple):
    input: torch.fx.Node
    dim: int | tuple[int, ...] | None
    keepdim: bool
    dtype: torch.dtype | None


def reduction_args(node: torch.fx.Node) -> ReductionArgs:
    """Bind sum, mean and amax once for partitioning and lowering."""
    aten = isinstance(node.target, torch._ops.OpOverload)
    name = node.target if node.op == "call_method" else function_name(node.target)
    operand = "self" if aten else "input"
    names = (operand, "dim", "keepdim")
    if aten and name != "amax" and node.target._overloadname == "default":
        names = (operand,)
    args = dict(zip(names, node.args))
    aliases = {} if aten else {"axis": "dim", "keepdims": "keepdim"}
    for key, value in node.kwargs.items():
        key = aliases.get(key, key)
        if key == "out" and value is None and not aten and node.op == "call_function":
            continue
        if key in args or (key not in names and not (key == "dtype" and name != "amax")):
            raise UnsupportedGraphError(f"Invalid or repeated {name} argument {key}")
        args[key] = value
    if len(node.args) > len(names) or not isinstance(args.get(operand), torch.fx.Node):
        raise UnsupportedGraphError(f"Invalid {name} operands")
    if name != "amax" and "dim" not in args and ("keepdim" in args or (aten and len(names) > 1)):
        raise UnsupportedGraphError(f"{name} requires an explicit dim for this overload")
    dim, keepdim, dtype = args.get("dim"), args.get("keepdim", False), args.get("dtype")
    if isinstance(dim, (tuple, list)):
        # Unlike Relax, Torch reduces all axes for an empty dimension list.
        dim = tuple(dim) or None
    if dim is not None and not all(type(d) is int for d in (dim if isinstance(dim, tuple) else (dim,))):
        raise UnsupportedGraphError(f"{name} requires static integer dimensions")
    if type(keepdim) is not bool or (dtype is not None and not isinstance(dtype, torch.dtype)):
        raise UnsupportedGraphError(f"{name} requires static keepdim and dtype")
    return ReductionArgs(args[operand], dim, keepdim, dtype)


class SoftmaxArgs(NamedTuple):
    input: torch.fx.Node
    dim: int | torch.fx.Node | None
    dtype: torch.dtype | torch.fx.Node | None
    functional_default: bool = False

    def effective_dim(self, rank: int):
        # The deprecated implicit dimension in F.softmax depends on the rank.
        if self.functional_default:
            return 0 if rank in (0, 1, 3) else 1
        return self.dim


def softmax_args(node: torch.fx.Node, module: torch.nn.Softmax | None = None) -> SoftmaxArgs:
    """Bind FX Softmax operands while retaining whether the caller supplied a dimension."""
    tensor = node.args[0] if node.args else node.kwargs.get("input", node.kwargs.get("self"))
    if module is not None:
        return SoftmaxArgs(tensor, module.dim, None)
    functional = node.target is torch.nn.functional.softmax
    dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")
    if node.target is torch.softmax or node.op == "call_method":
        dim = node.kwargs.get("axis", dim)
    # F.softmax has an extra _stacklevel argument between dim and dtype.
    dtype_index = 3 if functional else 2
    dtype = node.args[dtype_index] if len(node.args) > dtype_index else node.kwargs.get("dtype")
    return SoftmaxArgs(tensor, dim, dtype, functional and dim is None)


def gelu_argument_reason(node, *, bf16, shape, module=None):
    operand = "self" if node.target is torch.ops.aten.gelu.default else "input"
    keywords = {operand} if module is not None else {operand, "approximate"}
    if len(node.args) + (operand in node.kwargs) != 1 or not keywords.issuperset(node.kwargs):
        return "GELU requires a single tensor operand and a keyword-only approximate mode"
    approximate = module.approximate if module is not None else node.kwargs.get("approximate", "none")
    if not isinstance(approximate, str) or approximate != "none":
        return "GELU requires approximate='none'"
    if not bf16:
        return "GELU requires a bfloat16 input"
    if not shape or any(type(dim) is not int or dim <= 0 for dim in shape) or math.prod(shape) > 2**31 - 1:
        return "GELU requires a positive static non-scalar input within the signed 32-bit element limit"
    return None


def gelu_partition_reason(node, placeholders, module=None):
    arg = node.args[0] if node.args else node.kwargs.get("input", node.kwargs.get("self"))
    value = example_value(arg, placeholders) if isinstance(arg, torch.fx.Node) else None
    return gelu_argument_reason(node, bf16=getattr(value, "dtype", None) == torch.bfloat16, shape=getattr(value, "shape", ()), module=module)


def matmul_args(node: torch.fx.Node):
    """Resolve operands in logical order, even for reversed keywords or x @ x."""
    lhs = node.args[0] if node.args else node.kwargs.get("input", node.kwargs.get("self"))
    rhs = node.args[1] if len(node.args) > 1 else node.kwargs.get("mat2", node.kwargs.get("other"))
    return lhs, rhs


def matmul_uses_multiply(name, lhs_shape, rhs_shape, dtype) -> bool:
    """Only the signed-zero preserving, single-product lowering bypasses Cube."""
    matrices = len(lhs_shape) == len(rhs_shape) == 2
    fp16_mm = name in ("mm", "matmul") and matrices and str(dtype).removeprefix("torch.") == "float16"
    return (name == "bmm" or fp16_mm) and lhs_shape[-1] == 1


def linear_args(node: torch.fx.Node):
    return tuple(node.args[i] if i < len(node.args) else node.kwargs.get(key) for i, key in enumerate(("input", "weight", "bias")))


def linear_uses_nt(x, weight, bias) -> bool:
    """Identify matrix projections that consume the live [N, K] weight."""
    if x.ndim != 2 or weight.ndim != 2 or x.dtype != weight.dtype or int(x.shape[1]) != int(weight.shape[1]):
        return False
    dtype = str(x.dtype).removeprefix("torch.")
    if dtype in ("float16", "bfloat16"):
        # Preserve the existing single-product lowering and bias rounding.
        return bias is None and int(x.shape[1]) > 1
    return dtype == "float32" and (
        bias is None or (bias.ndim == 1 and bias.dtype == x.dtype and int(bias.shape[0]) == int(weight.shape[0]))
    )


def batched_linear_reason(x, weight) -> str | None:
    """Check a bias-free projection with all leading dimensions flattened."""
    if isinstance(x, torch.Tensor) and not is_plain_reshape_source(x):
        return "Batched linear requires standard tensor view dispatch"
    dtype = str(x.dtype).removeprefix("torch.")
    if weight.ndim != 2 or x.dtype != weight.dtype or dtype not in ("float16", "bfloat16", "float32"):
        return "Batched linear requires a matching floating point weight matrix"
    *leading, k = map(int, x.shape)
    if k == 1:
        return "Single-product batched linear requires native signed-zero handling"
    n, width = map(int, weight.shape)
    return gemm_shape_reason((math.prod(leading), k), (width, n), batched=False)


def has_default_matmul_output(node: torch.fx.Node) -> bool:
    return len(node.args) <= 2 and node.kwargs.get("out_dtype") is None and node.kwargs.get("out") is None


def gemm_shape_reason(lhs, rhs, *, batched: bool) -> str | None:
    rank = 3 if batched else 2
    if len(lhs) != rank or len(rhs) != rank:
        return "bmm requires two rank-3 tensors" if batched else "GEMM requires two matrices"
    if batched and lhs[0] != rhs[0]:
        return "bmm requires matching batch sizes"
    if lhs[-1] != rhs[-2]:
        return "GEMM requires matching contraction dimensions"
    output = (*lhs[:-1], rhs[-1])
    if any(math.prod(shape) > 2**31 - 1 for shape in (lhs, rhs, output)):
        return "GEMM matrix exceeds the signed 32-bit element limit"
    return None


def rms_norm_args(node: torch.fx.Node):
    """Bind the shared torch, functional and ATen RMSNorm argument names."""
    bound = _RMS_NORM_SIGNATURE.bind(*node.args, **node.kwargs)
    bound.apply_defaults()
    return tuple(bound.arguments.values())


def rms_norm_argument_reason(normalized_shape, eps, input_shape=None) -> str | None:
    if (
        not isinstance(normalized_shape, (list, tuple))
        or len(normalized_shape) != 1
        or type(normalized_shape[0]) is not int
        or normalized_shape[0] <= 0
    ):
        return "RMSNorm requires a single positive static final dimension"
    if input_shape is not None and (not input_shape or input_shape[-1] != normalized_shape[0]):
        return "RMSNorm normalized_shape must match the input's final dimension"
    if math.prod(normalized_shape if input_shape is None else input_shape) > 2**31 - 1:
        return "RMSNorm input exceeds the signed 32-bit element limit"
    if eps is not None and type(eps) not in (int, float):
        return "RMSNorm requires a constant numeric epsilon or None"
    return None


def has_global_forward_hooks() -> bool:
    hooks = torch.nn.modules.module
    return bool(hooks._global_forward_hooks or hooks._global_forward_pre_hooks)


def is_plain_module(module, *module_types) -> bool:
    return (
        (not module_types or type(module) in module_types)
        and "forward" not in vars(module)
        and module._compiled_call_impl is None
        and not has_global_forward_hooks()
    )


def function_name(target) -> str:
    return getattr(target, "__name__", "").split(".", 1)[0]


def example_value(node: torch.fx.Node, placeholders):
    """Prefer concrete graph inputs over potentially stale traced layouts."""
    return placeholders.get(node, node.meta.get("example_value", node.meta.get("val")))


def autocast_dtype(device: torch.device | None) -> torch.dtype | None:
    if device is not None and device.type in ("cpu", "npu") and torch.is_autocast_enabled(device.type):
        return torch.get_autocast_dtype(device.type)
    return None


def is_matrix_op(node: torch.fx.Node, submodules) -> bool:
    if node.op == "call_module":
        return isinstance(submodules[node.target], torch.nn.Linear)
    name = node.target if node.op == "call_method" else function_name(node.target)
    return name in _MATRIX_OPS


class UnsupportedMatmulMode(UnsupportedGraphError):
    """The fallback is valid only while this matrix precision mode is active."""

    def __init__(self, mode: str):
        super().__init__(f"FP32 matrix multiplication in {mode} mode requires native Torch")
        self.mode = mode


def npu_matmul_mode(device: torch.device | None) -> str:
    """Return the effective mode for matrix operations with FP32 operands."""
    if device is None or device.type != "npu":
        return "FP32"
    matmul = torch.npu.matmul
    # Explicit Cube modes take precedence, including KEEP_DTYPE (zero).
    mode = getattr(matmul, "cube_math_type", None)
    if mode is not None:
        return "FP32" if mode == torch.npu.CubeMathType.KEEP_DTYPE else mode.name
    return "HF32" if matmul.allow_hf32 else "FP32"


def check_fp32_matmul(device: torch.device) -> None:
    mode = npu_matmul_mode(device)
    if mode != "FP32":
        raise UnsupportedMatmulMode(mode)


def npu_autocast_constraint(node: torch.fx.Node, submodules, dtype: str) -> str | None:
    """Return the compatible AMP dtype, 'disabled', or None for an unrestricted result."""
    if is_matrix_op(node, submodules):
        return dtype if dtype in ("float16", "bfloat16") else "disabled"
    module = submodules[node.target] if node.op == "call_module" else None
    name = node.target if node.op == "call_method" else function_name(node.target)
    if dtype in ("float16", "bfloat16") and (
        isinstance(module, torch.nn.Softmax)
        or (name == "softmax" and softmax_args(node).dtype is None)
        or (name == "sum" and node.kwargs.get("dtype") is None)
        or name in ("exp", "rsqrt", "square", "pow", "__pow__")
    ):
        return "disabled"
    return None


def gemm_precision_reason(node: torch.fx.Node, placeholders, *, amp_dtype=None) -> str | None:
    """Check matrix precision and the validity of any implicit input flattening."""
    name = node.target if node.op == "call_method" else function_name(node.target)
    if name not in _MATRIX_OPS:
        return None
    output = example_value(node, placeholders)
    for operand in node.all_input_nodes:
        value = example_value(operand, placeholders)
        if amp_dtype is not None and (not isinstance(value, torch.Tensor) or value.dtype != amp_dtype):
            return "Matrix operands require native Torch autocast"
        if isinstance(value, torch.Tensor) and isinstance(output, torch.Tensor) and value.dtype != output.dtype:
            return "Matrix output dtype differs from the operand dtype"
    if name == "linear":
        lhs, rhs, bias = linear_args(node)
        x, weight = _static_tensor(lhs, placeholders), _static_tensor(rhs, placeholders)
        if bias is None and x is not None and x.ndim >= 3 and weight is not None:
            return batched_linear_reason(x, weight)
    return None


def bind_exact_args(node: torch.fx.Node, names: tuple[str, ...], *, keyword_only: tuple[str, ...] = ()):
    """Bind required operands, allowing only the specified optional keywords."""
    supplied = dict(zip(names, node.args))
    if len(node.args) > len(names) or supplied.keys() & node.kwargs.keys():
        return None
    supplied.update(node.kwargs)
    if supplied.keys() - set(keyword_only) != set(names):
        return None
    return tuple(supplied[name] for name in names)


class AddmmSpec(NamedTuple):
    """The functional FP32 addmm calls representable as a product and optional bias."""

    bias: torch.fx.Node
    mat1: torch.fx.Node
    mat2: torch.fx.Node
    use_bias: bool

    @classmethod
    def bind(cls, node: torch.fx.Node):
        options = ("alpha", "beta")
        if node.op == "call_function" and node.target is torch.addmm:
            first = "input"
            if node.kwargs.get("out") is None:
                options += ("out",)
        elif (node.op == "call_function" and node.target is torch.ops.aten.addmm.default) or (
            node.op == "call_method" and node.target == "addmm" and node.args
        ):
            first = "self"
        else:
            raise UnsupportedGraphError("Unsupported addmm target")
        args = bind_exact_args(node, (first, "mat1", "mat2"), keyword_only=options)
        if args is None or not all(isinstance(arg, torch.fx.Node) for arg in args):
            raise UnsupportedGraphError("addmm requires three tensor operands and the default output type")
        alpha, beta = node.kwargs.get("alpha", 1), node.kwargs.get("beta", 1)
        # Returning the bias for alpha=0 loses broadcasting and fresh storage.
        # Separate multiplies also disagree with Ascend addmm for small scales.
        if type(alpha) not in (int, float) or alpha != 1 or type(beta) not in (int, float) or beta not in (0, 1):
            raise UnsupportedGraphError("addmm requires static alpha=1 and beta=0 or 1")
        return cls(*args, beta == 1)

    def validate_tensors(self, bias, mat1, mat2):
        """Check Torch examples or Relax struct info, even when beta discards the bias."""
        operands = (bias, mat1, mat2)
        if any(str(t.dtype).removeprefix("torch.") != "float32" for t in operands):
            raise UnsupportedGraphError("addmm requires float32 operands")
        if any(isinstance(d, torch.SymInt) for t in operands for d in t.shape):
            raise UnsupportedGraphError("addmm requires static shapes")
        shape, lhs, rhs = (tuple(map(int, t.shape)) for t in operands)
        reason = gemm_shape_reason(lhs, rhs, batched=False)
        if reason is not None:
            raise UnsupportedGraphError(f"addmm: {reason}")
        output = (lhs[0], rhs[1])
        if len(shape) > 2 or any(d not in (1, size) for d, size in zip(reversed(shape), reversed(output))):
            raise UnsupportedGraphError("addmm bias must broadcast to the matrix product")


def addmm_partition_reason(node, placeholders):
    try:
        spec = AddmmSpec.bind(node)
        if placeholders is not None:
            values = [example_value(arg, placeholders) for arg in (spec.bias, spec.mat1, spec.mat2)]
            if node.op == "call_method" and values[0] is not None and (
                not is_plain_tensor(values[0]) or "addmm" in vars(values[0])
            ):
                return "addmm requires the standard Tensor.addmm method"
            if all(isinstance(v, torch.Tensor) for v in values):
                spec.validate_tensors(*values)
    except UnsupportedGraphError as error:
        return str(error)
    return None


def _static_tensor(arg, placeholders):
    value = example_value(arg, placeholders) if isinstance(arg, torch.fx.Node) else None
    if isinstance(value, torch.Tensor) and all(type(d) is int for d in value.shape):
        return value
    return None


def gemm_dma_inputs(node: torch.fx.Node, placeholders) -> tuple[tuple[int, ...], tuple[int, ...], int] | None:
    """Resolve known physical matrix rows. The schedule rechecks the final TIR buffers."""
    name = node.target if node.op == "call_method" else function_name(node.target)
    if name in GEMM_NAMES:
        lhs, rhs = matmul_args(node)
    elif name == "linear":
        lhs, rhs, bias = linear_args(node)
    elif name == "addmm":
        try:
            spec = AddmmSpec.bind(node)
        except UnsupportedGraphError:
            return None
        lhs, rhs = spec.mat1, spec.mat2
    else:
        return None
    a, b = _static_tensor(lhs, placeholders), _static_tensor(rhs, placeholders)
    rank = 3 if name in ("bmm", "bmm_nt") else 2
    if a is None or b is None or b.ndim != rank:
        return None
    if a.dtype != b.dtype or a.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return None
    if name == "linear" and a.ndim >= 3 and bias is None:
        return (math.prod(a.shape[:-1]), a.shape[-1]), b.shape, a.dtype.itemsize
    if a.ndim != rank:
        return None
    if matmul_uses_multiply(name, a.shape, b.shape, a.dtype):
        return None
    b_shape = b.shape
    if name == "linear":
        bias_value = _static_tensor(bias, placeholders)
        if bias is not None and bias_value is None:
            return None
        if not linear_uses_nt(a, b, bias_value):
            # Generic Relax linear materializes the transposed weight first.
            b_shape = (b.shape[1], b.shape[0])
    return a.shape, b_shape, a.dtype.itemsize


def transpose_view_input(node: torch.fx.Node, *, rank: int = 2) -> torch.fx.Node | None:
    """Bind a last-two-axis swap. The caller verifies the actual input rank."""
    if node.op == "call_method" and node.target in ("t", "transpose") and node.args:
        arg, short = "self", node.target == "t"
    elif node.op == "call_function" and node.target in (torch.t, torch.transpose, torch.ops.aten.t.default, torch.ops.aten.transpose.int):
        arg = "self" if isinstance(node.target, torch._ops.OpOverload) else "input"
        short = node.target in (torch.t, torch.ops.aten.t.default)
    elif rank == 3 and node.op == "call_function" and node.target is torch.Tensor.transpose and node.args:
        arg, short = "self", False
    else:
        return None
    args = bind_exact_args(node, (arg,) if short else (arg, "dim0", "dim1"))
    if args is None or not isinstance(args[0], torch.fx.Node):
        return None
    if short:
        return args[0] if rank == 2 else None
    a, b = args[1:]
    if any(type(i) is not int or not -rank <= i < rank for i in (a, b)):
        return None
    return args[0] if {a % rank, b % rank} == {rank - 2, rank - 1} else None


def bmm_read_operands(node: torch.fx.Node) -> tuple[torch.fx.Node, torch.fx.Node] | None:
    """Only a plain BMM with two read operands can consume an elided view."""
    if node.op == "call_method" and node.target == "bmm" and node.args:
        arg = "self"
    elif node.op == "call_function" and node.target in (torch.bmm, torch.ops.aten.bmm.default):
        arg = "input" if node.target is torch.bmm else "self"
    else:
        return None
    args = bind_exact_args(node, (arg, "mat2"))
    if args is None or not all(isinstance(value, torch.fx.Node) for value in args):
        return None
    return args


def is_plain_tensor(value) -> bool:
    """Only standard Torch tensors and their tracing stand-ins have known view dispatch."""
    return type(value) in (torch.Tensor, torch.nn.Parameter, FakeTensor) and not {"t", "transpose"}.intersection(vars(value))


def is_plain_reshape_source(value):
    return is_plain_tensor(value) and not {"view", "reshape"}.intersection(vars(value))


def accepts_offset_input(node: torch.fx.Node, submodules) -> bool:
    """Admit slice reads only by known pointwise operators with fresh outputs."""
    if node.op == "call_module":
        module = submodules[node.target]
        return is_plain_module(module, torch.nn.ReLU, torch.nn.SiLU, torch.nn.GELU) and not getattr(module, "inplace", False)
    if node.kwargs.get("out") is not None:
        return False
    if node.op == "call_method":
        return node.target in _FRESH_ELEMENTWISE
    if node.op != "call_function" or function_name(node.target) not in _FRESH_ELEMENTWISE:
        return False
    return native_function_reason(node) is None


def accepts_transpose_input(node: torch.fx.Node, submodules) -> bool:
    """Operators whose Torch output strides are known for dense 2D transposes."""
    if node.op == "call_module":
        return type(submodules[node.target]) is torch.nn.ReLU and accepts_offset_input(node, submodules)
    name = node.target if node.op == "call_method" else function_name(node.target)
    return name in {"add", "relu"} and accepts_offset_input(node, submodules)


def has_known_dense_result(node: torch.fx.Node, submodules) -> bool:
    """Match registered operators with known output layout on dense operands."""
    if node.op == "call_module":
        return accepts_offset_input(node, submodules) or is_plain_module(submodules[node.target], torch.nn.Softmax, torch.nn.RMSNorm)
    name = node.target if node.op == "call_method" else function_name(node.target)
    if name in _FRESH_ELEMENTWISE:
        return accepts_offset_input(node, submodules)
    if node.op == "call_method":
        return name in FUNCTION_NAMES or name in {"to", "float", "half", "bfloat16", "type_as"}
    return name in FUNCTION_NAMES and native_function_reason(node) is None


def native_function_reason(node: torch.fx.Node, placeholders=None) -> str | None:
    """Check call identity and arguments, using FX shape hints during partitioning."""
    target = node.target
    name = function_name(target)
    if reason := tensor_effect_reason(node):
        return reason
    if target is getattr and len(node.args) == 2 and node.args[1] in ("dtype", "shape"):
        return None
    if target is operator.getitem:
        return getitem_reason(node)
    if transpose_view_input(node) is not None:
        return None
    if name in BAG_NAMES:
        if target not in BAG_SUM_TARGETS:
            return "native embedding_bag target or observable ATen tuple"
        try:
            spec = EmbeddingBagSpec.bind(node)
            if placeholders is not None:
                values = [example_value(arg, placeholders) for arg in (spec.indices, spec.weight, spec.offsets)]
                if all(isinstance(v, torch.Tensor) for v in values):
                    spec.validate_tensors(*values)
        except UnsupportedGraphError as error:
            return str(error)
        return None
    if isinstance(target, torch._ops.OpOverload):
        schema = target._schema
        if schema.is_mutable or any(result.alias_info is not None for result in schema.returns):
            return "native operator with mutation or aliasing"
        if target.namespace != "aten":
            return "native external operator"
        if target._overloadname not in _ATEN_OVERLOADS.get(name, ()):
            return "native ATen overload outside the TileLang capability set"
    elif isinstance(target, torch._ops.OpOverloadPacket):
        return "native operator without an explicit overload"
    elif (
        target is not pow
        and target is not torch._C._nn.linear
        and target is not paired_index
        and target is not bmm_nt
        and target is not transpose_contiguous
        and target is not reshape_contiguous
        and not any(target is getattr(module, name, None) for module in (torch, operator, torch.nn.functional))
    ):
        return "native external or opaque callable"
    if name == "addmm":
        return addmm_partition_reason(node, placeholders)
    if name == "gelu" and placeholders is not None:
        return gelu_partition_reason(node, placeholders)
    if name == "rms_norm":
        try:
            arg, shape, _, eps = rms_norm_args(node)
        except TypeError as error:
            return f"invalid RMSNorm arguments: {error}"
        input_shape = None
        if placeholders is not None and isinstance(arg, torch.fx.Node):
            value = example_value(arg, placeholders)
            if isinstance(value, torch.Tensor) and all(type(dim) is int for dim in value.shape):
                input_shape = value.shape
        return rms_norm_argument_reason(shape, eps, input_shape)
    return None
