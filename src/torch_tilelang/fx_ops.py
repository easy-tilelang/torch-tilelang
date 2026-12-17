"""Function targets whose FX calls have known Ascend graph semantics."""

import inspect
import math
import operator
from typing import NamedTuple

import torch
from torch._subclasses.fake_tensor import FakeTensor

from .errors import UnsupportedGraphError
from .fx_args import bind_args, bind_exact_args, bind_signature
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


def _storage_reason(node):
    name = node.target if node.op == "call_method" else function_name(node.target)
    if name in _UNSUPPORTED_STORAGE_OPS:
        return f"Unsupported tensor layout or storage semantics for {name}"
    return None


def tensor_effect_reason(node: torch.fx.Node) -> str | None:
    """Reject unmodeled storage effects before lowering."""
    return _storage_reason(node) or tensor_mutation_reason(node)


def tensor_mutation_reason(node: torch.fx.Node) -> str | None:
    """Never evaluate calls with possible writes, even for Meta inference."""
    target = node.target
    name = target if node.op == "call_method" else function_name(target)
    if node.kwargs.get("out") is not None:
        return "explicit output buffer"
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
_FIXED_DTYPES = {
    "float": torch.float32, "half": torch.float16, "bfloat16": torch.bfloat16, "double": torch.float64,
    "bool": torch.bool, "byte": torch.uint8, "char": torch.int8, "short": torch.int16, "int": torch.int32, "long": torch.int64,
}
CAST_METHODS = {"to", "type_as", "float", "half", "bfloat16"}
NATIVE_CAST_METHODS = _FIXED_DTYPES.keys() - CAST_METHODS
ATEN_CASTS = {
    torch.ops.aten.to.dtype, torch.ops.aten.to.device, torch.ops.aten.to.other,
    torch.ops.aten.to.dtype_layout, torch.ops.aten._to_copy.default, torch.ops.aten.type_as.default,
}
_MATRIX_OPS = GEMM_NAMES | {"linear", "addmm"}
_FRESH_ELEMENTWISE = frozenset({
    "add", "sub", "subtract", "mul", "multiply", "div", "divide", "true_divide", "truediv",
    "relu", "gelu", "silu", "rsqrt", "sqrt", "exp", "square", "pow", "__pow__",
})
# NPU allocates canonical rows even where Meta follows the input strides.
# GELU preserves dense transposes, as do conversions and preserve-format copies.
NPU_CONTIGUOUS_RESULTS = (_FRESH_ELEMENTWISE - {"gelu"}) | {"sigmoid", "sin", "cos", "tanh", "neg", "rms_norm"}
_RMS_NORM_SIGNATURE = inspect.signature(torch.nn.functional.rms_norm)


def _input_name(node):
    return "self" if node.op == "call_method" or isinstance(node.target, torch._ops.OpOverload) else "input"


class CastArgs(NamedTuple):
    input: torch.fx.Node
    target: torch.dtype | torch.fx.Node | None
    device: torch.device | str | int | torch.fx.Node | None = None
    copy: bool | torch.fx.Node = False
    memory_format: torch.memory_format | torch.fx.Node | None = None
    non_blocking: bool | torch.fx.Node = False


def is_device_query(node: torch.fx.Node) -> bool:
    return (node.op == "call_function" and node.target is getattr and len(node.args) == 2 and not node.kwargs
            and isinstance(node.args[0], torch.fx.Node) and node.args[1] == "device")


def _bind_to(node, options):
    # Tensor and dtype operands both supply the result dtype. A positional
    # device (including a traced x.device) shifts the dtype slot.
    first = node.args[1] if len(node.args) > 1 else None
    if isinstance(first, torch.fx.Node) and options is not None:
        first = options.get(first, first)
    device_operand = isinstance(first, torch.fx.Node) and (
        is_device_query(first)
        or "dtype" in node.kwargs or (len(node.args) > 2 and isinstance(node.args[2], torch.dtype))
    )
    if "tensor" in node.kwargs:
        names, tensors = ("self", "tensor"), ("self", "tensor")
    elif isinstance(first, (torch.dtype, torch.fx.Node)) and not device_operand:
        names, tensors = ("self", "dtype"), ("self",)
    else:
        names, tensors = ("self", "device", "dtype"), ("self",)
    return bind_args(node, (*names, "non_blocking", "copy"), keyword_only=("memory_format",), tensors=tensors)


def cast_args(node: torch.fx.Node, *, options=None) -> CastArgs:
    """Bind Tensor conversion overloads without imposing a backend dtype or storage policy."""
    if node.target == "type_as":
        args = bind_args(node, ("self", "other"), tensors=("self", "other"))
        return CastArgs(args["self"], args["other"])
    if node.target in _FIXED_DTYPES:
        args = bind_args(node, ("self",), keyword_only=("memory_format",), tensors=("self",))
        return CastArgs(args["self"], _FIXED_DTYPES[node.target], memory_format=args.get("memory_format"))

    args = bind_signature(node) if node.target in ATEN_CASTS else _bind_to(node, options)
    target = args.get("other", args.get("tensor", args.get("dtype")))
    if target is not None and not isinstance(target, (torch.dtype, torch.fx.Node)):
        raise UnsupportedGraphError("to requires a dtype or a tensor target")
    return CastArgs(
        args["self"], target, device=args.get("device"), copy=args.get("copy", node.target is torch.ops.aten._to_copy.default),
        memory_format=args.get("memory_format"), non_blocking=args.get("non_blocking", False),
    )


class ReductionArgs(NamedTuple):
    input: torch.fx.Node
    dim: int | tuple[int, ...] | None
    keepdim: bool
    dtype: torch.dtype | None


def reduction_args(node: torch.fx.Node) -> ReductionArgs:
    """Bind sum, mean and amax once for partitioning and lowering."""
    aten = isinstance(node.target, torch._ops.OpOverload)
    name = node.target if node.op == "call_method" else function_name(node.target)
    operand = _input_name(node)
    names = (operand, "dim", "keepdim")
    if aten and name != "amax" and node.target._overloadname == "default":
        names = (operand,)
    options = () if name == "amax" else ("dtype",)
    if not aten and node.op == "call_function" and node.kwargs.get("out") is None:
        options += ("out",)
    args = bind_args(node, names, keyword_only=options, tensors=(operand,))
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
    operand = _input_name(node)
    if module is not None:
        args = bind_args(node, (operand,), tensors=(operand,))
        return SoftmaxArgs(args[operand], module.dim, None)
    functional = node.target is torch.nn.functional.softmax
    names = (operand, "dim", "_stacklevel", "dtype") if functional else (operand, "dim", "dtype")
    options = ("out",) if node.target is torch.softmax and node.kwargs.get("out") is None else ()
    args = bind_args(node, names, keyword_only=options, tensors=(operand,))
    dim = args.get("dim")
    return SoftmaxArgs(args[operand], dim, args.get("dtype"), functional and dim is None)


def gelu_input(node, module=None):
    operand = _input_name(node)
    options = () if module is not None else ("approximate",)
    args = bind_args(node, (operand,), keyword_only=options, tensors=(operand,))
    approximate = module.approximate if module is not None else args.get("approximate", "none")
    if not isinstance(approximate, str) or approximate != "none":
        raise UnsupportedGraphError("GELU requires approximate='none'")
    return args[operand]


def gelu_input_reason(dtype, shape):
    if dtype != "bfloat16":
        return "GELU requires a bfloat16 input"
    if not shape or any(type(dim) is not int or dim <= 0 for dim in shape) or math.prod(shape) > 2**31 - 1:
        return "GELU requires a positive static non-scalar input within the signed 32-bit element limit"
    return None


def matmul_args(node: torch.fx.Node):
    """Resolve operands in logical order, even for reversed keywords or x @ x."""
    if len(node.args) > 2 or node.kwargs.get("out_dtype") is not None or node.kwargs.get("out") is not None:
        raise UnsupportedGraphError("GEMM requires the default output dtype and a fresh output")
    name = node.target if node.op == "call_method" else function_name(node.target)
    lhs, rhs = _input_name(node), "other" if name == "matmul" else "mat2"
    args = bind_args(node, (lhs, rhs), keyword_only=("out_dtype", "out"), tensors=(lhs, rhs))
    return args[lhs], args[rhs]


def matmul_uses_multiply(name, lhs_shape, rhs_shape, dtype) -> bool:
    """Either matrix can establish K for the signed-zero preserving lowering."""
    matrices = all(shape is None or len(shape) == 2 for shape in (lhs_shape, rhs_shape))
    fp16_mm = name in ("mm", "matmul") and matrices and str(dtype).removeprefix("torch.") == "float16"
    if name != "bmm" and not fp16_mm:
        return False
    return lhs_shape[-1] == 1 if lhs_shape is not None else rhs_shape is not None and rhs_shape[-2] == 1


def linear_args(node: torch.fx.Node):
    args = bind_args(node, ("input", "weight", "bias"), tensors=("input", "weight"))
    bias = args.get("bias")
    if bias is not None and not isinstance(bias, torch.fx.Node):
        raise UnsupportedGraphError("linear requires a tensor bias or None")
    return args["input"], args["weight"], bias


def linear_uses_nt(x, weight, bias, *, bias_unknown=False) -> bool | None:
    """Only a missing FP32 bias signature can leave the weight layout undecided."""
    if weight.ndim != 2:
        return False
    if x is not None and (x.ndim != 2 or x.dtype != weight.dtype or int(x.shape[1]) != int(weight.shape[1])):
        return False
    dtype = str(weight.dtype).removeprefix("torch.")
    if dtype in ("float16", "bfloat16"):
        # Preserve the existing single-product lowering and bias rounding.
        return not bias_unknown and bias is None and int(weight.shape[1]) > 1
    if bias_unknown:
        return None
    return dtype == "float32" and (
        bias is None or (bias.ndim == 1 and bias.dtype == weight.dtype and int(bias.shape[0]) == int(weight.shape[0]))
    )


def batched_linear_reason(x, weight) -> str | None:
    """Check a bias-free projection with all leading dimensions flattened."""
    if isinstance(x, torch.Tensor) and not is_plain_reshape_source(x):
        return "Batched linear requires standard tensor view dispatch"
    dtype = str(x.dtype).removeprefix("torch.")
    if dtype not in ("float16", "bfloat16", "float32") or (weight is not None and (weight.ndim != 2 or x.dtype != weight.dtype)):
        return "Batched linear requires a matching floating point weight matrix"
    *leading, k = map(int, x.shape)
    if k == 1:
        return "Single-product batched linear requires native signed-zero handling"
    rhs = tuple(map(int, weight.shape))[::-1] if weight is not None else None
    return gemm_shape_reason((math.prod(leading), k), rhs, batched=False)


def gemm_shape_reason(lhs, rhs, *, batched: bool) -> str | None:
    """Check each known matrix independently before checking the product."""
    rank = 3 if batched else 2
    shapes = [shape for shape in (lhs, rhs) if shape is not None]
    if any(len(shape) != rank for shape in shapes):
        return "bmm requires two rank-3 tensors" if batched else "GEMM requires two matrices"
    if lhs is not None and rhs is not None:
        if batched and lhs[0] != rhs[0]:
            return "bmm requires matching batch sizes"
        if lhs[-1] != rhs[-2]:
            return "GEMM requires matching contraction dimensions"
        shapes.append((*lhs[:-1], rhs[-1]))
    if any(math.prod(shape) > 2**31 - 1 for shape in shapes):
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


def npu_autocast_policy(node: torch.fx.Node, submodules, *, options=None) -> str | None:
    """Select the Torch precision rule shared by FX planning and imported plans."""
    if is_matrix_op(node, submodules):
        return "lower_precision_fp"
    module = submodules[node.target] if node.op == "call_module" else None
    name = node.target if node.op == "call_method" else function_name(node.target)
    if name in ("softmax", "sum"):
        dtype = softmax_args(node).dtype if name == "softmax" else node.kwargs.get("dtype")
        # FX can supply an optional dtype via a non-tensor graph input.
        if options is not None and isinstance(dtype, torch.fx.Node):
            dtype = options.get(dtype, dtype)
        return "fp32" if dtype is None else None
    if isinstance(module, torch.nn.Softmax) or name in ("exp", "rsqrt", "square", "pow", "__pow__"):
        return "fp32"
    return None


def npu_autocast_constraint(node: torch.fx.Node, submodules, dtype: str) -> str | None:
    """Return the compatible AMP dtype, 'disabled', or None for an unrestricted result."""
    policy = npu_autocast_policy(node, submodules)
    if policy == "lower_precision_fp":
        return dtype if dtype in ("float16", "bfloat16") else "disabled"
    if policy == "fp32" and dtype in ("float16", "bfloat16"):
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
        if bias is None and x is not None and x.ndim >= 3:
            return batched_linear_reason(x, weight)
    return None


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
        """Check known operands, including a bias discarded by beta=0."""
        operands = (bias, mat1, mat2)
        known = [t for t in operands if t is not None]
        if any(str(t.dtype).removeprefix("torch.") != "float32" for t in known):
            raise UnsupportedGraphError("addmm requires float32 operands")
        if any(isinstance(d, torch.SymInt) for t in known for d in t.shape):
            raise UnsupportedGraphError("addmm requires static shapes")
        shape, lhs, rhs = (tuple(map(int, t.shape)) if t is not None else None for t in operands)
        reason = gemm_shape_reason(lhs, rhs, batched=False)
        if reason is not None:
            raise UnsupportedGraphError(f"addmm: {reason}")
        if shape is None:
            return
        output = (lhs[0] if lhs else None, rhs[1] if rhs else None)
        if len(shape) > 2 or any(size is not None and d not in (1, size) for d, size in zip(reversed(shape), reversed(output))):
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
            if all(v is None or isinstance(v, torch.Tensor) for v in values):
                spec.validate_tensors(*values)
    except UnsupportedGraphError as error:
        return str(error)
    return None


def _static_tensor(arg, placeholders):
    value = example_value(arg, placeholders) if isinstance(arg, torch.fx.Node) else None
    if isinstance(value, torch.Tensor) and all(type(d) is int for d in value.shape):
        return value
    return None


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
        return name in FUNCTION_NAMES or name in CAST_METHODS
    return name in FUNCTION_NAMES and native_function_reason(node) is None


def function_target_reason(node: torch.fx.Node) -> str | None:
    """Check function identity and effects independently of lowering restrictions."""
    target = node.target
    name = function_name(target)
    if reason := tensor_mutation_reason(node):
        return reason
    if target is getattr and len(node.args) == 2 and node.args[1] in ("dtype", "shape"):
        return None
    if transpose_view_input(node) is not None:
        return None
    if name in BAG_NAMES:
        if target not in BAG_SUM_TARGETS:
            return "native embedding_bag target or observable ATen tuple"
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
    return None


def native_function_reason(node: torch.fx.Node, placeholders=None) -> str | None:
    """Check direct FX lowering, including calls outside the partition registry."""
    if reason := _storage_reason(node) or function_target_reason(node):
        return reason
    if node.target is operator.getitem:
        return getitem_reason(node)
    name = function_name(node.target)
    if name in BAG_NAMES:
        try:
            spec = EmbeddingBagSpec.bind(node)
            if placeholders is not None:
                values = [example_value(arg, placeholders) for arg in (spec.indices, spec.weight, spec.offsets)]
                if all(v is None or isinstance(v, torch.Tensor) for v in values):
                    spec.validate_tensors(*values)
        except UnsupportedGraphError as error:
            return str(error)
    if name == "addmm":
        return addmm_partition_reason(node, placeholders)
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
