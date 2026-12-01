"""Function targets whose FX calls have known Ascend graph semantics."""

import operator

import torch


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
    "silu": ("default",),
    "sum": ("default", "dim_IntList"),
    "mean": ("default", "dim"),
    "amax": ("default",),
    "softmax": ("int",),
    "matmul": ("default",),
    "mm": ("default",),
    "rsqrt": ("default",),
    "sqrt": ("default",),
    "exp": ("default",),
    "square": ("default",),
    "pow": ("Tensor_Scalar",),
}
FUNCTION_NAMES = frozenset(_ATEN_OVERLOADS) | {"truediv"}


def function_name(target) -> str:
    return getattr(target, "__name__", "").split(".", 1)[0]


def native_function_reason(node: torch.fx.Node) -> str | None:
    """Check the call before using a name-based FX converter."""
    target = node.target
    name = function_name(target)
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
    elif target is torch.nn.functional.silu:
        inplace = node.args[1] if len(node.args) > 1 else node.kwargs.get("inplace", False)
        if inplace is not False:
            return "native in-place SiLU"
    elif target is not pow and not any(target is getattr(module, name, None) for module in (torch, operator, torch.nn.functional)):
        return "native external or opaque callable"
    return None
