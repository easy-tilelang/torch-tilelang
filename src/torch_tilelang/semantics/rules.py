"""Shared checks and dispatch by exact PyTorch callable or Tensor method."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Callable

import torch

from ..errors import UnsupportedGraphError
from ..ir import Spec, Value

FLOATS = {"float16", "bfloat16", "float32"}
INDICES = {"int32", "int64"}
MAX_ELEMENTS = (1 << 31) - 1
UNKNOWN = object()


class NeedSpec(Exception):
    """A native predecessor produces this input. Retry with the actual tensor."""


def check(condition, message):
    if not condition:
        raise UnsupportedGraphError(message)


def tensor(x, dtypes=FLOATS) -> Value:
    if x is UNKNOWN:
        raise NeedSpec
    check(isinstance(x, Value), "expected a tensor")
    check(x.spec.dtype in dtypes, f"expected {' or '.join(sorted(dtypes))}, got {x.spec.dtype}")
    return x


def floating_dtype(dtype):
    if dtype is UNKNOWN:
        raise NeedSpec
    check(isinstance(dtype, torch.dtype) and dtype in (torch.float16, torch.bfloat16, torch.float32), "expected a supported float dtype")
    return str(dtype).removeprefix("torch.")


def axis(dim, rank):
    check(type(dim) is int and -rank <= dim < rank, f"expected a single static dimension in [-{rank}, {rank})")
    return dim % rank


def broadcast(left, right):
    rank = max(len(left), len(right))
    result = []
    for a, b in zip((1,) * (rank - len(left)) + left, (1,) * (rank - len(right)) + right):
        check(a == b or a == 1 or b == 1, f"cannot broadcast {left} and {right}")
        result.append(max(a, b))
    return tuple(result)


def view(x, shape, *, fresh=False):
    check(not x.spec.transpose and prod(shape) == x.spec.size, "view requires contiguous storage and unchanged element count")
    return Value("view", Spec(shape, x.spec.dtype, alignment=x.spec.alignment), (x,), ("fresh",) if fresh else ())


def cast(x, dtype):
    if dtype == x.spec.dtype:
        return x
    return Value("cast", Spec(x.spec.shape, dtype), (x,))


@dataclass(frozen=True)
class Rule:
    op: str
    infer: Callable


_functions = {}
_methods = {}
_offline_functions = {}
_offline_methods = {}


def rule(op, *targets):
    return _register(op, targets, _functions, _methods)


def offline_rule(op, *targets):
    """A pure static export rule, never considered by the online partitioner."""
    return _register(op, targets, _offline_functions, _offline_methods)


def _register(op, targets, functions, methods):
    """A rule binds the supported signature and infers a value without executing Torch."""

    def register(infer):
        entry = Rule(op, infer)
        for target in targets:
            if isinstance(target, str):
                methods[target] = entry
                method = getattr(torch.Tensor, target, None)
                if method is not None:
                    functions[id(method)] = (method, entry)
            else:
                functions[id(target)] = (target, entry)
        return infer

    return register


def resolve(target, *, offline=False):
    # Looking up an arbitrary callable by equality could invoke user code.
    entry = _methods.get(target) if type(target) is str else _functions.get(id(target), (None, None))[1]
    if entry is None and offline:
        entry = _offline_methods.get(target) if type(target) is str else _offline_functions.get(id(target), (None, None))[1]
    check(entry is not None, "no pure tensor rule for this target")
    return entry


# PyTorch's Python API accepts NumPy aliases. ATen overloads use their exact schema.
_PARAMETERS = {
    "view": ("x",),
    "transpose": ("x",),
    "gelu": ("x",),
    "silu": ("x",),
    "mm": ("a", "b"),
    "bmm": ("a", "b"),
    "matmul": ("a", "b"),
    "addmm": ("input", "mat1", "mat2"),
    "linear": ("input", "weight", "bias"),
    "sum": ("x",),
    "mean": ("x",),
    "amax": ("x",),
    "softmax": ("x",),
}


def bind(op, target, args, kwargs):
    kwargs = dict(kwargs)
    if op == "to":
        check("device" not in kwargs and not (len(args) > 1 and isinstance(args[1], (str, torch.device))), "explicit device cast")
    if op == "type_as" and "x2" in kwargs:
        check("other" not in kwargs, "duplicate type_as argument")
        kwargs["other"] = kwargs.pop("x2")
    if op not in _PARAMETERS:
        return args, kwargs
    names = _PARAMETERS[op]
    if isinstance(target, torch._ops.OpOverload):
        aliases = {arg.name: arg.name for arg in target._schema.arguments}
        check(kwargs.keys() <= aliases.keys(), "unknown ATen argument")
        check(len(args) <= len(aliases), "extra ATen argument")
        aliases["self"] = names[0]
        if op in {"mm", "bmm", "matmul"}:
            aliases["mat2" if op != "matmul" else "other"] = names[1]
    else:
        aliases = {"input": names[0], "a": names[0], "x": names[0], "x1": names[0], "axis": "dim", "keepdims": "keepdim"}
        if op in {"mm", "bmm", "matmul"}:
            aliases.update(mat2="b", x2="b", other="b")
    mapped = {}
    for key, value in kwargs.items():
        name = aliases.get(key, key)
        check(name not in mapped, f"duplicate argument {name}")
        mapped[name] = value
    for index, name in enumerate(names):
        if index >= len(args) and name in mapped:
            check(index == len(args), "missing required argument")
            args = (*args, mapped.pop(name))
    return args, mapped
