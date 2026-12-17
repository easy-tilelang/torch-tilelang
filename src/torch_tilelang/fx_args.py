"""Bind FX arguments by their Torch signatures, independently of backend support."""

from functools import cache
import inspect

import torch

from .errors import UnsupportedGraphError


# PyTorch's Python argument parser accepts NumPy spellings. Explicit ATen
# overloads and Python wrappers bind only their own declared parameter names.
_PYTHON_ALIASES = {"x": "input", "a": "input", "x1": "input", "x2": "other", "axis": "dim", "keepdims": "keepdim"}


def bind_args(node: torch.fx.Node, names: tuple[str, ...], *, keyword_only: tuple[str, ...] = (), tensors: tuple[str, ...] = ()):
    """Bind one overload. A required tensor must be present even if its spec is unknown."""
    name = getattr(node.target, "__name__", node.target)
    if len(node.args) > len(names):
        raise UnsupportedGraphError(f"Too many positional arguments for {name}")
    args = dict(zip(names, node.args))
    aliases = node.op == "call_method" or inspect.isbuiltin(node.target)
    for key, value in node.kwargs.items():
        if aliases:
            key = _PYTHON_ALIASES.get(key, key)
        if key in args or (key not in names and key not in keyword_only):
            raise UnsupportedGraphError(f"Invalid or repeated {name} argument {key}")
        args[key] = value
    for key in tensors:
        if not isinstance(args.get(key), torch.fx.Node):
            raise UnsupportedGraphError(f"{name} requires a tensor argument for {key}")
    return args


def bind_exact_args(node: torch.fx.Node, names: tuple[str, ...], *, keyword_only: tuple[str, ...] = ()):
    """Match a complete argument list for optional FX rewrites."""
    try:
        args = bind_args(node, names, keyword_only=keyword_only)
    except UnsupportedGraphError:
        return None
    if not set(names).issubset(args):
        return None
    return tuple(args[name] for name in names)


@cache
def _signature(target):
    if not isinstance(target, torch._ops.OpOverload):
        return inspect.signature(target)
    # Keep the schema names (notably self) even for keyword calls to ATen.
    return inspect.Signature([
        inspect.Parameter(
            arg.name, inspect.Parameter.KEYWORD_ONLY if arg.kwarg_only else inspect.Parameter.POSITIONAL_OR_KEYWORD,
            default=arg.default_value if arg.has_default_value() else inspect.Parameter.empty,
        )
        for arg in target._schema.arguments
    ])


def bind_signature(node: torch.fx.Node):
    """Bind a recognized Python wrapper or explicit ATen overload with its defaults."""
    try:
        bound = _signature(node.target).bind(*node.args, **node.kwargs)
    except TypeError as error:
        raise UnsupportedGraphError(f"Invalid arguments for {node.target}: {error}") from error
    bound.apply_defaults()
    return bound.arguments
