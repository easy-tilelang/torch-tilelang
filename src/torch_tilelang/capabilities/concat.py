"""Bind a concatenation without relying on implicit dtype promotion in Relax."""

from torch import fx

from ..errors import UnsupportedGraphError
from ..fx_args import bind_args
from .core import Call


def cat_args(node):
    args = bind_args(node, ("tensors", "dim"), keyword_only=("out",) if node.kwargs.get("out") is None else ())
    tensors, dim = args.get("tensors"), args.get("dim", 0)
    if not isinstance(tensors, (tuple, list)) or not tensors or not all(isinstance(x, fx.Node) for x in tensors):
        raise UnsupportedGraphError("cat requires a nonempty sequence of tensors")
    if type(dim) is not int:
        raise UnsupportedGraphError("cat requires a static axis")
    return tensors, dim


def concat_reason(specs, dim):
    known = [spec for spec in specs if spec is not None]
    if not known:
        return None
    first = known[0]
    if any(spec.dtype != first.dtype for spec in known):
        return "cat requires matching input dtypes, mixed dtypes need Torch promotion"
    rank = first.ndim
    if not -rank <= dim < rank or any(spec.ndim != rank for spec in known):
        return "cat requires matching ranks and an in-range axis"
    axis = dim % rank
    if any(int(spec.shape[i]) != int(first.shape[i]) for spec in known for i in range(rank) if i != axis):
        return "cat requires matching dimensions outside the concatenation axis"
    return None


def concat(call: Call):
    tensors, dim = cat_args(call.node)
    return call.check_floating() or concat_reason([call.inputs[x] for x in tensors], dim)
