"""Lower unmodified, hook-free PyTorch modules without executing their forward methods."""

from dataclasses import dataclass

from torch import nn
from torch.nn import functional as F

from .rules import check


@dataclass(frozen=True)
class ParameterRef:
    """Address to resolve on each execution, never a captured parameter."""

    path: str


def submodule(gm, path):
    # Do not invoke arbitrary user descriptors while walking the FX graph.
    for component in path.split("."):
        gm = object.__getattribute__(gm, "__dict__")["_modules"].get(component)
        check(isinstance(gm, nn.Module), "module binding is not a registered child")
    return gm


def registered_tensor(gm, path):
    """Inspect registered state without invoking an arbitrary attribute getter."""
    prefix, _, field = path.rpartition(".")
    owner = submodule(gm, prefix) if prefix else gm
    state = object.__getattribute__(owner, "__dict__")
    return state["_parameters"].get(field, state["_buffers"].get(field))


def _bag(module, parameter, input, offsets=None, per_sample_weights=None):
    return (
        F.embedding_bag,
        (input, parameter("weight"), offsets),
        {
            "mode": module.mode,
            "include_last_offset": module.include_last_offset,
            "padding_idx": module.padding_idx,
            "max_norm": module.max_norm,
            "norm_type": module.norm_type,
            "scale_grad_by_freq": module.scale_grad_by_freq,
            "sparse": module.sparse,
            "per_sample_weights": per_sample_weights,
        },
    )


def _unary(module, parameter, input):
    kind = type(module)
    if kind is nn.Dropout:
        return F.dropout, (input, module.p, module.training, module.inplace), {}
    if kind is nn.Linear:
        return F.linear, (input, parameter("weight"), parameter("bias")), {}
    if kind is nn.RMSNorm:
        return F.rms_norm, (input, module.normalized_shape, parameter("weight"), module.eps), {}
    if kind is nn.GELU:
        return F.gelu, (input,), {"approximate": module.approximate}
    if kind is nn.Softmax:
        return F.softmax, (input, module.dim), {}
    if kind is nn.Sigmoid:
        return F.sigmoid, (input,), {}
    return (F.relu if kind is nn.ReLU else F.silu), (input,), {"inplace": module.inplace}


_FORWARDS = {
    cls: cls.forward for cls in (nn.Linear, nn.RMSNorm, nn.GELU, nn.Softmax, nn.Sigmoid, nn.ReLU, nn.SiLU, nn.Dropout, nn.EmbeddingBag)
}


def expand_module(gm, node):
    module = submodule(gm, node.target)
    kind = type(module)
    check(
        kind in _FORWARDS and kind.forward is _FORWARDS[kind] and "forward" not in vars(module) and module._compiled_call_impl is None,
        "unknown or overridden module",
    )
    hooks = nn.modules.module
    check(
        not (
            module._forward_pre_hooks
            or module._forward_hooks
            or module._backward_pre_hooks
            or module._backward_hooks
            or hooks._global_forward_pre_hooks
            or hooks._global_forward_hooks
            or hooks._global_backward_pre_hooks
            or hooks._global_backward_hooks
        ),
        "module hooks require Torch execution",
    )

    def parameter(name):
        check(name in module._parameters, "expected a registered parameter")
        return None if module._parameters[name] is None else ParameterRef(f"{node.target}.{name}")

    expand = _bag if kind is nn.EmbeddingBag else _unary
    return expand(module, parameter, *node.args, **node.kwargs)
