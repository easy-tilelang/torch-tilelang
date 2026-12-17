"""Elementwise operators consume floating tensors and may accept numeric literals."""

from ..fx_ops import gelu_argument_reason
from .core import Call


BINARY = {"add", "sub", "subtract", "mul", "multiply", "div", "divide", "truediv", "true_divide"}


def arithmetic(call: Call):
    node = call.node
    if len(node.args) < 2:
        return "TileLang requires tensor operands passed positionally"
    if call.name in ("add", "sub", "subtract"):
        alpha = node.args[2] if len(node.args) > 2 else node.kwargs.get("alpha", 1)
        if type(alpha) not in (int, float) or alpha != 1:
            return "Graph add/sub currently requires alpha=1"
    elif node.kwargs.get("rounding_mode") is not None or len(node.args) > 2:
        return "native division rounding mode"
    return call.check_floating()


def activation(call: Call):
    node = call.node
    if call.name in ("pow", "__pow__") and not (
        len(node.args) == 2 and isinstance(node.args[1], int | float) and node.args[1] == 2
    ):
        return "Ascend graph pow requires a constant exponent of 2"
    if call.name == "relu" and len(node.args) > 1 and node.args[1] is not False:
        return "native in-place activation"
    if call.name == "gelu":
        x = call.first()
        if x is None:
            return "GELU requires a known bfloat16 input"
        return gelu_argument_reason(node, bf16=x.dtype == "bfloat16", shape=x.shape, module=call.module)
    return call.check_floating()
