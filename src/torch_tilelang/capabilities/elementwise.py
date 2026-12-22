"""Elementwise operators consume floating tensors and may accept numeric literals."""

from ..errors import UnsupportedGraphError
from ..fx_ops import gelu_input, gelu_input_reason
from .core import Call


BINARY = {"add", "sub", "subtract", "mul", "multiply", "div", "divide", "truediv", "true_divide"}
POSITIONAL_UNARY = {"relu", "sigmoid", "sqrt", "rsqrt", "exp", "square", "pow", "__pow__"}


def require_positional_operands(node, name):
    """These converters consume positional operands, including inherited TVM converters."""
    if (name in BINARY and len(node.args) < 2) or (name in POSITIONAL_UNARY and not node.args):
        raise UnsupportedGraphError(f"{name} requires tensor operands passed positionally")


def arithmetic(call: Call):
    node = call.node
    if call.name in ("add", "sub", "subtract"):
        # A separate multiply can introduce rounding or overflow that Torch's
        # scaled add/sub does not have.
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
        x = call.inputs[gelu_input(node, call.module)]
        if x is None:
            return "GELU requires a known bfloat16 input"
        return gelu_input_reason(x.dtype, x.shape)
    return call.check_floating()
