"""Pure, statically typed exports without an online TileLang schedule."""

from functools import partial

import torch
from torch.nn import functional as F
from tvm import relax, te, tirx, topi

from .ir import Spec, Value
from .semantics.rules import MAX_ELEMENTS, axis, broadcast, check, offline_rule, tensor

op = relax.op


def _emit(build, x, *others, shape=None, dtype=None):
    spec = tensor(x).spec
    for other in others:
        check(tensor(other).spec.dtype == spec.dtype, "export requires matching input dtypes")
    result = Spec(spec.shape if shape is None else shape, dtype or spec.dtype)
    check(result.size <= MAX_ELEMENTS, "export exceeds 32-bit indexing")
    return Value("relax", result, (x, *others), (build,))


def _te(compute, *args):
    return relax.BlockBuilder.current().call_te(compute, *args)


def _unary(build, _, input):
    return _emit(build, input)


for name in "sin cos tan sinh cosh tanh atan acos asin atanh acosh asinh log erf floor ceil round trunc".split():
    offline_rule("relax", getattr(torch, name), name)(partial(_unary, getattr(op, name)))

for name in ("log2", "log10"):
    offline_rule("relax", getattr(torch, name), name)(partial(_unary, partial(_te, getattr(topi, name))))


def _log1p(x):
    return te.compute(x.shape, lambda *i: tirx.log1p(x[i]), name="log1p")


offline_rule("relax", torch.log1p, "log1p")(partial(_unary, partial(_te, _log1p)))


@offline_rule("relax", F.softplus)
def softplus(_, input, beta=1.0, threshold=20.0):
    check(type(beta) in (int, float) and type(threshold) in (int, float), "expected static softplus parameters")
    return _emit(partial(op.nn.softplus, beta=float(beta), threshold=float(threshold)), input)


@offline_rule("relax", torch.fmod, "fmod")
def fmod(_, input, other):
    return _emit(op.mod, input, other, shape=broadcast(tensor(input).spec.shape, tensor(other).spec.shape))


def _reduce(build, input, dim, keepdim, dtype=None):
    x = tensor(input)
    shape = x.spec.shape
    check(shape and x.spec.size <= MAX_ELEMENTS and type(keepdim) is bool, "expected static reduction")
    if dim is None:
        out = (1,) * len(shape) if keepdim else ()
    else:
        dim = axis(dim, len(shape))
        out = shape[:dim] + ((1,) if keepdim else ()) + shape[dim + 1 :]
    return _emit(partial(build, axis=dim, keepdims=keepdim), x, shape=out, dtype=dtype)


def _index(build, _, input, dim=None, keepdim=False):
    return _reduce(build, input, dim, keepdim, "int64")


offline_rule("relax", torch.argmax, "argmax")(partial(_index, op.argmax))
offline_rule("relax", torch.argmin, "argmin")(partial(_index, op.argmin))


@offline_rule("relax", torch.prod, "prod")
def prod(_, input, dim=None, keepdim=False):
    return _reduce(op.prod, input, dim, keepdim)


@offline_rule("relax", torch.norm, "norm")
def norm(_, input, p="fro", dim=None, keepdim=False, out=None, dtype=None):
    check((type(p) is str and p == "fro" or type(p) in (int, float) and p == 2) and dtype is None and out is None, "expected L2 norm")
    return _emit(op.sqrt, _reduce(op.sum, _emit(op.square, input), dim, keepdim))


def _moment(sqrt, _, input, dim=None, unbiased=None, keepdim=False, *, correction=None):
    """TVM variance divides by N. Torch defaults to a sample estimate with divisor N - 1."""
    x = tensor(input)
    check(unbiased is None or type(unbiased) is bool and correction is None, "invalid unbiased or correction")
    correction = int(unbiased is not False) if correction is None else correction
    count = x.spec.size if dim is None else x.spec.shape[axis(dim, len(x.spec.shape))]
    check(type(correction) in (int, float) and correction < count, "invalid correction")

    def build(data, axis, keepdims):
        def compute(a):
            b = topi.cast(a, "float32") if a.dtype != "float32" else a
            mean = topi.divide(topi.sum(b, axis, True), tirx.const(count, "float32"))
            diff = topi.subtract(b, mean)
            total = topi.sum(topi.multiply(diff, diff), axis, keepdims)
            result = topi.divide(total, tirx.const(count - correction, "float32"))
            result = topi.sqrt(result) if sqrt else result
            return topi.cast(result, a.dtype) if a.dtype != "float32" else result

        return _te(compute, data)

    return _reduce(build, x, dim, keepdim)


offline_rule("relax", torch.var, "var")(partial(_moment, False))
offline_rule("relax", torch.std, "std")(partial(_moment, True))


@offline_rule("relax", F.log_softmax, torch.log_softmax, "log_softmax")
def log_softmax(_, input, dim, *, _stacklevel=3, dtype=None):
    x = tensor(input)
    check(dtype is None and axis(dim, len(x.spec.shape)) == len(x.spec.shape) - 1, "expected last-axis log_softmax")
    return _emit(op.nn.log_softmax, x)


@offline_rule("relax", torch.stack)
def stack(_, tensors, dim=0):
    check(isinstance(tensors, (list, tuple)) and tensors, "expected tensors")
    shape = tensor(tensors[0]).spec.shape
    check(all(tensor(x).spec.shape == shape for x in tensors), "stack requires equal shapes")
    dim = axis(dim, len(shape) + 1)
    return _emit(lambda *args: op.stack(list(args), axis=dim), *tensors, shape=shape[:dim] + (len(tensors),) + shape[dim:])


@offline_rule("relax", F.pad)
def pad(_, input, pad, mode="constant", value=None):
    shape = tensor(input).spec.shape
    check(type(mode) is str and mode == "constant" and (value is None or type(value) in (float, int)), "expected constant padding")
    check(isinstance(pad, (list, tuple)) and len(pad) % 2 == 0 and len(pad) <= 2 * len(shape), "invalid pad rank")
    check(all(type(v) is int and v >= 0 for v in pad), "expected nonnegative constant padding")
    widths = [0] * (2 * len(shape) - len(pad)) + [v for i in reversed(range(0, len(pad), 2)) for v in pad[i : i + 2]]
    result = tuple(d + a + b for d, a, b in zip(shape, widths[::2], widths[1::2]))
    return _emit(partial(op.nn.pad, pad_width=widths, pad_value=float(value or 0)), input, shape=result)


@offline_rule("relax", F.layer_norm)
def layer_norm(_, input, normalized_shape, weight=None, bias=None, eps=1e-5):
    x = tensor(input)
    check(
        isinstance(normalized_shape, (tuple, list)) and normalized_shape and all(type(i) is int for i in normalized_shape),
        "expected normalized shape",
    )
    shape = tuple(normalized_shape)
    check(x.spec.shape[-len(shape) :] == shape and type(eps) in (float, int), "invalid normalized shape or epsilon")
    params = tuple(v for v in (weight, bias) if v is not None)
    check(all(tensor(v).spec.shape == shape for v in params), "invalid layer norm affine parameters")
    axes = list(range(-len(shape), 0))

    def compute(data, *args):
        bf16 = data.dtype == "bfloat16"
        if bf16:
            data, *args = [topi.cast(a, "float32") for a in (data, *args)]
        gamma = args[0] if weight is not None else topi.full(shape, data.dtype, 1.0)
        result = topi.nn.layer_norm(data, gamma, args[-1] if bias is not None else None, axes, float(eps))
        return topi.cast(result, "bfloat16") if bf16 else result

    return _emit(partial(_te, compute), x, *params)
