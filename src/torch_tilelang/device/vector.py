"""SIMT evaluation of pointwise dataflow on a logical row-major index space."""

import operator

import tilelang.ascend.language as T
from tvm import tirx
from tvm.tirx.script.builder import ir

from ..ir import Group, Value


def parameters(group: Group):
    """Bind the launch ABI before creating any views of device buffers."""
    return tuple(
        ir.arg(f"tensor_{i}", T.Tensor(value.spec.physical, value.spec.dtype)) for i, value in enumerate(group.inputs + group.outputs)
    )


def buffers(group):
    flat = {value: T.Tensor((value.spec.size,), buf.dtype, buf.data) for value, buf in zip(group.inputs + group.outputs, parameters(group))}
    return {v: flat[v] for v in group.inputs}, {v: flat[v] for v in group.outputs}


def _rounded_product(value):
    # AscendC may contract multiplies with subsequent adds even across local
    # stores. Inspect the rounded FP32 bits before the next operation. Capping
    # at positive quiet NaN leaves all numbers (including ±0 and ±inf) intact.
    bits = T.reinterpret(value, "int32")
    return T.reinterpret(T.min(bits, 0x7FC00000), "float32")


def _gelu(x):
    # CANN's FP32 Padé approximation to erf. Keep the subtraction near
    # erf(-infinity) in FP32 before rounding small negative tails to BF16.
    def horner(z, leading, *coefficients):
        result = leading
        for coefficient in coefficients:
            result = _rounded_product(result * z) + coefficient
        return result

    arg = ir.bind(T.min(T.max(x * 0.7071067811865476, -3.92), 3.92))
    z = ir.bind(arg * arg)
    p = horner(z, 0.053443748819, 7.5517016694, 101.62808918, 1393.8061484, 5063.7915060, 29639.384698)
    q = horner(z, 1.0, 31.212858877, 398.56963806, 3023.1248150, 13243.365831, 26267.224157)
    return (0.5 * x) * (1.0 + arg * p / q)


def _sigmoid(x):
    return 1.0 / (1.0 + T.exp(-x))


def _sqrt_fp32(x):
    # SIMT sqrt flushes positive subnormal inputs. For a nonzero mantissa m,
    # x = m * 2^-149, so sqrt(x) = sqrt(2*m) * 2^-75, with normal operands.
    bits = T.reinterpret(x, "int32")
    tiny = tirx.And(bits > 0, bits < 0x00800000)
    value = T.Select(tiny, 2.0 * T.cast(bits, "float32"), x)
    return T.sqrt(value) * T.Select(tiny, T.float32(2**-75), T.float32(1))


def isnan(x):
    return (T.reinterpret(x, "int32") & 0x7FFFFFFF) > 0x7F800000


def _clamp(x, low, high):
    return T.Select(x > high, high, T.Select(x < low, T.min(low, high), x))


def _hard_sigmoid(x):
    return _clamp(x + 3.0, T.float32(0), T.float32(6)) / 6.0


def _elu(x, alpha):
    return T.Select(x > 0.0, x, alpha * (T.exp(x) - 1.0))


_OPERATIONS = {
    "abs": T.abs,
    "reciprocal": lambda x: 1.0 / x,
    "sign": lambda x: T.Select(x > 0.0, T.float32(1), T.Select(x < 0.0, T.float32(-1), T.float32(0))),
    "maximum": lambda x, y: T.Select(isnan(x), x, T.Select(x >= y, x, y)),
    "minimum": lambda x, y: T.Select(isnan(x), x, T.Select(x <= y, x, y)),
    "clamp": _clamp,
    "relu6": lambda x: _clamp(x, T.float32(0), T.float32(6)),
    "hardsigmoid": _hard_sigmoid,
    "hardswish": lambda x: x * _hard_sigmoid(x),
    "leaky_relu": lambda x, k: T.Select(x > 0.0, x, k * x),
    "elu": _elu,
    "selu": lambda x: 1.0507009873554805 * _elu(x, 1.6732632423543772),
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "div": operator.truediv,
    "cast": lambda x: x,
    "broadcast": lambda x: x,
    "repeat": lambda x: x,
    "relu": lambda x: T.Select(x <= 0.0, T.float32(0), x),
    # A separate reciprocal can underflow before the multiplication by x.
    "silu": lambda x: x / (1.0 + T.exp(-x)),
    "sigmoid": _sigmoid,
    "exp": T.exp,
    "sqrt": T.sqrt,
    "rsqrt": T.rsqrt,
    "gelu": _gelu,
}


def _broadcast(index, target, source):
    """Map each target coordinate to its broadcast or repeated source axis."""
    if source.size == target.size:
        return index
    result = 0
    dst_stride = src_stride = 1
    for n, m in zip(reversed(target.shape), reversed(source.shape)):
        if m != 1:
            result += (index // dst_stride % m) * src_stride
            src_stride *= m
        dst_stride *= n
    return result


def _offset(index, spec):
    if spec.transpose:
        rows, cols = spec.shape
        return (index % cols) * rows + index // cols
    return index


def _load(buf, index, width):
    # Ascend SIMT supports scalar int64 indexing but no int64x4 ramps.
    if width == 1 or index.dtype == "int64":
        return tuple(ir.bind(buf[index + i]) for i in range(width))
    packed = ir.bind(buf[T.Ramp(index, 1, width)])
    return tuple(T.extract_lane(packed, i) for i in range(width))


def store(buf, index, values):
    width = len(values)
    if width == 1 or index.dtype == "int64":
        for i, x in enumerate(values):
            ir.buffer_store(buf, x, [index + i])
    else:
        packed = tirx.Shuffle(values, list(range(width)))
        ir.buffer_store(buf, packed, [T.Ramp(index, 1, width)])


def _registers(values):
    tmp = T.alloc_local((len(values),), values[0].dtype)
    for i, x in enumerate(values):
        ir.buffer_store(tmp, x, [i])
    return tuple(tmp[i] for i in range(len(values)))


def evaluate(data, node, index, width=1, *, replacements=None, reduce=False):
    """Build one bundle of expressions, sharing common operands and loads.

    Width controls contiguous memory accesses only. Compute in scalar FP32
    lanes and round after each operation, including intermediate casts.
    """
    cache = {}

    def read(value, pos, lanes):
        if replacements and value in replacements:
            return replacements[value][:lanes]
        key = value, pos, lanes
        if key in cache:
            return cache[key]
        if value in data:
            out = _load(data[value], _offset(pos, value.spec), lanes)
        elif value.op == "view":
            out = read(value.args[0], _offset(pos, value.spec), lanes)
        else:

            def argument(x):
                if not isinstance(x, Value):
                    constant = (T.float32(float(x)),)
                    # TIR folds x * 0 and rejects x / 0. A register keeps
                    # IEEE zero, infinity and NaN semantics for both signs.
                    return (_registers(constant) if x == 0 else constant) * lanes
                i = _broadcast(pos, value.spec, x.spec)
                if x.spec.size != value.spec.size and (not x.spec.shape or x.spec.shape[-1] == 1):
                    return read(x, i, 1) * lanes
                return read(x, i, lanes)

            op = _sqrt_fp32 if value.op == "sqrt" and value.spec.dtype == "float32" else _OPERATIONS[value.op]
            operands = [argument(x) for x in value.args]
            if value.op == "sub" and value.args[0] is value.args[1]:
                # Folding x - x to zero loses the non-finite cases.
                operands[1] = _registers(operands[1])
            out = tuple(ir.bind(T.cast(op(*(T.cast(x, "float32") for x in args)), value.spec.dtype)) for args in zip(*operands))
            if (value is not node or reduce) and value.op in ("mul", "silu") and value.spec.dtype == "float32":
                out = tuple(_rounded_product(x) for x in out)
            if value is not node:
                # The backend may inline all TIR binds. Use registers for
                # internal nodes to prevent repeated operands (e.g. square)
                # from recursively duplicating the whole producer tree.
                out = _registers(out)
        cache[key] = out
        return out

    return read(node, index, width)


def vector_width(group, width, *, count=None):
    count = count or group.root.spec.size
    if width not in (2, 4) or count % width:
        return 1
    if any(v.spec.alignment % width for v in group.inputs):
        return 1
    for v in group.inputs + group.nodes:
        if v.spec.transpose:
            return 1
        if v in group.inputs or v.op not in _OPERATIONS:
            continue
        for x in v.parents:
            if x.spec.size == v.spec.size:
                continue
            if v.op == "repeat" and x.spec.shape and x.spec.shape[-1] > 1 and x.spec.shape[-1] % width:
                return 1
            if v.spec.shape[-1] % width:
                return 1
    return width


def step_index(step, rounded_size):
    # TileLang also bounds indices in the padded tail before eliminating
    # masked lanes. Widen the loop arithmetic if that bound exceeds int32.
    return T.int64(_registers((step,))[0]) if rounded_size > 2**31 - 1 else step


def schedule(kernel, name, width):
    return kernel.with_attr("tl.graph_schedule", name).with_attr("tl.graph_vector_width", width)


def emit(group: Group, cores, threads=256, width=4):
    size = group.root.spec.size
    if any(v.spec.size != size for v in group.outputs):
        raise ValueError("pointwise outputs must share the same iteration domain")
    width = vector_width(group, width)
    count = size // width
    blocks = min(cores, (count + 31) // 32)
    threads = min(threads, 32 * ((count + 32 * blocks - 1) // (32 * blocks)))
    stride = threads * blocks
    rounds = (count + stride - 1) // stride

    @T.prim_func
    def pointwise():
        data, outputs = buffers(group)
        with T.Kernel(blocks) as block, T.SimtVF(threads=threads):
            lane = T.get_thread_binding()
            for step in T.serial(rounds):
                item = step_index(step, rounds * stride * width) * stride + block * threads + lane
                if item < count:
                    for output in group.outputs:
                        store(outputs[output], _offset(item * width, output.spec), evaluate(data, output, item * width, width))

    return schedule(pointwise, "elementwise", width)
