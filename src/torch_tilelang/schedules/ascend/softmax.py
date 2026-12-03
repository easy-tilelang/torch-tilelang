"""Ascend SIMT schedule for the canonical last-axis Softmax."""

import math

from tilelang import tvm
from tilelang.ascend import language as T
from tvm import te, tirx

from ...softmax import SOFTMAX_ATTR, softmax_last_axis, supports_softmax_last_axis
from .operators import _finish, _settings, _shape


def _without_attrs(func):
    return tirx.PrimFunc(func.params, func.body, func.ret_type, func.buffer_map)


def try_schedule_softmax(func, config=None):
    marker = func.attrs.get(SOFTMAX_ATTR) if func.attrs is not None else None
    if not isinstance(marker, (int, tirx.IntImm)) or int(marker) != 1 or len(func.params) != 2:
        return None
    if any(param not in func.buffer_map for param in func.params):
        return None
    source, output = (func.buffer_map[param] for param in func.params)
    shape = _shape(source)
    if shape is None or _shape(output) != shape or not supports_softmax_last_axis(shape, source.dtype, output.dtype, -1):
        return None

    # The marker is a dispatch hint. Verify the computation, including the
    # parameter order and iteration domains, before replacing its body.
    x = te.placeholder(source.shape, source.dtype, name=source.name)
    canonical = te.create_prim_func([x, softmax_last_axis(x)], str(source.shape[-1].dtype))
    if not tvm.ir.structural_equal(_without_attrs(func), _without_attrs(canonical)):
        return None

    batch, m, width = shape
    rows = batch * m
    cores, threads = _settings(config, rows)
    # The SIMT layout must divide the 128 columns evenly across lanes.
    threads = 1 << (min(threads, width).bit_length() - 1)

    @T.prim_func
    def graph_softmax(X: T.Tensor(shape, "bfloat16"), Y: T.Tensor(shape, "bfloat16")):
        with T.Kernel(cores) as bx:
            x = T.Tensor((rows, width), "bfloat16", X.data)
            y = T.Tensor((rows, width), "bfloat16", Y.data)
            for tile in T.serial((rows + cores - 1) // cores):
                row = tile * cores + bx
                if row < rows:
                    with T.SimtVF(threads=threads):
                        values = T.alloc_fragment((width,), "float32")
                        max_red = T.alloc_reducer((1,), "float32", op="max")
                        maximum = T.alloc_fragment((1,), "float32")
                        sum_red = T.alloc_reducer((1,), "float32", op="sum")
                        total = T.alloc_fragment((1,), "float32")
                        T.reducer_init(max_red)
                        for j in T.Parallel(width):
                            val = T.Cast("float32", x[row, j])
                            values[j] = val
                            # Map NaN to +inf before comparing. Both cause an
                            # all-NaN result even on targets with ordered max.
                            bits = T.reinterpret(val, "uint32") & T.uint32(0x7FFFFFFF)
                            T.reducer_update(max_red[0], T.if_then_else(bits > T.uint32(0x7F800000), T.float32(math.inf), val))
                        T.finalize_reducer(max_red, maximum)
                        T.reducer_init(sum_red)
                        for j in T.Parallel(width):
                            value = T.exp(values[j] - maximum[0])
                            values[j] = value
                            T.reducer_update(sum_red[0], value)
                        T.finalize_reducer(sum_red, total)
                        for j in T.Parallel(width):
                            # An all -inf row has a zero or NaN denominator
                            # depending on the maximum reducer's initial value.
                            invalid = (maximum[0] == T.float32(math.inf)) | (total[0] == 0)
                            y[row, j] = T.Cast("bfloat16", T.if_then_else(invalid, T.float32(math.nan), values[j] / total[0]))

    return _finish(graph_softmax, func, "last_axis_softmax")
