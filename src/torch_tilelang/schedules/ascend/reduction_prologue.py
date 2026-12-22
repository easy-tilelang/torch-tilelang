"""Ascend schedules for products and weighted sums with broadcast inputs."""

import math

from tilelang import tvm
from tilelang.ascend import language as T
from tvm import tirx

from .elementwise import preserve_product_rounding
from .sum_zero import differs_from_negative_zero, preserve_negative_zero, restore_sum
from .operators import _column_sum, _equal, _finish, _nodes, _prepare, _settings, _shape, _short_middle_axis


def _product_term(buffers, batch, position, head, column):
    weight, scale, activation, value = buffers[:-1]
    first = tirx.Cast("float32", weight[head, column])
    second = tirx.Cast("float32", scale[head, column])
    return (activation[batch, position, head, column] * (first * second)) * value[batch, position, head, column]


def _weighted_term(buffers, batch, singleton, column, index):
    numerator, denominator, value = buffers[:-1]
    zero = tirx.const(0, singleton.dtype)
    return value[batch, index, column] * (numerator[batch, index, column] / denominator[batch, zero, column])


def _match_buffers(buffers):
    shapes = [_shape(buffer) for buffer in buffers]
    if any(shape is None for shape in shapes):
        return None
    dtypes = [str(buffer.dtype) for buffer in buffers]
    if len(buffers) == 5:
        w, s, activation, value, out = shapes
        if (
            len(activation) == 4 and w == s == activation[2:] and value == activation and out == activation[:3]
            and dtypes == ["bfloat16", "bfloat16", "float32", "float32", "float32"]
        ):
            return "fused_last_axis_product_sum", activation[-1], _product_term
    if len(buffers) == 4:
        numerator, denominator, value, out = shapes
        if (
            len(numerator) == 3 and value == numerator and denominator == out == (numerator[0], 1, numerator[2])
            and all(dtype == "float32" for dtype in dtypes)
        ):
            return "fused_middle_axis_weighted_sum", numerator[1], _weighted_term
    return None


def _matches_sum(block, buffers, extent, make_term):
    """Prove the complete row and summation indices before flattening the launch."""
    output = buffers[-1]
    store, initial = block.body, block.init
    if not isinstance(initial, tirx.BufferStore) or not isinstance(store.value, tirx.Add):
        return False
    axes = list(block.iter_vars)
    domains = [*_shape(output), extent]
    if len(axes) != len(domains):
        return False
    for axis, size, kind in zip(axes, domains, [tirx.IterVar.DataPar] * len(output.shape) + [tirx.IterVar.CommReduce]):
        if axis.iter_type != kind or not _equal(axis.dom.min, 0) or not _equal(axis.dom.extent, size):
            return False
    spatial = [axis.var for axis in axes[:-1]]
    accumulator = output[tuple(spatial)]
    term = make_term(buffers, *spatial, axes[-1].var)
    # Exact structural comparison also preserves the FP32 multiplication order
    # and the division preceding the middle-axis product.
    return (
        tvm.ir.structural_equal(initial, tirx.BufferStore(output, tirx.const(0, "float32"), spatial))
        and tvm.ir.structural_equal(store, tirx.BufferStore(output, accumulator + term, spatial))
    )


def _broadcast_weighted_sum(func, block, config, device):
    """Match a penultimate sum with one broadcast weight per input row."""
    first, second, output = [func.buffer_map[p] for p in func.params]
    values, weights = (second, first) if _shape(first)[-1:] == (1,) else (first, second)
    shape = _shape(values)
    if len(shape) < 3 or _shape(weights) != (*shape[:-1], 1) or str(weights.dtype) != "float32":
        return None
    batch, extent, columns = shape[:-2], shape[-2], shape[-1]
    if not _short_middle_axis((math.prod(batch), extent, columns)):
        return None
    if _shape(output) not in ((*batch, columns), (*batch, 1, columns)):
        return None

    # Buffer ABI order need not match the operand order of the product.
    for weight_first in (False, True):
        def term(*indices):
            value = values[indices].astype("float32")
            weight = weights[(*indices[:-1], tirx.const(0, indices[-1].dtype))]
            return weight * value if weight_first else value * weight

        def expression(_, *indices):
            return term(*indices[:len(batch)], indices[-1], indices[-2])

        if _matches_sum(block, [values, weights, output], extent, expression):
            kernel = _column_sum(func, config, shape, term, lambda x: x, block=block, device=device)
            return _finish(preserve_product_rounding(kernel, block.body.value), func, "fused_middle_axis_weighted_sum")
    return None


def try_schedule_reduction_prologue(func, config=None, *, device=None):
    """Recognize a single fully inlined, zero-initialized FP32 weighted sum."""
    if len(func.params) not in (3, 4, 5) or any(param not in func.buffer_map for param in func.params):
        return None
    output = func.buffer_map[func.params[-1]]
    if str(output.dtype) != "float32":
        return None
    prepared = _prepare(func)
    if prepared is None:
        return None
    normalized, blocks, reduction = prepared
    if len(blocks) != 1:
        return None
    if len(func.params) == 3:
        return _broadcast_weighted_sum(normalized, reduction, config, device)
    if len(output.shape) != 3:
        return None
    buffers = _prologue_buffers(normalized, reduction)
    if (matched := _match_buffers(buffers)) is None:
        return None
    rule, extent, make_term = matched
    if not _matches_sum(reduction, buffers, extent, make_term):
        return None
    output_shape = _shape(buffers[-1])
    rows = math.prod(output_shape)
    cores, threads = _settings(config, rows)
    threads = min(threads, 1 << (extent - 1).bit_length())
    tiles = (rows + cores - 1) // cores
    row_dtype = "uint32" if tiles * cores >= 2**31 else "int32"
    chunk_size = min(extent, 16384)
    chunks = (extent + chunk_size - 1) // chunk_size
    col_dtype = "uint32" if chunks * chunk_size >= 2**31 else "int32"
    middle_axis = rule == "fused_middle_axis_weighted_sum"
    source_shape = _shape(buffers[-2])
    signed_sum = extent > 1 and preserve_negative_zero(reduction, device, source_shape, 1 if middle_axis else 3, middle_axis)

    def contribution(row, column):
        batch = row // (output_shape[1] * output_shape[2])
        middle = (row // output_shape[2]) % output_shape[1]
        last = row % output_shape[2]
        return make_term(buffers, batch, middle, last, column)

    @T.prim_func
    def weighted_sum(Y: T.Tensor(output_shape, "float32")):
        with T.Kernel(cores) as bx:
            y = T.Tensor((rows,), "float32", Y.data)
            for tile in T.serial(tiles):
                row = T.Cast(row_dtype, tile) * cores + bx
                if row < rows:
                    with T.SimtVF(threads=threads):
                        if extent == 1:
                            # A singleton copies the product including its sign of zero.
                            for i in T.Parallel(1):
                                y[row] = contribution(row, i)
                        else:
                            partial = T.alloc_reducer((1,), "float32", op="sum")
                            result = T.alloc_fragment((1,), "float32")
                            if signed_sum:
                                classes = T.alloc_reducer((1,), "float32", op="max")
                                other = T.alloc_fragment((1,), "float32")
                                T.reducer_init(classes)
                            if chunks > 1:
                                for i in T.Parallel(1):
                                    result[i] = T.float32(0)
                            for chunk in T.serial(chunks):
                                if chunks > 1:
                                    T.reducer_init(partial, result[0])
                                else:
                                    T.reducer_init(partial)
                                for lane in T.Parallel(chunk_size):
                                    col = T.Cast(col_dtype, chunk) * chunk_size + lane
                                    if col < extent:
                                        value = contribution(row, col)
                                        T.reducer_update(partial[0], value)
                                        if signed_sum:
                                            T.reducer_update(classes[0], differs_from_negative_zero(value))
                                T.finalize_reducer(partial, result)
                            if signed_sum:
                                T.finalize_reducer(classes, other)
                            for i in T.Parallel(1):
                                if signed_sum:
                                    y[row] = restore_sum(result[i], other[i])
                                else:
                                    y[row] = result[i]

    # Expressions generated by make_term read the original input buffers.
    # Keep those handles in their original call_tir positions.
    inputs = list(normalized.params[:-1])
    buffer_map = {param: normalized.buffer_map[param] for param in inputs}
    buffer_map.update(weighted_sum.buffer_map)
    kernel = tirx.PrimFunc(
        [*inputs, *weighted_sum.params], weighted_sum.body, weighted_sum.ret_type, buffer_map, weighted_sum.attrs
    )
    return _finish(preserve_product_rounding(kernel, reduction.body.value), func, rule)


def _prologue_buffers(func, block):
    """Recover operand roles from the summed expression, independent of input ABI order."""
    if not isinstance(block.body.value, tirx.Add):
        return []
    inputs = [func.buffer_map[param] for param in func.params[:-1]]
    loads = [node.buffer for node in _nodes(block.body.value.b, tirx.BufferLoad)]
    if len(loads) != len(inputs) or set(loads) != set(inputs):
        return []
    # The exact expression and all indices are subsequently proved in
    # _matches_sum. These lists only identify candidate roles in expression order.
    if len(loads) == 4:
        activation, weight, scale, value = loads
        roles = [weight, scale, activation, value]
    else:
        value, numerator, denominator = loads
        roles = [numerator, denominator, value]
    return [*roles, func.buffer_map[func.params[-1]]]
