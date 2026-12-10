"""Ascend SIMT schedules for row-local inverse RMS statistics and their consumers.

The fused kernel keeps the graph's FP32 arithmetic tree verbatim. Only the
reduction result becomes a scalar; every other operand is re-read from the
output position with the coordinate map the producer used, so the fused kernel
rounds like the decomposed baseline. Matching is expressed over proven
properties (complete reduction axis, broadcast read map, a single rsqrt
anchor), never over one graph's parameter count or dtype list.
"""

import math

from tilelang import tvm
from tilelang.ascend import language as T
from tvm import tirx

from .elementwise import legalize_scalar_arithmetic
from .operators import (
    _accumulator_load,
    _complete_output,
    _coordinates,
    _finish,
    _indices_equal,
    _nodes,
    _prepare,
    _reduction_axis,
    _settings,
    _shape,
)

# Pointwise vocabulary the elementwise schedule also emits. Every node is
# rebuilt with the same dtype and operand order, so no extra rounding appears.
_EPILOGUE_NODES = (
    tirx.Add,
    tirx.Sub,
    tirx.Mul,
    tirx.Div,
    tirx.Min,
    tirx.Max,
    tirx.LT,
    tirx.LE,
    tirx.GT,
    tirx.GE,
    tirx.EQ,
    tirx.NE,
    tirx.And,
    tirx.Or,
)
_FLOAT_DTYPES = ("float32", "float16", "bfloat16")


def _plain_load(expr):
    """Only a predicate-free global read may be relocated into another kernel."""
    return isinstance(expr, tirx.BufferLoad) and expr.predicate is None


def _read_map(buffer, output_shape, output_indices, indices, analyzer):
    """Prove that ``indices`` re-reads ``buffer`` at the output position.

    A fused operand mirrors a leading or a trailing slice of the output
    coordinates, and an axis of extent one collapses to a constant zero (the
    same contract the elementwise and GEMM epilogues use). The observed index is
    compared against the projected output coordinate, so an ambiguous shape (a
    square output, where both alignments fit) is resolved by what the producer
    actually wrote instead of by declaration order. Anything permuted, shortened
    or partially covered is rejected: the rebuilt kernel derives every address
    from the output position.
    """
    shape = _shape(buffer)
    if shape is None or len(shape) > len(output_shape):
        return None
    for start in sorted({0, len(output_shape) - len(shape)}):
        axes = []
        for step, (extent, index) in enumerate(zip(shape, indices[start:])):
            axis = start + step
            if extent == output_shape[axis] and analyzer.can_prove_equal(index, output_indices[axis]):
                axes.append(axis)
            elif extent == 1 and analyzer.can_prove_equal(index, 0):
                axes.append(None)
            else:
                break
        else:
            return axes
    return None


def _statistic(expr, accumulator, output_shape, output_indices, extent, analyzer):
    """Match rsqrt(mean + epsilon), retaining the original FP32 arithmetic tree."""
    if expr.op != tvm.ir.Op.get("tirx.rsqrt") or len(expr.args) != 1 or str(expr.dtype) != "float32":
        return None
    add = expr.args[0]
    if not isinstance(add, tirx.Add):
        return None
    eps, mean = (add.a, add.b) if isinstance(add.a, tirx.FloatImm) else (add.b, add.a)
    if not isinstance(eps, tirx.FloatImm) or str(eps.dtype) != "float32" or not math.isfinite(eps.value):
        return None
    if isinstance(mean, tirx.Div):
        load, divisor = mean.a, mean.b
        if not isinstance(divisor, tirx.FloatImm) or divisor.value != extent:
            return None
    elif isinstance(mean, tirx.Mul):
        load, factor = (mean.a, mean.b) if _plain_load(mean.a) else (mean.b, mean.a)
        if not isinstance(factor, tirx.FloatImm) or factor.value != tirx.const(1.0 / extent, "float32").value:
            return None
    else:
        return None
    if not _plain_load(load) or not load.buffer.same_as(accumulator):
        return None
    if _read_map(accumulator, output_shape, output_indices, load.indices, analyzer) is None:
        return None
    total = tirx.Var("sum_value", "float32")
    template = tirx.stmt_functor.ir_transform(tirx.Evaluate(expr), lambda node: total if node.same_as(load) else None, None).value
    return lambda value: tirx.stmt_functor.substitute(template, {total: value})


def _epilogue(expr, statistic, inputs, output_shape, output_indices, columns, out_dtype, analyzer):
    """Rebuild the pointwise consumer around a placeholder statistic value.

    Every literal, cast and operand order is copied verbatim; the fused kernel
    only replaces the reduction result and re-addresses reads of graph inputs.
    The result reports whether any input was consumed, so the caller can name a
    pure statistic separately. A rejected rewrite returns ``None``.
    """
    row = tirx.Var("epilogue_row", "int32")
    column = tirx.Var("epilogue_column", "int32")
    inv_rms = tirx.Var("inv_rms", "float32")
    coordinates = _coordinates(output_shape, row * columns + column)
    consumed = [0]

    def rewrite(node):
        if node.same_as(statistic):
            return inv_rms
        if isinstance(node, (tirx.FloatImm, tirx.IntImm)):
            return node
        if isinstance(node, _EPILOGUE_NODES):
            left, right = rewrite(node.a), rewrite(node.b)
            return type(node)(left, right) if left is not None and right is not None else None
        if isinstance(node, tirx.Cast):
            value = rewrite(node.value)
            return tirx.Cast(node.dtype, value) if value is not None and str(node.dtype) in _FLOAT_DTYPES else None
        if isinstance(node, tirx.Select):
            condition, selected_on, selected_off = rewrite(node.condition), rewrite(node.true_value), rewrite(node.false_value)
            if condition is None or selected_on is None or selected_off is None:
                return None
            return tirx.Select(condition, selected_on, selected_off)
        if _plain_load(node):
            for buffer in inputs:
                if not node.buffer.same_as(buffer):
                    continue
                axes = _read_map(buffer, output_shape, output_indices, node.indices, analyzer)
                if axes is None:
                    return None
                consumed[0] += 1
                return buffer[tuple(
                    tirx.IntImm("int32", 0) if axis is None else coordinates[axis] for axis in axes
                )]
        return None

    template = rewrite(expr)
    if template is None:
        return None
    template = legalize_scalar_arithmetic(template)

    def build(row_value, column_value, value):
        fused = tirx.stmt_functor.substitute(template, {row: row_value, column: column_value, inv_rms: value})
        return fused if str(fused.dtype) == out_dtype else tirx.Cast(out_dtype, fused)

    return build, bool(consumed[0])


def try_schedule_reduction_epilogue(func, config=None):
    """Fuse one complete FP32 sum, its inverse RMS statistic and every consumer."""
    if len(func.params) < 2 or any(param not in func.buffer_map for param in func.params):
        return None
    prepared = _prepare(func)
    if prepared is None:
        return None
    normalized, blocks, reduction = prepared
    buffers = [normalized.buffer_map[param] for param in normalized.params]
    output = buffers[-1]
    update, initial = reduction.body, reduction.init
    if (
        len(blocks) != 2
        or not isinstance(update.value, tirx.Add)
        or str(update.buffer.dtype) != "float32"
        # compute_inline can erase a predicate on an inlined producer.
        or any(stmt.predicate is not None for stmt in _nodes(func.body, (tirx.BufferLoad, tirx.BufferStore)))
        or not isinstance(initial, tirx.BufferStore)
        or not initial.buffer.same_as(update.buffer)
        or not tvm.ir.structural_equal(initial.value, tirx.const(0, "float32"))
        or not _indices_equal(initial.indices, update.indices, tvm.arith.Analyzer())
    ):
        return None
    left, right = update.value.a, update.value.b
    if _accumulator_load(left, update.buffer, update.indices):
        load = right
    elif _accumulator_load(right, update.buffer, update.indices):
        load = left
    else:
        return None
    if not _plain_load(load) or str(load.dtype) != "float32" or not any(load.buffer.same_as(buffer) for buffer in buffers[:-1]):
        return None
    source = load.buffer
    shape, reduced_shape, output_shape = _shape(source), _shape(update.buffer), _shape(output)
    if shape is None or reduced_shape is None or output_shape is None or output_shape not in (shape, reduced_shape):
        return None
    axis = _reduction_axis(reduction, source, load, shape, reduced_shape)
    if axis is None:
        return None
    final = next(block for block in blocks if not block.same_as(reduction))
    if not final.body.buffer.same_as(output) or final.init is not None or not _complete_output(final, output_shape):
        return None
    if output_shape == shape and axis != len(shape) - 1:
        # A whole-row output is re-decoded per trailing axis, which is the axis
        # this reduction must therefore own.
        return None
    analyzer = tvm.arith.Analyzer()
    for block_axis in final.iter_vars:
        analyzer.bind(block_axis.var, block_axis.dom)
    indices = list(final.body.indices)
    extent = shape[axis]
    calls = _nodes(final.body.value, tirx.Call)
    if len(calls) != 1:
        return None
    statistic = _statistic(calls[0], update.buffer, output_shape, indices, extent, analyzer)
    if statistic is None:
        return None

    squeezed = shape[:axis] + shape[axis + 1 :]
    rows = math.prod(squeezed)
    columns = math.prod(output_shape) // rows
    out_dtype = str(output.dtype)
    rewritten = _epilogue(final.body.value, calls[0], buffers[:-1], output_shape, indices, columns, out_dtype, analyzer)
    if rewritten is None:
        return None
    build, consumed = rewritten

    cores, threads = _settings(config, rows)
    threads = min(threads, 1 << (extent - 1).bit_length())
    tiles = (rows + cores - 1) // cores
    row_dtype = "uint32" if tiles * cores >= 2**31 else "int32"
    extent_chunk = min(extent, 16384)
    extent_chunks = (extent + extent_chunk - 1) // extent_chunk
    extent_dtype = "uint32" if extent_chunks * extent_chunk >= 2**31 else "int32"
    column_chunk = min(columns, 16384)
    column_chunks = (columns + column_chunk - 1) // column_chunk
    column_dtype = "uint32" if column_chunks * column_chunk >= 2**31 else "int32"
    spatial = [block_axis for block_axis in reduction.iter_vars if block_axis.iter_type == tirx.IterVar.DataPar]
    if len(spatial) == len(shape):
        # Keep-dimensional reductions carry a singleton spatial axis for the
        # reduced buffer; it is not part of the source read.
        spatial = spatial[:axis] + spatial[axis + 1 :]
    if len(spatial) != len(squeezed):
        return None
    reduce_var = next(block_axis.var for block_axis in reduction.iter_vars if block_axis.iter_type == tirx.IterVar.CommReduce)

    def source_at(row, column):
        fused = dict(zip([block_axis.var for block_axis in spatial], _coordinates(squeezed, row)))
        fused[reduce_var] = column
        return tirx.stmt_functor.substitute(load, fused)

    @T.prim_func
    def kernel(Y: T.Tensor(output_shape, out_dtype)):
        with T.Kernel(cores) as bx:
            y = T.Tensor((rows, columns), out_dtype, Y.data)
            for tile in T.serial(tiles):
                row = T.Cast(row_dtype, tile) * cores + bx
                if row < rows:
                    with T.SimtVF(threads=threads):
                        result = T.alloc_fragment((1,), "float32")
                        scale = T.alloc_fragment((1,), "float32")
                        partial = T.alloc_reducer((1,), "float32", op="sum")
                        if extent_chunks > 1:
                            for i in T.Parallel(1):
                                result[i] = T.float32(0)
                        for chunk in T.serial(extent_chunks):
                            if extent_chunks > 1:
                                T.reducer_init(partial, result[0])
                            else:
                                T.reducer_init(partial)
                            for lane in T.Parallel(extent_chunk):
                                extent_lane = T.Cast(extent_dtype, chunk) * extent_chunk + lane
                                if extent_lane < extent:
                                    T.reducer_update(partial[0], source_at(row, T.Cast("int32", extent_lane)))
                            T.finalize_reducer(partial, result)
                        for i in T.Parallel(1):
                            scale[i] = statistic(result[i])
                        for chunk in T.serial(column_chunks):
                            for lane in T.Parallel(column_chunk):
                                element = T.Cast(column_dtype, chunk) * column_chunk + lane
                                if element < columns:
                                    y[row, element] = build(row, T.Cast("int32", element), scale[0])

    inputs = list(normalized.params[:-1])
    buffer_map = {param: normalized.buffer_map[param] for param in inputs}
    for param, buffer in kernel.buffer_map.items():
        buffer_map[param] = buffer
    scheduled = tirx.PrimFunc([*inputs, *kernel.params], kernel.body, kernel.ret_type, buffer_map, kernel.attrs)
    if not consumed:
        rule = "fused_row_rsqrt"
    elif output_shape == shape:
        rule = "fused_row_rmsnorm"
    else:
        rule = "fused_row_scaled_rsqrt"
    return _finish(scheduled, func, rule)
