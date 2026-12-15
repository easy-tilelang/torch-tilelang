"""Ascend SIMT schedules for row-local inverse RMS statistics and their consumers."""

import math

from tilelang import tvm
from tilelang.ascend import language as T
from tvm import tirx

from .elementwise import legalize_scalar_arithmetic, preserve_product_rounding
from .operators import _accumulator_load, _complete_output, _finish, _nodes, _prepare, _reduction_axis, _settings, _shape


def _indices_equal(actual, expected, analyzer):
    return len(actual) == len(expected) and all(analyzer.can_prove_equal(a, b) for a, b in zip(actual, expected))


def _plain_load(expr):
    return isinstance(expr, tirx.BufferLoad) and expr.predicate is None


def _statistic(expr, accumulator, indices, width, analyzer):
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
        if not isinstance(divisor, tirx.FloatImm) or divisor.value != width:
            return None
    elif isinstance(mean, tirx.Mul):
        load, factor = (mean.a, mean.b) if _plain_load(mean.a) else (mean.b, mean.a)
        if not isinstance(factor, tirx.FloatImm) or factor.value != tirx.const(1.0 / width, "float32").value:
            return None
    else:
        return None
    if not _plain_load(load) or not load.buffer.same_as(accumulator) or not _indices_equal(load.indices, indices, analyzer):
        return None
    total = tirx.Var("sum_value", "float32")
    template = tirx.stmt_functor.ir_transform(tirx.Evaluate(expr), lambda node: total if node.same_as(load) else None, None).value
    return lambda value: tirx.stmt_functor.substitute(template, {total: value})


def _epilogue(expr, statistic, inputs, index_maps, analyzer, scaled):
    """Replace only proven pointwise loads, preserving operand order and all casts."""
    inv_rms = tirx.Var("inv_rms", "float32")
    args = [tirx.Var(f"input_{i}", buf.dtype) for i, buf in enumerate(inputs)]
    uses = [0] * len(inputs)
    constants = 0
    stats_uses = 0

    def substitute(node):
        nonlocal constants, stats_uses
        if node.same_as(statistic):
            stats_uses += 1
            return inv_rms
        if isinstance(node, tirx.Mul):
            a, b = substitute(node.a), substitute(node.b)
            return tirx.Mul(a, b) if a is not None and b is not None else None
        if isinstance(node, tirx.Cast) and str(node.dtype) in ("float32", "float16", "bfloat16"):
            value = substitute(node.value)
            return tirx.Cast(node.dtype, value) if value is not None else None
        if isinstance(node, tirx.FloatImm) and str(node.dtype) == "float32" and math.isfinite(node.value):
            constants += 1
            return node
        if _plain_load(node):
            for i, buf in enumerate(inputs):
                if node.buffer.same_as(buf) and _indices_equal(node.indices, index_maps[i], analyzer):
                    uses[i] += 1
                    return args[i]
        return None

    template = substitute(expr)
    if template is None or uses != [1] * len(inputs) or stats_uses != 1 or constants != int(scaled):
        return None
    template = legalize_scalar_arithmetic(template)
    return lambda stat, x, w: tirx.stmt_functor.substitute(template, {inv_rms: stat, args[0]: x, args[1]: w})


def try_schedule_reduction_epilogue(func, config=None):
    """Match a single complete FP32 last-axis sum followed by an inverse RMS statistic."""
    if len(func.params) not in (2, 4):
        return None
    prepared = _prepare(func)
    if prepared is None:
        return None
    normalized, blocks, reduction = prepared
    buffers = [normalized.buffer_map[p] for p in normalized.params]
    output = buffers[-1]
    update, init = reduction.body, reduction.init
    if (len(blocks) != 2 or not isinstance(update.value, tirx.Add) or str(update.buffer.dtype) != "float32"
            or not isinstance(init, tirx.BufferStore) or not init.buffer.same_as(update.buffer)
            or not tvm.ir.structural_equal(init.value, tirx.const(0, "float32"))
            or not _indices_equal(init.indices, update.indices, tvm.arith.Analyzer())):
        return None
    a, b = update.value.a, update.value.b
    if _accumulator_load(a, update.buffer, update.indices):
        load = b
    elif _accumulator_load(b, update.buffer, update.indices):
        load = a
    else:
        return None
    if not _plain_load(load) or str(load.dtype) != "float32" or load.buffer not in buffers[:-1]:
        return None
    source = load.buffer
    shape, reduced_shape, output_shape = _shape(source), _shape(update.buffer), _shape(output)
    if not shape or reduced_shape is None:
        return None
    if _reduction_axis(reduction, source, load, shape, reduced_shape) != len(shape) - 1:
        return None
    final = next(block for block in blocks if not block.same_as(reduction))
    if not final.body.buffer.same_as(output) or final.init is not None or not _complete_output(final, output_shape):
        return None

    width = shape[-1]
    extras = [buf for buf in buffers[:-1] if not buf.same_as(source)]
    broadcast = bool(extras) and output_shape == shape
    scaled = bool(extras) and not broadcast
    if broadcast:
        # The full activation and precomputed square are distinct kernel inputs.
        if len(shape) < 2 or {tuple(_shape(buf)) for buf in extras} != {shape, (width,)}:
            return None
        extras.sort(key=lambda buf: len(buf.shape), reverse=True)
        if str(extras[0].dtype) != "float32":
            return None
    elif output_shape != reduced_shape or str(output.dtype) != "float32":
        return None
    elif any(_shape(buf) != reduced_shape or str(buf.dtype) != "float32" for buf in extras):
        return None

    analyzer = tvm.arith.Analyzer()
    for axis in final.iter_vars:
        analyzer.bind(axis.var, axis.dom)
    indices = list(final.body.indices)
    stat_indices = indices
    if broadcast:
        stat_indices = indices[:-1] + ([0] if len(reduced_shape) == len(shape) else [])
    calls = _nodes(final.body.value, tirx.Call)
    if len(calls) != 1:
        return None
    statistic = _statistic(calls[0], update.buffer, stat_indices, width, analyzer)
    if statistic is None:
        return None
    if extras:
        index_maps = [indices, [indices[-1]] if broadcast else indices]
        post = _epilogue(final.body.value, calls[0], extras, index_maps, analyzer, scaled)
        if post is None:
            return None
    elif not final.body.value.same_as(calls[0]):
        return None

    rows = math.prod(shape[:-1])
    cores, threads = _settings(config, rows)
    threads = min(threads, 1 << (width - 1).bit_length())
    tiles = (rows + cores - 1) // cores
    row_dtype = "uint32" if tiles * cores >= 2**31 else "int32"
    chunk_size = min(width, 16384)
    chunks = (width + chunk_size - 1) // chunk_size
    column_dtype = "uint32" if chunks * chunk_size >= 2**31 else "int32"

    @T.macro
    def reduce_row(x, row, result):
        partial = T.alloc_reducer((1,), "float32", op="sum")
        if chunks > 1:
            for j in T.Parallel(1):
                result[j] = T.float32(0)
        for chunk in T.serial(chunks):
            if chunks > 1:
                T.reducer_init(partial, result[0])
            else:
                T.reducer_init(partial)
            for j in T.Parallel(chunk_size):
                column = T.Cast(column_dtype, chunk) * chunk_size + j
                if column < width:
                    T.reducer_update(partial[0], x[row, column])
            T.finalize_reducer(partial, result)

    if not extras:
        @T.prim_func
        def kernel(S: T.Tensor(shape, "float32"), Y: T.Tensor(output_shape, "float32")):
            with T.Kernel(cores) as bx:
                s = T.Tensor((rows, width), "float32", S.data)
                y = T.Tensor((rows,), "float32", Y.data)
                for tile in T.serial(tiles):
                    row = T.Cast(row_dtype, tile) * cores + bx
                    if row < rows:
                        with T.SimtVF(threads=threads):
                            result = T.alloc_fragment((1,), "float32")
                            reduce_row(s, row, result)
                            for j in T.Parallel(1):
                                y[row] = statistic(result[j])

        return _finish(preserve_product_rounding(kernel, calls[0]), func, "fused_last_axis_rsqrt")

    x_shape, w_shape = map(_shape, extras)
    x_dtype, w_dtype = (str(buf.dtype) for buf in extras)
    out_dtype = str(output.dtype)
    columns = width if broadcast else 1

    @T.prim_func
    def kernel(S: T.Tensor(shape, "float32"), X: T.Tensor(x_shape, x_dtype), W: T.Tensor(w_shape, w_dtype), Y: T.Tensor(output_shape, out_dtype)):
        with T.Kernel(cores) as bx:
            s = T.Tensor((rows, width), "float32", S.data)
            x = T.Tensor((rows, columns), x_dtype, X.data)
            w = T.Tensor((width if broadcast else rows,), w_dtype, W.data)
            y = T.Tensor((rows, columns), out_dtype, Y.data)
            for tile in T.serial(tiles):
                row = T.Cast(row_dtype, tile) * cores + bx
                if row < rows:
                    with T.SimtVF(threads=threads):
                        result = T.alloc_fragment((1,), "float32")
                        scale = T.alloc_fragment((1,), "float32")
                        reduce_row(s, row, result)
                        for j in T.Parallel(1):
                            scale[j] = statistic(result[j])
                        if broadcast:
                            for chunk in T.serial(chunks):
                                for j in T.Parallel(chunk_size):
                                    column = T.Cast(column_dtype, chunk) * chunk_size + j
                                    if column < width:
                                        y[row, column] = post(scale[0], x[row, column], w[column])
                        else:
                            for j in T.Parallel(1):
                                y[row, j] = post(scale[j], x[row, j], w[row])

    # FX may place the weight or the full activation before the reduction input.
    # Keep that caller ABI while binding each argument to its proven role.
    canonical = [source, *extras, output]
    params = [kernel.params[canonical.index(buf)] for buf in buffers]
    kernel = tirx.PrimFunc(params, kernel.body, kernel.ret_type, kernel.buffer_map, kernel.attrs)
    rule = "fused_last_axis_rmsnorm" if broadcast else "fused_last_axis_scaled_rsqrt"
    return _finish(preserve_product_rounding(kernel, calls[0]), func, rule)
