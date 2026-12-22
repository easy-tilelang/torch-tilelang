"""Conservative Ascend schedules for canonical graph reductions and GEMMs.

These rules consume unscheduled TIR produced by Relax legalization.  Pattern
recognition proves the indexing contract before replacing loops with Ascend
tile operations; an unmatched function is left to the graph fallback path.
"""

from ctypes import c_float
import math

from tilelang import tvm
from tilelang.ascend import language as T
from tvm import s_tir, te, tirx

from ...config import schedule_limits
from ...compat.tilelang import gemm_stride_reason, supports_cube_tiles
from .elementwise import has_predicated_access
from .schedule import UnsupportedScheduleError
from .sum_zero import differs_from_negative_zero, preserve_negative_zero, restore_sum

_FLOAT_DTYPES = {"float16", "bfloat16", "float32"}


def _nodes(node, kind):
    found = []
    tirx.stmt_functor.post_order_visit(node, lambda value: found.append(value) if isinstance(value, kind) else None)
    return found


def _same(a, b):
    return a.same_as(b)


def _equal(a, b):
    return tvm.arith.Analyzer().can_prove_equal(a, b)


def _shape(buffer):
    if buffer.scope() != "global" or str(buffer.dtype) not in _FLOAT_DTYPES:
        return None
    if not all(isinstance(value, tirx.IntImm) and int(value) > 0 for value in buffer.shape):
        return None
    shape = tuple(int(value) for value in buffer.shape)
    if buffer.axis_separators or math.prod(shape) > 2**31 - 1:
        return None
    if not isinstance(buffer.elem_offset, tirx.IntImm) or int(buffer.elem_offset) != 0:
        return None
    if buffer.strides:
        stride = 1
        for extent, actual in zip(reversed(shape), reversed(buffer.strides)):
            if not _equal(actual, stride):
                return None
            stride *= extent
    return shape


def _strip_cast(value):
    while isinstance(value, tirx.Cast) and str(value.dtype) in _FLOAT_DTYPES:
        value = value.value
    return value


def _load(value, buffer, indices=None):
    value = _strip_cast(value)
    return (
        isinstance(value, tirx.BufferLoad)
        and _same(value.buffer, buffer)
        and (indices is None or (len(indices) == len(value.indices) and all(_equal(a, b) for a, b in zip(value.indices, indices))))
    )


def _accumulator_load(value, buffer, indices):
    return isinstance(value, tirx.BufferLoad) and _load(value, buffer, indices)


def _input_load(value, buffer, indices):
    while isinstance(value, tirx.Cast):
        if str(value.dtype) not in (str(buffer.dtype), "float32"):
            return False
        value = value.value
    return _load(value, buffer, indices)


def _number(value):
    value = _strip_cast(value)
    return float(value.value) if isinstance(value, (tirx.FloatImm, tirx.IntImm)) else None


def _complete_regions(func, output):
    """Prove realizations cover their declared domains before dropping loops."""
    domains = {}
    parameters = set(func.buffer_map.values())
    output_writers = 0

    def visit(stmt, in_block=False):
        nonlocal output_writers
        if isinstance(stmt, tirx.For):
            if stmt.kind != tirx.ForKind.SERIAL or (stmt.step is not None and not _equal(stmt.step, 1)):
                return False
            domains[stmt.loop_var] = (stmt.min, stmt.extent)
            valid = visit(stmt.body, in_block)
            del domains[stmt.loop_var]
            return valid
        if isinstance(stmt, tirx.SeqStmt):
            return all(visit(child, in_block) for child in stmt.seq)
        if isinstance(stmt, tirx.SBlockRealize):
            if not _equal(stmt.predicate, 1) or len(stmt.iter_values) != len(stmt.block.iter_vars):
                return False
            seen = set()
            for axis, value in zip(stmt.block.iter_vars, stmt.iter_values):
                if isinstance(value, tirx.IntImm) and _equal(axis.dom.extent, 1) and _equal(value, axis.dom.min):
                    continue
                if not isinstance(value, tirx.Var) or value not in domains or value in seen:
                    return False
                minimum, extent = domains[value]
                if not _equal(minimum, axis.dom.min) or not _equal(extent, axis.dom.extent):
                    return False
                seen.add(value)
            if any(it.iter_type == tirx.IterVar.CommReduce for it in stmt.block.iter_vars):
                if any(var not in seen and not _equal(extent, 1) for var, (_, extent) in domains.items()):
                    return False
            return visit(stmt.block, in_block)
        if isinstance(stmt, tirx.SBlock):
            if stmt.iter_vars:
                if not isinstance(stmt.body, tirx.BufferStore):
                    return False
                target = stmt.body.buffer
                if target in parameters and not _same(target, output):
                    return False
                output_writers += int(_same(target, output))
            elif stmt.name_hint != "root":
                return False
            return visit(stmt.body, bool(stmt.iter_vars)) and (stmt.init is None or visit(stmt.init, bool(stmt.iter_vars)))
        return isinstance(stmt, tirx.BufferStore) and in_block

    return visit(func.body) and output_writers == 1


def _prepare(func):
    """Inline only complete injective intermediates, keeping the reduction."""
    if any(param not in func.buffer_map for param in func.params) or len(func.params) < 2:
        return None
    if any(_shape(func.buffer_map[param]) is None for param in func.params):
        return None
    output = func.buffer_map[func.params[-1]]
    if not _complete_regions(func, output) or has_predicated_access(func):
        return None
    blocks = [block for block in _nodes(func.body, tirx.SBlock) if block.iter_vars]
    reductions = [block for block in blocks if any(it.iter_type == tirx.IterVar.CommReduce for it in block.iter_vars)]
    if len(reductions) != 1:
        return None
    if any(not isinstance(block.body, tirx.BufferStore) or len(block.writes) != 1 for block in blocks):
        return None
    expected_stores = len(blocks) + sum(block.init is not None for block in blocks)
    if len(_nodes(func.body, tirx.BufferStore)) != expected_stores:
        return None
    if any(not _equal(realize.predicate, 1) for realize in _nodes(func.body, tirx.SBlockRealize)):
        return None
    if any(loop.kind != tirx.ForKind.SERIAL or not _equal(loop.min, 0) for loop in _nodes(func.body, tirx.For)):
        return None
    if _nodes(func.body, (tirx.IfThenElse, tirx.While, tirx.AttrStmt, tirx.Evaluate)):
        return None
    try:
        schedule = s_tir.Schedule(func)
        for block in blocks:
            if _same(block, reductions[0]) or _same(block.body.buffer, output):
                continue
            schedule.compute_inline(schedule.get_sblock(block.name_hint))
        func = schedule.mod["main"]
    except (tvm.error.TVMError, ValueError):
        return None
    blocks = [block for block in _nodes(func.body, tirx.SBlock) if block.iter_vars]
    reductions = [block for block in blocks if any(it.iter_type == tirx.IterVar.CommReduce for it in block.iter_vars)]
    if len(reductions) != 1 or len(blocks) > 2:
        return None
    return func, blocks, reductions[0]


def _finish(kernel, original, rule):
    symbol = original.attrs.get("global_symbol", "main") if original.attrs is not None else "main"
    return kernel.with_attr({"global_symbol": symbol, "tirx.noalias": True, "tirx.is_scheduled": True, "tl.graph_schedule": rule})


def _complete_output(block, shape):
    if len(block.iter_vars) != len(shape) or len(block.body.indices) != len(shape):
        return False
    return all(
        axis.iter_type == tirx.IterVar.DataPar and _equal(axis.dom.min, 0) and _equal(axis.dom.extent, extent) and _equal(index, axis.var)
        for axis, extent, index in zip(block.iter_vars, shape, block.body.indices)
    )


def _settings(config, rows):
    _, threads, cores = schedule_limits(config)
    return min(cores, rows), threads


def _reduction_axis(block, source, input_value, source_shape, output_shape):
    """Prove one complete reduction axis and the order of the surviving axes."""
    spatial = [it for it in block.iter_vars if it.iter_type == tirx.IterVar.DataPar]
    reductions = [it for it in block.iter_vars if it.iter_type == tirx.IterVar.CommReduce]
    rank = len(source_shape)
    if len(reductions) != 1 or len(spatial) not in (rank - 1, rank) or len(block.iter_vars) != len(spatial) + 1:
        return None
    reduction = reductions[0]
    load = _strip_cast(input_value)
    if not isinstance(load, tirx.BufferLoad) or not _same(load.buffer, source):
        return None
    axis = next((i for i, index in enumerate(load.indices) if _equal(index, reduction.var)), None)
    if axis != rank - 1 and not (rank >= 3 and axis == rank - 2):
        return None
    squeezed = source_shape[:axis] + source_shape[axis + 1:]
    if output_shape not in (squeezed, (*squeezed[:axis], 1, *squeezed[axis:])):
        return None

    axes = list(spatial)
    if len(axes) == rank:
        singleton = axes.pop(axis)
        if not _equal(singleton.dom.min, 0) or not _equal(singleton.dom.extent, 1):
            return None
    axes.insert(axis, reduction)
    if any(not _equal(it.dom.min, 0) or not _equal(it.dom.extent, extent) for it, extent in zip(axes, source_shape)):
        return None
    if not _input_load(input_value, source, [it.var for it in axes]):
        return None
    expected = [it.var for it in spatial]
    indices = block.body.indices
    if len(indices) == len(expected) + 1:
        expected.insert(axis, 0)
    if len(indices) != len(expected) or not all(_equal(a, b) for a, b in zip(indices, expected)):
        return None
    return axis


def _short_middle_axis(shape):
    # Bound unrolling to eight terms and keep at least a warp of contiguous columns.
    return len(shape) == 3 and 2 <= shape[1] <= 8 and shape[2] >= 32


def _short_axis_sum(terms, stride):
    """Match Ascend's pairings for contiguous and strided short reductions."""
    if len(terms) == 1:
        return terms[0]
    if stride == 1:
        # Combine neighbors first and carry any odd tail to the next level.
        pairs = [terms[i] + terms[i + 1] if i + 1 < len(terms) else terms[i] for i in range(0, len(terms), 2)]
        return _short_axis_sum(pairs, stride)
    return _short_axis_sum(terms[::2], stride) + _short_axis_sum(terms[1::2], stride)


def _column_sum(func, config, shape, term, apply_post, *, block, device, mean=False):
    """Each lane accumulates one column, with adjacent lanes reading adjacent values."""
    from .elementwise import make_simt_kernel

    extent, columns = shape[-2:]
    rows = math.prod(shape[:-2]) * columns
    cores, threads = _settings(config, rows)
    cores = min(cores, math.ceil(rows / threads))
    steps = math.ceil(rows / (cores * threads))
    core = tirx.Var("core", "int32")
    lane = tirx.Var("lane", "int32")
    step = tirx.Var("step", "int32")
    # extent >= 2, so even the padded output domain fits signed int32.
    row = (step * cores + core) * threads + lane
    batch, col = row // columns, row % columns
    coords = []
    for size in reversed(shape[1:-2]):
        coords.append(batch % size)
        batch = batch // size
    prefix = (batch, *reversed(coords))
    total = _short_axis_sum([term(*prefix, k, col) for k in range(extent)], stride=columns)
    output = func.buffer_map[func.params[-1]]
    keepdim = len(output.shape) == len(shape)
    if not preserve_negative_zero(block, device, shape, len(shape) - 2, keepdim, mean, default=True):
        # Unrolled addition has no +0 seed. Normalize the sum before any
        # scaling or narrowing that could introduce a genuine negative zero.
        total = tirx.if_then_else(total == 0, tirx.const(0, "float32"), total)
    indices = [*prefix, 0, col] if keepdim else [*prefix, col]
    store = tirx.BufferStore(output, apply_post(total), indices)
    loop = tirx.For(step, 0, steps, tirx.ForKind.SERIAL, tirx.IfThenElse(row < rows, store, None))
    return make_simt_kernel(func, loop, core_var=core, thread_var=lane, grid=cores, threads=threads)


def try_schedule_reduction(func, config=None, *, device=None):
    """Schedule last-axis and rank-three middle reductions, plus higher-rank penultimate sums.

    Float16 and bfloat16 inputs are accumulated in float32. Max also tracks
    NaNs and all-negative-infinity rows explicitly instead of relying on
    target-specific physical identities and NaN handling.
    """
    if len(func.params) != 2:
        return None
    prepared = _prepare(func)
    if prepared is None:
        return None
    normalized, blocks, block = prepared
    source, output = (normalized.buffer_map[param] for param in normalized.params)
    source_shape, output_shape = _shape(source), _shape(output)
    if not source_shape or output_shape is None:
        return None
    update, initial = block.body, block.init
    if (
        not isinstance(initial, tirx.BufferStore)
        or not _same(initial.buffer, update.buffer)
        or len(initial.indices) != len(update.indices)
        or not all(_equal(a, b) for a, b in zip(initial.indices, update.indices))
    ):
        return None
    value = update.value
    if isinstance(value, tirx.Add):
        op = "sum"
        if _number(initial.value) != 0:
            return None
    elif isinstance(value, tirx.Max):
        op = "max"
        identity = _number(initial.value)
        if identity not in (_number(tirx.min_value(update.buffer.dtype)), -math.inf):
            return None
    else:
        return None
    if _accumulator_load(value.a, update.buffer, update.indices):
        input_value = value.b
    elif _accumulator_load(value.b, update.buffer, update.indices):
        input_value = value.a
    else:
        return None
    axis = _reduction_axis(block, source, input_value, source_shape, output_shape)
    if axis is None:
        return None
    sum_only = len(source_shape) > 3 and axis == len(source_shape) - 2
    if sum_only and op != "sum":
        return None
    extent = source_shape[axis]
    scale = 1.0
    scalar = tirx.Var("graph_reduction_result", str(update.buffer.dtype))
    post_template = tirx.Cast(output.dtype, scalar)
    if not _same(update.buffer, output):
        finals = [candidate for candidate in blocks if _same(candidate.body.buffer, output)]
        if len(finals) != 1:
            return None
        if not _complete_output(finals[0], output_shape):
            return None
        final = finals[0].body
        post = _strip_cast(final.value)
        if _load(post, update.buffer):
            pass
        elif sum_only:
            return None
        elif op == "sum" and isinstance(post, tirx.Div) and _load(post.a, update.buffer) and _number(post.b) == extent:
            scale = 1.0 / extent
        elif op == "sum" and isinstance(post, tirx.Mul):
            factor = post.b if _load(post.a, update.buffer) else post.a if _load(post.b, update.buffer) else None
            if factor is None or _number(factor) != _number(tirx.const(1.0 / extent, factor.dtype)):
                return None
            scale = 1.0 / extent
        else:
            return None
        # A post-reduction block may only read the corresponding result, not
        # permute rows or broadcast one row to all output elements.
        loads = _nodes(final.value, tirx.BufferLoad)
        if (
            len(loads) != 1
            or len(loads[0].indices) != len(final.indices)
            or not all(_equal(a, b) for a, b in zip(loads[0].indices, final.indices))
        ):
            return None

        def replace_result(node):
            if isinstance(node, tirx.BufferLoad):
                return scalar
            if (isinstance(node, tirx.Div) and isinstance(node.b, tirx.FloatImm) and str(node.b.dtype) == "float32"
                    and axis != len(source_shape) - 1 and extent > 1):
                # Scalar division flushes subnormal means on Ascend. For
                # |sum| < divisor * FLT_MIN, eager's FP32 reciprocal multiply
                # preserves these values. Leave the surrounding casts intact.
                # FloatImm.value stores a double even for FP32. Round the
                # divisor as on device before computing its reciprocal.
                divisor = c_float(node.b.value).value
                near_underflow = tirx.abs(node.a) < tirx.const(math.ldexp(divisor, -126), "float32")
                scaled = node.a * tirx.const(1.0 / divisor, "float32")
                return tirx.if_then_else(near_underflow, scaled, node)
            return None

        post_template = tirx.stmt_functor.ir_transform(tirx.Evaluate(final.value), None, replace_result).value

    from .elementwise import legalize_scalar_arithmetic, schedule_elementwise

    post_template = legalize_scalar_arithmetic(post_template)

    def apply_post(value):
        return tirx.stmt_functor.substitute(post_template, {scalar: tirx.Cast(scalar.dtype, value)})

    rule = "last_axis_" if axis == len(source_shape) - 1 else "middle_axis_"
    keepdim = len(source_shape) == len(output_shape)
    if extent == 1 and op == "sum":
        # A singleton sum/mean preserves -0 and subnormal values.
        # Copy to the result buffer without adding the reduction's +0 seed.
        x = te.placeholder(source_shape, dtype=str(source.dtype), name="input")

        def singleton(*indices):
            return apply_post(x[(*indices[:axis], 0, *indices[axis + int(keepdim):])])

        y = te.compute(output_shape, singleton, name="singleton_sum")
        return _finish(schedule_elementwise(te.create_prim_func([x, y]), config), func, rule + "sum")

    if (axis == 1 and op == "sum" and _short_middle_axis(source_shape)) or (sum_only and 2 <= extent <= 8):
        def term(*indices):
            return tirx.Cast("float32", source[indices])

        kernel = _column_sum(normalized, config, source_shape, term, apply_post, block=block, device=device, mean=scale != 1)
        return _finish(kernel, func, "middle_axis_mean" if scale != 1 else "middle_axis_sum")

    signed_sum = op == "sum" and preserve_negative_zero(
        block, device, source_shape, axis, keepdim, mean=scale != 1,
    )
    outer = math.prod(source_shape[:axis])
    inner = math.prod(source_shape[axis + 1:])
    rows = outer * inner
    chunk_size = min(extent, 16384)
    num_chunks = (extent + chunk_size - 1) // chunk_size
    # Flattening the padded loop domain can produce an extent of 2**31.
    column_dtype = "uint32" if num_chunks * chunk_size * inner >= 2**31 else "int32"
    cores, threads = _settings(config, rows)
    row_tiles = (rows + cores - 1) // cores
    row_dtype = "uint32" if row_tiles * cores >= 2**31 else "int32"
    threads = min(threads, 1 << (extent - 1).bit_length())
    in_dtype, out_dtype = str(source.dtype), str(output.dtype)

    def max_class(value):
        # Ordered floating comparisons in generated PTO can lose NaNs.
        # Reduce a class alongside the value: NaN > +0 > ordinary > -inf.
        bits = T.reinterpret(value, "uint32")
        return T.if_then_else(
            (bits & T.uint32(0x7FFFFFFF)) > T.uint32(0x7F800000), T.float32(3),
            T.if_then_else(bits == 0, T.float32(2), T.if_then_else(bits == T.uint32(0xFF800000), T.float32(0), T.float32(1))),
        )

    def restore_max(value, kind):
        if axis != len(source_shape) - 1:
            # A middle-axis maximum of zero is +0 if any input was +0.
            zero_bits = T.if_then_else(kind == 2, T.uint32(0), T.uint32(0x80000000))
            is_zero = (T.reinterpret(value, "uint32") & T.uint32(0x7FFFFFFF)) == 0
            value = T.if_then_else(is_zero, T.reinterpret(zero_bits, "float32"), value)
        return T.if_then_else(kind == 3, T.float32(math.nan), T.if_then_else(kind == 0, T.float32(-math.inf), value))

    @T.prim_func
    def graph_reduce(X: T.Tensor(source_shape, in_dtype), Y: T.Tensor(output_shape, out_dtype)):
        with T.Kernel(cores) as bx:
            # _shape proved both buffers compact. Express their row views in
            # elements: T.reshape's intermediate bit count can overflow int32.
            x = T.Tensor((outer, extent, inner), in_dtype, X.data)
            y = T.Tensor((rows,), out_dtype, Y.data)
            for tile in T.serial(row_tiles):
                row = T.Cast(row_dtype, tile) * cores + bx
                if row < rows:
                    with T.SimtVF(threads=threads):
                        partial = T.alloc_reducer((1,), "float32", op=op)
                        result = T.alloc_fragment((1,), "float32")
                        if num_chunks > 1:
                            for i in T.Parallel(1):
                                result[i] = T.float32(0) if op == "sum" else T.float32(-math.inf)
                        if op == "max" or signed_sum:
                            classes = T.alloc_reducer((1,), "float32", op="max")
                            max_kind = T.alloc_fragment((1,), "float32")
                            T.reducer_init(classes)
                        for chunk in T.serial(num_chunks):
                            if num_chunks > 1:
                                # TileLang combines the seed once at finalize, after
                                # this chunk's lanes have reduced their contributions.
                                T.reducer_init(partial, result[0])
                            else:
                                T.reducer_init(partial)
                            for k in T.Parallel(chunk_size):
                                column = T.Cast(column_dtype, chunk) * chunk_size + k
                                if column < extent:
                                    value = T.Cast("float32", x[row // inner, column, row % inner])
                                    T.reducer_update(partial[0], value)
                                    if op == "max":
                                        T.reducer_update(classes[0], max_class(value))
                                    elif signed_sum:
                                        T.reducer_update(classes[0], differs_from_negative_zero(value))
                            T.finalize_reducer(partial, result)
                        if op == "max" or signed_sum:
                            T.finalize_reducer(classes, max_kind)
                        for i in T.Parallel(1):
                            if op == "max":
                                y[row] = apply_post(restore_max(result[i], max_kind[i]))
                            elif signed_sum:
                                y[row] = apply_post(restore_sum(result[i], max_kind[i]))
                            else:
                                y[row] = apply_post(result[i])

    return _finish(graph_reduce, func, rule + ("mean" if scale != 1 else op))


@tirx.functor.mutator
class _Epilogue(tirx.PyStmtExprMutator):
    def __init__(self, accumulator, extra_buffers, m, n, out_shape):
        super().__init__()
        self.accumulator = accumulator
        self.extra_buffers = extra_buffers
        self.m, self.n = m, n
        self.analyzer = tvm.arith.Analyzer()
        for axis, extent in zip((m, n), out_shape):
            # Singleton ranges simplify to their minimum, which must retain the index dtype.
            self.analyzer.bind(axis, tvm.ir.Range(tirx.const(0, axis.dtype), tirx.const(extent, axis.dtype)))
        self.value = tirx.Var("graph_accumulator", "float32")

    def visit_buffer_load_(self, node):
        if _same(node.buffer, self.accumulator):
            if len(node.indices) != 2 or not all(self.analyzer.can_prove_equal(a, b) for a, b in zip(node.indices, (self.m, self.n))):
                raise ValueError("GEMM epilogue reads another output tile")
            return self.value
        if not any(_same(node.buffer, buffer) for buffer in self.extra_buffers):
            raise ValueError("GEMM epilogue reads an unsupported producer")
        shape = _shape(node.buffer)
        if not shape or len(shape) > 2:
            raise ValueError("GEMM epilogue supports only static row-major bias tensors")
        expected = [self.n] if len(shape) == 1 else [self.m, self.n]
        expected = [tirx.const(0, index.dtype) if extent == 1 else index for extent, index in zip(shape, expected)]
        if len(node.indices) != len(expected) or not all(self.analyzer.can_prove_equal(a, b) for a, b in zip(node.indices, expected)):
            raise ValueError("GEMM epilogue bias uses a non-broadcast index map")
        if not all(self.analyzer.can_prove(index < extent) for index, extent in zip(node.indices, shape)):
            raise ValueError("GEMM epilogue bias is too short for the output")
        return node


def _schedule_matvec(func, config, a_shape, b_shape):
    """Use contiguous SIMT dot products for a single FP32 output column."""
    rows, width = a_shape
    half = (width + 1) // 2
    cores, threads = _settings(config, rows)

    @T.prim_func
    def matvec(A: T.Tensor(a_shape, "float32"), B: T.Tensor(b_shape, "float32"), C: T.Tensor((rows, 1), "float32")):
        with T.Kernel(cores) as bx:
            vector = T.Tensor((width,), "float32", B.data)
            for tile in T.serial(T.ceildiv(rows, cores)):
                row = tile * cores + bx
                if row < rows:
                    with T.SimtVF(threads=threads):
                        dot = T.alloc_reducer((1,), "float32", op="sum")
                        value = T.alloc_fragment((1,), "float32")
                        T.reducer_init(dot)
                        # Pair the two contiguous halves to shorten each lane's
                        # serial sum. Only an odd width leaves an unpaired term.
                        for k in T.Parallel(half):
                            first = A[row, k] * vector[k]
                            second = T.if_then_else(k + half < width, A[row, k + half] * vector[k + half], T.float32(0))
                            T.reducer_update(dot[0], first + second)
                        T.finalize_reducer(dot, value)
                        for i in T.Parallel(1):
                            C[row, i] = value[i]

    return _finish(matvec, func, "gemm")


def try_schedule_gemm(func, config=None):
    """Schedule a canonical GEMM or dense equal-batch GEMM with FP32 accumulation.

    Both logical NN and NT right operands are supported. NN is explicitly
    transposed by GM-to-L1 dn2nz, then the existing L1 NT GEMM lowering is used.
    Cube tiles stay aligned. Ascend's bounded DMA copies clip GM accesses
    and zero-pad partial GM-to-L1 loads, including transposed loads.
    """
    if len(func.params) < 3:
        return None
    prepared = _prepare(func)
    if prepared is None:
        return None
    normalized, blocks, block = prepared
    buffers = [normalized.buffer_map[param] for param in normalized.params]
    a, b, output = buffers[0], buffers[1], buffers[-1]
    a_shape, b_shape, out_shape = _shape(a), _shape(b), _shape(output)
    rank = len(out_shape)
    if rank not in (2, 3) or len(a_shape) != rank or len(b_shape) != rank or a.dtype != b.dtype or str(a.dtype) not in ("float16", "bfloat16", "float32"):
        return None
    batched = rank == 3
    batch_shape = out_shape[:-2]
    if a_shape[:-2] != batch_shape or b_shape[:-2] != batch_shape or (batched and len(buffers) != 3):
        return None
    if gemm_stride_reason(a_shape, b_shape, a.dtype.itemsize) is not None:
        return None
    m_size, k_size = a_shape[-2:]
    # The FX bmm converter emits a multiply for K=1 to preserve signed
    # zero. Keep a generic rank-3 matmul from taking a Cube path here.
    if out_shape[-2] != m_size or (batched and k_size == 1):
        return None
    n_size = out_shape[-1]
    spatial = [it for it in block.iter_vars if it.iter_type == tirx.IterVar.DataPar]
    reduction = [it for it in block.iter_vars if it.iter_type == tirx.IterVar.CommReduce]
    if len(spatial) != rank or len(reduction) != 1 or len(block.iter_vars) != rank + 1:
        return None
    output_indices = [axis.var for axis in spatial]
    batch_indices = output_indices[:-2]
    m, n = output_indices[-2:]
    k = reduction[0].var
    if any(
        not _equal(it.dom.min, 0) or not _equal(it.dom.extent, size) for it, size in zip([*spatial, reduction[0]], (*out_shape, k_size))
    ):
        return None
    store, initial = block.body, block.init
    if (
        not isinstance(initial, tirx.BufferStore)
        or not _same(initial.buffer, store.buffer)
        or len(initial.indices) != len(store.indices)
        or not all(_equal(a, b) for a, b in zip(initial.indices, store.indices))
        or _number(initial.value) != 0
        or len(store.indices) != rank
        or not all(_equal(index, axis) for index, axis in zip(store.indices, output_indices))
        or not isinstance(store.value, tirx.Add)
    ):
        return None
    update = store.value
    if _accumulator_load(update.a, store.buffer, store.indices):
        product = update.b
    elif _accumulator_load(update.b, store.buffer, store.indices):
        product = update.a
    else:
        return None
    while isinstance(product, tirx.Cast) and str(product.dtype) == "float32":
        product = product.value
    if not isinstance(product, tirx.Mul) or str(product.dtype) != "float32" or str(store.buffer.dtype) != "float32":
        return None
    lhs, rhs = product.a, product.b
    a_indices = [*batch_indices, m, k]
    if not _input_load(lhs, a, a_indices):
        lhs, rhs = rhs, lhs
    if not _input_load(lhs, a, a_indices):
        return None
    if _input_load(rhs, b, [*batch_indices, k, n]) and b_shape[-2:] == (k_size, n_size):
        transpose_b = True
    elif _input_load(rhs, b, [*batch_indices, n, k]) and b_shape[-2:] == (n_size, k_size):
        transpose_b = False
    else:
        return None
    epilogue = None
    epilogue_vars = None
    if not _same(store.buffer, output):
        finals = [candidate for candidate in blocks if _same(candidate.body.buffer, output)]
        if len(finals) != 1:
            return None
        final = finals[0]
        if not _complete_output(final, out_shape):
            return None
        if batched:
            # The public BMM epilogue only narrows the matching FP32 element.
            cast = final.body.value
            if not isinstance(cast, tirx.Cast) or not _accumulator_load(cast.value, store.buffer, final.body.indices):
                return None
        else:
            em, en = final.body.indices
            if not isinstance(em, tirx.Var) or not isinstance(en, tirx.Var):
                return None
            allowed = (tirx.BufferLoad, tirx.Var, tirx.IntImm, tirx.FloatImm, tirx.Cast, tirx.Add, tirx.Max, tirx.Select, tirx.LE)
            if any(not isinstance(value, allowed) for value in _nodes(final.body.value, tvm.ir.PrimExpr)):
                return None
            rewriter = _Epilogue(store.buffer, buffers[2:-1], em, en, out_shape)
            try:
                epilogue = rewriter.visit_expr(final.body.value)
            except (ValueError, tvm.error.TVMError):
                return None
            epilogue_vars = (rewriter.value, em, en)
    elif len(buffers) != 3:
        return None

    # A single column wastes the rest of every Cube tile. Both NN and NT
    # right operands are compact vectors here. Keep the reduction in one VF.
    if (not batched and n_size == 1 and 128 <= k_size <= 16384 and epilogue is None
            and str(a.dtype) == str(output.dtype) == "float32"):
        return _schedule_matvec(func, config, a_shape, b_shape)

    if not supports_cube_tiles(m_size, n_size, k_size):
        raise UnsupportedScheduleError("Cube GEMM tail tiles require AscendInsertOOBPadding in this TileLang build")

    def tile_extent(size):
        return next((tile for tile in (64, 32) if size % tile == 0), 16)

    tile_m, tile_n, tile_k = map(tile_extent, (m_size, n_size, k_size))
    tiles_n = (n_size + tile_n - 1) // tile_n
    tiles_k = (k_size + tile_k - 1) // tile_k
    tiles_per_batch = ((m_size + tile_m - 1) // tile_m) * tiles_n
    tiles = math.prod(batch_shape) * tiles_per_batch
    cores, threads = _settings(config, tiles)
    dtype, out_dtype = str(a.dtype), str(output.dtype)
    mixed = epilogue is not None or out_dtype != "float32"
    # PTO requires a scalar predicate for the ReLU epilogue's Select.
    epilogue_width = tirx.IntImm("int32", 1) if epilogue is not None and _nodes(epilogue, tirx.Select) else None

    def matrix_tile(buffer, batch, row, col, height, width):
        if batched:
            return buffer[batch, row : row + height, col : col + width]
        return buffer[row : row + height, col : col + width]

    def apply_epilogue(value, row, col):
        from .elementwise import legalize_scalar_arithmetic

        if epilogue is None:
            return tirx.Cast(out_dtype, value)
        scalar, em, en = epilogue_vars
        expression = tirx.stmt_functor.substitute(epilogue, {scalar: value, em: tirx.Cast(em.dtype, row), en: tirx.Cast(en.dtype, col)})
        return legalize_scalar_arithmetic(expression)

    @T.prim_func
    def graph_gemm(A: T.Tensor(a_shape, dtype), B: T.Tensor(b_shape, dtype), C: T.Tensor(out_shape, out_dtype)):
        with T.MixedKernel(cores, sids=1) as (bx, sid):
            a_l1 = T.alloc_l1((tile_m, tile_k), dtype)
            b_l1 = T.alloc_l1((tile_n, tile_k), dtype)
            accumulator = T.alloc_l0c((tile_m, tile_n), "float32")
            if mixed:
                accumulator_ub = T.alloc_shared((tile_m, tile_n), "float32")
            for tile in T.serial(T.ceildiv(tiles, cores)):
                tile_id = tile * cores + bx
                if tile_id < tiles:
                    batch = tile_id // tiles_per_batch
                    m_start = (tile_id % tiles_per_batch if batched else tile_id) // tiles_n * tile_m
                    n_start = tile_id % tiles_n * tile_n
                    for kt in T.Pipelined(tiles_k, num_stages=2):
                        T.copy(matrix_tile(A, batch, m_start, kt * tile_k, tile_m, tile_k), a_l1)
                        if transpose_b:
                            T.copy(matrix_tile(B, batch, kt * tile_k, n_start, tile_k, tile_n), b_l1, transpose=True)
                        else:
                            T.copy(matrix_tile(B, batch, n_start, kt * tile_k, tile_n, tile_k), b_l1)
                        T.gemm(a_l1, b_l1, accumulator, transpose_B=True, clear_accum=kt == 0)
                    if mixed:
                        T.copy(accumulator, accumulator_ub, sub_blockid=0)
                        with T.SimtVF(threads=threads):
                            for i, j in T.Parallel(tile_m, tile_n, coalesced_width=epilogue_width):
                                if m_start + i < m_size and n_start + j < n_size:
                                    if batched:
                                        C[batch, m_start + i, n_start + j] = T.Cast(out_dtype, accumulator_ub[i, j])
                                    else:
                                        C[m_start + i, n_start + j] = apply_epilogue(accumulator_ub[i, j], m_start + i, n_start + j)
                    else:
                        T.copy(accumulator, matrix_tile(C, batch, m_start, n_start, tile_m, tile_n))

    if len(buffers) > 3:
        # Epilogue bias loads refer to the original buffer handles captured in
        # apply_epilogue. Keep their original ABI positions between A/B and C.
        params = [*graph_gemm.params[:2], *normalized.params[2:-1], graph_gemm.params[-1]]
        buffer_map = dict(graph_gemm.buffer_map)
        buffer_map.update({param: normalized.buffer_map[param] for param in normalized.params[2:-1]})
        graph_gemm = tirx.PrimFunc(params, graph_gemm.body, graph_gemm.ret_type, buffer_map, graph_gemm.attrs)
    rule = "batched_gemm" if batched else "gemm_epilogue" if epilogue is not None else "gemm"
    return _finish(graph_gemm, func, rule)
