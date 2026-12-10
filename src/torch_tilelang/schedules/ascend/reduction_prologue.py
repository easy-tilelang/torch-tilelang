"""Ascend SIMT schedules for sums whose update term re-reads broadcast operands.

Rather than recognizing a handful of graph shapes, this rule proves the block
structure of one zero-seeded sum and then re-emits the graph's own update term
at the flattened launch coordinates. Any proven operand order, dtype mix, rank
and reduction axis is therefore supported without new pattern code, and the
term's arithmetic tree is copied verbatim so the fused kernel rounds like the
decomposed baseline.
"""

import math

from tilelang import tvm
from tilelang.ascend import language as T
from tvm import tirx

from .elementwise import legalize_scalar_arithmetic
from .operators import _accumulator_load, _coordinates, _finish, _indices_equal, _nodes, _prepare, _settings, _shape

_TERM_DTYPES = ("float32", "float16", "bfloat16")


def _term(block, output, analyzer):
    """Prove one complete zero-seeded sum and return its update term."""
    store, initial = block.body, block.init
    if not isinstance(store, tirx.BufferStore) or not store.buffer.same_as(output):
        return None
    if not isinstance(initial, tirx.BufferStore) or not initial.buffer.same_as(output):
        return None
    if not tvm.ir.structural_equal(initial.value, tirx.const(0, str(output.dtype))):
        return None
    if not _indices_equal(initial.indices, store.indices, analyzer):
        return None
    if not isinstance(store.value, tirx.Add):
        return None
    if _accumulator_load(store.value.a, store.buffer, store.indices):
        return store.value.b
    if _accumulator_load(store.value.b, store.buffer, store.indices):
        return store.value.a
    return None


def _rebind(kernel, func):
    """Keep the caller ABI and bind the rebuilt body to the original buffers."""
    inputs = list(func.params[:-1])
    buffer_map = {param: func.buffer_map[param] for param in inputs}
    for param, buffer in kernel.buffer_map.items():
        buffer_map[param] = buffer
    return tirx.PrimFunc([*inputs, *kernel.params], kernel.body, kernel.ret_type, buffer_map, kernel.attrs)


def _stored(value, dtype):
    return value if str(value.dtype) == dtype else tirx.Cast(dtype, value)


def try_schedule_reduction_prologue(func, config=None):
    """Fuse one zero-seeded sum whose update term is a broadcast expression."""
    if len(func.params) < 2 or any(param not in func.buffer_map for param in func.params):
        return None
    if any(stmt.predicate is not None for stmt in _nodes(func.body, (tirx.BufferLoad, tirx.BufferStore))):
        return None
    prepared = _prepare(func)
    if prepared is None:
        return None
    normalized, blocks, reduction = prepared
    if len(blocks) != 1:
        return None
    buffers = [normalized.buffer_map[param] for param in normalized.params]
    output = buffers[-1]
    shape = _shape(output)
    if shape is None:
        return None
    analyzer = tvm.arith.Analyzer()
    term = _term(reduction, output, analyzer)
    if term is None:
        return None
    spatial = [block_axis for block_axis in reduction.iter_vars if block_axis.iter_type == tirx.IterVar.DataPar]
    reductions = [block_axis for block_axis in reduction.iter_vars if block_axis.iter_type == tirx.IterVar.CommReduce]
    if len(reductions) != 1 or len(spatial) not in (len(shape), len(shape) - 1):
        return None
    if any(not analyzer.can_prove_equal(block_axis.dom.min, 0) for block_axis in spatial):
        return None
    if len(reduction.body.indices) != len(shape):
        return None
    # Bind every block variable to the output coordinate it really covers. A
    # keep-dimensional reduction may either iterate the singleton axis or store
    # a literal zero; both forms are accepted, and a proven value of zero is
    # used for a singleton iteration variable that never reaches the store.
    coverage = []
    covered = []
    for axis, index in enumerate(reduction.body.indices):
        if isinstance(index, tirx.Var):
            matched = next(
                (block_axis for block_axis in spatial
                 if index.same_as(block_axis.var) and not any(index.same_as(seen) for seen in covered)),
                None,
            )
            if matched is None:
                return None
            covered.append(index)
            coverage.append((index, axis))
        elif not analyzer.can_prove_equal(index, 0) or shape[axis] != 1:
            # A literal store index is only the singleton axis value.
            return None
    for block_axis in spatial:
        if any(block_axis.var.same_as(seen) for seen in covered):
            continue
        if not analyzer.can_prove_equal(block_axis.dom.extent, 1):
            return None
        coverage.append((block_axis.var, None))
    for variable, axis in coverage:
        block_axis = next(candidate for candidate in spatial if candidate.var.same_as(variable))
        if axis is not None and not analyzer.can_prove_equal(block_axis.dom.extent, shape[axis]):
            return None
    extent = reductions[0].dom.extent
    if not isinstance(extent, tirx.IntImm) or int(extent) <= 0:
        return None
    if not analyzer.can_prove_equal(reductions[0].dom.min, 0):
        return None
    extent = int(extent)
    loop_vars = [block_axis.var for block_axis in reduction.iter_vars]
    # Re-emitting a term is only sound when the block variables are its whole
    # free-variable set; a foreign symbol would become unbound in the new kernel.
    if any(not any(variable.same_as(loop_var) for loop_var in loop_vars) for variable in _nodes(term, tirx.Var)):
        return None
    # The output buffer is written by this block, so a read of it would alias.
    if any(not any(candidate.same_as(buffer) for buffer in buffers[:-1]) for candidate in _nodes(term, tirx.BufferLoad)):
        return None
    if str(term.dtype) not in _TERM_DTYPES:
        return None
    term = legalize_scalar_arithmetic(term)

    rows = math.prod(shape)
    cores, threads = _settings(config, rows)
    threads = min(threads, 1 << (extent - 1).bit_length())
    tiles = (rows + cores - 1) // cores
    row_dtype = "uint32" if tiles * cores >= 2**31 else "int32"
    chunk = min(extent, 16384)
    chunks = (extent + chunk - 1) // chunk
    column_dtype = "uint32" if chunks * chunk >= 2**31 else "int32"
    out_dtype = str(output.dtype)

    def contribution(row, column):
        fused = {reductions[0].var: column}
        values = _coordinates(shape, row)
        for variable, axis in coverage:
            fused[variable] = tirx.IntImm("int32", 0) if axis is None else values[axis]
        value = tirx.stmt_functor.substitute(term, fused)
        return value if str(value.dtype) == "float32" else tirx.Cast("float32", value)

    if extent == 1:
        # A singleton sum must not be re-seeded with +0: copying keeps the sign
        # of zero and any subnormal value exactly as the producer wrote it.
        @T.prim_func
        def singleton(Y: T.Tensor(shape, out_dtype)):
            with T.Kernel(cores) as bx:
                y = T.Tensor((rows,), out_dtype, Y.data)
                for tile in T.serial(tiles):
                    row = T.Cast(row_dtype, tile) * cores + bx
                    if row < rows:
                        with T.SimtVF(threads=threads):
                            for i in T.Parallel(1):
                                y[row] = _stored(contribution(row, i), out_dtype)

        return _finish(_rebind(singleton, normalized), func, "fused_row_prologue_sum")

    @T.prim_func
    def kernel(Y: T.Tensor(shape, out_dtype)):
        with T.Kernel(cores) as bx:
            y = T.Tensor((rows,), out_dtype, Y.data)
            for tile in T.serial(tiles):
                row = T.Cast(row_dtype, tile) * cores + bx
                if row < rows:
                    with T.SimtVF(threads=threads):
                        partial = T.alloc_reducer((1,), "float32", op="sum")
                        result = T.alloc_fragment((1,), "float32")
                        if chunks > 1:
                            for i in T.Parallel(1):
                                result[i] = T.float32(0)
                        for part in T.serial(chunks):
                            if chunks > 1:
                                T.reducer_init(partial, result[0])
                            else:
                                T.reducer_init(partial)
                            for lane in T.Parallel(chunk):
                                column = T.Cast(column_dtype, part) * chunk + lane
                                if column < extent:
                                    T.reducer_update(partial[0], contribution(row, T.Cast("int32", column)))
                            T.finalize_reducer(partial, result)
                        for i in T.Parallel(1):
                            y[row] = _stored(result[i], out_dtype)

    return _finish(_rebind(kernel, normalized), func, "fused_row_prologue_sum")
