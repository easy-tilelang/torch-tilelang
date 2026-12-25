"""Conservative scalar-TIR to Ascend SIMT scheduling.

The output coordinates are the ownership contract: every output element is
computed by exactly one core and one VF thread. Injective producers are inlined
before rebuilding the launch, so their values never become GM intermediates.
"""

from __future__ import annotations

import math

from tilelang import tvm
from tvm import s_tir, tirx

from ...config import MAX_SIMT_THREADS, GraphConfig, _ScheduleConfig, schedule_limits
from ...horizontal import core_ranges
from ...layout import KERNEL_ALIGNMENT_ATTR, TIR_TRANSPOSE_ATTR
from .producer import SimtTask

_FLOAT_DTYPES = frozenset({"float16", "bfloat16", "float32"})
_SCALAR_INTRINSICS = tuple(tvm.ir.Op.get(name) for name in ("tirx.exp", "tirx.sqrt", "tirx.rsqrt", "tirx.fabs"))


class ElementwiseScheduleError(ValueError):
    """A valid TIR function is outside the initial injective schedule family."""


def _contains(expr, predicate):
    found = False

    def visit(node):
        nonlocal found
        found = found or predicate(node)

    tirx.stmt_functor.post_order_visit(expr, visit)
    return found


def has_predicated_access(func):
    """Check before inlining can erase predicates on intermediate stores."""
    return _contains(func.body, lambda node: isinstance(node, (tirx.BufferLoad, tirx.BufferStore)) and node.predicate is not None)


def preserve_product_rounding(kernel, expression):
    """Round FP32 products before addition in both CCE and its SIMT optimizer."""
    def consumes_product(node):
        return isinstance(node, (tirx.Add, tirx.Sub)) and str(node.dtype) == "float32" and (
            isinstance(node.a, tirx.Mul) or isinstance(node.b, tirx.Mul)
        )

    if _contains(expression, consumes_product):
        return kernel.with_attr("tilelang_compile_flags", ["-ffp-contract=off", "-mllvm", "-cce-simt-fpmath-combine=false"])
    return kernel


def _subtract(lhs, rhs):
    # TVM cancels (x + y) - y, y - (x + y), and x - x even for floats.
    # Bind the producer before subtraction to retain rounding and NaN/Inf.
    # Select can also expose a cancellation when distributed over subtraction.
    if str(lhs.dtype) in _FLOAT_DTYPES:
        value = tirx.Var("sub_operand", lhs.dtype)
        if isinstance(rhs, (tirx.Add, tirx.Select)):
            return tirx.Let(value, rhs, tirx.Sub(lhs, value))
        if isinstance(lhs, (tirx.Add, tirx.Select)) or tirx.analysis.expr_deep_equal(lhs, rhs):
            return tirx.Let(value, lhs, tirx.Sub(value, rhs))
    return tirx.Sub(lhs, rhs)


@tirx.functor.mutator
class _LegalizeScalarArithmetic(tirx.PyStmtExprMutator):
    """Keep low-precision operation boundaries and Torch NaN propagation.

    CCE's C++ bfloat16 arithmetic promotes operands, while its max overloads
    cannot select between that promoted result and a bfloat16 argument. Explicit
    fp32 arithmetic followed by a narrowing cast both resolves the overload and
    preserves every fp16/bf16 rounding boundary after producer inlining.
    """

    def _arithmetic(self, op, constructor):
        lhs, rhs = self.visit_expr(op.a), self.visit_expr(op.b)
        if str(op.dtype) in ("float16", "bfloat16"):
            value = constructor(tirx.Cast("float32", lhs), tirx.Cast("float32", rhs))
            return tirx.Cast(op.dtype, value)
        return constructor(lhs, rhs)

    def visit_add_(self, op):
        return self._arithmetic(op, tirx.Add)

    def visit_sub_(self, op):
        return self._arithmetic(op, _subtract)

    def visit_mul_(self, op):
        return self._arithmetic(op, tirx.Mul)

    def visit_div_(self, op):
        return self._arithmetic(op, tirx.Div)

    def _minmax(self, op, maximum):
        lhs, rhs = self.visit_expr(op.a), self.visit_expr(op.b)
        floating = str(op.dtype) in _FLOAT_DTYPES
        if str(op.dtype) in ("float16", "bfloat16"):
            lhs, rhs = tirx.Cast("float32", lhs), tirx.Cast("float32", rhs)
        selected = tirx.Select(lhs < rhs if maximum else lhs > rhs, rhs, lhs)
        if floating:
            selected = tirx.Select(tirx.isnan(lhs), lhs, tirx.Select(tirx.isnan(rhs), rhs, selected))
        return tirx.Cast(op.dtype, selected) if str(op.dtype) in ("float16", "bfloat16") else selected

    def visit_max_(self, op):
        return self._minmax(op, True)

    def visit_min_(self, op):
        return self._minmax(op, False)

    def visit_call_(self, op):
        if any(op.op.same_as(intrinsic) for intrinsic in _SCALAR_INTRINSICS):
            argument = self.visit_expr(op.args[0])
            if str(op.dtype) in ("float16", "bfloat16"):
                return tirx.Cast(
                    op.dtype, tirx.Call("float32", op.op, [tirx.Cast("float32", argument)], annotations=op.annotations, span=op.span)
                )
            return tirx.Call(op.dtype, op.op, [argument], annotations=op.annotations, span=op.span)
        return tirx.Call(op.dtype, op.op, [self.visit_expr(argument) for argument in op.args], annotations=op.annotations, span=op.span)


def legalize_scalar_arithmetic(expr):
    """Preserve floating-point boundaries in a graph-generated VF expression."""
    return _LegalizeScalarArithmetic().visit_expr(expr)


def static_shape(buffer: tirx.Buffer) -> tuple[int, ...]:
    """Require positive, static, compact float buffers at the graph boundary."""
    if str(buffer.dtype) not in _FLOAT_DTYPES:
        raise ElementwiseScheduleError(f"Unsupported graph buffer dtype: {buffer.dtype}")
    if buffer.strides or buffer.axis_separators:
        raise ElementwiseScheduleError("Graph kernels require compact buffers")
    if not isinstance(buffer.elem_offset, tirx.IntImm) or int(buffer.elem_offset) != 0:
        raise ElementwiseScheduleError("Graph kernels require zero buffer offsets")
    shape = []
    for extent in buffer.shape:
        if not isinstance(extent, tirx.IntImm) or int(extent) <= 0:
            raise ElementwiseScheduleError("Graph kernels require positive static shapes")
        shape.append(int(extent))
    return tuple(shape)


def make_simt_kernel(
    func: tirx.PrimFunc,
    body: tirx.Stmt,
    *,
    core_var: tirx.Var,
    thread_var: tirx.Var,
    grid: int,
    threads: int,
    allocations=(),
) -> tirx.PrimFunc:
    """Wrap a scalar per-thread body in the native Ascend launch/VF regions.

    This intentionally uses the same opaque VF and local thread domain as
    ``T.SimtVF``. Kernel-wide CUDA thread bindings would erase that boundary.
    """
    vf = make_simt_vf(body, thread_var, threads, allocations, 0)
    return make_core_kernel(func, vf, core_var, grid)


def decode_index(linear, shape):
    """Recover row-major coordinates for a flat element index."""
    coords = []
    for extent in reversed(shape):
        coords.append(linear % extent)
        linear = linear // extent
    coords.reverse()
    return coords


def make_tiled_simt_kernel(func, config, size, emit, *, prefix):
    """Distribute scalar outputs across cores. emit(index) returns a statement and its local buffers."""
    tile_size, threads, num_cores = schedule_limits(config)
    num_tiles = (size + tile_size - 1) // tile_size
    grid = min(num_cores, num_tiles)
    tiles_per_core = (num_tiles + grid - 1) // grid
    lane_steps = (tile_size + threads - 1) // threads

    core = tirx.Var(f"{prefix}_core", "int32")
    thread = tirx.Var(f"{prefix}_thread", "int32")
    tile_loop = tirx.Var(f"{prefix}_tile", "int32")
    lane_loop = tirx.Var(f"{prefix}_lane", "int32")
    tile = tile_loop * grid + core
    lane = lane_loop * threads + thread
    linear = tirx.Cast("int64", tile) * tile_size + tirx.Cast("int64", lane)
    statement, allocations = emit(linear)
    guarded = tirx.IfThenElse(tirx.And(lane < tile_size, linear < size), statement, None)
    body = tirx.For(lane_loop, 0, lane_steps, tirx.ForKind.SERIAL, guarded)
    body = tirx.For(tile_loop, 0, tiles_per_core, tirx.ForKind.SERIAL, body)
    return make_simt_kernel(func, body, core_var=core, thread_var=thread, grid=grid, threads=threads, allocations=allocations)


def make_grouped_simt_kernel(func, config, sizes, emit, *, allocate=core_ranges, unroll=None, variable_work=()):
    """Assign independent work to core ranges, with one VF per input group."""
    _, threads, cores = schedule_limits(config)
    core = tirx.Var("core", "int32")
    tiles = [(size + threads - 1) // threads for size in sizes]
    ranges = allocate(tiles, cores)
    branches = []
    for i, (size, span) in enumerate(zip(sizes, ranges, strict=True)):
        thread = tirx.Var(f"thread_{i}", "int32")
        step = tirx.Var(f"step_{i}", "int32")
        steps = (tiles[i] + len(span) - 1) // len(span)
        variable_rounds = i in variable_work and steps > 1
        vf_threads = threads
        if variable_rounds and not hasattr(config, "threads"):
            # Execute independent, data-dependent loops concurrently before
            # adding serial rounds. Explicit thread counts remain binding.
            vf_threads = min(steps * threads, MAX_SIMT_THREADS)
            capacity = len(span) * vf_threads
            steps = (size + capacity - 1) // capacity
        factor = math.gcd(steps, unroll[i]) if unroll else 1
        index = step
        if factor > 1:
            inner = tirx.Var(f"inner_{i}", "int32")
            index = step * factor + inner
        if variable_rounds:
            # A grid stride can place every periodically long row on one core.
            tile = tirx.Cast("int64", core - span.start) * steps + index
        else:
            tile = tirx.Cast("int64", index) * len(span) + (core - span.start)
        linear = tile * vf_threads + thread
        store, allocations = emit(i, linear)
        body = tirx.IfThenElse(linear < size, store, None)
        if factor > 1:
            body = tirx.For(inner, 0, factor, tirx.ForKind.UNROLLED, body)
        loop = tirx.For(step, 0, steps // factor, tirx.ForKind.SERIAL, body)
        # Dispatch outside SIMT so each VF captures only its own buffers.
        vf = make_simt_vf(loop, thread, vf_threads, allocations, i)
        branches.append(tirx.IfThenElse(tirx.And(core >= span.start, core < span.stop), vf, None))
    return make_core_kernel(func, tirx.SeqStmt(branches), core, max(span.stop for span in ranges))


def make_simt_vf(body, thread_var, threads, allocations, index):
    """Build a VF with its own captures, thread axes and local buffers."""
    vf_body = tirx.AttrStmt(tirx.StringImm("simtvf"), "tl.simtvf_scope", 1, body)
    for dimension, var, extent in reversed(
        [
            ("x", thread_var, threads),
            ("y", tirx.Var("thread_y", "int32"), 1),
            ("z", tirx.Var("thread_z", "int32"), 1),
        ]
    ):
        axis = tirx.IterVar(tvm.ir.Range(0, extent), var, tirx.IterVar.ThreadIndex, f"threadIdx.{dimension}")
        vf_body = tirx.AttrStmt(axis, "thread_extent", extent, vf_body)
    return tirx.SBlock([], [], [], "SIMT_VF", vf_body, alloc_buffers=list(allocations), annotations={"tl.vf_source_index": index})


def make_core_kernel(func, body, core_var, grid):
    """Launch one or more independently scoped VFs on a shared core grid."""
    root = tirx.SBlock([], [], [], "tilelang_root", body)
    core_axis = tirx.IterVar(tvm.ir.Range(0, grid), core_var, tirx.IterVar.ThreadIndex, "blockIdx.x")
    scheduled = func.with_body(tirx.AttrStmt(core_axis, "thread_extent", grid, root))
    return scheduled.with_attr("tirx.is_scheduled", True).with_attr("tirx.is_tilelang_kernel", True)


def _blocks(func: tirx.PrimFunc) -> list[tirx.SBlock]:
    blocks = []

    def collect(node):
        if isinstance(node, tirx.SBlock) and node.iter_vars:
            blocks.append(node)

    tirx.stmt_functor.post_order_visit(func.body, collect)
    return blocks


def _validate_unscheduled_structure(func: tirx.PrimFunc, output: tirx.Buffer) -> None:
    """Reject effects, predicates and partial loop domains before rebuilding IR.

    A scalar expression alone cannot establish that the source wrote the whole
    output. Check each realization against its enclosing loop domains rather
    than dropping the original control flow and silently filling missing data.
    """
    if has_predicated_access(func):
        raise ElementwiseScheduleError("Predicated buffer accesses require a different schedule")
    parameters = set(func.buffer_map.values())
    domains = {}
    output_writers = 0

    def visit(stmt):
        nonlocal output_writers
        if isinstance(stmt, tirx.For):
            if stmt.kind != tirx.ForKind.SERIAL or (
                stmt.step is not None and (not isinstance(stmt.step, tirx.IntImm) or int(stmt.step) != 1)
            ):
                raise ElementwiseScheduleError("Expected unscheduled unit-step spatial loops")
            domains[stmt.loop_var] = (stmt.min, stmt.extent)
            visit(stmt.body)
            del domains[stmt.loop_var]
        elif isinstance(stmt, tirx.SeqStmt):
            for child in stmt.seq:
                visit(child)
        elif isinstance(stmt, tirx.SBlockRealize):
            if not isinstance(stmt.predicate, tirx.IntImm) or not int(stmt.predicate):
                raise ElementwiseScheduleError("Predicated TIR blocks require a different schedule")
            analyzer = tvm.arith.Analyzer()
            for axis, value in zip(stmt.block.iter_vars, stmt.iter_values):
                if (
                    isinstance(value, tirx.IntImm)
                    and analyzer.can_prove_equal(axis.dom.extent, 1)
                    and analyzer.can_prove_equal(value, axis.dom.min)
                ):
                    continue
                if not isinstance(value, tirx.Var) or value not in domains:
                    raise ElementwiseScheduleError("Spatial block bindings must cover complete loop domains")
                minimum, extent = domains[value]
                if not analyzer.can_prove_equal(minimum, axis.dom.min) or not analyzer.can_prove_equal(extent, axis.dom.extent):
                    raise ElementwiseScheduleError("A block realization covers only part of its spatial domain")
            visit(stmt.block)
        elif isinstance(stmt, tirx.SBlock):
            if stmt.init is not None:
                raise ElementwiseScheduleError("Reduction blocks require the reduction schedule")
            if stmt.iter_vars:
                if not isinstance(stmt.body, tirx.BufferStore):
                    raise ElementwiseScheduleError("Expected a pure scalar store in every injective block")
                buffer = stmt.body.buffer
                if buffer in parameters and not buffer.same_as(output):
                    raise ElementwiseScheduleError("Input mutation is not supported by graph schedules")
                output_writers += int(buffer.same_as(output))
            elif stmt.name_hint != "root":
                raise ElementwiseScheduleError("Expected an unscheduled root and spatial blocks")
            visit(stmt.body)
        elif not isinstance(stmt, tirx.BufferStore):
            raise ElementwiseScheduleError(f"Unsupported injective statement: {type(stmt).__name__}")

    visit(func.body)
    if output_writers != 1:
        raise ElementwiseScheduleError("Expected exactly one complete output writer")


def _prepare_elementwise(func: tirx.PrimFunc, output: tirx.Buffer) -> tirx.PrimFunc:
    """Inline the logical computation, then express accesses in physical axes."""
    blocks = _blocks(func)
    if not blocks:
        raise ElementwiseScheduleError("Expected unscheduled scalar TIR blocks")
    for block in blocks:
        if block.init is not None or any(axis.iter_type != tirx.IterVar.DataPar for axis in block.iter_vars):
            raise ElementwiseScheduleError("Reduction blocks require the reduction schedule")
        if not isinstance(block.body, tirx.BufferStore):
            raise ElementwiseScheduleError("Expected a pure scalar store in every injective block")
    schedule = s_tir.Schedule(func)
    for block in blocks:
        if block.body.buffer.same_as(output):
            output_block = block.name_hint
        else:
            try:
                schedule.compute_inline(schedule.get_sblock(block.name_hint))
            except tvm.error.TVMError as error:
                raise ElementwiseScheduleError(f"Cannot inline injective producer {block.name_hint}") from error
    if func.attrs is not None and TIR_TRANSPOSE_ATTR in func.attrs:
        # The runner passes a zero-copy (N, M) compact alias of a logical
        # (M, N) transposed tensor. TransformLayout rewrites every access
        # (i, j) -> (j, i) and the ABI shape together. The existing lane
        # proof consequently sees the actual contiguous direction.
        writer = schedule.get_sblock(output_block)
        for index in sorted(set(map(int, func.attrs[TIR_TRANSPOSE_ATTR]))):
            if not 0 <= index < len(func.params):
                raise ElementwiseScheduleError("Transposed buffer index is outside the kernel ABI")
            current = schedule.mod["main"]
            buffer = current.buffer_map[current.params[index]]
            if len(buffer.shape) != 2:
                raise ElementwiseScheduleError("Only rank-two buffers can use the transpose layout")
            try:
                schedule.transform_layout(writer, buffer, lambda i, j: (j, i))
            except (AssertionError, ValueError, tvm.error.TVMError) as error:
                raise ElementwiseScheduleError(f"Cannot transpose the layout of {buffer.name}") from error
    return schedule.mod["main"]


def _scalar_output(func: tirx.PrimFunc, output: tirx.Buffer):
    blocks = _blocks(func)
    if len(blocks) != 1:
        raise ElementwiseScheduleError("The injective schedule requires one output block")
    block = blocks[0]
    store = block.body
    if not isinstance(store, tirx.BufferStore) or not store.buffer.same_as(output):
        raise ElementwiseScheduleError("The last buffer parameter must be the unique output")
    shape = static_shape(output)
    if len(store.indices) != len(shape):
        raise ElementwiseScheduleError("Output index rank mismatch")
    coordinates = [tirx.Var(f"coord_{axis}", "int64") for axis in range(len(shape))]
    substitutions = {}
    block_vars = {axis.var for axis in block.iter_vars}
    for index, coordinate, extent in zip(store.indices, coordinates, shape):
        if isinstance(index, tirx.Var) and index in block_vars and index not in substitutions:
            axis = next(axis for axis in block.iter_vars if axis.var.same_as(index))
            if (
                not isinstance(axis.dom.min, tirx.IntImm)
                or int(axis.dom.min) != 0
                or not tvm.arith.Analyzer().can_prove_equal(axis.dom.extent, extent)
            ):
                raise ElementwiseScheduleError("Output axes must cover the complete output shape")
            substitutions[index] = tirx.Cast(index.dtype, coordinate)
        elif not (isinstance(index, tirx.IntImm) and int(index) == 0 and extent == 1):
            raise ElementwiseScheduleError("Output stores must use independent spatial coordinates")
    for axis in block.iter_vars:
        if axis.var not in substitutions:
            if not isinstance(axis.dom.extent, tirx.IntImm) or int(axis.dom.extent) != 1:
                raise ElementwiseScheduleError("An output block axis is not owned by an output coordinate")
            substitutions[axis.var] = axis.dom.min
    expression = tirx.stmt_functor.substitute(store.value, substitutions)
    return coordinates, expression


def _validate_scalar(expression, coordinates, shape, inputs):
    analyzer = tvm.arith.Analyzer()
    for coordinate, extent in zip(coordinates, shape):
        analyzer.bind(coordinate, tvm.ir.Range(0, extent))
    input_buffers = set(inputs)
    allowed_vars = set(coordinates)
    errors = []
    # Only arithmetic and an exact pure-intrinsic whitelist are accepted.
    # Calls may carry effects; data-dependent indices must not bypass the proof.
    allowed = (
        tirx.IntImm,
        tirx.FloatImm,
        tirx.Var,
        tirx.BufferLoad,
        tirx.Call,
        tirx.Add,
        tirx.Sub,
        tirx.Mul,
        tirx.Div,
        tirx.FloorDiv,
        tirx.FloorMod,
        tirx.Min,
        tirx.Max,
        tirx.Cast,
        tirx.Select,
        tirx.LT,
        tirx.LE,
        tirx.GT,
        tirx.GE,
        tirx.EQ,
        tirx.NE,
        tirx.And,
        tirx.Or,
        tirx.Not,
    )

    def check(node):
        # TVM's native visitor turns unknown Python exception subclasses into
        # RuntimeError. Report outside the callback so callers can distinguish
        # an unsupported schedule from a compiler failure.
        if errors:
            return
        if isinstance(node, tirx.PrimExpr) and not isinstance(node, allowed):
            errors.append(f"Unsupported injective expression: {type(node).__name__}")
            return
        if isinstance(node, tirx.PrimExpr) and str(node.dtype).startswith(("float", "bfloat")) and str(node.dtype) not in _FLOAT_DTYPES:
            errors.append(f"Unsupported scalar dtype: {node.dtype}")
            return
        if isinstance(node, tirx.Cast) and str(node.dtype).startswith(("int", "uint")) and str(node.value.dtype) in _FLOAT_DTYPES:
            errors.append("Float-to-integer casts are outside the graph schedule capability")
            return
        if isinstance(node, tirx.FloorDiv | tirx.FloorMod) and str(node.dtype) in _FLOAT_DTYPES:
            errors.append("Floating floor division and modulo are outside the graph schedule capability")
            return
        if isinstance(node, tirx.Call) and (
            not isinstance(node.op, tvm.ir.Op)
            or not any(node.op.same_as(intrinsic) for intrinsic in _SCALAR_INTRINSICS)
            or str(node.dtype) not in _FLOAT_DTYPES
            or len(node.args) != 1
            or str(node.args[0].dtype) not in _FLOAT_DTYPES
        ):
            errors.append("Only unary floating exp/sqrt/rsqrt/fabs intrinsics are supported")
            return
        if isinstance(node, tirx.Var) and node not in allowed_vars:
            # Buffer data Vars are visited through Buffer metadata, not through
            # scalar expression children; any other Var is an unbound axis.
            errors.append(f"Unbound scalar variable: {node}")
            return
        if isinstance(node, tirx.BufferLoad):
            if node.buffer not in input_buffers:
                errors.append("An intermediate or output load remains after inlining")
                return
            if len(node.indices) != len(node.buffer.shape):
                errors.append("Buffer index rank mismatch")
                return
            for index, extent in zip(node.indices, node.buffer.shape):
                index_loads = []
                tirx.stmt_functor.post_order_visit(
                    index, lambda value, loads=index_loads: loads.append(value) if isinstance(value, tirx.BufferLoad) else None
                )
                if index_loads or not analyzer.can_prove(index >= 0) or not analyzer.can_prove(index < extent):
                    errors.append("Cannot prove an input read is inside its static region")
                    return

    tirx.stmt_functor.post_order_visit(expression, check)
    if errors:
        raise ElementwiseScheduleError(errors[0])


def _vector_width(expression, coordinates, shape, tile_size, threads, config):
    """Prove aligned contiguous lanes or singleton broadcast before vectorizing.

    Chunks stay within the innermost output row. Every nonuniform input read
    must use the same right-aligned coordinates, with an equally aligned row
    length. More general affine maps use the scalar schedule.
    """
    requested = int(getattr(config, "vector_width", _ScheduleConfig.vector_width))
    if requested not in (0, 1, 4):
        raise ValueError("vector_width must be 0 (automatic), 1, or 4")
    if requested == 1 or not shape or shape[-1] % 4 or tile_size % (threads * 4):
        return 1
    analyzer = tvm.arith.Analyzer()
    contiguous = True

    def check(node):
        nonlocal contiguous
        if not isinstance(node, tirx.BufferLoad):
            return
        input_shape = tuple(int(extent) for extent in node.buffer.shape)
        if len(input_shape) > len(shape):
            contiguous = False
            return
        start = len(shape) - len(input_shape)
        for dimension, (extent, index) in enumerate(zip(input_shape, node.indices)):
            if extent == 1:
                contiguous = contiguous and analyzer.can_prove_equal(index, 0)
            else:
                output_axis = start + dimension
                coordinate = tirx.Cast(index.dtype, coordinates[output_axis])
                contiguous = contiguous and extent == shape[output_axis] and analyzer.can_prove_equal(index, coordinate)
        if input_shape and input_shape[-1] != 1 and input_shape[-1] % 4:
            contiguous = False

    tirx.stmt_functor.post_order_visit(expression, check)
    return 4 if contiguous else 1


def _arithmetic_ops(expression):
    """Identify long floating-point computations after producer inlining."""
    operations = 0

    def count(node):
        nonlocal operations
        if isinstance(node, (tirx.Add, tirx.Sub, tirx.Mul, tirx.Div, tirx.Call)) and str(node.dtype) in _FLOAT_DTYPES:
            operations += 1

    tirx.stmt_functor.post_order_visit(expression, count)
    return operations


def _launch_options(expression, size, config):
    """Return the default launch and at most one competing resource allocation."""
    tile, threads, cores = schedule_limits(config)
    if any(hasattr(config, key) for key in ("tile_size", "threads", "num_cores", "vector_width")):
        return (tile, threads, cores), None

    cores = getattr(config, "vector_cores", cores)
    full_threads = tile // 4
    if size > tile:
        threads = full_threads
    default = tile, threads, cores
    if size <= cores * tile:
        # A full vector tile serializes four values per thread. Smaller tiles
        # can spread that work across idle cores even beyond the first wave.
        ops = _arithmetic_ops(expression)
        if ops >= 8:
            scalar_threads = 64
            while scalar_threads < full_threads and scalar_threads * cores < size:
                scalar_threads *= 2
            scalar = scalar_threads, scalar_threads, cores
            waves = (size + cores * full_threads - 1) // (cores * full_threads)
            if waves == 1:
                return scalar, None
            # Prefer vector transfers for shorter expressions as more waves
            # are needed. Measure both when neither cost dominates.
            return (scalar, default) if ops >= 8 * waves else (default, scalar)
    elif size % tile == 0:
        tiles = size // tile
        trips = (tiles + cores - 1) // cores
        if tiles % trips == 0:
            # Exact coverage removes the tail without adding a serial trip.
            return (tile, threads, tiles // trips), None
        if tiles % (trips + 1) == 0:
            # Never trade away a wave of parallelism on divisibility alone.
            return default, (tile, threads, tiles // (trips + 1))
    return default, None


@tirx.functor.mutator
class _ReplaceInputLoads(tirx.PyStmtExprMutator):
    def __init__(self, buffers, index):
        super().__init__()
        self.buffers = buffers
        self.index = index

    def visit_buffer_load_(self, op):
        return tirx.BufferLoad(self.buffers[op.buffer], [self.index])


def _vector_memory_stages(value, output, decoded, vector_lane, width):
    """Vectorize GM transfers separately from scalar floating-point semantics.

    NaN tests and other scalar intrinsics need not be vectorizable to benefit
    from adjacent GM transfers. Local arrays belong to each SIMT thread; they
    hold only one chunk and are allocated inside the VF helper.
    """
    loads = {}

    def collect(node):
        if isinstance(node, tirx.BufferLoad):
            loads.setdefault(node.buffer, node)

    tirx.stmt_functor.post_order_visit(value, collect)
    locals_ = {buffer: tirx.decl_buffer((width,), buffer.dtype, name=f"{buffer.name}_chunk", scope="local") for buffer in loads}
    result = tirx.decl_buffer((width,), output.dtype, name="output_chunk", scope="local")
    stages = []

    def loop(kind, body):
        index = tirx.Var("chunk_lane", "int32")
        return tirx.For(index, 0, width, kind, tirx.stmt_functor.substitute(body, {vector_lane: index}))

    for buffer, load in loads.items():
        store = tirx.BufferStore(locals_[buffer], load, [vector_lane])
        stages.append(loop(tirx.ForKind.VECTORIZED, store))
    scalar = _ReplaceInputLoads(locals_, vector_lane).visit_expr(value)
    stages.append(loop(tirx.ForKind.SERIAL, tirx.BufferStore(result, scalar, [vector_lane])))
    store = tirx.BufferStore(output, tirx.BufferLoad(result, [vector_lane]), decoded)
    stages.append(loop(tirx.ForKind.VECTORIZED, store))
    return tirx.SeqStmt(stages), [*locals_.values(), result]


def _elementwise_computation(func):
    """Prove complete output coverage and inline into one scalar expression."""
    if len(func.params) < 2 or any(param not in func.buffer_map for param in func.params):
        raise ElementwiseScheduleError("Expected tensor inputs and one tensor output")
    buffers = [func.buffer_map[param] for param in func.params]
    for buffer in buffers:
        static_shape(buffer)
    output = buffers[-1]
    _validate_unscheduled_structure(func, output)
    inlined = _prepare_elementwise(func, output)
    output = inlined.buffer_map[inlined.params[-1]]
    shape = static_shape(output)
    inputs = [inlined.buffer_map[param] for param in inlined.params[:-1]]
    coordinates, expression = _scalar_output(inlined, output)
    _validate_scalar(expression, coordinates, shape, inputs)
    inlined = preserve_product_rounding(inlined, expression)
    return inlined, output, shape, coordinates, legalize_scalar_arithmetic(expression)


def _elementwise_store(output, shape, coordinates, expression, linear, vector_width):
    decoded = decode_index(linear, shape)
    if vector_width > 1:
        vector_lane = tirx.Var("vector_lane", "int32")
        # Chunks are aligned and fit in the final axis. Decode their shared
        # outer coordinates once so broadcast loads have scalar GM addresses.
        decoded[-1] = decoded[-1] + vector_lane
    value = tirx.stmt_functor.substitute(expression, dict(zip(coordinates, decoded)))
    if vector_width > 1:
        return _vector_memory_stages(value, output, decoded, vector_lane, vector_width)
    return tirx.BufferStore(output, value, decoded), ()


def elementwise_task(func, config, max_width):
    """Reuse the scalar expression and lane proof without the standalone grid."""
    inlined, output, shape, coordinates, expression = _elementwise_computation(func)
    tile, threads, _ = schedule_limits(config)
    width = min(max_width, _vector_width(expression, coordinates, shape, tile, threads, config))
    flags = tuple(map(str, inlined.attrs.get("tilelang_compile_flags", ()))) if inlined.attrs is not None else ()

    def emit(linear):
        return _elementwise_store(output, shape, coordinates, expression, linear * width, width)

    return SimtTask(math.prod(shape) // width, width, emit, flags)


def schedule_elementwise(func: tirx.PrimFunc, config=None, *, alternatives=None) -> tirx.PrimFunc:
    """Schedule one pure injective function, including inlined producer chains."""
    inlined, output, shape, coordinates, expression = _elementwise_computation(func)
    size = math.prod(shape)
    (tile_size, threads, num_cores), other = _launch_options(expression, size, config)
    if other is not None and alternatives is not None:
        tile, group, cores = other
        target = (config or GraphConfig()).target
        alternatives.append(_ScheduleConfig(target=target, tile_size=tile, threads=group, num_cores=cores))
    vector_width = _vector_width(expression, coordinates, shape, tile_size, threads, config)
    if func.attrs is not None and KERNEL_ALIGNMENT_ATTR in func.attrs:
        vector_width = min(vector_width, int(func.attrs[KERNEL_ALIGNMENT_ATTR]))
    num_tiles = (size + tile_size - 1) // tile_size
    grid = min(num_cores, num_tiles)
    tiles_per_core = (num_tiles + grid - 1) // grid
    lanes_per_step = threads * vector_width
    lane_steps = (tile_size + lanes_per_step - 1) // lanes_per_step
    index_limit = (1 << 31) - 1
    if num_tiles + grid > index_limit or tile_size + threads * vector_width > index_limit:
        raise ElementwiseScheduleError("Graph tile and lane ownership exceeds the supported int32 indexing range")
    core = tirx.Var("core", "int32")
    thread = tirx.Var("thread", "int32")
    tile_loop = tirx.Var("tile_loop", "int32")
    lane_loop = tirx.Var("lane_loop", "int32")
    lane = (lane_loop * threads + thread) * vector_width
    # FlattenBuffer also combines the inactive tiles and lanes before applying
    # the bounds guard. Its padded domain can exceed int32 even if size fits.
    padded_size = (tiles_per_core * grid - 1) * tile_size + lane_steps * lanes_per_step
    tile_index = tirx.Cast("uint32", tile_loop) if padded_size > index_limit else tile_loop
    tile = tile_index * grid + core
    linear = tirx.Cast("int64", tile) * tile_size + tirx.Cast("int64", lane)
    store, allocations = _elementwise_store(output, shape, coordinates, expression, linear, vector_width)
    guarded = tirx.IfThenElse(tirx.And(lane < tile_size, linear < size), store, None)
    body = tirx.For(lane_loop, 0, lane_steps, tirx.ForKind.SERIAL, guarded)
    body = tirx.For(tile_loop, 0, tiles_per_core, tirx.ForKind.SERIAL, body)
    scheduled = make_simt_kernel(inlined, body, core_var=core, thread_var=thread, grid=grid, threads=threads, allocations=allocations)
    return scheduled.with_attr("tl.graph_vector_width", vector_width)
