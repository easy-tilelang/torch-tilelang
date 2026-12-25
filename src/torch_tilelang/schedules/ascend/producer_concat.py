"""Compose proven SIMT computations and lower their final stores into cat slices."""

from __future__ import annotations

from dataclasses import replace
import math

from tilelang import tvm
from tvm import s_tir, tirx
from tvm.ir.supply import NameSupply
from tvm_ffi.container import Array, Map

from ...horizontal import balanced_core_ranges
from ...layout import KERNEL_ALIGNMENT_ATTR, TIR_TRANSPOSE_ATTR
from .concat import ConcatLayout, concat_layout
from .elementwise import ElementwiseScheduleError, make_grouped_simt_kernel, static_shape
from .operators import _finish
from .producer import producer_tasks

MARKER = "tl.producer_concat"


def _buffers(func):
    return [func.buffer_map[p] for p in func.params]


def _unique_inputs(inputs, output, body):
    """Give each packed ABI slot its own name, including repeated reads."""
    # renew_defs gives each call fresh identities but preserves names. The
    # packed launcher keys shape checks by data name and PTO also uses aliases.
    names = NameSupply()
    names.reserve_name(output.name)
    names.reserve_name(output.data.name)
    renamed = {}
    for buf in inputs:
        name = names.fresh_name(buf.name)
        if name != buf.name or name != buf.data.name:
            renamed[buf] = tirx.decl_buffer(
                buf.shape, buf.dtype, name, scope=buf.scope(), elem_offset=buf.elem_offset,
                data_alignment=buf.data_alignment, offset_factor=buf.offset_factor,
            )
    if not renamed:
        return inputs, body

    # The matched producers and copies only read their input buffers. Keep
    # the block regions consistent with the loads, including indirect reads.
    def redirect(node):
        if isinstance(node, tirx.BufferLoad) and node.buffer in renamed:
            return tirx.BufferLoad(renamed[node.buffer], node.indices, node.predicate, node.span)
        if isinstance(node, tirx.SBlock) and any(r.buffer in renamed for r in node.reads):
            reads = [tirx.BufferRegion(renamed[r.buffer], r.region) if r.buffer in renamed else r for r in node.reads]
            return tirx.SBlock(
                node.iter_vars, reads, node.writes, node.name_hint, node.body, node.init,
                node.alloc_buffers, node.match_buffers, node.annotations,
            )
        return node

    body = tirx.stmt_functor.ir_transform(body, None, redirect, ["tirx.BufferLoad", "tirx.SBlock"])
    return [renamed.get(buf, buf) for buf in inputs], body


def _body(computations, temps, layout):
    # Keep the original reduction blocks visible to the precision analysis.
    # The reference copies also make the port-to-slice mapping verifiable.
    stmts = list(computations)
    for pos, shape in enumerate(layout.shapes):
        index = tirx.Var("p", "int64")
        store = layout.copy(pos, 1, index)
        stmts.append(tirx.For(index, 0, math.prod(shape), tirx.ForKind.SERIAL, store))
    root = tirx.SBlock([], [], [], "root", tirx.SeqStmt(stmts), alloc_buffers=temps)
    return tirx.SBlockRealize([], True, root)


def compose_concat(layout: ConcatLayout, producers, config):
    """Build a checkable reference computation in producer then copy order.

    Each port records the local input count, destination segment per output,
    and scheduling metadata. The ABI keeps input buffers in the same order
    as the absorbed calls, followed by the copies and one fresh output.
    """
    widths = layout.widths(config)
    inputs, temps, bodies, ports, absorbed = [], [], [], [], []
    segments = list(layout.inputs)
    flags = None
    for call, producer, positions in producers:
        # Two call sites can share a function definition but never local storage.
        producer = s_tir.renew_defs(producer)
        tasks = producer_tasks(producer, config, tuple(widths[pos] for pos in positions))
        if tasks is None or any(task.flags != tasks[0].flags for task in tasks):
            continue
        if flags is not None and flags != tasks[0].flags:
            continue
        bufs = _buffers(producer)
        args, results = bufs[:-len(positions)], bufs[-len(positions):]
        if any(static_shape(b) != layout.shapes[p] or b.dtype != layout.output.dtype for b, p in zip(results, positions, strict=True)):
            continue
        flags = tasks[0].flags
        inputs.extend(args)
        temps.extend(results)
        bodies.append(producer.body)
        ports.append((len(args), positions, dict(producer.attrs or {})))
        absorbed.append(call)
        for pos, buf in zip(positions, results, strict=True):
            segments[pos] = buf
    if not absorbed:
        return None
    copies = [i for i, src in enumerate(layout.inputs) if src.same_as(segments[i])]
    inputs.extend(layout.inputs[i] for i in copies)
    body = _body(bodies, temps, replace(layout, inputs=segments))
    inputs, body = _unique_inputs(inputs, layout.output, body)
    func = tirx.PrimFunc([*inputs, layout.output], body).with_attr({MARKER: ports, "tirx.noalias": True})
    return func, absorbed, copies


def _unpack(func):
    """Recover ordered local ABIs, then prove the entire residual computation."""
    ports = func.attrs[MARKER]
    if not isinstance(ports, Array) or not ports or not isinstance(func.body, tirx.SBlockRealize):
        return None
    root = func.body.block
    if not isinstance(root.body, tirx.SeqStmt) or any(p not in func.buffer_map for p in func.params):
        return None
    seq, temps = root.body.seq, root.alloc_buffers
    if len(seq) <= len(ports) or not temps or len(func.params) < 2:
        return None
    *inputs, output = _buffers(func)
    segments = [None] * (len(seq) - len(ports))
    calls = []
    arg = temp = 0
    for i, port in enumerate(ports):
        if not isinstance(port, Array) or len(port) != 3:
            return None
        n, positions, attrs = port
        if not isinstance(n, int) or not isinstance(positions, Array) or not positions:
            return None
        if n < 1 or arg + n > len(inputs) or temp + len(positions) > len(temps):
            return None
        if not isinstance(attrs, Map) or MARKER in attrs:
            return None
        results = temps[temp:temp + len(positions)]
        for p, buf in zip(positions, results, strict=True):
            if not isinstance(p, int) or not 0 <= p < len(segments) or segments[p] is not None:
                return None
            segments[p] = buf
        local = tirx.PrimFunc([*inputs[arg:arg + n], *results], seq[i]).with_attr(dict(attrs))
        calls.append((local, tuple(positions)))
        arg += n
        temp += len(positions)
    if temp != len(temps) or arg + len(segments) - temp != len(inputs):
        return None
    copies = iter(inputs[arg:])
    segments = [next(copies) if b is None else b for b in segments]
    if any(b.scope() != "global" or b.dtype != "float32" for b in [*segments, output]):
        return None
    layout = concat_layout(segments, output)
    if layout is None:
        return None
    expected = _body(seq[:len(ports)], temps, layout)
    if not tvm.ir.structural_equal(func.body, expected):
        return None
    return calls, layout


def _redirect(stmt, layout, pos):
    """Move only the task's final store. All loads and local updates stay local."""
    writes = 0

    def redirect_store(node):
        nonlocal writes
        if isinstance(node, tirx.BufferStore) and node.buffer.same_as(layout.inputs[pos]):
            writes += 1
            return layout.store(pos, node.value, node.indices)
        return node

    body = tirx.stmt_functor.ir_transform(stmt, None, redirect_store, ["tirx.BufferStore"])
    if writes != 1:
        raise ElementwiseScheduleError("Expected one final SIMT store per segment")
    return body


def _task_ranges(tiles, cores, variable):
    """Keep variable-length work parallel even when copies have many tiles."""
    def allocate(counts):
        return balanced_core_ranges(counts, cores, weights=[1] * len(counts))

    if not variable or len(variable) == len(tiles) or sum(tiles) <= cores:
        return allocate(tiles)

    # A static tile count bounds the copies, but not a data-dependent loop.
    # Give each class its own budget. Fill from opposite ends so tasks share
    # cores only when necessary. Their VFs write disjoint output slices.
    dynamic = allocate([n for i, n in enumerate(tiles) if i in variable])
    fixed = allocate([n for i, n in enumerate(tiles) if i not in variable])
    left = iter(dynamic)
    right = (range(cores - span.stop, cores - span.start) for span in fixed)
    return [next(left if i in variable else right) for i in range(len(tiles))]


def try_schedule_producer_concat(func, config=None):
    if any(key in func.attrs for key in (KERNEL_ALIGNMENT_ATTR, TIR_TRANSPOSE_ATTR)) or func.attrs.get("tirx.is_scheduled"):
        return None
    plan = _unpack(func)
    if plan is None:
        return None
    calls, layout = plan
    widths = layout.widths(config)
    tasks = {}
    for local, positions in calls:
        local_tasks = producer_tasks(local, config, tuple(widths[p] for p in positions))
        if local_tasks is None:
            return None
        tasks.update(zip(positions, local_tasks, strict=True))
    flags = {task.flags for task in tasks.values()}
    if len(flags) != 1:
        return None
    for pos, task in tasks.items():
        widths[pos] = task.width
    sizes = [tasks[i].size if i in tasks else math.prod(shape) // widths[i] for i, shape in enumerate(layout.shapes)]

    def emit(i, linear):
        if i not in tasks:
            return layout.copy(i, widths[i], linear), ()
        stmt, alloc = tasks[i].emit(linear)
        return _redirect(stmt, layout, i), alloc

    variable = {i for i, task in tasks.items() if task.variable_work}

    def allocate(tiles, cores):
        return _task_ranges(tiles, getattr(config, "vector_cores", cores), variable)

    scheduled = make_grouped_simt_kernel(
        func.without_attr(MARKER), config, sizes, emit, allocate=allocate, variable_work=variable,
    )
    options, = flags
    if options:
        scheduled = scheduled.with_attr("tilelang_compile_flags", list(options))
    scheduled = scheduled.with_attr({"tl.graph_vector_widths": widths, "tl.graph_vector_width": min(widths)})
    return _finish(scheduled, func, "producer_concat")
