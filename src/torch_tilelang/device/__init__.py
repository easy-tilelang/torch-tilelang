"""Lower one materialization group into a scheduled TileLang function."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil

from ..ir import Value
from ..planning import MATRIX, REDUCE, MAP


@dataclass(frozen=True)
class Schedule:
    cores: int = 56
    threads: int = 256
    width: int = 4
    column_spans: tuple = ()

    def for_device(self, nodes, device):
        from .reduce import column_spans

        return replace(self, column_spans=column_spans(nodes, device))


def alternatives(nodes, schedule):
    """Occupancy choices for validated plans, independent of graph rewriting."""
    ops = [v.op for v in nodes]
    if ops.count("bag") > 1:
        yield replace(schedule, threads=128)
    if any(v.op in ("gelu", "silu", "sigmoid") and v.spec.size >= schedule.cores * 128 for v in nodes):
        yield replace(schedule, width=1)
    # A larger block can cover twice as many contiguous lanes per loop trip.
    # Only try it when a full second wave of packed work is available.
    wave = schedule.cores * schedule.threads * schedule.width
    if len(nodes) > 1 and set(ops) <= MAP and any(v.spec.size >= 2 * wave for v in nodes):
        yield replace(schedule, threads=512)


def signature(group):
    """Structural key independent of captured names, input data and addresses."""
    ids = {v: i for i, v in enumerate(group.inputs + group.nodes)}
    body = tuple(
        (v.op, v.spec, tuple(ids[x] if isinstance(x, Value) else ("scalar", repr(x)) for x in v.args), v.attrs) for v in group.nodes
    )
    return tuple(v.spec for v in group.inputs), body, tuple(ids[o] for o in group.outputs)


def emit(group, schedule):
    ops = {v.op for v in group.nodes}
    options = {}
    if ops <= MAP:
        from . import vector as backend
    elif ops & MATRIX:
        from . import matrix as backend
    elif ops & REDUCE:
        from . import reduce as backend

        options["column_spans"] = schedule.column_spans
    elif "normalize" in ops:
        from . import normalize as backend
    else:
        from . import segments as backend
    cores = schedule.cores
    if ops <= MAP or "cat" in ops:
        # Very short vector launches spend more time distributing work than
        # computing. Amortize dispatch across two waves of scalar work per core.
        elements = sum(v.spec.size for v in group.outputs)
        cores = min(cores, ceil(elements / (2 * schedule.threads)))
    if "bag" in ops:
        work = sum(ceil(v.spec.size / schedule.width) for v in group.outputs)
        cores = min(cores, max(len(group.outputs), ceil(work / schedule.threads)))
    program = backend.emit(group, cores, schedule.threads, schedule.width, **options)
    names = {"mul": "multiply", "sub": "subtract", "div": "divide", "cat": "concatenate", "mm": "matmul", "amax": "max"}
    symbol = names.get(group.root.op, group.root.op)
    if len(group.nodes) > 1:
        symbol = "fused_" + symbol
    return program.with_attr("global_symbol", symbol)
