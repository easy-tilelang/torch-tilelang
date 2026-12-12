"""Co-schedule independent scalar domains in one SIMT launch."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from tvm import tirx

from .elementwise import make_simt_kernel
from .schedule import UnsupportedScheduleError


@dataclass(frozen=True)
class Domain:
    size: int
    emit: Callable
    allocations: tuple = ()


def schedule_domains(name, buffers, domains, config):
    """Concatenate logical domains, assigning whole thread blocks to each.

    A block owns one producer per iteration. There is no producer-consumer
    synchronization. Callers must prove that all outputs are independent.
    """
    threads = config.threads
    if not domains or not 0 < threads <= 1024 or any(d.size <= 0 for d in domains):
        raise UnsupportedScheduleError("Invalid independent launch domain")
    counts = [(d.size + threads - 1) // threads for d in domains]
    blocks = sum(counts)
    grid = min(config.num_cores, blocks)
    if (blocks + grid) * threads >= 2**31:
        raise UnsupportedScheduleError("Horizontal launch exceeds int32 indexing")
    core, thread, step = (tirx.Var(v, "int32") for v in ("core", "thread", "step"))
    block = step * grid + core
    body = None
    stop = blocks
    for domain, count in reversed(list(zip(domains, counts))):
        start = stop - count
        index = (block - start) * threads + thread
        work = domain.emit(index)
        if domain.size % threads:
            work = tirx.IfThenElse(index < domain.size, work, None)
        body = tirx.IfThenElse(block < stop, work, body)
        stop = start
    body = tirx.For(step, 0, (blocks + grid - 1) // grid, tirx.ForKind.SERIAL, body)
    handles = [tirx.Var(f"arg{i}", "handle") for i in range(len(buffers))]
    func = tirx.PrimFunc(handles, tirx.Evaluate(0), buffer_map=dict(zip(handles, buffers)))
    return make_simt_kernel(
        func.with_attr("global_symbol", name), body, core_var=core, thread_var=thread, grid=grid,
        threads=threads, allocations=[a for domain in domains for a in domain.allocations],
    )
