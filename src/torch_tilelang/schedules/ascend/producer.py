"""Reusable per-output SIMT computations for kernels with a shared launch."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from tvm import tirx

from ...layout import KERNEL_ALIGNMENT_ATTR, TIR_TRANSPOSE_ATTR
from ...ops.normalization import MARKER as NORMALIZATION


@dataclass(frozen=True)
class SimtTask:
    """One work item writes width consecutive values to the original output."""

    size: int
    width: int
    emit: Callable[[tirx.PrimExpr], tuple[tirx.Stmt, Sequence[tirx.Buffer]]]
    flags: tuple[str, ...] = ()
    # Loop trip counts depend on the input values, not just the shape.
    variable_work: bool = False


def producer_tasks(func: tirx.PrimFunc, config, widths: tuple[int, ...]) -> tuple[SimtTask, ...] | None:
    """Match the original computation and cap its lanes by destination alignment.

    Output order and buffer identity follow the unscheduled PrimFunc ABI. The
    caller owns the launch, buffer remapping and final store coordinates.
    """
    from .elementwise import ElementwiseScheduleError, elementwise_task
    from .embedding_bag import embedding_bag_tasks
    from .getitem import gather_task, indexed_dot_task

    attrs = func.attrs if func.attrs is not None else {}
    if attrs.get("tirx.is_scheduled") or any(key in attrs for key in (KERNEL_ALIGNMENT_ATTR, TIR_TRANSPOSE_ATTR, NORMALIZATION)):
        return None
    if not widths or any(width not in (1, 2, 4) for width in widths):
        return None
    # A marked rewrite must match its own canonical computation. Never fall
    # through to an injective rule on a malformed marker or a partial group.
    if "tl.bag_group" in attrs:
        if "tl.indexed_dot" in attrs:
            return None
        return embedding_bag_tasks(func, config, widths, grouped=True)
    if len(widths) != 1:
        return None
    if "tl.indexed_dot" in attrs:
        task = indexed_dot_task(func)
    else:
        try:
            task = elementwise_task(func, config, widths[0])
        except ElementwiseScheduleError:
            task = gather_task(func)
            if task is None:
                return embedding_bag_tasks(func, config, widths, grouped=False)
    return (task,) if task is not None else None
