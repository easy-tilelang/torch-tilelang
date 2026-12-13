"""Ascend schedule-family selection for graph-generated scalar TIR."""

from __future__ import annotations

from dataclasses import replace

from tvm import tirx

from ...config import GraphConfig
from ...layout import KERNEL_ALIGNMENT_ATTR, TIR_TRANSPOSE_ATTR
from .elementwise import ElementwiseScheduleError, schedule_elementwise


class UnsupportedScheduleError(ValueError):
    """The initial Ascend graph schedule families cannot lower this function."""


def schedule_primfunc(func: tirx.PrimFunc, config=None) -> tirx.PrimFunc:
    """Try the next family only when a rule declines the input TIR.

    Injective matching raises ElementwiseScheduleError on a mismatch. The
    try_schedule rules return None. Errors from a matching rule propagate.
    """
    if func.attrs is not None and func.attrs.get("tl.horizontal_threads"):
        config = replace(
            config or GraphConfig(), threads=int(func.attrs["tl.horizontal_threads"]), num_cores=int(func.attrs["tl.horizontal_cores"])
        )
    if func.attrs is not None and func.attrs.get("tl.bag_group"):
        from .embedding_bag import schedule_grouped_bags
        return schedule_grouped_bags(func, config)
    if func.attrs is not None and func.attrs.get("tl.indexed_dot"):
        from .getitem import schedule_indexed_dot
        return schedule_indexed_dot(func, config)
    try:
        return schedule_elementwise(func, config)
    except ElementwiseScheduleError as error:
        if func.attrs is not None and (KERNEL_ALIGNMENT_ATTR in func.attrs or TIR_TRANSPOSE_ATTR in func.attrs):
            raise UnsupportedScheduleError(f"View inputs require a read-only elementwise schedule: {error}") from error
        elementwise_error = error

    from .concat import try_schedule_concat
    from .embedding_bag import try_schedule_embedding_bag
    from .getitem import try_schedule_getitem
    from .operators import try_schedule_gemm, try_schedule_reduction
    from .reduction_epilogue import try_schedule_reduction_epilogue
    from .reduction_prologue import try_schedule_reduction_prologue
    from .reshape import try_schedule_reshape
    from .softmax import try_schedule_softmax

    for schedule in (
        try_schedule_concat,
        try_schedule_embedding_bag,
        try_schedule_getitem,
        try_schedule_reshape,
        try_schedule_softmax,
        try_schedule_reduction,
        try_schedule_gemm,
        try_schedule_reduction_epilogue,
        try_schedule_reduction_prologue,
    ):
        scheduled = schedule(func, config)
        if scheduled is not None:
            return scheduled
    raise UnsupportedScheduleError(f"No Ascend graph schedule applies: {elementwise_error}") from elementwise_error
