"""Check that every scheduled copy stays within aligned rows."""

import pytest
from tvm import te, tirx, topi

from torch_tilelang.config import _ScheduleConfig
from torch_tilelang.schedules.ascend.concat import try_schedule_concat


def _loop_extents(func, kind):
    extents = []

    def visit(node):
        if isinstance(node, tirx.For) and node.kind == kind:
            extents.append(int(node.extent))

    tirx.stmt_functor.post_order_visit(func.body, visit)
    return extents


@pytest.mark.parametrize("rows,lengths,requested,expected", [
    (1, [8, 1], 0, [4, 1]),             # No next row to align.
    (7, [8, 1], 0, [1, 1]),             # Odd output stride.
    (7, [8, 2], 0, [2, 2]),             # Output stride only allows pairs.
    (7, [1, 8, 3], 0, [1, 1, 1]),       # Odd offset into an aligned output.
    (7, [8, 1, 3, 2, 2], 0, [4, 1, 1, 2, 2]),
    (7, [8, 1, 3, 2, 2], 1, [1, 1, 1, 1, 1]),
])
def test_last_axis_copy_widths(rows, lengths, requested, expected):
    inputs = [te.placeholder((rows, n), "float32", name=f"x{i}") for i, n in enumerate(lengths)]
    func = te.create_prim_func([*inputs, topi.concatenate(inputs, axis=1)])
    scheduled = try_schedule_concat(func, _ScheduleConfig(vector_width=requested))
    assert int(scheduled.attrs["tl.graph_vector_width"]) == min(expected)
    widths = scheduled.attrs.get("tl.graph_vector_widths")
    if min(expected) == max(expected):
        assert widths is None
    else:
        assert list(map(int, widths)) == expected

    assert _loop_extents(scheduled, tirx.ForKind.VECTORIZED) == [width for width in expected if width > 1]


def test_core_distribution_counts_vector_copies_per_input():
    # The narrow inputs occupy one tile each. The aligned input has 32
    # four-lane tiles and can spread them across all four cores.
    inputs = [te.placeholder((16, n), "float32", name=f"x{i}") for i, n in enumerate((1, 3, 1024, 4))]
    func = te.create_prim_func([*inputs, topi.concatenate(inputs, axis=1)])
    scheduled = try_schedule_concat(func, _ScheduleConfig(num_cores=4, threads=128))
    assert _loop_extents(scheduled, tirx.ForKind.SERIAL) == [1, 1, 8, 1]


@pytest.mark.parametrize("length,unroll", [(2044, [4]), (1536, [2]), (1280, [])])
def test_misaligned_copy_unrolls_only_complete_rounds(length, unroll):
    inputs = [te.placeholder((n,), "float32", name=f"x{i}") for i, n in enumerate((1, length, 3))]
    func = te.create_prim_func([*inputs, topi.concatenate(inputs, axis=0)])
    scheduled = try_schedule_concat(func, _ScheduleConfig(num_cores=2, threads=128))
    assert _loop_extents(scheduled, tirx.ForKind.VECTORIZED) == []
    assert _loop_extents(scheduled, tirx.ForKind.UNROLLED) == unroll
