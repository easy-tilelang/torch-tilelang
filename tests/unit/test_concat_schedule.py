"""Check segment alignment and tail coverage in the emitted copy loops."""

import pytest
import tilelang  # noqa: F401  Loads the matching TVM build.
from tvm import tirx

from torch_tilelang.device import Schedule, emit
from torch_tilelang.ir import Group, Spec, Value


def _concat(rows, lengths, **settings):
    values = tuple(Value("input", Spec((rows, n), "float32")) for n in lengths)
    output = Value("cat", Spec((rows, sum(lengths)), "float32"), values, (1,))
    return emit(Group(values, (output,), (output,)), Schedule(**settings))


def _loop_extents(func, kind):
    extents = []

    def visit(node):
        if isinstance(node, tirx.For) and node.kind == kind:
            extents.append(int(node.extent))

    tirx.stmt_functor.post_order_visit(func.body, visit)
    return extents


@pytest.mark.parametrize(
    "rows,lengths,requested,expected",
    [
        (1, [8, 1], 4, [4, 1]),  # No next row to align.
        (7, [8, 1], 4, [1, 1]),  # Odd output stride.
        (7, [8, 2], 4, [2, 2]),  # Output stride only allows pairs.
        (7, [1, 8, 3], 4, [1, 1, 1]),  # Odd offset into an aligned output.
        (7, [8, 1, 3, 2, 2], 4, [4, 1, 1, 2, 2]),
        (7, [8, 1, 3, 2, 2], 1, [1, 1, 1, 1, 1]),
    ],
)
def test_last_axis_copy_widths(rows, lengths, requested, expected):
    scheduled = _concat(rows, lengths, width=requested)
    assert int(scheduled.attrs["tl.graph_vector_width"]) == min(expected)
    widths = scheduled.attrs.get("tl.graph_vector_widths")
    if min(expected) == max(expected):
        assert widths is None
    else:
        assert list(map(int, widths)) == expected
    assert _loop_extents(scheduled, tirx.ForKind.VECTORIZED) == expected


def test_core_distribution_counts_vector_copies_per_input():
    # The aligned third input has 32 four-lane tiles and can use all four cores.
    scheduled = _concat(16, (1, 3, 1024, 4), cores=4, threads=128)
    assert _loop_extents(scheduled, tirx.ForKind.SERIAL) == [1, 1, 8, 1]


@pytest.mark.parametrize("length,rounds", [(2044, 8), (1536, 6), (1280, 5)])
def test_misaligned_copy_covers_partial_and_complete_rounds(length, rounds):
    scheduled = _concat(1, (1, length, 3), cores=2, threads=128)
    assert _loop_extents(scheduled, tirx.ForKind.VECTORIZED) == [1, 1, 1]
    assert _loop_extents(scheduled, tirx.ForKind.SERIAL) == [1, rounds, 1]


def test_single_output_row_avoids_overflow_in_row_stride_arithmetic():
    kernel = _concat(1, (1, 2**31 - 2))
    divisions = []

    def inspect(node):
        if isinstance(node, (tirx.FloorDiv, tirx.FloorMod)):
            divisions.append(node)

    tirx.stmt_functor.post_order_visit(kernel.body, inspect)
    assert not divisions
