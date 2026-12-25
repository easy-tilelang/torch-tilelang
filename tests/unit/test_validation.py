"""Validation must catch observable differences even when all values agree."""

import pytest
import torch
from torch_tilelang.selection import validate


def _share_outputs(x):
    y = x.clone()
    return y, (y,)


@pytest.mark.parametrize(
    "reference,wrong,reason",
    [
        pytest.param(torch.clone, lambda x: x, "aliasing", id="unexpected-input-alias"),
        pytest.param(lambda x: x, torch.clone, "aliasing", id="lost-input-alias"),
        pytest.param(lambda x: (x.clone(), (x.clone(),)), _share_outputs, "aliasing", id="unexpected-output-alias"),
        pytest.param(_share_outputs, lambda x: (x.clone(), (x.clone(),)), "aliasing", id="lost-output-alias"),
        pytest.param(torch.clone, lambda x: x.t().contiguous().t(), "strides", id="stride"),
        pytest.param(torch.clone, lambda x: torch.cat((x, x))[len(x) :], "storage offset", id="offset"),
    ],
)
def test_plain_candidates_must_preserve_storage_before_timing(reference, wrong, reason):
    args = (torch.arange(12.0).reshape(3, 4),)
    torch.testing.assert_close(wrong(*args), reference(*args))
    with pytest.raises(AssertionError):
        validate(wrong(*args), reference(*args), args)


@pytest.mark.parametrize(
    "change",
    [
        lambda x: (x,),
        lambda x: x.double(),
        lambda x: x.reshape(-1),
        lambda x: x.abs(),
        lambda x: x.nan_to_num(),
        lambda x: x + 1,
    ],
)
def test_detects_structure_precision_zero_sign_and_nonfinite_changes(change):
    x = torch.tensor([[-0.0, 0.0, float("nan"), float("inf")]])
    validate(x.clone(), x.clone(), ())
    with pytest.raises(AssertionError):
        validate(change(x), x, ())


def test_checks_which_input_owns_a_view():
    a = torch.arange(16.0).reshape(4, 4)
    b = a.clone()
    expected = (a[1:], (b.t(), a[1:]))
    validate(expected, expected, (a, b))
    with pytest.raises(AssertionError):
        validate((b[1:], (a.t(), b[1:])), expected, (a, b))
