"""Acceptance is based on paired device durations, including the worst round."""

import pytest

from torch_tilelang.selection import decide


@pytest.mark.parametrize(
    "candidate,rule,accepted",
    [
        ((95, 97, 95), {}, True),
        ((95, 97.01, 95), {}, False),
        ((95.1, 96, 91), {}, False),
        ((97, 97, 97), {"native": True}, True),
        ((99, 98, 95), {"native": True}, False),
        ((99.1, 91, 97), {"native": True}, False),
        ((99, 95, 97), {"native": True}, True),
        ((98, 95, 94), {"schedule": True}, False),
        ((97.9, 95, 94), {"schedule": True}, True),
    ],
)
def test_thresholds(candidate, rule, accepted):
    result = decide((100,) * 3, candidate, **rule)
    assert result.accepted is accepted
    assert result.candidate_device_ms == candidate


@pytest.mark.parametrize("bad", [0, -0.1, float("inf"), float("nan")])
@pytest.mark.parametrize("native", [False, True])
def test_invalid_trace_has_no_usable_samples(bad, native):
    result = decide((1, 1, 1), (0.1, bad, 0.1), native=native)
    assert not result.accepted and not result.candidate_device_ms


def test_scores_are_scale_independent():
    assert decide((10, 1, 1), (9, 0.94, 0.97)).accepted
    assert not decide((1, 1, 1), (0.9, 0.9)).accepted
