"""Numerical and device-time acceptance criteria, independent of code generation."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from statistics import mean, median

import torch

from .ir import leaves


@dataclass(frozen=True)
class FusionDecision:
    accepted: bool
    reason: str
    baseline_device_ms: tuple[float, ...] = ()
    candidate_device_ms: tuple[float, ...] = ()


def decide(reference, proposal, *, native=False, schedule=False):
    times = tuple(reference), tuple(proposal)
    if len(reference) != len(proposal) or len(reference) < 3 or any(not isfinite(t) or t <= 0 for row in times for t in row):
        return FusionDecision(False, "measurement unavailable")
    ratios = [b / a for a, b in zip(*times)]
    if native:
        passed = max(ratios) <= 0.99 and mean(ratios) <= 0.97
    elif schedule:
        passed = max(ratios) < 0.98
    else:
        passed = max(ratios) <= 0.97 and median(ratios) <= 0.95
    return FusionDecision(
        passed, "repeatable reduction in total NPU kernel time" if passed else "insufficient reduction in total NPU kernel time", *times
    )


def _aliases(outputs, inputs):
    groups = {}
    return tuple(groups.setdefault(t.untyped_storage()._cdata, len(groups)) for t in (*inputs, *leaves(outputs)))


def _check_outputs(actual, expected):
    if isinstance(expected, (list, tuple)):
        if type(actual) is not type(expected) or len(actual) != len(expected):
            raise AssertionError("output structure mismatch")
        for a, b in zip(actual, expected):
            _check_outputs(a, b)
    else:
        if not isinstance(actual, torch.Tensor) or actual.storage_offset() != expected.storage_offset():
            raise AssertionError("output tensor or storage offset mismatch")
        rtol, atol = {torch.bfloat16: (0.02, 0.02), torch.float16: (0.004, 0.004)}.get(expected.dtype, (1e-4, 1e-5))
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol, check_stride=True, equal_nan=True)
        if actual.is_floating_point():
            zeros = (actual == 0) & (expected == 0)
            if bool(torch.any(zeros & (actual.signbit() != expected.signbit()))):
                raise AssertionError("zero sign mismatch")


def validate(actual, expected, inputs):
    _check_outputs(actual, expected)
    if _aliases(actual, inputs) != _aliases(expected, inputs):
        raise AssertionError("output alias mismatch")
