"""Bounded schedule competition within a single fusion proposal."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import islice
from statistics import median

from .fusion import FusionDecision


@dataclass(frozen=True)
class Tunable:
    """A normal candidate builder with an optional target-owned search space."""

    build: Callable
    alternatives: Callable

    def __call__(self, gm, inputs, config):
        return self.build(gm, inputs, config)


@dataclass(frozen=True)
class Trial:
    schedule: str
    decision: FusionDecision


def _configs(build, inputs, config):
    yield "configured", config
    if config.schedule_trials > 1 and isinstance(build, Tunable):
        yield from islice(build.alternatives(inputs, config), config.schedule_trials - 1)


def select_schedule(build, gm, inputs, config, compare):
    """Prefer an accepted plan, then lowest median device time, then discovery order."""
    trials = []
    winner = None
    preferred = None
    best = None
    for label, options in _configs(build, inputs, config):
        runner = None
        try:
            runner = build(gm, inputs, options)
        except Exception as error:
            if config.strict:
                raise
            decision = FusionDecision(False, f"candidate compilation failed: {type(error).__name__}: {error}")
        else:
            # Validation and device failures are outside the compilation catch.
            decision = compare(gm.forward, runner, inputs, config).fusion_decision
        trials.append(Trial(label, decision))
        times = decision.candidate_device_ms
        key = (not decision.accepted, median(times) if times else float("inf"))
        if best is None or key < best:
            best = key
            winner = runner if decision.accepted else None
            preferred = trials[-1]
    return winner, preferred, tuple(trials)
