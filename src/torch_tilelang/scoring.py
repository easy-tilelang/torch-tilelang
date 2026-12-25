"""Selection policy for paired measurements of complete device plans."""

from __future__ import annotations

from dataclasses import dataclass
import math
import statistics


MEASUREMENT_ROUNDS = 3
MIN_SPEEDUP = 0.05
MIN_SPEEDUP_VS_TORCH = 0.03
TIMING_TOLERANCE = 0.02


@dataclass(frozen=True)
class FusionDecision:
    accepted: bool
    reason: str
    baseline_device_ms: tuple[float, ...] = ()
    candidate_device_ms: tuple[float, ...] = ()

    @property
    def speedup(self) -> float | None:
        if not self.baseline_device_ms or not self.candidate_device_ms:
            return None
        return statistics.median(self.baseline_device_ms) / statistics.median(self.candidate_device_ms)


def clear_win(samples, *, native=False):
    """Only an unambiguous win can stop pilot sampling early."""
    if native:
        # Paired measurements tolerate clock drift for native comparisons.
        winner = min(range(len(samples)), key=lambda i: samples[i][0])
    else:
        # Cache probes also require stable absolute times and a win by the hit.
        if any(max(s) - min(s) > TIMING_TOLERANCE * statistics.median(s) for s in samples):
            return False
        winner = len(samples) - 1
    return all(
        trial / base < 1 - (MIN_SPEEDUP + TIMING_TOLERANCE)
        for i, series in enumerate(samples) if i != winner
        for base, trial in zip(series, samples[winner], strict=True)
    )


def kernel_decision(base, candidate, *, same_graph=False, min_speedup=MIN_SPEEDUP, aggregate=statistics.median):
    """Compare paired ratios so a common clock change cannot move the result."""
    if (len(base) != len(candidate) or len(base) < MEASUREMENT_ROUNDS
            or any(not math.isfinite(t) or t <= 0 for t in (*base, *candidate))):
        return FusionDecision(False, "missing or invalid kernel samples")

    # Comparing ratios directly avoids rounding a gain of 1 - 0.98 above 2%.
    ratios = [new / old for old, new in zip(base, candidate)]
    worst = max(ratios)
    if worst >= 1:
        return FusionDecision(False, "kernel speedup is not repeatable", base, candidate)
    if same_graph:
        if worst >= 1 - TIMING_TOLERANCE:
            return FusionDecision(False, "schedule improvement within timing noise", base, candidate)
    elif aggregate(ratios) > 1 - min_speedup or worst > 1 - (min_speedup - TIMING_TOLERANCE):
        return FusionDecision(False, "paired kernel improvement below threshold", base, candidate)
    return FusionDecision(True, "repeatable reduction in total NPU kernel time", base, candidate)
