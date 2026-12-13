"""Configuration for the experimental Ascend graph compiler."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os


DEFAULT_ASCEND_TARGET = '{"kind": "ascend", "mcpu": "dav-3510"}'


@dataclass(frozen=True)
class GraphConfig:
    """Immutable options captured by a compiled FX graph.

    Pass these fields through ``torch.compile(backend="tilelang", options=...)``
    or construct a backend with :func:`torch_tilelang.make_backend`. An omitted
    target uses TILELANG_DEFAULT_TARGET, defaulting to AscendC on dav-3510.

    The "fusion" partition policy follows FX order and leaves isolated
    operators native. With fusion="profile", additional candidates compete
    against the original Torch region. Rejected native regions stay native
    for the lifetime of that Dynamo graph.

    "regional" groups contiguous connected operations. With fusion="off"
    it runs native FX. With "profile" it measures competing groups against
    native FX and verifies the selected combination at the region boundary.
    schedule_trials bounds the number of schedules per regional proposal,
    including the configured baseline. One disables schedule search.
    """

    target: str = field(default_factory=lambda: os.environ.get("TILELANG_DEFAULT_TARGET", DEFAULT_ASCEND_TARGET))
    execution_backend: str = "auto"
    tile_size: int = 1024
    num_cores: int = 32
    threads: int = 128
    vector_width: int = 0
    fusion: str = "off"
    min_speedup: float = 0.05
    max_regression: float = 0.02
    benchmark_repeats: int = 3
    benchmark_backend: str = "event"
    strict: bool = False
    partition_policy: str = "conservative"
    schedule_trials: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.target, str) or not self.target.strip():
            raise ValueError("target must be a nonempty target name or JSON string")
        if self.execution_backend not in ("auto", "tvm_ffi", "pto"):
            raise ValueError("execution_backend must be 'auto', 'tvm_ffi', or 'pto'")
        for name in ("tile_size", "num_cores", "threads", "benchmark_repeats", "schedule_trials"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.vector_width, bool) or not isinstance(self.vector_width, int) or self.vector_width not in (0, 1, 4):
            raise ValueError("vector_width must be 0 (automatic), 1, or 4")
        if self.fusion not in ("off", "profile"):
            raise ValueError("fusion must be 'off' or 'profile'")
        if self.benchmark_backend not in ("event", "msprof"):
            raise ValueError("benchmark_backend must be 'event' or 'msprof'; graph wall time is measured separately")
        if self.benchmark_repeats < 3:
            raise ValueError("benchmark_repeats must be at least 3")
        for name in ("min_speedup", "max_regression"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0 or value >= 1:
                raise ValueError(f"{name} must be finite and in [0, 1)")
        if not isinstance(self.strict, bool):
            raise ValueError("strict must be a bool")
        if self.partition_policy not in ("conservative", "ordered", "fusion", "regional"):
            raise ValueError("partition_policy must be 'conservative', 'ordered', 'fusion' or 'regional'")
