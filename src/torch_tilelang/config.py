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
    benchmark_backend: str = "kernel"
    strict: bool = False
    partition_policy: str = "conservative"
    horizontal_autotune: bool = True
    diagnostics: bool | str = field(default=False, repr=False, compare=False)
    diagnostics_label: str = field(default="", repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.target, str) or not self.target.strip():
            raise ValueError("target must be a nonempty target name or JSON string")
        if self.execution_backend not in ("auto", "tvm_ffi", "pto"):
            raise ValueError("execution_backend must be 'auto', 'tvm_ffi', or 'pto'")
        for name in ("tile_size", "num_cores", "threads", "benchmark_repeats"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.vector_width, bool) or not isinstance(self.vector_width, int) or self.vector_width not in (0, 1, 4):
            raise ValueError("vector_width must be 0 (automatic), 1, or 4")
        if self.fusion not in ("off", "profile"):
            raise ValueError("fusion must be 'off' or 'profile'")
        if self.benchmark_backend not in ("kernel", "event", "msprof"):
            raise ValueError("benchmark_backend must be 'kernel', 'event' or 'msprof'")
        if self.benchmark_repeats < 3:
            raise ValueError("benchmark_repeats must be at least 3")
        for name in ("min_speedup", "max_regression"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0 or value >= 1:
                raise ValueError(f"{name} must be finite and in [0, 1)")
        if not isinstance(self.horizontal_autotune, bool):
            raise ValueError("horizontal_autotune must be a bool")
        if not isinstance(self.diagnostics, (bool, str)) or isinstance(self.diagnostics, str) and not self.diagnostics.strip():
            raise ValueError("diagnostics must be a bool or a nonempty output directory")
        if not isinstance(self.diagnostics_label, str):
            raise ValueError("diagnostics_label must be a string")
        if not isinstance(self.strict, bool):
            raise ValueError("strict must be a bool")
        if self.partition_policy not in ("conservative", "ordered"):
            raise ValueError("partition_policy must be 'conservative' or 'ordered'")
