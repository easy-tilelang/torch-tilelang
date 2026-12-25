"""Public graph options and internal Ascend schedule defaults."""

from __future__ import annotations

from dataclasses import dataclass, field
import os


MAX_SIMT_THREADS = 1024
DEFAULT_ASCEND_TARGET = '{"kind": "ascend", "mcpu": "dav-3510"}'


@dataclass(frozen=True)
class GraphConfig:
    """Options for torch.compile(backend="tilelang") and make_backend.

    The target defaults to TILELANG_DEFAULT_TARGET or AscendC on dav-3510.
    Set debug to True or an output directory to save logs and an offline
    report, including an eager comparison for eligible single-partition graphs.
    Set compare_native=True to include native Torch in partition selection.
    """

    target: str = field(default_factory=lambda: os.environ.get("TILELANG_DEFAULT_TARGET", DEFAULT_ASCEND_TARGET))
    debug: bool | str = field(default=False, compare=False)
    compare_native: bool = field(default=False, compare=False, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.target, str) or not self.target.strip():
            raise ValueError("target must be a nonempty target name or JSON string")
        if not isinstance(self.debug, (bool, str)) or isinstance(self.debug, str) and not self.debug.strip():
            raise ValueError("debug must be a bool or a nonempty output directory")
        if type(self.compare_native) is not bool:
            raise ValueError("compare_native must be a bool")


@dataclass(frozen=True)
class _ScheduleConfig(GraphConfig):
    """Fixed resources for individual schedules and controlled benchmark runs."""

    tile_size: int = 1024
    num_cores: int = 32
    threads: int = 128
    vector_width: int = 0


@dataclass(frozen=True)
class _DeviceConfig(GraphConfig):
    """Hardware available to adaptive schedules for one device-bound search."""

    vector_cores: int = field(kw_only=True)


def device_vector_cores(device) -> int | None:
    """Return the device capacity when known, leaving offline schedules portable."""
    if device is None or device.type != "npu":
        return None
    import torch

    cores = getattr(torch.npu.get_device_properties(device), "vector_core_num", None)
    return cores if type(cores) is int and cores > 0 else None


def schedule_limits(config):
    """Resolve the resource limits shared by the Ascend schedule families."""
    tile = int(getattr(config, "tile_size", _ScheduleConfig.tile_size))
    threads = int(getattr(config, "threads", _ScheduleConfig.threads))
    cores = int(getattr(config, "num_cores", _ScheduleConfig.num_cores))
    if min(tile, cores) <= 0 or not 1 <= threads <= MAX_SIMT_THREADS:
        raise ValueError(f"Positive tile_size/num_cores and 1..{MAX_SIMT_THREADS} threads are required")
    return tile, threads, cores
