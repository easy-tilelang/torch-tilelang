"""Facts shared by FX planning and Ascend partition import."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import torch
from torch import fx

from ..errors import UnsupportedGraphError
from ..ops.matching import FLOAT_DTYPES


class SupportStatus(Enum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class CapabilityResult:
    status: SupportStatus
    reason: str | None = None


@dataclass(frozen=True)
class TensorSpec:
    """Logical tensor facts. Only concrete Torch operands can prove physical storage."""

    shape: tuple[int, ...]
    dtype: str
    device: torch.device | None = None

    @property
    def ndim(self):
        return len(self.shape)

    @classmethod
    def from_tensor(cls, value, device):
        if any(type(dim) is not int for dim in value.shape):
            raise UnsupportedGraphError("symbolic tensor dimensions are outside the static capability set")
        return cls(tuple(value.shape), str(value.dtype).removeprefix("torch."), device)

    def requires_transfer(self, device):
        # An unknown device or an unspecified index cannot prove a transfer.
        source = self.device
        return source is not None and device is not None and (
            source.type != device.type or source.index is not None and device.index is not None and source.index != device.index
        )


@dataclass(frozen=True)
class Call:
    node: fx.Node
    name: str
    module: torch.nn.Module | None
    # Look up bound FX operands by identity. The same value can fill several roles.
    inputs: dict[fx.Node, TensorSpec | None]
    output: TensorSpec | None = None

    def check_floating(self):
        for spec in (*self.inputs.values(), self.output):
            if spec is not None and spec.dtype not in FLOAT_DTYPES:
                return f"{self.name} requires floating point tensors, got {spec.dtype}"
        return None

    def check_shapes(self):
        for spec in (*self.inputs.values(), self.output):
            if spec is not None and any(extent <= 0 for extent in spec.shape):
                return f"{self.name} requires positive static dimensions"
        return None
