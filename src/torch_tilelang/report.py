"""User-visible observations. Decisions are recorded only after validation."""

from __future__ import annotations

from dataclasses import dataclass, field
import operator

import torch
from torch import fx

from .compat.tilelang import KernelReport
from .selection import FusionDecision


def target_name(n, *, compiled=False):
    """Preserve the public report vocabulary independently of FX lowering."""
    if (n.op == "call_method" and n.target in ("view", "reshape")) or n.target is torch.reshape:
        return "torch_tilelang.fx_ops.reshape_contiguous"
    if compiled and n.target is operator.getitem and isinstance(n.args[1], tuple) and len(n.args[1]) == 3:
        return "torch_tilelang.fx_ops.paired_index"
    if isinstance(n.target, str):
        return n.target
    if hasattr(n.target, "_schema"):
        return str(n.target)
    if getattr(n.target, "__module__", None) and hasattr(n.target, "__qualname__"):
        return f"{n.target.__module__}.{n.target.__qualname__}"
    return fx.node._get_qualified_name(n.target)


@dataclass(frozen=True)
class NativeNodeReport:
    name: str
    target: str
    reason: str


@dataclass
class PartitionReport:
    name: str
    compiled: bool = False
    kernel_count: int = 0
    compiled_calls: int = 0
    native_calls: int = 0
    fallback_calls: int = 0
    fallback_reason: str | None = None
    fusion_decision: FusionDecision | None = None
    backend_decision: FusionDecision | None = None
    target_backend: str | None = None
    execution_backend: str | None = None
    node_names: tuple[str, ...] = ()
    targets: tuple[str, ...] = ()
    kernels: tuple[KernelReport, ...] = ()

    def record(self, result=None, error=None):
        self.fallback_reason = str(error) if error else None
        self.compiled = result is not None and not result.native
        self.fusion_decision = result.decision if result else None
        self.backend_decision = result.comparison if result else None
        self.kernels = result.runner.kernel_reports if self.compiled else ()
        if self.compiled:
            self.compiled_calls += 1
            self.execution_backend = result.runner.execution_backend
            self.kernel_count = result.runner.kernel_count
        elif result:
            self.native_calls += 1
            self.execution_backend = "torch"
            self.kernel_count = len(result.native_names)
        else:
            self.fallback_calls += 1
            self.execution_backend = None
            self.kernel_count = 0


@dataclass
class GraphReport:
    partitions: list[PartitionReport] = field(default_factory=list)
    fallback_reason: str | None = None
    native_nodes: list[NativeNodeReport] = field(default_factory=list)
    debug_report_path: str | None = None
