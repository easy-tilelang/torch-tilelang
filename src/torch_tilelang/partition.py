"""Guard and reuse measured plans for one ordered FX partition."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
import threading

import torch
from torch import fx

from . import optimizer
from .compat import profiler
from .compat.tilelang import KernelReport
from .config import GraphConfig
from .debug import DebugSession, record
from .fx_ops import CAST_METHODS, autocast_dtype, cast_args, is_plain_reshape_source, npu_matmul_mode, reshape_contiguous
from .fx_reference import requires_native_dispatch
from .layout import _linear_storage_for_call, compute_device, input_offset_alignment, make_input_guard


@dataclass
class PartitionReport:
    """Compiled calls use a validated plan, which may have no kernel launches."""

    name: str
    compiled: bool = False
    kernel_count: int = 0
    compiled_calls: int = 0
    native_calls: int = 0
    fallback_calls: int = 0
    fallback_reason: str | None = None
    fusion_decision: object | None = None
    backend_decision: object | None = None
    target_backend: str | None = None
    execution_backend: str | None = None
    node_names: tuple[str, ...] = ()
    targets: tuple[str, ...] = ()
    kernels: tuple[KernelReport, ...] = ()

    def publish(self, plan, target):
        runner = plan.runner
        self.kernel_count = getattr(runner, "kernel_count", 0)
        self.backend_decision = getattr(runner, "backend_decision", None)
        self.compiled = plan.fallback_reason is None and not getattr(runner, "uses_native", False)
        self.kernels = getattr(runner, "kernel_reports", ())
        self.fallback_reason = plan.fallback_reason
        self.fusion_decision = getattr(runner, "fusion_decision", None)
        self.target_backend = getattr(runner, "target_backend", None) or target
        self.execution_backend = getattr(runner, "execution_backend", None)


def _view_dependencies(graph):
    """Find partition inputs whose view methods can affect dispatch."""
    views = set()
    for node in reversed(graph.nodes):
        if node.target is reshape_contiguous:
            views.add(node.args[0])
        elif node in views and node.op == "call_method" and node.target in CAST_METHODS:
            # Only the receiver can supply the shape or alias the result.
            views.add(cast_args(node).input)
    inputs = (node for node in graph.nodes if node.op == "placeholder")
    return frozenset(i for i, node in enumerate(inputs) if node in views)


@dataclass(frozen=True, slots=True)
class _Signature:
    device: torch.device | None
    grad_enabled: bool
    autocast: torch.dtype | None
    tensors: tuple


def input_signature(args, *, view_inputs=(), previous=None):
    """Check dispatch before any tensor access, even on the most recent plan."""
    if requires_native_dispatch(args, view_inputs=view_inputs):
        return None
    device = compute_device(args)
    grad, amp = torch.is_grad_enabled(), autocast_dtype(device)
    if (previous is not None and previous.input_guard is not None
            and grad == previous.signature.grad_enabled and amp == previous.signature.autocast
            and previous.input_guard(args)):
        return previous.signature

    tensors = []
    storage = {}
    for value in args:
        layout = value.layout
        if layout == torch.strided:
            layout = (tuple(value.stride()), value.storage_offset() != 0, input_offset_alignment(value),
                      _linear_storage_for_call(value, storage))
        tensors.append((tuple(value.shape), value.dtype, value.device, layout, value.is_neg(), value.requires_grad))
    return _Signature(device, grad, amp, tuple(tensors))


@dataclass(slots=True)
class _Plan:
    signature: _Signature | None
    runner: Callable
    fallback_reason: str | None
    matmul_mode: str | None = None
    reshape_dispatch: tuple[tuple[int, bool], ...] = ()
    input_guard: Callable | None = None
    retry_interval: int = 0
    remaining: int = 0

    @classmethod
    def bind(cls, signature, prepared, args, previous):
        runner, reason, mode = prepared
        if signature is None:
            return cls(None, runner, reason)
        if reason is None:
            dispatch = tuple((i, True) for i in runner.reshape_inputs)
        else:
            # Recheck import once an override that blocked it disappears.
            dispatch = tuple((i, False) for i, value in enumerate(args) if not is_plain_reshape_source(value))
        guard = make_input_guard(args) if reason is None else None
        delay = 0
        if getattr(runner, "measurement_pending", False) and signature.device.type == "npu":
            delay = 1 if previous is None else min(2 * previous.retry_interval, 32)
        return cls(signature, runner, reason, mode, dispatch, guard, retry_interval=delay, remaining=max(0, delay - 1))

    def retry_due(self):
        if not self.retry_interval:
            return False
        if self.remaining:
            self.remaining -= 1
            return False
        # Leave the retry due throughout an external profiling session.
        return not profiler.profiling_active()


class CompiledPartition(torch.nn.Module):
    """Publish complete plans under the lock, then run on the caller's stream."""

    _PLAN_LIMIT = 16

    def __init__(self, original: fx.GraphModule, config: GraphConfig, report: PartitionReport, *, reference=None):
        super().__init__()
        self.original = original
        self.reference = original if reference is None else reference
        self.config = config
        self.report = report
        self._view_inputs = _view_dependencies(original.graph)
        self._plans: list[_Plan] = []
        self._reported_plan = None
        self._target_backend = report.target_backend
        self.debug_session: DebugSession | None = None
        self._compile_lock = threading.Lock()

    def _prepare(self, args, signature, previous=None):
        session = self.debug_session
        debug = session is not None and not session.closed
        with session.capture(self.report.name, args) if debug else nullcontext():
            if signature is None:
                result = optimizer.PreparedPartition(self.reference.forward, "Custom tensor dispatch requires native Torch")
            else:
                result = optimizer.prepare_partition(self.original, self.reference, args, self.config, debug=debug)
            if debug:
                runner = result.runner
                record("event", "final", fallback=result.fallback_reason, execution=getattr(runner, "execution_backend", None),
                       decision=getattr(runner, "backend_decision", None) or getattr(runner, "fusion_decision", None))
                record("finish", runner)
                if result.fallback_reason is None:
                    session.benchmark(self.reference, runner, args)
        return _Plan.bind(signature, result, args, previous)

    def _select_plan(self, signature, args):
        if signature is None:
            # Python overrides cannot be keyed by tensor metadata.
            return self._prepare(args, None), False
        mode = None
        for index, plan in enumerate(self._plans):
            if plan.signature != signature:
                continue
            if plan.matmul_mode is not None:
                if mode is None:
                    mode = npu_matmul_mode(signature.device)
                if mode != plan.matmul_mode:
                    continue
            if plan.reshape_dispatch and any(is_plain_reshape_source(args[i]) != plain for i, plain in plan.reshape_dispatch):
                continue
            if not plan.retry_due():
                if index:
                    self._plans.insert(0, self._plans.pop(index))
                return plan, True
            # A failed rebuild cannot evict the last validated plan.
            fresh = self._prepare(args, signature, plan)
            self._plans.pop(index)
            break
        else:
            fresh = self._prepare(args, signature)
        self._plans.insert(0, fresh)
        if len(self._plans) > self._PLAN_LIMIT:
            self._plans.pop()
        return fresh, False

    def forward(self, *args):
        signature = input_signature(args, view_inputs=self._view_inputs, previous=self._reported_plan)
        with self._compile_lock:
            plan, cached = self._select_plan(signature, args)
            if plan is not self._reported_plan:
                self.report.publish(plan, self._target_backend)
                self._reported_plan = plan
            if self.report.compiled:
                self.report.compiled_calls += 1
            elif self.report.fallback_reason is None:
                self.report.native_calls += 1
            else:
                self.report.fallback_calls += 1
        if cached:
            execute = getattr(plan.runner, "_execute_validated", None)
            if execute is not None:
                return execute(args, signature.device)
        return plan.runner(*args)
