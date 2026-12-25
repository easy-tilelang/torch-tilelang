"""Compile kernel variants and execute static plans with Torch-owned tensors."""

from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from copy import copy
from functools import partial

import torch

from tilelang import tvm
from tvm import tirx

from .compile_stats import phase
from .debug import record
from .config import GraphConfig, _DeviceConfig, device_vector_cores
from .errors import UnsupportedGraphError, UnsupportedScheduleError
from .execution_plan import build_execution_plan
from .fx_ops import autocast_dtype, check_fp32_matmul, is_plain_reshape_source, is_plain_tensor
from .layout import (
    ASCEND_SCALAR_ROUNDING_ATTR, CPU_TRANSPOSE_OUTPUTS_ATTR, FP32_MATMUL_ATTR, NPU_AUTOCAST_ATTR, TRANSPOSE_VIEWS_ATTR,
    accepts_input_device, compute_device, input_layout_reason, input_offset_alignment, is_dense_transpose,
)
from .compat.tilelang import (
    compile_kernel as compile_scheduled_kernel,
    describe_kernel,
    resolve_graph_context as _resolve_graph_context,
    resolved_config as _resolved_config,
)


def _compile_kernel(func: tirx.PrimFunc, config: GraphConfig, *, alternatives=None) -> Callable:
    from .schedules.ascend.schedule import schedule_primfunc

    scheduled = schedule_primfunc(func, config, alternatives=alternatives)
    return _compile_scheduled(scheduled, config)


def _compile_scheduled(scheduled, config):
    symbol = scheduled.attrs.get("global_symbol", "main") if scheduled.attrs else "main"
    with phase(f"kernel {symbol}"):
        return compile_scheduled_kernel(scheduled, config)


class _KernelKey:
    """Hash once per request and compare IR structurally even on collisions."""

    def __init__(self, scope, func):
        self.scope = scope
        self.func = func
        self.digest = hash((scope, tvm.ir.structural_hash(func)))

    def __hash__(self):
        return self.digest

    def __eq__(self, other):
        return isinstance(other, _KernelKey) and self.scope == other.scope and tvm.ir.structural_equal(self.func, other.func)


def _reusable(future):
    # A failed submission may have been abandoned before assembly.
    return not future.done() or future.exception() is None


class KernelPool:
    """Reuse native kernels for one partition search, after layout specialization."""

    def __init__(self, device=None):
        self._vector_cores = device_vector_cores(device)
        self._entries = {}
        self._scheduled = {}
        self.submissions = 0
        self._alternatives = {}
        self._executor = None
        self._deferred = None
        self.hits = 0
        self.misses = 0

    @contextmanager
    def batch(self):
        """Only the owning thread schedules IR and updates the cache."""
        if self._executor is not None:
            yield
            return
        cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        with ThreadPoolExecutor(min(4, cpus), thread_name_prefix="tl-compile") as executor:
            self._executor = executor
            try:
                yield
            finally:
                self._executor = None

    def prepare_candidates(self, choices, build):
        """Share compilation across a round, isolating failures by choice."""
        results = {}
        pending = []
        with self.batch():
            for choice in choices:
                result = results[choice] = Future()
                self._deferred = []
                try:
                    trial = build(choice)
                except Exception as error:
                    result.set_exception(error)
                else:
                    pending.append((self._deferred, result, trial))
                finally:
                    self._deferred = None
        for callbacks, result, trial in pending:
            try:
                for finish in callbacks:
                    finish()
            except Exception as error:
                result.set_exception(error)
            else:
                result.set_result(trial)
        return results

    def assemble(self, finish):
        if self._deferred is None:
            finish()
        else:
            self._deferred.append(finish)

    def submit(self, func, config):
        from .schedules.ascend.schedule import schedule_primfunc

        if self._vector_cores is not None and type(config) is GraphConfig:
            config = _DeviceConfig(**vars(config), vector_cores=self._vector_cores)
        key = _KernelKey(config, func)
        entry = self._entries.get(key)
        if entry is not None and _reusable(entry[0]):
            self.hits += 1
            return partial(self._resolve, *entry)
        self.misses += 1
        alternatives = [] if isinstance(config, _DeviceConfig) else None
        if self._executor is None:
            kwargs = {} if alternatives is None else dict(alternatives=alternatives)
            future = Future()
            self.submissions += 1
            future.set_result(_compile_kernel(func, config, **kwargs))
        else:
            with phase("schedule"):
                scheduled = schedule_primfunc(func, config, alternatives=alternatives)
            future = self._submit_scheduled(scheduled, config)
        self._entries[key] = future, alternatives
        return partial(self._resolve, future, alternatives)

    def _submit_scheduled(self, scheduled, config):
        # Different tuning parameters can lower to the same kernel. Only the
        # target and scheduled IR are passed on to the TileLang compiler.
        key = _KernelKey(config.target, scheduled)
        future = self._scheduled.get(key)
        if future is not None and _reusable(future):
            return future
        self.submissions += 1
        future = self._executor.submit(_compile_scheduled, scheduled, config)
        self._scheduled[key] = future
        return future

    def _resolve(self, future, alternatives):
        kernel = future.result()
        if alternatives:
            self._alternatives[id(kernel)], = alternatives
        return kernel

    def compile(self, func, config):
        return self.submit(func, config)()

    def schedule_groups(self, runner):
        """All launches of one compiled kernel must use the same schedule."""
        groups = {}
        for position, kernel in enumerate(runner._launches):
            if id(kernel) in self._alternatives:
                groups.setdefault(id(kernel), []).append(position)
        return groups

    def alternative(self, runner, choices=None):
        """Rebind selected kernels without changing the graph or its ABI."""
        if not self._alternatives or not (choices or self.schedule_groups(runner)):
            return None

        def compile_variant(kernel, func):
            key = id(kernel)
            if key in self._alternatives and (choices is None or key in choices):
                return self.compile(func, self._alternatives[key])
            return kernel

        return runner.rebind(compile_variant)


def _record_input_stream(inputs, device):
    """Keep inputs alive on the consuming stream for either execution plan."""
    if device.type == "npu":
        stream = torch.npu.current_stream(device.index)
        for value in inputs:
            # Both plans admit only same-device tensors and CPU index vectors.
            if not value.is_cpu:
                value.record_stream(stream)


class NativeRunner:
    """Replay the pure, pre-rewrite FX region with the same partition ABI."""

    execution_backend = "torch"
    uses_native = True
    kernel_names: tuple[str, ...] = ()

    def __init__(self, reference, reshape_inputs, device):
        self.device = device
        self.forward = reference.forward
        self.reshape_inputs = reshape_inputs

    @property
    def kernel_count(self):
        # Unknown until the same capture as the competing plan succeeds.
        return len(self.kernel_names) or None

    def __call__(self, *args):
        _record_input_stream(args, self.device)
        return self.forward(*args)


class TorchGraphRunner:
    """Execute precompiled kernels and explicit Torch storage-sharing views.

    Compilation is eager when constructing the runner. Runtime failures from a
    kernel are propagated; the executor never retries after a device error.
    """

    def __init__(self, mod: tvm.IRModule, config: GraphConfig, kernel_compiler: Callable | None = None,
                 *, native_compiler: Callable | None = None, pool=None):
        self.mod = mod
        # An injected compiler can run on builds without Ascend support.
        self._requires_npu = kernel_compiler is None
        self.backend_context = _resolve_graph_context(config) if self._requires_npu else None
        self.config = _resolved_config(config, self.backend_context) if self.backend_context is not None else config
        self._plan = plan = build_execution_plan(mod, native=self._requires_npu)
        self.main = mod["main"]
        self.input_specs = plan.input_specs
        self._input_layouts = plan.input_layouts
        self.input_alignments = tuple(layout.alignment for layout in plan.input_layouts)
        self.has_transposed_inputs = any(layout.transposed for layout in plan.input_layouts)
        self.reshape_inputs = plan.reshape_inputs
        self.has_reduction = plan.has_reduction
        self.output_reductions = plan.output_reductions
        self.constants = plan.constants
        self.output_specs = plan.output_specs
        self._execution_plan = plan.steps
        self._num_slots = len(plan.steps) + len(self.input_specs)
        self._result_slot = plan.result_slot
        attrs = self.main.attrs if self.main.attrs is not None else {}
        self.has_transpose_views = bool(attrs.get(TRANSPOSE_VIEWS_ATTR))
        self._requires_ascend_scalar_rounding = bool(attrs.get(ASCEND_SCALAR_ROUNDING_ATTR))
        self._npu_autocast = attrs.get(NPU_AUTOCAST_ATTR)
        self.requires_fp32_matmul = bool(attrs.get(FP32_MATMUL_ATTR))
        self._uses_cpu_output_layout = not self._requires_npu and CPU_TRANSPOSE_OUTPUTS_ATTR in attrs
        self._requires_compact_inputs = any(self.input_alignments) or self.has_transposed_inputs or self.has_transpose_views
        self.kernel_count = len(plan.launches)
        if pool is None:
            compiler = kernel_compiler if kernel_compiler is not None else native_compiler or _compile_kernel
            self._bind(lambda key: compiler(plan.functions[key], self.config))
        else:
            pending = self._submit(pool)
            pool.assemble(lambda: self._bind(lambda key: pending[key]()))

    def _submit(self, pool):
        """Collect target rejections in one pass over layout-specialized functions."""
        pending, rejected = {}, {}
        for key, func in self._plan.functions.items():
            with self._compiling(key):
                try:
                    pending[key] = pool.submit(func, self.config)
                except UnsupportedScheduleError as error:
                    rejected[key.name] = str(error)
        if rejected:
            reason = ", ".join(f"{name}: {error}" for name, error in rejected.items())
            self._report_binding(failed=", ".join(rejected), error=reason)
            raise UnsupportedScheduleError(reason, symbols=rejected)
        return pending

    def rebind(self, select):
        """Create a schedule trial with the same plan and an independent kernel table."""
        trial = copy(self)
        trial._bind(lambda key: select(self.kernels[key.label], self._plan.functions[key]))
        return trial

    def _report_binding(self, **fields):
        for _, expr in self._plan.launches:
            record("launch", self, expr)
        record("candidate", self, **fields)

    @contextmanager
    def _compiling(self, key):
        try:
            yield
        except Exception as exc:
            self._report_binding(failed=key.name, error=f"{type(exc).__name__}: {exc}")
            raise

    def _bind(self, resolve):
        """Bind all variants, keeping repeated launches in graph order."""
        compiled = {}
        self.kernels = {}
        self._kernel_reports = None
        for key in self._plan.functions:
            with self._compiling(key):
                kernel = resolve(key)
                actual = getattr(kernel, "backend_context", None)
                if actual is not None:
                    if self.backend_context is not None and actual.module.name != self.target_backend:
                        raise UnsupportedGraphError(
                            f"Expected graph target {self.target_backend!r}, got {actual.module.name!r} for kernel {key.name!r}"
                        )
                    self.backend_context = actual
                compiled[key] = self.kernels[key.label] = kernel
        self._launches = tuple(compiled[key] for key, _ in self._plan.launches)
        self._report_binding()

    @property
    def target_backend(self) -> str | None:
        return self.backend_context.module.name if self.backend_context is not None else None

    @property
    def execution_backend(self) -> str | None:
        return self.backend_context.execution_backend.name if self.backend_context is not None else None

    @property
    def kernel_reports(self):
        """Read ABI metadata only when the backend reports the selected plan."""
        if self._kernel_reports is None:
            self._kernel_reports = tuple(report for kernel in self._launches if (report := describe_kernel(kernel)) is not None)
        return self._kernel_reports

    def check_context(self, args, device=None) -> torch.device:
        """Check view dispatch before device discovery can read tensor metadata."""
        if self.reshape_inputs and any(not is_plain_reshape_source(args[i]) for i in self.reshape_inputs):
            raise UnsupportedGraphError("Reshape views require standard tensor dispatch")
        if device is None:
            device = compute_device(args)
        if self._requires_npu and device.type != "npu":
            raise UnsupportedGraphError("Native Ascend graph execution requires NPU tensors")
        if self._uses_cpu_output_layout and device.type == "npu":
            raise UnsupportedGraphError("This injected runner uses CPU-specific output layouts")
        if self._requires_ascend_scalar_rounding and device.type != "npu":
            raise UnsupportedGraphError("Mixed-dtype arithmetic with a zero-dimensional tensor uses Ascend-specific rounding")
        if self.requires_fp32_matmul:
            check_fp32_matmul(device)
        if self._npu_autocast is not None and device.type == "npu":
            amp_dtype = autocast_dtype(device)
            if amp_dtype is not None and str(amp_dtype).removeprefix("torch.") != self._npu_autocast:
                raise UnsupportedGraphError(f"This graph is incompatible with NPU autocast to {amp_dtype}")
        return device

    def __call__(self, *args):
        linear_storage_by_id = {}
        if len(args) != len(self.input_specs):
            raise ValueError(f"Graph expects {len(self.input_specs)} inputs, got {len(args)}")
        if not args:
            raise UnsupportedGraphError("Graph execution requires at least one tensor input")
        if self.has_transpose_views and not all(is_plain_tensor(value) for value in args):
            raise ValueError("Transpose views require graph inputs with standard tensor dispatch")
        if not isinstance(args[0], torch.Tensor):
            raise ValueError("Graph inputs must be tensors")
        device = self.check_context(args)
        for value, spec, layout in zip(args, self.input_specs, self._input_layouts):
            if (
                not isinstance(value, torch.Tensor)
                or not accepts_input_device(value, device)
                or tuple(value.shape) != spec.shape
                or value.dtype != spec.dtype
                or (layout.transposed and not is_dense_transpose(value))
                or input_layout_reason(
                    value, allow_storage_offset=bool(layout.alignment), require_compact_strides=self._requires_compact_inputs,
                    allow_transpose=layout.transposed, linear_storage_by_id=linear_storage_by_id,
                ) is not None
                # A scalar specialization can read either pointer alignment.
                or (layout.alignment != 1 and input_offset_alignment(value) != layout.alignment)
                or (value.requires_grad and torch.is_grad_enabled())
            ):
                raise ValueError("Graph input does not match its compiled shape, dtype, device, or layout")
        return self._execute_validated(args, device)

    def _execute_validated(self, args, device):
        """Run after direct validation or an exact partition plan match.

        The partition checks the current call's tensor metadata, storage and
        dispatch. Stream ownership and value-dependent work remain per call.
        """
        values = list(args) + [None] * (self._num_slots - len(args))

        # The existing kernel adapter supplies Torch's current NPU stream to
        # TVM-FFI. Keep raw Torch tensors at this boundary instead of wrapping
        # them in TVM tensors, which would bypass that exchange hook.
        context = torch.npu.device(device.index) if device.type == "npu" else torch.device(device)
        with context:
            _record_input_stream(args, device)
            launches = self._launches
            for destination, execute, releases in self._execution_plan:
                values[destination] = execute(values, device, launches)
                for slot in releases:
                    values[slot] = None
            return values[self._result_slot]


def build_runner(
    mod: tvm.IRModule,
    config: GraphConfig | None = None,
    *,
    kernel_compiler: Callable[[tirx.PrimFunc, GraphConfig], Callable] | None = None,
    kernel_pool: KernelPool | None = None,
) -> TorchGraphRunner:
    """Compile a legalized Relax graph for Torch-owned tensor execution.

    For graphs imported from CPU examples, the native compiler selects Ascend
    output layouts. An injected compiler selects the CPU reference layouts and
    can execute on NPU when the layout contracts agree. Graphs with
    Ascend-specific mixed scalar rounding require NPU inputs at execution.
    """
    config = config or GraphConfig()
    if kernel_pool is None or kernel_compiler is not None:
        return TorchGraphRunner(mod, config, kernel_compiler)
    with kernel_pool.batch():
        return TorchGraphRunner(mod, config, pool=kernel_pool)
