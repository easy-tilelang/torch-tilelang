"""Torch Dynamo entry point for the TileLang graph compiler."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, field, replace
import logging
import operator
import threading

import torch
from torch import fx
from torch._guards import CompileContext
from torch.fx._lazy_graph_module import _LazyGraphModule

from .capabilities.inference import discard_unreliable_cast_metadata
from .capabilities.registry import MODULES
from .capabilities.views import is_dtype_query
from .compat import profiler
from .compat.tilelang import KernelReport, resolve_graph_context, resolved_config
from .compile_stats import phase
from .config import GraphConfig
from .debug import DebugSession, record, report_timing
from .frontend import UnsupportedGraphError, _has_forward_hooks, import_partition, validate_inputs
from .fx_embedding_bag import BAG_SUM_TARGETS, materialize_embedding_bag_outputs as _materialize_embedding_bag_outputs
from .fx_ops import (
    CAST_METHODS, UnsupportedMatmulMode, autocast_dtype, cast_args, has_global_forward_hooks, is_plain_module,
    is_plain_reshape_source, is_plain_tensor, npu_matmul_mode, paired_index, paired_index_args, rms_norm_argument_reason,
    reshape_contiguous, transpose_view_input,
)
from .fx_reference import PLAIN_TENSORS, PartitionSources, can_profile_reference, has_dispatch_mode, requires_native_dispatch
from .fx_views import materialize_views, rewrite_bmm_transposes
from .layout import _linear_storage_for_call, compute_device, input_offset_alignment
from .ordered import NativeNodeReport, partition_in_order
from .runtime import KernelPool, build_runner

logger = logging.getLogger(__name__)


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


@dataclass
class GraphReport:
    partitions: list[PartitionReport] = field(default_factory=list)
    fallback_reason: str | None = None
    native_nodes: list[NativeNodeReport] = field(default_factory=list)
    debug_report_path: str | None = None


def _expand_rms_norm_modules(gm):
    # A weight read in the outer graph remains live when the user replaces a
    # Parameter. Importing it as a Relax constant would freeze the first value.
    for node in gm.graph.nodes:
        if node.op != "call_module":
            continue
        module = gm.get_submodule(node.target)
        if not is_plain_module(module, torch.nn.RMSNorm) or rms_norm_argument_reason(module.normalized_shape, module.eps) is not None:
            continue
        value = node.args[0] if node.args else node.kwargs["x"]
        weight = None
        if module.weight is not None:
            with gm.graph.inserting_before(node):
                weight = gm.graph.get_attr(f"{node.target}.weight")
        node.op = "call_function"
        node.target = torch.rms_norm
        node.args = (value, module.normalized_shape, weight, module.eps)
        node.kwargs = {}


def _view_dependencies(graph):
    """Track explicit views for dispatch, and which can change an indexed read."""
    views, access_views, operands = set(), set(), set()
    for node in reversed(graph.nodes):
        if node.op == "call_method" and node.target in CAST_METHODS and (node in views or node in operands):
            # Only the receiver can supply the shape or alias the result.
            source = cast_args(node).input
            for dependencies in (views, access_views, operands):
                if node in dependencies:
                    dependencies.add(source)
        elif node.target in (paired_index, *BAG_SUM_TARGETS) or (node in operands and not is_dtype_query(node)):
            operands.update(node.all_input_nodes)
        if node.target is reshape_contiguous:
            views.add(node.args[0])
            if node in operands:
                access_views.add(node.args[0])

    inputs = [node for node in graph.nodes if node.op == "placeholder"]

    def positions(nodes):
        return frozenset(i for i, node in enumerate(inputs) if node in nodes)

    # An access without views still needs checks for custom dispatch modes.
    return positions(views), positions(access_views) if operands else None


def _signature(args, *, transpose_views=False, linear_storage_by_id=None):
    if transpose_views and not all(is_plain_tensor(value) for value in args):
        # Unsupported tensor subclasses can override even shape/stride queries.
        return ("unsupported matrix transpose operand", tuple(type(value) for value in args))
    result = [torch.is_grad_enabled(), autocast_dtype(compute_device(args))]
    for value in args:
        if isinstance(value, torch.Tensor):
            layout = value.layout
            if layout == torch.strided:
                # Kernels receive the logical data_ptr. Moving a slice within
                # the same alignment class leaves its address arithmetic valid.
                layout = (
                    tuple(value.stride()), value.storage_offset() != 0, input_offset_alignment(value),
                    _linear_storage_for_call(value, linear_storage_by_id),
                )
            result.append((tuple(value.shape), value.dtype, value.device, layout, value.is_neg(), value.requires_grad))
        else:
            result.append((type(value), repr(value)))
    return tuple(result)


def _build_fusion_runner(mod, config, pool):
    from .fusion import linear_relu_candidate, make_fusion_candidate

    try:
        fused = make_fusion_candidate(mod)
        if fused is mod:
            return None, None
        return build_runner(fused, config, kernel_pool=pool), None
    except Exception as error:
        # A different producer (e.g. a reduction) can block whole-partition
        # fusion even though all the GEMM epilogues are schedulable.
        record("event", "FuseOps + FuseTIR", error=f"{type(error).__name__}: {error}")
        logger.debug("Full fusion failed, checking Linear + ReLU pairs", exc_info=True)
        targeted = linear_relu_candidate(mod)
        if targeted is None:
            raise
        return build_runner(targeted, config, kernel_pool=pool), f"{type(error).__name__}: {error}"


class _CompiledPartition(torch.nn.Module):
    _PLAN_LIMIT = 16

    @dataclass(slots=True)
    class _Plan:
        signature: tuple | None
        runner: Callable
        fallback_reason: str | None
        matmul_mode: str | None = None
        reshape_dispatch: tuple[tuple[int, bool], ...] = ()
        retry_interval: int = 0
        remaining: int = 0

        def retry_due(self):
            if not self.retry_interval:
                return False
            if self.remaining:
                self.remaining -= 1
                return False
            # An external session can span many matching calls. Leave the
            # retry due so the first call after it ends can measure again.
            return not profiler.profiling_active()

    def __init__(self, original: fx.GraphModule, config: GraphConfig, report: PartitionReport, *, reference=None):
        super().__init__()
        self.original = original
        self.reference = original if reference is None else reference
        self.config = config
        self.report = report
        self._has_transpose_views = any(transpose_view_input(node) is not None for node in original.graph.nodes)
        self._view_inputs, self._access_view_inputs = _view_dependencies(original.graph)
        self._plans: list[_CompiledPartition._Plan] = []
        self._reported_plan = None
        self._target_backend = report.target_backend
        self.debug_session: DebugSession | None = None
        self._compile_lock = threading.Lock()

    def _prepare_dispatch(self, args):
        from .guards import check_native_guards, guard_native_accesses

        reason = "Custom tensor dispatch requires native Torch"
        reference = self.reference.forward
        if self._access_view_inputs is None:
            return reference, reason, None
        # A custom view may change the index values or the table dimensions.
        if (has_dispatch_mode() or any(type(value) not in PLAIN_TENSORS for value in args)
                or any(not is_plain_reshape_source(args[i]) for i in self._access_view_inputs)):
            return guard_native_accesses(reference), reason, None
        # Preserve early bounds errors before unrelated user side effects.
        with torch.no_grad():
            try:
                with phase("import"):
                    mod = import_partition(self.original, args, require_npu=True)
            except UnsupportedGraphError as error:
                return reference, str(error), None
            check_native_guards(mod, args)
        return reference, reason, None

    def _prepare(self, args):
        from .fusion import compare_native, validate_runner

        # A supported FX region can still receive an unsupported runtime layout
        # or matmul mode. A capability rejection is distinct from a timing win.
        try:
            with phase("import"):
                mod = import_partition(self.original, args, require_npu=True)
        except UnsupportedGraphError as error:
            mode = error.mode if isinstance(error, UnsupportedMatmulMode) else None
            return self.reference.forward, str(error), mode

        device = compute_device(args)
        pool = KernelPool(device)
        with phase("baseline", pool):
            baseline = build_runner(mod, self.config, kernel_pool=pool)
        try:
            baseline._check_device(device)
            baseline._check_reshape_inputs(args)
        except UnsupportedGraphError as error:
            return self.reference.forward, str(error), None
        validate_runner(baseline, self.reference, args)
        record("event", "baseline", runner=baseline, validation="passed", kernels=baseline.kernel_count)
        mode = "FP32" if baseline.requires_fp32_matmul else None
        if not baseline.kernel_count:
            # DCE can leave only aliases, views and input guards. Run those
            # instructions on every call, with no fusion or timing to do.
            return baseline, None, mode
        # An unguarded single launch can compare its schedules with Torch
        # directly. Rewrites with index checks must retain those guards.
        native = (self.config.compare_native and device.type == "npu"
                  and not baseline.has_runtime_guards and can_profile_reference(args))
        joint = native and baseline.kernel_count == 1
        runner = self._optimize(mod, baseline, args, pool, joint)
        if native and not runner.has_runtime_guards:
            compare_native(runner, self.reference, args, device, pool=pool if joint and runner.runner is baseline else None)
        if self.debug_session is not None and not self.debug_session.closed:
            report_timing(baseline, getattr(runner, "runner", runner), args)
        return runner, None, mode

    def _optimize(self, mod, baseline, args, pool, joint):
        from .candidates import profile_rewrites

        with phase("initial fusion", pool):
            comparison = self._initial_fusion(mod, baseline, args, pool)
        if not joint:
            with phase("schedule alternatives", pool):
                comparison.add_schedules(pool, self.reference, args)
        with phase("rewrites", pool):
            return profile_rewrites(self.original, comparison.selected, args, self.config, reference=self.reference,
                                    pool=pool, comparison=comparison)

    def _initial_fusion(self, mod, baseline, args, pool):
        """Only the generic fusion pass needs multiple kernels. FX rewrites decide separately."""
        from .fusion import FusionDecision, GraphValidationError, KernelComparison, SelectedRunner, validate_runner

        if baseline.kernel_count < 2:
            return KernelComparison(SelectedRunner(baseline, FusionDecision(False, "no kernels to combine")))

        candidate = None
        try:
            candidate, full_failure = _build_fusion_runner(mod, self.config, pool)
        except Exception as error:
            record("event", "fusion compilation", error=f"{type(error).__name__}: {error}")
            logger.debug("Ascend fusion candidate compilation failed", exc_info=True)
            selected = SelectedRunner(baseline, FusionDecision(False, f"candidate compilation failed: {type(error).__name__}: {error}"))
        else:
            if candidate is None:
                return KernelComparison(SelectedRunner(baseline, FusionDecision(False, "no fusion groups")))
            selected = SelectedRunner(baseline, FusionDecision(False, "baseline"))
            try:
                validate_runner(candidate, self.reference, args)
            except GraphValidationError as error:
                selected.fusion_decision = FusionDecision(False, str(error))
            else:
                return KernelComparison(selected, candidate, full_failure)
        record("event", "initial fusion", runner=candidate, decision=selected.fusion_decision)
        return KernelComparison(selected)

    def _new_plan(self, signature, args):
        prepare = self._prepare_dispatch if signature is None else self._prepare
        if self.debug_session is None or self.debug_session.closed:
            runner, reason, mode = prepare(args)
        else:
            with self.debug_session.capture(self.report.name, args):
                runner, reason, mode = prepare(args)
                record("event", "final", fallback=reason, execution=getattr(runner, "execution_backend", None),
                       decision=getattr(runner, "backend_decision", None) or getattr(runner, "fusion_decision", None))
                record("finish", runner)
                if reason is None:
                    self.debug_session.benchmark(self.reference, runner, args)
        if reason is None:
            dispatch = tuple((i, True) for i in runner.reshape_inputs)
        else:
            # Import can reject an override before a plan exists. Retry
            # when standard dispatch is restored on any such input.
            dispatch = tuple((i, False) for i, value in enumerate(args) if not is_plain_reshape_source(value))
        pending = getattr(runner, "measurement_pending", False) and compute_device(args).type == "npu"
        return self._Plan(signature, runner, reason, mode, dispatch, retry_interval=int(pending))

    def _select_plan(self, signature, args):
        if signature is None:
            # Two tensors with identical layouts may run different Python code.
            return self._new_plan(None, args), False
        # Guards depend on the actual lowering. Check only the inputs and
        # precision settings used by a matching plan, most recent first.
        mode = None
        for index, plan in enumerate(self._plans):
            if plan.signature != signature:
                continue
            if plan.matmul_mode is not None:
                if mode is None:
                    mode = npu_matmul_mode(compute_device(args))
                if mode != plan.matmul_mode:
                    continue
            if plan.reshape_dispatch and any(is_plain_reshape_source(args[i]) != plain for i, plain in plan.reshape_dispatch):
                continue
            if plan.retry_due():
                # Retry on the next matching call. Repeated failures back
                # off per signature. A real compile error leaves the old plan intact.
                fresh = self._new_plan(signature, args)
                if fresh.retry_interval:
                    fresh.retry_interval = min(2 * plan.retry_interval, 32)
                    fresh.remaining = fresh.retry_interval - 1
                self._plans.pop(index)
                self._plans.insert(0, fresh)
                return fresh, False
            if index:
                self._plans.insert(0, self._plans.pop(index))
            return plan, True

        # Publish only after successful preparation so a failed signature
        # cannot evict another entry or overwrite the last successful report.
        plan = self._new_plan(signature, args)
        self._plans.insert(0, plan)
        if len(self._plans) > self._PLAN_LIMIT:
            self._plans.pop()
        return plan, False

    def _publish_plan(self, plan):
        runner = plan.runner
        self.report.kernel_count = getattr(runner, "kernel_count", 0)
        self.report.backend_decision = getattr(runner, "backend_decision", None)
        self.report.compiled = plan.fallback_reason is None and not getattr(runner, "uses_native", False)
        self.report.kernels = getattr(runner, "kernel_reports", ())
        self.report.fallback_reason = plan.fallback_reason
        self.report.fusion_decision = getattr(runner, "fusion_decision", None)
        self.report.target_backend = getattr(runner, "target_backend", None) or self._target_backend
        self.report.execution_backend = getattr(runner, "execution_backend", None)
        self._reported_plan = plan

    def forward(self, *args):
        linear_storage_by_id = {}
        signature = None if requires_native_dispatch(args, view_inputs=self._view_inputs) else _signature(
            args, transpose_views=self._has_transpose_views, linear_storage_by_id=linear_storage_by_id
        )
        with self._compile_lock:
            plan, cached = self._select_plan(signature, args)
            if plan is not self._reported_plan:
                self._publish_plan(plan)
            if self.report.compiled:
                self.report.compiled_calls += 1
            elif self.report.fallback_reason is None:
                self.report.native_calls += 1
            else:
                self.report.fallback_calls += 1
        if cached:
            run_with_storage_formats = getattr(plan.runner, "_run_with_storage_formats", None)
            if run_with_storage_formats is not None:
                return run_with_storage_formats(args, linear_storage_by_id)
        return plan.runner(*args)


def _fallback(original: Callable, reason: str, report: GraphReport | None = None):
    report = report if report is not None else GraphReport()
    report.fallback_reason = reason

    def run(*args):
        return original(*args)

    run.graph_report = report
    return run


def _normalize_paired_indexing(gm: fx.GraphModule) -> None:
    # Expose the three independent tensor operands of a paired gather.
    changed = False
    for node in gm.graph.nodes:
        if node.target is operator.getitem and (args := paired_index_args(node)) is not None:
            node.target, node.args = paired_index, args
            changed = True
    if changed:
        gm.graph.lint()
        gm.recompile()


def _module_options(module):
    """Only options baked into the partition, leaving live tensor reads alone."""
    if not is_plain_module(module, *MODULES, torch.nn.RMSNorm):
        return None
    if type(module) is torch.nn.ReLU:
        return (module.inplace,)
    if type(module) is torch.nn.Softmax:
        return (module.dim,)
    if type(module) is torch.nn.GELU:
        return (module.approximate,)
    return (tuple(module.normalized_shape), module.eps, module.weight is not None)


def _manual_graph_guard(gm):
    # A manually supplied GraphModule has no Dynamo guards. GraphModule's
    # structural copy retains the original objects, not subsequent rebindings.
    bindings = []
    for target in dict.fromkeys(n.target for n in gm.graph.nodes if n.op in ("get_attr", "call_module")):
        read = operator.attrgetter(target)
        original = read(gm)
        bindings.append((read, original, _module_options(original)))

    def changed():
        if _has_forward_hooks(gm):
            return "Graph contains forward hooks"
        for read, original, options in bindings:
            if read(gm) is not original or _module_options(original) != options:
                return "FX graph binding or module options changed"
        return None

    return changed


def make_backend(config: GraphConfig | None = None) -> Callable:
    """Create a Dynamo backend with an immutable compilation configuration."""
    def backend(gm: fx.GraphModule, example_inputs, **kwargs):
        options = kwargs.pop("options", None) or {}
        if kwargs:
            raise ValueError(f"Unsupported graph backend arguments: {sorted(kwargs)}")
        # Resolve environment defaults when Dynamo compiles the graph, even
        # if the named entry point was already loaded earlier in the process.
        local_config = GraphConfig(**options) if config is None else replace(config, **options)
        debug = local_config.debug
        if debug:
            local_config = replace(local_config, debug=False)
        context = resolve_graph_context(local_config)
        local_config = resolved_config(local_config, context)
        if not debug:
            return compile_graph(gm, example_inputs, local_config, context)
        try:
            debug_session = DebugSession(debug, gm, example_inputs, local_config)
        except Exception:
            logger.warning("Cannot initialize debug session", exc_info=True)
            return compile_graph(gm, example_inputs, local_config, context)
        try:
            return compile_graph(gm, example_inputs, local_config, context, debug_session)
        except Exception as error:
            debug_session.compilation_failed(error)
            raise

    def compile_graph(gm, example_inputs, local_config, context, debug_session=None):
        def publish(run, graph=None, sources=None):
            if debug_session is not None:
                try:
                    debug_session.plan(run.graph_report, graph, sources)
                except Exception:
                    logger.warning("Cannot publish debug report", exc_info=True)
            return run

        # Exported graphs retain their original compile ID. Only a graph from
        # the active Dynamo callback has a synthetic root whose hooks we skip.
        original = gm
        active_compile_id = CompileContext.current_compile_id()
        if active_compile_id is not None and gm.meta.get("dynamo_compile_id") is active_compile_id:
            # The lazy forward calls gm(...) on its first execution.
            _LazyGraphModule.force_recompile(gm)
            original = gm.forward
        if _has_forward_hooks(gm):
            return publish(_fallback(original, "Graph contains forward hooks"))
        # Copy graph structure while retaining the user's modules and tensors.
        # Deep-copying the entire module could duplicate NPU parameters.
        partitioned = fx.GraphModule(gm, deepcopy(gm.graph))
        sources = PartitionSources(gm, partitioned)
        placeholders = dict(zip((node for node in partitioned.graph.nodes if node.op == "placeholder"), example_inputs))
        discard_unreliable_cast_metadata(partitioned)
        rewrite_bmm_transposes(partitioned, placeholders)
        materialize_views(partitioned, placeholders)
        _materialize_embedding_bag_outputs(partitioned)
        _normalize_paired_indexing(partitioned)
        _expand_rms_norm_modules(partitioned)
        report = GraphReport()
        planned = partition_in_order(partitioned, placeholders, validate_inputs, report, sources)
        if not planned:
            return publish(_fallback(original, "Graph has no supported Ascend partitions", report))
        for name, (node_names, targets) in planned.items():
            status = PartitionReport(name, target_backend=context.module.name, node_names=node_names, targets=targets)
            report.partitions.append(status)
            region = partitioned.get_submodule(name)
            reference = sources.reference(region)
            partitioned.set_submodule(name, _CompiledPartition(region, local_config, status, reference=reference))

        guard = _manual_graph_guard(gm) if original is gm else None
        tuning_scope = profiler.tuning_session if len(planned) > 1 else nullcontext

        def run(*args):
            # Check before any partition or native effect runs.
            reason = guard() if guard is not None else ("Graph contains global forward hooks" if has_global_forward_hooks() else None)
            if reason:
                report.fallback_reason = reason
                return original(*args)
            report.fallback_reason = None
            try:
                with tuning_scope():
                    return partitioned(*args)
            finally:
                if debug_session is not None:
                    debug_session.flush()

        run.graph_report = report
        return publish(run, partitioned, sources)

    return backend


tilelang_backend = make_backend()
