"""Torch Dynamo entry point for the experimental Ascend graph compiler."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field, replace
import logging
import operator
import inspect
import threading

import torch
from torch import fx
from torch._guards import CompileContext
from torch.fx._lazy_graph_module import _LazyGraphModule
from torch.fx.passes.infra.partitioner import CapabilityBasedPartitioner
from torch.fx.passes.operator_support import OperatorSupportBase

from .compat.tilelang import KernelReport
from .config import GraphConfig
from .frontend import UnsupportedGraphError, _has_forward_hooks, fx_to_relax, validate_inputs
from .fx_ops import (
    FUNCTION_NAMES, GEMM_NAMES, accepts_offset_input, accepts_transpose_input, example_value, function_name, gelu_partition_reason,
    has_default_matmul_output, has_global_forward_hooks, is_plain_module, is_plain_tensor, native_function_reason,
    rms_norm_argument_reason, transpose_view_input,
)
from .layout import _linear_storage_for_call, has_compact_strides, input_offset_alignment, is_dense_transpose, make_static_guard
from .ordered import NativeNodeReport, PartitionPlan, partition_in_order, target_name
from .regional import partition_regions
from .selection import GroupReport, select_region
from .horizontal import horizontal_regions
from .linear import linear_regions
from .sampled import sampled_regions
from .runtime import _resolve_graph_context, _resolved_config, build_runner

logger = logging.getLogger(__name__)


@dataclass
class PartitionReport:
    """Observable compilation status; eager fallback is never counted as a kernel."""

    name: str
    compiled: bool = False
    kernel_count: int = 0
    compiled_calls: int = 0
    fallback_calls: int = 0
    fallback_reason: str | None = None
    fusion_decision: object | None = None
    target_backend: str | None = None
    execution_backend: str | None = None
    node_names: tuple[str, ...] = ()
    targets: tuple[str, ...] = ()
    groups: list[GroupReport] = field(default_factory=list)
    kernels: tuple[KernelReport, ...] = ()


@dataclass
class GraphReport:
    partitions: list[PartitionReport] = field(default_factory=list)
    fallback_reason: str | None = None
    native_nodes: list[NativeNodeReport] = field(default_factory=list)


_METHOD_NAMES = frozenset(name for name in FUNCTION_NAMES if hasattr(torch.Tensor, name)) | {"to", "float", "half", "bfloat16", "type_as"}
_MODULE_TYPES = (torch.nn.ReLU, torch.nn.Softmax)
_ALIAS_METHODS = frozenset(
    {"view", "reshape", "flatten", "transpose", "permute", "expand", "as_strided", "detach", "contiguous", "narrow", "select"}
)
_INPLACE_OPERATORS = frozenset(
    {
        operator.iadd,
        operator.isub,
        operator.imul,
        operator.itruediv,
        operator.ifloordiv,
        operator.imod,
        operator.ipow,
        operator.iand,
        operator.ior,
        operator.ixor,
        operator.ilshift,
        operator.irshift,
        operator.imatmul,
        operator.setitem,
    }
)
_PURE_TORCH_BOUNDARIES = frozenset({
    torch.sin, torch.cos, torch.tanh, torch.sigmoid, torch.nn.functional.gelu,
    torch.rms_norm, torch.nn.functional.rms_norm,
})
_PURE_METHOD_BOUNDARIES = frozenset({"sin", "cos", "tanh", "sigmoid"})


def _is_dtype_query(node: fx.Node) -> bool:
    return node.op == "call_function" and node.target is getattr and len(node.args) == 2 and node.args[1] == "dtype"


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


def _has_unsafe_effects(gm: fx.GraphModule, example_inputs=()) -> bool:
    if _has_forward_hooks(gm):
        return True
    placeholders = dict(zip((node for node in gm.graph.nodes if node.op == "placeholder"), example_inputs))
    proven_views = set()
    for node in gm.graph.nodes:
        source = transpose_view_input(node)
        if source is not None:
            # A .t() method on an unknown object can run user code. Only a
            # known Tensor or a prior proven view may bypass the alias gate.
            if source not in proven_views and not is_plain_tensor(example_value(source, placeholders)):
                return True
            proven_views.add(node)
            continue
        if node.op == "call_method":
            name = str(node.target)
            if (name.endswith("_") and not name.startswith("__")) or name in _ALIAS_METHODS or name == "__setitem__":
                return True
            if name not in _METHOD_NAMES and name not in _PURE_METHOD_BOUNDARIES:
                return True
        elif node.op == "call_module":
            module = gm.get_submodule(str(node.target))
            # An opaque module may mutate its inputs or internal state. Keep
            # it in its original graph instead of moving partitions across it.
            if type(module) not in _MODULE_TYPES and not is_plain_module(module, torch.nn.RMSNorm, torch.nn.GELU):
                return True
            if getattr(module, "inplace", False):
                return True
        elif node.op == "call_function":
            if _is_dtype_query(node):
                continue
            target = node.target
            if isinstance(target, torch._ops.OpOverloadPacket):
                # Without a selected schema the packet may dispatch a write.
                return True
            schema = getattr(target, "_schema", None)
            if schema is not None:
                if schema.is_mutable:
                    return True
                if any(argument.alias_info is not None for argument in schema.returns):
                    return True
                random_tag = getattr(torch.Tag, "nondeterministic_seeded", None)
                if random_tag is not None and random_tag in getattr(target, "tags", ()):
                    return True
            name = function_name(target)
            if (name.endswith("_") and not name.startswith("__")) or node.kwargs.get("out") is not None:
                return True
            if target in _INPLACE_OPERATORS:
                return True
            if node.kwargs.get("inplace", False):
                return True
            try:
                bound = inspect.signature(target).bind_partial(*node.args, **node.kwargs)
            except (TypeError, ValueError):
                pass
            else:
                if bound.arguments.get("inplace", False):
                    return True
            module = getattr(target, "__module__", "")
            if schema is None and not module.startswith(("torch", "_operator", "operator", "math")):
                return True
            if schema is None and module.startswith("torch") and target not in _PURE_TORCH_BOUNDARIES and (
                name not in FUNCTION_NAMES or native_function_reason(node) is not None
            ):
                # A Torch Python function is not necessarily functional (for
                # example training batch_norm updates running statistics).
                return True
    return False


class _SupportedOperators(OperatorSupportBase):
    def __init__(self, placeholders=None):
        self.placeholders = placeholders if placeholders is not None else {}

    def view_input_reason(self, submodules, node):
        source = transpose_view_input(node)
        for operand in node.all_input_nodes:
            value = example_value(operand, self.placeholders)
            if source is not None and value is not None and not is_plain_tensor(value):
                return "Matrix transpose views require a standard Torch tensor"
            if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
                continue
            offset = value.storage_offset()
            if type(offset) is not int:
                return "Ascend graph inputs require a static storage offset"
            if source is not None:
                if (value.ndim != 2 or any(type(size) is not int or size <= 1 for size in value.shape)
                        or offset or not (has_compact_strides(value) or is_dense_transpose(value))):
                    return "Matrix transpose views require a non-degenerate zero-offset dense matrix"
                continue
            if offset and not accepts_offset_input(node, submodules):
                return "Nonzero storage offset requires a read-only elementwise input"
            if is_dense_transpose(value) and not accepts_transpose_input(node, submodules):
                return "Dense 2D transpose inputs require add or out-of-place ReLU"
        return None

    def is_node_supported(self, submodules, node: fx.Node) -> bool:
        if self.view_input_reason(submodules, node) is not None:
            return False
        if transpose_view_input(node) is not None:
            return True
        name = str(node.target) if node.op == "call_method" else function_name(node.target)
        if name in GEMM_NAMES and not has_default_matmul_output(node):
            return False
        alpha = node.args[2] if len(node.args) > 2 else node.kwargs.get("alpha", 1)
        if name in ("add", "sub", "subtract") and alpha != 1:
            return False
        if (
            node.op == "call_method"
            and node.target in {"to", "float", "half", "bfloat16"}
            and node.kwargs.get("memory_format") not in (None, torch.preserve_format)
        ):
            return False
        if (
            node.op == "call_method"
            and node.target == "to"
            and (
                len(node.args) > 2
                or node.kwargs.get("device") is not None
                or node.kwargs.get("copy", False)
                or node.kwargs.get("memory_format") not in (None, torch.preserve_format)
            )
        ):
            return False
        if node.op == "call_method":
            if node.target in ("pow", "__pow__"):
                return len(node.args) == 2 and isinstance(node.args[1], int | float) and node.args[1] == 2
            return node.target in _METHOD_NAMES
        if node.op == "call_module":
            module = submodules[node.target]
            if type(module) is torch.nn.GELU:
                return is_plain_module(module, torch.nn.GELU) and gelu_partition_reason(node, self.placeholders, module) is None
            return type(module) in _MODULE_TYPES
        if node.op != "call_function":
            return False
        if _is_dtype_query(node):
            return True
        if node.kwargs.get("out") is not None or native_function_reason(node, self.placeholders) is not None:
            return False
        if name == "pow":
            return len(node.args) == 2 and isinstance(node.args[1], int | float) and node.args[1] == 2
        return name in FUNCTION_NAMES


def _signature(args, *, transpose_views=False, linear_storage_by_id=None):
    if transpose_views and not all(is_plain_tensor(value) for value in args):
        # Unsupported tensor subclasses can override even shape/stride queries.
        return ("unsupported matrix transpose operand", tuple(type(value) for value in args))
    result = [torch.is_grad_enabled()]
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


class _CompiledPartition(torch.nn.Module):
    def __init__(self, original: fx.GraphModule, config: GraphConfig, report: PartitionReport,
                 build_candidate=None, proposals=(), *, dynamo_guarded=False):
        super().__init__()
        self.dynamo_guarded = dynamo_guarded
        self.proposals = proposals
        self.build_candidate = build_candidate
        self.original = original
        self._native_forward = original.forward
        self.config = config
        self.report = report
        self._has_transpose_views = any(transpose_view_input(node) is not None for node in original.graph.nodes)
        self._signature = None
        self._runner = None
        self._compile_lock = threading.Lock()
        self._native_only = False
        self._fast_path = None

    def _prepare(self, args):
        if self.proposals:
            return select_region(self.original, args, self.config, self.report, self.proposals)
        if self.build_candidate is not None:
            from .fusion import select_fusion

            try:
                candidate = self.build_candidate(self.original, args, self.config)
            except Exception as error:
                if self.config.strict:
                    raise
                return self.original.forward, f"{type(error).__name__}: {error}"
            selected = select_fusion(self.original.forward, candidate, args, self.config)
            decision = selected.fusion_decision
            return selected, None if decision.accepted else decision.reason

        try:
            validate_inputs(args, allow_storage_offset=True, allow_transpose=True, transpose_views=self._has_transpose_views)
            mod = fx_to_relax(self.original, args, matrix_matmul_only=True)
            baseline = build_runner(mod, self.config)
            baseline._check_device(args[0].device)
            if baseline.kernel_count == 0 and (self.config.partition_policy != "conservative" or self._has_transpose_views):
                raise UnsupportedGraphError("Partition compiled to zero TileLang kernels")
        except Exception as error:
            # This region only constructs and compiles IR. Kernel execution,
            # including validation/profiling below, is outside this catch.
            if self.config.strict:
                raise
            logger.debug("Ascend partition %s uses Torch: %s", self.report.name, error, exc_info=True)
            return self.original.forward, f"{type(error).__name__}: {error}"

        from .fusion import GraphValidationError, validate_runner

        try:
            validate_runner(baseline, self.original, args, config=self.config)
        except GraphValidationError as error:
            if self.config.strict:
                raise
            return self.original.forward, str(error)
        selected = baseline
        if self.config.fusion == "profile":
            from .fusion import FusionDecision, SelectedRunner, make_fusion_candidate, select_fusion

            try:
                fused_mod = make_fusion_candidate(mod)
                candidate = build_runner(fused_mod, self.config)
            except Exception as error:
                logger.debug("Ascend fusion candidate compilation failed", exc_info=True)
                selected = SelectedRunner(baseline, FusionDecision(False, f"candidate compilation failed: {type(error).__name__}: {error}"))
            else:
                # Device execution errors deliberately propagate from the
                # selector. A numerical candidate rejection returns baseline.
                selected = select_fusion(baseline, candidate, args, self.config, reference=self.original)
        return selected, None

    def forward(self, *args):
        # The native callable has no specialization assumptions. A measured
        # rejection in a fusion-only graph lasts for this Dynamo graph's life.
        # Compiled runners still need a layout check on every call.
        if self._native_only:
            self.report.fallback_calls += 1
            return self._native_forward(*args)
        # Publish guard and runner as one immutable snapshot. A concurrent
        # specialization may replace it but cannot change the captured pair.
        fast = self._fast_path
        if fast is not None and fast[0](args):
            self.report.compiled_calls += 1
            return fast[1](*args)
        linear_storage_by_id = {}
        signature = _signature(args, transpose_views=self._has_transpose_views, linear_storage_by_id=linear_storage_by_id)
        run_with_storage_formats = None
        with self._compile_lock:
            if signature != self._signature:
                runner, fallback_reason = self._prepare(args)
                self.report.kernel_count = getattr(runner, "kernel_count", 0)
                self.report.compiled = self.report.kernel_count > 0
                self.report.kernels = getattr(runner, "kernel_reports", ())
                self.report.fallback_reason = fallback_reason
                self.report.fusion_decision = getattr(runner, "fusion_decision", None)
                self.report.target_backend = getattr(runner, "target_backend", None) or self.report.target_backend
                self.report.execution_backend = getattr(runner, "execution_backend", None) or self.report.execution_backend
                self._runner = runner
                self._signature = signature
                self._fast_path = None
                if self.proposals and self.report.compiled and not hasattr(runner, "_run_with_storage_formats"):
                    guard = make_static_guard(args)
                    if guard is not None:
                        self._fast_path = guard, runner
                if (self.config.partition_policy == "fusion" and self.build_candidate is not None
                        and self.report.fusion_decision is not None and not self.report.compiled):
                    self._native_only = True
                # Dynamo owns shape/dtype guards. Once all measured groups lose,
                # dispatch directly to native FX without probing NPU layouts.
                # Direct FX calls still re-evaluate on signature changes.
                if (self.dynamo_guarded and self.proposals and not self.report.compiled
                        and all(group.decision.baseline_device_ms for group in self.report.groups)):
                    self._native_only = True
            else:
                runner = self._runner
                run_with_storage_formats = getattr(runner, "_run_with_storage_formats", None)
            if self.report.compiled:
                self.report.compiled_calls += 1
            else:
                self.report.fallback_calls += 1
        if run_with_storage_formats is not None:
            return run_with_storage_formats(args, linear_storage_by_id)
        return runner(*args)


def _fallback(original: Callable, reason: str, report: GraphReport | None = None):
    report = report if report is not None else GraphReport()
    report.fallback_reason = reason

    def run(*args):
        return original(*args)

    run.graph_report = report
    return run


def make_backend(config: GraphConfig | None = None) -> Callable:
    """Create a Dynamo backend with an immutable compilation configuration."""
    def backend(gm: fx.GraphModule, example_inputs, **kwargs):
        options = kwargs.pop("options", None) or {}
        if kwargs:
            raise ValueError(f"Unsupported graph backend arguments: {sorted(kwargs)}")
        # Resolve environment defaults when Dynamo compiles the graph, even
        # if the named entry point was already loaded earlier in the process.
        local_config = GraphConfig(**options) if config is None else replace(config, **options)
        context = _resolve_graph_context(local_config)
        local_config = _resolved_config(local_config, context)
        ordered = local_config.partition_policy in ("ordered", "fusion", "regional")
        # Exported graphs retain their original compile ID. Only a graph from
        # the active Dynamo callback has a synthetic root whose hooks we skip.
        original = gm
        active_compile_id = CompileContext.current_compile_id()
        dynamo_guarded = active_compile_id is not None and gm.meta.get("dynamo_compile_id") is active_compile_id
        if dynamo_guarded:
            # The lazy forward calls gm(...) on its first execution.
            _LazyGraphModule.force_recompile(gm)
            original = gm.forward
        unsafe = _has_forward_hooks(gm) if ordered else _has_unsafe_effects(gm, example_inputs)
        if unsafe:
            if local_config.strict:
                raise UnsupportedGraphError("Graph contains mutation, aliases, or opaque effects")
            return _fallback(original, "Graph contains mutation, aliases, or opaque effects")
        if not ordered and any(not isinstance(value, torch.Tensor) for value in example_inputs):
            if local_config.strict:
                raise UnsupportedGraphError("Graph requires tensor-only static inputs")
            return _fallback(original, "Graph requires tensor-only static inputs")
        # Copy graph structure while retaining the user's modules and tensors.
        # Deep-copying the entire module could duplicate NPU parameters.
        partitioned = fx.GraphModule(gm, deepcopy(gm.graph))
        _expand_rms_norm_modules(partitioned)
        placeholders = dict(zip((node for node in partitioned.graph.nodes if node.op == "placeholder"), example_inputs))
        # FakeTensor runs the Meta kernels for add/ReLU, which can preserve a
        # transpose. NPU eager allocates canonical rows for both. Correct the
        # planning facts so a later reduction can consume that fresh result.
        submodules = dict(partitioned.named_modules())
        for node in partitioned.graph.nodes:
            source = transpose_view_input(node)
            if source is not None:
                matrix = example_value(source, placeholders)
                if is_plain_tensor(matrix) and matrix.layout == torch.strided and matrix.ndim == 2:
                    placeholders[node] = matrix.t()
                continue
            value = example_value(node, placeholders)
            if (is_plain_tensor(value) and value.device.type == "npu" and is_dense_transpose(value)
                    and accepts_transpose_input(node, submodules)):
                placeholders[node] = value.as_strided(value.shape, (value.shape[1], 1), 0)
        support = _SupportedOperators(placeholders)
        report = GraphReport()
        if ordered:
            regional = local_config.partition_policy == "regional"
            candidates = ()
            if (regional or local_config.fusion == "profile") and context.module.name == "ascend":
                candidates = (horizontal_regions, linear_regions, sampled_regions)
            if regional:
                planned = partition_regions(partitioned, placeholders, support, report, candidates)
            else:
                planned = partition_in_order(
                    partitioned, placeholders, support, validate_inputs, report,
                    candidates=candidates,
                    fusion_only=local_config.partition_policy == "fusion",
                )
        else:
            partitioner = CapabilityBasedPartitioner(partitioned, support, allows_single_node_partition=True)
            partitions = [p for p in partitioner.propose_partitions() if any(transpose_view_input(n) is None for n in p.nodes)]
            if partitions:
                partitioned = partitioner.fuse_partitions(partitions, prefix="tilelang_partition_")
            planned = {}
            for node in partitioned.graph.nodes:
                if partitions and node.op == "call_module" and str(node.target).startswith("tilelang_partition_"):
                    subgraph = partitioned.get_submodule(node.target).graph
                    ops = [n for n in subgraph.nodes if n.op.startswith("call_")]
                    planned[node.target] = PartitionPlan(tuple(n.name for n in ops), tuple(map(target_name, ops)))
        if not planned:
            if local_config.strict:
                raise UnsupportedGraphError("Graph has no supported Ascend partitions")
            return _fallback(original, "Graph has no supported Ascend partitions", report)
        for name, plan in planned.items():
            status = PartitionReport(name, target_backend=context.module.name, execution_backend=context.execution_backend.name,
                                     node_names=plan.names, targets=plan.targets)
            report.partitions.append(status)
            if plan.proposals and local_config.fusion == "off":
                status.fallback_reason = "regional fusion disabled"
                continue
            partitioned.set_submodule(name, _CompiledPartition(
                partitioned.get_submodule(name), local_config, status, plan.build, plan.proposals, dynamo_guarded=dynamo_guarded,
            ))
        if local_config.partition_policy == "regional" and local_config.fusion == "off":
            return _fallback(original, "regional fusion disabled", report)

        execute = partitioned.forward if local_config.partition_policy == "regional" else partitioned

        def run(*args):
            # A global hook can also be registered after this graph was cached.
            if has_global_forward_hooks():
                if local_config.strict:
                    raise UnsupportedGraphError("Graph execution with global forward hooks requires Torch")
                report.fallback_reason = "Graph contains global forward hooks"
                return original(*args)
            report.fallback_reason = None
            return execute(*args)

        run.graph_report = report
        return run

    return backend


tilelang_backend = make_backend()


def _require_ascend_backend(config: GraphConfig | None = None) -> None:
    _resolve_graph_context(config or GraphConfig())
