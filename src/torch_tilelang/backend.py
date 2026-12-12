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

from .config import GraphConfig
from .frontend import UnsupportedGraphError, _has_forward_hooks, fx_to_relax, validate_inputs
from .fx_ops import (
    FUNCTION_NAMES, GEMM_NAMES, accepts_offset_input, accepts_transpose_input, bmm_nt, embedding_bag_sum, example_value,
    function_name, gelu_partition_reason,
    has_default_matmul_output, has_global_forward_hooks, is_plain_module, is_plain_tensor, matmul_args, native_function_reason,
    rms_norm_argument_reason, reshape_contiguous, transpose_contiguous, transpose_view_input,
)
from .layout import _linear_storage_for_call, has_compact_strides, input_offset_alignment, is_dense_transpose
from .ordered import NativeNodeReport, partition_in_order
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
    torch.sin, torch.cos, torch.tanh, torch.nn.functional.gelu,
    torch.rms_norm, torch.nn.functional.rms_norm,
})
_PURE_METHOD_BOUNDARIES = frozenset({"sin", "cos", "tanh"})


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


def _build_fusion_runner(mod, config):
    from .fusion import linear_relu_candidate, make_fusion_candidate

    try:
        return build_runner(make_fusion_candidate(mod), config), None
    except Exception as error:
        # A different producer (e.g. a reduction) can block whole-partition
        # fusion even though all the GEMM epilogues are schedulable.
        logger.debug("Full fusion failed, checking Linear + ReLU pairs", exc_info=True)
        targeted = linear_relu_candidate(mod)
        if targeted is None:
            raise
        return build_runner(targeted, config), f"{type(error).__name__}: {error}"


class _CompiledPartition(torch.nn.Module):
    def __init__(self, original: fx.GraphModule, config: GraphConfig, report: PartitionReport):
        super().__init__()
        self.original = original
        self.config = config
        self.report = report
        self._has_transpose_views = any(transpose_view_input(node) is not None for node in original.graph.nodes)
        self._signature = None
        self._runner = None
        self._compile_lock = threading.Lock()

    def _prepare(self, args):
        try:
            validate_inputs(args, allow_storage_offset=True, allow_transpose=True, transpose_views=self._has_transpose_views)
            mod = fx_to_relax(self.original, args, matrix_matmul_only=True)
            baseline = build_runner(mod, self.config)
            baseline._check_device(args[0].device)
            if baseline.kernel_count == 0 and (self.config.partition_policy == "ordered" or self._has_transpose_views):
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
            from .fusion import FusionDecision, SelectedRunner, select_fusion

            try:
                candidate, full_failure = _build_fusion_runner(mod, self.config)
            except Exception as error:
                logger.debug("Ascend fusion candidate compilation failed", exc_info=True)
                selected = SelectedRunner(baseline, FusionDecision(False, f"candidate compilation failed: {type(error).__name__}: {error}"))
            else:
                # Device execution errors deliberately propagate from the
                # selector. A numerical candidate rejection returns baseline.
                selected = select_fusion(baseline, candidate, args, self.config, reference=self.original)
                if full_failure:
                    decision = selected.fusion_decision
                    selected.fusion_decision = replace(
                        decision, reason=f"Linear + ReLU retry: {decision.reason} (full fusion failed: {full_failure})"
                    )
            selected = self._profile_sparse(selected, args)
        return selected, None

    def _profile_sparse(self, selected, args):
        from .fusion import kernel_count, linear_relu_candidate, select_fusion

        nodes = list(self.original.graph.nodes)
        bags = sum(n.target is torch.nn.functional.embedding_bag for n in nodes) >= 4
        gather = any(
            n.target is bmm_nt and len(n.users) == 1 and next(iter(n.users)).target is operator.getitem
            for n in nodes
        )
        if not (bags or gather):
            return selected
        try:
            # FX partitioning can interleave placeholders with their first
            # consumers. Make all graph inputs available before grouping bags.
            graph = deepcopy(self.original.graph)
            first = next(n for n in graph.nodes if n.op != "placeholder")
            for node in list(graph.nodes):
                if node.op == "placeholder":
                    first.prepend(node)
            gm = fx.GraphModule(self.original, graph)
            mod = fx_to_relax(gm, args, matrix_matmul_only=True, fuse_bags=bags, fuse_gather=gather)
            # Apply the existing epilogue pass to the same candidate, so
            # grouping sparse operators need not lose previously fused ReLUs.
            targeted = linear_relu_candidate(mod)
            if targeted is not None:
                mod = targeted
            if kernel_count(mod) >= selected.kernel_count:
                return selected
            applied = [op for op in ("embedding_bag4", "indexed_dot") if op in mod]
            if not applied:
                return selected
            candidate = build_runner(mod, self.config)
        except Exception as error:
            logger.debug("Sparse fusion compilation failed", exc_info=True)
            decision = selected.fusion_decision
            selected.fusion_decision = replace(decision, reason=f"{decision.reason}, sparse compilation failed: {error}")
            return selected
        # Profile against the best validated runner so far, including any
        # accepted Linear + ReLU fusion, rather than the unfused baseline.
        result = select_fusion(selected.runner, candidate, args, self.config, reference=self.original)
        label = " + ".join(applied)
        if result.fusion_decision.accepted:
            result.fusion_decision = replace(result.fusion_decision, reason=f"{label}: {result.fusion_decision.reason}")
            return result
        decision = selected.fusion_decision
        selected.fusion_decision = replace(decision, reason=f"{decision.reason}, {label} rejected: {result.fusion_decision.reason}")
        return selected

    def forward(self, *args):
        linear_storage_by_id = {}
        signature = _signature(args, transpose_views=self._has_transpose_views, linear_storage_by_id=linear_storage_by_id)
        run_with_storage_formats = None
        with self._compile_lock:
            if signature != self._signature:
                runner, fallback_reason = self._prepare(args)
                self.report.kernel_count = getattr(runner, "kernel_count", 0)
                self.report.compiled = self.report.kernel_count > 0
                self.report.fallback_reason = fallback_reason
                self.report.fusion_decision = getattr(runner, "fusion_decision", None)
                self.report.target_backend = getattr(runner, "target_backend", None) or self.report.target_backend
                self.report.execution_backend = getattr(runner, "execution_backend", None) or self.report.execution_backend
                self._runner = runner
                self._signature = signature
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


def _fold_bmm_transposes(gm: fx.GraphModule) -> None:
    """Fold a single-use RHS swap without changing any observable transpose alias."""
    graph = gm.graph
    changed = False
    for node in list(graph.nodes):
        method = node.op == "call_method" and node.target == "transpose"
        function = node.op == "call_function" and node.target in (
            torch.transpose, torch.Tensor.transpose, torch.ops.aten.transpose.int,
        )
        if not (method or function) or len(node.users) != 1 or len(node.args) != 3:
            continue
        source, a, b = node.args
        if not isinstance(source, fx.Node) or type(a) is not int or type(b) is not int:
            continue
        if min(a, b) < -3 or max(a, b) >= 3 or {a % 3, b % 3} != {1, 2}:
            continue
        user = next(iter(node.users))
        if not (
            (user.op == "call_method" and user.target == "bmm")
            or (user.op == "call_function" and user.target in (torch.bmm, torch.ops.aten.bmm.default))
        ):
            continue
        lhs, rhs = matmul_args(user)
        if rhs is not node or lhs is node or not isinstance(lhs, fx.Node) or not has_default_matmul_output(user):
            continue
        value = example_value(source, {})
        if not isinstance(value, torch.Tensor) or value.ndim != 3 or not value.is_contiguous():
            continue
        if (any(type(dim) is not int for dim in value.shape) or value.shape[-1] <= 1
                or value.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
            continue
        # Do not move a view across another operation that could mutate its source.
        if node.next is not user:
            continue
        user.meta["folded_transpose"] = node.name
        user.op, user.target, user.args, user.kwargs = "call_function", bmm_nt, (lhs, source), {}
        graph.erase_node(node)
        changed = True
    if changed:
        graph.lint()
        gm.recompile()


def _is_last_two_axis_transpose(node: fx.Node) -> bool:
    if node.op != "call_function":
        return False
    target = node.target
    transpose = (
        target is torch.transpose
        or target is torch.Tensor.transpose
        or (isinstance(target, torch._ops.OpOverload) and target.__name__ == "transpose")
    )
    if not transpose or len(node.args) < 3:
        return False
    dim0, dim1 = node.args[1], node.args[2]
    if not (isinstance(dim0, int) and isinstance(dim1, int)):
        return False
    return {dim0, dim1} in ({1, 2}, {-2, -1})


def _is_matmul_consumer(node: fx.Node) -> bool:
    if node.op != "call_function":
        return False
    target = node.target
    return (
        target is torch.bmm
        or target is torch.matmul
        or (isinstance(target, torch._ops.OpOverload) and target.__name__ in ("bmm", "matmul", "mm"))
    )


def _materialize_matmul_transposes(gm: fx.GraphModule) -> None:
    """Replace a rank-3 ``transpose(x, 1, 2)`` feeding matmul with a dense copy.

    The GEMM schedule consumes dense buffers; a transposed view is rejected by
    the layout contract.  Materializing the transpose into a contiguous copy
    (compiled by the elementwise family) lets the following matmul compile as a
    regular GEMM instead of falling back to eager.
    """
    graph = gm.graph
    changed = False
    for node in list(graph.nodes):
        if not _is_last_two_axis_transpose(node):
            continue
        if len(node.users) != 1 or not _is_matmul_consumer(next(iter(node.users))):
            continue
        source = node.args[0]
        if not isinstance(source, fx.Node):
            continue
        value = node.meta.get("example_value", node.meta.get("val"))
        if value is None or getattr(value, "ndim", None) != 3:
            continue
        try:
            dense = value.contiguous()
        except Exception:
            continue
        with graph.inserting_before(node):
            fused = graph.call_function(transpose_contiguous, (source,))
        fused.meta = dict(node.meta)
        fused.meta["val"] = dense
        fused.meta["example_value"] = dense
        node.replace_all_uses_with(fused)
        graph.erase_node(node)
        changed = True
    if changed:
        graph.lint()
        gm.recompile()


def _materialize_views(gm: fx.GraphModule) -> None:
    """Keep static contiguous reshapes in the partition as metadata-only views."""
    graph = gm.graph
    changed = False
    for node in list(graph.nodes):
        is_method = node.op == "call_method" and node.target in ("view", "reshape")
        is_torch_reshape = (
            node.op == "call_function"
            and node.target in (torch.reshape, torch.Tensor.reshape)
        )
        is_aten_view = (
            node.op == "call_function"
            and isinstance(node.target, torch._ops.OpOverload)
            and (
                node.target.name().startswith("aten::reshape")
                or node.target.name().startswith("aten::view")
                or node.target.name().startswith("aten::_unsafe_view")
            )
        )
        if not (is_method or is_torch_reshape or is_aten_view):
            continue
        source = node.args[0] if node.args else None
        if not isinstance(source, fx.Node):
            continue
        value = node.meta.get("example_value", node.meta.get("val"))
        source_value = source.meta.get("example_value", source.meta.get("val"))
        if not isinstance(value, torch.Tensor) or not isinstance(source_value, torch.Tensor):
            continue
        if any(type(dim) is not int for dim in (*source_value.shape, *value.shape)):
            continue
        shape = tuple(value.shape)
        if (
            source_value.numel() != value.numel() or source_value.dtype != value.dtype
            or not source_value.is_contiguous() or not value.is_contiguous() or source_value.storage_offset() != 0
        ):
            continue
        node.op, node.target = "call_function", reshape_contiguous
        node.args, node.kwargs = (source, shape), {}
        changed = True
    if changed:
        graph.lint()
        gm.recompile()


_EMBEDDING_BAG_ATEN_NAMES = frozenset({"embedding_bag", "_embedding_bag", "_embedding_bag_forward_only"})


def _materialize_embedding_bag_outputs(gm: fx.GraphModule) -> None:
    """Lower a multi-output ATen ``embedding_bag`` primary output to a marker.

    ATen ``embedding_bag`` returns four tensors, so it cannot join a partition
    and the partitioner leaves it native. When every consumer selects output 0,
    replace those ``getitem(op, 0)`` nodes with a single-output
    ``embedding_bag_sum`` marker carrying the functional operand order. The
    marker keeps eager fallback returning exactly the selected tensor.
    """
    graph = gm.graph
    changed = False
    for node in list(graph.nodes):
        if node.op != "call_function" or not isinstance(node.target, torch._ops.OpOverload):
            continue
        if function_name(node.target) not in _EMBEDDING_BAG_ATEN_NAMES:
            continue
        value = node.meta.get("example_value", node.meta.get("val"))
        if not isinstance(value, (tuple, list)) or not value:
            continue
        users = list(node.users)
        if not users or not all(
            user.op == "call_function"
            and user.target is operator.getitem
            and len(user.args) == 2
            and user.args[1] == 0
            for user in users
        ):
            continue
        args = node.args
        if len(args) < 3:
            continue
        weight, indices, offsets = args[0], args[1], args[2]
        mode = args[4] if len(args) > 4 else 0
        per_sample = args[6] if len(args) > 6 else None
        include_last = args[7] if len(args) > 7 else False
        if mode != 0 or per_sample is not None:
            continue
        with graph.inserting_before(node):
            primary = graph.call_function(embedding_bag_sum, (indices, weight, offsets, include_last))
        primary.meta = dict(node.meta)
        primary.meta["example_value"] = value[0]
        primary.meta["val"] = value[0]
        for user in users:
            user.replace_all_uses_with(primary)
            graph.erase_node(user)
        graph.erase_node(node)
        changed = True
    if changed:
        graph.lint()
        gm.recompile()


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
        ordered = local_config.partition_policy == "ordered"
        # Exported graphs retain their original compile ID. Only a graph from
        # the active Dynamo callback has a synthetic root whose hooks we skip.
        original = gm
        active_compile_id = CompileContext.current_compile_id()
        if active_compile_id is not None and gm.meta.get("dynamo_compile_id") is active_compile_id:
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
        _fold_bmm_transposes(partitioned)
        _materialize_matmul_transposes(partitioned)
        _materialize_views(partitioned)
        _materialize_embedding_bag_outputs(partitioned)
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
            planned = partition_in_order(partitioned, placeholders, support, validate_inputs, report)
        else:
            partitioner = CapabilityBasedPartitioner(partitioned, support, allows_single_node_partition=True)
            partitions = [p for p in partitioner.propose_partitions() if any(transpose_view_input(n) is None for n in p.nodes)]
            if partitions:
                partitioned = partitioner.fuse_partitions(partitions, prefix="tilelang_partition_")
            planned = {
                str(node.target): ((), ()) for node in partitioned.graph.nodes
                if node.op == "call_module" and str(node.target).startswith("tilelang_partition_")
            } if partitions else {}
        if not planned:
            if local_config.strict:
                raise UnsupportedGraphError("Graph has no supported Ascend partitions")
            return _fallback(original, "Graph has no supported Ascend partitions", report)
        for name, (node_names, targets) in planned.items():
            status = PartitionReport(name, target_backend=context.module.name, execution_backend=context.execution_backend.name,
                                     node_names=node_names, targets=targets)
            report.partitions.append(status)
            partitioned.set_submodule(name, _CompiledPartition(partitioned.get_submodule(name), local_config, status))

        def run(*args):
            # A global hook can also be registered after this graph was cached.
            if has_global_forward_hooks():
                if local_config.strict:
                    raise UnsupportedGraphError("Graph execution with global forward hooks requires Torch")
                report.fallback_reason = "Graph contains global forward hooks"
                return original(*args)
            report.fallback_reason = None
            return partitioned(*args)

        run.graph_report = report
        return run

    return backend


tilelang_backend = make_backend()


def _require_ascend_backend(config: GraphConfig | None = None) -> None:
    _resolve_graph_context(config or GraphConfig())
