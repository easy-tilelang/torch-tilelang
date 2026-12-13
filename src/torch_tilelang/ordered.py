"""Plan contiguous pure FX regions without moving any call across a native operation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import fx
from torch.fx.passes.utils.fuser_utils import erase_nodes, fuse_as_graphmodule, insert_subgm

from .compat.tilelang import gemm_dma_reason
from .frontend import UnsupportedGraphError
from .fx_ops import (
    GEMM_NAMES, example_value, function_name, gelu_partition_reason, gemm_shape_reason, matmul_args, native_function_reason,
    softmax_args, transpose_view_input,
)
from .layout import LINEAR_NPU_STORAGE_ERROR, has_compact_strides, has_linear_npu_storage, is_dense_transpose


_CAST_METHODS = {"to", "type_as", "float", "half", "bfloat16"}
_BINARY_ARITHMETIC = {"add", "sub", "subtract", "mul", "multiply", "div", "divide", "truediv", "true_divide"}
_REDUCTIONS = {"sum", "mean", "amax", "softmax"}
_GET_DATA_ATTR = getattr(torch._C._autograd, "_get_data_attr", None)


@dataclass(frozen=True)
class NativeNodeReport:
    """A planned native boundary, independent of any later compilation fallback."""

    name: str
    target: str
    reason: str


def target_name(node: fx.Node) -> str:
    target = node.target
    if isinstance(target, (str, torch._ops.OpOverload, torch._ops.OpOverloadPacket)):
        return str(target)
    return f"{target.__module__}.{target.__qualname__}" if hasattr(target, "__qualname__") else str(target)


def _data_alias_storage_reason(node, placeholders):
    for operand in node.all_input_nodes:
        if operand.op != "call_function" or operand.target is not _GET_DATA_ATTR:
            continue
        # Dynamo traces tensor.data with the alias's logical metadata, but
        # only the concrete source can tell us its physical NPU format.
        sources = operand.all_input_nodes
        source = placeholders.get(sources[0]) if len(sources) == 1 and sources[0].op == "placeholder" else None
        if type(source) not in (torch.Tensor, torch.nn.Parameter) or source.device.type == "meta":
            return "Cannot determine physical storage for Tensor.data input"
        if not has_linear_npu_storage(source):
            return LINEAR_NPU_STORAGE_ERROR
    return None


def _native_reason(node, submodules, placeholders, support, validate_inputs):
    target = node.target
    if node.op == "call_function":
        reason = native_function_reason(node, placeholders)
        if reason is not None:
            return reason
        name = function_name(target)
    elif node.op == "call_module":
        module = submodules[target]
        name = type(module).__name__.lower()
        if type(module) is torch.nn.GELU:
            reason = gelu_partition_reason(node, placeholders, module)
            if reason is not None:
                return reason
    else:
        name = str(target)
        if name.endswith("_") and not name.startswith("__"):
            return "native in-place method"

    if node.kwargs.get("out") is not None or node.kwargs.get("inplace", False):
        return "native operation with an output buffer or in-place write"
    if name == "relu":
        if ((len(node.args) > 1 and node.args[1] is not False)
                or (node.op == "call_module" and getattr(submodules[target], "inplace", False))):
            return "native in-place activation"
    if not support.is_node_supported(submodules, node):
        return support.view_input_reason(submodules, node) or "native operator outside the TileLang capability set"
    view = transpose_view_input(node)
    if (
        (not node.args and view is None and name not in _REDUCTIONS | GEMM_NAMES | {"silu", "gelu", "rms_norm"})
        or (name in _BINARY_ARITHMETIC and len(node.args) < 2)
    ):
        return "TileLang requires tensor operands passed positionally"
    if node.kwargs.get("rounding_mode") is not None:
        return "native division rounding mode"
    if not node.users:
        return "unused result retained in original order"

    reason = _data_alias_storage_reason(node, placeholders)
    if reason is not None:
        return reason
    operands = matmul_args(node) if name in GEMM_NAMES else node.all_input_nodes
    inputs = [example_value(arg, placeholders) if isinstance(arg, fx.Node) else arg for arg in operands]
    output = example_value(node, placeholders)
    if not inputs or not all(isinstance(value, torch.Tensor) for value in (*inputs, output)):
        return "missing static tensor signature or non-tensor operand"
    if any(type(dim) is not int for value in (*inputs, output) for dim in value.shape):
        return "symbolic tensor dimensions are outside the static capability set"
    try:
        validate_inputs([*inputs, output], allow_storage_offset=True, allow_transpose=True)
    except UnsupportedGraphError as error:
        return str(error)

    if view is not None:
        return None
    if output.storage_offset() != 0:
        return "TileLang kernels require fresh zero-offset outputs"
    if name in _CAST_METHODS and inputs[0].dtype == output.dtype:
        return "same-dtype conversion may return the input"
    if name in _BINARY_ARITHMETIC and len(inputs) == 2 and output.dtype != torch.result_type(*inputs):
        return "output dtype differs from Torch tensor promotion"
    if name in GEMM_NAMES:
        lhs, rhs = inputs
        batched = name == "bmm"
        reason = gemm_shape_reason(lhs.shape, rhs.shape, batched=batched)
        if reason is not None:
            return reason
        if lhs.dtype not in (torch.float16, torch.bfloat16) or lhs.dtype != rhs.dtype:
            return "GEMM requires matching fp16/bf16 matrices"
        if lhs.shape[-1] != 1 or (not batched and lhs.dtype != torch.float16):
            reason = gemm_dma_reason(lhs.shape, rhs.shape)
            if reason is not None:
                return reason
    if name in _REDUCTIONS:
        x = inputs[0]
        if name == "softmax":
            if len(node.args) > 2:
                return "native softmax with additional positional arguments"
            # Ordered regions admit only explicit dimensions.
            dim = softmax_args(node, submodules[target] if node.op == "call_module" else None).dim
        else:
            dim = node.kwargs.get("dim", node.args[1] if len(node.args) > 1 else None)
        if isinstance(dim, (tuple, list)) and len(dim) == 1:
            dim = dim[0]
        if dim is None and x.ndim == 1 and name != "softmax":
            dim = 0
        supported_axes = (-2, -1, 1, 2) if x.ndim == 3 else (-1, x.ndim - 1)
        if x.ndim == 0 or type(dim) is not int or dim not in supported_axes:
            return "only the final axis or the middle axis of a rank-3 tensor is scheduled"
        if x.numel() > 2**31 - 1:
            return "reduction input exceeds the signed 32-bit element limit"

    # The runner allocates fresh dense outputs. Even contiguous singleton axes
    # may have observable noncanonical strides (e.g. from an input view).
    if not has_compact_strides(output) and not (is_dense_transpose(output) and any(is_dense_transpose(arg) for arg in inputs)):
        return "output stride differs from TileLang's contiguous allocation"
    return None


@dataclass(frozen=True)
class Proposal:
    """Half-open interval in partition-local FX call order."""

    start: int
    stop: int
    build: Callable


@dataclass(frozen=True)
class PartitionPlan:
    names: tuple[str, ...] = ()
    targets: tuple[str, ...] = ()
    build: Callable | None = None
    proposals: tuple[Proposal, ...] = ()


def discover_candidates(graph, placeholders, candidates, fusion_only):
    """Apply the same source-storage and ordering constraints to every discovery rule."""
    for discover in candidates:
        for nodes, build in discover(graph, placeholders):
            if not nodes or (fusion_only and len(nodes) == 1):
                continue
            if any(left.next is not right for left, right in zip(nodes, nodes[1:])):
                continue
            if any(_data_alias_storage_reason(node, placeholders) for node in nodes):
                continue
            yield tuple(nodes), build


def _candidate_groups(graph, placeholders, candidates, fusion_only):
    groups = {}
    for nodes, build in discover_candidates(graph, placeholders, candidates, fusion_only):
        if groups.keys().isdisjoint(nodes):
            groups.update((n, (nodes, build)) for n in nodes)
    return groups


def ordered_nodes(gm, placeholders, support, validate_inputs, *, skip=()):
    """Yield every FX position, including barriers, with its standalone capability."""
    submodules = dict(gm.named_modules())
    for node in gm.graph.nodes:
        if node.op == "get_attr":
            parent, _, attr = str(node.target).rpartition(".")
            if attr == "weight" and type(submodules.get(parent)) is torch.nn.RMSNorm:
                placeholders[node] = submodules[parent].weight
        if node not in skip and node.op in ("call_function", "call_method", "call_module"):
            yield node, _native_reason(node, submodules, placeholders, support, validate_inputs)
        else:
            yield node, None


def only_views_and_casts(nodes):
    return all(transpose_view_input(n) is not None or (n.op == "call_method" and n.target in _CAST_METHODS) for n in nodes)


def partition_in_order(gm, placeholders, support, validate_inputs, report, *, candidates=(), fusion_only=False):
    groups = _candidate_groups(gm.graph, placeholders, candidates, fusion_only)
    regions = []
    region = []
    for node, reason in ordered_nodes(gm, placeholders, support, validate_inputs, skip=groups):
        if node not in groups and node.op.startswith("call_") and reason is None:
            region.append(node)
            continue
        # A get_attr may be a fresh read of live state. Never combine across it.
        if region:
            # An opaque operator's fake dtype may differ from its runtime
            # dtype. A cast-only region could then be an alias with no kernel.
            if only_views_and_casts(region):
                for n in region:
                    boundary = ("standalone matrix views stay native" if transpose_view_input(n) is not None
                                else "standalone dtype conversions stay native")
                    report.native_nodes.append(NativeNodeReport(n.name, target_name(n), boundary))
            elif fusion_only and len(region) == 1:
                report.native_nodes.append(NativeNodeReport(region[0].name, target_name(region[0]), "isolated native operation"))
            else:
                regions.append(region)
            region = []
        if node in groups and node is groups[node][0][0]:
            regions.append(groups[node][0])
        if reason is not None:
            report.native_nodes.append(NativeNodeReport(node.name, target_name(node), reason))

    plans = []
    for nodes in regions:
        build = groups[nodes[0]][1] if nodes[0] in groups else None
        plans.append((nodes, PartitionPlan(tuple(n.name for n in nodes), tuple(map(target_name, nodes)), build)))
    return extract_regions(gm, plans)


def extract_regions(gm, regions, *, direct_calls=False):
    planned = {}
    index = 0
    for nodes, plan in regions:
        while hasattr(gm, f"tilelang_partition_{index}"):
            index += 1
        name = f"tilelang_partition_{index}"
        index += 1
        planned[name] = plan
        # This is a consecutive slice of the original graph, so inserting at
        # its last output needs no topological reorder. Native calls stay
        # exactly where they were, including writes with no users.
        fused, inputs, outputs = fuse_as_graphmodule(gm, list(nodes), name)
        insert_subgm(gm, fused, inputs, outputs)
        erase_nodes(gm, nodes)
    if direct_calls:
        # Only generated partitions are private. User modules retain normal
        # dispatch, and the backend handles late global hooks at graph entry.
        for node in gm.graph.nodes:
            if node.op == "call_module" and node.target in planned:
                with gm.graph.inserting_before(node):
                    module = gm.graph.get_attr(node.target)
                node.op, node.target = "call_method", "forward"
                node.args = (module, *node.args)
    gm.graph.lint()
    gm.recompile()
    return planned
