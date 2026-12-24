"""Plan contiguous pure FX regions without moving any call across a native operation."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import fx
from torch.fx.passes.utils.fuser_utils import erase_nodes, fuse_as_graphmodule, insert_subgm

from .capabilities.core import SupportStatus
from .capabilities.indexing import preserve_index_producers
from .capabilities.registry import check_node
from .capabilities.views import keep_views_local, standalone_reason
from .fx_ops import is_plain_tensor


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


def partition_in_order(gm, placeholders, validate_inputs, report, sources):
    submodules = dict(gm.named_modules())
    boundaries = {}
    inferred = {}
    for node in gm.graph.nodes:
        if node.op == "get_attr":
            # Read only registered tensors. Never invoke an arbitrary property
            # to learn the shape or device of a module attribute.
            parent, _, attr = str(node.target).rpartition(".")
            owner = submodules.get(parent)
            if owner is not None:
                value = owner._parameters.get(attr, owner._buffers.get(attr))
                if is_plain_tensor(value):
                    placeholders[node] = value
        if node.op in ("call_function", "call_method", "call_module"):
            result = check_node(node, submodules, placeholders, validate_inputs, inferred=inferred)
            boundaries[node] = result.reason if result.status is SupportStatus.UNSUPPORTED else None
        else:
            # A get_attr may be a fresh read of live state. Never combine across it.
            boundaries[node] = node.op
    preserve_index_producers(boundaries)
    keep_views_local(boundaries)

    regions = []
    region = []
    for node, reason in boundaries.items():
        if reason is None:
            region.append(node)
            continue
        if region:
            # An opaque operator's fake dtype may differ from its runtime
            # dtype. A cast-only region could then be an alias with no kernel.
            standalone = [standalone_reason(n) for n in region]
            if all(standalone):
                for n, boundary in zip(region, standalone):
                    report.native_nodes.append(NativeNodeReport(n.name, target_name(n), boundary))
            else:
                regions.append(region)
            region = []
        if node.op.startswith("call_"):
            report.native_nodes.append(NativeNodeReport(node.name, target_name(node), reason))

    if regions and report.native_nodes:
        sources.restore_native(gm.graph, regions)

    planned = {}
    index = 0
    for nodes in regions:
        while hasattr(gm, f"tilelang_partition_{index}"):
            index += 1
        name = f"tilelang_partition_{index}"
        index += 1
        # Report the original FX boundary even though the swap has no kernel.
        members = []
        for n in nodes:
            if "folded_transpose" in n.meta:
                members.append((n.meta["folded_transpose"], "transpose (folded into bmm_nt)"))
            members.append((n.name, target_name(n)))
        planned[name] = tuple(zip(*members))
        # This is a consecutive slice of the original graph, so inserting at
        # its last output needs no topological reorder. Native calls stay
        # exactly where they were, including writes with no users.
        fused, inputs, outputs = fuse_as_graphmodule(gm, nodes, name)
        insert_subgm(gm, fused, inputs, outputs)
        erase_nodes(gm, nodes)
    gm.graph.lint()
    gm.recompile()
    return planned
