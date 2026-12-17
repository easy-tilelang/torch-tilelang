"""Recover a partition's Torch semantics from the graph before FX rewrites."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import fx
from torch.utils._device import DeviceContext

from .errors import UnsupportedGraphError


PLAIN_TENSORS = (torch.Tensor, torch.nn.Parameter)
_TENSOR_MEMBERS = frozenset(dir(torch.Tensor)) | frozenset(dir(torch.nn.Parameter))
# Only inputs feeding a view depend on these methods. For example, flattening
# a projection's input never calls a view method on its weight.
_DISPATCH_MEMBERS = _TENSOR_MEMBERS - {"view", "reshape"}


def has_dispatch_mode():
    # A default device installs a built-in TorchFunctionMode.
    return torch._C._len_torch_dispatch_stack() or any(
        type(mode) is not DeviceContext for mode in torch.overrides._get_current_function_mode_stack()
    )


def requires_native_dispatch(inputs, *, view_inputs=()) -> bool:
    """Recognize instance overrides without calling them or inspecting tensor data.

    Torch functions and modules can call tensor methods indirectly. FX call_method
    nodes alone cannot identify those calls. Unrelated metadata is harmless.
    """
    if has_dispatch_mode():
        return True
    for i, value in enumerate(inputs):
        # Host indices can be tensor subclasses too. Their layout does not
        # identify their Python behavior, and even metadata reads can dispatch.
        if type(value) not in PLAIN_TENSORS:
            return True
        members = _TENSOR_MEMBERS if i in view_inputs else _DISPATCH_MEMBERS
        if not members.isdisjoint(vars(value)):
            return True
    return False


def can_profile_reference(inputs) -> bool:
    """Even otherwise irrelevant view overrides exclude repeated Torch calls."""
    return not requires_native_dispatch(inputs, view_inputs=range(len(inputs)))


class _Origin(NamedTuple):
    # Indices into the source graph. Do not keep nodes, tensors or the parent
    # GraphModule alive through metadata copied into compiled partitions.
    operations: tuple[int, ...]
    results: tuple[int, ...]


_KEY = "torch_tilelang.source_region"


def record_collapse(replacement: fx.Node, operations, results) -> None:
    """Record a pure many-to-one rewrite. All results denote the same value."""
    if _KEY not in replacement.meta:  # standalone FX conversion without partitioning
        return
    replacement.meta[_KEY] = _Origin(
        tuple(i for op in operations for i in op.meta[_KEY].operations),
        tuple(i for op in results for i in op.meta[_KEY].results),
    )


class PartitionSources:
    """Track source identities across both FX partitioners and their new placeholders."""

    def __init__(self, source: fx.GraphModule, working: fx.GraphModule):
        self.source = source
        self.nodes = tuple(source.graph.nodes)
        for i, node in enumerate(working.graph.nodes):
            node.meta[_KEY] = _Origin((i,), (i,))

    def names(self, partition):
        """Original FX call sites, including operations absorbed by earlier rewrites."""
        return {node.name: [self.nodes[i].name for i in node.meta[_KEY].operations]
                for node in partition.graph.nodes if node.op.startswith("call_")}

    def restore_native(self, graph, regions):
        """Keep lowering-only rewrites inside compiled regions."""
        compiled = {node for region in regions for node in region}
        values = {self.nodes[i]: node for node in graph.nodes if _KEY in node.meta
                  for i in node.meta[_KEY].results}
        for node in list(graph.nodes):
            if node in compiled or not node.op.startswith("call_"):
                continue
            origin = node.meta[_KEY]
            ops = [self.nodes[i] for i in origin.operations]
            if len(ops) == 1 and (ops[0].op, ops[0].target) == (node.op, node.target):
                continue
            # Rebind to the current graph, including outputs of earlier regions.
            # Never replay an upstream producer to recover a native call.
            with graph.inserting_before(node):
                for op in ops:
                    values[op] = graph.node_copy(op, values.__getitem__)
            result = values[self.nodes[origin.results[0]]]
            result.meta[_KEY] = origin
            node.replace_all_uses_with(result)
            lifted = [arg for arg in node.all_input_nodes if arg.op == "get_attr" and _KEY not in arg.meta]
            graph.erase_node(node)
            for arg in lifted:
                if not arg.users:
                    graph.erase_node(arg)

    def reference(self, partition: fx.GraphModule) -> fx.GraphModule:
        """Bind original operations to the partition ABI, without following external producers."""
        graph = fx.Graph()
        # Placeholders can be interleaved with operations by the FX fuser.
        values = {}
        outputs = {}
        for node in partition.graph.nodes:
            if node.op == "output":
                graph.output(fx.map_arg(node.args[0], outputs.__getitem__))
                break
            origin = node.meta.get(_KEY)
            if node.op == "placeholder":
                arg = graph.placeholder(node.name)
                # A lifted module weight can add a parameter to the lowered
                # graph. The original module still reads its live attribute.
                if origin is not None:
                    for i in origin.results:
                        values[self.nodes[i]] = arg
                outputs[node] = arg
                continue
            if origin is None:
                raise UnsupportedGraphError(f"Missing source for partition node {node.name}")
            for i in origin.operations:
                op = self.nodes[i]
                # Only copy operations owned by this region. Pulling in an
                # upstream producer could repeat a write, hook or random draw.
                mutating_method = op.op == "call_method" and op.target.endswith("_") and not op.target.startswith("__")
                if (not op.op.startswith("call_") or op.is_impure() or op.kwargs.get("out") is not None
                        or op.kwargs.get("inplace", False) or mutating_method):
                    raise UnsupportedGraphError(f"Cannot replay effectful source node {op.name}")
                if op in values or any(arg not in values for arg in op.all_input_nodes):
                    raise UnsupportedGraphError(f"Unresolved source boundary at {op.name}")
                values[op] = graph.node_copy(op, values.__getitem__)
            outputs[node] = values[self.nodes[origin.results[0]]]
        graph.lint()
        return fx.GraphModule(self.source, graph)
