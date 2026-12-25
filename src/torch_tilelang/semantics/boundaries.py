"""FX boundaries that depend on use sites, not just the local operator signature."""

from __future__ import annotations

import torch
from torch.utils._python_dispatch import _disable_current_modes

from ..errors import UnsupportedGraphError
from ..ir import Value
from .addresses import protect_indices
from .analysis import Analysis
from .elementwise import TransposedRows
from .layout import TENSOR_TYPES
from .modules import registered_tensor
from .native import NativeFacts
from .rules import UNKNOWN, NeedSpec, check

_CASTS = {"cast", "cast_half", "cast_bfloat16", "type_as", "to"}
_METADATA = _CASTS | {"view", "transpose", "dtype", "dropout"}


def _segments(gm, reasons):
    segment = []
    for node in gm.graph.nodes:
        if node in reasons and reasons[node] is None:
            segment.append(node)
        elif node.op != "placeholder" and segment:
            yield segment
            segment = []


def _constrain_segments(state, reasons):
    # Moving a dtype query to Torch can itself split an adjacent cast-only run.
    # Re-evaluate after each split until every surviving run is self-contained.
    queries = [n for n, op in state.ops.items() if op == "dtype" and n.args[1:] == ("dtype",)]
    while True:
        before = sum(r is None for r in reasons.values())
        segments = {}
        for i, nodes in enumerate(_segments(state.gm, reasons)):
            if all(state.ops[n] in _METADATA for n in nodes):
                for n in nodes:
                    reasons[n] = "standalone views and casts run in Torch"
            else:
                segments.update(dict.fromkeys(nodes, i))
        for n in queries:
            if n not in segments or any(segments.get(u) != segments[n] or state.ops[u] not in {"to", "softmax"} for u in n.users):
                for dependent in (n, *n.users):
                    if dependent in reasons:
                        reasons[dependent] = "dtype query must remain with all its uses"
        for n, value in state.values.items():
            if isinstance(value, TransposedRows) and segments.get(n) != segments.get(next(iter(n.users))):
                reasons[n] = "batched transpose cannot cross a partition boundary"
            if isinstance(value, tuple) and any(segments.get(n) != segments.get(u) for u in n.users):
                # The single-output lookup kernel cannot return a partial ATen tuple.
                for dependent in (n, *n.users):
                    reasons[dependent] = "bag primary projection must remain with the lookup"
        if before == sum(r is None for r in reasons.values()):
            return


def _computed_peer(state, node, reasons):
    """Keep a cast with the computation supplying its target, even if it aliases its source."""
    for peer in node.all_input_nodes[1:]:
        if state.ops.get(peer) == "dtype":
            peer = peer.args[0]
        if peer in reasons and reasons[peer] is None and state.ops[peer] not in _METADATA:
            return True
    return False


def _bind_boundary(state, node, tensor):
    try:
        return state.bind_input(node, tensor)
    except UnsupportedGraphError as error:
        state.invalid[node] = str(error)
        return None


def partition(gm, example_inputs, *, disjoint=None):
    """Map every FX call to a Torch reason or None for a prospective pure region."""
    with torch._C.DisableTorchFunction(), _disable_current_modes():
        return _partition(gm, tuple(example_inputs), disjoint)


def _partition(gm, example_inputs, disjoint):
    state = Analysis(gm, partial=True, matrix_matmul_only=True)
    facts = NativeFacts(state)
    inputs = iter(example_inputs)
    reasons = {}
    autocast_scopes = {}
    for node in gm.graph.nodes:
        value = UNKNOWN
        if node.op in ("placeholder", "get_attr"):
            if node.op == "placeholder":
                x = next(inputs, UNKNOWN)
            else:
                # Only infer a specification here. The ordered program still
                # reads the current binding when execution reaches get_attr.
                try:
                    x = registered_tensor(gm, node.target)
                except UnsupportedGraphError:
                    x = UNKNOWN
                if x is None:
                    x = UNKNOWN
            facts.observe(node, x)
            if x is not UNKNOWN:
                value = _bind_boundary(state, node, x)
        elif node.op in ("call_function", "call_method", "call_module"):
            # Dynamo encodes nested autocast contexts as explicit enter/exit
            # calls. Track their effect without changing the caller's context.
            if node.target is torch.amp.autocast_mode._enter_autocast and len(node.args) >= 3:
                device, dtype, enabled = node.args[:3]
                if type(device) is str and device in ("cpu", "npu") and type(enabled) is bool:
                    autocast_scopes[node] = dict(state.autocast)
                    state.autocast[device] = (dtype or torch.get_autocast_dtype(device)) if enabled else None
            elif node.target is torch.amp.autocast_mode._exit_autocast and node.args and node.args[0] in autocast_scopes:
                state.autocast = autocast_scopes.pop(node.args[0])
            if node.all_input_nodes:
                facts.devices[node] = facts.devices.get(node.all_input_nodes[0])
            reason = None
            try:
                value = state.call(node)
                if state.ops[node] in _CASTS:
                    if state.ops[node] in {"to", "type_as"}:
                        devices = [facts.devices.get(n) for n in node.all_input_nodes if isinstance(state.values[n], Value)]
                        if len(devices) == 2:
                            # A native transfer changes the device seen by downstream calls,
                            # including when it leaves the dtype unchanged.
                            source, destination = devices
                            facts.devices[node] = destination
                            check(source is None or destination is None or source == destination, "cross-device cast")
                    check(
                        not node.args or value is not state.values.get(node.args[0]) or _computed_peer(state, node, reasons),
                        "same-dtype cast preserves the input",
                    )
            except NeedSpec:
                # The concrete region will repeat inference before any compilation.
                if state.ops[node] in ("bag_tuple", "bag_internal"):
                    value = (UNKNOWN,)
            except (TypeError, UnsupportedGraphError, OverflowError) as error:
                reason = str(error)
                if value is UNKNOWN:
                    value = facts.infer(node)
            if node.target is getattr(torch._C._autograd, "_get_data_attr", None) or (
                node.target is getattr and node.args[1:] == ("data",)
            ):
                # Tensor.data shares its source's physical layout. Keep the actual access native.
                src = node.args[0]
                if src in state.invalid:
                    state.invalid[node] = state.invalid[src]
                value = state.values[src]
            if reason and value is UNKNOWN and node not in state.reinfer:
                # Captured native outputs can exclude unsupported consumers
                # without replaying the operation. Runtime inference takes priority.
                known = node.meta.get("val", node.meta.get("example_value"))
                if type(known) in TENSOR_TYPES:
                    facts.devices[node] = known.device
                    value = _bind_boundary(state, node, known)
            reasons[node] = reason
        state.values[node] = value
    protect_indices(state, reasons, example_inputs, disjoint)
    _constrain_segments(state, reasons)
    return reasons
