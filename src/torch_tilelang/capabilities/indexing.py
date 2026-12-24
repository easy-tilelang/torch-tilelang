"""Validate index operands and preserve the computations that choose what to read."""

import torch

from ..errors import UnsupportedGraphError
from ..fx_embedding_bag import BAG_SUM_TARGETS, EmbeddingBagSpec
from ..fx_ops import cast_args, is_device_query, is_tensor_cast, paired_index_args, reshape_contiguous, tensor_mutation_reason
from ..ops.indexing import validate_pair
from .core import Call
from .views import is_dtype_query


def paired_index(call: Call):
    operands = paired_index_args(call.node)
    if operands is None:
        return "expected paired tensor indexing"
    validate_pair(*(call.inputs[arg] for arg in operands))
    return None


def embedding_bag(call: Call):
    spec = EmbeddingBagSpec.bind(call.node)
    spec.validate_tensors(*(call.inputs[arg] for arg in (spec.indices, spec.weight, spec.offsets)))
    return None


def _index_operands(node):
    if operands := paired_index_args(node):
        return operands[1:]
    if node.target in BAG_SUM_TARGETS:
        try:
            spec = EmbeddingBagSpec.bind(node)
        except UnsupportedGraphError:
            return ()
        return spec.indices, spec.offsets
    return ()


def _value_inputs(node):
    # A cast's other tensor supplies metadata, never the values being cast.
    if is_tensor_cast(node):
        try:
            return (cast_args(node).input,)
        except UnsupportedGraphError:
            pass
    if is_dtype_query(node) or is_device_query(node):
        return ()
    # Even a shape can carry values, e.g. nonzero().size(0).
    return node.all_input_nodes


def _may_write(node):
    if isinstance(node.target, torch._ops.OpOverload):
        return node.target._schema.is_mutable
    return node.op != "call_module" and tensor_mutation_reason(node) is not None


def preserve_index_producers(boundaries):
    """Preserve Torch rounding wherever a value can determine an indexed read."""
    required = set()
    for node in reversed(boundaries):
        if not node.op.startswith("call_"):
            continue
        # Cross native calls such as long(). A preceding write can reach the
        # read via an alias without an FX edge from the write to the consumer.
        if node in required or (required and boundaries[node] is not None and _may_write(node)):
            required.update(_value_inputs(node))
            if boundaries[node] is None and node.target is not reshape_contiguous:
                boundaries[node] = "preserve Torch computation of indices and offsets"
        required.update(_index_operands(node))
