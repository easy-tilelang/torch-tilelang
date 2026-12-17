"""Indices and offsets have integral types only in their designated roles."""

from ..fx_embedding_bag import EmbeddingBagSpec
from ..fx_ops import paired_index_args
from ..ops.indexing import validate_pair
from .core import Call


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
