"""Validate a candidate against the observable Torch partition contract."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch.utils import _pytree
from tilelang import tvm
from tvm import relax, tirx

from .compile_stats import phase
from .layout import storage_op


class GraphValidationError(RuntimeError):
    """A compiled graph disagrees with its Torch reference."""


def _has_reduction(func: tirx.PrimFunc) -> bool:
    found = False

    def visit(node):
        nonlocal found
        if isinstance(node, tirx.SBlock) and any(iv.iter_type == tirx.IterVar.CommReduce for iv in node.iter_vars):
            found = True

    tirx.stmt_functor.post_order_visit(func.body, visit)
    return found


def reduction_flags(mod: tvm.IRModule) -> tuple[bool, tuple[bool, ...]]:
    """Scan each PrimFunc once for the module and per-output reduction flags.

    An unrelated injective output must not inherit a reduction's looser
    tolerance merely because both appear in the same graph result tuple.
    """
    reductions = {gv: _has_reduction(func) for gv, func in mod.functions.items() if isinstance(func, tirx.PrimFunc)}
    env = {param: False for param in mod["main"].params}

    def evaluate(expr):
        if isinstance(expr, relax.Var):
            return env[expr]
        if isinstance(expr, relax.Tuple):
            return tuple(evaluate(field) for field in expr.fields)
        if isinstance(expr, relax.TupleGetItem):
            return evaluate(expr.tuple_value)[expr.index]
        if isinstance(expr, relax.SeqExpr):
            for block in expr.blocks:
                for binding in block.bindings:
                    env[binding.var] = evaluate(binding.value)
            return evaluate(expr.body)
        if storage_op(expr) is not None:
            return evaluate(expr.args[1])
        if isinstance(expr, relax.Call) and isinstance(expr.op, tvm.ir.Op) and expr.op.name == "relax.call_tir":
            dependencies = _pytree.tree_leaves(evaluate(expr.args[1]))
            reduced = reductions.get(expr.args[0], False) or any(dependencies)
            info = expr.struct_info
            return tuple(reduced for _ in info.fields) if isinstance(info, relax.TupleStructInfo) else reduced
        return False

    return any(reductions.values()), tuple(_pytree.tree_leaves(evaluate(mod["main"].body)))


def output_reduction_flags(mod: tvm.IRModule) -> tuple[bool, ...]:
    return reduction_flags(mod)[1]


def _snapshot(value):
    return _pytree.tree_map(lambda leaf: leaf.detach().clone() if isinstance(leaf, torch.Tensor) else leaf, value)


def _storage_groups(inputs, outputs):
    """Give tensors sharing storage the same index, including graph inputs."""
    storages = {}
    return tuple(storages.setdefault(value.untyped_storage(), len(storages))
                 for value in _pytree.tree_leaves((inputs, outputs)) if isinstance(value, torch.Tensor))


def _assert_outputs_close(actual, expected, *, reduction: bool = False, output_reductions=None, expected_layouts=None):
    actual_leaves, actual_spec = _pytree.tree_flatten(actual)
    expected_leaves, expected_spec = _pytree.tree_flatten(expected)
    if actual_spec != expected_spec:
        raise GraphValidationError(f"Compiled graph changed its output structure: {actual_spec} != {expected_spec}")
    if output_reductions is not None and len(output_reductions) != len(actual_leaves):
        raise GraphValidationError("Compiled graph has inconsistent output validation metadata")
    for index, (value, reference) in enumerate(zip(actual_leaves, expected_leaves)):
        if isinstance(reference, torch.Tensor):
            if not isinstance(value, torch.Tensor):
                raise GraphValidationError(f"Output {index} is not a Tensor")
            if expected_layouts is not None and (value.stride(), value.storage_offset()) != expected_layouts[index]:
                raise GraphValidationError(f"Compiled graph changed the strides or storage offset of output {index}")
            reduced = bool(output_reductions[index]) if output_reductions is not None else reduction
            tolerances = {
                torch.float32: (1e-4, 1e-4 if reduced else 1e-5),
                torch.float16: (1e-2, 1e-2) if reduced else (1e-3, 1e-3),
                torch.bfloat16: (2e-2, 2e-2) if reduced else (1e-2, 1e-2),
            }
            rtol, atol = tolerances.get(reference.dtype, (0, 0))
            try:
                torch.testing.assert_close(value, reference, rtol=rtol, atol=atol, equal_nan=True)
            except AssertionError as error:
                raise GraphValidationError(f"Compiled graph output {index} failed correctness validation: {error}") from error
            if reference.is_floating_point():
                zero = (value == 0) & (reference == 0)
                if not torch.equal(torch.signbit(value)[zero], torch.signbit(reference)[zero]):
                    raise GraphValidationError(f"Compiled graph output {index} changed the sign of zero")
        elif type(value) is not type(reference) or value != reference:
            raise GraphValidationError(f"Compiled graph changed scalar output {index}: {value!r} != {reference!r}")


@phase("validation")
def validate_runner(runner: Callable, reference: Callable, inputs: Sequence[Any]) -> None:
    """Check output values, layout and storage aliasing on real inputs.

    Runtime/device errors intentionally escape. Only numerical or output-contract
    mismatches become GraphValidationError. Only optional candidates may be discarded.
    """
    with torch.no_grad():
        expected = reference(*inputs)
        # Even a plan with no view instructions can accidentally expose an
        # input or reuse an output. Cloning loses those aliases and may also
        # normalize strides and offsets, so capture both contracts first.
        aliases = _storage_groups(inputs, expected)
        layouts = [(v.stride(), v.storage_offset()) if isinstance(v, torch.Tensor) else None
                   for v in _pytree.tree_leaves(expected)]
        expected = _snapshot(expected)
        actual = runner(*inputs)
        _assert_outputs_close(
            actual,
            expected,
            reduction=bool(getattr(runner, "has_reduction", False)),
            output_reductions=getattr(runner, "output_reductions", None),
            expected_layouts=layouts,
        )
        if _storage_groups(inputs, actual) != aliases:
            raise GraphValidationError("Compiled graph changed output storage aliasing")
