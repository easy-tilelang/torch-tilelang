"""Fuse single-use, independent SIMT results into disjoint slices of a cat."""

from __future__ import annotations

from collections import Counter, defaultdict

from tilelang import tvm
from tvm import relax, tirx

from .debug import record
from .fusion import kernel_count
from .layout import OFFSET_ALIGNMENT_ATTR, TRANSPOSE_INPUTS_ATTR, TRANSPOSE_OUTPUTS_ATTR, TRANSPOSE_VIEWS_ATTR
from .liveness import StorageLiveness
from .schedules.ascend.concat import match_concat
from .schedules.ascend.producer_concat import MARKER, compose_concat


def _call(expr):
    if (isinstance(expr, relax.Call) and getattr(expr.op, "name", None) == "relax.call_tir"
            and len(expr.args) == 2 and isinstance(expr.args[1], relax.Tuple)):
        return expr
    return None


def _uses(expr):
    # Count edges, including repeated operands of one call and graph outputs.
    if isinstance(expr, relax.Var):
        yield expr
    elif isinstance(expr, relax.Tuple):
        for field in expr.fields:
            yield from _uses(field)
    elif isinstance(expr, relax.Call):
        for arg in expr.args:
            yield from _uses(arg)
    elif isinstance(expr, relax.TupleGetItem):
        yield from _uses(expr.tuple_value)
    else:
        yield from relax.analysis.free_vars(expr)


def _producers(mod, fields, bindings, uses):
    # Key by call site, never by GlobalVar. Follow tensor aliases and tuple
    # projections only. A view or another computation is a materialization boundary.
    slots = defaultdict(dict)
    for pos, value in enumerate(fields):
        index = None
        while isinstance(value, relax.Var) and value in bindings:
            expr = bindings[value]
            if isinstance(expr, relax.Var) and uses[value] == 1:
                value = expr
                continue
            if isinstance(expr, relax.TupleGetItem) and uses[value] == 1 and index is None:
                value, index = expr.tuple_value, expr.index
                continue
            call = _call(expr)
            if call is None:
                break
            info = call.struct_info
            if isinstance(info, relax.TupleStructInfo):
                if index is None or uses[value] != len(info.fields):
                    break
            elif uses[value] != 1 or index is not None:
                break
            slots[value][index or 0] = pos
            break
    for var, mapping in slots.items():
        call = bindings[var]
        count = len(call.struct_info.fields) if isinstance(call.struct_info, relax.TupleStructInfo) else 1
        if set(mapping) != set(range(count)):
            continue
        func = mod[call.args[0]]
        if not isinstance(func, tirx.PrimFunc) or len(func.params) != len(call.args[1].fields) + count:
            continue
        if func.attrs is not None and MARKER in func.attrs:
            continue
        yield call, func, tuple(mapping[i] for i in range(count))


def _rewrite_call(builder, mod, call, match, bindings, uses, config, select):
    fields = call.args[1].fields
    producers = tuple(_producers(mod, fields, bindings, uses))
    plan = compose_concat(match, producers, config)
    if plan is None:
        return None
    composite, absorbed, copies = plan
    kept = select(call, absorbed)
    if not kept:
        return None
    if len(kept) != len(absorbed):
        composite, absorbed, copies = compose_concat(match, (p for p in producers if p[0] in kept), config)
    # Preserve the original input ABI of each producer, including repeated
    # reads of one tensor. Remaining copies are in concatenation order.
    inputs = [x for producer in absorbed for x in producer.args[1].fields]
    inputs.extend(fields[i] for i in copies)
    gv = builder.add_func(composite, "producer_concat")
    value = builder.normalize(relax.call_tir(gv, inputs, out_sinfo=call.struct_info))
    return value, absorbed


def make_concat_candidate(mod: tvm.IRModule, config=None, *, notes: list[str] | None = None) -> tvm.IRModule | None:
    """Compose all eligible cats of a selected, legalized Relax partition."""
    main = mod["main"]
    body = main.body
    if not isinstance(body, relax.SeqExpr) or not main.is_pure:
        return None
    if main.attrs is not None and any(key in main.attrs for key in (
        OFFSET_ALIGNMENT_ATTR, TRANSPOSE_INPUTS_ATTR, TRANSPOSE_OUTPUTS_ATTR, TRANSPOSE_VIEWS_ATTR
    )):
        return None
    # Check each definition once. Avoid building a use map or a new module
    # when the selected partition has no standalone FP32 concatenations.
    matches = {}
    for gv, func in mod.functions.items():
        if not isinstance(func, tirx.PrimFunc) or len(func.params) < 3:
            continue
        # TVM labels standalone cat as kInjective (2). Unannotated functions
        # still go through the full computation check.
        if func.attrs is not None and int(func.attrs.get("op_pattern", 2)) != 2:
            continue
        match = match_concat(func)
        if match is not None and not match.widen and match.output.dtype == "float32":
            matches[gv] = match
    if not matches:
        return None

    liveness = None
    skipped = 0

    def select(consumer, producers):
        nonlocal liveness, skipped
        if liveness is None:
            liveness = StorageLiveness(body)
        kept = liveness.select(consumer, producers)
        skipped += len(producers) - len(kept)
        return kept

    uses = Counter(_uses(body.body))
    for block in body.blocks:
        for binding in block.bindings:
            uses.update(_uses(binding.value))
    builder = relax.BlockBuilder(mod)
    blocks = []
    absorbed_calls = {}
    for block in body.blocks:
        if not isinstance(block, relax.DataflowBlock):
            blocks.append(block)
            continue
        bindings = {}
        replacements = []
        for binding in block.bindings:
            call = _call(binding.value)
            if call is not None and call.args[0] in matches:
                plan = _rewrite_call(builder, mod, call, matches[call.args[0]], bindings, uses, config, select)
                if plan is not None:
                    value, absorbed = plan
                    absorbed_calls[binding.var.vid] = absorbed
                    replacements.append(relax.VarBinding(binding.var, value))
                    # A composite result can feed another cat as a copy only.
                    continue
            bindings[binding.var] = binding.value
            replacements.append(binding)
        blocks.append(relax.DataflowBlock(replacements))
    if skipped and notes is not None:
        notes.append(f"producer_concat skipped {skipped} producer(s) to limit peak live bytes")
    if not absorbed_calls:
        return None
    new_body = relax.SeqExpr(blocks, body.body)
    builder.update_func(mod.get_global_var("main"), relax.Function(main.params, new_body, main.ret_struct_info, attrs=main.attrs))
    candidate = relax.transform.DeadCodeElimination()(builder.get())
    if kernel_count(candidate) != kernel_count(mod) - sum(map(len, absorbed_calls.values())):
        return None
    record("regrouped", mod, candidate, absorbed_calls, "producer_concat")
    return candidate
