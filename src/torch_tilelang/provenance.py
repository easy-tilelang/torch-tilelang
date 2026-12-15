"""Recover launch provenance without inserting attributes into cacheable IR."""

from dataclasses import dataclass, field

from tvm import relax

from .layout import RESHAPE_OUTPUT_SYMBOL, RESHAPE_VIEW_SYMBOL, TRANSPOSE_VIEW_SYMBOL, storage_op


@dataclass(eq=False)
class _Value:
    op: str
    inputs: tuple
    owner: object = None
    sources: list = field(default_factory=list)


def _expand(func, args, *, groups=None, owner=None, origins=None):
    """Inline the pre-FuseTIR Relax functions separately at every call site."""
    values = dict(zip(func.params, args, strict=True))

    def visit(expr):
        if isinstance(expr, relax.Var):
            return values[expr]
        if isinstance(expr, relax.Constant):
            return _Value("constant", ())
        if isinstance(expr, relax.Tuple):
            return _Value("tuple", tuple(map(visit, expr.fields)))
        if isinstance(expr, relax.TupleGetItem):
            base = visit(expr.tuple_value)
            if base.op == "tuple":
                return base.inputs[int(expr.index)]
            return _Value(f"item{expr.index}", (base,))
        if isinstance(expr, relax.SeqExpr):
            for block in expr.blocks:
                for binding in block.bindings:
                    value = visit(binding.value)
                    values[binding.var] = value
                    if origins:
                        target = value.inputs[0] if value.op.startswith("item") else value
                        target.sources.extend(origins.get(binding.var.vid, ()))
            return visit(expr.body)
        if isinstance(expr, relax.Call):
            if storage_op(expr) == RESHAPE_OUTPUT_SYMBOL:
                # The FX operation owns the kernel that produced this buffer.
                return visit(expr.args[1])
            if getattr(expr.op, "name", None) == "relax.call_tir":
                name = expr.args[0].name_hint
                inputs = tuple(map(visit, expr.args[1].fields))
                if groups and name in groups:
                    return _expand(groups[name], inputs, owner=expr)
                return _Value(name, inputs, expr if owner is None else owner)
            if getattr(expr.op, "name", None) == "relax.call_pure_packed":
                return _Value(str(expr.args[0].global_symbol), tuple(map(visit, expr.args[1:])))
        raise ValueError(f"Unsupported provenance expression {type(expr).__name__}")

    return visit(func.body)


def launch_sources(before, after, groups, origins):
    """Match DAGs from outputs to inputs. Never zip FX nodes with kernel names."""
    inputs = [_Value(f"input{i}", ()) for i in range(len(before.params))]
    pending = [(_expand(before, inputs, origins=origins), _expand(after, inputs, groups=groups))]
    visited = set()
    result, views = {}, set()
    while pending:
        left, right = pending.pop()
        if (left, right) in visited:
            continue
        visited.add((left, right))
        if left.op != right.op or len(left.inputs) != len(right.inputs):
            raise ValueError(f"Cannot reconcile Relax producers {left.op} and {right.op}")
        if right.owner is not None:
            result.setdefault(right.owner, set()).update(left.sources)
        if right.op in (RESHAPE_VIEW_SYMBOL, TRANSPOSE_VIEW_SYMBOL):
            views.update(left.sources)
        pending.extend(zip(left.inputs, right.inputs))
    return result, views
