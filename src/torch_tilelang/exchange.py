"""Lossless exchange of static launch programs through Relax call_tir."""

from __future__ import annotations

from math import prod

from tilelang import tvm
from tvm import relax, tirx

from .errors import UnsupportedGraphError
from .ir import Graph, Group, Spec, Value, transform
from .runtime import Program


def _tensor(spec):
    return relax.TensorStructInfo(spec.shape, spec.dtype)


def _pack(objects):
    if isinstance(objects, tuple):
        return relax.Tuple([_pack(x) for x in objects])
    return objects


def write(program: Program, *, offset_alignments=()) -> tvm.IRModule:
    graph = program.graph
    bb = relax.BlockBuilder()
    constants = {v: relax.Constant(data) for v, data in program.constants}
    inputs = tuple(v for v in graph.inputs if v not in constants)
    params = {v: relax.Var(v.name or f"input_{i}", _tensor(v.spec)) for i, v in enumerate(inputs)}
    values = params | constants
    attrs = {
        "tl.alignment": [v.spec.alignment for v in inputs],
        "tl.transpose": [int(v.spec.transpose) for v in inputs],
        "tl.matrix_types": sorted(program.matrix_types),
        "tl.autocast": int(program.autocast_sensitive),
        "tl.fresh_views": [i for i, g in enumerate(program.groups) if g.root.attrs == ("fresh",)],
    }
    if offset_alignments:
        attrs["tl.offset_alignment"] = list(offset_alignments)
    symbols = {}
    legalize = False
    with bb.function("main", params=list(params.values()), attrs=attrs):
        for group, func in zip(program.groups, program.functions, strict=True):
            args = [values[p] for p in group.inputs]
            root = group.root
            if root.op == "relax":
                legalize = True
                values[root] = bb.emit(root.attrs[0](*(values[p] for p in root.parents)))
                continue
            if func is None:
                if root.spec.transpose != group.inputs[0].spec.transpose:
                    expr = relax.op.permute_dims(args[0], axes=[1, 0])
                else:
                    expr = relax.op.reshape(args[0], root.spec.shape)
                values[root] = bb.emit(expr)
                continue
            if func not in symbols:
                symbol = str(func.attrs["global_symbol"])
                kernel = func.without_attr("global_symbol").with_attr("tl.operation", root.op)
                symbols[func] = bb.add_func(kernel, symbol)
            results = [_tensor(v.spec) for v in group.outputs]
            call = bb.emit(relax.call_tir(symbols[func], args, out_sinfo=results))
            for i, v in enumerate(group.outputs):
                values[v] = call if len(results) == 1 else bb.emit(relax.TupleGetItem(call, i))
        bb.emit_func_output(_pack(transform(graph.outputs, values.__getitem__)))
    mod = bb.get()
    if legalize:
        mod = relax.transform.LegalizeOps(skip_ops=["relax.reshape", "relax.permute_dims"])(mod)
        for symbol, fn in mod.functions.items():
            if isinstance(fn, tirx.PrimFunc) and not (fn.attrs or {}).get("tl.operation"):
                mod[symbol] = fn.with_attr("tl.operation", "relax")
    return mod


def _spec(info):
    if not isinstance(info, relax.TensorStructInfo) or not isinstance(info.shape, relax.ShapeExpr):
        raise UnsupportedGraphError("expected a statically shaped tensor")
    if any(not isinstance(d, tirx.IntImm) or d.value <= 0 for d in info.shape.values):
        raise UnsupportedGraphError("expected positive static dimensions")
    dtype = str(info.dtype)
    if dtype not in ("float16", "float32", "bfloat16", "int32", "int64"):
        raise UnsupportedGraphError(f"unsupported buffer dtype {dtype}")
    return Spec(tuple(map(int, info.shape.values)), dtype)


def _check_abi(func, refs):
    if not isinstance(func, tirx.PrimFunc) or len(func.params) != len(refs):
        raise UnsupportedGraphError("call_tir tensor arity mismatch")
    for param, ref in zip(func.params, refs):
        if param not in func.buffer_map:
            raise UnsupportedGraphError("scalar kernel parameters are unsupported")
        buf = func.buffer_map[param]
        if tuple(map(int, buf.shape)) != ref.spec.physical or str(buf.dtype) != ref.spec.dtype:
            raise UnsupportedGraphError("call_tir tensor shape or dtype mismatch")
        dense = tuple(prod(ref.spec.physical[i + 1 :]) for i in range(len(ref.spec.physical)))
        if (buf.strides and tuple(map(int, buf.strides)) != dense) or int(buf.elem_offset) != 0:
            raise UnsupportedGraphError("kernel buffers must be compact and zero-based")


class _Decoder:
    def __init__(self, mod):
        self.mod = mod
        self.fresh_views = set(map(int, (mod["main"].attrs or {}).get("tl.fresh_views", ())))
        self.env = {}
        self.functions = []
        self.groups = []
        self.constants = []
        self.calls = []

    def expression(self, expr):
        if isinstance(expr, relax.Var):
            return self.env[expr]
        if isinstance(expr, relax.Tuple):
            return tuple(self.expression(x) for x in expr.fields)
        if isinstance(expr, relax.TupleGetItem):
            return self.expression(expr.tuple_value)[expr.index]
        if isinstance(expr, relax.SeqExpr):
            for block in expr.blocks:
                for binding in block.bindings:
                    if not isinstance(binding, relax.VarBinding):
                        raise UnsupportedGraphError("only static variable bindings are supported")
                    self.env[binding.var] = self.expression(binding.value)
            return self.expression(expr.body)
        if isinstance(expr, relax.Constant):
            if expr not in self.env:
                ref = self.env[expr] = Value("constant", _spec(expr.struct_info))
                self.constants.append((ref, expr.data))
            return self.env[expr]
        if isinstance(expr, relax.Call) and isinstance(expr.op, tvm.ir.Op):
            name = expr.op.name
            if name == "relax.call_tir":
                return self.call(expr)
            if name in ("relax.reshape", "relax.permute_dims"):
                ref = self.expression(expr.args[0])
                spec = _spec(expr.struct_info)
                if name == "relax.permute_dims":
                    if len(spec.shape) != 2 or spec.shape != ref.spec.shape[::-1] or tuple(map(int, expr.attrs.axes)) != (1, 0):
                        raise UnsupportedGraphError("only matrix transpose views supported")
                    spec = Spec(spec.shape, spec.dtype, not ref.spec.transpose)
                elif ref.spec.transpose or prod(spec.shape) != ref.spec.size:
                    raise UnsupportedGraphError("reshape must preserve contiguous storage")
                view = Value("view", spec, (ref,), ("fresh",) if len(self.groups) in self.fresh_views else ())
                self.groups.append(Group((ref,), (view,), (view,)))
                self.functions.append(None)
                return view
        raise UnsupportedGraphError(f"unsupported static Relax expression {type(expr).__name__}")

    def call(self, expr):
        if len(expr.args) != 2:
            raise UnsupportedGraphError("call_tir scalar parameters are unsupported")
        symbol, operands = expr.args
        func = self.mod[symbol]
        args = self.expression(operands)
        if isinstance(args, Value):
            args = (args,)
        info = expr.struct_info
        multiple = isinstance(info, relax.TupleStructInfo)
        op = str(func.attrs.get("tl.operation", "kernel")) if func.attrs else "kernel"
        outputs = tuple(Value(op, _spec(s), args) for s in (info.fields if multiple else (info,)))
        _check_abi(func, args + outputs)
        self.calls.append((expr, outputs))
        self.groups.append(Group(args, outputs, outputs))
        self.functions.append(func.with_attr("global_symbol", symbol.name_hint))
        return outputs if multiple else outputs[0]


def read(mod):
    main = mod["main"]
    attrs = main.attrs or {}
    decoder = _Decoder(mod)
    transpose = attrs.get("tl.transpose", [0] * len(main.params))
    align = attrs.get("tl.alignment", [1] * len(main.params))
    for param, flag, width in zip(main.params, transpose, align, strict=True):
        spec = _spec(param.struct_info)
        decoder.env[param] = Value("input", Spec(spec.shape, spec.dtype, bool(int(flag)), int(width)), name=param.name_hint)
    inputs = tuple(decoder.env.values())
    graph = Graph(inputs, decoder.expression(main.body))
    return Program(
        graph,
        tuple(decoder.groups),
        tuple(decoder.functions),
        tuple(decoder.constants),
        frozenset(map(str, attrs.get("tl.matrix_types", ()))),
        bool(int(attrs.get("tl.autocast", 0))),
        tuple(decoder.calls),
    )
