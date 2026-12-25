"""CPU validation of FX partitioning, group bindings and execution without an NPU."""

import operator

import torch
import torch.nn.functional as F
from torch.fx.passes.fake_tensor_prop import FakeTensorProp

from torch_tilelang import make_backend, optimizer, regions, semantics
from torch_tilelang.device import Schedule
from torch_tilelang.exchange import read
from torch_tilelang.guards import validate_inputs
from torch_tilelang.ir import Value
from torch_tilelang.planning import plan
from torch_tilelang.runtime import TorchGraphRunner
from torch_tilelang.selection import FusionDecision, validate


def _evaluate(value, args):
    op = value.op
    if op in ("add", "sub", "mul", "div"):
        return getattr(operator, "truediv" if op == "div" else op)(*args)
    x, *rest = args
    if op == "broadcast":
        return x.expand(value.spec.shape)
    if op == "cast":
        return x.to(dtype=value.spec.torch_dtype)
    if op in ("mm", "bmm"):
        b = rest[0].transpose(-1, -2) if value.attrs[0] else rest[0]
        return torch.addmm(rest[1], x, b) if len(rest) > 1 else x @ b
    if op == "cat":
        return torch.cat(args, dim=value.attrs[0])
    if op == "gather":
        return x[:, rest[0], rest[1]]
    if op == "bag":
        return F.embedding_bag(x, *rest, mode="sum", include_last_offset=value.attrs[0])
    if op == "rms_norm":
        return F.rms_norm(x, x.shape[-1:], *rest, eps=value.attrs[0])
    if op in ("mean", "sum", "amax"):
        return getattr(x, op)(*value.attrs)
    if op == "softmax":
        return x.softmax(value.attrs[0])
    if op in ("gelu", "silu"):
        return getattr(F, op)(x)
    return getattr(torch, op)(x)


def _kernel(group):
    def run(*args):
        tensors = {v: x.t() if v.spec.transpose else x for v, x in zip(group.inputs, args)}
        for v in group.nodes:
            tensors[v] = _evaluate(v, [tensors[x] if isinstance(x, Value) else x for x in v.args])
        for v, out in zip(group.outputs, args[len(group.inputs) :], strict=True):
            out.copy_(tensors[v])

    return run


def _cpu_backend(monkeypatch, *, config=None, compiler=None):
    """Use real region isolation and runtime, replacing device execution and profiling."""

    def prepare(reference, inputs, device, cfg, pool):
        graph, groups = plan(semantics.trace(reference, inputs, matrix_matmul_only=True))
        program = pool.lower(graph, groups, Schedule())
        implementations = {f: _kernel(g) for f, g in zip(program.functions, groups, strict=True) if f is not None}
        runner = TorchGraphRunner(program, cfg, pool, compiler or (lambda f, _: implementations[f]))
        # NPU ReLU/add produce compact outputs even for transposed operands.
        expected = tuple(
            x.contiguous() if ref.op in ("relu", "add") and not ref.spec.transpose else x
            for x, ref in zip(reference(*inputs), graph.outputs, strict=True)
        )
        validate(runner(*inputs), expected, inputs)
        return optimizer.Result(runner, FusionDecision(False, "CPU validation"))

    monkeypatch.setattr(regions, "validate_inputs", lambda xs: validate_inputs(xs, require_npu=False))
    monkeypatch.setattr(optimizer, "prepare", prepare)
    return make_backend(config)


def kernel_count(mod):
    return sum(fn is not None for fn in read(mod).functions)


def _trace(fn, *args):
    gm = torch.fx.symbolic_trace(fn)
    FakeTensorProp(gm).propagate(*args)
    return gm


def _plan_from_shapes(monkeypatch, fn, shapes, dtype):
    inputs = tuple(torch.empty(shape, device="meta", dtype=dtype) for shape in shapes)
    gm = _trace(fn, *inputs)
    run = _cpu_backend(monkeypatch)(gm, inputs)
    return gm, inputs, run.graph_report


def _trace_ordered(fn, *args):
    from torch.fx.experimental.proxy_tensor import make_fx

    return make_fx(fn, tracing_mode="fake")(*args)


def _cpu_runner(gm, args):
    """Bind independent CPU implementations to a round trip through Relax."""
    from torch_tilelang import build_runner, fx_to_relax

    graph, groups = plan(semantics.trace(gm, args))
    mod = fx_to_relax(gm, args)
    program = read(mod)
    host = {}
    for group, fn in zip(groups, program.functions, strict=True):
        if fn is not None:
            assert fn.attrs["tl.operation"] == group.root.op
            host[str(fn.attrs["global_symbol"])] = _kernel(group)
    return build_runner(mod, kernel_compiler=lambda fn, _: host[str(fn.attrs["global_symbol"])])


def _cpu_kernel_compiler(func, _config):
    """Standalone kernels used by tests with an explicit launch contract."""
    op = str(func.attrs["global_symbol"]).split("_")[0]

    def run(*args):
        x, *rest, out = args
        if op == "relu":
            result = x.relu()
        elif op == "add":
            result = x + (rest[0] if rest else x)
        elif op == "multiply":
            result = x * (rest[0] if rest else x)
        elif op == "subtract":
            result = x - (rest[0] if rest else x)
        elif op == "sum":
            result = x.sum(-1)
        else:
            raise AssertionError("unknown standalone CPU kernel " + op)
        out.copy_(result)

    return run
