"""Shared FX graphs and CPU kernels for hardware-free backend tests."""

import pytest
import torch
from torch.fx.passes.fake_tensor_prop import FakeTensorProp

from tests._ir import nodes
from torch_tilelang import GraphConfig, backend, build_runner, frontend, make_backend
from torch_tilelang.compat.tilelang import resolve_graph_context
from torch_tilelang.frontend import UnsupportedGraphError, validate_inputs
from tvm import tirx


def _cpu_kernel_compiler(func, _config):
    name = str(func.attrs["global_symbol"]).removeprefix("tir_")
    if name.startswith("fused_"):
        raise UnsupportedGraphError("This CPU test compiler implements individual operations")
    constants = [float(node.value) for node in nodes(func, tirx.FloatImm)]
    stores = nodes(func, tirx.BufferStore)
    is_copy = len(stores) == 1 and isinstance(stores[0].value, tirx.BufferLoad)

    def kernel(*args):
        inputs, output = args[:-1], args[-1]
        if is_copy and name.startswith(("multiply", "divide")):
            value = inputs[0]
        elif name.startswith("add"):
            value = inputs[0] + inputs[1] if len(inputs) > 1 else inputs[0] + constants[0]
        elif name.startswith("multiply"):
            value = inputs[0] * inputs[1] if len(inputs) > 1 else inputs[0] * (constants[0] if constants else inputs[0])
        elif name.startswith("square"):
            value = inputs[0].square()
        elif name.startswith("subtract"):
            value = inputs[0] - inputs[1] if len(inputs) > 1 else inputs[0] - constants[0]
        elif name.startswith("divide"):
            if len(inputs) > 1:
                value = inputs[0] / inputs[1]
            else:
                division, = nodes(func, tirx.Div)
                lhs, rhs = (float(arg.value) if isinstance(arg, tirx.FloatImm) else inputs[0] for arg in (division.a, division.b))
                value = torch.div(lhs, rhs)
        elif name.startswith("relu"):
            value = torch.relu(inputs[0])
        elif name.startswith("negative"):
            value = torch.neg(inputs[0])
        elif name.startswith("concatenate"):
            dim = next((i for i, size in enumerate(output.shape) if size != inputs[0].shape[i]), 0)
            value = torch.cat(inputs, dim=dim)
        elif name.startswith(("astype", "cast")):
            value = inputs[0].to(output.dtype)
        elif name.startswith("matmul"):
            value = inputs[0].float() @ inputs[1].float()
        elif name.startswith("sum"):
            value = inputs[0].sum(-1).reshape(output.shape)
        elif name.startswith("mean"):
            value = inputs[0].mean(-1).reshape(output.shape)
        elif name.startswith("max"):
            value = inputs[0].amax(-1).reshape(output.shape)
        elif name.startswith("exp"):
            value = inputs[0].exp()
        elif name.startswith("rsqrt"):
            value = inputs[0].rsqrt()
        else:
            raise AssertionError(f"CPU test compiler has no implementation for {name}")
        output.copy_(value)

    return kernel


def _cpu_backend(monkeypatch, *, config=None, compiler=_cpu_kernel_compiler):
    _require_native_ascend(config)

    def validate_cpu(inputs, **options):
        options["require_npu"] = False
        return validate_inputs(inputs, **options)

    monkeypatch.setattr(backend, "validate_inputs", validate_cpu)
    monkeypatch.setattr(frontend, "validate_inputs", validate_cpu)
    monkeypatch.setattr(backend, "build_runner", lambda mod, cfg, **kw: build_runner(mod, cfg, kernel_compiler=compiler, **kw))
    return make_backend(config)


def _require_native_ascend(config=None):
    try:
        resolve_graph_context(config or GraphConfig())
    except UnsupportedGraphError:
        pytest.skip("This backend test needs an Ascend-enabled TileLang build, but does not need an NPU")


def _trace(fn, *args):
    """Preserve Python operator targets and populate FX tensor metadata."""
    gm = torch.fx.symbolic_trace(fn)
    FakeTensorProp(gm).propagate(*args)
    return gm


def _trace_ordered(fn, *args):
    from torch.fx.experimental.proxy_tensor import make_fx

    # Propagate shape, stride and storage offset without touching the actual cache.
    return make_fx(fn, tracing_mode="fake")(*args)


def _plan_from_shapes(monkeypatch, fn, shapes, dtype):
    inputs = tuple(torch.empty(shape, device="meta", dtype=dtype) for shape in shapes)
    gm = _trace(fn, *inputs)
    run = _cpu_backend(monkeypatch)(gm, inputs)
    return gm, inputs, run.graph_report
