"""GELU argument binding, static input contract and partition boundaries."""

import pytest
import torch
import torch.nn.functional as F
from torch.fx.passes.fake_tensor_prop import FakeTensorProp

from tests.unit.test_runtime import _cpu_backend, _cpu_kernel_compiler
from torch_tilelang import GraphConfig, fx_to_relax
from torch_tilelang.frontend import UnsupportedGraphError
from torch_tilelang.fusion import kernel_count


def _model(entry, mode):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.activation = torch.nn.GELU(approximate=mode)

        def forward(self, x):
            if entry == "module":
                return self.activation(input=x)
            if entry == "aten":
                return torch.ops.aten.gelu.default(self=x, approximate=mode)
            return F.gelu(input=x, approximate=mode)

    return torch.fx.symbolic_trace(Model())


@pytest.mark.parametrize("entry", ["functional", "module", "aten"])
def test_gelu_binds_supported_entry_points(entry):
    x = torch.empty(17, device="meta", dtype=torch.bfloat16)
    mod = fx_to_relax(_model(entry, "none"), (x,))
    assert kernel_count(mod) == 1 and mod["main"].ret_struct_info.dtype == "bfloat16"
    with pytest.raises(UnsupportedGraphError, match="approximate='none'"):
        fx_to_relax(_model(entry, "tanh"), (x,))


@pytest.mark.parametrize("shape,dtype,reason", [
    ((5,), torch.float32, "bfloat16"),
    ((5,), torch.float16, "bfloat16"),
    ((), torch.bfloat16, "non-scalar"),
    ((2**16, 2**15), torch.bfloat16, "32-bit"),
])
def test_gelu_accepts_only_its_supported_tensor_domain(shape, dtype, reason):
    x = torch.empty(shape, device="meta", dtype=dtype)
    with pytest.raises(UnsupportedGraphError, match=reason):
        fx_to_relax(torch.fx.symbolic_trace(lambda x: F.gelu(x)), (x,))


@pytest.mark.parametrize("policy", ["ordered", "conservative"])
@pytest.mark.parametrize("mode,dtype,compile_gelu", [
    ("none", torch.bfloat16, True), ("none", torch.float32, False), ("tanh", torch.bfloat16, False),
])
def test_gelu_partition_uses_intermediate_dtype_and_mode(monkeypatch, policy, mode, dtype, compile_gelu):
    graph = torch.fx.symbolic_trace(lambda x: torch.relu(F.gelu(x.to(dtype), approximate=mode)))
    x = torch.linspace(-3, 3, 15, dtype=torch.float32 if dtype == torch.bfloat16 else torch.bfloat16)
    FakeTensorProp(graph).propagate(x)
    compiled = []

    def compiler(func, config):
        name = str(func.attrs["global_symbol"])
        compiled.append(name)
        if name == "gelu":
            return lambda arg, out: out.copy_(F.gelu(arg))
        return _cpu_kernel_compiler(func, config)

    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy, strict=True), compiler=compiler)(graph, (x,))
    torch.testing.assert_close(run(x), graph(x), atol=0, rtol=0)
    assert ("gelu" in compiled) == compile_gelu
    assert any(name.startswith("relu") for name in compiled)
    assert all(part.fallback_calls == 0 for part in run.graph_report.partitions)
    if policy == "ordered":
        assert any(node.name == "gelu" for node in run.graph_report.native_nodes) != compile_gelu


def test_gelu_module_with_replaced_forward_is_opaque():
    gm = _model("module", "none")
    gm.activation.forward = lambda input: -input
    with pytest.raises(UnsupportedGraphError, match="standard GELU forward"):
        fx_to_relax(gm, (torch.zeros(5, dtype=torch.bfloat16),))
