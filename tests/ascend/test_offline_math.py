"""Independent execution of static FX exports on real device targets."""

import torch
from torch.nn import functional as F

import tilelang.testing
from tests.ascend._targets import assert_kernel_backends, runtime_targets
from torch_tilelang import GraphConfig, build_runner, fx_to_relax


@tilelang.testing.requires_ascend
@runtime_targets
def test_exported_math_repeat_and_scalar_reductions(target):
    def compute(x, y):
        return (
            x.abs(),
            x.sign(),
            x.reciprocal(),
            torch.min(x, y),
            torch.max(x, y),
            x.clamp(-0.5, 0.75),
            F.hardsigmoid(x),
            F.hardswish(x),
            F.relu6(x),
            F.leaky_relu(x, 0.125),
            F.elu(x, 2),
            F.selu(x),
            x.repeat(2, 4),
            x.sum(),
            x.mean(),
        )

    x = torch.linspace(-6, 6, 51, device="npu").view(3, 17)
    graph = fx_to_relax(torch.fx.symbolic_trace(compute), (x, -x))
    runner = build_runner(graph, GraphConfig(target=target))
    assert_kernel_backends(runner.kernels.values(), target)
    for args in [(x, -x), (x + 1, x - 2)]:
        torch.testing.assert_close(runner(*args), compute(*args), rtol=1e-5, atol=1e-5, check_stride=True)
