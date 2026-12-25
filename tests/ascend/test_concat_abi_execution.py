"""Run direct writes through the packed host ABI with colliding input names."""

import torch

import tilelang.testing
from tests.ascend._targets import assert_kernel_backends, runtime_targets
from torch_tilelang import GraphConfig, build_runner, fx_to_relax
from torch_tilelang.concat_fusion import make_concat_candidate


@tilelang.testing.requires_ascend
@runtime_targets
def test_distinct_constants_and_repeated_reads(target):
    class Combine(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("a", torch.full((7, 8), 2.0))
            self.register_buffer("b", torch.full((7, 12), -3.0))

        def forward(self, x, y, z):
            return torch.cat([x + self.a, x, y + self.b, z.relu(), x.relu()], 1)

    model = torch.fx.symbolic_trace(Combine())
    args = [torch.arange(7 * n, dtype=torch.float32).reshape(7, n) - i for i, n in enumerate((8, 12, 8))]
    # Import on CPU to retain both constants as distinct Relax operands.
    candidate = make_concat_candidate(fx_to_relax(model, args))
    runner = build_runner(candidate, GraphConfig(target=target))
    assert runner.kernel_count == 1
    assert_kernel_backends(runner.kernels.values(), target)
    for inputs in (args, [x.neg() for x in args]):
        actual = runner(*(x.to("npu") for x in inputs))
        torch.testing.assert_close(actual.cpu(), model(*inputs), rtol=0, atol=0)
