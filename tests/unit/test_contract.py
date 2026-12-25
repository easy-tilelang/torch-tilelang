"""Observable contracts of the standalone runner returned by the public API."""

import pytest
import torch

from torch_tilelang import build_runner, fx_to_relax


def _runner(fn, x):
    graph = torch.fx.symbolic_trace(fn)
    mod = fx_to_relax(graph, (x,))
    return build_runner(mod, kernel_compiler=lambda func, config: lambda *args: None)


def test_runner_metadata_and_context():
    x = torch.ones(4, 6)
    run = _runner(lambda a: (a, a.sum(1).relu(), a.reshape(2, 12)), x)
    assert run.check_context((x,), device=x.device) == x.device
    assert run.reshape_inputs == (0,)
    assert run.output_reductions == (False, True, False)
    assert run.input_specs[0].dtype == torch.float32
    assert run.input_specs[0].shape == (4, 6)
    assert len(run.output_specs) == 2
    for call, (spec,) in run.output_specs.items():
        assert call.op.name == "relax.call_tir"
        assert spec.dtype == torch.float32 and spec.shape == (4,)


@pytest.mark.parametrize("offset, expected", [(0, 0), (1, 1), (2, 1), (4, 4)])
def test_offset_alignment_metadata(offset, expected):
    x = torch.arange(16.0)[offset : offset + 8]
    run = _runner(lambda a: a + 1, x)
    assert run.input_alignments == (expected,)
    assert run.output_reductions == (False,)
