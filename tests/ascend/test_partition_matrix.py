"""Fixed device cases for schedule, layout and execution-plan regressions."""

import pytest
import torch
import torch.nn.functional as F

import tilelang.testing
from tests.ascend._helpers import _capture_backend
from torch_tilelang import GraphConfig, make_backend


def _chain(x):
    for _ in range(4):
        x = x * 0.75 + 1.0
    return x


def _two_paths(x, y):
    return F.gelu(x) + x, _chain(y)


def _activation(x, bias):
    return (x + bias).relu() * bias


@tilelang.testing.requires_ascend
@pytest.mark.parametrize(
    "fn,shapes,dtype",
    [
        *[pytest.param(_two_paths, ((224, 256), (n, 256)), torch.bfloat16, id=f"independent-{n}") for n in (224, 168, 57)],
        pytest.param(lambda x, y: (_chain(x), y + y), ((57, 256), (228, 256)), torch.bfloat16, id="independent-add"),
        *[pytest.param(lambda x: F.gelu(x) + x, ((n, 256),), torch.bfloat16, id=f"gelu-add-{n}") for n in (57, 224, 225, 228, 256)],
        pytest.param(lambda x: x.relu() + x, ((228, 256),), torch.bfloat16, id="relu-add"),
        pytest.param(_chain, ((57, 256),), torch.bfloat16, id="chain"),
        *[pytest.param(lambda x: F.gelu(x).relu(), ((n, 256),), torch.bfloat16, id=f"gelu-relu-{n}") for n in (57, 64)],
        pytest.param(lambda x: x.relu(), ((228, 256),), torch.bfloat16, id="relu"),
        pytest.param(_activation, ((57, 256), (256,)), torch.float16, id="broadcast-half"),
        pytest.param(_activation, ((7, 65), (65,)), torch.float32, id="broadcast-tail"),
        pytest.param(lambda x, b: F.gelu(x[::2]) + b, ((256, 1024), (1024,)), torch.bfloat16, id="slice"),
    ],
)
def test_warm_partition_outputs_and_selection(fn, shapes, dtype):
    torch._dynamo.reset()
    backend, reports = _capture_backend(GraphConfig(compare_native=True))

    run = torch.compile(fn, backend=backend, dynamic=False, fullgraph=True)
    # Both calls must carry the same inference dispatch keys for Dynamo.
    with torch.inference_mode():
        args = tuple(torch.randn(shape, dtype=dtype, device="npu") for shape in shapes)
        for trial in (args, tuple(-x for x in args)):
            torch.testing.assert_close(run(*trial), fn(*trial), check_stride=True, rtol=0, atol=0)
    (report,) = reports
    assert report.partitions and not report.fallback_reason
    for part in report.partitions:
        assert not part.fallback_calls and part.compiled_calls + part.native_calls == 2
        assert part.backend_decision is not None and part.kernel_count > 0


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("layout", [False, True], ids=["shape", "alignment"])
def test_partition_plan_reuse_and_eviction(monkeypatch, layout):
    from itertools import product
    from torch_tilelang.regions import Region
    from torch_tilelang.compat import profiler

    capture = profiler.capture_kernel_plans
    calls = []

    def observe(plans, *args, **kwargs):
        calls.append(tuple(p.kernel_count for p in plans))
        return capture(plans, *args, **kwargs)

    monkeypatch.setattr(profiler, "capture_kernel_plans", observe)
    if layout:
        n = 228 * 256
        x, y = [torch.randn(n + 8, dtype=torch.bfloat16, device="npu") for _ in range(2)]
        examples = [(x[i : i + n].view(-1, 256), y[j : j + n].view(-1, 256)) for i, j in product((0, 1, 4), repeat=2)]
        hot_count = len(examples)
        fn = torch.add
    else:
        monkeypatch.setattr(Region, "PLAN_LIMIT", 3)
        hot_count = Region.PLAN_LIMIT
        examples = [(torch.randn(57 + i, 256, dtype=torch.bfloat16, device="npu"),) for i in range(hot_count + 1)]
        fn = F.gelu
    gm = torch.fx.symbolic_trace((lambda x, y: fn(x, y)) if layout else (lambda x: fn(x)))
    run = make_backend(GraphConfig(compare_native=True))(gm, examples[0])

    def check(order, misses):
        calls.clear()
        for i in order:
            args = examples[i]
            torch.testing.assert_close(run(*args), fn(*args), check_stride=True, rtol=0, atol=0)
        # A cold plan may first compare two TileLang schedules. It compares
        # the winner to the native function exactly once.
        assert calls.count((1, None)) == misses
        assert all(seq in ((1, None), (1, 1)) for seq in calls)
        assert calls.count((1, 1)) <= misses

    check(range(hot_count), hot_count)
    check(range(hot_count), 0)
    if not layout:
        # Refresh the first shape so inserting one more evicts the second.
        check([0], 0)
        check([hot_count], 1)
        check([0], 0)
        check([1], 1)
