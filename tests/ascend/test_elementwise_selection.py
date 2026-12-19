"""Exercise scalar/vector and full-grid/tail choices on actual NPU plans."""

import json

import pytest
import torch
import torch.nn.functional as F

import tilelang.testing
from tests.ascend._targets import runtime_targets
from torch_tilelang import GraphConfig, make_backend
from torch_tilelang.config import device_vector_cores


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("heavy", [True, False], ids=["arithmetic", "full-tiles"])
def test_competing_elementwise_schedules_are_validated_before_native(tmp_path, target, heavy):
    device = torch.device("npu:0")
    cores = device_vector_cores(device)
    if not cores or cores < 6:
        pytest.skip("Need a known multi-core device for conflicting launch choices")
    if heavy:
        def fn(x):
            return F.gelu(x) + x

        rows = cores + 1
    else:
        def fn(x):
            return x.relu() + x

        # An odd multiple of three tiles would require an extra trip for
        # exact coverage when dividing the work over at most 'cores' groups.
        rows = 4 * next(n for n in range(cores + 1, 2 * cores + 1) if n % 6 == 3)
    x = torch.randn(rows, 256, dtype=torch.bfloat16, device=device)
    config = GraphConfig(target=target, debug=str(tmp_path), compare_native=True)
    run = make_backend(config)(torch.fx.symbolic_trace(fn), (x,))
    torch.testing.assert_close(run(x), fn(x), rtol=0, atol=0, check_stride=True)
    part, = run.graph_report.partitions
    assert not part.fallback_calls and part.backend_decision is not None
    report, = tmp_path.glob("graph-*/report.json")
    region, = json.loads(report.read_text())["partitions"].values()
    version, = region["versions"]
    assert not version["warnings"]
    events = version["events"]
    assert not any(e["stage"] in ("schedule validation", "schedule compilation") for e in events)
    if "measurement unavailable" in part.fusion_decision.reason:
        pytest.skip("Device timer unavailable")
    trials = [e for e in events if e["stage"] == "elementwise schedule"]
    # Only GELU has a competing launch in the short arithmetic chain.
    # With full tiles both unfused kernels can also switch independently.
    mixed = [(e["changed"], e["groups"]) for e in events if e["stage"] == "mixed schedule"]
    assert mixed == ([] if heavy else [(1, 2), (1, 2)])
    assert len(trials) == (2 if heavy else 4)
    assert all(len(e["decision"]["candidate_device_ms"]) == 3 for e in trials)
    stages = [e["stage"] for e in events]
    assert stages.index("elementwise schedule") < stages.index("initial fusion") < stages.index("Torch vs TileLang")
    torch.testing.assert_close(run(-x), fn(-x), rtol=0, atol=0, check_stride=True)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("fn,options,expected", [
    pytest.param(lambda x: F.gelu(x), {}, [(1, 1)], id="single-default"),
    pytest.param(lambda x: F.gelu(x), {"compare_native": True}, [(1, 1, None)], id="single-native"),
    # Independent outputs leave the graph unchanged. Only GELU has an alternate
    # schedule, so compare the two plans once before the native comparison.
    pytest.param(lambda x: (F.gelu(x), x + x), {"compare_native": True}, [(2, 2), (2, None)], id="independent"),
])
def test_each_schedule_is_measured_once_before_plan_reuse(monkeypatch, fn, options, expected):
    from torch_tilelang.compat import profiler

    device = torch.device("npu:0")
    cores = device_vector_cores(device)
    if not cores:
        pytest.skip("Unknown vector core count")
    captures = []
    capture = profiler.capture_kernel_plans

    def observe(plans, *args, **kwargs):
        captures.append(tuple(p.kernel_count for p in plans))
        return capture(plans, *args, **kwargs)

    monkeypatch.setattr(profiler, "capture_kernel_plans", observe)
    x = torch.randn(cores + 1, 256, dtype=torch.bfloat16, device=device)
    run = make_backend(GraphConfig(**options))(torch.fx.symbolic_trace(fn), (x,))
    for v in (x, -x, x):
        torch.testing.assert_close(run(v), fn(v), rtol=0, atol=0, check_stride=True)
    assert captures == expected
