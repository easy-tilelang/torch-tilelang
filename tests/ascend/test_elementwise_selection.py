"""Exercise scalar/vector and full-grid/tail choices on actual NPU plans."""

import json

import pytest
import torch
import torch.nn.functional as F

import tilelang.testing
from tests.ascend._targets import runtime_targets
from torch_tilelang import GraphConfig, make_backend


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("heavy", [True, False], ids=["arithmetic", "full-tiles"])
def test_fused_elementwise_chain_is_validated_before_native(tmp_path, target, heavy):
    device = torch.device("npu:0")
    cores = torch.npu.get_device_properties(device).vector_core_num
    assert cores > 0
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
    (part,) = run.graph_report.partitions
    assert not part.fallback_calls and part.backend_decision is not None
    (report,) = tmp_path.glob("graph-*/report.json")
    (region,) = json.loads(report.read_text())["partitions"].values()
    (version,) = region["versions"]
    assert not version["warnings"]
    events = version["events"]
    assert [e["stage"] for e in events[-2:]] == ["算子融合", "Torch vs TileLang"]
    if "measurement unavailable" not in part.fusion_decision.reason:
        trials = events[:-2]
        assert len(trials) == (2 if heavy else 1)
        assert all(t["kernels"] == 1 and t["stage"] == "fusion" for t in trials)
        assert all(len(t["decision"]["candidate_device_ms"]) == 3 for t in trials)
    assert version["device"]["baseline_kernels"] == 2
    assert version["device"]["selected_kernels"] == part.kernel_count
    for e in events[-2:]:
        if "measurement unavailable" in e["reason"]:
            assert not e["accepted"]
        else:
            assert len(e["candidate_device_ms"]) == len(e["baseline_device_ms"]) >= 3
    torch.testing.assert_close(run(-x), fn(-x), rtol=0, atol=0, check_stride=True)
    assert part.compiled_calls + part.native_calls == 2


@tilelang.testing.requires_ascend
@pytest.mark.parametrize(
    "fn,options,expected",
    [
        pytest.param(lambda x: F.gelu(x), {}, [(1, 1)], id="single-default"),
        pytest.param(lambda x: F.gelu(x), {"compare_native": True}, [(1, 1)], id="single-native"),
        # Independent outputs can run together. The scalar activation uses a separate schedule.
        pytest.param(lambda x: (F.gelu(x), x + x), {"compare_native": True}, [(2, 1, 2)], id="independent"),
    ],
)
def test_each_schedule_is_measured_once_before_plan_reuse(monkeypatch, fn, options, expected):
    from torch_tilelang.compat import profiler

    device = torch.device("npu:0")
    cores = torch.npu.get_device_properties(device).vector_core_num
    assert cores > 0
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
    if options.get("compare_native"):
        assert captures[-1][0] in expected[0] and captures[-1][1] is None
        captures.pop()
    assert captures == expected
