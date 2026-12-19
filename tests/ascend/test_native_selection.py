"""Check real native comparisons and reuse of measured execution plans."""

import json

import pytest
import torch

import tilelang.testing
from tests.ascend._targets import runtime_targets
from torch_tilelang import GraphConfig, make_backend
from torch_tilelang.compat import profiler


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("fn,shape", [
    (lambda x: x.relu(), (256, 1024)),
    (lambda x: (x + x).relu(), (7, 65)),
], ids=["single", "fusion"])
def test_native_comparison_profiles_whole_region(tmp_path, fn, shape, target, monkeypatch):
    native_sequences = []
    capture = profiler.capture_kernel_plans

    def observe(plans, *args, **kwargs):
        native = plans[-1].kernel_count is None
        result = capture(plans, *args, **kwargs)
        if native:
            native_sequences.append(result.names[-1])
        return result

    monkeypatch.setattr(profiler, "capture_kernel_plans", observe)
    x = torch.randn(shape, device="npu")
    config = GraphConfig(target=target, debug=str(tmp_path), compare_native=True)
    run = make_backend(config)(torch.fx.symbolic_trace(fn), (x,))
    torch.testing.assert_close(run(x), fn(x), check_stride=True)
    part, = run.graph_report.partitions
    decision = part.backend_decision
    assert decision is not None and part.fusion_decision is not None
    assert not part.fallback_calls and not part.fallback_reason
    assert part.compiled_calls + part.native_calls == 1
    report, = tmp_path.glob("graph-*/report.json")
    region, = json.loads(report.read_text())["partitions"].values()
    version, = region["versions"]
    assert not version["warnings"]
    comparison, = [event for event in version["events"] if event["stage"] == "Torch vs TileLang"]
    if not decision.candidate_device_ms:
        assert "measurement unavailable" in decision.reason and part.compiled
        return
    assert len(decision.baseline_device_ms) == len(decision.candidate_device_ms) == 3
    sequence, = native_sequences
    assert comparison["native_kernels"] == len(sequence) > 0
    assert part.kernel_count == version["device"]["selected_kernels"]
    assert part.compiled == decision.accepted
    rows = json.loads(report.with_name("summary.json").read_text())["rows"]
    assert len(rows) == len(version["launches"]) == part.kernel_count
    assert f"最终调用 · {part.kernel_count}" in (tmp_path / "graphs.html").read_text()
    if not decision.accepted:
        assert part.native_calls == 1 and part.execution_backend == "torch" and not part.kernels
        assert version["native_kernels"] == part.kernel_count
        assert tuple(row["kernel"] for row in rows) == sequence
        assert not any(row["tir"] for row in rows)
        assert all(node in rows[0]["fx"] for node in version["fx"])
        assert version["device"]["selected_device_ms"] == list(decision.baseline_device_ms)
    else:
        assert part.compiled_calls == 1 and len(part.kernels) == part.kernel_count
        assert [row["kernel"] for row in rows] == [k.name for k in part.kernels]

    # A retry after an unavailable fusion measurement can publish a new version.
    torch.testing.assert_close(run(-x), fn(-x), check_stride=True)
    assert part.compiled_calls + part.native_calls == 2


@tilelang.testing.requires_ascend
def test_native_winner_reuses_only_matching_signature(monkeypatch):
    calls = []

    def sample(plans, args, device, repeats, *, accept_short):
        size = args[0].numel()
        calls.append(size)
        assert plans[0].kernel_count == 1 and plans[1].kernel_count is None
        torch.testing.assert_close(plans[0](*args), plans[1](*args))
        return profiler.KernelCapture((("compiled",), ("native",)), ((2.,) * repeats, (1. if size == 8 else 3.,) * repeats))

    monkeypatch.setattr(profiler, "capture_kernel_plans", sample)
    gm = torch.fx.symbolic_trace(lambda x: x.relu())
    x = torch.arange(-4., 4., device="npu")
    run = make_backend(GraphConfig(compare_native=True))(gm, (x,))
    for arg in (x, -x, x[:4], -x[:4]):
        torch.testing.assert_close(run(arg), gm(arg))
    part, = run.graph_report.partitions
    assert calls == [8, 4]
    assert part.native_calls == part.compiled_calls == 2 and part.fallback_calls == 0
    assert part.compiled and part.backend_decision.accepted and len(part.kernels) == 1

    # Both cached plans must protect new inputs on the consuming stream.
    # Observe the allocator registration instead of racing address reuse.
    registered = []
    record_stream = torch.Tensor.record_stream

    def observe(value, stream):
        registered.append((value.data_ptr(), stream))
        return record_stream(value, stream)

    monkeypatch.setattr(torch.Tensor, "record_stream", observe)
    inputs = (x.clone(), x[:4].clone())
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        outputs = [run(value) for value in inputs]
    torch.npu.current_stream().wait_stream(stream)
    assert registered == [(value.data_ptr(), stream) for value in inputs]
    assert calls == [8, 4] and part.native_calls == part.compiled_calls == 3
    for value, result in zip(inputs, outputs):
        torch.testing.assert_close(result, gm(value))


@tilelang.testing.requires_ascend
def test_native_comparison_preserves_dynamic_index_checks(monkeypatch):
    gm = torch.fx.symbolic_trace(lambda x, i: x[:, i, i])
    x = torch.arange(24, device="npu", dtype=torch.float32).reshape(2, 3, 4)
    i = torch.tensor([0, 1], device="npu")
    monkeypatch.setattr(profiler, "capture_kernel_plans", lambda *a, **kw: pytest.fail("cannot bypass index checks"))
    run = make_backend(GraphConfig(compare_native=True))(gm, (x, i))
    torch.testing.assert_close(run(x, i), gm(x, i))
    part, = run.graph_report.partitions
    assert part.compiled and part.backend_decision is None
    i.fill_(3)
    with pytest.raises(IndexError, match="dimension 1"):
        run(x, i)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("compare_native", [None, False, True], ids=["default", "disabled", "enabled"])
def test_dynamo_profile_does_not_repeat_neighboring_mutation(compare_native):
    def activate(x):
        x.add_(1)
        return x.relu()

    torch._dynamo.reset()
    reports = []
    backend = make_backend()

    def capture(gm, inputs, **kwargs):
        run = backend(gm, inputs, **kwargs)
        reports.append(run.graph_report)
        return run

    x = torch.arange(-4., 4., device="npu")
    expected = x.clone()
    options = None if compare_native is None else {"compare_native": compare_native}
    run = torch.compile(activate, backend=capture, fullgraph=True, dynamic=False, options=options)
    for _ in range(2):
        torch.testing.assert_close(run(x), activate(expected))
        torch.testing.assert_close(x, expected)
    report, = reports
    part, = report.partitions
    assert part.targets == ("relu",) and not part.fallback_calls
    if compare_native:
        assert part.backend_decision is not None and part.compiled_calls + part.native_calls == 2
    else:
        assert part.backend_decision is None and part.compiled_calls == 2 and part.native_calls == 0
