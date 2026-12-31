"""Revisit cached plans through the normal Ascend backend."""

from contextlib import contextmanager

import pytest
import torch

import tilelang.testing
from tests.ascend._helpers import _capture_backend
from tests.ascend._targets import runtime_targets
from torch_tilelang import GraphConfig, make_backend
from torch_tilelang.compat import profiler
from torch_tilelang.errors import MeasurementUnavailableError


@tilelang.testing.requires_ascend
def test_partitions_share_one_monitor_when_flush_delivers_records(monkeypatch):
    mspti = pytest.importorskip("mspti")
    x = torch.randn(64, 256, device="npu")
    bias = torch.randn(256, device="npu")
    if not hasattr(mspti.KernelMonitor, "flush_all") or profiler._current_mspti_stream() is None:
        pytest.skip("MSPTI stream filtering and flushing required")
    gm = torch.fx.symbolic_trace(lambda x, b: torch.relu(torch.sin(torch.relu(x + b)) * b))
    run = make_backend()(gm, (x, bias))
    parts = run.graph_report.partitions
    assert len(parts) == 2
    events = []
    delivered_on_stop = []
    monitor = mspti.KernelMonitor

    def tracked_monitor():
        instance = monitor()
        stop = instance.stop

        def tracked_stop():
            events.append("stop")
            records = profiler._local.trace.records
            before = len(records)
            status = stop()
            delivered_on_stop.append(len(records) - before)
            return status

        events.append("create")
        instance.stop = tracked_stop
        return instance

    monkeypatch.setattr(mspti, "KernelMonitor", tracked_monitor)
    for value in (x, -x):
        torch.testing.assert_close(run(value, bias), gm(value, bias))
        assert all(p.fusion_decision.candidate_device_ms for p in parts)
        # A successful flush can leave every record in a device buffer.
        # A second subscription is necessary only when stop delivered data.
        sessions = 2 if delivered_on_stop[0] else 1
        assert events == ["create", "stop"] * sessions
        assert not profiler.profiling_active()


@contextmanager
def _external_kernel_names():
    try:
        from mspti import KernelMonitor, MsptiResult
    except (ImportError, OSError):
        pytest.skip("MSPTI unavailable")

    names = []

    def collect(event):
        if event.type.startswith("KERNEL"):
            names.append(event.name)

    monitor = KernelMonitor()
    torch.npu.synchronize()
    if monitor.start(collect) != MsptiResult.MSPTI_SUCCESS:
        pytest.skip("Cannot start external MSPTI capture")
    try:
        yield names
        torch.npu.synchronize()
    finally:
        status = monitor.stop()
    assert status == MsptiResult.MSPTI_SUCCESS


@tilelang.testing.requires_ascend
def test_external_monitor_defers_selection_until_first_free_call():
    import ctypes

    x = torch.arange(-4.0, 4.0, device="npu")
    run = make_backend(GraphConfig(compare_native=True))(torch.fx.symbolic_trace(lambda x: x.relu()), (x,))
    (part,) = run.graph_report.partitions
    with _external_kernel_names() as names:
        lib = ctypes.CDLL("libmspti.so")
        if not hasattr(lib, "msptiIsTracingSessionRunning") and not hasattr(lib, "msptiActivityIsEnabled"):
            pytest.skip("MSPTI has no session or activity status query")
        outputs = [run(x)]
        deferred = part.backend_decision
        assert part.compiled and "another profiler is active" in deferred.reason
        for _ in range(3):
            outputs.append(run(x))
            assert part.backend_decision is deferred
    # The external monitor sees one validation launch and one per user call.
    assert names.count(part.kernels[0].name) == len(outputs) + 1
    for output in outputs:
        torch.testing.assert_close(output, x.relu())
    torch.testing.assert_close(run(-x), (-x).relu())
    assert part.backend_decision.candidate_device_ms
    assert part.compiled_calls + part.native_calls == len(outputs) + 1


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("shared", [False, True], ids=["separate-stream", "shared-stream"])
def test_native_selection_isolates_unrelated_work_and_stays_cached(monkeypatch, shared):
    x = torch.arange(-4.0, 4.0, device="npu")
    if profiler._current_mspti_stream() is None:
        pytest.skip("Cannot identify the current hardware stream")
    with _external_kernel_names() as native:
        expected = x.relu()
    if not native:
        pytest.skip("MSPTI did not capture the native kernel")

    caller = torch.npu.current_stream()
    other = caller if shared else torch.npu.Stream()
    window = profiler._Trace.window
    measure = profiler._capture
    sequences = []

    def window_with_noise(self, run, device, expected=0):
        def submit():
            # Inject unrelated work in the capture without racing a worker.
            with torch.npu.stream(other):
                x.cos()
            run()

        return window(self, submit, device, expected)

    def observed(*args):
        capture = measure(*args)
        sequences.append((torch.npu.current_stream(), capture.names[-1]))
        return capture

    monkeypatch.setattr(profiler._Trace, "window", window_with_noise)
    monkeypatch.setattr(profiler, "_capture", observed)
    run = make_backend(GraphConfig(compare_native=True))(torch.fx.symbolic_trace(lambda x: x.relu()), (x,))
    (part,) = run.graph_report.partitions
    torch.testing.assert_close(run(x), expected)
    assert torch.npu.current_stream() == caller
    assert sequences and all((stream != caller) == shared and names == tuple(native) for stream, names in sequences)
    decision = part.backend_decision
    assert decision.candidate_device_ms
    sequences.clear()
    torch.testing.assert_close(run(-x), (-x).relu())
    assert not sequences and part.backend_decision is decision


@tilelang.testing.requires_ascend
def test_native_copy_without_compute_kernels_keeps_validated_plan():
    x = torch.arange(1024.0, device="npu").reshape(1024, 1)
    gm = torch.fx.symbolic_trace(lambda x: torch.cat([x], 0))
    # Confirm that capture works and this runtime implements the copy without compute.
    with _external_kernel_names() as control:
        x.relu()
    with _external_kernel_names() as native:
        expected = gm(x)
    if not control or native:
        pytest.skip("Requires a working monitor and a copy-only native implementation")

    run = make_backend(GraphConfig(compare_native=True))(gm, (x,))
    (part,) = run.graph_report.partitions
    torch.testing.assert_close(run(x), expected, check_stride=True)
    decision = part.backend_decision
    assert "no native compute kernels to compare" in decision.reason
    assert not decision.baseline_device_ms
    for value in (-x, x, -x):
        torch.testing.assert_close(run(value), gm(value), check_stride=True)
        assert part.backend_decision is decision
    assert part.compiled_calls == 4


@tilelang.testing.requires_ascend
@runtime_targets
def test_alternating_slice_alignments_reuse_two_measured_plans(target):
    torch._dynamo.reset()
    backend, reports = _capture_backend(GraphConfig(target=target, compare_native=True))

    compiled = torch.compile(lambda x: x.relu(), backend=backend, fullgraph=True, dynamic=False)
    source = torch.arange(-68.0, 68.0, device="npu")
    decisions = {}
    for offset in (4, 1, 8, 5, 4, 1):
        x = source[offset : offset + 128]
        torch.testing.assert_close(compiled(x), x.relu(), check_stride=True)
        (report,) = reports
        (part,) = report.partitions
        assert not part.fallback_calls and part.backend_decision is not None
        assert decisions.setdefault(offset % 4, part.backend_decision) is part.backend_decision
        assert part.compiled == (part.execution_backend != "torch")
    assert decisions[0] is not decisions[1]
    assert part.compiled_calls + part.native_calls == 6


def _run_cached_lookup(compiled, *args):
    def unexpected_sync(*args, **kwargs):
        pytest.fail("Cached indexing requested a host readback or synchronization")

    # Restrict the check to replay. Reference comparisons may synchronize.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.Tensor, "cpu", unexpected_sync)
        patch.setattr(torch.Tensor, "item", unexpected_sync)
        patch.setattr(torch.npu, "synchronize", unexpected_sync)
        return compiled(*args)


@tilelang.testing.requires_ascend
@runtime_targets
def test_cached_lookup_uses_live_device_indices_without_host_readback(target):
    def lookup(table, ids, offsets, scores, rows, cols):
        return torch.nn.functional.embedding_bag(ids, table, offsets, mode="sum"), scores[:, rows, cols]

    torch._dynamo.reset()
    backend, reports = _capture_backend(GraphConfig(target=target))
    compiled = torch.compile(lookup, backend=backend, fullgraph=True, dynamic=False)
    ids = torch.tensor([0, 1, 2, 3], device="npu")
    offsets = torch.tensor([0, 2], device="npu")
    rows = torch.tensor([0, 1], device="npu")
    args = (torch.randn(4, 16, device="npu"), ids, offsets, torch.randn(2, 3, 4, device="npu"), rows, torch.tensor([0, 3], device="npu"))
    torch.testing.assert_close(compiled(*args), lookup(*args))
    ids[0], offsets[1], rows[0] = 3, 0, -1
    torch.testing.assert_close(_run_cached_lookup(compiled, *args), lookup(*args))
    (report,) = reports
    (part,) = report.partitions
    assert not report.native_nodes and part.compiled_calls == 2 and not part.fallback_calls


@tilelang.testing.requires_ascend
@runtime_targets
@torch.inference_mode()
def test_cached_lookup_observes_augmented_assignment_through_alias(target):
    def lookup(x, table, dest, rows, cols):
        dest += x.sum(-1).long()
        return table[:, rows, cols]

    torch._dynamo.reset()
    backend, reports = _capture_backend(GraphConfig(target=target))
    compiled = torch.compile(lookup, backend=backend, fullgraph=True, dynamic=False)
    table = torch.tensor([[[10.0, 11.0], [20.0, 21.0]]], device="npu")
    rows = torch.zeros(512, dtype=torch.long, device="npu")
    cols = torch.zeros_like(rows)
    generator = torch.Generator().manual_seed(1305)
    # Both 0 and 1 are valid rows. On the second call, rounding near 1
    # can change the truncated index when the reduction tree changes.
    for scale in (0.5, 1.0):
        values = torch.rand(512, 257, generator=generator)
        x = (values / values.sum(-1, keepdim=True) * scale).npu()
        expected_rows = torch.zeros_like(rows)
        expected = lookup(x, table, expected_rows.view(-1), expected_rows, cols)
        rows.zero_()
        actual = compiled(x, table, rows.view(-1), rows, cols)
        torch.testing.assert_close(rows, expected_rows, rtol=0, atol=0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    (report,) = reports
    assert any(n.target == "sum" for n in report.native_nodes)
    (part,) = report.partitions
    assert part.compiled_calls == 2 and part.kernel_count == 1


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("role", ["paired", "indices", "offsets"])
@torch.inference_mode()
def test_cached_lookup_preserves_rounding_of_computed_indices(target, role):
    def lookup(x, table, other):
        index = (x.sum(-1) * 8).long()
        if role == "paired":
            return table[:, index, other]
        if role == "indices":
            return torch.nn.functional.embedding_bag(index, table, other, mode="sum")
        return torch.nn.functional.embedding_bag(other, table, index, mode="sum")

    torch._dynamo.reset()
    backend, reports = _capture_backend(GraphConfig(target=target))
    compiled = torch.compile(lookup, backend=backend, fullgraph=True, dynamic=False)
    # The scaled FP32 sum can round to 8 or just below it depending on
    # reduction order. Both 7 and 8 are valid for every role.
    table = torch.arange(1, 10, dtype=torch.float32, device="npu").view(9, 1)
    if role == "paired":
        table = table.unsqueeze(0)
        other = torch.zeros(256, dtype=torch.long, device="npu")
    else:
        other = torch.arange(256 if role == "indices" else 9, device="npu")
    warm = torch.full((256, 16), 1 / 64, dtype=torch.float32)
    near = torch.full_like(warm, 1 / 16)
    near[:, :3] -= 3 * 2**-28
    if role == "offsets":
        warm[0] = near[0] = 0

    x = warm.npu()
    torch.testing.assert_close(compiled(x, table, other), lookup(x, table, other), rtol=0, atol=0)
    (part,) = reports[0].partitions
    (consumer,) = part.targets
    assert consumer.endswith(".paired_index" if role == "paired" else ".embedding_bag")
    first = part.fusion_decision
    x.copy_(near)
    actual = _run_cached_lookup(compiled, x, table, other)
    torch.testing.assert_close(actual, lookup(x, table, other), rtol=0, atol=0)
    assert len(reports) == 1 and part.compiled_calls == 2 and part.fusion_decision is first
    assert part.kernel_count == 1 and not part.fallback_calls


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("switch", [False, True], ids=["same-plan", "restored-plan"])
def test_gather_plan_compares_native_and_reuses_live_indices(switch):
    gm = torch.fx.symbolic_trace(lambda x, i: x[:, i, i])
    x = torch.arange(24, device="npu", dtype=torch.float32).reshape(2, 3, 4)
    i = torch.tensor([0, 1], device="npu")
    run = make_backend(GraphConfig(compare_native=True))(gm, (x, i))
    torch.testing.assert_close(run(x, i), gm(x, i))
    (part,) = run.graph_report.partitions
    first = part.backend_decision
    assert first is not None
    if switch:
        j = torch.tensor([1], device="npu")
        torch.testing.assert_close(run(x, j), gm(x, j))
        assert part.backend_decision is not first
    i.fill_(-1)
    torch.testing.assert_close(run(x, i), gm(x, i))
    if first.candidate_device_ms:
        assert part.backend_decision is first
    assert not part.fallback_calls and part.compiled_calls + part.native_calls == 2 + int(switch)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("switch", [False, True])
def test_unmeasured_plan_recovers_and_then_stays_cached(monkeypatch, switch):
    calls = []
    capture = profiler.capture_kernel_plans

    def busy_once(plans, args, *rest, **kwargs):
        calls.append(args[0].numel())
        if len(calls) == 1:
            raise MeasurementUnavailableError("another profiler is active")
        return capture(plans, args, *rest, **kwargs)

    monkeypatch.setattr(profiler, "capture_kernel_plans", busy_once)
    x = torch.arange(-4.0, 4.0, device="npu")
    gm = torch.fx.symbolic_trace(lambda x: x.relu())
    run = make_backend(GraphConfig(compare_native=True))(gm, (x,))
    (part,) = run.graph_report.partitions
    torch.testing.assert_close(run(x), x.relu())
    assert not part.backend_decision.candidate_device_ms
    if switch:
        torch.testing.assert_close(run(x[:4]), x[:4].relu())
    for value in (-x, x):
        torch.testing.assert_close(run(value), value.relu())
        assert part.backend_decision.candidate_device_ms
    assert calls == ([8, 4, 8] if switch else [8, 8])


@tilelang.testing.requires_ascend
def test_persistent_capture_failure_is_rate_limited(monkeypatch):
    attempts = []

    def busy(*args, **kwargs):
        attempts.append(step)
        raise MeasurementUnavailableError("another profiler is active")

    monkeypatch.setattr(profiler, "capture_kernel_plans", busy)
    x = torch.arange(-4.0, 4.0, device="npu")
    gm = torch.fx.symbolic_trace(lambda x: x.relu())
    run = make_backend(GraphConfig(compare_native=True))(gm, (x,))
    for step in range(1, 10):
        torch.testing.assert_close(run(x), x.relu())
    assert attempts == [1, 2, 4, 8]
