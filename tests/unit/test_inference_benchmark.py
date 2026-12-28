"""Exercise the example profiler's task accounting and paired sampling on CPU."""

import json
from types import SimpleNamespace

import pytest
import torch

from examples.ascend.end_to_end import _benchmark
from torch_tilelang.compat import profiler


def task(start, name, kind="KERNEL_AIVEC", duration="3.75"):
    return {
        "kernel_name": name,
        "kernel_type": kind,
        "task_time(us)": duration,
        "task_start(us)": str(start),
    }


def test_repeated_and_overlapping_tasks_and_independent_host_copies():
    rows = [
        task(0, "Invert_123"),
        task(10, "Add"),
        task(11, "Add"),
        task(20, "BitwiseNot_123"),
        task(30, "DMA", "MEMCPY_ASYNC"),
        task(40, "TensorMove_1"),
        task(50, "Invert_123"),
    ]
    first, second = _benchmark.read_tasks(reversed(rows), 2)
    assert [entry["name"] for entry in first] == ["Add", "Add"]
    assert sum(entry["ms"] for entry in first) == pytest.approx(0.0075)
    assert all(entry["copy"] for entry in second)
    assert [entry["compute"] for entry in second] == [False, True]

    events = [
        {"cat": "cpu_op", "ts": str(i + 100), "name": name, "dur": 3}
        for i, name in enumerate(("aten::bitwise_not_", "aten::copy_", "aten::bitwise_not_", "aten::bitwise_not_"))
    ]
    assert _benchmark.read_host_copies(reversed(events), 2) == [[0.003], []]
    with pytest.raises(ValueError, match="host timeline"):
        _benchmark.read_host_copies(events[:-1], 2)


@pytest.mark.parametrize(
    "rows",
    [
        [task(5, "Add"), task(10, "Invert_1")],
        [task(0, "Invert_1"), task(5, "Add")],
        [task(0, "Invert_1"), task(5, "DMA", "MEMCPY_ASYNC"), task(10, "Invert_1")],
        [task(0, "Invert_1"), task(5, "Unknown", "UNKNOWN"), task(10, "Invert_1")],
        [task(0, "Invert_1"), task(5, "Add", duration="nan"), task(10, "Invert_1")],
    ],
)
def test_reject_incomplete_or_invalid_calls(rows):
    with pytest.raises(ValueError):
        _benchmark.read_tasks(rows, 1)


def test_trace_check_keeps_multiplicity():
    row = task(5, "Add")
    event = {"ph": "X", "args": {"Task Type": "KERNEL_AIVEC"}, "ts": "5.000", "dur": 3.75}
    _benchmark.verify_tasks([row, row], [event, event])
    with pytest.raises(ValueError, match="Device records disagree"):
        _benchmark.verify_tasks([row, row], [event])
    with pytest.raises(ValueError, match="Device records disagree"):
        _benchmark.verify_tasks([row], [event | {"dur": 3.76}])


def test_paired_schedule_and_summary(tmp_path, monkeypatch, capsys):
    orders, warmups = [], []
    args = SimpleNamespace(backend="tilelang", target="pto", device="npu:0", output=tmp_path)
    batches = [(i,) for i in range(3)]

    def capture(functions, calls, root):
        assert root == tmp_path / f"round-{len(orders)}"
        assert all(inputs is batches for _, inputs in functions.values())
        assert calls == 64 and torch.is_inference_mode_enabled()
        orders.append(tuple(functions))
        ratio = 0.25 if len(orders) <= 4 else 0.75
        return [
            {
                "case": mode,
                "compute_ms": (1 + i % 2) * (ratio if mode == "compiled" else 1),
                "launches": 1,
                "copies": 0,
                "copy_ms": 0,
                "host_ms": 1,
                "end_to_end_ms": 10,
                "host_copies": 0,
                "host_copy_ms": 0,
            }
            for mode in functions
            for i in range(calls)
        ]

    monkeypatch.setattr(_benchmark, "capture", capture)
    monkeypatch.setattr(profiler, "profiling_active", lambda: False)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(synchronize=lambda: None, get_device_name=lambda device: "test"), raising=False)
    result = _benchmark.benchmark(warmups.append, warmups.append, batches, args, batch_size=256)
    assert warmups == [i % 3 for i in range(10)] * 2
    assert orders == [("eager", "compiled"), ("compiled", "eager")] * 4
    assert result["schedule"] == {"warmups": 10, "rounds": 8, "calls_per_mode": 64}
    assert result["paired_ratios"] == [0.25] * 4 + [0.75] * 4
    assert result["device_speedup"] == 2
    assert result["per_call_median"]["compiled"]["compute_ms"] == 0.625
    assert result["target"] == "pto" and result["batch_size"] == 256
    path = tmp_path / "summary.json"
    assert json.loads(path.read_text()) == result
    out = capsys.readouterr().out
    assert "Device speedup (eager / TileLang) 2.00x" in out
    assert str(path) in out


def test_external_collector_blocks_measurement(tmp_path, monkeypatch):
    monkeypatch.setattr(profiler, "profiling_active", lambda: True)
    with pytest.raises(RuntimeError, match="采集器"):
        _benchmark.benchmark(None, None, [], SimpleNamespace(output=tmp_path))
