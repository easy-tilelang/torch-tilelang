"""Exercise request boundaries and stateful replays without requiring an NPU."""

import json
import sys
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch

from examples.ascend.end_to_end import _common, _request_benchmark as bench
from examples.ascend.end_to_end import deepseek_v41_draft as draft
from examples.ascend.end_to_end import deepseek_v41_flash as flash
from torch_tilelang.compat import profiler


def test_monitor_counts_repeated_kernels_and_rejects_multiple_streams(monkeypatch):
    def event(start, kind="KERNEL_AIVEC"):
        return SimpleNamespace(name="Add", type=kind, start=start, end=start + 1000, device_id=0, stream_id=1)

    events = [event(4000), event(2000, "MEMCPY_ASYNC"), event(0)]

    class Monitor:
        def start(self, submit):
            self.submit = submit
            return 0

        def stop(self):
            for item in events:
                self.submit(item)
            return 0

    mspti = SimpleNamespace(KernelMonitor=Monitor, MsptiResult=SimpleNamespace(MSPTI_SUCCESS=0))
    monkeypatch.setitem(sys.modules, "mspti", mspti)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(synchronize=lambda: None), raising=False)
    output, record = bench.measure_step(abs, (-3,))
    assert output == 3 and record["compute_ms"] == 0.002
    assert bench.kernel_names(record) == ("Add", "Add")
    assert record["copies"] == 1 and record["copy_ms"] == 0.001
    events[0].stream_id = 2
    with pytest.raises(RuntimeError, match="单流"):
        bench.measure_step(abs, (-3,))


def test_request_speedup_pairs_totals_before_taking_median():
    def step(ms):
        return dict(compute_ms=ms, launches=1, copies=0, copy_ms=0, host_ms=1, end_to_end_ms=ms)

    pairs = [
        {"eager": [step(30), step(10)], "compiled": [step(5), step(5)]},
        {"eager": [step(2), step(2)], "compiled": [step(1), step(1)]},
        {"eager": [step(4), step(4)], "compiled": [step(4), step(2)]},
    ]
    total = bench.summarize(pairs, slice(None))
    assert total["paired_ratios"] == [0.25, 0.5, 0.75]
    assert total["device_speedup"] == 2
    assert total["per_request_median"]["eager"]["compute_ms"] == 8
    assert total["per_request_median"]["compiled"]["compute_ms"] == 6


def test_paired_requests_exclude_tuning_and_reject_kernel_changes(tmp_path, monkeypatch):
    args = SimpleNamespace(device="npu:0", backend="tilelang", target="pto", output=tmp_path)
    orders = []

    @contextmanager
    def scope(_):
        yield
        orders.append("exit")

    def request(mode, invoke):
        orders.append(mode)
        invoke(abs, -1)
        invoke(abs, -2)

    def measure(fn, inputs):
        assert "exit" in orders
        ms = fn(*inputs) * (2 if orders[-1] == "eager" else 1)
        return ms, dict(
            compute_ms=ms, launches=1, copies=0, copy_ms=0, host_ms=1, end_to_end_ms=ms, tasks=[dict(name="Add", kind="KERNEL_AIVEC")]
        )

    monkeypatch.setattr(profiler, "profiling_active", lambda: False)
    monkeypatch.setattr(_common, "tuning_scope", scope)
    monkeypatch.setattr(bench, "measure_step", measure)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_device_name=lambda _: "test"), raising=False)
    result = bench.benchmark(args, request, [], prefill=13, decode_steps=1, include_prefill=True)
    assert orders == ["eager", "compiled"] * 3 + ["exit"] + ["eager", "compiled", "compiled", "eager"] * 4
    assert result["prefill_length"] == 13
    assert result["total"]["per_request_median"]["eager"]["compute_ms"] == 6
    assert result["prefill"]["per_request_median"]["eager"]["compute_ms"] == 2
    assert result["decode"]["per_request_median"]["eager"]["compute_ms"] == 4
    assert result["device_speedup"] == 2 and result["scope"] == "prefill_and_decode"
    assert json.loads((tmp_path / "summary.json").read_text()) == result
    pair = json.loads((tmp_path / "round-7" / "calls.json").read_text())
    assert len(pair["compiled"]) == len(pair["eager"]) == 2

    def unstable(fn, inputs):
        ms, record = measure(fn, inputs)
        record["tasks"][0]["name"] = str(len(orders))
        return ms, record

    monkeypatch.setattr(bench, "measure_step", unstable)
    args.output = tmp_path / "unstable"
    args.output.mkdir()
    with pytest.raises(RuntimeError, match="内核启动序列变化"):
        bench.benchmark(args, request, [], prefill=13, decode_steps=2, include_prefill=False)
    assert not (args.output / "summary.json").exists()


def test_debug_only_validates_one_compiled_request(monkeypatch):
    calls = []

    def replay(*args, sequences=None, **kwargs):
        calls.append(sequences)
        return [], []

    monkeypatch.setattr(_common, "tuning_scope", lambda _: nullcontext())
    monkeypatch.setattr(draft, "compile_draft", lambda model, steps, options: model)
    monkeypatch.setattr(draft, "replay", replay)
    draft.benchmark(torch.nn.Identity(), (), [], {"backend": "tilelang", "options": {"debug": True}}, "tilelang")
    assert calls == [None]


def test_flash_restores_both_models_before_each_two_step_decode(monkeypatch):
    def benchmark(args, request, reports, **scope):
        assert scope == dict(prefill=13, decode_steps=2, include_prefill=False)
        for mode in ("eager", "compiled", "compiled", "eager"):
            steps = []

            def invoke(fn, model, token, pos, reports):
                steps.append((pos, model))
                return fn(model, token, pos, reports)

            request(mode, invoke)
            assert [pos for pos, _ in steps] == [13, 14]
            model = steps[0][1]
            model.engram_hash.cache.zero_()
            for layer in (*model.layers, *model.mtp):
                layer.attn.window_kv_cache.zero_()

    monkeypatch.setattr(bench, "benchmark", benchmark)
    monkeypatch.setattr(flash, "compile_decode", lambda model, options: None)
    monkeypatch.setattr(flash, "report_coverage", lambda _: None)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            flash.run("cpu", SimpleNamespace(backend="tilelang", debug=False, benchmark=True))
    finally:
        torch.set_num_threads(threads)
