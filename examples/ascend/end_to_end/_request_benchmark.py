"""有状态请求的配对计时。调用方在每轮恢复状态，并在每步计时区间外校验结果。"""

import json
from statistics import median
from time import perf_counter_ns

import torch

if __package__:
    from . import _benchmark, _common
else:
    import _benchmark
    import _common


WARMUPS = 3
ROUNDS = 8


def measure_step(run, inputs):
    """采集一次前向的全部单流设备任务，保留原生计算和重复启动。"""
    from mspti import KernelMonitor, MsptiResult

    torch.npu.synchronize()
    monitor, events = KernelMonitor(), []
    status = monitor.start(events.append)
    if status != MsptiResult.MSPTI_SUCCESS:
        raise RuntimeError(f"无法启动 MSPTI，状态码 {status}")
    try:
        start = perf_counter_ns()
        result = run(*inputs)
        submitted = perf_counter_ns()
        torch.npu.synchronize()
        end = perf_counter_ns()
    finally:
        status = monitor.stop()
    if status != MsptiResult.MSPTI_SUCCESS:
        raise RuntimeError(f"无法停止 MSPTI，状态码 {status}")

    events.sort(key=lambda event: event.start)
    kernels = [e for e in events if e.type.startswith("KERNEL")]
    if len({(e.device_id, e.stream_id) for e in kernels}) != 1 or any(not e.name or e.end <= e.start for e in kernels):
        raise RuntimeError("未采集到有效的单流 NPU 计算内核序列")
    copies = [e for e in events if "MEMCPY" in e.type or (e.name or "").startswith("TensorMove_")]
    return result, {
        "compute_ms": sum(e.end - e.start for e in kernels) / 1e6,
        "launches": len(kernels),
        "copies": len(copies),
        "copy_ms": sum(e.end - e.start for e in copies) / 1e6,
        "host_ms": (submitted - start) / 1e6,
        "end_to_end_ms": (end - start) / 1e6,
        "tasks": [{"name": e.name, "kind": e.type, "ms": (e.end - e.start) / 1e6} for e in events],
    }


def kernel_names(record):
    return tuple(task["name"] for task in record["tasks"] if task["kind"].startswith("KERNEL"))


def summarize(rounds, stages):
    """先在请求内累加，再按同轮耗时比的中位数求加速比。"""
    per_request = {}
    totals = {}
    for mode in ("eager", "compiled"):
        samples = [pair[mode][stages] for pair in rounds]
        totals[mode] = [sum(r["compute_ms"] for r in records) for records in samples]
        per_request[mode] = {
            field: median(sum(r[field] for r in records) for records in samples)
            for field in ("compute_ms", "launches", "copies", "copy_ms", "host_ms", "end_to_end_ms")
        }
    ratios = [c / e for c, e in zip(totals["compiled"], totals["eager"], strict=True)]
    return {
        "per_request_median": per_request,
        "paired_ratios": ratios,
        "median_ratio": median(ratios),
        "device_speedup": 1 / median(ratios),
    }


def _direct(fn, *inputs):
    return fn(*inputs)


def _profile(request, mode):
    records = []

    def invoke(fn, *inputs):
        result, record = measure_step(fn, inputs)
        records.append(record)
        return result

    request(mode, invoke)
    return records


def benchmark(args, request, reports, *, prefill, decode_steps, include_prefill):
    """request(mode, invoke) 只通过 invoke(fn, *inputs) 重放需要计时的各步。"""
    from torch_tilelang.compat.profiler import profiling_active

    if profiling_active():
        raise RuntimeError("已有性能采集器正在运行，请关闭后再测量")
    modes = ("eager", "compiled")
    scope = "预填充和解码" if include_prefill else "仅解码（不含预填充）"
    print(f"MSPTI  |  {scope}  |  各预热 {WARMUPS} 次，再交替测量 {ROUNDS} 轮", flush=True)
    with _common.tuning_scope(args.backend):
        for _ in range(WARMUPS):
            for mode in modes:
                request(mode, _direct)

    graphs = len(reports)
    sequences = {}
    rounds = []
    for i in range(ROUNDS):
        pair = {}
        for mode in modes if i % 2 == 0 else reversed(modes):
            records = _profile(request, mode)
            if len(reports) != graphs:
                raise RuntimeError("测量期间发生新的图编译，无法比较耗时")
            if len(records) != decode_steps + int(include_prefill):
                raise RuntimeError("采集的请求步数不完整")
            for step, record in enumerate(records):
                names = kernel_names(record)
                if sequences.setdefault((mode, step), names) != names:
                    raise RuntimeError(f"{mode} 第 {step + 1} 步内核启动序列变化，无法比较耗时")
            pair[mode] = records
        directory = args.output / f"round-{i}"
        directory.mkdir()
        (directory / "calls.json").write_text(json.dumps(pair) + "\n")
        rounds.append(pair)
        print(f"第 {i + 1}/{ROUNDS} 轮采集完成", flush=True)

    result = dict(
        scope="prefill_and_decode" if include_prefill else "decode_only",
        batch_size=1,
        prefill_length=prefill,
        decode_steps=decode_steps,
        graphs=graphs,
        warmups=WARMUPS,
        rounds=ROUNDS,
        profiler="MSPTI",
    )
    stages = [("decode", slice(int(include_prefill), None)), ("total", slice(None))]
    if include_prefill:
        stages.insert(0, ("prefill", slice(1)))
    for name, stage in stages:
        stats = summarize(rounds, stage)
        result[name] = stats
        times = stats["per_request_median"]
        if name == "total" and not include_prefill:
            continue
        print(
            f"{name} device compute: "
            f"eager {times['eager']['compute_ms']:.3f} ms ({times['eager']['launches']:g} kernels), "
            f"TileLang {times['compiled']['compute_ms']:.3f} ms ({times['compiled']['launches']:g} kernels), "
            f"speedup {stats['device_speedup']:.3f}x"
        )
    result["device_speedup"] = result["total"]["device_speedup"]
    print(f"Device speedup (eager / TileLang) {result['device_speedup']:.2f}x")
    return _benchmark.publish(result, args)
