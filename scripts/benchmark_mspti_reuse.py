"""Check MSPTI delivery at partition boundaries, independently of final trace completeness.

    python scripts/benchmark_mspti_reuse.py --output /tmp/mspti-reuse.json
    python scripts/benchmark_mspti_reuse.py --cycles 18 --repeats 1

Every partition compares validated unfused and fused plans on one NPU stream.
Compilation, warmup and offline verification are outside the wall clock interval.
"""

import argparse
from dataclasses import dataclass
from itertools import permutations
import json
from pathlib import Path
from statistics import median
from time import perf_counter, sleep

import torch
from mspti import KernelMonitor, MsptiResult

from torch_tilelang import GraphConfig, build_runner, fx_to_relax
from torch_tilelang.compat import profiler
from torch_tilelang.fusion import MEASUREMENT_ROUNDS, _kernel_decision, make_fusion_candidate, validate_runner

if __package__:
    from .benchmarks.environment import benchmark_metadata
else:
    from benchmarks.environment import benchmark_metadata


MODES = ("restart", "flush", "poll")
GROUPS = 4  # Regular search uses four interleaved batches per scored round.


@dataclass
class Partition:
    inputs: tuple
    runners: tuple
    names: tuple
    order: tuple
    expected: tuple


def prepare(device, batch_size):
    partitions = []
    for rows, fn in (
        (64, lambda x, b: torch.relu(x + b)),
        (256, lambda x, b: torch.relu(x * b)),
        (1024, lambda x, b: torch.relu(x + b) * b),
    ):
        inputs = (torch.randn(rows, 256, device=device), torch.randn(256, device=device))
        mod = fx_to_relax(torch.fx.symbolic_trace(fn), inputs)
        runners = (build_runner(mod, GraphConfig()), build_runner(make_fusion_candidate(mod), GraphConfig()))
        if runners[0].kernel_count <= runners[1].kernel_count:
            raise RuntimeError("Expected distinct unfused and fused plans")
        for runner in runners:
            validate_runner(runner, fn, inputs)
        names = tuple(tuple(k.name for k in runner.kernel_reports) for runner in runners)
        if tuple(map(len, names)) != tuple(r.kernel_count for r in runners):
            raise RuntimeError("Incomplete compiled kernel metadata")
        order = tuple(i for r in range(MEASUREMENT_ROUNDS * GROUPS) for i in profiler._round_order(2, r)
                      for _ in range(batch_size))
        partitions.append(Partition(inputs, runners, names, order, tuple(n for i in order for n in names[i])))
    return partitions


def check(status):
    if status != MsptiResult.MSPTI_SUCCESS:
        raise RuntimeError(f"MSPTI failed: {status}")


def capture(partitions, mode, timeout_ms):
    """Snapshot callback offsets immediately. Never repair a window with later records."""
    monitor = KernelMonitor()
    records, boundaries = [], []
    expected = 0
    start = perf_counter()
    check(monitor.start(records.append))
    started = perf_counter()
    try:
        for part in partitions:
            expected += len(part.expected)
            for index in part.order:
                part.runners[index](*part.inputs)
            torch.npu.synchronize()
            if mode == "restart":
                continue  # The caller gives this session exactly one partition.
            begin = perf_counter()
            check(monitor.flush_all())
            immediate = len(records)
            deadline = perf_counter() + timeout_ms / 1000
            while mode == "poll" and len(records) < expected and perf_counter() < deadline:
                sleep(0.001)
                check(monitor.flush_all())
            boundaries.append((immediate, len(records), (perf_counter() - begin) * 1000))
    finally:
        stopping = perf_counter()
        check(monitor.stop())
    end = perf_counter()
    if mode == "restart":
        boundaries.append((None, len(records), 0.0))
    return records, boundaries, dict(wall_ms=(end - start) * 1000, start_ms=(started - start) * 1000,
                                     stop_ms=(end - stopping) * 1000)


def verify(partitions, records, boundaries, stream, batch_size):
    # A correct final total alone cannot rule out records leaking into the next window.
    kernels = [profiler._Kernel((r.device_id, r.stream_id), r.name, r.start, r.end - r.start) for r in records]
    expected = tuple(name for part in partitions for name in part.expected)
    valid = all(r.type.startswith("KERNEL") and (r.device_id, r.stream_id) == stream
                and 0 < r.start < r.end for r in records)
    final_ok = valid and tuple(k.name for k in sorted(kernels, key=lambda k: k.start)) == expected
    windows = []
    offset = target = 0
    for part, (immediate, cutoff, wait_ms) in zip(partitions, boundaries, strict=True):
        target += len(part.expected)
        window = sorted(kernels[offset:cutoff], key=lambda k: k.start)
        ok = valid and cutoff == target and tuple(k.name for k in window) == part.expected
        row = dict(expected=len(part.expected), received=cutoff - offset, immediate_total=immediate,
                   expected_total=target, ready=ok, flush_ms=wait_ms)
        if ok:
            capture = profiler._stream_samples(window, tuple(map(len, part.names)), MEASUREMENT_ROUNDS * GROUPS, batch_size)
            samples = profiler._median_rounds(capture, GROUPS).samples
            row.update(plan_us=[median(s) * 1000 for s in samples], fused=_kernel_decision(*samples).accepted)
        windows.append(row)
        offset = cutoff
    return windows, final_ok, len(records) - offset


def trial(parts, mode, stream, args):
    for part in parts:
        for _ in range(profiler.WARMUP_CALLS):
            for runner in part.runners:
                runner(*part.inputs)
    torch.npu.synchronize()
    groups = [[part] for part in parts] if mode == "restart" else [parts]
    sessions = [capture(group, mode, args.timeout_ms) for group in groups]
    times = {key: sum(session[2][key] for session in sessions) for key in sessions[0][2]}
    windows = []
    complete, late = True, 0
    for group, (records, boundaries, _) in zip(groups, sessions, strict=True):
        rows, ok, tail = verify(group, records, boundaries, stream, args.batch_size)
        windows.extend(rows)
        complete &= ok
        late += tail
    return dict(**times, windows=windows, final_ok=complete, after_last_boundary=late)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--cycles", type=int, default=1, help="Passes over the three partitions in a single trial")
    parser.add_argument("--batch-size", type=int, default=8, help="Calls per interleaved batch per plan")
    parser.add_argument("--timeout-ms", type=int, default=100)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.repeats, args.cycles, args.batch_size, args.timeout_ms) < 1:
        parser.error("repeats, cycles, batch-size and timeout-ms must be positive")
    device = torch.device(args.device)
    torch.npu.set_device(device)
    torch.manual_seed(0)
    if profiler.profiling_active():
        raise RuntimeError("Another profiler is active")
    parts = prepare(device, args.batch_size)
    stream = profiler._current_mspti_stream()
    if stream is None:
        raise RuntimeError("Cannot identify the current MSPTI device and stream")
    result = dict(**benchmark_metadata(), device=torch.npu.get_device_name(device), stream=stream, cycles=args.cycles,
                  launches=[p.names for p in parts], batch_size=args.batch_size, timeout_ms=args.timeout_ms)
    runs = {mode: [] for mode in MODES}
    orders = list(permutations(MODES))
    for i in range(args.repeats):
        for mode in orders[i % len(orders)]:
            runs[mode].append(trial(parts * args.cycles, mode, stream, args))
    summary = {}
    for mode, trials in runs.items():
        windows = [w for t in trials for w in t["windows"]]
        summary[mode] = dict(
            ready=sum(w["ready"] for w in windows), windows=len(windows),
            complete_runs=sum(t["final_ok"] for t in trials), runs=len(trials),
            median_ms=median(t["wall_ms"] for t in trials),
            median_start_ms=median(t["start_ms"] for t in trials), median_stop_ms=median(t["stop_ms"] for t in trials),
            median_flush_ms=median(w["flush_ms"] for w in windows),
        )
        summary[mode]["usable"] = all(t["final_ok"] for t in trials) and all(w["ready"] for w in windows)
        if summary["restart"]["usable"] and summary[mode]["usable"]:
            summary[mode]["speedup"] = summary["restart"]["median_ms"] / summary[mode]["median_ms"]
        print(mode, json.dumps(summary[mode]))
    if args.output:
        args.output.write_text(json.dumps(dict(**result, summary=summary, trials=runs), indent=2) + "\n")
    # A single flush is the hypothesis under test, not a prerequisite for the polling control.
    for mode in MODES:
        if not all(t["final_ok"] for t in runs[mode]) or (mode != "flush" and not summary[mode]["usable"]):
            raise SystemExit(f"{mode} failed to deliver complete partition records")


if __name__ == "__main__":
    main()
