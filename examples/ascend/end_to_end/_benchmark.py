"""整网配对测速。按设备边界归集每次前向的全部计算任务，另记复制与主机时间。"""

import csv
import json
import math
from collections import Counter
from decimal import Decimal
from statistics import fmean, median
from time import perf_counter_ns

import torch


def read_tasks(rows, count):
    # CPU and device timestamps may differ by more than one complete call.
    groups = []
    for row in sorted(rows, key=lambda x: Decimal(x["task_start(us)"])):
        name, kind = row["kernel_name"], row["kernel_type"]
        if name.startswith(("Invert_", "BitwiseNot_")):
            groups.append([])
            continue
        if not groups:
            raise ValueError("Device work before first call marker")
        compute = kind.startswith("KERNEL")
        copy = "MEMCPY" in kind or name.startswith("TensorMove_")
        if not (compute or copy):
            raise ValueError(f"Unclassified device task {kind}: {name}")
        duration = float(row["task_time(us)"]) / 1000
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"Invalid device duration for {name}")
        groups[-1].append({"name": name, "kind": kind, "compute": compute, "copy": copy, "ms": duration})
    if len(groups) != count + 1 or groups[-1]:
        raise ValueError("Missing or extra call boundaries")
    for tasks in groups[:-1]:
        if not any(task["compute"] for task in tasks):
            raise ValueError("Missing computation in device trace")
    return groups[:-1]


def verify_tasks(rows, events):
    # Task names may differ between formats. Compare device times and keep multiplicities.
    table = Counter((row["kernel_type"], Decimal(row["task_start(us)"]), Decimal(row["task_time(us)"])) for row in rows)
    trace = Counter(
        (event["args"]["Task Type"], Decimal(event["ts"]), Decimal(str(event["dur"])))
        for event in events
        if event.get("ph") == "X" and "Task Type" in event.get("args", {})
    )
    if table != trace:
        raise ValueError(f"Device records disagree: {len(rows)} tasks, {trace.total()} events")


def read_host_copies(events, count):
    """Track host dispatch even when a synchronous copy has no device DMA entry."""
    selected = (event for event in events if event.get("cat") == "cpu_op" and event["name"] in ("aten::copy_", "aten::bitwise_not_"))
    copies = []
    for event in sorted(selected, key=lambda x: Decimal(x["ts"])):
        if event["name"] == "aten::bitwise_not_":
            copies.append([])
        elif copies:
            copies[-1].append(float(event["dur"]) / 1000)
        else:
            raise ValueError("Host copy before first call marker")
    if len(copies) != count + 1 or copies[-1]:
        raise ValueError("Incomplete host timeline")
    return copies[:-1]


def capture(functions, calls, root):
    from torch_npu import profiler as p

    root.mkdir()
    marker = torch.ones(8, device="npu", dtype=torch.int32)
    rows = []

    def boundary():
        marker.bitwise_not_()
        torch.npu.synchronize()

    boundary()
    with p.profile(
        activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
        schedule=p.schedule(wait=0, warmup=0, active=1, repeat=1),
        on_trace_ready=p.tensorboard_trace_handler(str(root)),
    ) as prof:
        boundary()
        for name, (fn, batches) in functions.items():
            for i in range(calls):
                batch = i % len(batches)
                args = batches[batch]
                start = perf_counter_ns()
                fn(*args)
                submitted = perf_counter_ns()
                torch.npu.synchronize()
                end = perf_counter_ns()
                rows.append(
                    {
                        "case": name,
                        "batch": batch,
                        "host_ms": (submitted - start) / 1e6,
                        "end_to_end_ms": (end - start) / 1e6,
                    }
                )
                boundary()
        prof.step()

    (path,) = root.glob("*/ASCEND_PROFILER_OUTPUT/task_time.csv")
    with path.open(newline="") as f:
        table = list(csv.DictReader(f))
    with path.with_name("trace_view.json").open() as f:
        events = json.load(f)
    verify_tasks(table, events)
    groups = read_tasks(table, len(rows))
    host_copies = read_host_copies(events, len(rows))
    for row, tasks, host in zip(rows, groups, host_copies, strict=True):
        kernels = [t for t in tasks if t["compute"]]
        copies = [t for t in tasks if t["copy"]]
        row.update(
            compute_ms=sum(t["ms"] for t in kernels),
            launches=len(kernels),
            copy_ms=sum(t["ms"] for t in copies),
            copies=len(copies),
            host_copy_ms=sum(host),
            host_copies=len(host),
        )
        row["tasks"] = tasks
    (root / "calls.json").write_text(json.dumps(rows))
    return rows


def summarize(pairs):
    rounds = []
    samples = {"eager": [], "compiled": []}
    for pair in pairs:
        values = {}
        for mode, collected in samples.items():
            rows = pair[mode]
            collected.extend(rows)
            values[mode] = fmean(r["compute_ms"] for r in rows)
        rounds.append(values["compiled"] / values["eager"])
    metrics = (
        "compute_ms",
        "launches",
        "copy_ms",
        "copies",
        "host_ms",
        "end_to_end_ms",
        "host_copy_ms",
        "host_copies",
    )
    return {
        "paired_ratios": rounds,
        "median_ratio": median(rounds),
        "device_speedup": 1 / median(rounds),
        "range": [min(rounds), max(rounds)],
        "per_call_median": {mode: {field: median(r[field] for r in rows) for field in metrics} for mode, rows in samples.items()},
    }


def publish(result, args, **metadata):
    """给静态前向和有状态请求的测量记录附上运行环境。"""
    target = args.target
    if args.backend == "tilelang" and target is None:
        from torch_tilelang import GraphConfig
        from torch_tilelang.compat.tilelang import resolve_graph_context

        target = "pto" if resolve_graph_context(GraphConfig()).module.name == "pto" else "ascendc"
    result.update(metadata)
    result.update(device=str(args.device), device_name=torch.npu.get_device_name(args.device), target=target, backend=args.backend)
    path = args.output / "summary.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Summary saved to {path.resolve()}")
    return result


@torch.inference_mode()
def benchmark(model, compiled, batches, args, **metadata):
    """校验和内部选优完成后，按批次轮换输入，在同一轮内测量双方。"""
    from torch_tilelang.compat.profiler import profiling_active

    if profiling_active():
        raise RuntimeError("已有性能采集器正在运行，请关闭后再测速")
    warmups, rounds, calls = 10, 8, 64
    functions = {"eager": (model, batches), "compiled": (compiled, batches)}
    for fn, _ in functions.values():
        for i in range(warmups):
            fn(*batches[i % len(batches)])
        torch.npu.synchronize()

    pairs = []
    for i in range(rounds):
        print(f"Profiling round {i + 1}/{rounds} ({calls} calls per mode)", flush=True)
        rows = capture(functions, calls, args.output / f"round-{i}")
        pair = {mode: [r for r in rows if r["case"] == mode] for mode in functions}
        if any(len(group) != calls for group in pair.values()):
            raise ValueError(f"Incomplete paired measurements in round {i + 1}")
        pairs.append(pair)
        functions = dict(reversed(list(functions.items())))

    result = summarize(pairs)
    result["schedule"] = {"warmups": warmups, "rounds": rounds, "calls_per_mode": calls}
    label = "TileLang" if args.backend == "tilelang" else args.backend
    for mode, name in (("eager", "Eager"), ("compiled", label)):
        stats = result["per_call_median"][mode]
        print(
            f"{name} median device compute {stats['compute_ms'] * 1000:.2f} us, "
            f"{stats['launches']:g} kernels, profiled end-to-end {stats['end_to_end_ms']:.3f} ms"
        )
    print(f"Device speedup (eager / {label}) {result['device_speedup']:.2f}x")
    return publish(result, args, **metadata)
