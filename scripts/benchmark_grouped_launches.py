"""Compare two grouped sum launches with one, then measure real graph selection.

python scripts/benchmark_grouped_launches.py --output /tmp/grouped-launches.json
"""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
from functools import partial
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch
import torch.nn.functional as F

from torch_tilelang import GraphConfig, make_backend
from torch_tilelang.compat import profiler
from torch_tilelang.planning import Policy
from torch_tilelang.compat.profiler import measure_kernel_plans
from torch_tilelang.errors import MeasurementUnavailableError
from tvm import tirx

if __package__:
    from .benchmarks import environment, kernel_replay, timing
else:
    from benchmarks import environment, kernel_replay, timing


_TABLES, _ROWS, _COLUMNS, _BAG_SIZE = 4, 1024, 16, 5
_WIDTHS = {"split": _TABLES // 2, "merged": _TABLES}
_check = partial(torch.testing.assert_close, rtol=1e-4, atol=1e-5, check_stride=True)


def make_inputs(device, bags, shared):
    inputs = []
    for _ in range(_TABLES):
        if not shared or not inputs:
            indices = torch.randint(_ROWS, (bags * _BAG_SIZE,), device=device, dtype=torch.int32)
            offsets = torch.arange(0, indices.numel(), _BAG_SIZE, device=device, dtype=torch.int32)
        inputs.extend((indices, torch.randn(_ROWS, _COLUMNS, device=device, dtype=torch.float32), offsets))
    return tuple(inputs)


def sums(*inputs):
    return tuple(F.embedding_bag(*inputs[i : i + 3], mode="sum") for i in range(0, len(inputs), 3))


def fixed_schedule(groups):
    """Require equivalent per-table grids, SIMT lanes and copy widths."""
    counts, threads, widths = set(), set(), set()
    for name, launches in groups.items():
        tables = _WIDTHS[name]
        for kernel, _ in launches:
            func = kernel.prim_func
            axes = {"blockIdx.x": [], "threadIdx.x": []}

            def visit(node):
                if isinstance(node, tirx.For) and node.thread_binding is not None:
                    tag, extent = node.thread_binding.thread_tag, node.extent
                elif isinstance(node, tirx.AttrStmt) and node.attr_key == "thread_extent":
                    tag, extent = node.node.thread_tag, node.value
                else:
                    return
                if tag in axes:
                    axes[tag].append(int(extent))

            tirx.stmt_functor.post_order_visit(func.body, visit)
            if len(axes["blockIdx.x"]) != 1 or len(axes["threadIdx.x"]) != tables:
                raise RuntimeError(f"Expected one kernel grid and a SIMT loop for each table, found {axes}")
            count, remainder = divmod(axes["blockIdx.x"][0], tables)
            if remainder:
                raise ValueError("Unequal core allocations within a launch, use --bags 128")
            counts.add(count)
            threads.update(axes["threadIdx.x"])
            widths.update(map(int, func.attrs.get("tl.graph_vector_widths", [func.attrs["tl.graph_vector_width"]])))
    if len(counts) != 1 or len(threads) != 1 or len(widths) != 1:
        raise ValueError("Unequal per-table schedules, use --bags 128")
    return {"cores_per_table": counts.pop(), "threads": threads.pop(), "vector_width": widths.pop()}


def prepare(inputs, config, width=None):
    reports = []
    backend = make_backend(config)

    def capture(graph, args):
        run = backend(graph, args)
        reports.append(run.graph_report)
        return run

    call = partial(torch.compile(sums, backend=capture, fullgraph=True, dynamic=False), *inputs)
    # Override only the materialization policy, preserving numerical validation.
    from torch_tilelang.planning import plan

    def fixed(graph):
        return plan(graph, Policy(bags=width or 1))

    with ExitStack() as stack:
        if width is not None:
            stack.enter_context(patch("torch_tilelang.optimizer.plan", fixed))
            stack.enter_context(patch("torch_tilelang.optimizer._strategies", return_value=()))
        torch.npu.synchronize()
        start = perf_counter()
        result = call()
        torch.npu.synchronize()
        first_ms = (perf_counter() - start) * 1000
    _check(result, sums(*inputs))
    partition(reports)
    return call, reports, first_ms


def prepare_optimized(inputs, config):
    # Count only the optimizer comparison, independently of replay timing.
    measure = profiler.measure_kernel_plans
    measurement = {"status": "not_run"}

    def capture(runners, *args, **kwargs):
        nonlocal measurement
        try:
            samples = measure(runners, *args, **kwargs)
        except MeasurementUnavailableError as error:
            measurement = {"status": "unavailable", "reason": str(error)}
            raise
        measurement = {"status": "measured", "rounds": len(samples[0]), "kernel_counts": [r.kernel_count for r in runners]}
        return samples

    with patch.object(profiler, "measure_kernel_plans", capture):
        plan = prepare(inputs, config)
    return plan, measurement


def partition(reports):
    if len(reports) != 1 or len(reports[0].partitions) != 1:
        raise RuntimeError(f"Expected one graph with a single partition: {reports}")
    report = reports[0]
    part = report.partitions[0]
    if report.native_nodes or report.fallback_reason or not part.compiled or part.fallback_calls:
        raise RuntimeError(f"Expected one fully compiled partition without fallback: {report}")
    return part


def capture_group(call, part, width):
    launches, outputs = kernel_replay.capture_launches(call)
    if (
        len(launches) != part.kernel_count
        or len(launches) * width != _TABLES
        or any(
            len(args) not in (4 * width, 2 * width + 2) or kernel.prim_func.attrs["tl.graph_schedule"] != "grouped_embedding_bag"
            for kernel, args in launches
        )
    ):
        raise RuntimeError(f"Expected grouped launches with {width} tables each: {part}")
    return launches, outputs


@torch.inference_mode()
def run(device, target, bags, shared, rounds):
    torch._dynamo.reset()
    torch.manual_seed(0)
    config = GraphConfig(target=target, compare_native=False)
    inputs = make_inputs(device, bags, shared)
    eager = partial(sums, *inputs)
    plans = {name: prepare(inputs, config, width) for name, width in _WIDTHS.items()}
    groups, outputs = {}, {}
    for name, width in _WIDTHS.items():
        call, reports, _ = plans[name]
        groups[name], outputs[name] = capture_group(call, partition(reports), width)
    schedule = fixed_schedule(groups)
    replay = {name: kernel_replay.preallocated(launches) for name, launches in groups.items()}
    plans["baseline"] = prepare(inputs, config, width=0)
    plans["optimized"], selection = prepare_optimized(inputs, config)

    # Verify that both graph calls and raw kernels read the updated index buffers.
    for indices in dict.fromkeys(inputs[::3]):
        indices.random_(0, _ROWS)
    expected = eager()
    for call, _, _ in plans.values():
        _check(call(), expected)
    for name, submit in replay.items():
        submit()
        _check(outputs[name], expected)

    # Report the arithmetic mean of all replays, independent of the selection statistic.
    samples = measure_kernel_plans(list(replay.values()), (), device, rounds, raw=True)
    measurements = timing.benchmark_callables(
        {
            "preallocated": replay,
            "end_to_end": {name: plans[name][0] for name in _WIDTHS},
            "selection": {"eager": eager, "baseline": plans["baseline"][0], "optimized": plans["optimized"][0]},
        },
        device,
        repeats=rounds,
    )
    measurements["protocol"].update(
        preparation_order=list(plans),
        first_call_scope="first call in this process, sharing compiler caches with earlier plans",
        selection_rounds=selection.get("rounds"),
        kernel_boundary="sum of device kernel durations per preallocated replay, excluding gaps",
        kernel_warmup_calls=profiler.WARMUP_CALLS,
        kernel_samples_per_round=profiler.CALLS_PER_ROUND,
        round_statistic={"kernel_ms": "mean", "event_ms": "median", "wall_ms": "median"},
        across_rounds="median",
    )
    scopes = {name: scope["variants"] for name, scope in measurements["scopes"].items()}
    for name, values in zip(replay, samples, strict=True):
        scopes["preallocated"][name].update(kernel_ms=values, median_kernel_ms=median(values))

    return {
        "input": {
            "tables": _TABLES,
            "table_shape": [_ROWS, _COLUMNS],
            "dtype": "float32",
            "bags": bags,
            "index_dtype": "int32",
            "bag_size": _BAG_SIZE,
            "shared_indices_and_offsets": shared,
            "seed": 0,
        },
        "fixed": {
            "tables_per_launch": _WIDTHS,
            **schedule,
            "num_cores": torch.npu.get_device_properties(device).vector_core_num,
        },
        "plans": {name: {"first_call_ms": first, "partition": asdict(partition(reports))} for name, (_, reports, first) in plans.items()},
        "protocol": measurements["protocol"],
        "timing": scopes,
        "selection_measurement": selection,
        "wall_speedup": {
            "split_over_merged": timing.paired_ratio(scopes["end_to_end"]["split"], scopes["end_to_end"]["merged"], "wall"),
            "baseline_over_optimized": (
                timing.paired_ratio(scopes["selection"]["baseline"], scopes["selection"]["optimized"], "wall")
                if selection["status"] == "measured"
                else None
            ),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("ascendc", "pto"), default="ascendc")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--bags", type=int, default=128, help="Bags per table. Both grids must assign equal resources per table.")
    parser.add_argument("--shared-indices", action="store_true", help="Reuse indices and offsets across tables")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 3 or args.bags < 1:
        parser.error("use at least three rounds and one bag")
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    data = run(device, args.target, args.bags, args.shared_indices, args.rounds)
    data.update(
        **environment.benchmark_metadata(),
        target=args.target,
        device=torch.npu.get_device_name(device),
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        visible_devices=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        omp_num_threads=os.environ.get("OMP_NUM_THREADS"),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
