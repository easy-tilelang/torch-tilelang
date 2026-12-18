"""Compare two grouped sum launches with one, then measure real graph selection.

    python scripts/benchmark_grouped_launches.py --output /tmp/grouped-launches.json
"""

import argparse
from contextlib import nullcontext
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

import torch_tilelang
from torch_tilelang import GraphConfig, autotune, make_backend
from torch_tilelang.candidates import _rewrite_graph
from torch_tilelang.config import _ScheduleConfig
from torch_tilelang.frontend import import_partition
from torch_tilelang.fusion import MEASUREMENT_ROUNDS
from torch_tilelang.compat.profiler import measure_kernel_plans
from torch_tilelang.errors import MeasurementUnavailableError

if __package__:
    from .benchmark_transformer_revisions import software_versions, source_hash
    from .kernel_replay import capture_launches, preallocated
    from .transformer_timing import _paired_ratio, benchmark_callables
else:
    from benchmark_transformer_revisions import software_versions, source_hash
    from kernel_replay import capture_launches, preallocated
    from transformer_timing import _paired_ratio, benchmark_callables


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
    return tuple(F.embedding_bag(*inputs[i:i + 3], mode="sum") for i in range(0, len(inputs), 3))


def cores_per_table(groups):
    """Equal-size tables split the scheduled block grid evenly unless it saturates."""
    counts = set()
    for name, launches in groups.items():
        width = _WIDTHS[name]
        for kernel, _ in launches:
            axis = kernel.prim_func.body
            if getattr(axis, "attr_key", None) != "thread_extent" or axis.node.thread_tag != "blockIdx.x":
                raise RuntimeError("Missing grouped kernel grid")
            count, remainder = divmod(int(axis.value), width)
            if remainder:
                raise ValueError("Unequal core allocations within a launch, reduce --bags")
            counts.add(count)
    if len(counts) != 1:
        raise ValueError("Unequal core allocations per table, reduce --bags")
    return counts.pop()


def prepare(inputs, config, width=None):
    reports = []
    backend = make_backend(config)

    def capture(graph, args):
        run = backend(graph, args)
        reports.append(run.graph_report)
        return run

    # Only the fixed comparison overrides grouping. Keep the actual Dynamo,
    # partition and runtime guard paths for the synchronized graph timings.
    def lower(graph, args, **options):
        return import_partition(_rewrite_graph(graph), args, fuse_bags=True, horizontal_capacity=width, **options)

    call = partial(torch.compile(sums, backend=capture, fullgraph=True, dynamic=False), *inputs)
    # Fixed comparisons bypass selection only inside this experiment.
    fixed = patch("torch_tilelang.backend._CompiledPartition._optimize", lambda self, mod, base, *_: base)
    with (fixed if width is not None else nullcontext(),
          patch("torch_tilelang.backend.import_partition", lower) if width else nullcontext()):
        torch.npu.synchronize()
        start = perf_counter()
        result = call()
        torch.npu.synchronize()
        first_ms = (perf_counter() - start) * 1000
    _check(result, sums(*inputs))
    partition(reports)
    return call, reports, first_ms


def prepare_optimized(inputs, config):
    # A rejected rewrite can leave the previous stage's decision and samples
    # in the partition report. Observe the grouped search itself, including
    # a full search that supersedes a slow cache hit.
    measure = autotune.measure_kernel_plans
    measurement = {"status": "not_run"}

    def capture(*args, **kwargs):
        nonlocal measurement
        try:
            samples = measure(*args, **kwargs)
        except MeasurementUnavailableError as error:
            measurement = {"status": "unavailable", "reason": str(error)}
            raise
        measurement = {"status": "measured", "rounds": len(samples[0])}
        return samples

    with patch.object(autotune, "measure_kernel_plans", capture):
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
    launches, outputs = capture_launches(call)
    if (len(launches) != part.kernel_count or len(launches) * width != _TABLES
            or any(len(args) != 4 * width or kernel.prim_func.attrs["tl.graph_schedule"] != "grouped_embedding_bag"
                   for kernel, args in launches)):
        raise RuntimeError(f"Expected grouped launches with {width} tables each: {part}")
    return launches, outputs


@torch.inference_mode()
def run(device, target, bags, shared, rounds):
    torch._dynamo.reset()
    torch.manual_seed(0)
    config = GraphConfig(target=target, compare_native=False)
    fixed = _ScheduleConfig(target=target, vector_width=4, compare_native=False)
    inputs = make_inputs(device, bags, shared)
    eager = partial(sums, *inputs)
    plans = {name: prepare(inputs, fixed, width) for name, width in _WIDTHS.items()}
    groups, outputs = {}, {}
    for name, width in _WIDTHS.items():
        call, reports, _ = plans[name]
        groups[name], outputs[name] = capture_group(call, partition(reports), width)
    cores = cores_per_table(groups)
    replay = {name: preallocated(launches) for name, launches in groups.items()}
    plans["baseline"] = prepare(inputs, config, width=0)
    plans["optimized"], selection = prepare_optimized(inputs, config)

    # Every captured output must track the live index buffers. Validate before
    # replaying the raw kernels, which bypass all graph-level bounds checks.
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
    timing = benchmark_callables({
        "preallocated": replay,
        "end_to_end": {name: plans[name][0] for name in _WIDTHS},
        "selection": {"eager": eager, "baseline": plans["baseline"][0], "optimized": plans["optimized"][0]},
    }, device, repeats=rounds)
    timing["protocol"].update(
        preparation_order=list(plans),
        first_call_scope="first call in this process, sharing compiler caches with earlier plans",
        selection_rounds=MEASUREMENT_ROUNDS,
        kernel_boundary="sum of device kernel durations per preallocated replay, excluding gaps",
        kernel_warmup_calls=10,
        kernel_samples_per_round=64,
        round_statistic={"kernel_ms": "mean", "event_ms": "median", "wall_ms": "median"},
        across_rounds="median",
    )
    scopes = {name: scope["variants"] for name, scope in timing["scopes"].items()}
    for name, values in zip(replay, samples, strict=True):
        scopes["preallocated"][name].update(kernel_ms=values, median_kernel_ms=median(values))

    return {
        "input": {"tables": _TABLES, "table_shape": [_ROWS, _COLUMNS], "dtype": "float32", "bags": bags,
                  "index_dtype": "int32", "bag_size": _BAG_SIZE, "shared_indices_and_offsets": shared, "seed": 0},
        "fixed": {"tables_per_launch": _WIDTHS, "cores_per_table": cores, "threads": fixed.threads,
                  "num_cores": fixed.num_cores, "vector_width": fixed.vector_width},
        "plans": {name: {"first_call_ms": first, "partition": asdict(partition(reports))}
                  for name, (_, reports, first) in plans.items()},
        "protocol": timing["protocol"], "timing": scopes, "selection_measurement": selection,
        "wall_speedup": {
            "split_over_merged": _paired_ratio(scopes["end_to_end"]["split"], scopes["end_to_end"]["merged"], "wall"),
            "baseline_over_optimized": (
                _paired_ratio(scopes["selection"]["baseline"], scopes["selection"]["optimized"], "wall")
                if selection["status"] == "measured" else None
            ),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("ascendc", "pto"), default="ascendc")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--bags", type=int, default=128)
    parser.add_argument("--shared-indices", action="store_true",
                        help="Reuse indices and offsets across tables (requires repeated kernel arguments)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 3 or args.bags < 1:
        parser.error("use at least three rounds and one bag")
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    data = run(device, args.target, args.bags, args.shared_indices, args.rounds)
    data.update(target=args.target, versions=software_versions(), device=torch.npu.get_device_name(device),
                cpu_affinity=sorted(os.sched_getaffinity(0)),
                visible_devices=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"), omp_num_threads=os.environ.get("OMP_NUM_THREADS"),
                source_sha256=source_hash(Path(torch_tilelang.__file__).resolve().parents[1]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
