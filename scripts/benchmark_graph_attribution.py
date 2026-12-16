"""Attribute end-to-end latency of three warmed BF16 Ascend graph workloads.

    ASCEND_RT_VISIBLE_DEVICES=5 OMP_NUM_THREADS=1 taskset -c 112-115 \
      python scripts/benchmark_graph_attribution.py --output /tmp/attribution.json
"""

import argparse
from contextlib import nullcontext
import csv
from dataclasses import asdict
from functools import partial
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import tarfile
import tempfile
import time
from unittest.mock import patch

import torch
import torch_tilelang
from torch_tilelang import GraphConfig, build_runner, make_backend
from torch_tilelang.backend import _signature
from torch_tilelang.fusion import make_fusion_candidate
from torch_tilelang.runtime import TorchGraphRunner

if __package__:
    from .benchmark_transformer_revisions import software_versions, source_hash
    from .kernel_replay import capture_launches, preallocated
    from .transformer_timing import benchmark_callables
    from .transformer_workloads import make_workload
else:
    from benchmark_transformer_revisions import software_versions, source_hash
    from kernel_replay import capture_launches, preallocated
    from transformer_timing import benchmark_callables
    from transformer_workloads import make_workload


_DEVICE_PROFILE_CALLS = 6


def add_relu(view, bias):
    return torch.relu(view + bias)


def workload(name, device):
    if name == "ffn":
        case = make_workload(name, device=device, dtype=torch.bfloat16, seed=0)
        return case.model, (case.inputs, case.second_inputs)
    generator = torch.Generator().manual_seed(0)
    batches = []
    for _ in range(2):
        base = torch.randn(1024, 1024, generator=generator).to(device, torch.bfloat16)
        bias = torch.randn(1024, generator=generator).to(device, torch.bfloat16)
        batches.append((base.t(), bias))
    return (torch.add if name == "transpose_add" else add_relu), batches


def prepare(name, target, device):
    torch._dynamo.reset()
    model, batches = workload(name, device)
    config = GraphConfig(target=target, partition_policy="ordered", strict=True, fusion="off")
    backend = make_backend(config)
    reports = []

    def capture(graph, inputs):
        fn = backend(graph, inputs)
        reports.append(fn.graph_report)
        return fn

    # Compare the explicit single-kernel fusion candidate through the same
    # Dynamo and partition wrappers. This experiment does not select defaults.
    def build_fused(mod, config, **kwargs):
        return build_runner(make_fusion_candidate(mod), config, **kwargs)

    fused = name == "transpose_add_relu"
    with patch("torch_tilelang.backend.build_runner", build_fused) if fused else nullcontext():
        compiled = torch.compile(model, backend=capture, fullgraph=True, dynamic=False)
        for args in batches:
            expected = model(*args)
            actual = compiled(*args)
            tol = 0.02 if name == "ffn" else 0
            torch.testing.assert_close(actual, expected, atol=tol, rtol=tol, check_stride=True)
    report, = reports
    part, = report.partitions
    if (report.native_nodes or report.fallback_reason or not part.compiled or part.fallback_calls
            or part.compiled_calls != 2 or (name != "ffn" and part.kernel_count != 1)):
        raise RuntimeError(f"Incomplete execution of {name}: {report}")
    if name == "ffn" and part.kernel_count < 2:
        raise RuntimeError(f"Expected both FFN projections: {report}")
    args = batches[0]
    return {"eager": partial(model, *args), "compiled": partial(compiled, *args)}, report, args


def capture_partition(fn):
    """Cached partitions enter the runner directly with per-call storage formats."""
    runners = []
    run = TorchGraphRunner._run_with_storage_formats

    def capture_runner(runner, args, linear_storage_by_id):
        runners.append((runner, args, linear_storage_by_id))
        return run(runner, args, linear_storage_by_id)

    with patch.object(TorchGraphRunner, "_run_with_storage_formats", capture_runner):
        launches, _ = capture_launches(fn)
    if len(runners) != 1:
        raise RuntimeError(f"Expected one warmed partition execution, captured {len(runners)}")
    return launches, *runners[0]


def host_round(fn, samples=51):
    times = []
    for _ in range(samples):
        torch.npu.synchronize()
        start = time.perf_counter_ns()
        result = fn()
        times.append((time.perf_counter_ns() - start) / 1000)
        del result
    torch.npu.synchronize()
    return statistics.median(times)


def host_probes(launches, runner, inputs, linear_storage_by_id, rounds):
    # All three workloads use one output per native call; keep native outputs
    # alive during replay, so no allocation, layout conversion or graph wrapper
    # runs inside the adapter submission probe.
    allocations = [(args[-1].shape, args[-1].dtype, args[-1].device) for _, args in launches]

    def allocate():
        return [torch.empty(shape, dtype=dtype, device=device) for shape, dtype, device in allocations]

    def signature():
        return _signature(inputs, transpose_views=runner.has_transpose_views, linear_storage_by_id={})

    probes = {"partition_signature": signature, "fresh_outputs": allocate, "preallocated_submission": preallocated(launches)}
    results = {name: [host_round(fn) for _ in range(rounds)] for name, fn in probes.items()}
    # Retain the actual input validation, stream recording and slot setup.
    # Returning the first input makes this a host-only control invocation.
    with patch.object(runner, "_execution_plan", ()), patch.object(runner, "_result_slot", 0):
        enter = partial(runner._run_with_storage_formats, inputs, linear_storage_by_id)
        results["runner_entry"] = [host_round(enter) for _ in range(rounds)]
    return results


def summarize_tasks(rows, calls):
    """Split a homogeneous profiler capture only if every invocation agrees."""
    if not rows or len(rows) % calls:
        raise ValueError(f"Profiler recorded {len(rows)} tasks for {calls} invocations")
    size = len(rows) // calls
    names = [r["Name"] for r in rows[:size]]
    durations = []
    for i in range(0, len(rows), size):
        group = rows[i:i + size]
        if [r["Name"] for r in group] != names:
            raise ValueError("Device task sequence changed between warmed invocations")
        samples = [float(r["Duration(us)"]) for r in group]
        if any(not math.isfinite(value) or value <= 0 for value in samples):
            raise ValueError("Device task duration is missing or invalid")
        durations.append(samples)
    return {"names_in_launch_order": names, "task_us_per_call": durations,
            "median_summed_task_us": statistics.median(sum(call) for call in durations)}


def summarize_marked_tasks(rows, calls):
    markers = [i for i, row in enumerate(rows) if "aclnnNeg" in row["Name"]]
    if len(markers) != calls or markers[-1] != len(rows) - 1:
        raise ValueError("Missing device step markers in profiler export")
    group_sizes = [end - start - 1 for start, end in zip([-1, *markers[:-1]], markers)]
    if len(set(group_sizes)) != 1:
        raise ValueError("Incomplete device tasks between step markers")
    return summarize_tasks([row for row in rows if "aclnnNeg" not in row["Name"]], calls)


def profile_device(fn, calls=_DEVICE_PROFILE_CALLS):
    from torch_npu import profiler

    # Provide a framework-visible launch in every step, including when all
    # of fn's kernels pass through raw FFI. Some CANN exports otherwise omit
    # the device task table. Exclude this marker from the measured tasks.
    marker = torch.zeros(1, device="npu")
    torch.neg(marker, out=marker)
    torch.npu.synchronize()
    with tempfile.TemporaryDirectory(prefix="graph-attribution-") as directory:
        with profiler.profile(
            activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
            schedule=profiler.schedule(wait=0, warmup=1, active=calls, repeat=1),
            on_trace_ready=profiler.tensorboard_trace_handler(directory),
        ) as trace:
            for _ in range(calls + 1):
                fn()
                torch.neg(marker, out=marker)
                torch.npu.synchronize()
                trace.step()
        csv_path, = Path(directory).rglob("kernel_details.csv")
        with csv_path.open(newline="") as handle:
            return summarize_marked_tasks(list(csv.DictReader(handle)), calls)


def validate_device_profile(profile, part):
    expected = [kernel.name for kernel in part.kernels]
    observed = profile["names_in_launch_order"]
    if len(expected) != part.kernel_count or observed != expected:
        raise RuntimeError(f"Expected {part.kernel_count} partition kernels in order {expected}, profiler recorded {observed}")


def run(name, target, device, rounds):
    variants, report, args = prepare(name, target, device)
    launches, runner, inputs, formats = capture_partition(variants["compiled"])
    part, = report.partitions
    backend = runner.backend_context.module.name
    if (not launches or len(launches) != part.kernel_count or part.target_backend != backend
            or any(k.backend_context.module.name != backend for k, _ in launches)):
        raise RuntimeError(f"Native launch evidence disagrees with partition: {part}")
    if name == "transpose_add_relu" and len(part.targets) != 2:
        raise RuntimeError("The fused experiment requires both add and ReLU inside the partition")
    for _ in range(30):
        variants["eager"]()
        variants["compiled"]()
    torch.npu.synchronize()
    timing = benchmark_callables({name: variants}, device, repeats=rounds)
    profile = {variant: profile_device(fn) for variant, fn in variants.items()}
    validate_device_profile(profile["compiled"], part)
    return {
        "input_shapes": [list(arg.shape) for arg in args], "input_strides": [list(arg.stride()) for arg in args],
        "forced_fusion_candidate": name == "transpose_add_relu", "partition": asdict(part),
        "native_fx_nodes": len(report.native_nodes),
        "kernel_symbols": [str(kernel.prim_func.attrs["global_symbol"]) for kernel, _ in launches],
        "adapters": sorted({type(kernel.adapter).__name__ for kernel, _ in launches}),
        "timing": timing["scopes"][name], "timing_protocol": timing["protocol"],
        "isolated_host_us": host_probes(launches, runner, inputs, formats, rounds), "device_profile": profile,
    }


def device_snapshot(physical):
    queries = (
        ("npu-smi", {kind: ["-t", kind, "-i", physical] for kind in ("proc-mem", "usages")}),
        ("asys", {"status": ["-r", "status", "-d", physical]}),
    )
    errors = []
    for tool, fields in queries:
        snapshot = {"source": tool}
        for field, options in fields.items():
            try:
                result = subprocess.run([tool, "info", *options], capture_output=True, text=True, timeout=10)
            except (OSError, subprocess.TimeoutExpired, UnicodeError) as error:
                errors.append(f"{tool}: {error}")
                break
            # asys can exit successfully with only an error on stderr.
            output = result.stdout.strip()
            if result.returncode or not output:
                errors.append(f"{tool} {field}: {result.stderr.strip() or output or 'empty response'}")
                break
            snapshot[field] = output
        else:
            return snapshot
    return {"unavailable": "; ".join(errors)}


def verify_revision(revision, digest):
    root = Path(__file__).resolve().parents[1]
    commit = subprocess.check_output(["git", "rev-parse", "--verify", f"{revision}^{{commit}}"], cwd=root, text=True).strip()
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "package.tar"
        subprocess.run(["git", "archive", "-o", archive, commit, "src/torch_tilelang"], cwd=root, check=True)
        with tarfile.open(archive) as sources:
            sources.extractall(tmp, filter="data")
        if source_hash(Path(tmp) / "src") != digest:
            raise ValueError("Loaded torch_tilelang sources differ from --source-revision")
    return commit


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--source-revision", help="Verify the imported package source against this repository revision")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    physical = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    if not physical.isdecimal():
        parser.error("select one physical NPU with ASCEND_RT_VISIBLE_DEVICES")
    if args.rounds < 3:
        parser.error("--rounds must be at least three")
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    source = Path(torch_tilelang.__file__).resolve().parents[1]
    data = {"source_sha256": source_hash(source), "versions": software_versions(), "seed": 0, "dtype": "bfloat16",
            "device": torch.npu.get_device_name(0), "physical_device": int(physical),
            "cpu_affinity": sorted(os.sched_getaffinity(0)), "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "host_samples_per_round": 51, "device_profile_calls": _DEVICE_PROFILE_CALLS, "backends": {}}
    if args.source_revision:
        data["source_revision"] = verify_revision(args.source_revision, data["source_sha256"])
    for target in ("ascendc", "pto"):
        cases = data["backends"][target] = {}
        for name in ("transpose_add", "transpose_add_relu", "ffn"):
            print(f"Measuring {target} {name}", flush=True)
            before = device_snapshot(physical)
            row = run(name, target, device, args.rounds)
            row.update(device_before=before, device_after=device_snapshot(physical))
            cases[name] = row
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
