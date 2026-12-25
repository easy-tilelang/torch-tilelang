"""Compare two source trees on identical inputs in one interleaved NPU capture."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import median
import sys

import torch
import torch_tilelang
from torch_tilelang.compat import profiler

if __package__:
    from . import benchmark_grouped_launches as grouped
    from .benchmark_graph_attribution import profile_device
    from .benchmarks import environment, workloads
else:
    import benchmark_grouped_launches as grouped
    from benchmark_graph_attribution import profile_device
    from benchmarks import environment, workloads


def load_baseline(source):
    path = (source / "torch_tilelang" / "__init__.py").resolve(strict=True)
    if path == Path(torch_tilelang.__file__).resolve():
        raise ValueError("The baseline must be a separate source tree")
    spec = spec_from_file_location("_baseline_torch_tilelang", path)
    package = module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    return package


def _broadcast(x, bias):
    return torch.relu(x + bias) * bias


def _branches(x, y):
    return torch.relu(torch.cat((x, y), dim=1)), torch.relu(x + y) * y


def _projections(x, y, *weights):
    branches = tuple(torch.sigmoid(torch.nn.functional.linear(x, w).relu()) for w in weights)
    return (*branches, (x + y).relu())


def _chain(x):
    for _ in range(4):
        x = torch.relu(x * 0.75 + 0.25)
    return x


def _row_scale(x):
    return torch.rsqrt(x.mean(-1, keepdim=True) + 1e-6)


def cases(device, seed):
    rng = torch.Generator().manual_seed(seed)
    for name, fn, shapes in (
        ("broadcast", _broadcast, ((7, 65), (65,))),
        ("branches", _branches, ((32, 65), (32, 65))),
        ("projections", _projections, ((16, 32),) * 2 + ((32, 32),) * 4),
        ("chain", _chain, ((256, 1024),)),
        ("reduction", _row_scale, ((128, 256),)),
    ):
        batches = []
        for _ in range(2):
            inputs = tuple(torch.randn(shape, generator=rng).to(device) for shape in shapes)
            batches.append((inputs[0].abs(),) if fn is _row_scale else inputs)
        yield name, fn, batches
    for name in ("attention", "ffn"):
        graph = workloads.make_workload(name, device=device, dtype=torch.bfloat16, seed=seed)
        yield name, graph.model, (graph.inputs, graph.second_inputs)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        tables = [grouped.make_inputs("cpu", bags=128, shared=False) for _ in range(2)]
    yield "grouped", grouped.sums, [tuple(x.to(device) for x in batch) for batch in tables]


def prepare(package, model, batches):
    backend = package.make_backend()
    reports = []

    def capture(gm, inputs):
        run = backend(gm, inputs)
        reports.append(run.graph_report)
        return run

    compiled = torch.compile(model, fullgraph=True, dynamic=False, backend=capture)
    for inputs in batches:
        tol = 0.02 if inputs[0].dtype == torch.bfloat16 else 1e-4
        torch.testing.assert_close(compiled(*inputs), model(*inputs), rtol=tol, atol=tol, check_stride=True)
    (report,) = reports
    (part,) = report.partitions
    if (
        report.native_nodes
        or report.fallback_reason
        or part.fallback_calls
        or part.compiled_calls != len(batches)
        or not part.compiled
        or not part.kernel_count
        or len(part.kernels) != part.kernel_count
    ):
        raise RuntimeError(f"Expected complete compiled coverage: {report}")
    compiled.kernel_count = part.kernel_count
    return compiled, part


def _verify_launches(cases):
    """Export once per target. Verify all repetitions before publishing any row."""

    def replay():
        for runners, inputs, _ in cases:
            for run in runners:
                run(*inputs)

    observed = profile_device(replay, calls=3)["names_in_launch_order"]
    expected = [list(row["baseline"]["launches"] + row["current"]["launches"]) for _, _, row in cases]
    if observed != [name for sequence in expected for name in sequence]:
        raise RuntimeError(f"Unexpected device tasks in the paired execution: {observed}")
    for (_, _, row), sequence in zip(cases, expected, strict=True):
        row["verified_tasks"] = sequence


def compare(packages, model, batches, rounds, *, verify_tasks=False, audit=None):
    if audit is None:
        torch._dynamo.reset()
    runners, parts = zip(*(prepare(package, model, batches) for package in packages))
    inputs = batches[0]
    capture = profiler.capture_kernel_plans(runners, inputs, inputs[0].device, rounds, raw=True)
    result = {"shapes": [list(arg.shape) for arg in inputs], "dtypes": [str(arg.dtype) for arg in inputs]}
    for key, part, names, samples, calls, launches in zip(
        ("baseline", "current"), parts, capture.names, capture.samples, capture.calls, capture.launches, strict=True
    ):
        if names != tuple(kernel.name for kernel in part.kernels):
            raise RuntimeError(f"Measured launches differ from {key} plan: {names}")
        result[key] = dict(
            target=part.target_backend,
            targets=part.targets,
            launches=names,
            buffers=[dict(shapes=k.buffer_shapes, dtypes=k.buffer_dtypes) for k in part.kernels],
            launch_means_us=[[1000 * t for t in row] for row in launches],
            median_us=1000 * median(samples),
            samples_us=[1000 * t for t in samples],
            calls_us=[[1000 * t for t in row] for row in calls],
            decision=part.fusion_decision.reason,
        )
    if parts[0].target_backend != parts[1].target_backend:
        raise RuntimeError("Different compilation targets")
    result["paired_change_pct"] = 100 * median(b / a - 1 for a, b in zip(*capture.samples, strict=True))
    reference, candidate = ([median(row) for row in plan] for plan in capture.calls)
    result["paired_call_median_change_pct"] = 100 * median(b / a - 1 for a, b in zip(reference, candidate, strict=True))
    if audit is not None:
        audit.append((runners, inputs, result))
    elif verify_tasks:
        _verify_launches([(runners, inputs, result)])
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-src", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--verify-tasks", action="store_true", help="Check the full torch_npu device task export separately")
    args = parser.parse_args()
    if args.rounds < 4 or args.rounds % 2:
        parser.error("Use an even number of rounds >= 4 so each version starts equally often")
    packages = (load_baseline(args.baseline_src), torch_tilelang)
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    result = dict(
        environment.benchmark_metadata(),
        baseline_sha256=environment.source_hash(args.baseline_src),
        device=torch.npu.get_device_name(device),
        seed=args.seed,
        warmups=profiler.WARMUP_CALLS,
        calls_per_round=profiler.CALLS_PER_ROUND,
        rounds=args.rounds,
        cases={},
    )
    # Resetting Dynamo between capture and export would invalidate the plans.
    torch._dynamo.reset()
    audit = [] if args.verify_tasks else None
    for name, model, batches in cases(device, args.seed):
        row = result["cases"][name] = compare(packages, model, batches, args.rounds, audit=audit)
        print(
            f"{name}: {row['baseline']['median_us']:.3f} -> {row['current']['median_us']:.3f} us ({row['paired_change_pct']:+.2f}%)",
            flush=True,
        )
    if audit:
        _verify_launches(audit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
