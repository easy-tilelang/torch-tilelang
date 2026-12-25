"""Pair two public backend versions on the same stateful prefill and decode steps."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
import torch_tilelang

from scripts.benchmarks.environment import benchmark_metadata, source_hash
from scripts.compare_device import load_baseline

from . import deepseek_v41_draft as draft_example


def prepare(package, draft, steps, expected):
    reports = []
    backend = package.make_backend()

    def capture(gm, inputs, **kwargs):
        run = backend(gm, inputs, **kwargs)
        reports.append(run.graph_report)
        return run

    options = dict(backend=capture, fullgraph=True, dynamic=False, options=None)
    run = draft_example.compile_draft(draft, steps, options)
    with package.tuning_session():
        for _ in range(draft_example.WARMUP):
            out, _ = draft_example.replay(draft, steps, run, reports=reports)
            torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-5)
    draft_example.flash.report_coverage(reports)
    return run, reports, len(reports)


def coverage(reports):
    parts = [part for graph in reports for part in graph.partitions]
    return dict(
        graphs=len(reports),
        partitions=len(parts),
        native_nodes=sum(len(graph.native_nodes) for graph in reports),
        graph_fallbacks=sum(bool(graph.fallback_reason) for graph in reports),
        partition_fallbacks=sum(part.fallback_calls for part in parts),
        targets=sorted({part.target_backend for part in parts if part.compiled_calls and part.kernel_count}),
    )


def summarize(samples, stages):
    rows = [[sum(step_times[stages]) for step_times in trials] for trials in samples]
    changes = [100 * (current / baseline - 1) for baseline, current in zip(*rows, strict=True)]
    return dict(medians_ms=list(map(median, rows)), paired_change_pct=median(changes), faster_rounds=sum(t < 0 for t in changes))


@torch.inference_mode()
def compare(baseline_src, rounds):
    packages = load_baseline(baseline_src), torch_tilelang
    torch.manual_seed(41)
    torch.npu.set_device(0)
    draft, steps = draft_example.make_request(torch.device("npu:0"))
    expected, _ = draft_example.replay(draft, steps, draft)
    plans = [prepare(pkg, draft, steps, expected) for pkg in packages]
    samples = [[], []]
    sequences = [{}, {}]
    for i in range(rounds):
        for j in (i % 2, 1 - i % 2):
            run, reports, count = plans[j]
            out, times = draft_example.replay(draft, steps, run, sequences=sequences[j], reports=reports)
            if len(reports) != count:
                raise RuntimeError("Unexpected compilation during measurement")
            torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-5)
            samples[j].append(times)
        print(i, *(round(sum(s[-1]), 4) for s in samples), flush=True)

    observations = [coverage(reports) for _, reports, _ in plans]
    if observations[0]["targets"] != observations[1]["targets"]:
        raise RuntimeError("Different compilation targets")
    report = dict(
        environment=benchmark_metadata(),
        baseline_sha256=source_hash(baseline_src),
        seed=41,
        warmups=draft_example.WARMUP,
        rounds=rounds,
        order=["baseline", "current"],
        coverage=observations,
        samples_ms=samples,
        launches=[{pos: len(names) for pos, names in seq.items()} for seq in sequences],
    )
    for stage, indices in [("prefill", slice(1)), ("decode", slice(1, None)), ("total", slice(None))]:
        report[stage] = summarize(samples, indices)
        print(stage, report[stage], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-src", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = compare(args.baseline_src, rounds=8)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
