"""Benchmark Ascend graph schedules and representative Transformer subgraphs.

Examples:
    python scripts/benchmark_graph.py --bench --output /tmp/ascend-graph.json
    python scripts/benchmark_graph.py --workload attention --target pto --bench --output /tmp/attention.json
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import partial
from importlib.metadata import version
import json
from pathlib import Path

import torch

from torch_tilelang import GraphConfig, make_backend
from torch_tilelang.frontend import fx_to_relax
from torch_tilelang.fusion import make_fusion_candidate, validate_runner
from torch_tilelang.runtime import build_runner
from tilelang.profiler import do_bench

if __package__:
    from . import transformer_timing, transformer_workloads
else:
    import transformer_timing
    import transformer_workloads


def model(x, bias):
    return torch.relu(x + bias) * bias


def gemm_epilogue(x, weight, bias):
    return torch.relu(x @ weight + bias)


def kernel_metadata(kernel):
    """Record the compiler's resolved choice, including loaded cache entries."""
    context = kernel.backend_context
    return {
        "target": str(context.target),
        "target_backend": context.module.name,
        "execution_backend": context.execution_backend.name,
        "adapter": type(kernel.adapter).__name__,
    }


def summarize_measurements(result):
    """Keep noisy or missing evidence separate from a valid comparison."""
    for variant in result["variants"].values():
        transformer_timing.summarize_variant(variant)
    rows = result["variants"]
    isolated = result["performance_attribution"]["fusion_isolated"]
    comparison = "fusion_speedup_B_over_C" if isolated else "combined_epilogue_speedup_B_over_C"
    for name, left, right in (
        ("retiling_speedup_A_over_B", "A_default_unfused", "B_candidate_tile_unfused"),
        (comparison, "B_candidate_tile_unfused", "C_candidate_tile_fused"),
    ):
        valid = rows[left]["timing_validity"]["event"]["valid"] and rows[right]["timing_validity"]["event"]["valid"]
        result[name] = rows[left]["median_event_ms"] / rows[right]["median_event_ms"] if valid else None
    if not isolated:
        result["fusion_speedup_B_over_C"] = None


def benchmark_transformer(args, device):
    options = {"target": args.target} if args.target else {}
    config = GraphConfig(partition_policy="ordered", strict=True, fusion="off", execution_backend=args.execution_backend, **options)
    with torch.no_grad():
        workload = transformer_workloads.make_workload(args.workload, device=device, dtype=getattr(torch, args.dtype), seed=args.seed)
        compiled, graph = transformer_workloads.compile_and_validate(workload, config)
        cases = {"whole_graph": {"compiled": partial(compiled, *workload.inputs), "eager": partial(workload.model, *workload.inputs)}}
        result = {
            "workload": args.workload,
            "input_shapes": [list(value.shape) for value in workload.inputs],
            "dtype": args.dtype,
            "seed": args.seed,
            "device": str(device),
            "device_name": torch.npu.get_device_name(device),
            "versions": {name: version(name) for name in ("torch", "torch-npu", "tilelang")},
            "target": config.target,
            "execution_backend": config.execution_backend,
            "partition_policy": config.partition_policy,
            "fusion": config.fusion,
            "graph": graph,
        }
        if args.native_softmax_control:
            control, result["native_softmax_control"] = transformer_workloads.compile_attention_control(workload, config)
            cases["whole_graph"]["native_softmax"] = partial(control, *workload.inputs)
        else:
            probe_graph = None
            cases[workload.probe_name] = {"eager": partial(workload.probe_model, *workload.probe_inputs)}
            native_ops = {target.removesuffix(".default").rsplit(".", 1)[-1] for target in graph["native_targets"]}
            if workload.probe_name not in native_ops:
                probe, probe_graph = transformer_workloads.compile_and_validate(workload, config, probe=True)
                cases[workload.probe_name]["compiled"] = partial(probe, *workload.probe_inputs)
            result["local_operator"] = {"name": workload.probe_name, "input_shape": list(workload.probe_inputs[0].shape), "graph": probe_graph}
        result["timing"] = transformer_timing.benchmark_callables(cases, device, args.repeats) if args.bench else None
        return result


def write_result(result, output):
    serialized = json.dumps(result, indent=2)
    print(serialized)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(serialized + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int)
    parser.add_argument("--cols", type=int)
    parser.add_argument("--k", type=int)
    parser.add_argument("--workload", choices=("elementwise", "gemm_epilogue", "ffn", "attention"), default="elementwise")
    parser.add_argument(
        "--native-softmax-control", action="store_true",
        help="With attention, compare whole graphs with compiled and Torch-native softmax on the same inputs",
    )
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), help="Defaults to bfloat16 for ffn/attention, otherwise float32")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument(
        "--target",
        help="Compiler target (ascendc, pto or an Ascend JSON target). Overrides TILELANG_DEFAULT_TARGET.",
    )
    parser.add_argument(
        "--execution-backend",
        default="auto",
        choices=("auto", "tvm_ffi", "pto"),
        help="Execution adapter; auto resolves to tvm_ffi for AscendC and pto for PTO",
    )
    parser.add_argument("--default-tile", type=int)
    parser.add_argument("--candidate-tile", type=int)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--source-dir", type=Path)
    args = parser.parse_args()
    transformer = args.workload in ("ffn", "attention")
    if args.native_softmax_control and args.workload != "attention":
        parser.error("--native-softmax-control requires --workload attention")
    args.dtype = args.dtype or ("bfloat16" if transformer else "float32")
    schedule_options = (args.rows, args.cols, args.k, args.default_tile, args.candidate_tile, args.source_dir)
    if transformer and any(value is not None for value in schedule_options):
        parser.error("shape, tile, and source-dir options apply only to the elementwise and gemm_epilogue workloads")
    for field, default in (("rows", 1024), ("cols", 1024), ("k", 256), ("default_tile", 1024), ("candidate_tile", 2048)):
        if getattr(args, field) is None:
            setattr(args, field, default)
    if min(args.rows, args.cols, args.k, args.repeats) <= 0:
        parser.error("rows, cols, k, and repeats must be positive")
    if args.bench and args.repeats < 3:
        parser.error("benchmarking requires at least three complete rounds")
    if args.workload != "elementwise" and args.dtype == "float32":
        parser.error("GEMM workloads require float16 or bfloat16 inputs")
    device = torch.device(args.device)
    torch.npu.set_device(device)
    if transformer:
        write_result(benchmark_transformer(args, device), args.output)
        return
    torch.manual_seed(args.seed)
    dtype = getattr(torch, args.dtype)
    selected_model = model if args.workload == "elementwise" else gemm_epilogue
    inputs = [torch.randn(args.rows, args.cols, device=device, dtype=dtype), torch.randn(args.cols, device=device, dtype=dtype)]
    if args.workload == "gemm_epilogue":
        inputs = [
            torch.randn(args.rows, args.k, device=device, dtype=dtype),
            torch.randn(args.k, args.cols, device=device, dtype=dtype),
            torch.randn(args.cols, device=device, dtype=dtype),
        ]
    mod = fx_to_relax(torch.fx.symbolic_trace(selected_model), inputs)
    execution_options = {"execution_backend": args.execution_backend, "strict": True}
    if args.target is not None:
        execution_options["target"] = args.target
    default_config = GraphConfig(tile_size=args.default_tile, **execution_options)
    candidate_config = GraphConfig(tile_size=args.candidate_tile, **execution_options)
    variants = {
        "A_default_unfused": build_runner(mod, default_config),
        "B_candidate_tile_unfused": build_runner(mod, candidate_config),
        "C_candidate_tile_fused": build_runner(make_fusion_candidate(mod), candidate_config),
    }
    reports = []
    backend = make_backend(default_config)

    def recording_backend(gm, example_inputs):
        runner = backend(gm, example_inputs)
        reports.append(runner.graph_report)
        return runner

    compiled = torch.compile(selected_model, backend=recording_backend, fullgraph=True)
    with torch.no_grad():
        torch.testing.assert_close(compiled(*inputs), selected_model(*inputs))
        if not reports or not any(partition.compiled for report in reports for partition in report.partitions):
            raise RuntimeError("The Dynamo graph did not execute an Ascend kernel")
        for runner in variants.values():
            validate_runner(runner, selected_model, inputs)

    result = {
        "shape": [args.rows, args.cols],
        "workload": args.workload,
        "reduction_k": args.k if args.workload == "gemm_epilogue" else None,
        "dtype": args.dtype,
        "device": str(device),
        "target": default_config.target,
        "execution_backend": default_config.execution_backend,
        "seed": args.seed,
        "default_tile": args.default_tile,
        "candidate_tile": args.candidate_tile,
        "performance_attribution": {
            "fusion_isolated": args.workload == "elementwise",
            "reason": (
                "B and C use the same one-dimensional output tiles and core mapping"
                if args.workload == "elementwise"
                else "The fused GEMM epilogue uses Cube output tiles; B/C includes epilogue scheduling changes"
            ),
        },
        "torch_compile_correct": True,
        "dynamo_partitions": [asdict(partition) for report in reports for partition in report.partitions],
        "measurement": {
            "rounds": args.repeats,
            "warmup_ms": 10,
            "repeat_budget_ms": 30,
            "event_cache_flush_mb": 256,
            "wall_cache_flush": False,
            "allocations_and_dispatch_included": True,
        },
        "variants": {},
    }
    for name, runner in variants.items():
        kernels = {symbol: kernel_metadata(kernel) for symbol, kernel in runner.kernels.items()}
        result["variants"][name] = {
            "correct": True,
            "kernel_calls": runner.kernel_count,
            "kernels": kernels,
            "event_ms": [],
            "wall_ms": [],
        }
        if args.source_dir:
            directory = args.source_dir / name
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "graph.py").write_text(runner.mod.script())
            for symbol, kernel in runner.kernels.items():
                extension = ".ptodsl.py" if kernels[symbol]["target_backend"] == "pto" else ".asc"
                (directory / f"{symbol}{extension}").write_text(kernel.get_kernel_source())
    if args.bench:
        measured = {**variants, "Torch_NPU_eager": selected_model}
        result["variants"]["Torch_NPU_eager"] = {"correct": True, "event_ms": [], "wall_ms": []}
        with torch.no_grad():
            for repeat in range(args.repeats):
                order = list(measured.items())
                if repeat % 2:
                    order.reverse()
                for name, runner in order:
                    for method in ("event", "wall"):
                        latency = do_bench(
                            lambda runner=runner: runner(*inputs),
                            device=device,
                            backend=method,
                            warmup=10,
                            rep=30,
                            return_mode="median",
                            early_stop_baseline=None,
                        )
                        result["variants"][name][method + "_ms"].append(latency)
        summarize_measurements(result)
    write_result(result, args.output)


if __name__ == "__main__":
    main()
