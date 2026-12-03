"""Static Transformer subgraphs and correctness checks for the ordered NPU benchmark."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

import torch
import torch.nn.functional as F

from torch_tilelang import GraphConfig, make_backend
from torch_tilelang.compat.tilelang import resolve_graph_context


def _ffn(x, w1, b1, w2, b2):
    return F.gelu(x @ w1 + b1, approximate="none") @ w2 + b2 + x


def _softmax(scores):
    return torch.softmax(scores, dim=-1)


def _native_softmax(scores):
    # This ATen overload provides a Torch boundary in the ordered graph.
    return torch.ops.aten._softmax.default(scores, -1, False)


def _attention(q, kt, v, softmax=_softmax):
    return torch.bmm(softmax(torch.bmm(q, kt) * 0.125), v)


def _attention_control(q, kt, v):
    return _attention(q, kt, v, _native_softmax)


@dataclass(frozen=True)
class Workload:
    name: str
    model: Callable
    inputs: tuple[torch.Tensor, ...]
    second_inputs: tuple[torch.Tensor, ...]
    probe_name: str
    probe_model: Callable
    probe_inputs: tuple[torch.Tensor]
    second_probe_inputs: tuple[torch.Tensor]


def make_workload(name: str, *, device, dtype, seed: int) -> Workload:
    """Build two reproducible batches with a shared set of FFN parameters."""
    if dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("Transformer benchmarks require bfloat16 or float16 inputs")
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def sample(shape, scale=1.0):
        values = torch.randn(shape, generator=generator, device="cpu", dtype=torch.float32)
        return (values * scale).to(device=device, dtype=dtype)

    if name == "ffn":
        x, next_x = sample((128, 256)), sample((128, 256))
        w1, b1 = sample((256, 1024), 256**-0.5), sample((1024,), 0.125)
        w2, b2 = sample((1024, 256), 1024**-0.5), sample((256,), 0.125)
        weights = (w1, b1, w2, b2)
        return Workload(name, _ffn, (x, *weights), (next_x, *weights), "gelu", F.gelu, (x @ w1 + b1,), (next_x @ w1 + b1,))
    if name == "attention":
        # K is supplied in dense transposed layout, as consumed by bmm.
        def batch():
            return sample((4, 128, 64)), sample((4, 64, 128)), sample((4, 128, 64))

        inputs, second_inputs = batch(), batch()
        scores = torch.bmm(inputs[0], inputs[1]) * 0.125
        second_scores = torch.bmm(second_inputs[0], second_inputs[1]) * 0.125
        return Workload(name, _attention, inputs, second_inputs, "softmax", _softmax, (scores,), (second_scores,))
    raise ValueError(f"Unknown Transformer workload {name!r}")


def _snapshot_reports(name, reports, expected_backend):
    if len(reports) != 1 or reports[0].fallback_reason or not reports[0].partitions:
        raise RuntimeError(f"{name} requires one compiled Dynamo graph, got {reports!r}")
    report = reports[0]
    partitions = report.partitions
    for part in partitions:
        if not part.compiled or part.kernel_count <= 0 or part.compiled_calls != 2 or part.fallback_calls:
            raise RuntimeError(f"{name} partition did not execute compiled kernels on both inputs: {part!r}")
        if (part.target_backend, part.execution_backend) != expected_backend:
            raise RuntimeError(f"{name} partition ran on an unexpected backend: {part!r}")

    partition_ops = [[target.removesuffix(".default").rsplit(".", 1)[-1] for target in part.targets] for part in partitions]
    targets = Counter(op for ops in partition_ops for op in ops)
    native = Counter(node.target for node in report.native_nodes)
    if name == "ffn_native_gelu":
        projected = [["mm" if op == "matmul" else op for op in ops] for ops in partition_ops]
        if projected != [["mm", "add"], ["mm", "add", "add"]] or native not in ({"torch._C._nn.gelu": 1}, {"aten.gelu.default": 1}):
            raise RuntimeError(f"{name} needs one native GELU between its two compiled projections: {report!r}")
    elif name == "ffn":
        if len(partitions) != 1 or native or targets["matmul"] + targets["mm"] != 2 or targets["gelu"] != 1:
            raise RuntimeError(f"{name} needs both matrix multiplies and GELU compiled in one partition: {report!r}")
    elif name == "gelu":
        if len(partitions) != 1 or native or targets != {"gelu": 1} or partitions[0].kernel_count != 1:
            raise RuntimeError(f"{name} probe needs one compiled GELU kernel: {report!r}")
    elif name == "attention_control":
        if native != {"aten._softmax.default": 1} or partition_ops != [["bmm", "mul"], ["bmm"]]:
            raise RuntimeError(f"{name} needs one native Softmax between two compiled batched matrix multiplies: {report!r}")
    elif name == "attention":
        if native or partition_ops != [["bmm", "mul", "softmax", "bmm"]]:
            raise RuntimeError(f"{name} needs both batched matrix multiplies, scaling and Softmax in one compiled partition: {report!r}")
    elif native or partition_ops != [["softmax"]]:
        raise RuntimeError(f"{name} probe needs one compiled Softmax partition: {report!r}")

    # Take a value copy before warmups and timing change the live call counters.
    return {
        "graphs": [asdict(report)],
        "partition_count": len(partitions),
        "kernel_count": sum(p.kernel_count for p in partitions),
        "compiled_calls": sum(p.compiled_calls for p in partitions),
        "fallback_calls": sum(p.fallback_calls for p in partitions),
        "native_node_count": len(report.native_nodes),
        "native_targets": dict(native),
    }


def compile_and_validate(workload: Workload, config: GraphConfig, *, probe: bool = False, native_gelu: bool = False):
    """Validate both inputs and snapshot their coverage before entering timed calls."""
    name = workload.probe_name if probe else workload.name
    if name == "ffn" and (native_gelu or workload.inputs[0].dtype == torch.float16):
        name = "ffn_native_gelu"
    model = workload.probe_model if probe else workload.model
    batches = (workload.probe_inputs, workload.second_probe_inputs) if probe else (workload.inputs, workload.second_inputs)
    return _compile_checked(name, model, model, batches, config)


@torch.no_grad()
def compile_attention_control(workload: Workload, config: GraphConfig):
    """Keep the attention GEMMs compiled while measuring a Torch Softmax boundary."""
    if workload.name != "attention":
        raise ValueError("The native Softmax control requires the attention workload")
    for (scores,) in (workload.probe_inputs, workload.second_probe_inputs):
        torch.testing.assert_close(_native_softmax(scores), _softmax(scores), rtol=0, atol=0)
    return _compile_checked("attention_control", _attention_control, workload.model, (workload.inputs, workload.second_inputs), config)


@torch.no_grad()
def _compile_checked(name, model, reference, batches, config):
    config = replace(config, strict=True, partition_policy="ordered", fusion="off")
    context = resolve_graph_context(config)
    backend = make_backend(config)
    reports = []

    def record(graph_module, example_inputs):
        runner = backend(graph_module, example_inputs)
        reports.append(runner.graph_report)
        return runner

    compiled = torch.compile(model, backend=record, fullgraph=True, dynamic=False)
    for inputs in batches:
        expected = reference(*inputs)
        actual = compiled(*inputs)
        rtol = 0.02 if expected.dtype == torch.bfloat16 else 0.01
        # Softmax probabilities average 1/128 in this workload.
        atol = {"softmax": 1e-6, "gelu": 0}.get(name, rtol)
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    return compiled, _snapshot_reports(name, reports, (context.module.name, context.execution_backend.name))
