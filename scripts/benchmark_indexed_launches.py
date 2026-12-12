"""Isolate horizontal scheduling from operator lowering and host-side checks.

All outputs and status buffers are allocated before timing. Inputs are fixed
and validated on the device before collecting paired kernel measurements.
"""

import argparse
import json
from statistics import median

import torch
import torch.nn.functional as F

from torch_tilelang import GraphConfig
from torch_tilelang.checked import input_buffers
from torch_tilelang.compat.profiler import measure
from torch_tilelang.compat.tilelang import compile_kernel
from torch_tilelang.schedules.ascend.indexed import schedule_indexed_sums


def build(groups):
    args = [t for group in groups for t in group]
    slots = [(i, i + 1, i + 2) for i in range(0, len(args), 3)]
    config = GraphConfig()
    kernel = compile_kernel(schedule_indexed_sums(input_buffers(args), slots, config), config)
    outputs = [w.new_empty((offsets.numel(), w.size(1))) for w, _, offsets in groups]
    errors = outputs[0].new_empty(sum(t.size(0) for t in outputs), dtype=torch.int32)
    args.extend([*outputs, errors])

    def run():
        kernel(*args)

    run()
    if errors.cpu().any().item():
        raise ValueError("Invalid generated input")
    for (w, ids, offsets), out in zip(groups, outputs):
        torch.testing.assert_close(out, F.embedding_bag(ids, w, offsets, mode="sum"), rtol=1e-2, atol=1e-2)
    return run


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, nargs="+", required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--device", default="npu:0")
    args = parser.parse_args()
    if len(args.rows) < 2 or min(*args.rows, args.width, args.batch, args.length) < 1:
        parser.error("use at least two tables and positive dimensions")
    device = torch.device(args.device)
    torch.npu.set_device(device)
    torch.manual_seed(0)
    data = [
        (torch.randn(n, args.width, dtype=torch.float16, device=device),
         torch.randint(n, (args.batch * args.length,), device=device),
         torch.arange(args.batch, device=device) * args.length)
        for n in args.rows
    ]
    individual = [build([group]) for group in data]

    def separate():
        for run in individual:
            run()

    runs = {"separate": separate, "joint": build(data)}
    samples = {name: [] for name in runs}
    for r in range(3):
        for name in (runs if r % 2 == 0 else reversed(runs)):
            samples[name].append(1000 * measure(runs[name], (), device, "msprof"))
    print(json.dumps({"measurements_us": samples, "speedup": median(samples["separate"]) / median(samples["joint"])}))


if __name__ == "__main__":
    main()
