"""Ascend launch alternatives derived from physical cores and static work sizes."""

from dataclasses import dataclass, fields, replace

import torch

from ...config import GraphConfig


@dataclass(frozen=True)
class AscendSchedule(GraphConfig):
    """Internal lowering options carried through target resolution by dataclasses.replace."""

    tile_m: int = 0
    vector_select: bool = False
    unroll_reduction: bool = False

    @classmethod
    def from_config(cls, config):
        return cls(**{field.name: getattr(config, field.name) for field in fields(GraphConfig)})


def tile_extent(size):
    return next((tile for tile in (64, 32) if size % tile == 0), 16)


def _ceildiv(size, divisor):
    return (size + divisor - 1) // divisor


def _capacity(device, field, fallback):
    # Older torch_npu builds do not expose separate Cube/Vector counts.
    if device.type != "npu":
        return fallback
    query = getattr(torch.npu, "get_device_properties", None)
    value = getattr(query(device), field, None) if query else None
    return value if type(value) is int and value > 0 else fallback


def _balanced_grid(work, capacity):
    # Smallest grid that keeps the minimum number of serial iterations.
    return _ceildiv(work, _ceildiv(work, capacity))


def gemm_schedules(inputs, config):
    if len(inputs) < 2 or any(not isinstance(t, torch.Tensor) or t.ndim != 2 or not all(t.shape) for t in inputs[:2]):
        return
    x, weight = inputs[:2]
    m, n = x.shape[0], weight.shape[0]
    tm, tn = tile_extent(m), tile_extent(n)
    capacity = _capacity(x.device, "cube_core_num", config.num_cores)
    options = AscendSchedule.from_config(config)
    vector = config.execution_backend == "tvm_ffi" and config.vector_width != 1
    seen = {(min(config.num_cores, _ceildiv(m, tm) * _ceildiv(n, tn)), config.threads, tm, False)}
    for height, lanes, auto in (
        (tm, 256, vector), (tm, 512, False), (tm, 256, False),
        (tm // 2, 256, vector), (tm, config.threads, False),
    ):
        if height < 16 or lanes > height * tn:
            continue
        grid = _balanced_grid(_ceildiv(m, height) * _ceildiv(n, tn), capacity)
        key = grid, lanes, height, auto
        if key in seen:
            continue
        seen.add(key)
        label = f"grid={grid} threads={lanes} tile_m={height} select={'auto' if auto else 'scalar'}"
        yield label, replace(options, num_cores=grid, threads=lanes, tile_m=height, vector_select=auto)


def sampled_schedules(inputs, config):
    if len(inputs) != 4 or not all(isinstance(t, torch.Tensor) and t.numel() for t in inputs):
        return
    a, _, rows, _ = inputs
    if a.ndim != 3 or rows.ndim != 1:
        return
    blocks = _ceildiv(a.shape[0] * rows.numel(), config.threads)
    capacity = _capacity(a.device, "vector_core_num", config.num_cores)
    grid = min(blocks, capacity)
    options = AscendSchedule.from_config(config)
    # Bound generated code size for short, static dot products.
    short = a.shape[-1] <= 32
    seen = {(min(blocks, config.num_cores), False)}
    for count, unroll in ((grid, short), (_balanced_grid(blocks, capacity), short),
                          (min(blocks, config.num_cores), short), (grid, False)):
        if (count, unroll) in seen:
            continue
        seen.add((count, unroll))
        yield f"grid={count} unroll={unroll}", replace(options, num_cores=count, unroll_reduction=unroll)


def vector_schedules(inputs, config):
    """SIMT-only domains cap the grid at their actual block count during lowering."""
    if not inputs or not isinstance(inputs[0], torch.Tensor):
        return
    capacity = _capacity(inputs[0].device, "vector_core_num", config.num_cores)
    seen = {(config.num_cores, config.threads)}
    for threads in (config.threads, 256, 64):
        if (capacity, threads) in seen:
            continue
        seen.add((capacity, threads))
        yield f"max_grid={capacity} threads={threads}", replace(config, num_cores=capacity, threads=threads)
