"""The only assumptions about installed code generators and kernel naming."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256

import tilelang
from tilelang.backend import create_backend_context

from ..config import ASCENDC_TARGET
from ..errors import UnsupportedGraphError


@dataclass(frozen=True)
class KernelReport:
    name: str
    kernel_id: str
    buffer_shapes: tuple[tuple[int, ...], ...]
    buffer_dtypes: tuple[str, ...]


@lru_cache(maxsize=16)
def _context(target):
    try:
        ctx = create_backend_context(ASCENDC_TARGET if target == "ascendc" else target)
    except (ValueError, RuntimeError, AssertionError) as exc:
        raise UnsupportedGraphError(f"Cannot resolve TileLang target {target!r}") from exc
    if ctx.target.kind.name != "ascend" or ctx.module.name not in ("ascend", "pto"):
        raise UnsupportedGraphError(f"Expected an Ascend graph target, got {target!r}")
    return ctx


def resolve_graph_context(config):
    return _context(config.target)


def describe_kernel(kernel):
    func = kernel.prim_func
    buffers = [func.buffer_map[p] for p in func.params]
    symbol = str(func.attrs["global_symbol"])
    return KernelReport(
        symbol + "_kernel",
        symbol.rsplit("_", 1)[-1],
        tuple(tuple(map(int, buf.shape)) for buf in buffers),
        tuple(str(buf.dtype) for buf in buffers),
    )


def named_primfunc(func, config):
    ctx = resolve_graph_context(config)
    symbol = str(func.attrs.get("global_symbol", "main"))
    body = func.with_attr("global_symbol", "main").script()
    identity = f"{ctx.target}\n{ctx.execution_backend.name}\n{body}"
    digest = sha256(identity.encode()).hexdigest()[:8]
    return func.with_attr("global_symbol", f"{symbol}_{digest}")


def compile_kernel(func, config):
    ctx = resolve_graph_context(config)
    return tilelang.compile(named_primfunc(func, config), target=ctx.target, out_idx=[])
