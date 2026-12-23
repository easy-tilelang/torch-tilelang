"""Host wall times for graph compilation, independent of device selection metrics."""

from contextlib import contextmanager
from logging import getLogger
from time import perf_counter

logger = getLogger("torch_tilelang.compile")


@contextmanager
def phase(name, pool=None):
    start = perf_counter()
    if pool is not None:
        hits, misses, submissions = pool.hits, pool.misses, pool.submissions
    try:
        yield
    finally:
        counts = "" if pool is None else f" hits={pool.hits - hits} misses={pool.misses - misses}"
        if pool is not None:
            counts += f" submissions={pool.submissions - submissions}"
        logger.info("%s wall_ms=%.3f%s", name, (perf_counter() - start) * 1000, counts)
