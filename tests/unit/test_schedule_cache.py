"""Schedule persistence, invalidation and isolated kernel reuse."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from tilelang import tvm

from torch_tilelang import GraphConfig, fx_to_relax, runtime, schedule_cache
from torch_tilelang import autotune as at


def test_store_updates_atomically_and_bounds_entries(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    monkeypatch.setattr(schedule_cache, "_LIMIT", 3)
    schedule_cache.store(path, "a", (2, 4, 8))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda i: schedule_cache.store(path, "a", (i, i, i)), range(10)))
    assert len(set(schedule_cache.lookup(path, "a"))) == 1
    for key in "bcd":
        schedule_cache.store(path, key, (3, 4, 8))
    assert schedule_cache.lookup(path, "a") is None
    schedule_cache.discard(path, "b", (2, 4, 8))
    assert schedule_cache.lookup(path, "b") == (3, 4, 8)
    schedule_cache.discard(path, "b", (3, 4, 8))
    assert schedule_cache.lookup(path, "b") is None


def test_cache_errors_and_opt_out(tmp_path, monkeypatch):
    path = tmp_path / "cache"
    path.write_bytes(b"not a database")
    for location in (path, path / "not-a-directory"):
        assert schedule_cache.lookup(location, "a") is None
        schedule_cache.store(location, "a", (1, 2, 3))
        schedule_cache.discard(location, "a", (1, 2, 3))
    monkeypatch.setenv("TORCH_TILELANG_AUTOTUNE_CACHE", "")
    assert schedule_cache.cache_path() is None


def test_key_separates_ir_layout_target_and_cache_version(monkeypatch):
    graph = SimpleNamespace(mod=SimpleNamespace(script=lambda: "graph"))
    args = (torch.ones(3, 3),)
    config = GraphConfig()
    default = at.Schedule(3, 32, 128)
    key = at._key(graph, args, config, default)
    assert key == at._key(graph, (torch.zeros(3, 3),), config, default)
    assert key != at._key(graph, (args[0].t(),), config, default)
    assert key != at._key(graph, args, replace(config, target="pto"), default)
    monkeypatch.setattr(at, "_CACHE_VERSION", -1)
    assert key != at._key(graph, args, config, default)
    graph.mod.script = lambda: "a different graph"
    monkeypatch.undo()
    assert key != at._key(graph, args, config, default)


def test_kernel_pool_checks_equivalence_even_on_hash_collision(monkeypatch):
    gm = torch.fx.symbolic_trace(lambda x: torch.relu(x))
    def lower():
        mod = fx_to_relax(gm, [torch.randn(4)])
        return next(f for f in mod.functions.values() if isinstance(f, tvm.tirx.PrimFunc))

    first, same = lower(), lower()
    pool = runtime.KernelPool()
    config = GraphConfig()
    monkeypatch.setattr(runtime, "_compile_kernel", lambda *_: object())
    monkeypatch.setattr(tvm.ir, "structural_hash", lambda _: 0)
    kernel = pool.compile(first, config)
    assert pool.compile(same, config) is kernel
    assert pool.compile(same.with_attr("tl.horizontal_threads", 64), config) is not kernel
    assert pool.compile(same, replace(config, threads=64)) is not kernel
    assert (pool.hits, pool.misses) == (1, 3)


def test_compile_failure_is_retryable(monkeypatch):
    pool = runtime.KernelPool()
    monkeypatch.setattr(tvm.ir, "structural_hash", lambda _: 0)
    def fail(*_):
        raise ValueError("failed")
    monkeypatch.setattr(runtime, "_compile_kernel", fail)
    with pytest.raises(ValueError, match="failed"):
        pool.compile(None, None)
    monkeypatch.setattr(runtime, "_compile_kernel", lambda *_: "ok")
    assert pool.compile(None, None) == "ok"


def test_disk_hit_revalidates_and_replaces_stale_or_invalid_choice(tmp_path, monkeypatch):
    path = tmp_path / "cache.sqlite"
    monkeypatch.setenv("TORCH_TILELANG_AUTOTUNE_CACHE", str(path))
    monkeypatch.setattr(at, "_key", lambda *_: "test-graph")
    monkeypatch.setattr(at, "validate_runner", lambda *a, **kw: None)
    calls = []
    default = at.Schedule(4, 16, 128)
    args = (SimpleNamespace(device=SimpleNamespace(type="npu")),)
    runner = SimpleNamespace(kernel_count=1, has_transpose_views=False)

    def measure(runners, *args):
        calls.append(len(runners))
        time = 12 if len(calls) == 3 else 6
        return [(10,)*3] + [(time,)*3 for _ in runners[1:]]

    monkeypatch.setattr(at, "measure_kernel_plans", measure)

    def run():
        at._cache.clear()
        result, _ = at.tune(runner, runner, (), args, GraphConfig(), None, default, lambda _: (runner, ()))
        return result.fusion_decision.reason

    assert "search" in run()
    assert "disk cache hit" in run()
    assert "search" in run()
    schedule_cache.store(path, "test-graph", (4, 16, 99999, 1))
    assert "search" in run()
    assert schedule_cache.lookup(path, "test-graph") == (4, 16, 128, 0)
    schedule_cache.store(path, "test-graph", (4, 16, 128, 0, 99))
    assert "search" in run()
    assert calls == [6, 2, 2, 6, 6, 6]


def test_vector_choice_coexists_with_old_schedule_schema(tmp_path):
    import sqlite3

    path = tmp_path / "existing.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE schedules (key TEXT PRIMARY KEY, width, cores, threads, updated)")
        db.execute("INSERT INTO schedules VALUES ('old', 4, 32, 128, 0)")
    assert schedule_cache.lookup(path, "old") is None
    schedule_cache.store(path, "new", (4, 32, 128, 4))
    schedule_cache.discard(path, "new", (4, 32, 128, 1))
    assert schedule_cache.lookup(path, "new") == (4, 32, 128, 4)
