"""Schedule persistence, invalidation and isolated kernel reuse."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from tilelang import tvm

from torch_tilelang import GraphConfig, fx_to_relax, runtime, schedule_cache
from torch_tilelang import autotune as at
from torch_tilelang.config import _ScheduleConfig
from torch_tilelang.fusion import FusionDecision, KernelComparison, SelectedRunner
from torch_tilelang.schedules.ascend import schedule_primfunc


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
    args = (torch.ones(3, 3),)
    plan = at.LoweredPlan(tvm.IRModule(), GraphConfig(), at.Schedule(3, 32, 128))
    key = at._key(plan, args)
    assert key == at._key(plan, (torch.zeros(3, 3),))
    assert key != at._key(plan, (args[0].t(),))
    assert key != at._key(replace(plan, config=GraphConfig(target="pto")), args)
    assert key != at._key(replace(plan, default=at.Schedule(3, 16, 128)), args)
    mod = fx_to_relax(torch.fx.symbolic_trace(lambda x: torch.relu(x)), args)
    assert key != at._key(replace(plan, mod=mod), args)
    with monkeypatch.context() as patch:
        patch.setattr(at, "device_vector_cores", lambda _: 48)
        assert key != at._key(plan, args)
    monkeypatch.setattr(at, "_CACHE_VERSION", -1)
    assert key != at._key(plan, args)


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
    assert pool.compile(same, replace(config, target="pto")) is not kernel
    assert (pool.hits, pool.misses) == (1, 3)


def test_device_bound_kernel_pool_specializes_only_adaptive_schedules(monkeypatch):
    gm = torch.fx.symbolic_trace(lambda x: torch.relu(x))
    mod = fx_to_relax(gm, [torch.empty(96, 1024)])
    func = next(f for f in mod.functions.values() if isinstance(f, tvm.tirx.PrimFunc))
    device = SimpleNamespace(type="npu")
    props = SimpleNamespace(vector_core_num=48)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_device_properties=lambda _: props), raising=False)
    monkeypatch.setattr(runtime, "_compile_kernel", schedule_primfunc)
    config = GraphConfig()
    pool = runtime.KernelPool(device)
    scheduled = pool.compile(func, config)
    assert scheduled.body.node.thread_tag == "blockIdx.x" and int(scheduled.body.value) == 48
    assert pool.compile(func, config) is scheduled
    fixed = _ScheduleConfig(num_cores=16)
    assert int(pool.compile(func, fixed).body.value) == 16
    assert int(runtime.KernelPool().compile(func, config).body.value) == 32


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
    monkeypatch.setattr(at, "_cache", OrderedDict())
    monkeypatch.setattr(at, "validate_runner", lambda *a, **kw: None)
    calls = []
    plan = at.LoweredPlan(tvm.IRModule(), GraphConfig(), at.Schedule(4, 16, 128))
    args = (torch.ones(2),)
    key = at._key(plan, args)
    runner = SimpleNamespace(kernel_count=1)

    def measure(runners, *args, **kwargs):
        calls.append(len(runners))
        time = 12 if len(calls) == 3 else 6
        return [(10,)*3] + [(time,)*3 for _ in runners[1:]]

    monkeypatch.setattr(at, "measure_kernel_plans", measure)

    def run():
        at._cache.clear()
        comparison = KernelComparison(SelectedRunner("base", FusionDecision(False, "baseline")))
        result, _ = at.tune(plan, comparison, args, None, lambda _: (runner, ()))
        return result.fusion_decision.reason

    assert "search" in run()
    assert "disk cache hit" in run()
    assert "search" in run()
    schedule_cache.store(path, key, (4, 16, 99999, 1))
    assert "search" in run()
    assert schedule_cache.lookup(path, key) == (4, 16, 128, 0)
    schedule_cache.store(path, key, (4, 16, 128, 0, 99))
    assert "search" in run()
    assert calls == [6, 2, 2, 6, 6, 6]


def test_discard_preserves_a_different_vector_width(tmp_path):
    path = tmp_path / "schedule.db"
    schedule_cache.store(path, "new", (4, 32, 128, 4))
    schedule_cache.discard(path, "new", (4, 32, 128, 1))
    assert schedule_cache.lookup(path, "new") == (4, 32, 128, 4)


def test_batch_overlaps_unique_kernels_and_reuses_inflight_requests(monkeypatch):
    from threading import Barrier
    from torch_tilelang.schedules.ascend import schedule

    gm = torch.fx.symbolic_trace(lambda x: torch.relu(x))
    mod = fx_to_relax(gm, [torch.empty(96, 1024)])
    func = next(f for f in mod.functions.values() if isinstance(f, tvm.tirx.PrimFunc))
    barrier = Barrier(2, timeout=10)

    def compile_kernel(scheduled, config):
        barrier.wait()
        return object()

    monkeypatch.setattr(runtime.os, "sched_getaffinity", lambda _: {0, 1}, raising=False)
    monkeypatch.setattr(runtime, "_compile_scheduled", compile_kernel)
    monkeypatch.setattr(schedule, "schedule_primfunc", lambda f, *a, **kw: f.without_attr("test_hint"))
    monkeypatch.setattr(tvm.ir, "structural_hash", lambda _: 0)
    config = GraphConfig()
    pool = runtime.KernelPool()
    with pool.batch():
        first = pool.submit(func, config)
        same = pool.submit(func, config)
        equivalent = pool.submit(func.with_attr("test_hint", 1), config)
        other = pool.submit(func.with_attr("global_symbol", "other"), config)
        assert first() is same() is equivalent()
        assert other() is not first()
    assert (pool.hits, pool.misses, pool.submissions) == (1, 3, 2)


def test_batch_failure_does_not_poison_retry(monkeypatch):
    gm = torch.fx.symbolic_trace(lambda x: torch.relu(x))
    mod = fx_to_relax(gm, [torch.empty(96, 1024)])
    func = next(f for f in mod.functions.values() if isinstance(f, tvm.tirx.PrimFunc))
    pool = runtime.KernelPool()

    def fail(*args):
        raise ValueError("compile failed")

    monkeypatch.setattr(runtime, "_compile_scheduled", fail)
    with pool.batch(), pytest.raises(ValueError, match="compile failed"):
        pool.compile(func, GraphConfig())
    monkeypatch.setattr(runtime, "_compile_scheduled", lambda *_: "ok")
    with pool.batch():
        assert pool.compile(func, GraphConfig()) == "ok"


def test_candidate_batch_delays_assembly_and_isolates_failures():
    pool = runtime.KernelPool()
    events = []

    def build(choice):
        events.append(("build", choice))
        if choice == 1:
            raise ValueError("unsupported schedule")

        def finish():
            events.append(("finish", choice))
            if choice == 2:
                raise RuntimeError("device compilation failed")

        pool.assemble(finish)
        return choice, ("group",)

    results = pool.prepare_candidates(range(4), build)
    assert events == [("build", i) for i in range(4)] + [("finish", i) for i in (0, 2, 3)]
    assert results[0].result() == (0, ("group",))
    with pytest.raises(ValueError, match="unsupported schedule"):
        results[1].result()
    with pytest.raises(RuntimeError, match="device compilation failed"):
        results[2].result()
    assert results[3].result() == (3, ("group",))
