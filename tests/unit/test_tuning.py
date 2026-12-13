"""Target-owned schedule spaces and generic performance selection."""

from dataclasses import replace

import pytest
import torch

from torch_tilelang import GraphConfig, fusion
from torch_tilelang.schedules.ascend import space
from torch_tilelang.tuning import Tunable, select_schedule


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_schedule_budget(value):
    with pytest.raises(ValueError, match="schedule_trials"):
        GraphConfig(schedule_trials=value)


def test_grid_tracks_geometry_and_target(monkeypatch):
    config = GraphConfig(execution_backend="tvm_ffi")
    monkeypatch.setattr(space, "_capacity", lambda *args: 10)
    inputs = (torch.empty(2048, 32), torch.empty(64, 32))
    variants = list(space.gemm_schedules(inputs, config))
    # 32 tiles on 10 cores need 4 waves, 8 cores suffice for the same wave count.
    assert variants[0][1].num_cores == 8
    assert variants[0][1].vector_select
    assert len({option for _, option in variants}) == len(variants)
    assert any(c.tile_m < 64 for _, c in variants)
    assert all(not c.vector_select for _, c in space.gemm_schedules(inputs, replace(config, execution_backend="pto")))
    assert all(not c.vector_select for _, c in space.gemm_schedules(inputs, replace(config, vector_width=1)))
    assert space._balanced_grid(3, 20) == 3


def test_sampled_grid_and_unroll_limit(monkeypatch):
    monkeypatch.setattr(space, "_capacity", lambda *args: 13)
    config = GraphConfig()
    ids = torch.zeros(7, dtype=torch.long)
    for k in (11, 128):
        x = torch.empty(1024, 6, k)
        variants = list(space.sampled_schedules((x, x, ids, ids), config))
        assert variants[0][1].num_cores == 13
        assert any(c.unroll_reduction for _, c in variants) == (k == 11)
        assert len(set(c for _, c in variants)) == len(variants)


def test_compete_only_valid_schedules_and_bound_work():
    builds = []
    gm = torch.fx.symbolic_trace(lambda x: x + x)
    config = GraphConfig(partition_policy="regional", fusion="profile", schedule_trials=6)

    def alternatives(inputs, config):
        for n in range(1, 6):
            yield str(n), replace(config, num_cores=n)
        pytest.fail("searched beyond budget")

    def build(gm, args, options):
        n = options.num_cores
        builds.append(n)
        if n == 1:
            raise ValueError("unavailable")

        def run(x):
            return x if n == 2 else gm(x)

        run.latency = {2: 0.01, 3: 0.2, 4: 0.5, 5: 0.5, 32: 0.8}[n]
        return run

    def bench(runner, args, device, method):
        latency = getattr(runner, "latency", 1.)
        return 2. if latency == 0.2 and method == "wall" else latency

    def compare(*args):
        return fusion.select_fusion(*args, benchmark=bench)

    builder = Tunable(build, alternatives)
    x = torch.ones(4)
    runner, winner, trials = select_schedule(builder, gm, (x,), config, compare)
    assert builds == [32, 1, 2, 3, 4, 5]
    assert winner.schedule == "4" and runner.latency == 0.5
    assert [t.decision.accepted for t in trials] == [True, False, False, False, True, True]
    assert "unavailable" in trials[1].decision.reason
    assert "regression" in trials[3].decision.reason
    builds.clear()
    select_schedule(builder, gm, (x,), replace(config, schedule_trials=1), compare)
    assert builds == [32]
    with pytest.raises(ValueError, match="unavailable"):
        select_schedule(builder, gm, (x,), replace(config, strict=True), compare)


def test_fastest_valid_schedule_is_cached(monkeypatch):
    from torch_tilelang import backend, selection
    from torch_tilelang.ordered import Proposal

    builds = []
    gm = torch.fx.symbolic_trace(lambda x: torch.relu(x + x))

    def alternatives(inputs, config):
        yield "faster", replace(config, threads=256)

    def build(gm, inputs, config):
        builds.append(config.threads)

        def run(x):
            return gm(x)

        run.kernel_count = 1
        run.threads = config.threads
        return run

    def compare(*args):
        def bench(runner, *unused):
            return 64 / getattr(runner, "threads", 64)
        return fusion.select_fusion(*args, benchmark=bench)

    monkeypatch.setattr(selection, "select_fusion", compare)
    config = GraphConfig(partition_policy="regional", fusion="profile", schedule_trials=2)
    report = backend.PartitionReport("p", node_names=("a", "b"))
    part = backend._CompiledPartition(gm, config, report, proposals=(Proposal(0, 2, Tunable(build, alternatives)),))
    for size in (3, 3, 5):
        x = torch.randn(size)
        torch.testing.assert_close(part(x), gm(x))
        group, = report.groups
        assert group.selected and group.schedule == "faster"
        assert len(group.trials) == 2 and part._runner.threads == 256
    assert builds == [128, 256, 128, 256]


def test_vector_schedules_follow_capacity(monkeypatch):
    monkeypatch.setattr(space, "_capacity", lambda *args: 40)
    config = GraphConfig(num_cores=24)
    variants = list(space.vector_schedules((torch.ones(2),), config))
    assert variants[0][1].num_cores == 40
    assert len(set(c for _, c in variants)) == len(variants)
    assert config.num_cores == 24
