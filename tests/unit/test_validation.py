"""Validation must catch observable differences even when all values agree."""

from types import SimpleNamespace

import pytest
import torch

from tests.unit.test_runtime import _cpu_backend, _trace_ordered
from torch_tilelang import GraphConfig, autotune
from torch_tilelang.fusion import GraphValidationError, select_fusion, validate_runner
from torch_tilelang.runtime import TorchGraphRunner


def _share_outputs(x):
    y = x.clone()
    return y, (y,)


@pytest.mark.parametrize("reference,wrong,reason", [
    pytest.param(torch.clone, lambda x: x, "aliasing", id="unexpected-input-alias"),
    pytest.param(lambda x: x, torch.clone, "aliasing", id="lost-input-alias"),
    pytest.param(lambda x: (x.clone(), (x.clone(),)), _share_outputs, "aliasing", id="unexpected-output-alias"),
    pytest.param(_share_outputs, lambda x: (x.clone(), (x.clone(),)), "aliasing", id="lost-output-alias"),
    pytest.param(torch.clone, lambda x: x.t().contiguous().t(), "strides", id="stride"),
    pytest.param(torch.clone, lambda x: torch.cat((x, x))[len(x):], "storage offset", id="offset"),
])
def test_plain_candidates_must_preserve_storage_before_timing(reference, wrong, reason):
    args = (torch.arange(12.0).reshape(3, 4),)
    torch.testing.assert_close(wrong(*args), reference(*args))
    with pytest.raises(GraphValidationError, match=reason):
        validate_runner(wrong, reference, args)
    result = select_fusion(reference, wrong, args, GraphConfig(),
                           benchmark=lambda *_: pytest.fail("Invalid candidate reached measurement"))
    assert result.runner is reference and reason in result.fusion_decision.reason


def test_correct_overlapping_views_are_checked_before_snapshot():
    def model(x, y):
        return x[1:], (y.t(), y[1:])

    base = torch.arange(28.0).reshape(7, 4)
    args = (base[1:5], base[2:6])
    validate_runner(model, model, args)
    # The same output layout but attached to a different graph input.
    other = base.clone()
    with pytest.raises(GraphValidationError, match="aliasing"):
        validate_runner(lambda x, y: y, lambda x, y: x, (base[1:5], other[1:5]))


@pytest.mark.parametrize("flag", [False, True])
def test_legacy_option_cannot_disable_storage_validation(flag):
    with pytest.raises(GraphValidationError, match="aliasing"):
        validate_runner(lambda x: x, torch.clone, [torch.ones(2)], check_aliases=flag)


@pytest.mark.parametrize("strict", [False, True])
def test_bad_baseline_never_exposes_input_or_repeats_native_write(monkeypatch, strict):
    def model(x):
        x.add_(1)
        return torch.relu(x)

    x = torch.zeros(4)
    expected_input = x.clone()
    gm = _trace_ordered(model, x)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy="ordered", strict=strict))(gm, (x,))
    calls = []

    def wrong(self, arg):
        calls.append(arg)
        return arg

    monkeypatch.setattr(TorchGraphRunner, "__call__", wrong)
    part, = run.graph_report.partitions
    if strict:
        with pytest.raises(GraphValidationError, match="aliasing"):
            run(x)
        assert torch.equal(x, torch.ones_like(x)) and part.fallback_calls == part.compiled_calls == 0
        return
    for value in (0.0, -3.0):
        x.fill_(value)
        expected_input.fill_(value)
        expected = gm(expected_input)
        actual = run(x)
        torch.testing.assert_close(actual, expected, check_stride=True)
        actual.add_(10)
        torch.testing.assert_close(x, expected_input)
    assert len(calls) == 1
    assert part.compiled_calls == 0 and part.fallback_calls == 2 and "aliasing" in part.fallback_reason


def test_cache_hit_revalidates_aliasing_before_measurement(monkeypatch):
    default = autotune.Schedule(4, 32, 128)
    args = (torch.ones(4),)
    config = GraphConfig()
    plan = autotune.LoweredPlan(SimpleNamespace(script=lambda: "validation"), config)
    monkeypatch.setattr(autotune, "_cache", autotune.OrderedDict())
    cached = autotune.Schedule(2, 32, 128)
    key = (None, autotune._key(plan, args, config, default))
    autotune._remember(key, cached)
    tried = []

    def compile_variant(choice):
        tried.append(choice)
        if choice == cached:
            return lambda x: x, ("alias",)
        return None, ()

    def baseline(x):
        return x.clone()

    baseline.has_transpose_views = False
    monkeypatch.setattr(autotune, "measure_kernel_plans", lambda *_: pytest.fail("Invalid trial reached measurement"))
    selected, _ = autotune.tune(baseline, plan, (), args, config, torch.clone, default, compile_variant)
    assert tried[0] == cached and default in tried and key not in autotune._cache
    assert selected.runner is baseline and "aliasing" in selected.fusion_decision.reason
