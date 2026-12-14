"""Fusion must preserve results and require valid, repeatable measurements."""

from types import SimpleNamespace

import pytest
import torch

from torch_tilelang.frontend import fx_to_relax
from torch_tilelang.fusion import (
    GraphValidationError,
    kernel_count,
    linear_relu_candidate,
    make_fusion_candidate,
    output_reduction_flags,
    select_fusion,
    validate_runner,
)
from torch_tilelang.errors import MeasurementUnavailableError


def _options(**kwargs):
    return SimpleNamespace(benchmark_repeats=3, benchmark_backend="event", min_speedup=0.05, max_regression=0.02, **kwargs)


def test_fuse_relax_call_tir_chain():
    class Model(torch.nn.Module):
        def forward(self, x, bias):
            return torch.relu(x + bias) * bias

    inputs = [torch.randn(7, 65), torch.randn(65)]
    mod = fx_to_relax(torch.fx.symbolic_trace(Model()), inputs)
    fused = make_fusion_candidate(mod)
    assert kernel_count(mod) == 3
    assert kernel_count(fused) == 1
    # Grouping must not mutate the independent baseline used for fallback.
    assert kernel_count(mod) == 3


def test_fusion_requires_correctness_and_repeatable_speedup():
    def baseline(x):
        return x + 1

    def candidate(x):
        return x + 1

    def benchmark(runner, inputs, device, backend):
        if backend == "wall":
            return 2.0 if runner is baseline else 1.9
        return 1.0 if runner is baseline else 0.8

    selected = select_fusion(baseline, candidate, [torch.arange(8.0)], _options(), reference=baseline, benchmark=benchmark)
    assert selected.fusion_decision.accepted
    assert selected.runner is candidate
    assert selected.fusion_decision.speedup == pytest.approx(1.25)
    torch.testing.assert_close(selected(torch.ones(3)), torch.full((3,), 2.0))


@pytest.mark.parametrize("sample", [None, 0.0, -1.0, float("nan"), float("inf")])
def test_invalid_timing_retains_baseline(sample):
    def baseline(x):
        return x + 1

    def candidate(x):
        return x + 1

    selected = select_fusion(baseline, candidate, [torch.ones(8)], _options(), benchmark=lambda *args: sample)
    assert selected.runner is baseline
    assert not selected.fusion_decision.accepted
    assert "timing" in selected.fusion_decision.reason


def test_missing_npu_measurement_retains_baseline():
    def baseline(x):
        return x + 1

    selected = select_fusion(baseline, lambda x: x + 1, [torch.ones(8)], _options())
    assert selected.runner is baseline
    assert "unavailable" in selected.fusion_decision.reason


def test_wrong_candidate_is_rejected_before_benchmark():
    def benchmark(*args):
        pytest.fail("Incorrect fusion candidates must never be benchmarked")

    def baseline(x):
        return x + 1

    selected = select_fusion(baseline, lambda x: x - 1, [torch.ones(8)], _options(), benchmark=benchmark)
    assert selected.runner is baseline
    assert "correctness" in selected.fusion_decision.reason


def test_baseline_is_checked_against_torch_reference():
    with pytest.raises(GraphValidationError, match="correctness"):
        select_fusion(lambda x: x - 1, lambda x: x - 1, [torch.ones(8)], _options(), reference=lambda x: x + 1)


@pytest.mark.parametrize("failure", ["wall_regression", "inconsistent", "small_gain"])
def test_fusion_rejects_unreliable_or_regressing_measurements(failure):
    def baseline(x):
        return x + 1

    def candidate(x):
        return x + 1

    calls = 0

    def benchmark(runner, inputs, device, backend):
        nonlocal calls
        calls += 1
        if backend == "wall":
            return 1.1 if failure == "wall_regression" and runner is candidate else 1.0
        if runner is baseline:
            return 1.0
        if failure == "inconsistent":
            return 0.8 if calls < 8 else 1.1
        return 0.98 if failure == "small_gain" else 0.8

    selected = select_fusion(baseline, candidate, [torch.ones(8)], _options(), benchmark=benchmark)
    assert not selected.fusion_decision.accepted
    assert selected.runner is baseline


def _select_with_timings(base_device, fused_device, base_wall=(1., 1., 1.), fused_wall=(1., 1., 1.), *, timer="event"):
    def baseline(x):
        return x + 1

    def candidate(x):
        return x + 1

    samples = {
        (baseline, timer): iter(base_device),
        (candidate, timer): iter(fused_device),
        (baseline, "wall"): iter(base_wall),
        (candidate, "wall"): iter(fused_wall),
    }

    def benchmark(runner, inputs, device, backend):
        return next(samples[runner, backend])

    config = _options()
    config.benchmark_backend = timer
    selected = select_fusion(baseline, candidate, [torch.ones(8)], config, benchmark=benchmark)
    assert selected.runner is (candidate if selected.fusion_decision.accepted else baseline)
    return selected.fusion_decision


def test_dlrm_embedding_bag_msprof_replay():
    # Three paired measurements in ms, including a slower second candidate wall sample.
    base_device = (0.04740048318042814, 0.047373929292929294, 0.061120910662824206)
    fused_device = (0.004011528662420382, 0.0040069699999999995, 0.004650492957746479)
    result = _select_with_timings(
        base_device, fused_device,
        (0.11287000961601734, 0.07293903036043048, 0.0775560038164258),
        (0.057725992519408464, 0.09801698615774512, 0.0489029916934669), timer="msprof",
    )
    assert result.accepted and "conservative" in result.reason
    assert result.baseline_device_ms == base_device
    assert result.candidate_device_ms == fused_device
    assert result.speedup == pytest.approx(base_device[0] / fused_device[0])


@pytest.mark.parametrize("candidate, accepted", [((0.7, 0.7, 0.8), True), ((0.7, 0.7, 0.96), False)])
def test_noisy_candidate_requires_worst_case_gain(candidate, accepted):
    result = _select_with_timings((1, 1, 1), candidate)
    assert result.accepted is accepted
    assert "conservative" in result.reason


def test_wall_variability_alone_requires_conservative_gain():
    result = _select_with_timings((99, 100, 101), (94, 95, 95), fused_wall=(1, 1, 1.2))
    assert not result.accepted and "conservative" in result.reason


def test_inclusive_spread_gain_and_wall_limits():
    result = _select_with_timings((99, 100, 101), (94, 95, 95), fused_wall=(1.02,) * 3)
    assert result.accepted and "conservative" not in result.reason
    result = _select_with_timings((100, 110, 120), (90, 94, 95), fused_wall=(1.02,) * 3)
    assert result.accepted and "conservative" in result.reason


def test_noisy_gain_still_rejects_wall_regression():
    result = _select_with_timings((1, 2, 3), (0.5,) * 3, fused_wall=(1., 1.021, 1.1))
    assert not result.accepted and result.reason == "end-to-end graph regression"


def test_device_failures_are_not_converted_into_eager_fallback():
    def broken(x):
        raise RuntimeError("device launch failed")

    with pytest.raises(RuntimeError, match="device launch failed"):
        validate_runner(broken, lambda x: x + 1, [torch.ones(8)])


def test_missing_profile_retains_baseline_but_measurement_device_errors_escape():
    def baseline(x):
        return x + 1

    def unavailable(*args):
        raise MeasurementUnavailableError("no target kernels")

    selected = select_fusion(baseline, baseline, [torch.ones(8)], _options(), benchmark=unavailable)
    assert selected.runner is baseline
    assert "unavailable" in selected.fusion_decision.reason

    def device_failure(*args):
        raise RuntimeError("device synchronization failed")

    with pytest.raises(RuntimeError, match="device synchronization failed"):
        select_fusion(baseline, baseline, [torch.ones(8)], _options(), benchmark=device_failure)


@pytest.mark.parametrize("candidate", [lambda x: [x], lambda x: x.half(), lambda x: x[:1]])
def test_validation_checks_structure_dtype_and_shape(candidate):
    with pytest.raises(GraphValidationError):
        validate_runner(candidate, lambda x: x, [torch.ones(8)])


def test_validation_preserves_signed_zero():
    with pytest.raises(GraphValidationError, match="sign of zero"):
        validate_runner(lambda x: -x, lambda x: x, [torch.zeros(8)])


def test_validation_checks_eager_output_layout_for_transposed_inputs():
    def wrong_layout(x):
        return x.contiguous()

    wrong_layout.has_transposed_inputs = True
    view = torch.arange(24.0).reshape(4, 6).t()
    with pytest.raises(GraphValidationError, match="strides or storage offset"):
        validate_runner(wrong_layout, torch.relu, [view])


@pytest.mark.parametrize("owner", ["input", "output"])
def test_fusion_rejects_copied_transpose_with_identical_values_and_strides(owner):
    def reference(x):
        source = x if owner == "input" else torch.relu(x)
        return source, source.t()

    def candidate(x):
        source, view = reference(x)
        return source, view.clone(memory_format=torch.preserve_format)

    # The candidate may lose layout metadata during fusion. The original
    # partition still requires verification of its observable aliases.
    reference.has_transpose_views = True
    x = torch.arange(35.0).view(5, 7)
    torch.testing.assert_close(candidate(x), reference(x), check_stride=True)
    selected = select_fusion(reference, candidate, (x,), _options(), benchmark=lambda *_: pytest.fail("Copied view was benchmarked"))
    assert selected.runner is reference
    assert not selected.fusion_decision.accepted


def test_transpose_view_inherits_reduction_tolerance_from_its_source():
    def model(x):
        reduced = x.sum(-1)
        return reduced, reduced.t(), x

    mod = fx_to_relax(torch.fx.symbolic_trace(model), (torch.zeros(3, 5, 7),))
    assert output_reduction_flags(mod) == (True, True, False)


def test_reduction_tolerance_does_not_leak_to_an_independent_output():
    def model(x):
        return x.sum(-1), x + 1

    mod = fx_to_relax(torch.fx.symbolic_trace(model), [torch.zeros(7, 65, dtype=torch.float16)])
    assert output_reduction_flags(mod) == (True, False)

    def runner(x):
        return x.sum(-1), x + 0.005

    runner.has_reduction = True
    runner.output_reductions = (True, False)
    with pytest.raises(GraphValidationError, match="output 1"):
        validate_runner(runner, lambda x: (x.sum(-1), x), [torch.zeros(7, 65, dtype=torch.float16)])


def test_linear_relu_fusion_keeps_other_ops_and_baseline():
    def mlp(x, w, b, v, c, final, d):
        first = torch.relu(torch.nn.functional.linear(x, w, b))
        second = torch.relu(torch.nn.functional.linear(first, v, c))
        return torch.sigmoid(torch.nn.functional.linear(second, final, d))

    inputs = [torch.randn(*s) for s in ((4, 13), (64, 13), (64,), (32, 64), (32,), (1, 32), (1,))]
    mod = fx_to_relax(torch.fx.symbolic_trace(mlp), inputs)
    fused = linear_relu_candidate(mod)
    assert kernel_count(mod) == 6
    assert kernel_count(fused) == 4
    assert "sigmoid" in fused


def test_linear_relu_fusion_requires_direct_consumer():
    def model(x, w, b):
        return torch.relu(torch.sigmoid(torch.nn.functional.linear(x, w, b)))

    inputs = [torch.randn(4, 13), torch.randn(64, 13), torch.randn(64)]
    mod = fx_to_relax(torch.fx.symbolic_trace(model), inputs)
    assert linear_relu_candidate(mod) is None


@pytest.mark.parametrize("ratios,accepted", [
    ((0.85, 0.86, 0.84), True),
    ((0.85, 1.01, 0.84), False),
    ((0.99, 0.85, 0.84), False),
    ((0.96, 0.96, 0.84), False),
])
def test_kernel_decision_uses_paired_improvements(ratios, accepted):
    from torch_tilelang import GraphConfig
    from torch_tilelang.fusion import _kernel_decision

    config = GraphConfig()
    assert config.benchmark_backend == "kernel"
    base = (1.0, 1.12, 0.89)
    candidate = tuple(t * ratio for t, ratio in zip(base, ratios))
    decision = _kernel_decision(base, candidate, config)
    assert decision.accepted is accepted
    assert decision.candidate_device_ms == candidate
    assert not decision.candidate_wall_ms and not decision.baseline_wall_ms


def test_kernel_mode_injected_measurement_does_not_time_host():
    from torch_tilelang import GraphConfig

    def baseline(x):
        return x + 1

    def candidate(x):
        return x + 1

    order = []

    def measure(runner, inputs, device, backend):
        assert backend == "kernel"
        order.append(runner)
        return 1.0 if runner is baseline else 0.8

    selected = select_fusion(baseline, candidate, [torch.ones(8)], GraphConfig(), benchmark=measure)
    assert selected.runner is candidate
    assert order == [baseline, candidate, candidate, baseline, baseline, candidate]
