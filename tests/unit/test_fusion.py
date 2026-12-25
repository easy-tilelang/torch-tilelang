"""Fusion must preserve results and require valid, repeatable measurements."""

from torch_tilelang.compat import profiler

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


def test_fuse_relax_call_tir_chain():
    class Model(torch.nn.Module):
        def forward(self, x, bias):
            return torch.relu(x + bias) * bias

    inputs = [torch.randn(7, 65), torch.randn(65)]
    mod = fx_to_relax(torch.fx.symbolic_trace(Model()), inputs)
    assert kernel_count(mod) == 3
    fused = make_fusion_candidate(mod)
    assert kernel_count(fused) == 1
    # Grouping must not mutate the independent baseline used for fallback.
    assert kernel_count(mod) == 3


def test_fusion_uses_paired_device_samples(monkeypatch):
    def baseline(x):
        return x + 1

    def candidate(x):
        return x + 1

    def measure(runners, args, device, repeats):
        assert runners == [baseline, candidate]
        return (1.0,) * repeats, (0.8,) * repeats

    monkeypatch.setattr(profiler, "measure_kernel_plans", measure)
    selected = select_fusion(baseline, candidate, [torch.arange(8.0)])
    assert selected.fusion_decision.accepted
    assert selected.runner is candidate
    assert selected.fusion_decision.speedup == pytest.approx(1.25)
    torch.testing.assert_close(selected(torch.ones(3)), torch.full((3,), 2.0))


@pytest.mark.parametrize("candidate", [(), (1.,), (0.2, 0.2, 0), (0.1, float("nan"), 0.1)])
def test_missing_or_invalid_samples_retain_baseline(candidate):
    from torch_tilelang.fusion import _kernel_decision

    assert not _kernel_decision((1.,) * 3, candidate).accepted


def test_wrong_candidate_is_rejected_before_benchmark(monkeypatch):
    monkeypatch.setattr(profiler, "measure_kernel_plans", lambda *args: pytest.fail("Incorrect candidate reached timing"))
    baseline = torch.relu
    selected = select_fusion(baseline, torch.neg, [torch.ones(8)])
    assert selected.runner is baseline
    assert "correctness" in selected.fusion_decision.reason


def test_device_failures_are_not_converted_into_eager_fallback():
    def broken(x):
        raise RuntimeError("device launch failed")

    with pytest.raises(RuntimeError, match="device launch failed"):
        validate_runner(broken, lambda x: x + 1, [torch.ones(8)])


def test_missing_profile_retains_baseline_but_measurement_device_errors_escape(monkeypatch):
    def baseline(x):
        return x + 1

    def unavailable(*args):
        raise MeasurementUnavailableError("no target kernels")

    monkeypatch.setattr(profiler, "measure_kernel_plans", unavailable)
    selected = select_fusion(baseline, baseline, [torch.ones(8)])
    assert selected.runner is baseline
    assert "unavailable" in selected.fusion_decision.reason

    def device_failure(*args):
        raise RuntimeError("device synchronization failed")

    monkeypatch.setattr(profiler, "measure_kernel_plans", device_failure)
    with pytest.raises(RuntimeError, match="device synchronization failed"):
        select_fusion(baseline, baseline, [torch.ones(8)])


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
    selected = select_fusion(reference, candidate, (x,))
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
    from torch_tilelang.fusion import _kernel_decision

    base = (1.0, 1.12, 0.89)
    candidate = tuple(t * ratio for t, ratio in zip(base, ratios))
    decision = _kernel_decision(base, candidate)
    assert decision.accepted is accepted
    assert decision.candidate_device_ms == candidate


def test_native_pilot_requires_one_clear_winner_despite_common_clock_drift():
    from torch_tilelang.fusion import _clear_win

    baseline, alternate, native = (10., 12., 9.), (8., 9.6, 7.2), (11., 13., 10.)
    assert _clear_win((baseline, alternate, native), native=True)
    assert _clear_win((baseline, native, alternate), native=True)
    assert not _clear_win((baseline, native, alternate))  # Cache hits still require stable absolute times.
    assert not _clear_win((baseline, alternate, (11., 9., 10.)), native=True)
    assert not _clear_win((baseline, alternate, (11., 10., 10.)), native=True)


@pytest.mark.parametrize("ratios,accepted", [
    ((1.3, 1.2, 1.3), False),
    ((0.6, 0.65, 0.64), True),
    ((0.8, 1.1, 0.8), False),
    ((0.99, 0.97, 0.95), True),
    ((0.98, 0.98, 0.94), True),     # Mean gain above 3%, median below.
    ((0.99, 0.965, 0.965), False),  # Median gain above 3%, mean below.
    ((0.991, 0.97, 0.94), False),   # Mean passes, but one round misses 1%.
])
def test_native_candidate_competes_with_the_selected_partition(monkeypatch, ratios, accepted):
    from torch_tilelang.fusion import FusionDecision, SelectedRunner, compare_native

    gm = torch.fx.symbolic_trace(lambda x: (x + 1).relu())

    def fused(x):
        return torch.relu(x + 1)

    fused.reshape_inputs = (0,)
    fused.kernel_count = 1
    selected = SelectedRunner(fused, FusionDecision(True, "fused"))
    x = torch.arange(-3., 3.)
    # Give each round equal weight even when absolute times drift.
    native = (2.0, 1.0, 0.5)
    compiled = tuple(t * ratio for t, ratio in zip(native, ratios))

    def capture(plans, inputs, device, repeats, *, accept_short):
        assert plans[0] is fused and plans[1].kernel_count is None
        assert not torch.is_grad_enabled()
        torch.testing.assert_close(plans[1](*inputs), plans[0](*inputs))
        # The lower final threshold must not shorten sampling for a 6.5% lead.
        assert not accept_short((tuple(0.935 * t for t in native), native))
        return profiler.KernelCapture((("fused",), ("add", "relu")), (compiled, native))

    monkeypatch.setattr(profiler, "capture_kernel_plans", capture)
    compare_native(selected, gm, (x,), x.device)
    assert selected.fusion_decision.accepted and selected.backend_decision.accepted == accepted
    assert selected.backend_decision.baseline_device_ms == native
    assert selected.reshape_inputs == (0,) and selected.kernel_count == (1 if accepted else 2)
    assert (selected.runner is fused) == accepted
    if not accepted:
        assert selected.kernel_names == ("add", "relu")
    torch.testing.assert_close(selected(-x), gm(-x))


def test_native_timing_unavailable_keeps_plan_and_device_failures_propagate(monkeypatch):
    from torch_tilelang.fusion import FusionDecision, SelectedRunner, compare_native

    gm = torch.fx.symbolic_trace(torch.nn.ReLU())
    gm.reshape_inputs = ()
    selected = SelectedRunner(gm, FusionDecision(False, "single kernel"))
    x = torch.ones(2)

    def capture(*args, **kwargs):
        raise error

    monkeypatch.setattr(profiler, "capture_kernel_plans", capture)
    error = MeasurementUnavailableError("another profiler is active")
    compare_native(selected, gm, (x,), x.device)
    assert selected.runner is gm and not selected.backend_decision.accepted
    assert "another profiler" in selected.backend_decision.reason
    error = RuntimeError("device synchronization failed")
    with pytest.raises(RuntimeError, match="device synchronization failed"):
        compare_native(selected, gm, (x,), x.device)


@pytest.mark.parametrize("dtype,bias", [
    (torch.float32, True),
    (torch.float32, False),
    (torch.float16, False),
    (torch.bfloat16, False),
])
def test_projection_activation_fusion_uses_computation_after_symbol_renaming(dtype, bias):
    def graph(x, w, offset):
        return torch.relu(torch.nn.functional.linear(x, w, offset if bias else None))

    args = [torch.empty(*shape, dtype=dtype) for shape in ((7, 13), (16, 13), (16,))]
    mod = fx_to_relax(torch.fx.symbolic_trace(graph), args)
    renamed = mod.replace_global_vars({"linear_nt": "first", "relu": "second"})
    assert kernel_count(linear_relu_candidate(renamed)) == 1
    assert kernel_count(renamed) == 2


def test_projection_fusion_rejects_a_different_activation_with_the_same_symbol():
    def graph(x, w):
        return torch.sigmoid(torch.nn.functional.linear(x, w))

    args = [torch.empty(3, 9), torch.empty(4, 9)]
    mod = fx_to_relax(torch.fx.symbolic_trace(graph), args)
    assert linear_relu_candidate(mod.replace_global_vars({"sigmoid": "relu"})) is None


def test_equal_to_schedule_noise_is_not_a_win():
    from torch_tilelang.scoring import kernel_decision

    base = (1.0, 2.0, 0.5)
    for factor, accepted in [(0.98, False), (0.9799, True)]:
        candidate = tuple(t * factor for t in base)
        assert kernel_decision(base, candidate, same_graph=True).accepted is accepted
    assert kernel_decision(base, (0.95, 1.94, 0.475)).accepted
