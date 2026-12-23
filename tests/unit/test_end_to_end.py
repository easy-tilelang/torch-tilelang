"""Check where end-to-end examples acquire and release the tuning session."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from examples.ascend.end_to_end import _common, deepseek_v41_draft as draft, deepseek_v41_flash as flash
import torch_tilelang


@pytest.fixture
def events(monkeypatch):
    calls = []

    @contextmanager
    def session():
        calls.append("enter")
        try:
            yield
        finally:
            calls.append("exit")

    monkeypatch.setattr(torch_tilelang, "tuning_session", session)
    monkeypatch.setattr(torch, "compile", lambda model, **kwargs: model)
    return calls


@pytest.mark.parametrize("backend", ["tilelang", "eager", "other"])
@pytest.mark.parametrize("debug", [False, True])
def test_batch_scope_covers_all_batches_before_evaluation(events, backend, debug):
    args = SimpleNamespace(backend=backend, debug=debug)

    def batches():
        for i in range(2):
            events.append("batch")
            yield (torch.tensor([i]),)

    def evaluate(outputs, references):
        events.append("evaluate")
        return {}

    _common.run_inference(torch.nn.Identity(), batches(), args, evaluate, atol=0)
    expected = ["enter", "batch", "batch", "exit"] if backend == "tilelang" else ["batch", "batch"]
    assert events == [*expected, "evaluate"]


def test_generation_releases_tuning_before_report_on_error(events, monkeypatch):
    @contextmanager
    def report(*args):
        try:
            yield {}
        finally:
            events.append("publish")

    def generate(*args):
        events.append("generate")
        raise RuntimeError("decode failed")

    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_device_name=lambda device: "test"), raising=False)
    monkeypatch.setattr(_common, "model_report", report)
    monkeypatch.setattr(flash, "run_generation", generate)
    with pytest.raises(RuntimeError, match="decode failed"):
        flash.run("cpu", SimpleNamespace(backend="tilelang", debug=True))
    assert events == ["enter", "generate", "exit", "publish"]


def test_draft_releases_tuning_before_device_timing(events, monkeypatch):
    def replay(*args, sequences=None, **kwargs):
        events.append("warmup" if sequences is None else "measure")
        return [], (1., 2., 3.)

    monkeypatch.setattr(draft, "replay", replay)
    monkeypatch.setattr(draft, "compile_draft", lambda model, steps, options: model)
    draft.benchmark(torch.nn.Identity(), (), [], {"backend": "tilelang"}, "tilelang")
    assert events == ["enter", *(["warmup"] * (2 * draft.WARMUP - 1)), "exit", *(["measure"] * (2 * draft.ROUNDS))]
