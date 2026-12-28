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


def test_normal_inference_stays_eager_and_modes_select_tilelang(capsys):
    parse = _common.parse_args
    assert _common.compile_options(parse("test", [])) is None
    assert _common.compile_options(parse("test", ["--backend=eager"])) is None
    assert _common.compile_options(parse("test", ["--backend", "other"]))["backend"] == "other"

    debug = parse("test", ["--debug"])
    assert debug.backend == "tilelang" and debug.debug is True
    assert _common.compile_options(debug)["options"] == {"debug": True}
    custom = parse("test", ["--target", "pto", "--debug", "my-report"])
    assert _common.compile_options(custom)["options"] == {"target": "pto", "debug": "my-report"}
    target = parse("test", ["--target=ascendc"])
    assert target.backend == "tilelang" and _common.compile_options(target)["options"] == {"target": "ascendc"}

    explicit = parse("test", ["--backend", "other", "--debug"])
    assert _common.compile_options(explicit)["backend"] == "other"
    assert "--debug" in capsys.readouterr().out


def test_benchmark_directory_and_options(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    default = _common.parse_args("test", ["--benchmark"])
    assert default.backend == "tilelang" and not default.debug
    assert default.output.is_dir() and default.output.resolve().parent == tmp_path / "build" / "measurement"
    assert _common.compile_options(default)["options"] is None

    dest = tmp_path / "new" / "run"
    flags = ["--backend=tilelang", "--target=pto", "--benchmark", "--output", str(dest)]
    args = _common.parse_args("test", flags)
    assert args.output == dest and dest.is_dir()
    assert _common.compile_options(args)["options"] == {"target": "pto"}
    previous = dest / "summary.json"
    previous.write_text("previous result")
    with pytest.raises(SystemExit) as exc:
        _common.parse_args("test", flags)
    assert exc.value.code == 2
    assert previous.read_text() == "previous result"


@pytest.mark.parametrize(
    "flags",
    [
        ["--debug", "--benchmark"],
        ["--debug", "  "],
        ["--output", "run"],
        ["--target", "pto", "--backend=eager"],
        ["--benchmark", "--backend", "other"],
        ["--benchmark", "--device", "cpu"],
        ["--benchmark", "--target", "unsupported"],
    ],
)
def test_invalid_modes_do_not_create_outputs(tmp_path, monkeypatch, flags):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        _common.parse_args("test", flags)
    assert exc.value.code == 2
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("mismatch", [False, True])
def test_benchmark_reuses_validated_batches_after_tuning(tmp_path, monkeypatch, events, mismatch):
    from examples.ascend.end_to_end import _benchmark

    args = _common.parse_args("test", ["--benchmark", "--output", str(tmp_path / "device"), "--target=pto"])
    batches = [(torch.tensor([1.0, 2.0]),), (torch.tensor([3.0, 4.0]),)]
    model = torch.nn.Identity()

    def compiled(x):
        events.append("compiled")
        if mismatch and x is batches[1][0]:
            return x + 1
        return x.clone()

    def evaluate(outputs, references):
        events.append("evaluate")
        torch.testing.assert_close(outputs, torch.arange(1.0, 5.0))
        torch.testing.assert_close(outputs, references)
        return {"matches": 4}

    def measure(eager, fn, samples, options, **metadata):
        events.append("benchmark")
        assert eager is model and fn is compiled and options is args
        assert all(x is y for x, y in zip(samples, batches, strict=True))
        assert metadata["matches"] == 4 and metadata["max_abs_error"] == 0
        assert metadata["batch_size"] == 2 and metadata["num_batches"] == 2

    monkeypatch.setattr(torch, "compile", lambda *a, **kw: compiled)
    monkeypatch.setattr(_benchmark, "benchmark", measure)
    if mismatch:
        with pytest.raises(AssertionError, match="第 2 批"):
            _common.run_inference(model, iter(batches), args, evaluate, atol=0)
        assert events == ["enter", "compiled", "compiled", "exit"]
    else:
        _common.run_inference(model, iter(batches), args, evaluate, atol=0)
        assert events == ["enter", "compiled", "compiled", "exit", "evaluate", "benchmark"]


@pytest.mark.parametrize("title", [None, "自定义推理报告"])
def test_debug_reports_all_validated_batches_after_tuning(monkeypatch, events, title):
    args = _common.parse_args("test", ["--debug"])

    @contextmanager
    def report(options, name):
        assert options is args and name == (title or "Identity")
        metrics = {}
        yield metrics
        assert events == ["enter", "exit"]
        assert metrics["num_batches"] == 2 and metrics["max_abs_error"] == 0
        assert metrics["verified"] == 4
        events.append("published")

    monkeypatch.setattr(_common, "model_report", report)
    batches = [(torch.ones(2),), (torch.zeros(2),)]
    _common.run_inference(torch.nn.Identity(), batches, args, lambda actual, ref: {"verified": len(ref)}, atol=0, title=title)
    assert events[-1] == "published"
