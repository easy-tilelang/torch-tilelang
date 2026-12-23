"""The offline example must use the real multimodal path and preserve state across decode steps."""

from pathlib import Path

import pytest
import torch

from examples.ascend.end_to_end import deepseek_v41_draft as draft_example
from examples.ascend.end_to_end import deepseek_v41_flash as example
from scripts.verify_npu import example_commands


@pytest.fixture
def single_thread():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield
    finally:
        torch.set_num_threads(threads)


def test_only_entry_points_run_in_example_verification():
    root = Path(example.__file__).parent
    scripts = {Path(cmd[1]): cmd[2:] for _, cmd in example_commands()}
    assert scripts[Path(example.__file__)] == ["--backend=tilelang"]
    assert scripts[Path(draft_example.__file__)] == ["--backend=tilelang"]
    assert not any(path.is_relative_to(root / "_deepseek_v41_flash") for path in scripts)


@torch.inference_mode()
def test_standalone_draft_matches_interleaved_generation_and_replays_from_empty_cache(single_thread):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        draft, steps = draft_example.make_request("cpu")
        torch.manual_seed(41)
        reference = example.make_model("cpu")
        prompt = example.make_prompt("cpu")
    assert [pos for _, _, pos in steps] == [0, 13, 14]
    assert [hidden.shape for _, hidden, _ in steps] == [(1, 13, 128), (1, 1, 128), (1, 1, 128)]
    assert len(draft) == 3
    first, _ = draft_example.replay(draft, steps, draft)
    for (output, windows), (pos, expected) in zip(first, example.generate(reference, prompt), strict=True):
        for i, window in enumerate(windows):
            torch.testing.assert_close(window, expected[f"draft.{i}.window"], rtol=0, atol=0)
        if pos:
            torch.testing.assert_close(output, (expected["draft_ids"], expected["draft_logits"], expected["confidence"]),
                                       rtol=0, atol=0)
        else:
            assert output is None
    compiled = draft_example.compile_draft(draft, steps, dict(backend="eager", dynamic=False, fullgraph=True))
    second, _ = draft_example.replay(draft, steps, compiled)
    torch.testing.assert_close(second, first, rtol=0, atol=0)


@torch.inference_mode()
def test_draft_reuses_compiled_attention_across_two_window_wraps(single_thread):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        draft, steps = draft_example.make_request("cpu", decode_steps=16)
    assert [pos for _, _, pos in steps] == [0, *range(13, 29)]
    expected, _ = draft_example.replay(draft, steps, draft)
    graphs = []
    updates = []

    def capture(graph, _inputs):
        graphs.append(graph)
        if not any(node.target == "index_copy_" for node in graph.graph.nodes):
            return graph.forward

        def run(*args):
            updates.append(graph)
            return graph(*args)

        return run

    compiled = draft_example.compile_draft(draft, steps, dict(backend=capture, dynamic=False, fullgraph=True))
    counts = []

    def checked_step(ids, hidden, pos):
        before = len(updates)
        output = compiled(ids, hidden, pos)
        if pos:
            # A stable graph count alone could also mean Dynamo fell back to eager.
            assert len(updates) - before == len(draft)
            counts.append(len(graphs))
        return output

    actual, _ = draft_example.replay(draft, steps, checked_step)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert len(set(counts)) == 1


@pytest.mark.parametrize("steps", [0, 17])
def test_draft_rejects_steps_outside_rotary_table(steps, single_thread):
    with pytest.raises(ValueError, match="--decode-steps"):
        draft_example.make_request("cpu", decode_steps=steps)


def test_draft_reports_median_of_request_totals(capsys):
    eager = [[1, 1, 8], [1, 8, 1], [1, 1, 1]]
    compiled = [[1, 2, 2]] * 3
    sequence = {0: ("a",), 13: ("b", "b"), 14: ("b",)}
    draft_example.print_timings("tilelang", (eager, compiled), (sequence, sequence))
    _, prefill, decode, full = capsys.readouterr().out.splitlines()
    assert prefill.endswith("1.000×")
    assert "9.000 ms (3 次启动)" in decode and decode.endswith("2.250×")
    assert "10.000 ms (4 次启动)" in full and full.endswith("2.000×")


@torch.inference_mode()
def test_decode_graphs_reuse_with_independent_caches(single_thread):
    graphs = []

    def capture(graph, _inputs):
        graphs.append(graph)
        return graph.forward

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        model = example.make_model("cpu")
        prompt = example.make_prompt("cpu")
        torch.manual_seed(41)
        reference = example.make_model("cpu")
    eager = example.generate(reference, prompt)
    compiled = example.generate(model, prompt, dict(backend=capture, dynamic=False, fullgraph=True))

    for pos, length in [(0, 13), (13, 14), (14, 15)]:
        step, actual = next(compiled)
        expected_step, expected = next(eager)
        assert step == expected_step == pos
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert actual["logits"].shape == (1, 128)
        assert torch.isfinite(actual["logits"]).all() and actual["logits"].any()
        assert actual["engram"].shape == (1, length)
        assert (actual["engram"][0, 1:5] == -1).all()
        assert actual["main.1.kv"].size(1) == actual["main.1.index"].size(1) == length // 2
        assert ("main.1.pending_kv" in actual) == bool(length % 2)
        for key in ("main.0.window", "draft.2.window"):
            assert actual[key].dtype == torch.bfloat16 and actual[key].size(1) == 8
            assert actual[key].data_ptr() != expected[key].data_ptr()
            assert actual[key].any()
        if not pos:
            assert not graphs and "draft_ids" not in actual
            continue
        assert actual["draft_ids"].shape == (1, 4)
        assert actual["draft_logits"].shape == (1, 3, 128)
        assert actual["confidence"].shape == (1, 3)
        torch.testing.assert_close(actual["draft_ids"][:, 0], actual["token"])
        # The one-token main and three-token draft paths each specialize once.
        assert len(graphs) == 2
