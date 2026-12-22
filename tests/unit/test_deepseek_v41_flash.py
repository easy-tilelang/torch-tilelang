"""The offline example must use the real multimodal path and preserve state across decode steps."""

from pathlib import Path

import pytest
import torch

from examples.ascend.end_to_end import deepseek_v41_draft as draft_example
from examples.ascend.end_to_end import deepseek_v41_flash as example
from examples.ascend.end_to_end._deepseek_v41_flash.model import Indexer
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
def test_compressed_attention_only_reads_visible_candidates(single_thread):
    covered = set()

    def check_indices(indexer, inputs, indices):
        _, _, _, start_pos, offset, _, shared = inputs
        stage = "decode" if start_pos else "prefill"
        for step, (masks, rows) in enumerate(zip(shared.candidates.unbind(1), indices.unbind(1), strict=True)):
            visible = (start_pos + step + 1) // indexer.compress_ratio
            covered.add((stage, "partial" if visible % indexer.candidate_block_size else "full"))
            for mask, row in zip(masks, rows, strict=True):
                allowed = set(torch.where(mask[:visible])[0].tolist())
                selected = [i - offset for i in row.tolist() if i != -1]
                assert set(selected) <= allowed
                assert selected == sorted(set(selected))
                assert len(selected) == min(len(allowed), indexer.index_topk)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        model = example.make_model("cpu")
        prompt = example.make_prompt("cpu")
    for module in model.modules():
        if isinstance(module, Indexer) and module.uses_candidates:
            module.register_forward_hook(check_indices)
    for _ in example.generate(model, prompt):
        pass
    assert covered == {(stage, block) for stage in ("prefill", "decode") for block in ("partial", "full")}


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
    compiled = torch.compile(draft, backend="eager", fullgraph=False, dynamic=False)
    second, _ = draft_example.replay(draft, steps, compiled)
    torch.testing.assert_close(second, first, rtol=0, atol=0)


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
