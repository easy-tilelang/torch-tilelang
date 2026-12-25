"""Exercise both sides of the EmbeddingBag capability boundary on Ascend."""

import pytest
import torch

import tilelang.testing
from torch_tilelang import GraphConfig, build_runner, fx_to_relax
from tests.ascend._targets import runtime_targets
from tests.ascend._helpers import _capture_backend


@tilelang.testing.requires_ascend
@runtime_targets
def test_last_bag_follows_live_ascend_offsets(target):
    def model(i, o, w):
        return torch.nn.functional.embedding_bag(i, w, o, mode="sum", include_last_offset=True)

    torch._dynamo.reset()
    backend, reports = _capture_backend(GraphConfig(target=target))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    i = torch.arange(4, device="npu")
    o = torch.tensor([0, 2, 4], device="npu")
    w = torch.arange(64, dtype=torch.float32, device="npu").reshape(4, 16)
    with torch.inference_mode():
        for end in (4, 3, 2, 4):
            o[-1] = end
            torch.testing.assert_close(compiled(i, o, w), model(i, o, w), rtol=0, atol=0)
    (report,) = reports
    (part,) = report.partitions
    assert part.kernel_count == 1 and part.compiled_calls == 4 and not part.fallback_calls


@tilelang.testing.requires_ascend
def test_aten_primary_with_keyword_last_offset_uses_one_kernel():
    def model(w, i, o):
        return torch.ops.aten.embedding_bag.default(w, i, o, include_last_offset=True)[0]

    torch._dynamo.reset()
    backend, reports = _capture_backend(GraphConfig(target="ascend"))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    w = torch.randn(16, 16, device="npu")
    i = torch.tensor([0, 15, 3, 3], device="npu")
    o = torch.tensor([0, 2, 2, 4], device="npu")
    with torch.inference_mode():
        for _ in range(2):
            expected = model(w, i, o)
            torch.testing.assert_close(compiled(w, i, o), expected, rtol=1e-4, atol=1e-5)
            w.add_(1)
            o[1] = 1
            o[-1] = 3
    (report,) = reports
    (part,) = report.partitions
    assert not report.native_nodes and not part.fallback_calls
    assert part.compiled and part.kernel_count == 1 and part.compiled_calls == 2


@tilelang.testing.requires_ascend
@pytest.mark.parametrize(
    "model",
    [
        lambda w, i, o: torch.ops.aten.embedding_bag.default(w, i, o, mode=1)[0],
        lambda w, i, o: torch.nn.functional.embedding_bag(i, w, o, mode="sum", padding_idx=-1),
        lambda w, i, o: torch.nn.functional.embedding_bag(i, w, o, mode="sum", max_norm=1.0),
    ],
    ids=["aten-mean", "last-row-padding", "renorm"],
)
def test_native_embedding_bag_preserves_values_and_weights(model):
    torch._dynamo.reset()
    backend, reports = _capture_backend(GraphConfig())
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    w = torch.arange(1, 65, device="npu", dtype=torch.float32).reshape(4, 16)
    i = torch.tensor([0, 3, 1, 3], device="npu")
    o = torch.tensor([0, 2], device="npu")
    with torch.inference_mode():
        for _ in range(2):
            reference = w.clone()
            expected = model(reference, i, o)
            torch.testing.assert_close(compiled(w, i, o), expected)
            torch.testing.assert_close(w, reference)
            w.mul_(2)
    (report,) = reports
    assert not report.partitions


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("dtype,length", [(torch.float16, 4096), (torch.bfloat16, 512)])
def test_embedding_bag_rounds_only_after_accumulation(dtype, length):
    def model(ids, weight, offsets):
        return torch.nn.functional.embedding_bag(ids, weight, offsets, mode="sum")

    # Adding one in table precision stops changing the sum at 2048 (FP16) or 256 (BF16).
    args = (
        torch.zeros(length, dtype=torch.int64, device="npu"),
        torch.ones(1, 16, dtype=dtype, device="npu"),
        torch.tensor([0], device="npu"),
    )
    runner = build_runner(fx_to_relax(torch.fx.symbolic_trace(model), args), GraphConfig(target="ascend"))
    assert runner.kernel_count == 1
    torch.testing.assert_close(runner(*args), model(*args), rtol=0, atol=0)


@tilelang.testing.requires_ascend
@runtime_targets
def test_bag_live_lengths_preserve_accumulation_order(target):
    def model(ids, offsets, table):
        return torch.nn.functional.embedding_bag(ids, table, offsets, mode="sum")

    # Summing even and odd positions separately would lose the final unit.
    rows = torch.tensor([2**25, -(2**25), 1, 2, -2], dtype=torch.float32, device="npu")
    table = rows[:, None].repeat(1, 7)
    ids = torch.tensor([0, 1, 2, 3, 4, 2, 2], dtype=torch.int32, device="npu")
    offsets = torch.tensor([0, 0, 3, 5], dtype=torch.int32, device="npu")
    args = (ids, offsets, table)
    runner = build_runner(fx_to_relax(torch.fx.symbolic_trace(model), args), GraphConfig(target=target))
    assert runner.kernel_count == 1
    for starts in ([0, 0, 3, 5], [0, 2, 2, 6], [0, 3, 4, 7]):
        offsets.copy_(torch.tensor(starts, dtype=offsets.dtype, device=offsets.device))
        torch.testing.assert_close(runner(*args), model(*args), rtol=0, atol=0)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_bag_vectorization_respects_grouping_dtype_and_live_indices(dtype):
    def model(ids, offsets, a, b):
        return tuple(torch.nn.functional.embedding_bag(ids, w, offsets, mode="sum") for w in (a, b))

    gm = torch.fx.symbolic_trace(model)
    ids = torch.tensor([7, 0, 0, 3, 4, 1], dtype=torch.int32, device="npu")
    offsets = torch.tensor([0, 0, 2, 5, 6], dtype=torch.int32, device="npu")
    # Exact small integers isolate indexing errors from accumulation rounding.
    tables = [torch.randint(-4, 5, (8, dim), device="npu").to(dtype) for dim in (12, 7)]
    args = (ids, offsets, *tables)
    mod = fx_to_relax(gm, args, fuse_bags=True)
    runner = build_runner(mod, GraphConfig(target="ascend"))
    assert runner.kernel_count == 1
    (kernel,) = runner.kernels.values()
    assert tuple(map(int, kernel.prim_func.attrs["tl.graph_vector_widths"])) == (4, 1)
    torch.testing.assert_close(runner(*args), model(*args), rtol=0, atol=0)
    offsets.copy_(torch.tensor([0, 1, 4, 4, 4], dtype=offsets.dtype, device="npu"))
    ids.fill_(2)
    torch.testing.assert_close(runner(*args), model(*args), rtol=0, atol=0)


@tilelang.testing.requires_ascend
def test_debug_report_tracks_grouped_launch(tmp_path, kernel_count_timer):
    import json

    def model(idx, off, a, b):
        return tuple(torch.nn.functional.embedding_bag(idx, w, off, mode="sum") for w in (a, b))

    torch._dynamo.reset()
    compiled = torch.compile(
        model,
        backend="tilelang",
        fullgraph=True,
        dynamic=False,
        options={
            "debug": str(tmp_path),
        },
    )
    ids = torch.arange(1280, device="npu")
    smaller = torch.randn(1300, 16, device="npu")
    args = (ids, torch.arange(256, device="npu") * 5, smaller, torch.randn(1400, 16, device="npu"))
    with torch.inference_mode():
        torch.testing.assert_close(compiled(*args), model(*args), rtol=1e-4, atol=1e-5)
        # Profiling must leave subsequent calls reading the live shared indices.
        ids[0] = smaller.size(0) - 1
        torch.testing.assert_close(compiled(*args), model(*args), rtol=1e-4, atol=1e-5)
    (path,) = tmp_path.glob("graph-*/report.json")
    report = json.loads(path.read_text())
    (part,) = report["partitions"].values()
    (version,) = part["versions"]
    assert not version["warnings"]
    assert version["device"]["baseline_kernels"] == 2
    assert version["device"]["selected_kernels"] == 1
    (launch,) = version["launches"]
    assert set(launch["fx"]) == set(version["fx"]) and len(launch["fx"]) == 2
    tir = (path.parent / launch["tir"]).read_text()
    assert "grouped_embedding_bag" in tir
    assert launch["kernel"].removesuffix("_kernel") in tir
    assert (path.parent / launch["source"]).read_text()
    # Grouping is selected deterministically. The final comparison still
    # captures both Eager and TileLang launches on the device.
    timings = report["run"]["timings"]
    eager, selected = timings["names"]
    assert eager and selected == [launch["kernel"]]
    for names, samples, launches in zip(timings["names"], timings["samples"], timings["launches"], strict=True):
        assert len(samples) == len(launches) == 7 and min(samples) > 0
        assert all(len(row) == len(names) and sum(row) == pytest.approx(t) for row, t in zip(launches, samples, strict=True))
