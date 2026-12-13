"""Exercise candidate lowering independently of the performance policy."""

import pytest
import torch
import tilelang.testing
import torch.nn.functional as F

from torch_tilelang import GraphConfig, make_backend


def _compile(model, monkeypatch, policy="fusion", trials=1):
    import torch_tilelang.fusion as fusion

    # Exercise the real candidate, independent of clock noise on shared devices.
    def bench(runner, inputs, device, method):
        return 1.0 if getattr(runner, "kernel_count", 0) else 2.0

    monkeypatch.setattr(fusion, "_measure", bench)
    reports = []
    backend = make_backend(GraphConfig(partition_policy=policy, fusion="profile", strict=True, schedule_trials=trials))

    def capture(gm, inputs):
        run = backend(gm, inputs)
        reports.append(run.graph_report)
        return run

    return torch.compile(model, backend=capture, fullgraph=True, dynamic=False), reports


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_independent_segmented_sums(monkeypatch, dtype):
    def model(a, b, ids, offsets):
        left = F.embedding_bag(ids, a, offsets, mode="sum")
        right = F.embedding_bag(ids, b, offsets, mode="sum")
        return right, left

    compiled, reports = _compile(model, monkeypatch)
    with torch.inference_mode():
        a = torch.randn((13, 7), device="npu")
        b = torch.randn((17, 12), device="npu", dtype=torch.float16)
        for starts in ([0, 2, 4], [0, 0, 5], [0, 3, 3], [0, 2, 6]):
            ids = torch.randint(13, (6,), device="npu", dtype=dtype)
            offsets = torch.tensor(starts, device="npu", dtype=dtype)
            actual = compiled(a, b, ids, offsets)
            torch.testing.assert_close(actual, model(a, b, ids, offsets), atol=1e-2, rtol=1e-2)
        part, = reports[0].partitions
        assert part.kernel_count == 1 and part.compiled_calls == 4 and part.fallback_calls == 0
        assert part.fusion_decision.accepted
        with pytest.raises(IndexError):
            compiled(a, b, ids, torch.tensor([0, 9, 5], device="npu", dtype=dtype))
        with pytest.raises(IndexError):
            compiled(a, b, ids + 20, offsets)


@tilelang.testing.requires_ascend
def test_linear_relu_uses_single_product_without_weight_copy(monkeypatch):
    def model(x, w, b):
        return torch.relu(F.linear(x, w, b))

    compiled, reports = _compile(model, monkeypatch)
    with torch.inference_mode():
        for _ in range(2):
            args = [torch.randn(s, device="npu", dtype=torch.float16) for s in ((33, 32), (48, 32), (48,))]
            torch.testing.assert_close(compiled(*args), model(*args), rtol=1e-2, atol=1e-2)
        part, = reports[0].partitions
        assert part.kernel_count == 1 and part.compiled_calls == 2 and part.fallback_calls == 0


@tilelang.testing.requires_ascend
def test_sampled_rectangular_product(monkeypatch):
    def model(x, y, r, c):
        return torch.bmm(x, y.transpose(1, 2))[:, r, c]

    compiled, reports = _compile(model, monkeypatch)
    with torch.inference_mode():
        x = torch.randn(17, 6, 13, dtype=torch.float16, device="npu")
        y = torch.randn(17, 9, 13, dtype=torch.float16, device="npu")
        for ids in ([0, 1, 1, 2], [-1, 0, -6, 0]):
            r = torch.tensor(ids, device="npu")
            c = torch.tensor([8, 4, -9, 1], device="npu")
            torch.testing.assert_close(compiled(x, y, r, c), model(x, y, r, c), rtol=1e-2, atol=1e-2)
        part, = reports[0].partitions
        assert part.kernel_count == 1 and part.compiled_calls == 2 and part.fallback_calls == 0
        with pytest.raises(IndexError):
            compiled(x, y, r + 100, c)


@tilelang.testing.requires_ascend
def test_horizontal_launch_accepts_mixed_domains():
    """The launch builder has no embedding-specific op or shape assumptions."""
    from torch_tilelang.compat.tilelang import compile_kernel
    from torch_tilelang.schedules.ascend.horizontal import Domain, schedule_domains
    from tvm import tirx as T

    a = T.decl_buffer((319,), "float32", name="a")
    b = T.decl_buffer((53, 3), "float32", name="b")
    x = T.decl_buffer((319,), "float32", name="x")
    y = T.decl_buffer((53,), "float32", name="y")
    domains = [
        Domain(319, lambda i: T.BufferStore(x, a[i] * a[i], [i])),
        Domain(53, lambda i: T.BufferStore(y, b[i, 0] + b[i, 1] + b[i, 2], [i])),
    ]
    config = GraphConfig(num_cores=2)
    kernel = compile_kernel(schedule_domains("independent_rows", [a, b, x, y], domains, config), config)
    t = torch.randn(319, device="npu")
    u = torch.randn(53, 3, device="npu")
    v = torch.empty_like(t)
    w = torch.empty(53, device="npu")
    kernel(t, u, v, w)
    torch.testing.assert_close(v, t.square())
    torch.testing.assert_close(w, u.sum(dim=1))


@tilelang.testing.requires_ascend
def test_regional_two_products_with_native_gap(monkeypatch):
    def model(x, w, v, residual):
        a = torch.relu(F.linear(x, w))
        return torch.relu(F.linear(a + residual, v))

    compiled, reports = _compile(model, monkeypatch, "regional")
    with torch.inference_mode():
        for _ in range(2):
            inputs = [torch.randint(0, 3, (32, 32), device="npu").half() for _ in range(4)]
            torch.testing.assert_close(compiled(*inputs), model(*inputs))
        part, = reports[0].partitions
        assert part.kernel_count == 2 and part.compiled_calls == 2
        assert [g.node_names for g in part.groups if g.selected] == [part.node_names[:2], part.node_names[-2:]]
        assert len(part.node_names) == 5


@tilelang.testing.requires_ascend
def test_regional_horizontal_then_vertical(monkeypatch):
    def model(x, y, ids, offsets):
        a = F.embedding_bag(ids, x, offsets, mode="sum")
        b = F.embedding_bag(ids, y, offsets, mode="sum")
        return torch.relu(a + b)

    compiled, reports = _compile(model, monkeypatch, "regional")
    with torch.inference_mode():
        x, y = [torch.randn(32, 32, device="npu") for _ in range(2)]
        offsets = torch.arange(0, 64, 2, device="npu")
        for _ in range(2):
            ids = torch.randint(32, (64,), device="npu")
            torch.testing.assert_close(compiled(x, y, ids, offsets), model(x, y, ids, offsets))
        part, = reports[0].partitions
        assert part.kernel_count == 2 and part.compiled_calls == 2
        assert len(part.groups) == 2 and all(g.selected for g in part.groups)
        with pytest.raises(IndexError):
            compiled(x, y, ids + 32, offsets)


@tilelang.testing.requires_ascend
def test_regional_schedule_search_reuses_verified_plan(monkeypatch):
    def model(x, weight, bias):
        return F.relu(F.linear(x, weight, bias))

    compiled, reports = _compile(model, monkeypatch, "regional", trials=5)
    with torch.inference_mode():
        for _ in range(2):
            args = [torch.randn(*shape, device="npu", dtype=torch.float16) for shape in ((128, 32), (64, 32), (64,))]
            torch.testing.assert_close(compiled(*args), model(*args), rtol=1e-2, atol=1e-2)
        part, = reports[0].partitions
        group, = part.groups
        assert part.compiled_calls == 2 and group.selected
        assert group.schedule == "configured"  # tied benchmark
        assert len(group.trials) == 5 and all(t.decision.accepted for t in group.trials)


@tilelang.testing.requires_ascend
def test_sampled_schedule_search_keeps_runtime_index_checks(monkeypatch):
    def model(x, y, rows, cols):
        return torch.bmm(x, y.transpose(1, 2))[:, rows, cols]

    compiled, reports = _compile(model, monkeypatch, "regional", trials=3)
    with torch.inference_mode():
        x = torch.randn((32, 7, 12), dtype=torch.float16, device="npu")
        y = torch.randn((32, 8, 12), dtype=torch.float16, device="npu")
        rows = torch.tensor([-1, 0, 2], device="npu")
        cols = torch.tensor([2, 2, 0], device="npu")
        torch.testing.assert_close(compiled(x, y, rows, cols), model(x, y, rows, cols), rtol=1e-2, atol=1e-2)
        group, = reports[0].partitions[0].groups
        assert len(group.trials) == 2 and all(t.decision.accepted for t in group.trials)
        with pytest.raises(IndexError):
            compiled(x, y, rows + 8, cols)


@tilelang.testing.requires_ascend
def test_cached_checked_reduction_raises_before_native_write(monkeypatch):
    from torch_tilelang import backend

    def model(a, b, ids, offsets, counter):
        left = F.embedding_bag(ids, a, offsets, mode="sum")
        right = F.embedding_bag(ids, b, offsets, mode="sum")
        counter.add_(1)
        return left, right

    compiled, reports = _compile(model, monkeypatch, "regional")
    with torch.inference_mode():
        a = torch.randn(9, 8, device="npu")
        b = torch.randn_like(a)
        ids = torch.arange(8, device="npu")
        offsets = torch.arange(0, 8, 2, device="npu")
        counter = torch.zeros(1, device="npu")
        first = compiled(a, b, ids, offsets, counter)
        expected = tuple(t.clone() for t in first)
        assert reports[0].partitions[0].compiled

        def fail(*args, **kwargs):
            pytest.fail("expected a static guard hit")

        monkeypatch.setattr(backend, "_signature", fail)
        ids[-1] = 9
        with pytest.raises(IndexError):
            compiled(a, b, ids, offsets, counter)
        assert counter.item() == 1
        ids[-1] = 0
        second = compiled(a, b, ids, offsets, counter)
        assert counter.item() == 2
        torch.testing.assert_close(first, expected)
        torch.testing.assert_close(second, model(a, b, ids, offsets, counter.clone()))
