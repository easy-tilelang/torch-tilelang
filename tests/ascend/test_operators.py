"""Device checks for verified static groups, tails and precision boundaries."""

import pytest
import torch
import tilelang.testing
from tvm import tirx

from torch_tilelang import UnsupportedGraphError
from torch_tilelang.device import Schedule
from tests._ir import calls, nodes
from tests.ascend._programs import lower, single, source
from tests.ascend._targets import TARGETS, compile_kernel, runtime_targets


def reduction(op="sum", shape=(7, 128), dtype="float16", keepdims=False, dim=-1):
    x = torch.empty(shape, device="meta", dtype=getattr(torch, dtype))
    fn = {"sum": torch.sum, "max": torch.amax, "mean": torch.mean}[op]
    return single(lambda x: fn(x, dim, keepdims), (x,), Schedule(cores=31))


def gemm_program(m=64, n=64, k=64, dtype="bfloat16", transpose_b=False, bias=False, relu=False):
    def matmul(x, y):
        return torch.nn.functional.linear(x, y) if transpose_b else x @ y

    def affine(x, y, b):
        out = matmul(x, y) + b
        return out.relu() if relu else out

    left = torch.empty((m, k), dtype=getattr(torch, dtype), device="meta")
    right = left.new_empty((n, k) if transpose_b else (k, n))
    inputs = (left, right, left.new_empty((n,))) if bias else (left, right)
    return single(affine if bias else matmul, inputs, Schedule(cores=2))


@pytest.mark.parametrize("op", ["sum", "max", "mean"])
@pytest.mark.parametrize("keepdims", [False, True])
def test_last_axis_reduction_has_float32_accumulator(op, keepdims):
    kernel = reduction(op, keepdims=keepdims)
    name = "tl.warp_reduce_max" if op == "max" else "tl.warp_reduce_sum"
    (update,) = calls(kernel, name)
    assert str(update.args[0].dtype) == "float32"
    assert tuple(kernel.buffer_map[kernel.params[-1]].shape) == ((7, 1) if keepdims else (7,))
    assert sum(block.name_hint == "SIMT_VF" for block in nodes(kernel, tirx.SBlock)) == 1


@pytest.mark.parametrize("op", ["sum", "max", "mean"])
@pytest.mark.parametrize("target", TARGETS)
def test_last_axis_reduction_codegen(op, target):
    code = source(reduction(op), target)
    assert ("with pto.simt(" if target == "pto" else "asc_vf_call<") in code
    assert ("tl.redux_" if target == "pto" else "asc_reduce_") + ("max(" if op == "max" else "add(") in code


@pytest.mark.parametrize("shape,dim", [((64, 128), 0), ((5, 5, 5), 0), ((2, 5, 5, 5), 1)])
def test_unsupported_reduction_axis_is_not_misidentified(shape, dim):
    with pytest.raises(UnsupportedGraphError):
        reduction(shape=shape, dim=dim)


@pytest.mark.parametrize(
    "shape,dim,keepdim",
    [
        ((2, 7, 7), 1, False),
        ((2, 7, 7), 1, True),
        ((2, 7, 7), 2, False),
        ((2, 1, 7), 1, True),
        ((1, 7, 1), 1, False),
    ],
)
def test_reduction_rule_follows_input_axis(shape, dim, keepdim):
    sample = torch.empty(shape, device="meta")
    program = lower(lambda x: (x.sum(dim, keepdim), x.mean(dim, keepdim), x.amax(dim, keepdim)), (sample,))
    assert len(program.groups) == 3
    assert all(g.root.attrs == (dim, keepdim) for g in program.groups)
    assert all(g.root.spec.shape == shape[:dim] + (1,) * keepdim + shape[dim + 1 :] for g in program.groups)


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: x.permute(0, 2, 1).sum(1),
        lambda x: x[:, :3, :].sum(1),
        lambda x: torch.where(x < 0, x, x * x).sum(1),
        lambda x: x.transpose(1, 2).amax(-1),
    ],
)
def test_unverified_reduction_indexing_is_rejected(fn):
    with pytest.raises(UnsupportedGraphError):
        single(fn, (torch.empty((3, 7, 7), device="meta"),))


@pytest.mark.parametrize("op", ["sum", "mean", "max"])
def test_large_reduction_has_bounded_local_storage(op):
    scheduled = reduction(op, shape=(2, 32769), dtype="float32")
    allocations = [buf for block in nodes(scheduled, tirx.SBlock) for buf in block.alloc_buffers]
    assert all(int(dim) <= 32 for buf in allocations for dim in buf.shape)
    assert any(int(loop.extent) > 1 for loop in nodes(scheduled, tirx.For) if loop.kind == tirx.ForKind.SERIAL)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "shape,op,dim",
    [
        ((1, 2**31 - 1), "sum", -1),
        ((1, 2**31 - 1), "max", -1),
        ((2**31 - 1, 1), "sum", -1),
        ((1, 2**31 - 1, 1), "sum", 1),
        ((1, 2, 2**30 - 1), "max", 1),
        ((1, 2**30 - 1, 2), "mean", 1),
    ],
)
def test_large_reduction_codegen_at_int32_limit(shape, op, dim, target):
    # Rounding a row to whole chunks or the row count to whole core groups
    # can produce a loop domain larger than signed int32.
    scheduled = reduction(op, shape=shape, dtype="float32", dim=dim)
    assert source(scheduled, target)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("affine", [False, True])
def test_rmsnorm_codegen_at_int32_limit(affine, target):
    width = 2**31 - 1
    x = torch.empty((1, width), dtype=torch.float16, device="meta")
    if affine:
        kernel = single(lambda x, w: torch.nn.functional.rms_norm(x, (width,), w), (x, x.new_empty((width,))))
    else:
        kernel = single(lambda x: torch.nn.functional.rms_norm(x, (width,)), (x,))
    assert source(kernel, target)


def test_nearby_mean_scale_is_not_rewritten():
    sample = torch.empty((7, 128), device="meta")
    program = lower(lambda x: x.sum(-1) * 0.00781253, (sample,))
    (group,) = program.groups
    assert [v.op for v in group.nodes] == ["sum", "mul"]
    assert group.root.args[1] == 0.00781253


@pytest.mark.parametrize("transpose_b", [False, True], ids=["logical-nn", "logical-nt"])
def test_gemm_transposes_only_logical_nn_rhs(transpose_b):
    scheduled = gemm_program(m=32, n=64, k=16, transpose_b=transpose_b)
    assert scheduled is not None
    (gemm,) = calls(scheduled, "tl.tileop.gemm")
    assert int(gemm.args[4]) == 1
    copies = calls(scheduled, "tl.tileop.ascend_copy")
    transposed = [call for call in copies if call.annotations is not None and "transpose" in call.annotations]
    assert len(transposed) == (0 if transpose_b else 1)


@pytest.mark.parametrize("transpose_b", [False, True], ids=["logical-nn", "logical-nt"])
@pytest.mark.parametrize("m,n,k,expect_fill", [(32, 64, 16, False), (17, 19, 33, True)], ids=["aligned", "three-tails"])
@pytest.mark.parametrize("target", TARGETS)
def test_gemm_codegen(transpose_b, m, n, k, expect_fill, target):
    scheduled = gemm_program(m=m, n=n, k=k, transpose_b=transpose_b)
    artifact = tilelang.lower(scheduled, target=target)
    functions = artifact.device_mod.functions.values()
    assert any(calls(func, "tl.ascend_gemm_l1") for func in functions)
    assert any(calls(func, "tl.ascend_copy_matrix_cc_to_gm") for func in functions)
    assert any(calls(func, "tl.ascend_fill_l1") for func in functions) == expect_fill
    if target == "pto":
        assert "tl.PTOGemmL1Template(" in artifact.kernel_source
        assert "run_l1_tile(" in artifact.kernel_source
    else:
        assert "ascend_gemm_l1<" in artifact.kernel_source


@pytest.mark.parametrize("m,n,k", [(64, 64, 64), (17, 19, 33), (17, 1, 33)], ids=["aligned", "three-tails", "singleton-bias"])
def test_gemm_epilogue_keeps_accumulator_in_ub(m, n, k):
    scheduled = gemm_program(m=m, n=n, k=k, dtype="bfloat16", bias=True, relu=True)
    assert scheduled is not None
    assert len(scheduled.params) == 4
    assert str(scheduled.attrs["tl.graph_schedule"]) == "cube_epilogue"
    assert any(block.name_hint == "SIMT_VF" for block in nodes(scheduled, tirx.SBlock))
    # Only the original input, weight, bias and final output are global ABI
    # buffers; the accumulator handoff is an on-chip UB allocation.
    assert len(scheduled.buffer_map) == 4
    assert [tuple(map(int, scheduled.buffer_map[param].shape)) for param in scheduled.params] == [(m, k), (k, n), (n,), (m, n)]
    assert any(str(buffer.scope()) == "shared.dyn" for block in nodes(scheduled, tirx.SBlock) for buffer in block.alloc_buffers)


@pytest.mark.parametrize("target", TARGETS)
def test_gemm_epilogue_codegen(target):
    scheduled = gemm_program(dtype="bfloat16", bias=True, relu=True)
    source = tilelang.lower(scheduled, target=target).kernel_source
    if target == "pto":
        assert "tl.PTOGemmL1Template(" in source
        assert "pto.mte_l0c_ub(" in source
        assert "with pto.simt(" in source
    else:
        assert "asc_copy_l0c2ub" in source


@pytest.mark.parametrize("m,n", [(32, 64), (64, 32)], ids=["wide", "tall"])
@pytest.mark.pto
def test_pto_rectangular_gemm_epilogue_uses_nz_source_stride(m, n):
    scheduled = gemm_program(m=m, n=n, k=16, dtype="bfloat16", bias=True, relu=True)
    artifact = tilelang.lower(scheduled, target="pto")
    drains = [call for func in artifact.device_mod.functions.values() for call in calls(func, "tl.ascend_copy_matrix_cc_to_ub")]
    assert len(drains) == 1
    (drain,) = drains
    # NZ source panels span M rows; the ND destination row spans N columns.
    assert [int(value) for value in drain.args[3:7]] == [n, m, n, m]
    mte = next(line for line in artifact.kernel_source.splitlines() if "pto.mte_l0c_ub(" in line)
    assert f", {m}, {n}, {m}, {n}, 0, " in mte and 'layout="nz2nd"' in mte


@pytest.mark.parametrize("m,n,k", [(17, 64, 64), (64, 19, 64), (64, 64, 15), (1, 1, 1)])
def test_gemm_tail_preserves_logical_buffer_shapes(m, n, k):
    scheduled = gemm_program(m=m, n=n, k=k)
    assert scheduled is not None
    assert [tuple(map(int, scheduled.buffer_map[param].shape)) for param in scheduled.params] == [(m, k), (k, n), (m, n)]
    assert bool(calls(scheduled, "tl.tileop.gemm")) == (k > 1)


def test_gemm_accepts_float32_input_dtype():
    assert gemm_program(dtype="float32") is not None


@pytest.mark.parametrize("include_last", [False, True])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_embedding_bag_schedule_reads_offsets(include_last, dtype):
    def model(indices, weight, offsets):
        return torch.nn.functional.embedding_bag(indices, weight, offsets, mode="sum", include_last_offset=include_last)

    offsets = torch.tensor([0, 1, 1, 6] if include_last else [0, 1, 1])
    inputs = (torch.arange(6), torch.randn(10, 4, dtype=getattr(torch, dtype)), offsets)
    kernel = single(model, inputs)
    assert kernel.attrs["tl.graph_schedule"] == "embedding_bag"
    offset_data = kernel.buffer_map[kernel.params[2]].data
    assert any(load.buffer.data.same_as(offset_data) for load in nodes(kernel, tirx.BufferLoad))
    assert str(kernel.buffer_map[kernel.params[-1]].dtype) == dtype
    assert any(str(add.dtype) == "float32" for add in nodes(kernel, tirx.Add))


def test_singleton_reduction_materializes_a_fresh_result():
    kernel = reduction(shape=(2, 1, 7), dim=1, keepdims=True)
    assert kernel.attrs["tl.graph_schedule"] == "column_reduce"
    assert nodes(kernel, tirx.BufferStore)


def test_gemm_rejects_bias_shorter_than_result_row():
    a = torch.empty((17, 33), device="meta")
    b = a.new_empty((33, 19))
    with pytest.raises(UnsupportedGraphError):
        single(lambda x, y, bias: torch.addmm(bias, x, y), (a, b, a.new_empty((18,))))


@pytest.mark.parametrize("dtype,limit", [("float16", 2**30), ("bfloat16", 2**30), ("float32", 2**29)])
@pytest.mark.parametrize("wide_k,transpose_b", [(True, False), (False, False), (True, True), (False, True)])
def test_gemm_input_dma_stride_limit(dtype, limit, wide_k, transpose_b):
    for width in (limit - 1, limit):
        k, n = (width, 1) if wide_k else (1, width)
        # K=1 uses a SIMT outer product without a matrix DMA stride.
        if width < limit or k == 1:
            assert gemm_program(m=1, n=n, k=k, dtype=dtype, transpose_b=transpose_b)
        else:
            with pytest.raises(UnsupportedGraphError):
                gemm_program(m=1, n=n, k=k, dtype=dtype, transpose_b=transpose_b)


@pytest.mark.parametrize("n,k,nt", [(2, 2**29, False), (2, 2**29, True), (2**29, 2, False)])
def test_gemm_input_dma_overflow_declines_full_dispatch(n, k, nt):
    with pytest.raises(UnsupportedGraphError):
        gemm_program(m=2, n=n, k=k, dtype="float32", transpose_b=nt)


@pytest.mark.parametrize("batches", [(1, 3), (3, 1), (3, 4)])
def test_bmm_requires_matching_batches(batches):
    samples = tuple(torch.empty((batch, 16, 16), device="meta") for batch in batches)
    with pytest.raises(UnsupportedGraphError):
        single(lambda x, y: torch.bmm(x, y), samples)


def test_gemm_does_not_elide_visible_product():
    sample = torch.empty((16, 16), device="meta")

    def fn(x, y):
        product = x @ y
        return product, product.relu()

    program = lower(fn, (sample, sample))
    assert [g.root.op for g in program.groups] == ["mm", "relu"]


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("op,dtype", [("sum", "float16"), ("mean", "bfloat16"), ("max", "float32")])
def test_graph_reduction_numerics(op, dtype, target):
    scheduled = reduction(op, dtype=dtype)
    compiled = compile_kernel(scheduled, target)
    values = torch.randn((7, 128), dtype=getattr(torch, dtype), device="npu")
    if op == "max":
        values[0].fill_(-float("inf"))
        values[1, 3] = float("nan")
        values[2, 5] = float("inf")
    expected = {"sum": torch.sum, "mean": torch.mean, "max": torch.amax}[op](values, dim=-1)
    actual = compiled(values)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2, equal_nan=True)


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("transpose_b,bias", [(False, False), (True, False), (False, True)])
def test_graph_gemm_numerics(transpose_b, bias, target):
    scheduled = gemm_program(m=32, n=64, k=16, dtype="bfloat16", transpose_b=transpose_b, bias=bias, relu=bias)
    compiled = compile_kernel(scheduled, target)
    a = torch.randn((32, 16), dtype=torch.bfloat16, device="npu") * 0.125
    b = torch.randn((64, 16) if transpose_b else (16, 64), dtype=torch.bfloat16, device="npu") * 0.125
    expected = (a.float() @ (b.float().T if transpose_b else b.float())).to(torch.bfloat16)
    arguments = [a, b]
    if bias:
        offset = torch.randn((64,), dtype=torch.bfloat16, device="npu")
        expected = torch.relu(expected + offset)
        arguments.append(offset)
    actual = compiled(*arguments)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("transpose_b,fused", [(False, False), (True, True)], ids=["nn-fp16", "nt-bf16-bias-relu"])
def test_graph_gemm_tails_preserve_neighboring_storage(transpose_b, fused, target):
    m, n, k = 17, 19, 33
    dtype = torch.bfloat16 if fused else torch.float16
    scheduled = gemm_program(
        m=m,
        n=n,
        k=k,
        dtype="bfloat16" if fused else "float16",
        transpose_b=transpose_b,
        bias=fused,
        relu=fused,
    )
    compiled = compile_kernel(scheduled, target, out_idx=[])

    # Use exactly representable inputs so a lost or duplicated K tail is visible.
    a = ((torch.arange(m * k).reshape(m, k) % 17 - 8) / 8).to(dtype)
    b = ((torch.arange(k * n).reshape(k, n) % 23 - 11) / 8).to(dtype)
    expected = (a.float() @ b.float()).to(dtype)
    inputs = [a, b.T.contiguous() if transpose_b else b]
    if fused:
        bias = torch.linspace(-1, 1, n).to(dtype)
        expected = (expected.to(dtype) + bias).relu()
        inputs.append(bias)
    _assert_guarded_gemm(compiled, inputs, expected)


def _assert_guarded_gemm(compiled, inputs, expected):
    # Poison storage past each logical input and pass the original unpadded ABI.
    guard = 1024
    arguments = []
    for value in inputs:
        storage = torch.full((value.numel() + guard,), float("nan"), device="npu", dtype=value.dtype)
        view = storage[: value.numel()].view(value.shape)
        view.copy_(value)
        arguments.append(view)
    output = torch.full((guard + expected.numel() + guard,), -123.0, dtype=expected.dtype, device="npu")
    compiled(*arguments, output[guard:-guard].view(expected.shape))
    expected_storage = torch.full(output.shape, -123.0, dtype=expected.dtype)
    expected_storage[guard:-guard].view(expected.shape).copy_(expected)
    torch.testing.assert_close(output.cpu(), expected_storage, rtol=0, atol=0)


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("fused", [False, True], ids=["fp32", "bf16"])
def test_bmm_tails_preserve_neighboring_storage(fused, target):
    batch, m, k, n = 3, 17, 33, 19
    dtype = torch.bfloat16 if fused else torch.float32
    scheduled = single(
        lambda x, y: torch.bmm(x, y),
        (torch.empty((batch, m, k), dtype=dtype, device="meta"), torch.empty((batch, k, n), dtype=dtype, device="meta")),
        Schedule(cores=2),
    )
    assert scheduled.attrs["tl.graph_schedule"] == "cube"
    assert len(calls(scheduled, "tl.tileop.gemm")) == 1
    compiled = compile_kernel(scheduled, target, out_idx=[])
    a = ((torch.arange(batch * m * k).reshape(batch, m, k) % 17 - 8) / 8).to(torch.bfloat16)
    b = ((torch.arange(batch * k * n).reshape(batch, k, n) % 23 - 11) / 8).to(torch.bfloat16)
    expected = torch.bmm(a.float(), b.float())
    _assert_guarded_gemm(compiled, [a.to(dtype), b.to(dtype)], expected.to(dtype))


@tilelang.testing.requires_ascend
@runtime_targets
def test_graph_gemm_pipeline_and_tile_epochs_numerics(target):
    scheduled = gemm_program(m=128, n=192, k=256, dtype="bfloat16", bias=True, relu=True)
    compiled = compile_kernel(scheduled, target)
    a = torch.randn((128, 256), dtype=torch.bfloat16, device="npu") * 0.125
    b = torch.randn((256, 192), dtype=torch.bfloat16, device="npu") * 0.125
    bias = torch.randn((192,), dtype=torch.bfloat16, device="npu")
    expected = torch.relu((a.float() @ b.float()).to(torch.bfloat16) + bias)
    actual = compiled(a, b, bias)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    # Retaining the previous result also covers output/epoch reuse on a second
    # launch with changed inputs and fresh callee-allocated output storage.
    previous = actual.clone()
    again = compiled(a * 2, b, bias)
    torch.testing.assert_close(actual, previous, rtol=0, atol=0)
    torch.testing.assert_close(again, torch.relu((a.float() * 2 @ b.float()).to(torch.bfloat16) + bias), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize(
    "extent,columns,width,reads",
    [(2, 32, 4, 2), (8, 131, 1, 8), (9, 128, 2, 9), (31, 64, 2, 31), (32, 64, 2, 16), (33, 128, 4, 1), (4, 31, 1, 4)],
)
def test_column_reduction_dispatch(extent, columns, width, reads):
    scheduled = reduction(shape=(3, extent, columns), dim=1, dtype="float32")
    assert scheduled.attrs["tl.graph_schedule"] == "column_reduce"
    assert scheduled.attrs["tl.graph_vector_width"] == width
    loads = [load for load in nodes(scheduled, tirx.BufferLoad) if load.buffer.scope() == "global"]
    assert len(loads) == reads


@pytest.mark.parametrize("extent", [1025, 2048])
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_wide_column_reduction_keeps_vector_loads(extent, dtype):
    scheduled = reduction(shape=(32, extent, 512), dim=1, dtype=dtype)
    assert scheduled.attrs["tl.graph_schedule"] == "column_reduce"
    assert scheduled.attrs["tl.graph_vector_width"] == 2
    loads = [load for load in nodes(scheduled, tirx.BufferLoad) if load.buffer.scope() == "global"]
    assert loads and all(load.dtype == f"{dtype}x2" for load in loads)


@pytest.mark.parametrize("transpose_b", [False, True])
@pytest.mark.parametrize("k,n", [(1, 1), (127, 1), (128, 1), (16384, 1), (16385, 1), (256, 2)])
def test_single_column_gemm_dispatch(k, n, transpose_b):
    scheduled = gemm_program(m=3, n=n, k=k, dtype="float32", transpose_b=transpose_b)
    assert bool(calls(scheduled, "tl.tileop.gemm")) == (k > 1)
