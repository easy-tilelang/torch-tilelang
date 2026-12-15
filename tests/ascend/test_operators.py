"""Graph operator recognition, Ascend data paths, and numerical integration."""

from types import SimpleNamespace

import pytest
import tilelang
import tilelang.testing
from torch_tilelang import GraphConfig, fx_to_relax
from torch_tilelang.compat.tilelang import lower_for_source
from torch_tilelang.schedules.ascend.operators import try_schedule_gemm, try_schedule_reduction
from torch_tilelang.schedules.ascend.embedding_bag import try_schedule_embedding_bag
from torch_tilelang.schedules.ascend.concat import try_schedule_concat
from torch_tilelang.schedules.ascend.reshape import try_schedule_reshape
from torch_tilelang.schedules.ascend.schedule import UnsupportedScheduleError, schedule_primfunc
from tvm import te, tirx

from tests._ir import calls, nodes


_BACKENDS = [pytest.param("ascend", "tvm_ffi", id="ascendc"), pytest.param("pto", "pto", id="pto", marks=pytest.mark.pto)]
_TARGETS = ["ascend", pytest.param("pto", marks=pytest.mark.pto)]


def _compile(program, target, execution_backend, out_idx=-1):
    kernel = tilelang.compile(program, target=target, execution_backend=execution_backend, out_idx=out_idx)
    assert kernel.execution_backend == execution_backend
    if execution_backend == "pto":
        from tilelang.jit.adapter.pto import PTOKernelAdapter

        assert isinstance(kernel.adapter, PTOKernelAdapter)
    else:
        from tilelang.jit.adapter.tvm_ffi import TVMFFIKernelAdapter

        assert isinstance(kernel.adapter, TVMFFIKernelAdapter)
    return kernel


def reduction_program(op="sum", shape=(7, 128), dtype="float16", keepdims=False, dim=-1):
    source = te.placeholder(shape, dtype=dtype, name="input")
    dim %= len(shape)
    axis = te.reduce_axis((0, shape[dim]), name="k")
    out_shape = shape[:dim] + ((1,) if keepdims else ()) + shape[dim + 1:]

    def expression(*indices):
        index = (*indices[:dim], axis, *indices[dim + int(keepdims):])
        return (te.max if op == "max" else te.sum)(source[index], axis=axis)

    reduced = te.compute(out_shape, expression, name="reduced")
    output = (
        te.compute(out_shape, lambda *indices: reduced[indices] / tirx.const(shape[dim], dtype), name="mean") if op == "mean" else reduced
    )
    return te.create_prim_func([source, output])


def gemm_program(m=64, n=64, k=64, dtype="float16", out_dtype="float32", transpose_b=False, bias=False, relu=False, bias_width=None):
    source = te.placeholder((m, k), dtype=dtype, name="input")
    weight = te.placeholder((n, k) if transpose_b else (k, n), dtype=dtype, name="weight")
    axis = te.reduce_axis((0, k), name="k")
    product = te.compute(
        (m, n),
        lambda i, j: te.sum(
            source[i, axis].astype("float32") * (weight[j, axis] if transpose_b else weight[axis, j]).astype("float32"), axis=axis
        ),
        name="matmul",
    )
    inputs = [source, weight]
    output = product
    if out_dtype != "float32":
        output = te.compute((m, n), lambda i, j: output[i, j].astype(out_dtype), name="cast")
    if bias:
        weight_bias = te.placeholder((n if bias_width is None else bias_width,), dtype=out_dtype, name="bias")
        inputs.append(weight_bias)
        before_bias = output
        output = te.compute((m, n), lambda i, j: before_bias[i, j] + weight_bias[j], name="add")
    if relu:
        before_relu = output
        output = te.compute((m, n), lambda i, j: te.max(before_relu[i, j], tirx.const(0, out_dtype)), name="relu")
    return te.create_prim_func([*inputs, output])


def _bmm_program(m=16, n=16, k=16, *, fused=False, fixed_batch=None):
    source = te.placeholder((3, m, k), dtype="bfloat16", name="input")
    weight = te.placeholder((3, k, n), dtype="bfloat16", name="weight")
    axis = te.reduce_axis((0, k), name="k")

    def dot(batch, i, j):
        a = source[0 if fixed_batch == "lhs" else batch, i, axis]
        b = weight[0 if fixed_batch == "rhs" else batch, axis, j]
        return te.sum(a.astype("float32") * b.astype("float32"), axis=axis)

    product = te.compute((3, m, n), dot, name="matmul")
    output = product
    if fused:
        output = te.compute(product.shape, lambda b, i, j: product[0 if fixed_batch == "cast" else b, i, j].astype("bfloat16"), name="cast")
    return te.create_prim_func([source, weight, output])


@pytest.mark.parametrize("op", ["sum", "max", "mean"])
@pytest.mark.parametrize("keepdims", [False, True])
def test_last_axis_reduction_has_float32_epoch(op, keepdims):
    scheduled = try_schedule_reduction(reduction_program(op, keepdims=keepdims))
    assert scheduled is not None
    assert calls(scheduled, "tl.reducer_update")
    assert calls(scheduled, "tl.tileop.finalize_reducer_v2")
    updates = calls(scheduled, "tl.reducer_update")
    assert all(str(call.args[1].dtype) == "float32" for call in updates)
    assert any(block.name_hint == "SIMT_VF" for block in nodes(scheduled, tirx.SBlock))
    assert not any(axis.iter_type == tirx.IterVar.CommReduce for block in nodes(scheduled, tirx.SBlock) for axis in block.iter_vars)


@pytest.mark.parametrize("op", ["sum", "max", "mean"])
@pytest.mark.parametrize("target", _TARGETS)
def test_last_axis_reduction_codegen(op, target):
    scheduled = try_schedule_reduction(reduction_program(op))
    source = lower_for_source(scheduled, GraphConfig(target=target)).kernel_source

    if target == "pto":
        assert "with pto.simt(" in source
        assert f"tl.simt_allreduce_{'max' if op == 'max' else 'sum'}" in source
    else:
        assert "__simt_vf__" in source
        assert "asc_vf_call" in source


@pytest.mark.parametrize("shape,dim", [((64, 128), 0), ((5, 5, 5), 0), ((2, 5, 5, 5), 1)])
def test_unsupported_reduction_axis_is_not_misidentified(shape, dim):
    assert try_schedule_reduction(reduction_program(shape=shape, dim=dim)) is None


@pytest.mark.parametrize(
    "shape,dim,keepdim",
    [((2, 7, 7), 1, False), ((2, 7, 7), 1, True), ((2, 7, 7), 2, False), ((2, 1, 7), 1, True), ((1, 7, 1), 1, False)],
)
def test_reduction_rule_follows_legalized_input_indices(shape, dim, keepdim):
    import torch

    gm = torch.fx.symbolic_trace(lambda x: (x.sum(dim, keepdim), x.mean(dim, keepdim), x.amax(dim, keepdim)))
    mod = fx_to_relax(gm, (torch.empty(shape, device="meta"),))
    rules = set()
    for func in mod.functions.values():
        if isinstance(func, tirx.PrimFunc):
            scheduled = try_schedule_reduction(func)
            assert scheduled is not None
            rules.add(str(scheduled.attrs["tl.graph_schedule"]))
    prefix = "middle_axis_" if dim == 1 else "last_axis_"
    # Legalization simplifies division by one in a singleton mean.
    ops = ("sum", "max") if shape[dim] == 1 else ("sum", "mean", "max")
    assert rules == {prefix + op for op in ops}


@pytest.mark.parametrize("transpose_input", [False, True], ids=["output", "input"])
def test_middle_axis_reduction_rejects_permuted_spatial_indices(transpose_input):
    source = te.placeholder((5, 5, 5), dtype="float32")
    axis = te.reduce_axis((0, 5), "m")
    reduced = te.compute((5, 5), lambda b, n: te.sum(source[n, axis, b] if transpose_input else source[b, axis, n], axis=axis))
    output = reduced if transpose_input else te.compute((5, 5), lambda b, n: reduced[n, b] / 5)
    assert try_schedule_reduction(te.create_prim_func([source, output])) is None


def test_middle_axis_reduction_requires_complete_axis():
    source = te.placeholder((2, 7, 5), dtype="float32")
    axis = te.reduce_axis((0, 6), "m")
    output = te.compute((2, 5), lambda b, n: te.sum(source[b, axis, n], axis=axis))
    assert try_schedule_reduction(te.create_prim_func([source, output])) is None


def test_middle_axis_reduction_rejects_repeated_updates():
    program = reduction_program(shape=(2, 7, 5), dim=1)
    reduction = next(node for node in nodes(program, tirx.SBlockRealize) if node.block.init is not None)

    def repeat(node):
        if node.same_as(reduction):
            return tirx.For(tirx.Var("duplicate", "int32"), 0, 2, tirx.ForKind.SERIAL, node)

    body = tirx.stmt_functor.ir_transform(program.body, None, repeat, ["tirx.SBlockRealize"])
    assert try_schedule_reduction(program.with_body(body)) is None


@pytest.mark.parametrize("op", ["sum", "mean", "max"])
def test_large_reduction_schedules_bounded_parallel_loops(op):
    width = 32769
    scheduled = try_schedule_reduction(reduction_program(op, shape=(2, width), dtype="float32"))
    assert scheduled is not None
    extents = [int(loop.extent) for loop in nodes(scheduled, tirx.For) if loop.kind == tirx.ForKind.PARALLEL]
    assert extents and max(extents) <= 16384


@pytest.mark.parametrize("target", _TARGETS)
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
    config = GraphConfig(target=target, num_cores=31)
    scheduled = try_schedule_reduction(reduction_program(op, shape=shape, dtype="float32", dim=dim), config)
    assert scheduled is not None
    assert scheduled.attrs["tl.graph_schedule"] == ("middle_axis_" if dim == 1 else "last_axis_") + op
    assert lower_for_source(scheduled, config).kernel_source


@pytest.mark.parametrize("target", _TARGETS)
@pytest.mark.parametrize("affine", [False, True])
def test_rmsnorm_codegen_at_int32_limit(affine, target):
    import torch

    width = 2**31 - 1
    x = torch.empty((1, width), dtype=torch.float16, device="meta")
    model = torch.nn.RMSNorm(width, elementwise_affine=affine, device="meta").requires_grad_(False)
    # Export lifts the optional module weight into the FX graph inputs.
    gm = torch.export.export(model, (x,)).graph_module
    mod = fx_to_relax(gm, (*model.parameters(), x))

    config = GraphConfig(target=target)
    rules = set()
    for symbol, func in mod.functions.items():
        if isinstance(func, tirx.PrimFunc):
            scheduled = schedule_primfunc(func.with_attr("global_symbol", symbol.name_hint), config)
            assert lower_for_source(scheduled, config).kernel_source
            rules.add(scheduled.attrs.get("tl.graph_schedule"))
    assert "last_axis_mean" in rules


@pytest.mark.parametrize("kind", ["reduction", "gemm"])
def test_partial_iteration_domain_uses_fallback(kind):
    program = reduction_program() if kind == "reduction" else gemm_program()
    inner = nodes(program, tirx.For)[0]

    def shorten(node):
        if isinstance(node, tirx.For) and node.same_as(inner):
            return tirx.For(node.loop_var, node.min, node.extent // 2, node.kind, node.body)

    partial = program.with_body(tirx.stmt_functor.ir_transform(program.body, None, shorten))
    schedule = try_schedule_reduction if kind == "reduction" else try_schedule_gemm
    assert schedule(partial) is None


@pytest.mark.parametrize("kind", ["elementwise", "reduction", "gemm"])
@pytest.mark.parametrize("access", ["load", "store"])
def test_schedule_rejects_predicated_buffer_access(kind, access):
    if kind == "elementwise":
        source = te.placeholder((16, 16), "float32")
        added = te.compute(source.shape, lambda i, j: source[i, j] + 1)
        program = te.create_prim_func([source, added])
    else:
        program = reduction_program() if kind == "reduction" else gemm_program()
    schedule_primfunc(program)
    source, output = (program.buffer_map[program.params[i]] for i in (0, -1))

    def predicate(node):
        if access == "load" and isinstance(node, tirx.BufferLoad) and node.buffer.same_as(source):
            return tirx.BufferLoad(node.buffer, node.indices, node.indices[0] < 3)
        if (access == "store" and isinstance(node, tirx.BufferStore) and node.buffer.same_as(output)
                and not isinstance(node.value, tirx.FloatImm)):
            return tirx.BufferStore(node.buffer, node.value, node.indices, node.indices[0] < 3)

    body = tirx.stmt_functor.ir_transform(program.body, None, predicate)
    with pytest.raises(UnsupportedScheduleError, match="Predicated buffer"):
        schedule_primfunc(program.with_body(body))


def test_nearby_mean_scale_is_not_rewritten():
    source = te.placeholder((7, 128), dtype="float32")
    axis = te.reduce_axis((0, 128), "k")
    reduced = te.compute((7,), lambda i: te.sum(source[i, axis], axis=axis))
    output = te.compute((7,), lambda i: reduced[i] * tirx.const(1.0005 / 128, "float32"))
    assert try_schedule_reduction(te.create_prim_func([source, output])) is None


@pytest.mark.parametrize("transpose_b", [False, True], ids=["logical-nn", "logical-nt"])
def test_gemm_transposes_only_logical_nn_rhs(transpose_b):
    scheduled = try_schedule_gemm(gemm_program(m=32, n=64, k=16, transpose_b=transpose_b))
    assert scheduled is not None
    (gemm,) = calls(scheduled, "tl.tileop.gemm")
    assert int(gemm.args[4]) == 1
    copies = calls(scheduled, "tl.tileop.ascend_copy")
    transposed = [call for call in copies if call.annotations is not None and "transpose" in call.annotations]
    assert len(transposed) == (0 if transpose_b else 1)


@pytest.mark.parametrize("transpose_b", [False, True], ids=["logical-nn", "logical-nt"])
@pytest.mark.parametrize("m,n,k,expect_fill", [(32, 64, 16, False), (17, 19, 33, True)], ids=["aligned", "three-tails"])
@pytest.mark.parametrize("target", _TARGETS)
def test_gemm_codegen(transpose_b, m, n, k, expect_fill, target):
    scheduled = try_schedule_gemm(gemm_program(m=m, n=n, k=k, transpose_b=transpose_b))
    artifact = lower_for_source(scheduled, GraphConfig(target=target))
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
    scheduled = try_schedule_gemm(gemm_program(m=m, n=n, k=k, dtype="bfloat16", out_dtype="bfloat16", bias=True, relu=True))
    assert scheduled is not None
    assert len(scheduled.params) == 4
    assert str(scheduled.attrs["tl.graph_schedule"]) == "gemm_epilogue"
    assert any(block.name_hint == "SIMT_VF" for block in nodes(scheduled, tirx.SBlock))
    # Only the original input, weight, bias and final output are global ABI
    # buffers; the accumulator handoff is an on-chip UB allocation.
    assert len(scheduled.buffer_map) == 4
    assert [tuple(map(int, scheduled.buffer_map[param].shape)) for param in scheduled.params] == [(m, k), (k, n), (n,), (m, n)]
    assert any(str(buffer.scope()) == "shared.dyn" for block in nodes(scheduled, tirx.SBlock) for buffer in block.alloc_buffers)


@pytest.mark.parametrize("target", _TARGETS)
def test_gemm_epilogue_codegen(target):
    scheduled = try_schedule_gemm(gemm_program(dtype="bfloat16", out_dtype="bfloat16", bias=True, relu=True))
    source = lower_for_source(scheduled, GraphConfig(target=target)).kernel_source
    if target == "pto":
        assert "tl.PTOGemmL1Template(" in source
        assert "pto.mte_l0c_ub(" in source
        assert "with pto.simt(" in source
    else:
        assert "asc_copy_l0c2ub" in source


@pytest.mark.parametrize("m,n", [(32, 64), (64, 32)], ids=["wide", "tall"])
@pytest.mark.pto
def test_pto_rectangular_gemm_epilogue_uses_nz_source_stride(m, n):
    scheduled = try_schedule_gemm(gemm_program(m=m, n=n, k=16, dtype="bfloat16", out_dtype="bfloat16", bias=True, relu=True))
    artifact = lower_for_source(scheduled, GraphConfig(target="pto"))
    drains = [call for func in artifact.device_mod.functions.values() for call in calls(func, "tl.ascend_copy_matrix_cc_to_ub")]
    assert len(drains) == 1
    (drain,) = drains
    # NZ source panels span M rows; the ND destination row spans N columns.
    assert [int(value) for value in drain.args[3:7]] == [n, m, n, m]
    mte = next(line for line in artifact.kernel_source.splitlines() if "pto.mte_l0c_ub(" in line)
    assert f', {m}, {n}, {m}, {n}, 0, layout="nz2nd")' in mte


@pytest.mark.parametrize("m,n,k", [(17, 64, 64), (64, 19, 64), (64, 64, 15), (1, 1, 1)])
def test_gemm_tail_preserves_logical_buffer_shapes(m, n, k):
    scheduled = try_schedule_gemm(gemm_program(m=m, n=n, k=k))
    assert scheduled is not None
    assert [tuple(map(int, scheduled.buffer_map[param].shape)) for param in scheduled.params] == [(m, k), (k, n), (m, n)]
    assert calls(scheduled, "tl.tileop.gemm")


def test_gemm_accepts_float32_input_dtype():
    assert try_schedule_gemm(gemm_program(dtype="float32")) is not None


@pytest.mark.parametrize("include_last", [False, True])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_embedding_bag_schedule_reads_offsets(include_last, dtype):
    import torch

    def model(indices, weight, offsets):
        return torch.nn.functional.embedding_bag(indices, weight, offsets, mode="sum", include_last_offset=include_last)

    offsets = torch.tensor([0, 1, 1, 6] if include_last else [0, 1, 1])
    inputs = (torch.arange(6), torch.randn(10, 4, dtype=getattr(torch, dtype)), offsets)
    func = fx_to_relax(torch.fx.symbolic_trace(model), inputs)["embedding_bag"]
    scheduled = try_schedule_embedding_bag(func)
    assert scheduled is not None
    assert scheduled.attrs["tl.graph_schedule"] == "embedding_bag"
    for program in (func, scheduled):
        update, = (s for s in nodes(program, tirx.BufferStore) if isinstance(s.value, tirx.Add))
        assert str(update.buffer.dtype) == "float32"
        assert str(program.buffer_map[program.params[-1]].dtype) == dtype


@pytest.mark.parametrize("num_offsets", [3, 4])
def test_fixed_length_reduction_is_not_a_variable_length_bag(num_offsets):
    indices = te.placeholder((6,), "int64")
    offsets = te.placeholder((num_offsets,), "int64")
    weight = te.placeholder((10, 4), "float32")

    def bags(i, d):
        bag = te.reduce_axis((0, 2), "bag")
        return te.sum(weight[indices[offsets[i] + bag], d], axis=bag)

    output = te.compute((3, 4), bags)
    func = te.create_prim_func([indices, offsets, weight, output])
    assert try_schedule_embedding_bag(func) is None


def test_concat_and_reshape_skip_reduction_blocks():
    x = te.placeholder((2, 1, 7), "float32")

    def reduce_middle(b, c, d):
        k = te.reduce_axis((0, 1), "k")
        return te.sum(x[b, k, d], axis=k)

    output = te.compute((2, 1, 7), reduce_middle)
    func = te.create_prim_func([x, output])
    assert try_schedule_concat(func) is None
    assert try_schedule_reshape(func) is None
    assert try_schedule_reduction(func) is not None


def test_gemm_rejects_bias_shorter_than_result_row():
    assert try_schedule_gemm(gemm_program(m=17, n=19, k=33, bias=True, bias_width=18)) is None


@pytest.mark.parametrize("dtype,limit", [("float16", 2**30), ("bfloat16", 2**30), ("float32", 2**29)])
@pytest.mark.parametrize("wide_k,transpose_b", [(True, False), (False, False), (True, True), (False, True)])
def test_gemm_input_dma_stride_limit(dtype, limit, wide_k, transpose_b):
    # At M=1 the element counts fit even when a row first reaches 2**31 bytes.
    for width in (limit - 1, limit):
        k, n = (width, 1) if wide_k else (1, width)
        program = gemm_program(m=1, n=n, k=k, dtype=dtype, transpose_b=transpose_b)
        # For NT, increasing N only adds rows to B. Its physical width stays K.
        fits = width < limit or (transpose_b and not wide_k)
        assert (try_schedule_gemm(program) is not None) == fits


@pytest.mark.parametrize("n,k,nt", [(2, 2**29, False), (2, 2**29, True), (2**29, 2, False)])
def test_gemm_input_dma_overflow_declines_full_dispatch(n, k, nt):
    program = gemm_program(m=2, n=n, k=k, dtype="float32", transpose_b=nt)
    with pytest.raises(UnsupportedScheduleError):
        schedule_primfunc(program)


def test_gemm_requires_bounded_dma_only_for_cube_tails(monkeypatch):
    get_global_func = tilelang.tvm.get_global_func

    def without_padding(name, *args, **kwargs):
        if name == "tl.transform.AscendInsertOOBPadding":
            return None
        return get_global_func(name, *args, **kwargs)

    monkeypatch.setattr(tilelang.tvm, "get_global_func", without_padding)
    matvec = dict(m=3, n=1, k=257, dtype="float32")
    assert calls(schedule_primfunc(gemm_program(**matvec)), "tl.reducer_update")
    # A fused bias keeps the same single-column shape on the Cube path.
    for program in (gemm_program(**matvec, bias=True), gemm_program(m=17), _bmm_program(m=17)):
        with pytest.raises(UnsupportedScheduleError, match="AscendInsertOOBPadding"):
            schedule_primfunc(program)
    assert try_schedule_gemm(gemm_program()) is not None
    # The batch count is three. Only matrix axes need padding.
    assert try_schedule_gemm(_bmm_program()) is not None


@pytest.mark.parametrize("fixed_batch", ["lhs", "rhs", "cast"])
def test_bmm_requires_matching_batch_indices(fixed_batch):
    assert try_schedule_gemm(_bmm_program(fused=True, fixed_batch=fixed_batch)) is None


def test_gemm_rejects_narrowed_products():
    source = te.placeholder((16, 16), dtype="float16")
    weight = te.placeholder((16, 16), dtype="float16")
    axis = te.reduce_axis((0, 16), "k")
    output = te.compute(
        (16, 16),
        lambda i, j: te.sum(
            (source[i, axis].astype("float32") * weight[axis, j].astype("float32")).astype("float16").astype("float32"), axis=axis
        ),
    )
    # Cube fp32 accumulation must not erase an explicitly requested rounding
    # of each product to fp16 before it is accumulated.
    assert try_schedule_gemm(te.create_prim_func([source, weight, output])) is None


def test_gemm_rejects_externally_visible_accumulator():
    source = te.placeholder((16, 16), dtype="float16")
    weight = te.placeholder((16, 16), dtype="float16")
    axis = te.reduce_axis((0, 16), "k")
    product = te.compute((16, 16), lambda i, j: te.sum(source[i, axis].astype("float32") * weight[axis, j].astype("float32"), axis=axis))
    output = te.compute((16, 16), lambda i, j: te.max(product[i, j], tirx.const(0, "float32")))
    # A FuseTIR group with both a producer result and its epilogue returned has
    # two output ABI buffers. Replacing the producer with only an UB handoff
    # would lose the externally visible result.
    assert try_schedule_gemm(te.create_prim_func([source, weight, product, output])) is None


def test_bad_schedule_configuration_is_diagnostic():
    with pytest.raises(ValueError, match="num_cores"):
        try_schedule_reduction(reduction_program(), SimpleNamespace(num_cores=0))


@pytest.mark.parametrize("kind", ["elementwise", "reduction", "gemm"])
def test_dispatch_preserves_configuration_error_from_matching_rule(kind):
    if kind == "elementwise":
        x = te.placeholder((16,), dtype="float32")
        y = te.compute(x.shape, lambda i: x[i] + 1)
        program = te.create_prim_func([x, y])
    else:
        program = reduction_program() if kind == "reduction" else gemm_program()
    with pytest.raises(ValueError, match="1024") as error:
        schedule_primfunc(program, GraphConfig(threads=1025))
    assert not isinstance(error.value, UnsupportedScheduleError)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize("op,dtype", [("sum", "float16"), ("mean", "bfloat16"), ("max", "float32")])
def test_graph_reduction_numerics(op, dtype, target, execution_backend):
    import torch

    scheduled = try_schedule_reduction(reduction_program(op, dtype=dtype))
    compiled = _compile(scheduled, target, execution_backend)
    values = torch.randn((7, 128), dtype=getattr(torch, dtype), device="npu")
    if op == "max":
        values[0].fill_(-float("inf"))
        values[1, 3] = float("nan")
        values[2, 5] = float("inf")
    expected = {"sum": torch.sum, "mean": torch.mean, "max": torch.amax}[op](values, dim=-1)
    actual = compiled(values)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2, equal_nan=True)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize("transpose_b,bias", [(False, False), (True, False), (False, True)])
def test_graph_gemm_numerics(transpose_b, bias, target, execution_backend):
    import torch

    program = gemm_program(m=32, n=64, k=16, dtype="bfloat16", out_dtype="bfloat16", transpose_b=transpose_b, bias=bias, relu=bias)
    scheduled = try_schedule_gemm(program)
    compiled = _compile(scheduled, target, execution_backend)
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
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize("transpose_b,fused", [(False, False), (True, True)], ids=["nn-fp32", "nt-bf16-bias-relu"])
def test_graph_gemm_tails_preserve_neighboring_storage(transpose_b, fused, target, execution_backend):
    import torch

    m, n, k = 17, 19, 33
    dtype = torch.bfloat16 if fused else torch.float16
    program = gemm_program(
        m=m,
        n=n,
        k=k,
        dtype="bfloat16" if fused else "float16",
        out_dtype="bfloat16" if fused else "float32",
        transpose_b=transpose_b,
        bias=fused,
        relu=fused,
    )
    scheduled = try_schedule_gemm(program, SimpleNamespace(num_cores=2))
    compiled = _compile(scheduled, target, execution_backend, out_idx=[])

    # Use exactly representable inputs so a lost or duplicated K tail is visible.
    a = ((torch.arange(m * k).reshape(m, k) % 17 - 8) / 8).to(dtype)
    b = ((torch.arange(k * n).reshape(k, n) % 23 - 11) / 8).to(dtype)
    expected = a.float() @ b.float()
    inputs = [a, b.T.contiguous() if transpose_b else b]
    if fused:
        bias = torch.linspace(-1, 1, n).to(dtype)
        expected = (expected.to(dtype) + bias).relu()
        inputs.append(bias)
    _assert_guarded_gemm(compiled, inputs, expected)


def _assert_guarded_gemm(compiled, inputs, expected):
    import torch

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
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize("fused", [False, True], ids=["fp32", "fused-bf16-cast"])
def test_bmm_tails_preserve_neighboring_storage(fused, target, execution_backend):
    import torch

    batch, m, k, n = 3, 17, 33, 19
    program = _bmm_program(m=m, k=k, n=n, fused=fused)
    scheduled = try_schedule_gemm(program, SimpleNamespace(num_cores=2))
    assert scheduled.attrs["tl.graph_schedule"] == "batched_gemm"
    assert len(calls(scheduled, "tl.tileop.gemm")) == 1
    compiled = _compile(scheduled, target, execution_backend, out_idx=[])
    a = ((torch.arange(batch * m * k).reshape(batch, m, k) % 17 - 8) / 8).to(torch.bfloat16)
    b = ((torch.arange(batch * k * n).reshape(batch, k, n) % 23 - 11) / 8).to(torch.bfloat16)
    expected = torch.bmm(a.float(), b.float())
    _assert_guarded_gemm(compiled, [a, b], expected.bfloat16() if fused else expected)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
def test_graph_gemm_pipeline_and_tile_epochs_numerics(target, execution_backend):
    import torch

    program = gemm_program(m=128, n=192, k=256, dtype="bfloat16", out_dtype="bfloat16", bias=True, relu=True)
    scheduled = try_schedule_gemm(program, SimpleNamespace(num_cores=2))
    compiled = _compile(scheduled, target, execution_backend)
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


@pytest.mark.parametrize("extent,columns,local", [(2, 32, True), (8, 131, True), (9, 128, False), (4, 31, False)])
def test_column_reduction_dispatch(extent, columns, local):
    scheduled = try_schedule_reduction(reduction_program(shape=(3, extent, columns), dim=1, dtype="float32"))
    assert scheduled is not None
    assert bool(calls(scheduled, "tl.reducer_update")) != local


@pytest.mark.parametrize("transpose_b", [False, True])
@pytest.mark.parametrize("k,n,vector", [(127, 1, False), (128, 1, True), (16384, 1, True), (16385, 1, False), (256, 2, False)])
def test_single_column_gemm_dispatch(k, n, vector, transpose_b):
    scheduled = try_schedule_gemm(gemm_program(m=3, n=n, k=k, dtype="float32", transpose_b=transpose_b))
    assert scheduled is not None
    assert bool(calls(scheduled, "tl.reducer_update")) == vector
    assert bool(calls(scheduled, "tl.tileop.gemm")) != vector
