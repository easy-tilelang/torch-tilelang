"""Hardware-free tests for graph conversion, allocation, partitioning and fallback.

The injected compiler below replaces device kernels only. Tests still exercise
the real FX importer, Relax legalization, call_tir ABI and Torch graph executor.
Native Ascend compilation and stream integration have separate NPU coverage.
"""

from __future__ import annotations

import importlib
import operator
import weakref
from types import SimpleNamespace

import pytest
import torch

from torch_tilelang import GraphConfig, build_runner, fx_to_relax, make_backend
from torch_tilelang.frontend import UnsupportedGraphError, validate_inputs
from tvm import relax, tirx


def _cpu_kernel_compiler(func, _config):
    name = str(func.attrs["global_symbol"]).removeprefix("tir_")
    constants = []
    tirx.stmt_functor.post_order_visit(
        func.body, lambda node: constants.append(float(node.value)) if isinstance(node, tirx.FloatImm) else None
    )

    def kernel(*args):
        inputs, output = args[:-1], args[-1]
        if name.startswith("add"):
            value = inputs[0] + inputs[1] if len(inputs) > 1 else inputs[0] + constants[0]
        elif name.startswith("multiply"):
            value = inputs[0] * inputs[1] if len(inputs) > 1 else inputs[0] * (constants[0] if constants else inputs[0])
        elif name.startswith("square"):
            value = inputs[0].square()
        elif name.startswith("subtract"):
            value = inputs[0] - inputs[1] if len(inputs) > 1 else inputs[0] - constants[0]
        elif name.startswith("divide"):
            value = inputs[0] / inputs[1] if len(inputs) > 1 else inputs[0] / constants[0]
        elif name.startswith("relu"):
            value = torch.relu(inputs[0])
        elif name.startswith("negative"):
            value = torch.neg(inputs[0])
        elif name.startswith("concatenate"):
            dim = next((i for i, size in enumerate(output.shape) if size != inputs[0].shape[i]), 0)
            value = torch.cat(inputs, dim=dim)
        elif name.startswith(("astype", "cast")):
            value = inputs[0].to(output.dtype)
        elif name.startswith("matmul"):
            value = inputs[0].float() @ inputs[1].float()
        elif name.startswith("sum"):
            value = inputs[0].sum(-1).reshape(output.shape)
        elif name.startswith("mean"):
            value = inputs[0].mean(-1).reshape(output.shape)
        elif name.startswith("max"):
            value = inputs[0].amax(-1).reshape(output.shape)
        elif name.startswith("exp"):
            value = inputs[0].exp()
        elif name.startswith("rsqrt"):
            value = inputs[0].rsqrt()
        else:
            raise AssertionError(f"CPU test compiler has no implementation for {name}")
        output.copy_(value)

    return kernel


def _cpu_backend(monkeypatch, *, config=None, compiler=_cpu_kernel_compiler):
    backend = importlib.import_module("torch_tilelang.backend")
    _require_native_ascend(config)
    monkeypatch.setattr(backend, "validate_inputs", lambda inputs, **options: validate_inputs(inputs, require_npu=False, **options))
    monkeypatch.setattr(backend, "build_runner", lambda mod, cfg, **kw: build_runner(mod, cfg, kernel_compiler=compiler, **kw))
    return make_backend(config)


def _require_native_ascend(config=None):
    backend = importlib.import_module("torch_tilelang.backend")
    try:
        backend._require_ascend_backend(config)
    except UnsupportedGraphError:
        pytest.skip("This backend test needs an Ascend-enabled TileLang build, but does not need an NPU")


@pytest.mark.parametrize(
    ("target", "execution", "target_backend", "execution_backend"),
    [
        (GraphConfig().target, "auto", "ascend", "tvm_ffi"),
        ("ascend", "auto", "ascend", "tvm_ffi"),
        ("ascend", "tvm_ffi", "ascend", "tvm_ffi"),
        ("pto", "auto", "pto", "pto"),
        ("pto", "pto", "pto", "pto"),
        (GraphConfig().target, "pto", "pto", "pto"),
        ('{"kind": "ascend", "keys": ["pto", "ascend"], "mcpu": "dav-3510"}', "auto", "pto", "pto"),
    ],
)
def test_backend_resolves_target_and_execution_together(monkeypatch, target, execution, target_backend, execution_backend):
    from torch_tilelang.runtime import _resolve_graph_context

    config = GraphConfig(target=target, execution_backend=execution, tile_size=256)
    seen = []

    def compile_kernel(func, normalized):
        seen.append(normalized)
        kernel = _cpu_kernel_compiler(func, normalized)
        kernel.backend_context = _resolve_graph_context(normalized)
        return kernel

    backend = _cpu_backend(monkeypatch, config=config, compiler=compile_kernel)
    gm = torch.fx.symbolic_trace(lambda x, y: torch.relu(x + y))
    x, y = torch.randn(2, 4), torch.randn(2, 4)
    run = backend(gm, (x, y))
    torch.testing.assert_close(run(x, y), gm(x, y))
    status = run.graph_report.partitions[0]
    assert status.compiled
    assert status.target_backend == target_backend
    assert status.execution_backend == execution_backend
    assert all(item.execution_backend == execution_backend and item.tile_size == 256 for item in seen)
    for item in seen:
        context = _resolve_graph_context(item)
        assert context.target.kind.name == "ascend"
        assert context.module.name == target_backend
        assert ("pto" in context.target.keys) == (target_backend == "pto")
    # Normalization is local to the graph; user configuration is immutable.
    assert config.target == target
    assert config.execution_backend == execution


def test_graph_execution_defaults_preserve_plain_ascend():
    from torch_tilelang.runtime import _resolve_graph_context

    config = GraphConfig()
    _require_native_ascend(config)
    context = _resolve_graph_context(config)
    assert config.execution_backend == "auto"
    assert context.module.name == "ascend"
    assert context.execution_backend.name == "tvm_ffi"
    assert context.target.attrs["mcpu"] == "dav-3510"


def test_pto_alias_is_normalized_before_constructing_a_target(monkeypatch):
    from tvm.target import Target
    from torch_tilelang.runtime import _resolve_graph_context

    config = GraphConfig(target="pto")
    _require_native_ascend(config)
    original = Target.__init__

    def construct(self, target, *args, **kwargs):
        assert target != "pto", "PTO is a variant alias, not a TVM target kind"
        return original(self, target, *args, **kwargs)

    monkeypatch.setattr(Target, "__init__", construct)
    context = _resolve_graph_context(config)
    assert context.module.name == "pto"


def test_pto_target_rejects_tvm_ffi_pairing_before_graph_compilation():
    _require_native_ascend(GraphConfig(target="pto"))
    gm = torch.fx.symbolic_trace(lambda x, y: x + y)
    config = GraphConfig(target="pto", execution_backend="tvm_ffi")
    with pytest.raises(ValueError, match="Invalid execution backend.*tvm_ffi"):
        make_backend(config)(gm, (torch.randn(2, 4), torch.randn(2, 4)))


@pytest.mark.parametrize(
    ("target", "execution", "missing_codegen", "other_target"),
    [
        ("ascend", "tvm_ffi", "target.build.tilelang_ascend", "pto"),
        ("pto", "pto", "target.build.tilelang_pto_without_compile", "ascend"),
    ],
)
def test_codegen_availability_checks_only_the_selected_variant(monkeypatch, target, execution, missing_codegen, other_target):
    from tilelang import tvm
    from torch_tilelang.runtime import _resolve_graph_context

    config = GraphConfig(target=target, execution_backend=execution)
    other_config = GraphConfig(target=other_target)
    _require_native_ascend(config)
    _require_native_ascend(other_config)
    original = tvm.get_global_func

    def get_global_func(name, *args, **kwargs):
        return None if name == missing_codegen else original(name, *args, **kwargs)

    monkeypatch.setattr(tvm, "get_global_func", get_global_func)
    with pytest.raises(UnsupportedGraphError, match="requires native codegen"):
        _resolve_graph_context(config)
    assert _resolve_graph_context(other_config).module.name == other_target


@pytest.mark.parametrize(("target", "execution"), [("ascend", "tvm_ffi"), ("pto", "pto")])
def test_native_kernel_compiler_forwards_the_selected_execution_mode(monkeypatch, target, execution):
    import tilelang
    import torch_tilelang.schedules.ascend.schedule as schedule
    from tilelang.cache import _resolve_cache_dispatch
    from torch_tilelang.runtime import _compile_kernel

    config = GraphConfig(target=target, execution_backend=execution)
    _require_native_ascend(config)
    gm = torch.fx.symbolic_trace(lambda x, y: x + y)
    mod = fx_to_relax(gm, (torch.randn(2, 4), torch.randn(2, 4)))
    func = mod["add"].with_attr("global_symbol", "add")
    monkeypatch.setattr(schedule, "schedule_primfunc", lambda function, _config: function)
    seen = []

    def compile_kernel(function, *, target, execution_backend, out_idx):
        assert out_idx == []
        cache, context, _ = _resolve_cache_dispatch(target, None, execution_backend, False)
        seen.append((function, context, cache))
        return _cpu_kernel_compiler(function, config)

    monkeypatch.setattr(tilelang, "compile", compile_kernel)
    kernel = _compile_kernel(func, config)
    x, y = torch.randn(2, 4), torch.randn(2, 4)
    output = torch.empty_like(x)
    kernel(x, y, output)
    torch.testing.assert_close(output, x + y)
    symbol = str(seen[0][0].attrs["global_symbol"])
    assert symbol.startswith("add_") and len(symbol) == len("add_") + 8
    assert str(func.attrs["global_symbol"]) == "add"
    assert seen[0][1].module.name == target
    assert seen[0][1].execution_backend.name == execution


def test_graph_runner_preserves_nested_output_and_old_tensors():
    gm = torch.fx.symbolic_trace(lambda x, y: (torch.relu(x + y), (x * y, x)))
    x, y = torch.randn(2, 4), torch.randn(2, 4)
    runner = build_runner(fx_to_relax(gm, (x, y)), kernel_compiler=_cpu_kernel_compiler)
    first = runner(x, y)
    snapshot = first[0].clone()
    second = runner(x + 3, y)
    torch.testing.assert_close(first, gm(x, y))
    torch.testing.assert_close(second, gm(x + 3, y))
    torch.testing.assert_close(first[0], snapshot)
    assert first[1][1] is x
    assert first[0].data_ptr() != second[0].data_ptr()
    assert runner.kernel_count == 3


def test_graph_runner_counts_calls_and_rejects_shape_mismatch():
    gm = torch.fx.symbolic_trace(lambda x, y: (x + y) + y)
    x, y = torch.randn(2, 4), torch.randn(2, 4)
    runner = build_runner(fx_to_relax(gm, (x, y)), kernel_compiler=_cpu_kernel_compiler)
    assert runner.kernel_count == 2
    # Identical legalizations may share a PrimFunc; actual calls still count.
    assert len(runner.kernels) <= runner.kernel_count
    with pytest.raises(ValueError, match="compiled shape"):
        runner(torch.randn(3, 4), torch.randn(3, 4))


def test_slice_specialization_uses_logical_pointer_and_survives_fusion():
    from torch_tilelang.backend import _signature
    from torch_tilelang.fusion import make_fusion_candidate
    from torch_tilelang.schedules.ascend import schedule_primfunc

    base = torch.arange(80, dtype=torch.float32)
    rebased = torch.from_dlpack(base[1:])
    aligned, unaligned = (storage[4:68].view(2, 32) for storage in (base, rebased))
    assert aligned.storage_offset() == unaligned.storage_offset() == 4
    assert _signature((aligned,)) != _signature((unaligned,))
    # DLPack can expose the same unaligned pointer as the start of a storage
    # or as a slice. Only the latter is restricted to read-only elementwise use.
    assert rebased[:64].data_ptr() == base[1:65].data_ptr()
    assert _signature((rebased[:64],)) != _signature((base[1:65],))
    gm = torch.fx.symbolic_trace(lambda x: torch.relu(x + x))
    for value, lanes in ((aligned, 4), (unaligned, 1)):
        mod = fx_to_relax(gm, (value,))
        for candidate in (mod, make_fusion_candidate(mod)):
            widths = []

            def compile_kernel(func, config):
                widths.append(int(schedule_primfunc(func, config).attrs["tl.graph_vector_width"]))
                return _cpu_kernel_compiler(func, config)

            runner = build_runner(candidate, GraphConfig(vector_width=4), kernel_compiler=compile_kernel)
            assert lanes in widths
            if value is aligned:
                with pytest.raises(ValueError, match="layout"):
                    runner(unaligned)
            if candidate is mod:
                torch.testing.assert_close(runner(value), gm(value))


def test_slice_alignment_stops_at_fresh_results():
    from torch_tilelang.layout import KERNEL_ALIGNMENT_ATTR

    x = torch.arange(35, dtype=torch.float32)[1:33].view(2, 16)
    gm = torch.fx.symbolic_trace(lambda a: torch.relu(a).sum(dim=-1))
    alignments = {}

    def compile_kernel(func, config):
        alignments[str(func.attrs["global_symbol"])] = func.attrs.get(KERNEL_ALIGNMENT_ATTR)
        return _cpu_kernel_compiler(func, config)

    runner = build_runner(fx_to_relax(gm, (x,)), kernel_compiler=compile_kernel)
    assert {int(a) for a in alignments.values() if a is not None} == {1}
    assert len(alignments) == 2 and None in alignments.values()
    torch.testing.assert_close(runner(x), gm(x))


def test_slice_binary_checks_singleton_strides_of_the_other_operand():
    typical = torch.rand(3, 1)
    unusual = typical.as_strided((3, 1), (1, 19))
    view = torch.rand(2)[1:]
    gm = torch.fx.symbolic_trace(lambda x, y: x + y)
    assert unusual.storage_offset() == 0 and unusual.is_contiguous()
    assert gm(unusual, view).stride() != typical.stride()
    with pytest.raises(UnsupportedGraphError, match="canonical contiguous strides"):
        fx_to_relax(gm, (unusual, view))
    runner = build_runner(fx_to_relax(gm, (typical, view)), kernel_compiler=_cpu_kernel_compiler)
    with pytest.raises(ValueError, match="layout"):
        runner(unusual, view)


def _cpu_layout_kernel_compiler(func, config):
    from torch_tilelang.layout import TIR_TRANSPOSE_ATTR

    transposed = {int(index) for index in func.attrs.get(TIR_TRANSPOSE_ATTR, ())}
    logical_kernel = _cpu_kernel_compiler(func, config)

    def launch(*args):
        assert all(x.is_contiguous() for x in args)
        logical_kernel(*(x.t() if i in transposed else x for i, x in enumerate(args)))

    return launch


def test_matrix_transpose_runner_keeps_per_call_layouts_and_old_outputs():
    def model(a, b):
        return a + b, b + a, torch.relu(a + 1)

    base = torch.arange(-17, 18, dtype=torch.float32).view(5, 7)
    view = base.t()
    dense = torch.arange(35, dtype=torch.float32).view(7, 5)
    gm = torch.fx.symbolic_trace(model)
    mod = fx_to_relax(gm, (view, dense))

    runner = build_runner(mod, kernel_compiler=_cpu_layout_kernel_compiler)
    results = []
    for lhs in (view, (-base).t()):
        actual = runner(lhs, dense)
        expected = model(lhs, dense)
        torch.testing.assert_close(actual, expected, check_stride=True)
        assert actual[0].stride() != actual[1].stride()
        assert all(x.storage_offset() == 0 and x.data_ptr() != lhs.data_ptr() for x in actual)
        results.extend(zip(actual, expected))
    assert len({x.data_ptr() for x, _ in results}) == len(results)
    for output, reference in results:
        torch.testing.assert_close(output, reference, check_stride=True)
    with pytest.raises(ValueError, match="layout"):
        runner(view.contiguous(), dense)


def test_transpose_importer_preserves_scalar_tensor_promotion_without_narrowing():
    base = torch.full((5, 7), -65504.0, dtype=torch.float32)
    peer = torch.tensor(65504.0, dtype=torch.float16)
    gm = torch.fx.symbolic_trace(lambda x, y: x + y)
    runner = build_runner(fx_to_relax(gm, (base.t(), peer)), kernel_compiler=_cpu_layout_kernel_compiler)
    torch.testing.assert_close(runner(base.t(), peer), gm(base.t(), peer), check_stride=True)


@pytest.mark.parametrize("op", [operator.add, operator.sub, operator.mul, operator.truediv])
@pytest.mark.parametrize("scalar_first", [False, True])
def test_cpu_runner_rejects_ascend_scalar_rounding_before_launch(op, scalar_first):
    from torch_tilelang.fusion import make_fusion_candidate

    x = torch.full((5, 7), -65504.0, dtype=torch.float16)
    if op is operator.add:
        x = x.t()
    scalar = torch.tensor(65536.0)
    gm = torch.fx.symbolic_trace(lambda a, b: op(b, a) if scalar_first else op(a, b))
    mod = fx_to_relax(gm, (x, scalar))

    def compiler(func, config):
        return lambda *args: pytest.fail("A CPU kernel launched before the rounding capability check")

    for candidate in (mod, make_fusion_candidate(mod)):
        runner = build_runner(candidate, kernel_compiler=compiler)
        with pytest.raises(UnsupportedGraphError, match="Ascend-specific rounding"):
            runner(x, scalar)


def test_transpose_importer_rejects_peer_with_unknown_intermediate_layout():
    base = torch.ones(5, 7)
    gm = torch.fx.symbolic_trace(lambda x, y: y.permute(1, 0) + x)
    with pytest.raises(UnsupportedGraphError, match="Unsupported tensor layout"):
        fx_to_relax(gm, (base.t(), base))


@pytest.mark.parametrize("transpose", [
    pytest.param(lambda x: x.t(), id="method_t"),
    pytest.param(torch.t, id="torch_t"),
    pytest.param(torch.ops.aten.t.default, id="aten_t"),
    pytest.param(lambda x: x.transpose(-1, 0), id="method_transpose"),
    pytest.param(lambda x: torch.transpose(x, 0, 1), id="torch_transpose"),
    pytest.param(lambda x: torch.ops.aten.transpose.int(x, -2, 1), id="aten_transpose"),
])
def test_transpose_view_only_runner_uses_no_kernel(transpose):
    def model(x):
        view = transpose(x)
        return view, (x, view)

    x = torch.arange(35.0).view(5, 7)
    gm = torch.fx.symbolic_trace(model)
    mod = fx_to_relax(gm, (x,))
    runner = build_runner(mod, kernel_compiler=lambda *_: pytest.fail("A view must not allocate or launch a kernel"))
    assert runner.kernel_count == 0 and not runner.kernels
    view, (source, duplicate) = runner(x)
    assert source is x and duplicate is view and view is not x
    assert view.data_ptr() == x.data_ptr() and view.storage_offset() == x.storage_offset()
    torch.testing.assert_close(view, x.t(), check_stride=True)
    view[2, 3] = 1234
    assert x[3, 2].item() == 1234


def test_compiled_transpose_runner_guards_dispatch_before_creating_view():
    class CustomTranspose(torch.Tensor):
        def t(self):
            pytest.fail("A compiled view must not call a custom transpose")

    x = torch.arange(35.0).view(5, 7)
    gm = torch.fx.symbolic_trace(lambda a: a.t())
    runner = build_runner(fx_to_relax(gm, (x,)), kernel_compiler=_cpu_kernel_compiler)
    with pytest.raises(ValueError, match="standard tensor dispatch"):
        runner(x.as_subclass(CustomTranspose))
    x.t = lambda: pytest.fail("A compiled view must not call a replacement transpose")
    with pytest.raises(ValueError, match="standard tensor dispatch"):
        runner(x)


def test_transpose_view_of_kernel_output_retains_producer_storage():
    def model(x):
        owner = torch.relu(x)
        view = owner.t()
        return owner, view, view.t()

    x = torch.arange(-17.0, 18.0).view(5, 7)
    mod = fx_to_relax(torch.fx.symbolic_trace(model), (x,))
    runner = build_runner(mod, kernel_compiler=_cpu_layout_kernel_compiler)
    assert runner.kernel_count == 1
    owner, view, back = runner(x)
    assert owner.data_ptr() != x.data_ptr()
    assert owner.data_ptr() == view.data_ptr() == back.data_ptr()
    torch.testing.assert_close((owner, view, back), model(x), check_stride=True)
    del owner
    view[2, 3] = 1234
    assert back[3, 2].item() == 1234
    assert runner(x)[0][3, 2].item() != 1234


@pytest.mark.parametrize("source", [
    pytest.param(lambda x: x[1:36].view(5, 7), id="offset"),
    pytest.param(lambda x: x.view(7, 6)[:, ::2], id="stepped"),
    pytest.param(lambda x: x[:7].expand(5, 7), id="expanded"),
    pytest.param(lambda x: x[:7].view(1, 7), id="singleton"),
])
def test_fx_transpose_rejects_unsupported_source(source):
    gm = torch.fx.symbolic_trace(lambda x: torch.relu(x.t()))
    with pytest.raises(UnsupportedGraphError):
        fx_to_relax(gm, (source(torch.arange(42.0)),))


def test_ordinary_relax_permutation_keeps_its_allocation():
    # A raw Relax permutation has its own memory contract. Only the Torch
    # view instruction imports PyTorch's alias semantics into this executor.
    builder = relax.BlockBuilder()
    arg = relax.Var("x", relax.TensorStructInfo((5, 7), "float32"))
    with builder.function("main", [arg]):
        builder.emit_func_output(relax.op.permute_dims(arg, [1, 0]))
    mod = relax.transform.LegalizeOps()(builder.get())
    runner = build_runner(mod, kernel_compiler=lambda *_: lambda x, out: out.copy_(x.t()))
    x = torch.arange(35.0).view(5, 7)
    actual = runner(x)
    assert runner.kernel_count == 1 and actual.data_ptr() != x.data_ptr()
    torch.testing.assert_close(actual, x.t().contiguous(), check_stride=True)


@pytest.mark.parametrize("marked,shape", [(False, (7, 5)), (True, (5, 7))])
def test_runner_rejects_invalid_transpose_view_contract(marked, shape):
    from torch_tilelang.layout import TRANSPOSE_VIEWS_ATTR, TRANSPOSE_VIEW_SYMBOL

    builder = relax.BlockBuilder()
    arg = relax.Var("x", relax.TensorStructInfo((5, 7), "float32"))
    with builder.function("main", [arg]):
        result = relax.call_pure_packed(TRANSPOSE_VIEW_SYMBOL, arg, sinfo_args=relax.TensorStructInfo(shape, "float32"))
        builder.emit_func_output(result)
    mod = builder.get()
    if marked:
        mod["main"] = mod["main"].with_attr(TRANSPOSE_VIEWS_ATTR, 1)
    # TVM may translate a Python validation error inside its IR visitor.
    with pytest.raises((UnsupportedGraphError, RuntimeError), match="(?i)transpose view"):
        build_runner(mod, kernel_compiler=_cpu_kernel_compiler)


def test_output_reshape_requires_a_kernel_allocation():
    from torch_tilelang.layout import RESHAPE_OUTPUT_SYMBOL

    builder = relax.BlockBuilder()
    arg = relax.Var("x", relax.TensorStructInfo((6, 5), "float32"))
    with builder.function("main", [arg]):
        info = relax.TensorStructInfo((2, 3, 5), "float32")
        builder.emit_func_output(relax.call_pure_packed(RESHAPE_OUTPUT_SYMBOL, arg, sinfo_args=info))
    with pytest.raises(UnsupportedGraphError, match="fresh kernel result"):
        build_runner(builder.get(), kernel_compiler=_cpu_kernel_compiler)


@pytest.mark.parametrize("transpose", [False, True], ids=["slice", "transpose"])
def test_reduction_schedule_rejects_direct_view_read(transpose):
    from torch_tilelang.layout import OFFSET_ALIGNMENT_ATTR, TRANSPOSE_INPUTS_ATTR
    from torch_tilelang.schedules.ascend import UnsupportedScheduleError, schedule_primfunc

    x = torch.arange(32, dtype=torch.float32).view(2, 16)
    gm = torch.fx.symbolic_trace(lambda a: a.sum(dim=-1))
    mod = fx_to_relax(gm, (x,))
    # A producer other than the FX importer can supply Relax IR to the runner.
    attr, value = (TRANSPOSE_INPUTS_ATTR, [0]) if transpose else (OFFSET_ALIGNMENT_ATTR, [4])
    mod["main"] = mod["main"].with_attr(attr, value)
    with pytest.raises(UnsupportedScheduleError, match="read-only elementwise"):
        build_runner(mod, kernel_compiler=schedule_primfunc)


def test_only_native_runner_requires_npu_inputs(monkeypatch):
    runtime = importlib.import_module("torch_tilelang.runtime")
    context = SimpleNamespace(
        target="ascend", module=SimpleNamespace(name="ascend"), execution_backend=SimpleNamespace(name="tvm_ffi")
    )
    monkeypatch.setattr(runtime, "_resolve_graph_context", lambda config: context)

    def compile_kernel(func, config):
        kernel = _cpu_kernel_compiler(func, config)
        kernel.backend_context = context
        return kernel

    def fail_if_launched(*args):
        pytest.fail("Native kernel received CPU tensors")

    monkeypatch.setattr(runtime, "_compile_kernel", lambda func, config: fail_if_launched)
    gm = torch.fx.symbolic_trace(lambda x, y: x + y)
    x, y = torch.randn(2, 4), torch.randn(2, 4)
    mod = fx_to_relax(gm, (x, y))
    native = build_runner(mod)
    with pytest.raises(UnsupportedGraphError, match="requires NPU tensors"):
        native(x, y)
    injected = build_runner(mod, kernel_compiler=compile_kernel)
    torch.testing.assert_close(injected(x, y), x + y)


def test_graph_runner_rejects_non_tensor_return_before_compilation():
    builder = relax.BlockBuilder()
    value = relax.Var("value", relax.TensorStructInfo((8,), "float32"))
    with builder.function("main", [value]):
        builder.emit_func_output(relax.ShapeExpr([8]))
    with pytest.raises(UnsupportedGraphError, match="must be tensors"):
        build_runner(builder.get(), kernel_compiler=_cpu_kernel_compiler)


def test_graph_runner_releases_intermediate_after_its_last_consumer():
    first_output = []
    observed_release = []

    def compile_kernel(func, cfg):
        kernel = _cpu_kernel_compiler(func, cfg)
        name = str(func.attrs["global_symbol"])

        def run(*args):
            if name.startswith("add"):
                first_output.append(weakref.ref(args[-1]))
            if name.startswith("multiply"):
                observed_release.append(first_output[0]() is None)
            kernel(*args)

        return run

    gm = torch.fx.symbolic_trace(lambda x, y: torch.relu(x + y) * y)
    x, y = torch.randn(2, 4), torch.randn(2, 4)
    runner = build_runner(fx_to_relax(gm, (x, y)), kernel_compiler=compile_kernel)
    torch.testing.assert_close(runner(x, y), gm(x, y))
    assert observed_release == [True]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_frontend_keeps_matmul_and_reduction_output_dtype(dtype):
    x, y = torch.randn(2, 4).to(dtype), torch.randn(4, 8).to(dtype)
    gm = torch.fx.symbolic_trace(lambda a, b: (a @ b, a.sum(-1), a.amax(-1)))
    mod = fx_to_relax(gm, (x, y))
    runner = build_runner(mod, kernel_compiler=_cpu_kernel_compiler)
    actual = runner(x, y)
    torch.testing.assert_close(actual, gm(x, y))
    assert all(output.dtype == dtype for output in actual)
    assert runner.has_reduction


@pytest.mark.parametrize("policy", ["ordered", "conservative"])
def test_gemm_binds_keyword_and_repeated_operands(monkeypatch, policy):
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp

    def model(x, y):
        return torch.mm(mat2=y, input=x), x.mm(mat2=y), torch.ops.aten.matmul.default(other=y, self=x), x @ x

    # Rectangular y makes a reversal of its axes or operand order observable.
    x = (torch.arange(17 * 17).reshape(17, 17) % 5).half()
    y = (torch.arange(17 * 19).reshape(17, 19) % 7).half()
    gm = torch.fx.symbolic_trace(model)
    FakeTensorProp(gm).propagate(x, y)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy, strict=True))(gm, (x, y))
    torch.testing.assert_close(run(x, y), model(x, y))
    assert not run.graph_report.native_nodes
    (part,) = run.graph_report.partitions
    assert part.compiled_calls == 1 and part.fallback_calls == 0


@pytest.mark.skipif(not hasattr(torch._C._autograd, "_get_data_attr"), reason="Requires Dynamo's Tensor.data accessor")
@pytest.mark.parametrize("weight_source", ["parameter", "fake_placeholder", "intermediate"])
def test_ordered_gemm_through_parameter_data(monkeypatch, weight_source):
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp

    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    weight = graph.placeholder("weight")
    activated = graph.call_function(torch.relu, (x,))
    source = graph.call_function(torch.sin, (weight,)) if weight_source == "intermediate" else weight
    data = graph.call_function(torch._C._autograd._get_data_attr, (source,))
    product = graph.call_function(torch.mm, (activated, data))
    graph.output(product)
    gm = torch.fx.GraphModule({}, graph)

    x_value = (torch.arange(256) % 7 - 3).half().reshape(16, 16)
    weight_value = torch.nn.Parameter((torch.arange(256) % 5).half().reshape(16, 16))
    with torch.enable_grad():
        FakeTensorProp(gm).propagate(x_value, weight_value)
        example_weight = weight.meta["val"] if weight_source == "fake_placeholder" else weight_value
        backend = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy="ordered", strict=True))
        run = backend(gm, (x_value, example_weight))
        actual = run(x_value, weight_value)
        torch.testing.assert_close(actual, gm(x_value, weight_value))
        assert not actual.requires_grad

    report = run.graph_report
    selected = {name for part in report.partitions for name in part.node_names}
    assert all(part.compiled_calls == 1 and part.fallback_calls == 0 for part in report.partitions)
    if weight_source == "parameter":
        # Tensor.data can be used in inference even when its source requires gradients.
        assert selected == {activated.name, product.name}
    else:
        assert selected == {activated.name}
        (native_product,) = [node for node in report.native_nodes if node.name == product.name]
        assert "physical storage" in native_product.reason


@pytest.mark.parametrize("policy", ["ordered", "conservative"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_bmm_binds_all_entry_points_and_repeated_operands(monkeypatch, policy, dtype):
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp

    def model(x, y):
        return torch.bmm(mat2=y, input=x), x.bmm(mat2=y), torch.ops.aten.bmm.default(mat2=y, self=x), x.bmm(x)

    x = (torch.arange(3 * 5 * 5).reshape(3, 5, 5) % 7).to(dtype)
    y = (torch.arange(3 * 5 * 9).reshape(3, 5, 9) % 11).to(dtype)
    gm = torch.fx.symbolic_trace(model)
    FakeTensorProp(gm).propagate(x, y)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy, strict=True))(gm, (x, y))
    torch.testing.assert_close(run(x, y), model(x, y))
    (part,) = run.graph_report.partitions
    assert part.compiled_calls == 1 and part.fallback_calls == 0
    assert not run.graph_report.native_nodes


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_bmm_accumulates_in_float32_and_preserves_singleton_batch(dtype):
    x, y = (torch.empty(shape, dtype=dtype) for shape in ((1, 17, 33), (1, 33, 19)))
    gm = torch.fx.symbolic_trace(lambda a, b: a.bmm(b))
    mod = fx_to_relax(gm, (x, y))
    info = mod["main"].ret_struct_info
    assert tuple(map(int, info.shape.values)) == (1, 17, 19)
    assert info.dtype == str(dtype).removeprefix("torch.")
    (gemm,) = [func for symbol, func in mod.functions.items() if symbol.name_hint.startswith("matmul")]
    assert gemm.buffer_map[gemm.params[-1]].dtype == "float32"


@pytest.mark.parametrize("policy", ["conservative", "ordered"])
def test_integer_tensor_index_before_broadcast_stays_native(monkeypatch, policy):
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp

    gm = torch.fx.symbolic_trace(lambda x: torch.relu(x[0]) + x)
    x = torch.ones(2, 4)
    FakeTensorProp(gm).propagate(x)
    with pytest.raises(UnsupportedGraphError, match="getitem"):
        fx_to_relax(gm, (x,))
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy, strict=True))(gm, (x,))
    torch.testing.assert_close(run(x), gm(x))
    x[1].fill_(2)  # The first input alone cannot distinguish x[0] from x.
    torch.testing.assert_close(run(x), gm(x))
    (part,) = run.graph_report.partitions
    assert "getitem" not in part.node_names and part.compiled_calls == 2


@pytest.mark.parametrize("policy,axis", [("conservative", -1), ("ordered", 1)])
def test_cat_axis_preserved_on_cached_inputs(monkeypatch, policy, axis):
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp

    def cat(x, y):
        joined = torch.cat((x, y), axis=axis)
        # Ordered partitions can include the view, hiding a wrong concat shape.
        return joined.reshape(-1) if policy == "ordered" else joined

    gm = torch.fx.symbolic_trace(cat)
    x, y = torch.ones(2, 3), torch.ones(2, 3)
    FakeTensorProp(gm).propagate(x, y)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy, strict=True))(gm, (x, y))
    torch.testing.assert_close(run(x, y), cat(x, y))
    x.fill_(2)
    torch.testing.assert_close(run(x, y), cat(x, y))
    assert run.graph_report.partitions[0].compiled_calls == 2


def test_aten_embedding_bag_uses_weight_first_signature():
    def model(weight, indices, offsets):
        return torch.ops.aten._embedding_bag.default(
            weight, indices, offsets, False, 0, False, None, False, -1
        )[0]

    weight = torch.empty((10, 4), dtype=torch.float32)
    indices = torch.empty((6,), dtype=torch.int64)
    offsets = torch.tensor([0, 2, 4], dtype=torch.int64)
    gm = torch.fx.symbolic_trace(model)
    mod = fx_to_relax(gm, (weight, indices, offsets))
    assert tuple(map(int, mod["main"].ret_struct_info.shape.values)) == (3, 4)


def test_functional_embedding_bag_accepts_irregular_offsets():
    def model(indices, weight, offsets):
        return torch.nn.functional.embedding_bag(indices, weight, offsets, mode="sum")

    weight = torch.empty((10, 4), dtype=torch.float32)
    indices = torch.empty((6,), dtype=torch.int64)
    offsets = torch.tensor([0, 1, 3], dtype=torch.int64)
    gm = torch.fx.symbolic_trace(model)
    mod = fx_to_relax(gm, (indices, weight, offsets))
    assert tuple(map(int, mod["main"].ret_struct_info.shape.values)) == (3, 4)


def test_embedding_bag_primary_getitem_lowers_to_single_output_marker():
    from torch_tilelang.backend import _materialize_embedding_bag_outputs
    from torch_tilelang.fx_ops import embedding_bag_sum

    graph = torch.fx.Graph()
    weight = graph.placeholder("weight")
    indices = graph.placeholder("indices")
    offsets = graph.placeholder("offsets")
    bag = graph.call_function(
        torch.ops.aten._embedding_bag.default, (weight, indices, offsets, False, 0, False, None, False, -1)
    )
    primary = graph.call_function(operator.getitem, (bag, 0))
    graph.output(primary)
    gm = torch.fx.GraphModule({}, graph)
    bag.meta["example_value"] = (torch.empty(3, 4), torch.empty(0, dtype=torch.int64),
                                 torch.empty(3, dtype=torch.int64), torch.empty(6, dtype=torch.int64))
    primary.meta["example_value"] = torch.empty(3, 4)

    _materialize_embedding_bag_outputs(gm)

    (marker,) = [node for node in gm.graph.nodes if node.op == "call_function"]
    assert marker.target is embedding_bag_sum
    assert [operand.name for operand in marker.args[:3]] == [indices.name, weight.name, offsets.name]


def test_raw_matmul_still_converts_broadcast_batches():
    x = torch.arange(8, dtype=torch.float16).reshape(1, 2, 4)
    y = torch.arange(60, dtype=torch.float16).reshape(3, 4, 5)
    gm = torch.fx.symbolic_trace(lambda x, y: torch.matmul(x, y))
    runner = build_runner(fx_to_relax(gm, (x, y)), kernel_compiler=_cpu_kernel_compiler)
    torch.testing.assert_close(runner(x, y), torch.matmul(x, y))


@pytest.mark.parametrize("policy", ["ordered", "conservative"])
@pytest.mark.parametrize("k", [1, 4])
def test_rank3_matmul_stays_native(monkeypatch, k, policy):
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp

    x, y = (torch.ones(shape, dtype=torch.float16) for shape in ((3, 2, k), (3, k, 5)))
    gm = torch.fx.symbolic_trace(lambda x, y: torch.matmul(x, y))
    FakeTensorProp(gm).propagate(x, y)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy))(gm, (x, y))
    torch.testing.assert_close(run(x, y), gm(x, y))
    assert all(part.compiled_calls == 0 and part.fallback_calls == 1 for part in run.graph_report.partitions)
    if policy == "ordered":
        (native,) = run.graph_report.native_nodes
        assert native.name == "matmul"


@pytest.mark.parametrize(
    "lhs,rhs,lhs_dtype,rhs_dtype",
    [
        ((2, 4), (4, 5), torch.float16, torch.float16),
        ((1, 2, 4), (3, 4, 5), torch.float16, torch.float16),
        ((3, 2, 4), (3, 2, 5), torch.float16, torch.float16),
        ((3, 2, 4), (3, 4, 5), torch.float16, torch.bfloat16),
        ((0, 2, 4), (0, 4, 5), torch.float16, torch.float16),
    ],
    ids=["rank", "broadcast_batch", "k", "mixed_dtype", "empty"],
)
def test_bmm_frontend_rejects_unsupported_signatures(lhs, rhs, lhs_dtype, rhs_dtype):
    x, y = torch.empty(lhs, dtype=lhs_dtype), torch.empty(rhs, dtype=rhs_dtype)
    gm = torch.fx.symbolic_trace(lambda a, b: torch.bmm(a, b))
    with pytest.raises(UnsupportedGraphError):
        fx_to_relax(gm, (x, y))


@pytest.mark.parametrize(
    ("m", "k", "n"), [(32768, 32768, 16), (16, 32768, 32768), (32768, 1, 32768), (32768, 16, 32768)]
)
def test_bmm_element_limit_includes_batch(monkeypatch, m, k, n):
    x, y = (torch.empty(shape, dtype=torch.float16, device="meta") for shape in ((2, m, k), (2, k, n)))
    gm = _trace_ordered(torch.bmm, x, y)
    with pytest.raises(UnsupportedGraphError, match="32-bit"):
        fx_to_relax(gm, (x, y))
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy="ordered"))(gm, (x, y))
    (native,) = run.graph_report.native_nodes
    assert not run.graph_report.partitions and "32-bit" in native.reason


@pytest.mark.parametrize(
    "target,use_out",
    [
        (torch.bmm, True),
        (torch.bmm, False),
        (torch.ops.aten.bmm.out, True),
        (torch.ops.aten.bmm.dtype, False),
        (torch.ops.aten.bmm.dtype_out, True),
    ],
)
def test_bmm_explicit_outputs_stay_native(target, use_out):
    from torch_tilelang.backend import _SupportedOperators

    graph = torch.fx.Graph()
    x, y = graph.placeholder("x"), graph.placeholder("y")
    kwargs = {"out": x} if use_out else {}
    if not use_out or target is torch.ops.aten.bmm.dtype_out:
        kwargs["out_dtype"] = torch.float32
    value = graph.call_function(target, (x, y), kwargs)
    graph.output(value)
    gm = torch.fx.GraphModule({}, graph)
    inputs = (torch.ones(2, 3, 3, dtype=torch.float16),) * 2
    assert not _SupportedOperators().is_node_supported({}, value)
    with pytest.raises(UnsupportedGraphError):
        fx_to_relax(gm, inputs)


def test_gemm_explicit_output_dtype_stays_native(monkeypatch):
    x = torch.empty(17, 17, dtype=torch.float16)
    gm = torch.fx.symbolic_trace(lambda a, b: torch.mm(a, b, out_dtype=torch.float32))
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy="ordered"))(gm, (x, x))
    assert not run.graph_report.partitions and len(run.graph_report.native_nodes) == 1
    with pytest.raises(UnsupportedGraphError, match="default output dtype"):
        fx_to_relax(gm, (x, x))


def test_ordered_gemm_rejects_oversized_result(monkeypatch):
    x = torch.empty((46341, 1), device="meta", dtype=torch.float16)
    y = torch.empty((1, 46341), device="meta", dtype=torch.float16)
    gm = _trace_ordered(torch.mm, x, y)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy="ordered"))(gm, (x, y))
    (native,) = run.graph_report.native_nodes
    assert not run.graph_report.partitions and "32-bit" in native.reason
    with pytest.raises(UnsupportedGraphError, match="32-bit element limit"):
        fx_to_relax(gm, (x, y))


def test_frontend_honors_explicit_reduction_dtype():
    x = torch.randn(2, 4, dtype=torch.float16)
    gm = torch.fx.symbolic_trace(lambda a: a.sum(-1, dtype=torch.float32))
    runner = build_runner(fx_to_relax(gm, (x,)), kernel_compiler=_cpu_kernel_compiler)
    torch.testing.assert_close(runner(x), x.sum(-1, dtype=torch.float32))


@pytest.mark.parametrize("key", ["example_value", "val"])
def test_frontend_checks_intermediate_dtype_before_final_cast(key):
    x = torch.zeros(2, 4, dtype=torch.bfloat16)
    gm = torch.fx.symbolic_trace(lambda x: x.sum(-1).float())
    # Simulate a graph captured with implicit FP32 promotion, then imported without autocast.
    reduced = next(n for n in gm.graph.nodes if n.target == "sum")
    reduced.meta[key] = torch.empty(2, dtype=torch.float32, device="meta")
    with pytest.raises(UnsupportedGraphError, match="sum.*bfloat16.*float32"):
        fx_to_relax(gm, (x,))


def test_frontend_accepts_matching_promotion_and_explicit_cast():
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp

    x, y = torch.ones(2, 4, dtype=torch.bfloat16), torch.ones(4)
    gm = torch.fx.symbolic_trace(lambda x, y: (x + y).half())
    FakeTensorProp(gm).propagate(x, y)
    runner = build_runner(fx_to_relax(gm, (x, y)), kernel_compiler=_cpu_kernel_compiler)
    torch.testing.assert_close(runner(x, y), gm(x, y))


def test_ordered_middle_axis_accepts_keyword_inputs(monkeypatch):
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp

    def model(x):
        return (
            torch.sum(input=x, dim=(1,), dtype=torch.float32),
            torch.ops.aten.mean.dim(self=x, dim=[-2], keepdim=True),
            torch.amax(input=x, dim=1),
            torch.softmax(input=x, dim=-2, dtype=torch.float32),
        )

    x = torch.ones(2, 3, 5, dtype=torch.float16)
    gm = torch.fx.symbolic_trace(model)
    FakeTensorProp(gm).propagate(x)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy="ordered", strict=True))(gm, (x,))
    assert len(run.graph_report.partitions) == 1 and not run.graph_report.native_nodes
    outputs = fx_to_relax(gm, (x,))["main"].ret_struct_info.fields
    for info, expected in zip(outputs, model(x), strict=True):
        assert tuple(map(int, info.shape.values)) == tuple(expected.shape)
        assert info.dtype == str(expected.dtype).removeprefix("torch.")


@pytest.mark.parametrize("softmax", [
    lambda x: torch.softmax(x, 1, torch.float32), lambda x: torch.nn.functional.softmax(x, 1, 3, torch.float32),
])
def test_middle_axis_softmax_positional_dtype(softmax):
    x = torch.ones(2, 3, 5, dtype=torch.float16)
    gm = torch.fx.symbolic_trace(softmax)
    assert fx_to_relax(gm, (x,))["main"].ret_struct_info.dtype == "float32"


@pytest.mark.parametrize("policy", ["ordered", "conservative"])
def test_softmax_entry_points_preserve_axis_and_dtype(monkeypatch, policy):
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.activation = torch.nn.Softmax(dim=-1)

        def forward(self, x):
            return (
                torch.softmax(input=x, dim=2, dtype=torch.float32),
                torch.softmax(input=x, axis=2, dtype=torch.float32),
                torch.nn.functional.softmax(input=x, dim=-1, dtype=torch.float32),
                x.softmax(dim=-1, dtype=torch.float32),
                x.softmax(axis=-1, dtype=torch.float32),
                torch.ops.aten.softmax.int(self=x, dim=-1, dtype=torch.float32),
                self.activation(input=x),
            )

    gm = torch.fx.symbolic_trace(Model())
    x = torch.arange(30).reshape(2, 3, 5).bfloat16()
    FakeTensorProp(gm).propagate(x)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy, strict=True))(gm, (x,))
    torch.testing.assert_close(run(x), gm(x))
    assert run.graph_report.partitions and not run.graph_report.native_nodes
    assert all(part.compiled_calls == 1 and part.fallback_calls == 0 for part in run.graph_report.partitions)


def test_ordered_keeps_implicit_functional_softmax_native(monkeypatch):
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp

    gm = torch.fx.symbolic_trace(lambda x: torch.relu(torch.nn.functional.softmax(x)))
    x = torch.arange(6.0).reshape(2, 3)
    FakeTensorProp(gm).propagate(x)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy="ordered", strict=True))(gm, (x,))
    torch.testing.assert_close(run(x), gm(x))
    (native,) = run.graph_report.native_nodes
    assert native.name == "softmax" and "axis" in native.reason


def test_implicit_functional_softmax_on_rank_three_reduces_batch():
    gm = torch.fx.symbolic_trace(lambda x: torch.nn.functional.softmax(input=x))
    mod = fx_to_relax(gm, (torch.empty((2, 3, 5), device="meta"),))
    shapes = {
        symbol.name_hint: tuple(map(int, func.buffer_map[func.params[-1]].shape))
        for symbol, func in mod.functions.items() if symbol.name_hint in ("max", "sum")
    }
    assert shapes == {"max": (1, 3, 5), "sum": (1, 3, 5)}


@pytest.mark.parametrize("shape,dim", [((2, 3, 5), 0), ((2, 3, 5), (1, 2)), ((2, 3), 0), ((1, 2, 3, 5), -3)])
def test_ordered_keeps_other_reduction_axes_native(monkeypatch, shape, dim):
    x = torch.empty(shape)
    gm = _trace_ordered(lambda x: x.sum(dim=dim), x)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy="ordered"))(gm, (x,))
    (native,) = run.graph_report.native_nodes
    assert not run.graph_report.partitions and "axis" in native.reason


@pytest.mark.parametrize(
    "model",
    [lambda x: x.sum(-1, dtype=torch.float16), lambda x: x.softmax(-1, dtype=torch.float16)],
    ids=["sum", "softmax"],
)
def test_explicit_dtype_preserves_input_rounding_on_later_calls(monkeypatch, model):
    backend = _cpu_backend(monkeypatch, config=GraphConfig(strict=True))
    gm = torch.fx.symbolic_trace(model)
    first = torch.zeros(1, 2)
    run = backend(gm, (first,))
    torch.testing.assert_close(run(first), gm(first))
    later = torch.tensor([[65520.0, -65520.0]])
    torch.testing.assert_close(run(later), gm(later), equal_nan=True)
    status, = run.graph_report.partitions
    assert status.compiled_calls == 2 and status.fallback_calls == 0


@pytest.mark.parametrize("dtype,scalar", [(torch.float16, 1.0004), (torch.bfloat16, 1.003)])
def test_scalar_opmath_preserves_rounding_on_later_calls(monkeypatch, dtype, scalar):
    backend = _cpu_backend(monkeypatch, config=GraphConfig(strict=True))
    gm = torch.fx.symbolic_trace(lambda x: x * scalar - x)
    first = torch.zeros(8, dtype=dtype)
    run = backend(gm, (first,))
    torch.testing.assert_close(run(first), gm(first), rtol=0, atol=0)
    later = torch.full_like(first, 1000)
    torch.testing.assert_close(run(later), gm(later), rtol=0, atol=0)
    status, = run.graph_report.partitions
    assert status.compiled_calls == 2 and status.fallback_calls == 0


@pytest.mark.parametrize(
    "dtype,values",
    [(torch.float16, [[65520.0, -65520.0]]), (torch.bfloat16, [[1.004, -1.0]])],
)
def test_mean_dtype_casts_input_before_statistics(dtype, values):
    first = torch.zeros(1, 2)
    gm = torch.fx.symbolic_trace(lambda x: x.mean(-1, dtype=dtype))
    runner = build_runner(fx_to_relax(gm, (first,)), kernel_compiler=_cpu_kernel_compiler)
    for value in (first, torch.tensor(values)):
        # CPU mean(dtype=...) can reduce the original fp32 input directly.
        # Ascend casts the input first, so use that explicit reference here.
        expected = value.to(dtype).float().mean(-1).to(dtype)
        torch.testing.assert_close(runner(value), expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize(
    "model,operation",
    [
        (lambda x: x + 0.0, tirx.Add),
        (lambda x: x * 0.0, tirx.Mul),
        (lambda x: x * -0.0, tirx.Mul),
        (lambda x: x - -0.0, tirx.Sub),
        (lambda x: 0.0 / x, tirx.Div),
    ],
    ids=["add_zero", "mul_zero", "mul_negative_zero", "sub_negative_zero", "zero_div"],
)
def test_zero_scalar_legalization_preserves_ieee_values(model, operation):
    first = torch.ones(8)
    gm = torch.fx.symbolic_trace(model)
    mod = fx_to_relax(gm, (first,))
    operations = []
    for func in mod.functions.values():
        if isinstance(func, tirx.PrimFunc):
            tirx.stmt_functor.post_order_visit(func.body, lambda node: operations.append(node) if isinstance(node, operation) else None)
    # The injected CPU compiler is not a TIR interpreter. Check that the
    # operation actually survived legalization as well as checking execution.
    assert operations
    runner = build_runner(mod, kernel_compiler=_cpu_kernel_compiler)
    later = torch.tensor([float("inf"), -float("inf"), float("nan"), -1.0, 1.0, -0.0, 0.0, 2.0])
    for value in (first, later):
        actual, expected = runner(value), gm(value)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        zeros = (actual == 0) & (expected == 0)
        assert torch.equal(torch.signbit(actual)[zeros], torch.signbit(expected)[zeros])


@pytest.mark.parametrize(
    "model,dtype",
    [
        (lambda x: x.float(), torch.float32),
        (lambda x: x.half(), torch.float16),
        (lambda x: x.bfloat16(), torch.bfloat16),
        (lambda x: x.to(torch.float32), torch.float32),
        (lambda x: x.type_as(x), torch.float32),
    ],
    ids=["float", "half", "bfloat16", "to", "type_as"],
)
def test_same_dtype_conversion_preserves_input_alias(model, dtype):
    x = torch.ones(2, 4, dtype=dtype)
    gm = torch.fx.symbolic_trace(model)
    runner = build_runner(fx_to_relax(gm, (x,)), kernel_compiler=_cpu_kernel_compiler)
    actual = runner(x)
    assert actual is x
    actual.add_(1)
    torch.testing.assert_close(x, torch.full_like(x, 2))


@pytest.mark.parametrize("method", ["float", "half", "bfloat16"])
def test_dtype_method_layout_change_stays_in_torch(monkeypatch, method):
    backend = _cpu_backend(monkeypatch)
    gm = torch.fx.symbolic_trace(lambda x: getattr(x, method)(memory_format=torch.channels_last))
    x = torch.ones(1, 2, 3, 4)
    run = backend(gm, (x,))
    actual = run(x)
    assert actual.stride() == gm(x).stride()
    assert actual.is_contiguous(memory_format=torch.channels_last)
    assert run.graph_report.partitions == []


def test_frontend_preserves_literal():
    x, y = torch.randn(2, 4), torch.randn(2, 4)
    gm = torch.fx.symbolic_trace(lambda a, b: (a + b) + 5)
    runner = build_runner(fx_to_relax(gm, (x, y)), kernel_compiler=_cpu_kernel_compiler)
    torch.testing.assert_close(runner(x, y), gm(x, y))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_scaled_add_is_rejected_to_preserve_opmath_rounding(dtype):
    gm = torch.fx.symbolic_trace(lambda a, b: torch.add(a, b, alpha=2))
    x, y = torch.randn(2, 4).to(dtype), torch.randn(2, 4).to(dtype)
    with pytest.raises(UnsupportedGraphError, match="alpha=1"):
        fx_to_relax(gm, (x, y))


@pytest.mark.parametrize("mode", ["device", "copy", "layout"])
def test_to_rejects_device_copy_and_layout_changes(mode):
    if mode == "device":
        gm = torch.fx.symbolic_trace(lambda x: x.to(device="cpu"))
    elif mode == "copy":
        gm = torch.fx.symbolic_trace(lambda x: x.to(torch.float32, copy=True))
    else:
        gm = torch.fx.symbolic_trace(lambda x: x.to(memory_format=torch.channels_last))
    with pytest.raises(UnsupportedGraphError, match="device, copy, or layout changes"):
        fx_to_relax(gm, (torch.randn(1, 2, 3, 4),))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_softmax_baseline_has_separate_reductions_and_fp32_statistics(dtype):
    x = torch.randn(2, 16).to(dtype)
    gm = torch.fx.symbolic_trace(lambda a: torch.softmax(a, dim=-1))
    mod = fx_to_relax(gm, (x,))
    runner = build_runner(mod, kernel_compiler=_cpu_kernel_compiler)
    torch.testing.assert_close(runner(x), gm(x))
    assert runner.kernel_count >= 5
    assert runner.output_reductions == (True,)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rmsnorm_arithmetic_keeps_fp32_statistics(dtype):
    def model(x, weight):
        value = x.float()
        value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-5)
        return value.to(x.dtype) * weight

    x, weight = torch.randn(2, 16).to(dtype), torch.randn(16).to(dtype)
    gm = torch.fx.symbolic_trace(model)
    runner = build_runner(fx_to_relax(gm, (x, weight)), kernel_compiler=_cpu_kernel_compiler)
    torch.testing.assert_close(runner(x, weight), gm(x, weight))


@pytest.mark.parametrize("target", [torch.rms_norm, torch.nn.functional.rms_norm, torch.ops.aten.rms_norm.default])
@pytest.mark.parametrize("policy", ["conservative", "ordered"])
def test_long_rmsnorm_function_targets_accept_keyword_input(monkeypatch, target, policy):
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp

    width = 16385
    graph = torch.fx.Graph()
    arg = graph.placeholder("x")
    norm = graph.call_function(target, kwargs={"input": arg, "normalized_shape": (width,)})
    graph.output(norm)
    gm = torch.fx.GraphModule({}, graph)
    x = torch.linspace(-1e-4, 1e-4, width).reshape(1, width)
    FakeTensorProp(gm).propagate(x)
    backend = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy, strict=True))
    run = backend(gm, (x,))
    torch.testing.assert_close(run(x), gm(x))
    (part,) = run.graph_report.partitions
    assert part.compiled and part.compiled_calls == 1 and part.fallback_calls == 0
    if policy == "ordered":
        assert part.node_names == (norm.name,)


@pytest.mark.parametrize("entry", ["dynamo", "fx_child"])
@pytest.mark.parametrize("policy", ["conservative", "ordered"])
def test_rmsnorm_reads_current_module_weight(monkeypatch, entry, policy):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp

    norm = torch.nn.RMSNorm(5, eps=1e-4)
    model = torch.nn.Sequential(norm).eval()
    x = torch.arange(1, 11, dtype=torch.float32).reshape(2, 5)
    reports = []
    backend = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy, strict=True))

    def capture(gm, inputs):
        run = backend(gm, inputs)
        reports.append(run.graph_report)
        return run

    with torch.no_grad():
        if entry == "dynamo":
            compiled = torch.compile(model, backend=capture, fullgraph=True)
        else:
            gm = torch.fx.symbolic_trace(model)
            assert any(node.op == "call_module" for node in gm.graph.nodes)
            FakeTensorProp(gm, mode=FakeTensorMode(allow_non_fake_inputs=True)).propagate(x)
            with pytest.raises(UnsupportedGraphError, match="weight"):
                fx_to_relax(gm, (x,))
            compiled = capture(gm, (x,))
        torch.testing.assert_close(compiled(x), model(x))
        norm.weight.copy_(torch.arange(2, 7))
        torch.testing.assert_close(compiled(x), model(x))
        norm.weight = torch.nn.Parameter(torch.full_like(norm.weight, -1.0))
        torch.testing.assert_close(compiled(x), model(x))
    (report,) = reports
    (part,) = report.partitions
    assert part.compiled and part.compiled_calls == 3 and part.fallback_calls == 0


def test_raw_fx_rmsnorm_requires_live_weight_as_input():
    model = torch.nn.Sequential(torch.nn.RMSNorm(5, dtype=torch.bfloat16))
    gm = torch.fx.symbolic_trace(model)
    with pytest.raises(UnsupportedGraphError, match="weights must be passed as graph inputs"):
        fx_to_relax(gm, (torch.ones(2, 5, dtype=torch.bfloat16),))


@pytest.mark.parametrize("width,within_limit", [(2**30 - 1, True), (2**30, False)])
def test_ordered_long_reduction_checks_whole_tensor_size(monkeypatch, width, within_limit):
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp

    x = torch.empty((2, width), device="meta")
    gm = torch.fx.symbolic_trace(lambda x: x.sum(-1))
    FakeTensorProp(gm).propagate(x)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy="ordered"))(gm, (x,))
    report = run.graph_report
    assert bool(report.partitions) == within_limit
    if not within_limit:
        (native,) = report.native_nodes
        assert "32-bit" in native.reason


@pytest.mark.parametrize("policy", ["conservative", "ordered"])
def test_multiaxis_rmsnorm_stays_native(monkeypatch, policy):
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp

    def model(x):
        return torch.relu(torch.rms_norm(x, (2, 5)))

    gm = torch.fx.symbolic_trace(model)
    x = torch.linspace(-1.0, 1.0, 10).reshape(2, 5)
    FakeTensorProp(gm).propagate(x)
    with pytest.raises(UnsupportedGraphError):
        fx_to_relax(gm, (x,))
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy, strict=True))(gm, (x,))
    torch.testing.assert_close(run(x), gm(x))
    (part,) = run.graph_report.partitions
    assert part.compiled and part.kernel_count == 1 and part.fallback_calls == 0
    if policy == "ordered":
        (native,) = run.graph_report.native_nodes
        assert native.name == next(node.name for node in gm.graph.nodes if node.target is torch.rms_norm)


@pytest.mark.parametrize("shape,within_limit", [((1, 2**31 - 1), True), ((2, 2**30), False)])
@pytest.mark.parametrize("policy", ["conservative", "ordered"])
def test_rmsnorm_checks_whole_activation_size(monkeypatch, shape, within_limit, policy):
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp

    width = shape[-1]
    x = torch.empty(shape, device="meta")
    weight = torch.empty(width, device="meta")
    # The first tensor keyword is the weight, which still fits for both shapes.
    gm = torch.fx.symbolic_trace(lambda x, w: torch.rms_norm(weight=w, normalized_shape=(width,), input=x))
    if within_limit:
        fx_to_relax(gm, (x, weight))
    else:
        with pytest.raises(UnsupportedGraphError, match="32-bit"):
            fx_to_relax(gm, (x, weight))
    if policy == "ordered":
        FakeTensorProp(gm).propagate(x, weight)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy))(gm, (x, weight))
    assert bool(run.graph_report.partitions) == within_limit
    if not within_limit and policy == "ordered":
        (native,) = run.graph_report.native_nodes
        assert "32-bit" in native.reason


def test_rmsnorm_rejects_mismatched_normalization_width():
    gm = torch.fx.symbolic_trace(torch.nn.Sequential(torch.nn.RMSNorm(16385, elementwise_affine=False)))
    with pytest.raises(UnsupportedGraphError, match="match.*final dimension"):
        fx_to_relax(gm, (torch.empty(1, 16384, device="meta"),))


def test_non_square_pow_remains_a_torch_partition_boundary(monkeypatch):
    backend = _cpu_backend(monkeypatch)
    gm = torch.fx.symbolic_trace(lambda x, y: torch.relu(torch.pow(x + y, 3)))
    x, y = torch.randn(2, 4), torch.randn(2, 4)
    run = backend(gm, (x, y))
    torch.testing.assert_close(run(x, y), gm(x, y))
    assert len(run.graph_report.partitions) == 2


def test_frontend_supports_aten_overloads():
    graph = torch.fx.Graph()
    x, y = graph.placeholder("x"), graph.placeholder("y")
    output = graph.call_function(torch.ops.aten.add.Tensor, (x, y))
    graph.output(output)
    gm = torch.fx.GraphModule({}, graph)
    x, y = torch.randn(2, 4), torch.randn(2, 4)
    runner = build_runner(fx_to_relax(gm, (x, y)), kernel_compiler=_cpu_kernel_compiler)
    torch.testing.assert_close(runner(x, y), x + y)


@pytest.mark.parametrize(
    ("target", "keyword"),
    [
        (torch.nn.functional.silu, None),
        (torch.nn.functional.silu, "input"),
        (torch.ops.aten.silu.default, None),
        (torch.ops.aten.silu.default, "self"),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_silu_uses_elementwise_schedule(monkeypatch, target, keyword, dtype):
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp
    from tests._ir import calls
    from torch_tilelang.schedules.ascend.schedule import schedule_primfunc

    graph = torch.fx.Graph()
    arg = graph.placeholder("x")
    if keyword is None:
        value = graph.call_function(target, (arg,))
    else:
        value = graph.call_function(target, kwargs={keyword: arg})
    graph.output(value)
    gm = torch.fx.GraphModule({}, graph)
    x = torch.empty(65, dtype=dtype)
    FakeTensorProp(gm).propagate(x)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy="ordered", strict=True))(gm, [x])
    (part,) = run.graph_report.partitions
    assert part.node_names == (value.name,)
    mod = fx_to_relax(gm, (x,))
    assert mod["main"].ret_struct_info.dtype == str(dtype).removeprefix("torch.")
    (func,) = [fn for fn in mod.functions.values() if isinstance(fn, tirx.PrimFunc)]
    exps = calls(schedule_primfunc(func), "tirx.exp")
    assert exps and all(call.dtype == "float32" for call in exps)


def test_silu_result_feeds_add_and_graph_output():
    from torch_tilelang.fusion import kernel_count

    def model(x):
        activated = torch.nn.functional.silu(x)
        return activated + activated, activated

    gm = torch.fx.symbolic_trace(model)
    mod = fx_to_relax(gm, (torch.zeros(4),))
    assert kernel_count(mod) == 2


@pytest.mark.parametrize("policy", ["conservative", "ordered"])
def test_torch_compile_keeps_external_add_native(monkeypatch, policy):
    lib = torch.library.Library(f"tilelang_partition_{policy}", "FRAGMENT")
    lib.define("add(Tensor x, Tensor y) -> Tensor")
    calls = []

    def subtract(x, y):
        calls.append("vendor")
        return x - y

    lib.impl("add", subtract, "CPU")
    lib.impl("add", lambda x, y: torch.empty_like(x), "Meta")
    vendor_add = getattr(torch.ops, lib.ns).add.default

    def model(x, y):
        return torch.ops.aten.add.Tensor(vendor_add(x, y), y)

    backend = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy, strict=True))
    reports = []

    def capture(gm, inputs):
        run = backend(gm, inputs)
        reports.append(run.graph_report)
        return run

    compiled = torch.compile(model, backend=capture, fullgraph=True)
    x = torch.tensor([3.0])
    # Addition and subtraction agree on the first input used for validation.
    for count, y in enumerate((torch.zeros_like(x), torch.full_like(x, 2)), start=1):
        torch.testing.assert_close(compiled(x, y), x)
        assert calls == ["vendor"] * count
    (report,) = reports
    (part,) = report.partitions
    assert part.compiled and part.kernel_count == 1
    assert part.compiled_calls == 2 and part.fallback_calls == 0
    if policy == "ordered":
        assert part.targets == (str(torch.ops.aten.add.Tensor),)
        assert [node.target for node in report.native_nodes] == [str(vendor_add)]


@pytest.mark.parametrize("case", ["external", "external_packet", "rounding", "scalar_int", "out", "python_out"])
def test_partition_and_frontend_reject_unhandled_targets(case):
    from torch_tilelang.backend import _SupportedOperators

    graph = torch.fx.Graph()
    x, y = graph.placeholder("x"), graph.placeholder("y")
    if case in ("external", "external_packet"):
        lib = torch.library.Library(f"tilelang_{case}_test", "FRAGMENT")
        lib.define("add(Tensor x, Tensor y) -> Tensor")
        packet = getattr(torch.ops, lib.ns).add
        value = graph.call_function(packet if case == "external_packet" else packet.default, (x, y))
    elif case == "rounding":
        value = graph.call_function(torch.ops.aten.div.Tensor_mode, (x, y), {"rounding_mode": "trunc"})
    elif case == "scalar_int":
        value = graph.call_function(torch.ops.aten.add.int, (2, 3))
    else:
        target = torch.add if case == "python_out" else torch.ops.aten.add.out
        value = graph.call_function(target, (x, y), {"out": x})
    graph.output(value)
    assert not _SupportedOperators().is_node_supported({}, value)
    with pytest.raises(UnsupportedGraphError):
        fx_to_relax(torch.fx.GraphModule({}, graph), (torch.ones(4), torch.ones(4)))


def test_direct_import_checks_identity_of_inherited_converters():
    def neg(x):
        return x + 23

    graph = torch.fx.Graph()
    value = graph.call_function(neg, (graph.placeholder("x"),))
    graph.output(value)
    args = (torch.ones(4),)
    with pytest.raises(UnsupportedGraphError, match="external or opaque callable"):
        fx_to_relax(torch.fx.GraphModule({}, graph), args)
    for target in (torch.neg, operator.neg):
        value.target = target
        mod = fx_to_relax(torch.fx.GraphModule({}, graph), args)
        runner = build_runner(mod, kernel_compiler=_cpu_kernel_compiler)
        torch.testing.assert_close(runner(*args), target(*args))


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("form", ["module", "functional", "torch"])
def test_direct_import_only_elides_evaluation_dropout(training, form):
    if form == "module":
        fn = torch.nn.Sequential(torch.nn.Dropout()).train(training)
    elif form == "functional":
        def fn(x):
            return torch.nn.functional.dropout(x, training=training)
    else:
        def fn(x):
            return torch.dropout(x, 0.5, training)

    x = torch.arange(4.0)
    gm = torch.fx.symbolic_trace(fn)
    if training:
        with pytest.raises(UnsupportedGraphError, match="evaluation dropout"):
            fx_to_relax(gm, (x,))
    else:
        runner = build_runner(fx_to_relax(gm, (x,)), kernel_compiler=_cpu_kernel_compiler)
        assert runner.kernel_count == 0 and runner(x) is fn(x) is x


def test_partitioned_backend_keeps_unsupported_torch_operator(monkeypatch):
    backend = _cpu_backend(monkeypatch)
    gm = torch.fx.symbolic_trace(lambda x, y: torch.relu(torch.sin(x + y)))
    x, y = torch.randn(2, 4), torch.randn(2, 4)
    run = backend(gm, (x, y))
    torch.testing.assert_close(run(x, y), gm(x, y))
    assert len(run.graph_report.partitions) == 2
    assert all(part.compiled and part.kernel_count == 1 for part in run.graph_report.partitions)
    torch.testing.assert_close(run(x + 1, y), gm(x + 1, y))
    assert all(part.compiled_calls == 2 for part in run.graph_report.partitions)


def test_partition_reads_updated_module_buffers(monkeypatch):
    backend = _cpu_backend(monkeypatch)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("weight", torch.ones(2, 4))

        def forward(self, x):
            return torch.relu(x + self.weight)

    gm = torch.fx.symbolic_trace(Model())
    x = torch.randn(2, 4)
    run = backend(gm, (x,))
    torch.testing.assert_close(run(x), gm(x))
    gm.weight.add_(4)
    torch.testing.assert_close(run(x), gm(x))
    assert all(part.compiled_calls == 2 for part in run.graph_report.partitions)


@pytest.mark.parametrize("policy", ["conservative", "ordered"])
@pytest.mark.parametrize("location", ["activation", "graph"])
@pytest.mark.parametrize("kind", ["pre", "post"])
def test_module_forward_hooks_keep_the_original_graph(monkeypatch, location, kind, policy):
    backend = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy))
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    graph.output(graph.call_module("activation", (x,)))
    gm = torch.fx.GraphModule({"activation": torch.nn.ReLU()}, graph)
    module = gm.activation if location == "activation" else gm
    calls = []

    def pre_hook(_module, args):
        calls.append("pre")
        return (args[0] + 1,)

    def post_hook(_module, _args, output):
        calls.append("post")
        return output * 2

    if kind == "pre":
        module.register_forward_pre_hook(pre_hook)
    else:
        module.register_forward_hook(post_hook)
    first = torch.zeros(8)
    run = backend(gm, (first,))
    for value in (first, torch.ones_like(first)):
        expected = torch.relu(value + 1) if kind == "pre" else torch.relu(value) * 2
        torch.testing.assert_close(run(value), expected)
    assert len(calls) == 2
    assert not run.graph_report.partitions
    assert run.graph_report.fallback_reason
    with pytest.raises(UnsupportedGraphError, match="opaque effects"):
        make_backend(GraphConfig(strict=True, partition_policy=policy))(gm, (first,))
    with pytest.raises(UnsupportedGraphError, match="forward hooks"):
        fx_to_relax(gm, (first,))
    assert len(calls) == 2


def test_torch_compile_reuses_the_plan_for_new_tensor_values(monkeypatch):
    backend = _cpu_backend(monkeypatch)
    reports = []

    def capture(gm, inputs):
        run = backend(gm, inputs)
        reports.append(run.graph_report)
        return run

    def model(x, y):
        return torch.relu(x + y)

    compiled = torch.compile(model, backend=capture, fullgraph=True)
    x, y = torch.randn(2, 4), torch.randn(2, 4)
    torch.testing.assert_close(compiled(x, y), model(x, y))
    x.add_(4)
    torch.testing.assert_close(compiled(x, y), model(x, y))
    assert len(reports) == 1
    assert reports[0].partitions[0].compiled_calls == 2


def test_requires_grad_falls_back_but_no_grad_allows_inference(monkeypatch):
    backend = _cpu_backend(monkeypatch)
    gm = torch.fx.symbolic_trace(lambda x, y: x + y)
    x, y = torch.randn(2, 4, requires_grad=True), torch.randn(2, 4)
    run = backend(gm, (x, y))
    actual = run(x, y)
    assert actual.requires_grad
    assert run.graph_report.partitions[0].fallback_calls == 1
    with torch.no_grad():
        torch.testing.assert_close(run(x, y), gm(x, y))
    assert run.graph_report.partitions[0].compiled_calls == 1


def test_compile_failure_reports_eager_fallback(monkeypatch):
    def reject(_func, _config):
        raise UnsupportedGraphError("unsupported schedule")

    backend = _cpu_backend(monkeypatch, compiler=reject)
    gm = torch.fx.symbolic_trace(lambda x, y: x + y)
    x, y = torch.randn(2, 4), torch.randn(2, 4)
    run = backend(gm, (x, y))
    torch.testing.assert_close(run(x, y), gm(x, y))
    status = run.graph_report.partitions[0]
    assert not status.compiled and status.kernel_count == 0
    assert status.fallback_calls == 1
    assert not status.kernels
    assert "unsupported schedule" in status.fallback_reason


def test_profile_skips_generic_fusion_for_a_single_kernel(monkeypatch):
    import torch_tilelang.fusion as fusion

    monkeypatch.setattr(fusion, "make_fusion_candidate", lambda _: pytest.fail("no kernels to combine"))
    backend = _cpu_backend(monkeypatch, config=GraphConfig(fusion="profile"))
    gm = torch.fx.symbolic_trace(lambda x: x.relu())
    x = torch.randn(8)
    run = backend(gm, (x,))
    torch.testing.assert_close(run(x), gm(x))
    (part,) = run.graph_report.partitions
    assert part.kernel_count == 1 and part.compiled_calls == 1
    assert not part.fusion_decision.accepted and not part.fusion_decision.baseline_device_ms


@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_fusion_compilation_failure_preserves_a_diagnostic(monkeypatch, target):
    import torch_tilelang.fusion as fusion

    def reject(_mod):
        raise UnsupportedGraphError("unsupported fused layout")

    monkeypatch.setattr(fusion, "make_fusion_candidate", reject)
    backend = _cpu_backend(monkeypatch, config=GraphConfig(target=target, fusion="profile"))
    gm = torch.fx.symbolic_trace(lambda x, y: torch.relu(x + y))
    x, y = torch.randn(2, 4), torch.randn(2, 4)
    run = backend(gm, (x, y))
    torch.testing.assert_close(run(x, y), gm(x, y))
    status = run.graph_report.partitions[0]
    assert status.compiled
    assert not status.fusion_decision.accepted
    assert "candidate compilation failed" in status.fusion_decision.reason
    assert "unsupported fused layout" in status.fusion_decision.reason
    assert status.target_backend == target
    assert status.execution_backend == ("pto" if target == "pto" else "tvm_ffi")


def test_runtime_failure_is_not_retried_in_torch(monkeypatch):
    def fail(_func, _config):
        def kernel(*_args):
            raise RuntimeError("device execution failed")

        return kernel

    backend = _cpu_backend(monkeypatch, compiler=fail)
    gm = torch.fx.symbolic_trace(lambda x, y: x + y)
    x, y = torch.randn(2, 4), torch.randn(2, 4)
    run = backend(gm, (x, y))
    with pytest.raises(RuntimeError, match="device execution failed"):
        run(x, y)
    assert run.graph_report.partitions[0].fallback_calls == 0


def test_mutation_keeps_the_entire_original_graph():
    _require_native_ascend()

    def model(x):
        x.add_(1)
        return x + x

    gm = torch.fx.symbolic_trace(model)
    x = torch.randn(2, 4)
    run = make_backend()(gm, (x,))
    assert run.graph_report.fallback_reason
    assert run.graph_report.partitions == []
    expected_input = x.clone()
    expected = gm(expected_input)
    actual = run(x)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(x, expected_input)


def test_strict_backend_propagates_compilation_failure(monkeypatch):
    def reject(_func, _config):
        raise UnsupportedGraphError("unsupported schedule")

    backend = _cpu_backend(monkeypatch, config=GraphConfig(strict=True), compiler=reject)
    gm = torch.fx.symbolic_trace(lambda x, y: x + y)
    x, y = torch.randn(2, 4), torch.randn(2, 4)
    with pytest.raises(UnsupportedGraphError, match="unsupported schedule"):
        backend(gm, (x, y))(x, y)


@pytest.mark.parametrize("policy", ["conservative", "ordered"])
def test_strict_backend_requires_an_ascend_partition(policy):
    _require_native_ascend()
    gm = torch.fx.symbolic_trace(lambda x: torch.sin(x))
    with pytest.raises(UnsupportedGraphError, match="no supported Ascend partitions"):
        make_backend(GraphConfig(strict=True, partition_policy=policy))(gm, (torch.ones(8),))


@pytest.mark.parametrize(
    "options",
    [
        {"fusion": "always"},
        {"tile_size": 0},
        {"benchmark_repeats": 2},
        {"min_speedup": float("nan")},
        {"benchmark_backend": "wall"},
        {"execution_backend": "cython"},
        {"execution_backend": "nvrtc"},
    ],
)
def test_invalid_graph_options_fail_early(options):
    with pytest.raises(ValueError):
        GraphConfig(**options)


def test_non_npu_input_uses_explicit_fallback():
    _require_native_ascend()
    gm = torch.fx.symbolic_trace(lambda x, y: x + y)
    x, y = torch.randn(2, 4), torch.randn(2, 4)
    run = make_backend()(gm, (x, y))
    torch.testing.assert_close(run(x, y), gm(x, y))
    assert run.graph_report.partitions[0].fallback_reason
    assert not run.graph_report.partitions[0].compiled


def test_missing_ascend_backend_has_clear_diagnostic(monkeypatch):
    from tvm.target import Target

    monkeypatch.setattr(Target, "list_kinds", staticmethod(lambda: []))
    gm = torch.fx.symbolic_trace(lambda x, y: x + y)
    inputs = (torch.randn(2, 4), torch.randn(2, 4))
    with pytest.raises(UnsupportedGraphError, match="rebuild with USE_ASCEND=ON"):
        make_backend()(gm, inputs)


@pytest.mark.parametrize(
    ("target", "extra_args", "kwargs"),
    [
        (operator.iadd, (1,), {}),
        (torch.nn.functional.relu, (True,), {}),
        (torch.nn.functional.relu, (), {"inplace": True}),
        (torch.nn.functional.batch_norm, (None, None), {"training": True}),
    ],
)
def test_effects_gate_rejects_inplace_and_opaque_torch_calls(target, extra_args, kwargs):
    from torch_tilelang.backend import _has_unsafe_effects

    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    result = graph.call_function(target, (x, *extra_args), kwargs)
    graph.output(result)
    assert _has_unsafe_effects(torch.fx.GraphModule({}, graph))


def test_effects_gate_rejects_unknown_methods_randomness_and_overridden_modules():
    from torch_tilelang.backend import _has_unsafe_effects

    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    graph.output(graph.call_method("retain_grad", (x,)))
    assert _has_unsafe_effects(torch.fx.GraphModule({}, graph))

    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    graph.output(graph.call_function(torch.ops.aten.rand_like.default, (x,)))
    assert _has_unsafe_effects(torch.fx.GraphModule({}, graph))

    class DifferentReLU(torch.nn.ReLU):
        def forward(self, x):
            return x * 3

    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    graph.output(graph.call_module("activation", (x,)))
    assert _has_unsafe_effects(torch.fx.GraphModule({"activation": DifferentReLU()}, graph))


def test_execution_does_not_read_graph_metadata_after_construction():
    gm = torch.fx.symbolic_trace(lambda x, y: (torch.relu(x + y), (x * y, x)))
    x, y = torch.randn(2, 4), torch.randn(2, 4)
    runner = build_runner(fx_to_relax(gm, (x, y)), kernel_compiler=_cpu_kernel_compiler)

    class UnavailableIR:
        def __getattr__(self, name):
            raise AssertionError(f"Execution attempted to read IR attribute {name}")

    runner.main = runner.mod = UnavailableIR()
    for value in (x, x + 2):
        actual = runner(value, y)
        torch.testing.assert_close(actual, gm(value, y))
        assert actual[1][1] is value


def test_unused_call_output_is_released_and_duplicate_inputs_keep_identity():
    x = torch.randn(2, 4)
    original = fx_to_relax(torch.fx.symbolic_trace(lambda a, b: a + b), (x, x))
    add = next(func for func in original.functions.values() if isinstance(func, tirx.PrimFunc))
    builder = relax.BlockBuilder()
    gv = builder.add_func(add, "add")
    info = relax.TensorStructInfo((2, 4), "float32")
    a, b = relax.Var("a", info), relax.Var("b", info)
    with builder.function("main", [a, b]):
        builder.emit(relax.call_tir(gv, (a, b), out_sinfo=info))
        result = builder.emit(relax.call_tir(gv, (a, a), out_sinfo=info))
        builder.emit_func_output(result)
    refs = []

    def compile_kernel(func, config):
        kernel = _cpu_kernel_compiler(func, config)

        def run(*args):
            if refs:
                assert refs[0]() is None
                assert args[0] is args[1]
            refs.append(weakref.ref(args[-1]))
            kernel(*args)
        return run

    runner = build_runner(builder.get(), kernel_compiler=compile_kernel)
    actual = runner(x, x + 1)
    torch.testing.assert_close(actual, x + x)
    assert len(refs) == 2


def test_multi_output_kernel_projection_and_nested_aliases():
    buffers = [tirx.decl_buffer((2, 4), "float32", name=name) for name in ("input", "first", "second")]
    pair = tirx.PrimFunc([b.data for b in buffers], tirx.Evaluate(0), buffer_map={b.data: b for b in buffers})
    builder = relax.BlockBuilder()
    gv = builder.add_func(pair.with_attr("global_symbol", "pair"), "pair")
    info = relax.TensorStructInfo((2, 4), "float32")
    xvar = relax.Var("x", info)
    with builder.function("main", [xvar]):
        pair_value = builder.emit(relax.call_tir(gv, (xvar,), out_sinfo=[info, info]))
        first = builder.emit(relax.TupleGetItem(pair_value, 0))
        second = builder.emit(relax.TupleGetItem(pair_value, 1))
        builder.emit_func_output(relax.Tuple([first, relax.Tuple([second, xvar, first])]))

    def compile_pair(func, config):
        def run(x, a, b):
            a.copy_(x + 1)
            b.copy_(x * 2)
        return run

    x = torch.randn(2, 4)
    runner = build_runner(builder.get(), kernel_compiler=compile_pair)
    first = runner(x)
    second = runner(x + 3)
    torch.testing.assert_close(first, (x + 1, (x * 2, x, x + 1)))
    torch.testing.assert_close(second, (x + 4, ((x + 3) * 2, x + 3, x + 4)))
    assert first[0] is first[1][2] and first[1][1] is x
    assert first[0].data_ptr() != second[0].data_ptr()
    assert first[1][0].data_ptr() != second[1][0].data_ptr()


def test_repeated_constant_is_loaded_once_per_request(monkeypatch):
    import numpy as np

    info = relax.TensorStructInfo((2, 4), "float32")
    xvar = relax.Var("x", info)
    constant = relax.const(np.arange(8, dtype="float32").reshape(2, 4))
    builder = relax.BlockBuilder()
    with builder.function("main", [xvar]):
        builder.emit_func_output(relax.Tuple([constant, relax.Tuple([constant, xvar])]))
    copies = []
    source = torch.arange(8, dtype=torch.float32).reshape(2, 4)

    class ConstantTransfer:
        def to(self, *, device):
            copies.append(device)
            return source.to(device=device)

    # Count logical constant transfers, not Torch's internal redispatch of
    # Tensor.to under the device context.
    monkeypatch.setattr(torch, "from_dlpack", lambda value: ConstantTransfer())
    runner = build_runner(builder.get(), kernel_compiler=lambda *args: pytest.fail("No kernel expected"))
    x = torch.randn(2, 4)
    for _ in range(2):
        before = len(copies)
        actual = runner(x)
        assert len(copies) == before + 1
        torch.testing.assert_close(actual[0], source)
        assert actual[0] is actual[1][0] and actual[1][1] is x


def test_overlapping_requests_have_independent_execution_slots():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    barrier = Barrier(2)

    def compile_kernel(func, config):
        kernel = _cpu_kernel_compiler(func, config)
        name = str(func.attrs["global_symbol"])

        def run(*args):
            if name.startswith("add"):
                barrier.wait(timeout=10)
            kernel(*args)
        return run

    model = torch.fx.symbolic_trace(lambda x, y: torch.relu(x + y) * y)
    x, y = torch.randn(2, 4), torch.randn(2, 4)
    runner = build_runner(fx_to_relax(model, (x, y)), kernel_compiler=compile_kernel)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(runner, x, y)
        second = pool.submit(runner, x + 3, y + 1)
        torch.testing.assert_close(first.result(), model(x, y))
        torch.testing.assert_close(second.result(), model(x + 3, y + 1))


def test_failed_signature_preserves_cached_runner_report(monkeypatch):
    from unittest.mock import Mock

    compiler = Mock(wraps=_cpu_kernel_compiler)
    backend = _cpu_backend(monkeypatch, config=GraphConfig(strict=True), compiler=compiler)
    model = torch.fx.symbolic_trace(lambda x: x + 1)
    x = torch.randn(4)
    run = backend(model, (x,))
    torch.testing.assert_close(run(x), model(x))
    status, = run.graph_report.partitions
    with pytest.raises(UnsupportedGraphError, match="float16, bfloat16, float32, int32, and int64"):
        run(x.double())

    assert status.compiled and status.kernel_count == 1
    assert status.compiled_calls == 1 and status.fallback_calls == 0
    torch.testing.assert_close(run(x), model(x))
    assert status.compiled_calls == 2 and status.fallback_calls == 0
    compiler.assert_called_once()


def test_overlapping_signatures_count_the_selected_runners(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from torch_tilelang.backend import PartitionReport, _CompiledPartition

    _cpu_backend(monkeypatch)
    model = torch.fx.symbolic_trace(lambda x: x + 1)
    status = PartitionReport("add")
    partition = _CompiledPartition(model, GraphConfig(), status)
    compile_lock = partition._compile_lock
    first_unlocked, resume = Event(), Event()

    class PauseAfterFirstUnlock:
        def __enter__(self):
            compile_lock.acquire()

        def __exit__(self, *exc):
            compile_lock.release()
            if not first_unlocked.is_set():
                first_unlocked.set()
                assert resume.wait(timeout=10)

    partition._compile_lock = PauseAfterFirstUnlock()
    x = torch.randn(4)
    with ThreadPoolExecutor(max_workers=1) as pool:
        compiled = pool.submit(partition, x)
        try:
            assert first_unlocked.wait(timeout=10)
            torch.testing.assert_close(partition(x.double()), model(x.double()))
        finally:
            resume.set()
        torch.testing.assert_close(compiled.result(), model(x))
    assert status.compiled_calls == 1 and status.fallback_calls == 1


def _trace_ordered(fn, *args):
    from torch.fx.experimental.proxy_tensor import make_fx

    # Propagate shape, stride and storage offset without touching the actual cache.
    return make_fx(fn, tracing_mode="fake")(*args)


def _assert_ordered_calls(report, count, num_partitions=2):
    assert not report.fallback_reason
    assert len(report.partitions) == num_partitions
    for part in report.partitions:
        assert part.compiled and part.kernel_count > 0
        assert part.compiled_calls == count and part.fallback_calls == 0
        assert part.node_names and part.targets


def test_ordered_policy_is_explicit():
    assert GraphConfig().partition_policy == "conservative"
    with pytest.raises(ValueError, match="partition_policy"):
        GraphConfig(partition_policy="unordered")


@pytest.mark.parametrize("policy", ["conservative", "ordered"])
def test_aten_out_overload_keeps_write_and_alias(monkeypatch, policy):
    def model(x, y):
        written = torch.ops.aten.add.out(x, y, out=x)
        return written, torch.ops.aten.add.Tensor(written, y)

    x, y = torch.tensor([3.0]), torch.tensor([2.0])
    gm = _trace_ordered(model, x, y)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy))(gm, [x, y])
    written, result = run(x, y)
    assert written is x
    torch.testing.assert_close(x, torch.tensor([5.0]))
    torch.testing.assert_close(result, torch.tensor([7.0]))
    if policy == "conservative":
        assert run.graph_report.fallback_reason and not run.graph_report.partitions
    else:
        (part,) = run.graph_report.partitions
        assert part.targets == (str(torch.ops.aten.add.Tensor),)
        assert part.compiled_calls == 1 and part.fallback_calls == 0
        assert [n.target for n in run.graph_report.native_nodes] == [str(torch.ops.aten.add.out)]


@pytest.mark.parametrize("policy", ["conservative", "ordered"])
@pytest.mark.parametrize("form", ["positional", "keyword", "module", "aten_inplace", "aten_out"])
@pytest.mark.parametrize("fn, module", [(torch.nn.functional.silu, torch.nn.SiLU), (torch.nn.functional.relu, torch.nn.ReLU)])
def test_mutating_activation_writes_once_and_preserves_alias(monkeypatch, policy, form, fn, module):
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp
    from torch_tilelang.backend import _SupportedOperators

    graph = torch.fx.Graph()
    modules = {}
    arg = graph.placeholder("x")
    if form == "positional":
        written = graph.call_function(fn, (arg, True))
    elif form == "keyword":
        written = graph.call_function(fn, (arg,), {"inplace": True})
    elif form == "module":
        modules["activation"] = module(inplace=True)
        written = graph.call_module("activation", (arg,))
    elif form == "aten_inplace":
        written = graph.call_function(getattr(torch.ops.aten, fn.__name__ + "_").default, (arg,))
    else:
        written = graph.call_function(getattr(torch.ops.aten, fn.__name__).out, (arg,), {"out": arg})
    squared = graph.call_function(torch.ops.aten.square.default, (arg,))
    graph.output((written, squared))
    gm = torch.fx.GraphModule(modules, graph)
    x = torch.tensor([-2.0, 0.0, 3.0])
    FakeTensorProp(gm).propagate(x)
    assert not _SupportedOperators().is_node_supported(modules, written)
    with pytest.raises(UnsupportedGraphError):
        fx_to_relax(gm, (x,))

    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy))(gm, [x])
    expected = x.clone()
    for _ in range(2):
        expected = fn(expected)
        alias, result = run(x)
        assert alias is x
        torch.testing.assert_close(x, expected)
        torch.testing.assert_close(result, expected.square())
    if policy == "ordered":
        (part,) = run.graph_report.partitions
        assert part.targets == (str(torch.ops.aten.square.default),)
        assert part.compiled_calls == 2 and part.fallback_calls == 0
        assert [node.name for node in run.graph_report.native_nodes] == [written.name]
    else:
        assert run.graph_report.fallback_reason and not run.graph_report.partitions


def test_ordered_preserves_mutation_through_overlapping_inputs(monkeypatch):
    def step(cache, overlapping):
        before = cache.square()
        target = overlapping[1:]
        old_window = torch.relu(target)
        target.add_(1)
        after = cache + cache
        return before, after, target, old_window

    cache = torch.arange(9, dtype=torch.float32)
    expected = cache.clone()
    gm = _trace_ordered(step, cache, cache[1:])
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy="ordered", strict=True))(gm, [cache, cache[1:]])
    first = None
    for _ in range(2):
        actual = run(cache, cache[1:])
        torch.testing.assert_close(actual, step(expected, expected[1:]))
        torch.testing.assert_close(cache, expected)
        assert actual[2].untyped_storage().data_ptr() == cache.untyped_storage().data_ptr()
        assert actual[2].storage_offset() == 2
        if first is None:
            first = actual[0], actual[0].clone()
    torch.testing.assert_close(*first)
    _assert_ordered_calls(run.graph_report, 2, num_partitions=3)
    native = [n.name for n in run.graph_report.native_nodes]
    expected_native = (torch.ops.aten.slice.Tensor, torch.ops.aten.add_.Tensor)
    assert native == [n.name for n in gm.graph.nodes if n.target in expected_native]
    assert all(n.target and n.reason for n in run.graph_report.native_nodes)


@pytest.mark.parametrize("policy", ["ordered", "conservative"])
def test_standalone_transpose_stays_native(monkeypatch, policy):
    x = torch.arange(35.0).view(5, 7)
    gm = _trace_ordered(lambda x: x.t(), x)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy))(gm, (x,))
    view = run(x)
    torch.testing.assert_close(view, x.t(), check_stride=True)
    assert view.data_ptr() == x.data_ptr()
    assert not run.graph_report.partitions
    if policy == "ordered":
        assert [node.target for node in run.graph_report.native_nodes] == ["aten.t.default"]


@pytest.mark.parametrize("policy", ["ordered", "conservative"])
def test_partition_keeps_writes_through_transpose_in_program_order(monkeypatch, policy):
    def step(x):
        view = x.t()
        before = torch.relu(view)
        view.add_(11)
        return view, before, torch.relu(view)

    x = torch.arange(-18.0, 17.0).view(5, 7)
    reference = x.clone()
    gm = _trace_ordered(step, x)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy), compiler=_cpu_layout_kernel_compiler)(gm, (x,))
    for _ in range(2):
        actual = run(x)
        expected = step(reference)
        torch.testing.assert_close(actual, expected, check_stride=True)
        torch.testing.assert_close(x, reference)
        assert actual[0].data_ptr() == x.data_ptr()
    report = run.graph_report
    if policy == "ordered":
        _assert_ordered_calls(report, 2)
        assert [node.target for node in report.native_nodes] == ["aten.add_.Tensor"]
    else:
        assert report.fallback_reason and not report.partitions


@pytest.mark.parametrize("policy", ["ordered", "conservative"])
@pytest.mark.parametrize(
    "make_args,model",
    [
        pytest.param(lambda x: (x[1::2],), torch.relu, id="strided_relu"),
        pytest.param(lambda x: (x[1:257].view(16, 16).t(),), torch.relu, id="offset_transpose"),
        pytest.param(lambda x: (x[:272].view(16, 17)[:, :16].t(),), torch.relu, id="padded_transpose"),
        pytest.param(lambda x: (x[:16].expand(4, 16),), torch.relu, id="expanded_matrix"),
        pytest.param(lambda x: (x[:256].view(16, 16).t(),), torch.exp, id="transpose_exp"),
        pytest.param(lambda x: (x[:256].view(16, 16).t(),), lambda x: x.sum(-1), id="transpose_sum"),
        pytest.param(lambda x: (x[:256].view(16, 16).t(), torch.eye(16, dtype=x.dtype)), torch.mm, id="transpose_gemm"),
        pytest.param(lambda x: (x.as_strided((3, 1), (1, 19), 1),), torch.relu, id="singleton_stride"),
        pytest.param(lambda x: (torch._neg_view(x[1:]),), torch.relu, id="lazy_negative"),
        pytest.param(lambda x: (x[1:257].view(16, 16), torch.eye(16, dtype=x.dtype)), torch.mm, id="offset_gemm"),
        pytest.param(lambda x: (x[1:257].view(16, 16),), lambda x: x.sum(-1), id="offset_sum"),
    ],
)
def test_unsupported_view_inputs_stay_native(monkeypatch, policy, make_args, model):
    args = make_args(torch.arange(513, dtype=torch.float16))
    # Keep the direct operand in FX. Tracing a lazy negative tensor would
    # insert aten.clone before ReLU and feed it a fresh, supported input.
    gm = _trace_ordered(model, *(value.resolve_neg() for value in args))
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy))(gm, args)
    torch.testing.assert_close(run(*args), model(*args), check_stride=True)
    report = run.graph_report
    assert report.fallback_reason or report.partitions
    assert all(part.compiled_calls == 0 and part.fallback_calls == 1 for part in report.partitions)
    if policy == "ordered":
        (native,) = report.native_nodes
        assert native.name == next(node.name for node in gm.graph.nodes if node.op == "call_function")


def test_ordered_vendor_void_write_and_vendor_add_execute_once(monkeypatch):
    # The name "add" is deliberately shared with ATen; this vendor's op subtracts.
    lib = torch.library.Library("tilelang_ordered_test", "FRAGMENT")
    lib.define("store(Tensor(a!) dst) -> ()")
    lib.define("add(Tensor lhs, Tensor rhs) -> Tensor")
    calls = []

    def store(dst):
        calls.append("store")
        dst.add_(1)

    def vendor_add(lhs, rhs):
        calls.append("vendor")
        return lhs - rhs

    lib.impl("store", store, "CPU")
    lib.impl("store", lambda dst: None, "Meta")
    lib.impl("add", vendor_add, "CPU")
    lib.impl("add", lambda lhs, rhs: torch.empty_like(lhs), "Meta")
    ops = torch.ops.tilelang_ordered_test

    def step(cache, overlap):
        before = cache.square()
        ops.store.default(overlap)
        adjusted = ops.add.default(cache, before)
        return before, adjusted.square()

    cache = torch.arange(8, dtype=torch.float32)
    expected = cache.clone()
    gm = _trace_ordered(step, cache, cache[1:])
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy="ordered", strict=True))(gm, [cache, cache[1:]])
    assert not calls
    for count in (1, 2):
        before = expected.square()
        expected[1:].add_(1)
        torch.testing.assert_close(run(cache, cache[1:]), (before, (expected - before).square()))
        torch.testing.assert_close(cache, expected)
        assert calls == ["store", "vendor"] * count
    _assert_ordered_calls(run.graph_report, 2)
    assert [n.name for n in run.graph_report.native_nodes] == [
        n.name for n in gm.graph.nodes if n.target in (ops.store.default, ops.add.default)
    ]


def test_ordered_random_boundary_preserves_rng_state(monkeypatch):
    def sample(x):
        before = x.square()
        noise = torch.rand_like(x)
        return (noise + before) * x

    x = torch.arange(8, dtype=torch.float32)
    gm = _trace_ordered(sample, x)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy="ordered", strict=True))(gm, [x])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(326)
        expected = [sample(x), sample(x)]
        expected_state = torch.random.get_rng_state()
        torch.manual_seed(326)
        torch.testing.assert_close([run(x), run(x)], expected)
        assert torch.equal(torch.random.get_rng_state(), expected_state)
    _assert_ordered_calls(run.graph_report, 2)
    native = [n.name for n in run.graph_report.native_nodes]
    assert native == [n.name for n in gm.graph.nodes if n.target == torch.ops.aten.rand_like.default]


def test_ordered_runtime_failure_does_not_repeat_earlier_write(monkeypatch):
    def step(cache):
        before = cache + cache
        cache.add_(1)
        return before, cache * cache

    def compile_kernel(func, config):
        if "multiply" in str(func.attrs["global_symbol"]):
            def fail(*args):
                raise RuntimeError("device execution failed after the write")

            return fail
        return _cpu_kernel_compiler(func, config)

    cache = torch.zeros(8)
    gm = _trace_ordered(step, cache)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy="ordered"), compiler=compile_kernel)(gm, [cache])
    with pytest.raises(RuntimeError, match="device execution failed after the write"):
        run(cache)
    torch.testing.assert_close(cache, torch.ones_like(cache))
    assert all(part.fallback_calls == 0 for part in run.graph_report.partitions)


@pytest.mark.parametrize("policy", ["conservative", "ordered"])
def test_global_module_hook_observes_original_calls(monkeypatch, policy):
    gm = _trace_ordered(lambda x: x.square(), torch.ones(4))
    calls = []

    def replace_result(module, args, output):
        calls.append(module)
        return output + 3

    backend = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy))
    with torch.nn.modules.module.register_module_forward_hook(replace_result):
        run = backend(gm, [torch.ones(4)])
        assert run.graph_report.fallback_reason
        torch.testing.assert_close(run(torch.ones(4)), torch.full((4,), 4.0))
    assert calls == [gm]


@pytest.mark.parametrize("policy", ["conservative", "ordered"])
@pytest.mark.parametrize("kind", ["pre", "post"])
def test_exported_graph_fallback_preserves_root_hook(monkeypatch, policy, kind):
    x = torch.tensor([2.0])
    gm = torch._dynamo.export(lambda x: x.square())(x).graph_module
    backend = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy))
    calls = []

    def pre_hook(module, args):
        calls.append(module)
        return (args[0] + 1,)

    def post_hook(module, args, output):
        calls.append(module)
        return output + 1

    handle = gm.register_forward_pre_hook(pre_hook) if kind == "pre" else gm.register_forward_hook(post_hook)
    with handle:
        run = backend(gm, [x])
        assert run.graph_report.fallback_reason
        torch.testing.assert_close(run(x), torch.tensor([9.0 if kind == "pre" else 5.0]))
    assert calls == [gm]


def test_exported_graph_preserves_hook_with_reused_compile_id(monkeypatch):
    from dataclasses import replace
    from torch._guards import CompileContext, compile_context

    x = torch.tensor([2.0])
    gm = torch._dynamo.export(lambda x: x.square())(x).graph_module
    backend = _cpu_backend(monkeypatch)
    # Dynamo may reuse the same frame and compile numbers after a reset.
    reused_id = replace(gm.meta["dynamo_compile_id"])
    with gm.register_forward_hook(lambda module, args, output: output + 1):
        with compile_context(CompileContext(reused_id)):
            run = backend(gm, [x])
        torch.testing.assert_close(run(x), x.square() + 1)


@pytest.mark.parametrize("policy", ["conservative", "ordered"])
def test_exported_graph_late_global_hook_observes_root(monkeypatch, policy):
    x = torch.tensor([2.0])
    gm = torch._dynamo.export(lambda x: x.square())(x).graph_module
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy))(gm, [x])
    torch.testing.assert_close(run(x), x.square())
    assert any(part.compiled_calls for part in run.graph_report.partitions)
    calls = []

    def hook(module, args, output):
        calls.append(module)
        return output + 1

    with torch.nn.modules.module.register_module_forward_hook(hook):
        torch.testing.assert_close(run(x), x.square() + 1)
        assert run.graph_report.fallback_reason
    assert calls == [gm]


@pytest.mark.parametrize("policy", ["conservative", "ordered"])
@pytest.mark.parametrize("warmup", [False, True])
@pytest.mark.parametrize("kind", ["pre", "post"])
def test_dynamo_function_hides_internal_modules_from_global_hooks(monkeypatch, policy, warmup, kind):
    calls = []
    backend = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy))

    def model(x):
        return x.square()

    def pre_hook(module, args):
        calls.append(module)
        return (args[0] + 3,)

    def post_hook(module, args, output):
        calls.append(module)
        if isinstance(output, torch.Tensor):
            return output + 3

    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    x = torch.tensor([1.0, -2.0])
    if warmup:
        torch.testing.assert_close(compiled(x), model(x))
    hooks = torch.nn.modules.module
    handle = hooks.register_module_forward_pre_hook(pre_hook) if kind == "pre" else hooks.register_module_forward_hook(post_hook)
    with handle:
        torch.testing.assert_close(compiled(x), model(x))
        assert calls == []
    torch.testing.assert_close(compiled(x), model(x))


def test_repeated_binary_operand_has_unique_kernel_abi_names(monkeypatch):
    inputs_seen = []

    def compile_kernel(func, config):
        names = [func.buffer_map[p].data.name for p in func.params[:-1]]
        inputs_seen.append(names)
        return _cpu_kernel_compiler(func, config)

    x = torch.tensor([float("nan"), float("inf"), -float("inf"), -0.0, 2.0])
    gm = torch.fx.symbolic_trace(lambda x: x - x)
    run = _cpu_backend(monkeypatch, config=GraphConfig(strict=True), compiler=compile_kernel)(gm, [x])
    actual = run(x)
    torch.testing.assert_close(actual, x - x, equal_nan=True)
    (names,) = inputs_seen
    assert len(names) == len(set(names)) == 2


@pytest.mark.parametrize("policy", ["conservative", "ordered"])
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("dtype,value,scalar", [(torch.float16, -65504, 65536), (torch.bfloat16, -256, 257)])
def test_cpu_partition_checks_scalar_rounding_before_validation(monkeypatch, policy, strict, dtype, value, scalar):
    def model(x, scale):
        return x + scale

    x = torch.ones(4, dtype=dtype)
    scale = torch.ones((), dtype=torch.float32)
    gm = _trace_ordered(model, x, scale)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy, strict=strict))(gm, [x, scale])
    monkeypatch.setattr("torch_tilelang.fusion.validate_runner", lambda *a, **kw: pytest.fail("CPU ran numerical validation"))
    if strict:
        with pytest.raises(UnsupportedGraphError, match="Ascend-specific rounding"):
            run(x, scale)
        return

    for inputs in ((x, scale), (x * value, scale * scalar)):
        torch.testing.assert_close(run(*inputs), model(*inputs), rtol=0, atol=0)
    part, = run.graph_report.partitions
    assert part.compiled_calls == 0 and part.fallback_calls == 2
    assert "Ascend-specific rounding" in part.fallback_reason


def test_ordered_softmax_keeps_positional_accumulation_dtype(monkeypatch):
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp

    def model(x):
        return torch.relu(torch.softmax(x + x, -1, torch.float32))

    x = torch.tensor([-0.75, 0.5, 0.75], dtype=torch.float16)
    gm = torch.fx.symbolic_trace(model)
    FakeTensorProp(gm).propagate(x)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy="ordered", strict=True))(gm, [x])
    torch.testing.assert_close(run(x), model(x), rtol=0, atol=0)
    _assert_ordered_calls(run.graph_report, 1)
    assert [n.name for n in run.graph_report.native_nodes] == [n.name for n in gm.graph.nodes if n.target is torch.softmax]


def test_ordered_standalone_cast_uses_runtime_dtype_of_vendor_output(monkeypatch):
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp

    lib = torch.library.Library("tilelang_ordered_test", "FRAGMENT")
    lib.define("vendor_output(Tensor x) -> Tensor")
    actual_outputs = []

    def vendor(x):
        result = x + 1
        actual_outputs.append(result)
        return result

    # The model's vendor fake implementation reports a BF16 tensor even when
    # the device operator produces FP32. Its .float() then returns the input.
    lib.impl("vendor_output", vendor, "CPU")
    lib.impl("vendor_output", lambda x: torch.empty_like(x, dtype=torch.bfloat16), "Meta")
    op = torch.ops.tilelang_ordered_test.vendor_output.default

    def model(x):
        value = op(x).float()
        bounded = torch.sin(x)
        return value, torch.relu(bounded.half())

    x = torch.arange(7, dtype=torch.float32)
    gm = torch.fx.symbolic_trace(model)
    FakeTensorProp(gm).propagate(x)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy="ordered", strict=True))(gm, [x])
    value, activated = run(x)
    assert len(actual_outputs) == 1 and value is actual_outputs[0]
    torch.testing.assert_close(value, x + 1)
    torch.testing.assert_close(activated, torch.relu(torch.sin(x).half()))
    part, = run.graph_report.partitions
    assert set(part.node_names) == {n.name for n in gm.graph.nodes if n.target in ("half", torch.relu)}
    assert part.compiled and part.compiled_calls == 1 and not part.fallback_calls
    assert [n.name for n in run.graph_report.native_nodes] == [n.name for n in gm.graph.nodes if n.target in (op, "float", torch.sin)]


@pytest.mark.parametrize("policy", ["ordered", "conservative"])
@pytest.mark.parametrize("through_cast", [False, True])
def test_cached_batched_linear_rechecks_input_view_dispatch(monkeypatch, policy, through_cast):
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp

    def model(x, weight):
        return torch.nn.functional.linear(x.float() if through_cast else x, weight)

    compilations = []

    def compiler(func, config):
        compilations.append(func)
        return lambda x, weight, out: out.copy_(torch.nn.functional.linear(x, weight))

    x, weight = torch.randn(2, 3, 7), torch.randn(5, 7)
    backend = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy), compiler=compiler)
    gm = torch.fx.symbolic_trace(model)
    FakeTensorProp(gm).propagate(x, weight)
    run = backend(gm, (x, weight))
    part, = run.graph_report.partitions
    torch.testing.assert_close(run(x, weight), model(x, weight))
    # The projection flattens only x. A change on the weight must not evict the plan.
    weight.view = lambda *args: pytest.fail("Unexpected weight view")
    torch.testing.assert_close(run(x, weight), model(x, weight))
    assert len(compilations) == 1 and part.compiled_calls == 2

    x.view = lambda *args: pytest.fail("Unexpected input view")
    torch.testing.assert_close(run(x, weight), model(x, weight))
    assert part.fallback_calls == 1 and "dispatch" in part.fallback_reason
    del x.view
    torch.testing.assert_close(run(x, weight), model(x, weight))
    assert part.compiled_calls == 3 and part.fallback_reason is None


@pytest.mark.parametrize("strict", [False, True])
def test_input_reshape_checks_dispatch_before_validation(monkeypatch, strict):
    def model(x):
        return torch.relu(torch.reshape(x, (-1,)))

    x = torch.randn(2, 3)
    backend = _cpu_backend(monkeypatch, config=GraphConfig(strict=strict))
    run = backend(torch.fx.symbolic_trace(model), (x,))
    part, = run.graph_report.partitions
    x.view = lambda *args: pytest.fail("Unexpected input view")
    if strict:
        with pytest.raises(UnsupportedGraphError, match="dispatch"):
            run(x)
    else:
        torch.testing.assert_close(run(x), model(x))
        assert part.fallback_calls == 1 and "dispatch" in part.fallback_reason
    del x.view
    torch.testing.assert_close(run(x), model(x))
    assert part.compiled_calls == 1 and part.fallback_reason is None


def test_reshape_view_shares_storage_without_kernel():
    from torch_tilelang.fx_views import materialize_views

    x = torch.arange(48.0).view(2, 24)
    gm = _trace_ordered(lambda t: t.view(2, 3, 8), x)
    materialize_views(gm)
    mod = fx_to_relax(gm, [x])
    runner = build_runner(mod, kernel_compiler=_cpu_kernel_compiler)
    result = runner(x)
    assert runner.kernel_count == 0
    assert result.data_ptr() == x.data_ptr()
    assert result.shape == (2, 3, 8)
    result[0, 1, 0] = -5
    assert x[0, 8] == -5


def test_reshape_does_not_reinterpret_noncontiguous_input():
    from torch_tilelang.fx_views import materialize_views
    from torch_tilelang.fx_ops import reshape_contiguous

    x = torch.randn(3, 4).t()
    # make_fx decomposes a copying reshape into clone + a legal view.
    gm = torch.fx.symbolic_trace(lambda t: t.reshape(-1))
    source, reshape, _ = gm.graph.nodes
    source.meta["val"] = x
    reshape.meta["val"] = x.reshape(-1)
    materialize_views(gm)
    assert all(n.target is not reshape_contiguous for n in gm.graph.nodes)
    torch.testing.assert_close(gm(x), x.reshape(-1))


@pytest.mark.parametrize("shared", [False, True])
def test_bmm_fold_only_single_use_rhs(shared):
    from torch_tilelang.fx_views import rewrite_bmm_transposes
    from torch_tilelang.fx_ops import bmm_nt

    def f(x, y):
        rhs = y.transpose(-2, -1)
        out = torch.bmm(x, rhs)
        return (rhs, out) if shared else out

    x, y = torch.randn(2, 4, 16), torch.randn(2, 7, 16)
    gm = _trace_ordered(f, x, y)
    rewrite_bmm_transposes(gm, {})
    assert sum(n.target is bmm_nt for n in gm.graph.nodes) == int(not shared)
    torch.testing.assert_close(gm(x, y), f(x, y))
    if shared:
        assert gm(x, y)[0].data_ptr() == y.data_ptr()


def test_reshape_view_before_native_write_preserves_alias(monkeypatch):
    def step(x):
        flat = x.view(-1)
        flat.add_(2)
        return x, flat, x.square()

    x = torch.randn(3, 4)
    ref = x.clone()
    gm = _trace_ordered(step, x)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy="ordered", strict=True))(gm, [x])
    actual = run(x)
    torch.testing.assert_close(actual, step(ref))
    assert actual[1].data_ptr() == x.data_ptr()
    assert run.graph_report.partitions[0].kernel_count == 1


@pytest.mark.parametrize("policy", ["ordered", "conservative"])
def test_kernel_symbols_describe_implementation_and_preserve_launch_order(monkeypatch, policy):
    import json
    from dataclasses import asdict
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp
    from torch_tilelang.compat.tilelang import named_primfunc

    def compiler(func, cfg):
        kernel = _cpu_kernel_compiler(func, cfg)
        kernel.prim_func = named_primfunc(func, cfg)
        return kernel

    backend = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy), compiler=compiler)
    gm = torch.fx.symbolic_trace(lambda x: torch.relu(torch.relu(x) + x))
    ids = []
    for size, dtype in [(4, torch.float32), (8, torch.float32), (4, torch.float16), (4, torch.float32)]:
        x = torch.randn(2, size, dtype=dtype)
        FakeTensorProp(gm).propagate(x)
        run = backend(gm, (x,))
        torch.testing.assert_close(run(x), gm(x))
        report, = run.graph_report.partitions
        assert report.node_names == ("relu", "add", "relu_1")
        assert report.kernel_count == len(report.kernels) == 3
        first, middle, last = report.kernels
        assert first == last
        assert middle.name == f"add_{middle.kernel_id}_kernel"
        assert first.name == f"relu_{first.kernel_id}_kernel"
        assert len(first.kernel_id) == 8
        assert first.buffer_shapes == ((2, size), (2, size))
        assert first.buffer_dtypes == (str(dtype).removeprefix("torch."),) * 2
        ids.append(first.kernel_id)
        json.dumps(asdict(run.graph_report))
    assert ids[0] == ids[-1] and len(set(ids)) == 3


def test_kernel_id_ignores_symbol_but_tracks_compilation_context():
    from torch_tilelang.compat.tilelang import named_primfunc

    gm = torch.fx.symbolic_trace(lambda x: torch.relu(x))
    func = fx_to_relax(gm, (torch.randn(2, 4),))["relu"]

    def digest(symbol, target="ascend", execution="tvm_ffi"):
        config = GraphConfig(target=target, execution_backend=execution)
        named = named_primfunc(func.with_attr("global_symbol", symbol), config)
        return str(named.attrs["global_symbol"]).removeprefix(symbol + "_")

    original = digest("relu")
    assert original == digest("other")
    assert original != digest("relu", target="pto", execution="pto")
