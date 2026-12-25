"""Checked FX import, optional dataflow rewrites and final Relax legalization."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from functools import partial
from itertools import dropwhile

import torch

from tilelang import tvm
from tvm import relax, tirx
from tvm.relax.frontend.torch.fx_translator import TorchFXImporter

from .capabilities.elementwise import require_positional_operands
from .capabilities.registry import MODULES, require_supported
from .config import _ScheduleConfig
from .debug import record
from .errors import UnsupportedGraphError
from .fx_embedding_bag import ATEN_BAGS, BAG_NAMES, materialize_embedding_bag_outputs
from .fx_ops import (
    accepts_offset_input, addmm_partition_reason, autocast_dtype, check_fp32_matmul, example_value, function_name,
    gemm_precision_reason, has_global_forward_hooks, is_matrix_op, is_plain_module, is_plain_tensor, native_function_reason,
    npu_autocast_constraint, tensor_effect_reason, transpose_view_input,
)
from .fx_views import is_reshape_call, materialize_views
from .layout import (
    ASCEND_SCALAR_ROUNDING_ATTR, FP32_MATMUL_ATTR, NPU_AUTOCAST_ATTR, RESHAPE_OUTPUT_SYMBOL, RESHAPE_VIEW_SYMBOL,
    accepts_input_device, compute_device, input_layout_reason,
)
from .lowering import elementwise, indexing, matrix, reduction, rewrites, views


_CONVERTERS = elementwise.CONVERTERS | indexing.CONVERTERS | matrix.CONVERTERS | reduction.CONVERTERS | views.CONVERTERS
_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _has_forward_hooks(gm: torch.fx.GraphModule) -> bool:
    return has_global_forward_hooks() or any(module._forward_hooks or module._forward_pre_hooks for module in gm.modules())


def validate_inputs(
    inputs: Sequence[object], *, require_npu: bool = True, allow_storage_offset: bool = False, allow_transpose: bool = False,
    transpose_views: bool = False,
) -> torch.device:
    """Validate an inference partition without probing or changing devices."""
    if transpose_views and not all(is_plain_tensor(v) for v in inputs):
        raise UnsupportedGraphError("Matrix transpose views require standard Torch tensor inputs")
    if not inputs or not all(isinstance(value, torch.Tensor) for value in inputs):
        raise UnsupportedGraphError("Ascend graph inputs must be tensors")
    device = compute_device(inputs)
    if require_npu and device.type != "npu":
        raise UnsupportedGraphError("Ascend graph compilation requires NPU tensors")
    for value in inputs:
        if value.dtype not in (*_FLOAT_DTYPES, torch.int32, torch.int64):
            raise UnsupportedGraphError("Ascend graph inputs support float16, bfloat16, float32, int32, and int64")
        if not accepts_input_device(value, device):
            raise UnsupportedGraphError("Only host integer inputs may reside off the compute device")
        if value.requires_grad and torch.is_grad_enabled():
            raise UnsupportedGraphError("Ascend graph compilation currently supports inference tensors only")
        layout_reason = input_layout_reason(value, allow_storage_offset=allow_storage_offset, allow_transpose=allow_transpose)
        if layout_reason is not None:
            raise UnsupportedGraphError(layout_reason)
        if any(not isinstance(extent, int) or extent <= 0 for extent in value.shape):
            raise UnsupportedGraphError("Ascend graph inputs require positive static dimensions")
    return device


def _prepare_graph(gm, example_inputs, *, horizontal):
    # FX partitions can interleave placeholders and computations. A horizontal
    # group may use all graph arguments, even a late placeholder.
    body = dropwhile(lambda node: node.op == "placeholder", gm.graph.nodes)
    reorder = horizontal and any(node.op == "placeholder" for node in body)
    bags = any(node.op == "call_function" and node.target in ATEN_BAGS for node in gm.graph.nodes)
    reshapes = any(is_reshape_call(node) for node in gm.graph.nodes)
    if bags or reshapes or reorder:
        graph = deepcopy(gm.graph)
        if reorder:
            nodes = iter(graph.nodes)
            first = next(node for node in nodes if node.op != "placeholder")
            for node in list(nodes):
                if node.op == "placeholder":
                    first.prepend(node)
        gm = torch.fx.GraphModule(gm, graph)
    if bags:
        materialize_embedding_bag_outputs(gm)
    placeholders = [node for node in gm.graph.nodes if node.op == "placeholder"]
    if len(placeholders) != len(example_inputs):
        raise UnsupportedGraphError(f"Expected {len(placeholders)} FX inputs, received {len(example_inputs)}")
    inputs = dict(zip(placeholders, example_inputs))
    if reshapes:
        materialize_views(gm, inputs)
        # TVM's generic reshape allocates a fresh result and cannot represent an unproven view.
        if any(is_reshape_call(node) for node in gm.graph.nodes):
            raise UnsupportedGraphError("Cannot prove a static, storage-sharing view or reshape")
    return gm, inputs


def _module_key(module, amp_dtype):
    if not is_plain_module(module):
        raise UnsupportedGraphError(f"Graph conversion requires the standard {type(module).__name__} forward")
    if getattr(module, "inplace", False) is not False:
        raise UnsupportedGraphError("Graph conversion requires out-of-place modules")
    if module.training and getattr(module, "track_running_stats", False):
        raise UnsupportedGraphError("Graph conversion cannot update running statistics")
    if isinstance(module, torch.nn.Flatten):
        raise UnsupportedGraphError("Unsupported tensor layout or storage semantics for Flatten")
    if amp_dtype is not None and isinstance(module, torch.nn.Linear):
        raise UnsupportedGraphError("Linear modules require native Torch autocast")
    if type(module) is torch.nn.RMSNorm and module.weight is not None:
        # The Dynamo/backend path lifts this weight before conversion.
        raise UnsupportedGraphError("RMSNorm module weights must be passed as graph inputs before conversion")

    return type(module)


def _call_key(node, submodules, inputs, amp_dtype):
    # TVM dispatches by name alone. Check the actual target, overload, and
    # effects of every call before an alias can share another converter.
    if reason := gemm_precision_reason(node, inputs, amp_dtype=amp_dtype):
        raise UnsupportedGraphError(reason)
    if node.op == "call_module":
        return _module_key(submodules[node.target], amp_dtype)
    if node.op == "call_method":
        reason = tensor_effect_reason(node)
        if reason is None and node.target == "addmm":
            reason = addmm_partition_reason(node, inputs)
        if reason:
            raise UnsupportedGraphError(reason)
        return node.target
    name = function_name(node.target)
    if reason := native_function_reason(node, inputs if name in BAG_NAMES or name == "addmm" else None):
        raise UnsupportedGraphError(f"Cannot convert {node.target}: {reason}")
    return name


class _Importer(TorchFXImporter):
    """One import owns its converters, view aliases and mixed-precision requirements."""

    def __init__(self, *, matrix_matmul_only, for_partition, rules):
        super().__init__()
        self.defaults = self.convert_map
        self.convert_map = {}
        self.matrix_matmul_only = matrix_matmul_only
        self.for_partition = for_partition
        self.rules = rules
        self.transpose_views = {}
        self.requires_ascend_scalar_rounding = False

    def _converter(self, key):
        ordinary = partial(_CONVERTERS[key], self) if key in _CONVERTERS else self.defaults.get(key)
        if ordinary is None:
            raise UnsupportedGraphError(f"No Relax conversion for {key}")
        rewrite = self.rules.get(key)

        def lower(node):
            if self.for_partition:
                require_supported(node, self.named_modules, self.env)
            else:
                require_positional_operands(node, MODULES.get(key, key))
            if rewrite is not None:
                result = rewrite(self, node)
                if result is not None:
                    return result
            return ordinary(node)

        return lower

    def convert(self, gm, inputs, amp_dtype):
        submodules = dict(gm.named_modules())
        for node, value in inputs.items():
            if value.storage_offset() and any(not accepts_offset_input(user, submodules) for user in node.users):
                raise UnsupportedGraphError(f"Nonzero storage offset requires a read-only elementwise consumer of {node.name}")
        for node in gm.graph.nodes:
            if not node.op.startswith("call_"):
                continue
            key = _call_key(node, submodules, inputs, amp_dtype)
            alias = node.target.__name__ if node.op == "call_function" else key
            if alias not in self.convert_map:
                self.convert_map[alias] = self._converter(key)
        input_info = [(tuple(value.shape), str(value.dtype)) for value in inputs.values()]
        return self.from_fx(gm, input_info, keep_params_as_input=False, unwrap_unit_return_tuple=False, no_bind_return_tuple=False)

    def resolve(self, arg):
        return self._retrieve_args(arg)

    def dtype(self, value):
        return self._convert_data_type(value)

    def promote(self, lhs, rhs):
        return self._promote_common_dtype(lhs, rhs)

    def cast(self, value, dtype):
        # Torch returns the original tensor when its dtype already matches.
        # Emitting an identity cast would allocate a new buffer in the runner.
        if value.struct_info.dtype == dtype:
            return value
        return self.block_builder.emit(relax.op.astype(value, dtype))

    def reshape(self, value, shape, *, fresh_output=False):
        symbol = RESHAPE_OUTPUT_SYMBOL if fresh_output else RESHAPE_VIEW_SYMBOL
        info = relax.TensorStructInfo(shape, value.struct_info.dtype)
        return self.block_builder.emit(relax.op.call_pure_packed(symbol, value, sinfo_args=info))


def _precision_attrs(importer, inputs, device, amp_dtype):
    attrs = {}
    npu_autocast = amp_dtype if device.type == "npu" else None
    # A partition can be re-specialized with new shapes after capture.
    check_shapes = True
    for node, value in inputs.items():
        traced = example_value(node, {})
        if isinstance(traced, torch.Tensor) and all(type(d) is int for d in traced.shape) and traced.shape != value.shape:
            check_shapes = False
            break
    # A later cast or broadcast can hide an incompatible intermediate.
    constraint = None
    for node, result in importer.env.items():
        info = getattr(result, "struct_info", None)
        if not node.op.startswith("call_") or not isinstance(info, relax.TensorStructInfo):
            continue
        expected = example_value(node, {})
        if isinstance(expected, torch.Tensor) and info.dtype != importer.dtype(expected.dtype):
            raise UnsupportedGraphError(f"{node.name} has Relax dtype {info.dtype}, but FX expects {expected.dtype}")
        if (check_shapes and isinstance(expected, torch.Tensor) and all(type(d) is int for d in expected.shape)
                and isinstance(info.shape, relax.ShapeExpr) and all(isinstance(d, tirx.IntImm) for d in info.shape.values)):
            shape = tuple(map(int, info.shape.values))
            if shape != tuple(expected.shape):
                raise UnsupportedGraphError(f"{node.name} has Relax shape {shape}, but FX expects {tuple(expected.shape)}")
        # Offline imports must carry the same restriction into execution.
        # Check the source operation even if it lowers to a multiply or
        # its only consumer will be fused into an indexed dot product.
        if info.dtype == "float32" and is_matrix_op(node, importer.named_modules):
            attrs[FP32_MATMUL_ATTR] = 1
        required = npu_autocast_constraint(node, importer.named_modules, str(info.dtype))
        if required is not None:
            if npu_autocast is not None and required != str(npu_autocast).removeprefix("torch."):
                raise UnsupportedGraphError(f"{node.name} requires native Torch autocast")
            constraint = required if constraint in (None, required) else "disabled"

    if FP32_MATMUL_ATTR in attrs:
        check_fp32_matmul(device)
    if constraint is not None:
        attrs[NPU_AUTOCAST_ATTR] = constraint
    if importer.requires_ascend_scalar_rounding:
        attrs[ASCEND_SCALAR_ROUNDING_ATTR] = 1
    return attrs


def fx_to_relax(
    gm: torch.fx.GraphModule, example_inputs: Sequence[torch.Tensor], *, matrix_matmul_only: bool = False,
    fuse_bags: bool = False, fuse_gather: bool = False, fuse_normalization: bool = False,
    horizontal_capacity: int = _ScheduleConfig.num_cores,
) -> tvm.IRModule:
    """Convert one pure FX partition to unscheduled ``relax.call_tir`` IR.

    Tensor values are not executed by conversion. Device validation belongs to
    the backend, so CPU tensors can also be used for hardware-free IR tests.
    Backend partitions restrict generic matmul to matrices. Standalone IR
    conversion also accepts Torch matmul's vector and batch broadcasting forms.
    """
    return _import_fx(gm, example_inputs, matrix_matmul_only=matrix_matmul_only, for_partition=False,
                      fuse_bags=fuse_bags, fuse_gather=fuse_gather, fuse_normalization=fuse_normalization,
                      horizontal_capacity=horizontal_capacity)


def import_partition(gm, example_inputs, **options):
    """Import a baseline or rewrite with the Ascend scheduling contract enabled."""
    return _import_fx(gm, example_inputs, matrix_matmul_only=True, for_partition=True, **options)


def _import_fx(
    gm, example_inputs, *, matrix_matmul_only, for_partition, require_npu=False, fuse_bags=False, fuse_gather=False, fuse_normalization=False,
    horizontal_capacity=_ScheduleConfig.num_cores,
):
    transpose_views = any(transpose_view_input(node) is not None for node in gm.graph.nodes)
    device = validate_inputs(
        example_inputs, require_npu=require_npu, allow_storage_offset=True, allow_transpose=True, transpose_views=transpose_views
    )
    amp_dtype = autocast_dtype(device)

    if _has_forward_hooks(gm):
        raise UnsupportedGraphError("Graph conversion does not support modules with forward hooks")
    gm, inputs = _prepare_graph(gm, example_inputs, horizontal=fuse_bags)
    options = {"fuse_bags": fuse_bags, "fuse_gather": fuse_gather, "fuse_normalization": fuse_normalization}
    rules = rewrites.converters(gm, inputs, **options, horizontal_capacity=horizontal_capacity)
    importer = _Importer(matrix_matmul_only=matrix_matmul_only, for_partition=for_partition, rules=rules)
    mod = importer.convert(gm, inputs, amp_dtype)
    attrs = _precision_attrs(importer, inputs, device, amp_dtype) | views.layout_attrs(gm, inputs, importer)
    mod = tvm.transform.Sequential([
        relax.transform.LegalizeOps(elementwise.LEGALIZERS),
        relax.transform.AnnotateTIROpPattern(),
        relax.transform.DeadCodeElimination(),
    ])(mod)
    if attrs:
        mod["main"] = mod["main"].with_attrs(attrs)
    record("lowered", mod, importer.env, [key for key, enabled in options.items() if enabled])
    return mod
