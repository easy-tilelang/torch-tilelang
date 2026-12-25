"""Graph views and the layout contract for read-only transposed or sliced operands."""

import math

import torch
from tvm import relax, te

from ..errors import UnsupportedGraphError
from ..fx_ops import accepts_transpose_input, bmm_read_operands, has_known_dense_result, transpose_view_input
from ..fx_views import resolve_view_shape
from ..layout import (
    CPU_TRANSPOSE_OUTPUTS_ATTR, OFFSET_ALIGNMENT_ATTR, TRANSPOSE_INPUTS_ATTR, TRANSPOSE_LAYOUT_ERROR_ATTR, TRANSPOSE_OUTPUTS_ATTR,
    TRANSPOSE_VIEWS_ATTR, TRANSPOSE_VIEW_SYMBOL, compute_device, has_compact_strides, input_offset_alignment, is_dense_transpose,
)


def matrix_transpose(ctx, node):
    source = transpose_view_input(node)
    value = ctx.env[source] if source is not None else None
    if not isinstance(value, relax.Expr) or not isinstance(value.struct_info, relax.TensorStructInfo) or value.struct_info.ndim != 2:
        # A materialized transpose can be read by BMM, but cannot
        # represent a returned view or determine a consumer's strides.
        if (not ctx.matrix_matmul_only and len(node.args) == 3 and not node.kwargs
                and (node.target == "transpose" or node.target is torch.transpose)
                and node.users and all(bmm_read_operands(user) is not None for user in node.users)):
            return ctx.defaults["transpose"](node)
        raise UnsupportedGraphError("A matrix transpose view requires a rank-two tensor and swapped constant axes")
    shape = value.struct_info.shape.values
    if any(int(size) <= 1 for size in shape):
        raise UnsupportedGraphError("A matrix transpose view requires two dimensions greater than one")
    ctx.transpose_views[node] = source
    info = relax.TensorStructInfo(list(reversed(shape)), value.struct_info.dtype)
    return ctx.block_builder.emit(relax.op.call_pure_packed(TRANSPOSE_VIEW_SYMBOL, value, sinfo_args=info))


def reshape_contiguous(ctx, node):
    value = ctx.env[node.args[0]]
    if node.args[0].op == "get_attr" or isinstance(value, relax.Constant):
        raise UnsupportedGraphError("Pass the reshape source as an input to preserve its shared storage")
    numel = math.prod(int(dim) for dim in value.struct_info.shape.values)
    shape = resolve_view_shape(node.args[1], numel)
    if shape is None:
        raise UnsupportedGraphError("reshape_contiguous requires matching element counts")
    return ctx.reshape(value, shape)


def transpose_contiguous(ctx, node):
    value = ctx.env[node.args[0]]
    shape = [int(dim) for dim in value.struct_info.shape.values]
    if len(shape) != 3:
        raise UnsupportedGraphError("transpose_contiguous requires a rank-3 tensor")
    out_shape = (shape[0], shape[2], shape[1])

    def copy(a):
        def compute(b, i, j):
            # Materialize out[b, i, j] = a[b, j, i] into a dense buffer.
            return a[b, j, i]

        return te.compute(out_shape, compute, name="transpose_copy")

    return ctx.block_builder.emit_te(copy, value, primfunc_name_hint="transpose_copy")


CONVERTERS = {
    "t": matrix_transpose,
    "transpose": matrix_transpose,
    "transpose_contiguous": transpose_contiguous,
    "reshape_contiguous": reshape_contiguous,
}


def _transposed_outputs(gm, inputs, imported, views, *, npu):
    """Check every transposed operand and record observable Torch output layouts."""
    submodules = dict(gm.named_modules())
    transposed = {node for node, value in inputs.items() if is_dense_transpose(value)}
    values = {node: torch.empty_strided(value.shape, value.stride(), dtype=value.dtype, device="meta") for node, value in inputs.items()}
    frozen = set()

    def meta_value(node):
        if node in values:
            return values[node]
        info = imported[node].struct_info
        return torch.empty(tuple(map(int, info.shape.values)), dtype=getattr(torch, str(info.dtype)), device="meta")

    for node in gm.graph.nodes:
        if node.op == "output":
            leaves, _ = torch.utils._pytree.tree_flatten(node.args[0])
            return tuple(i for i, leaf in enumerate(leaves) if leaf in transposed)
        if node.op == "get_attr":
            parent, _, attr = node.target.rpartition(".")
            value = getattr(submodules[parent], attr)
            if isinstance(value, torch.Tensor) and not has_compact_strides(value):
                raise UnsupportedGraphError("Transpose specialization requires compact graph constants")
            if isinstance(value, torch.Tensor):
                frozen.add(imported[node])
        if node in views:
            source = views[node]
            if imported[source] in frozen:
                raise UnsupportedGraphError("Pass the transpose source as an input to preserve its shared storage")
            value = inputs.get(source)
            if value is not None and value.storage_offset() != 0:
                raise UnsupportedGraphError("A matrix transpose view requires a zero-offset source")
            result = meta_value(source).t()
            values[node] = result
            if is_dense_transpose(result):
                transposed.add(node)
            continue
        if not any(arg in transposed for arg in node.all_input_nodes):
            # The standalone importer accepts additional TVM converters,
            # including graph-created views. Treating their results as dense
            # could change the strides of a returned tensor or a later add.
            if (node.op.startswith("call_") and isinstance(imported[node], (relax.Expr, list, tuple))
                    and not has_known_dense_result(node, submodules)):
                raise UnsupportedGraphError(f"Unsupported tensor layout from {node.target} in a transpose specialization")
            continue
        if not accepts_transpose_input(node, submodules):
            raise UnsupportedGraphError("Dense 2D transpose inputs require add or out-of-place ReLU")
        args, kwargs = torch.fx.map_arg((node.args, node.kwargs), meta_value)
        if node.op == "call_module":
            output = torch.relu(args[0] if args else kwargs["input"])
        elif node.op == "call_method":
            output = getattr(args[0], node.target)(*args[1:], **kwargs)
        else:
            output = node.target(*args, **kwargs)
        if getattr(torch, str(imported[node].struct_info.dtype)) != output.dtype:
            raise UnsupportedGraphError("Tensor dtype promotion differs from Torch for a transposed input")
        if npu:
            # Ascend Torch add and ReLU allocate row-major outputs. CPU and
            # Meta kernels instead follow the operand strides and their order.
            continue
        values[node] = output
        if is_dense_transpose(output):
            transposed.add(node)
        elif not has_compact_strides(output):
            raise UnsupportedGraphError("Unsupported broadcast result strides for a 2D transpose input")
    raise UnsupportedGraphError("FX graph has no output")


def _transpose_output_attrs(gm, inputs, importer):
    # Offline samples can also serve CPU reference executors. A fresh
    # add/ReLU result can have different strides on CPU and NPU. A later
    # transpose may then make a consumer eligible on only one of the devices.
    devices = ("npu",) if compute_device(inputs.values()).type == "npu" else ("cpu", "npu")
    outputs, errors = {}, {}
    for device in devices:
        try:
            outputs[device] = _transposed_outputs(gm, inputs, importer.env, importer.transpose_views, npu=device == "npu")
        except UnsupportedGraphError as error:
            errors[device] = str(error)
    if not outputs:
        raise UnsupportedGraphError(next(iter(errors.values())))
    attrs = {TRANSPOSE_LAYOUT_ERROR_ATTR: errors} if errors else {}
    if outputs.get("npu"):
        attrs[TRANSPOSE_OUTPUTS_ATTR] = outputs["npu"]
    if "cpu" in outputs and outputs["cpu"] != outputs.get("npu"):
        attrs[CPU_TRANSPOSE_OUTPUTS_ATTR] = outputs["cpu"]
    return attrs


def layout_attrs(gm, inputs, importer):
    values = inputs.values()
    alignments = tuple(input_offset_alignment(value) for value in values)
    transposes = tuple(i for i, value in enumerate(values) if is_dense_transpose(value))
    if not (any(alignments) or transposes or importer.transpose_views):
        return {}
    # Singleton strides can affect the output layout of an elementwise operation.
    if not all(has_compact_strides(v) or is_dense_transpose(v) for v in values):
        raise UnsupportedGraphError("Ascend graph view operands require canonical contiguous strides or a dense matrix transpose")
    attrs = _transpose_output_attrs(gm, inputs, importer) if transposes or importer.transpose_views else {}
    if any(alignments):
        attrs[OFFSET_ALIGNMENT_ATTR] = alignments
    if transposes:
        attrs[TRANSPOSE_INPUTS_ATTR] = transposes
    if importer.transpose_views:
        attrs[TRANSPOSE_VIEWS_ATTR] = 1
    return attrs
