"""FX to Relax conversion for statically shaped Ascend inference graphs."""

from __future__ import annotations

from collections.abc import Sequence

import math

import torch

from tilelang import tvm
from tvm import relax, te, tirx, topi
from tvm.relax.frontend.torch.fx_translator import TorchFXImporter

from .fx_ops import (
    FUNCTION_NAMES, accepts_offset_input, accepts_transpose_input, bmm_nt, function_name, gelu_argument_reason, gemm_shape_reason,
    has_default_matmul_output, has_global_forward_hooks, has_known_dense_result, is_plain_module, is_plain_tensor, matmul_args,
    native_function_reason, rms_norm_args, rms_norm_argument_reason, softmax_args, transpose_view_input,
)
from .gelu import gelu_exact_bf16
from .layout import (
    CPU_TRANSPOSE_OUTPUTS_ATTR, OFFSET_ALIGNMENT_ATTR, TRANSPOSE_INPUTS_ATTR, TRANSPOSE_LAYOUT_ERROR_ATTR, TRANSPOSE_OUTPUTS_ATTR,
    RESHAPE_VIEW_SYMBOL, TRANSPOSE_VIEWS_ATTR, TRANSPOSE_VIEW_SYMBOL,
    has_compact_strides, input_layout_reason, input_offset_alignment, is_dense_transpose,
)
from .softmax import SOFTMAX_ATTR, softmax_last_axis, supports_softmax_last_axis


class UnsupportedGraphError(ValueError):
    """A graph is outside the supported graph compiler capability contract."""


_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
ASCEND_SCALAR_ROUNDING_ATTR = "torch_tilelang.requires_ascend_scalar_rounding"


def _has_forward_hooks(gm: torch.fx.GraphModule) -> bool:
    return has_global_forward_hooks() or any(module._forward_hooks or module._forward_pre_hooks for module in gm.modules())


def _legalize_relu(bb, call):
    def relu(x):
        def compute(*indices):
            # Ascend ReLU maps both signs of zero to +0. The ordered
            # comparison leaves a NaN in the value branch.
            value = x[indices].astype("float32")
            return tirx.Select(value <= 0, tirx.const(0, "float32"), value).astype(x.dtype)

        return te.compute(x.shape, compute, name="relu")

    return bb.call_te(relu, call.args[0], primfunc_name_hint="relu")


def _legalize_silu(bb, call):
    def silu(x):
        def compute(*indices):
            # Taking the reciprocal first can flush sigmoid(-88) to zero on
            # Ascend even though the SiLU result is a normal FP32 number.
            value = x[indices].astype("float32")
            return (value / (1.0 + tirx.exp(-value))).astype(x.dtype)

        return te.compute(x.shape, compute, name="silu")

    return bb.call_te(silu, call.args[0], primfunc_name_hint="silu")


def _legalize_sigmoid(bb, call):
    def sigmoid(x):
        def compute(*indices):
            # Express sigmoid via exp so the elementwise schedule's supported
            # intrinsic whitelist (exp/sqrt/rsqrt/fabs) covers it, instead of
            # emitting a tir.sigmoid intrinsic the Ascend codegen may not lower.
            value = x[indices].astype("float32")
            return (1.0 / (1.0 + tirx.exp(-value))).astype(x.dtype)

        return te.compute(x.shape, compute, name="sigmoid")

    return bb.call_te(sigmoid, call.args[0], primfunc_name_hint="sigmoid")


def _legalize_binary(bb, call):
    lhs, rhs = call.args
    if lhs.same_as(rhs):
        # Give the second formal buffer a distinct ABI name, keeping the same
        # input tensor and scalar operation (including NaN-sensitive x - x).
        rhs = bb.emit(rhs, name_hint="binary_rhs")
        return bb.call_te(getattr(topi, call.op.name.removeprefix("relax.")), lhs, rhs)
    # The default legalizer embeds scalar constants into TIR. Its arithmetic
    # folding treats x * 0 as 0 and x + 0 as x, losing NaNs and signed zeros.
    # Keep zero constants as tensor inputs so later passes cannot fold them.
    if any(
        isinstance(arg, relax.Constant) and arg.struct_info.ndim == 0 and torch.from_dlpack(arg.data).item() == 0
        for arg in call.args
    ):
        return bb.call_te(getattr(topi, call.op.name.removeprefix("relax.")), *call.args)
    return call.op.get_attr("FLegalize")(bb, call)


def validate_inputs(
    inputs: Sequence[object], *, require_npu: bool = True, allow_storage_offset: bool = False, allow_transpose: bool = False,
    transpose_views: bool = False,
) -> torch.device:
    """Validate an inference partition without probing or changing devices."""
    if transpose_views and not all(is_plain_tensor(v) for v in inputs):
        raise UnsupportedGraphError("Matrix transpose views require standard Torch tensor inputs")
    if not inputs or not all(isinstance(value, torch.Tensor) for value in inputs):
        raise UnsupportedGraphError("Ascend graph inputs must be tensors")
    float_inputs = [value for value in inputs if value.dtype not in (torch.int32, torch.int64)]
    device = float_inputs[0].device if float_inputs else inputs[0].device
    if require_npu and device.type != "npu":
        raise UnsupportedGraphError("Ascend graph compilation requires NPU tensors")
    for value in inputs:
        if value.dtype not in (*_FLOAT_DTYPES, torch.int32, torch.int64):
            raise UnsupportedGraphError("Ascend graph inputs support float16, bfloat16, float32, int32, and int64")
        # Integer index/offset tensors may live on the host and are moved onto the
        # device by the runner; floating tensors must share the compute device.
        if value.device != device and value.dtype not in (torch.int32, torch.int64):
            raise UnsupportedGraphError("Ascend graph inputs must use the same device")
        if value.requires_grad and torch.is_grad_enabled():
            raise UnsupportedGraphError("Ascend graph compilation currently supports inference tensors only")
        layout_reason = input_layout_reason(value, allow_storage_offset=allow_storage_offset, allow_transpose=allow_transpose)
        if layout_reason is not None:
            raise UnsupportedGraphError(layout_reason)
        if any(not isinstance(extent, int) or extent <= 0 for extent in value.shape):
            raise UnsupportedGraphError("Ascend graph inputs require positive static dimensions")
    return device


class _AscendFXImporter(TorchFXImporter):
    """Keep Torch output dtypes while accumulating reduced values in fp32."""

    def __init__(self, *, matrix_matmul_only):
        super().__init__()
        self.matrix_matmul_only = matrix_matmul_only
        self.transpose_views = {}
        self.fuse_bags = False
        self.fuse_gather = False
        self.grouped_bags = {}
        self.requires_ascend_scalar_rounding = False

    def create_convert_map(self):
        mapping = super().create_convert_map()
        mapping.update(
            {
                "matmul": self._matmul,
                "mm": self._matmul,
                "bmm": self._matmul,
                "bmm_nt": self._bmm_nt,
                "sum": self._sum,
                "mean": self._mean,
                "amax": self._amax,
                "softmax": self._softmax,
                torch.nn.Softmax: self._softmax,
                "gelu": self._gelu,
                torch.nn.GELU: self._gelu,
                "rms_norm": self._rms_norm,
                torch.nn.RMSNorm: self._rms_norm,
                "silu": self._silu,
                torch.nn.SiLU: self._silu,
                "bfloat16": self._bfloat16,
                "add": self._add,
                "sub": self._sub,
                "subtract": self._sub,
                "mul": self._mul,
                "multiply": self._mul,
                "div": self._div,
                "divide": self._div,
                "truediv": self._div,
                "true_divide": self._div,
                "pow": self._square_power,
                "__pow__": self._square_power,
                "to": self._to,
                "t": self._matrix_transpose,
                "transpose": self._matrix_transpose,
                "transpose_contiguous": self._transpose_contiguous,
                "embedding_bag": self._embedding_bag,
                "_embedding_bag": self._embedding_bag,
                "embedding_bag_sum": self._embedding_bag_sum,
                "reshape_contiguous": self._reshape_contiguous,
            }
        )
        return mapping

    def _matrix_transpose(self, node):
        source = transpose_view_input(node)
        value = self.env[source] if source is not None else None
        if not isinstance(value, relax.Expr) or not isinstance(value.struct_info, relax.TensorStructInfo) or value.struct_info.ndim != 2:
            # The standalone importer can still lower general axis permutations
            # to TIR. Only the validated two-axis swap is an executor view.
            if not self.matrix_matmul_only and (node.target == "transpose" or node.target is torch.transpose):
                return super()._transpose(node)
            raise UnsupportedGraphError("A matrix transpose view requires a rank-two tensor and swapped constant axes")
        shape = value.struct_info.shape.values
        if any(int(size) <= 1 for size in shape):
            raise UnsupportedGraphError("A matrix transpose view requires two dimensions greater than one")
        self.transpose_views[node] = source
        info = relax.TensorStructInfo(list(reversed(shape)), value.struct_info.dtype)
        return self.block_builder.emit(relax.op.call_pure_packed(TRANSPOSE_VIEW_SYMBOL, value, sinfo_args=info))

    def _embedding_args(self, node):
        def arg(index, name, default=None):
            if len(node.args) > index:
                return node.args[index]
            return node.kwargs.get(name, default)

        aten = isinstance(node.target, torch._ops.OpOverload)
        if aten:
            weight = self.env[arg(0, "weight")]
            indices = self.env[arg(1, "indices")]
            offsets = self.env[arg(2, "offsets")]
            mode = arg(4, "mode", 0)
            per_sample = arg(6, "per_sample_weights", None)
            include_last = arg(7, "include_last_offset", False)
            padding_idx = arg(8, "padding_idx", -1)
            mode_ok = mode == 0
            padding_ok = padding_idx in (-1, None)
        else:
            indices = self.env[arg(0, "input")]
            weight = self.env[arg(1, "weight")]
            offsets = self.env[arg(2, "offsets")]
            mode = arg(6, "mode", "sum")
            per_sample = arg(8, "per_sample_weights", None)
            include_last = arg(9, "include_last_offset", False)
            padding_idx = arg(10, "padding_idx", None)
            mode_ok = mode == "sum"
            padding_ok = padding_idx in (-1, None)
        # ``sparse`` only affects gradients, so it does not change the forward
        # bag sum (DLRM constructs its EmbeddingBags with sparse=True).
        if not mode_ok or per_sample is not None:
            raise UnsupportedGraphError("embedding_bag supports mode='sum' without per_sample_weights")
        if not padding_ok:
            raise UnsupportedGraphError("embedding_bag does not support padding_idx")
        return indices, offsets, weight, bool(include_last)

    def _embedding_bag(self, node):
        if node in self.grouped_bags:
            return self.grouped_bags[node]
        if self.fuse_bags and node.target is torch.nn.functional.embedding_bag:
            # Only hoist independent consecutive calls with already available inputs.
            group = [node]
            for _ in range(3):
                nxt = group[-1].next
                if nxt.target is not node.target or any(x not in self.env for x in nxt.all_input_nodes):
                    break
                group.append(nxt)
            if len(group) == 4:
                args = [self._embedding_args(n) for n in group]
                if all(
                    not last and w.struct_info.dtype == "float32"
                    and all(t.struct_info.dtype in ("int32", "int64") for t in (idx, off))
                    for idx, off, w, last in args
                ):
                    def four_bags(*operands):
                        return [self._bag_te(*operands[i:i + 3], False) for i in range(0, 12, 3)]

                    packed = self.block_builder.emit_te(
                        four_bags, *(v for entry in args for v in entry[:3]),
                        primfunc_name_hint="embedding_bag4", primfunc_attrs={"tl.bag_group": 4},
                    )
                    for i, op in enumerate(group):
                        self.grouped_bags[op] = self.block_builder.emit(relax.TupleGetItem(packed, i))
                    return self.grouped_bags[node]
        return self._lower_embedding_bag(*self._embedding_args(node))

    def _embedding_bag_sum(self, node):
        indices = self.env[node.args[0]]
        weight = self.env[node.args[1]]
        offsets = self.env[node.args[2]]
        include_last = node.args[3] if len(node.args) > 3 else node.kwargs.get("include_last_offset", False)
        return self._lower_embedding_bag(indices, offsets, weight, bool(include_last))

    def _lower_embedding_bag(self, indices, offsets, weight, include_last):
        def emb_bag(idx, off, table):
            return self._bag_te(idx, off, table, include_last)

        return self.block_builder.emit_te(emb_bag, indices, offsets, weight, primfunc_name_hint="embedding_bag")

    @staticmethod
    def _bag_te(idx, off, table, include_last):
        ind_shape = [int(dim) for dim in idx.shape]
        off_shape = [int(dim) for dim in off.shape]
        w_shape = [int(dim) for dim in table.shape]
        if len(ind_shape) != 1 or len(off_shape) != 1 or len(w_shape) != 2:
            raise UnsupportedGraphError("embedding_bag requires flat indices, offsets and a 2-D table")
        total = ind_shape[0]
        batch = off_shape[0] - (1 if include_last else 0)
        if batch <= 0 or total <= 0:
            raise UnsupportedGraphError("embedding_bag requires at least one bag and one index")
        dim = w_shape[-1]
        offset_dtype = str(off.dtype)
        table_dtype = str(table.dtype)

        # Lengths are read from offsets at runtime, so the reduction uses a
        # static upper bound plus a per-row mask. The dedicated schedule
        # rebuilds this as a dynamic-length serial loop.
        k = te.reduce_axis((0, total), "k")

        def bag_end(b):
            if include_last:
                return off[b + 1]
            next_start = off[tirx.min(b + 1, batch - 1)]
            return tirx.Select(b + 1 < batch, next_start, tirx.const(total, offset_dtype))

        def compute(b, d):
            start = off[b]
            length = tirx.Cast("int32", bag_end(b) - start)
            position = tirx.min(start + tirx.Cast(offset_dtype, k), tirx.const(total - 1, offset_dtype))
            value = table[idx[position], d]
            return te.sum(tirx.Select(k < length, value, tirx.const(0, table_dtype)), axis=k)

        return te.compute((batch, dim), compute, name="embedding_bag")

    def _getitem(self, node):
        index = node.args[1] if len(node.args) > 1 else None
        base = self.env[node.args[0]]
        if isinstance(index, int) and not isinstance(index, bool):
            if isinstance(base, (list, tuple)):
                return base[index]
            if isinstance(base, relax.Expr) and isinstance(node.args[0], torch.fx.Node):
                produced = node.args[0].meta.get("example_value", node.args[0].meta.get("val"))
                if isinstance(produced, (tuple, list)):
                    if index == 0:
                        return base
                    raise UnsupportedGraphError("only the primary output of a multi-output operator is supported")
        advanced = (
            isinstance(index, tuple) and len(index) == 3
            and isinstance(index[0], slice) and index[0].start is None and index[0].stop is None and index[0].step is None
            and isinstance(index[1], torch.fx.Node) and isinstance(index[2], torch.fx.Node)
        )
        if advanced:
            first = self.env[index[1]]
            second = self.env[index[2]]
            z_shape = [int(dim) for dim in base.struct_info.shape.values]
            first_shape = [int(dim) for dim in first.struct_info.shape.values]
            second_shape = [int(dim) for dim in second.struct_info.shape.values]
            if len(z_shape) == 3 and len(first_shape) == 1 and first_shape == second_shape:
                batch = z_shape[0]
                count = first_shape[0]

                producer = node.args[0]
                if (
                    self.fuse_gather and producer.target is bmm_nt and len(producer.users) == 1
                    and base.struct_info.dtype == "float32"
                    and all(v.struct_info.dtype in ("int32", "int64") for v in (first, second))
                ):
                    x, y = (self.env[arg] for arg in producer.args)
                    width = int(x.struct_info.shape.values[-1])
                    if width <= 32 and count <= z_shape[1] * z_shape[2]:
                        def indexed_dot(a, b, ii, jj):
                            k = te.reduce_axis((0, width), "k")

                            def compute(row, t):
                                i = tirx.floormod(ii[t], z_shape[1])
                                j = tirx.floormod(jj[t], z_shape[2])
                                return te.sum(a[row, i, k] * b[row, j, k], axis=k)

                            return te.compute((batch, count), compute, name="indexed_dot")

                        return self.block_builder.emit_te(
                            indexed_dot, x, y, first, second, primfunc_name_hint="indexed_dot",
                            primfunc_attrs={"tl.indexed_dot": 1},
                        )

                def gather(z, ii, jj):
                    def compute(b, t):
                        return z[b, ii[t], jj[t]]

                    return te.compute((batch, count), compute, name="getitem")

                return self.block_builder.emit_te(gather, base, first, second, primfunc_name_hint="getitem")
        return super()._getitem(node)

    def _reshape_contiguous(self, node):
        value = self.env[node.args[0]]
        shape = tuple(int(dim) for dim in node.args[1])
        input_shape = [int(dim) for dim in value.struct_info.shape.values]
        if math.prod(input_shape) != math.prod(shape):
            raise UnsupportedGraphError("reshape_contiguous requires matching element counts")

        info = relax.TensorStructInfo(shape, value.struct_info.dtype)
        return self.block_builder.emit(relax.op.call_pure_packed(RESHAPE_VIEW_SYMBOL, value, sinfo_args=info))

    def _bmm_nt(self, node):
        lhs, rhs = (self.env[arg] for arg in node.args)
        a, b = lhs.struct_info, rhs.struct_info
        if a.ndim != 3 or b.ndim != 3 or a.dtype != b.dtype or a.dtype not in ("float16", "bfloat16", "float32"):
            raise UnsupportedGraphError("bmm_nt requires matching rank-3 floating point inputs")
        batch, m, k = map(int, a.shape.values)
        batch_b, n, k_b = map(int, b.shape.values)
        reason = gemm_shape_reason((batch, m, k), (batch_b, k_b, n), batched=True)
        if reason or k == 1:
            raise UnsupportedGraphError(reason or "single-product bmm requires signed-zero preservation")

        def bmm_nt(x, y):
            axis = te.reduce_axis((0, k), name="k")
            product = te.compute(
                (batch, m, n),
                lambda z, i, j: te.sum(x[z, i, axis].astype("float32") * y[z, j, axis].astype("float32"), axis=axis),
                name="matmul",
            )
            if x.dtype == "float32":
                return product
            return te.compute((batch, m, n), lambda z, i, j: product[z, i, j].astype(x.dtype), name="cast")

        return self.block_builder.emit_te(bmm_nt, lhs, rhs, primfunc_name_hint="bmm_nt")

    def _transpose_contiguous(self, node):
        value = self.env[node.args[0]]
        shape = [int(dim) for dim in value.struct_info.shape.values]
        if len(shape) != 3:
            raise UnsupportedGraphError("transpose_contiguous requires a rank-3 tensor")
        out_shape = (shape[0], shape[2], shape[1])

        def copy(a):
            def compute(b, i, j):
                # Materialize out[b, i, j] = a[b, j, i] into a dense buffer.
                return a[b, j, i]

            return te.compute(out_shape, compute, name="transpose_copy")

        return self.block_builder.emit_te(copy, value, primfunc_name_hint="transpose_copy")

    def _rms_norm(self, node):
        if node.op == "call_module":
            module = self.named_modules[node.target]
            arg = node.args[0] if node.args else node.kwargs["x"]
            shape, weight, eps = module.normalized_shape, None, module.eps
        else:
            arg, shape, weight, eps = rms_norm_args(node)
        value = self.env[arg]
        input_shape = tuple(int(dim) for dim in value.struct_info.shape.values)
        reason = rms_norm_argument_reason(shape, eps, input_shape)
        if reason is not None:
            raise UnsupportedGraphError(reason)
        output_dtype = value.struct_info.dtype
        x = self._cast_value(value, "float32")
        emit = self.block_builder.emit
        squares = emit(relax.op.square(x))
        mean_square = emit(relax.op.mean(squares, axis=-1, keepdims=True))
        # Torch's default epsilon uses the accumulation dtype for all three
        # input dtypes. The affine multiply precedes the final narrowing cast.
        epsilon = torch.finfo(torch.float32).eps if eps is None else eps
        stabilized = emit(relax.op.add(mean_square, relax.const(epsilon, "float32")))
        scale = emit(relax.op.rsqrt(stabilized))
        normalized = emit(relax.op.multiply(x, scale))
        if weight is not None:
            w = self.env[weight]
            if tuple(int(dim) for dim in w.struct_info.shape.values) != tuple(shape):
                raise UnsupportedGraphError("RMSNorm weight shape must match normalized_shape")
            if w.struct_info.dtype not in ("float16", "bfloat16", "float32"):
                raise UnsupportedGraphError("RMSNorm weight must have a supported floating point dtype")
            normalized = emit(relax.op.multiply(normalized, self._cast_value(w, "float32")))
        return self._cast_value(normalized, output_dtype)

    def _silu(self, node):
        if node.op == "call_module" and self.named_modules[node.target].inplace:
            raise UnsupportedGraphError("Graph conversion requires out-of-place SiLU")
        return self.block_builder.emit(relax.op.nn.silu(self._tensor_input(node)))

    def _gelu(self, node):
        module = self.named_modules[node.target] if node.op == "call_module" else None
        if module is not None and not is_plain_module(module, torch.nn.GELU):
            raise UnsupportedGraphError("Graph conversion requires the standard GELU forward")
        value = self._tensor_input(node)
        shape = tuple(map(int, value.struct_info.shape.values))
        reason = gelu_argument_reason(node, bf16=value.struct_info.dtype == "bfloat16", shape=shape, module=module)
        if reason is not None:
            raise UnsupportedGraphError(reason)
        return self.block_builder.emit_te(gelu_exact_bf16, value, primfunc_name_hint="gelu")

    def _linear(self, node):
        # Keep live weights in Torch's [N, K] layout. The Ascend GEMM schedule
        # recognizes W[j, k] and can add a row bias in the same kernel.
        def arg(index, name):
            value = node.args[index] if index < len(node.args) else node.kwargs.get(name)
            return self.env[value] if value is not None else None

        x, weight, bias = arg(0, "input"), arg(1, "weight"), arg(2, "bias")
        if (x.struct_info.ndim != 2 or weight.struct_info.ndim != 2
                or x.struct_info.dtype != "float32" or weight.struct_info.dtype != "float32"
                or (bias is not None and (bias.struct_info.ndim != 1 or bias.struct_info.dtype != "float32"))):
            return self.block_builder.emit(relax.op.linear(x, weight, bias, "float32"))

        m, k = map(int, x.struct_info.shape.values)
        n, weight_k = map(int, weight.struct_info.shape.values)
        if k != weight_k or (bias is not None and int(bias.struct_info.shape.values[0]) != n):
            return self.block_builder.emit(relax.op.linear(x, weight, bias, "float32"))

        def linear_nt(a, w, b=None):
            axis = te.reduce_axis((0, k), name="k")
            product = te.compute((m, n), lambda i, j: te.sum(a[i, axis] * w[j, axis], axis=axis), name="matmul")
            if b is None:
                return product
            return te.compute((m, n), lambda i, j: product[i, j] + b[j], name="add")

        operands = (x, weight) if bias is None else (x, weight, bias)
        return self.block_builder.emit_te(linear_nt, *operands, primfunc_name_hint="linear_nt")

    def _matmul(self, node):
        if not has_default_matmul_output(node):
            raise UnsupportedGraphError("GEMM requires the default output dtype and a fresh output")
        lhs_arg, rhs_arg = matmul_args(node)
        lhs, rhs = self.env[lhs_arg], self.env[rhs_arg]
        if lhs.struct_info.dtype != rhs.struct_info.dtype:
            raise UnsupportedGraphError("GEMM operands must have the same dtype")
        output_dtype = lhs.struct_info.dtype
        name = node.target if node.op == "call_method" else function_name(node.target)
        batched = name == "bmm"
        lhs_shape = tuple(map(int, lhs.struct_info.shape.values))
        rhs_shape = tuple(map(int, rhs.struct_info.shape.values))
        matrices = len(lhs_shape) == len(rhs_shape) == 2
        if name != "matmul" or matrices or self.matrix_matmul_only:
            reason = gemm_shape_reason(lhs_shape, rhs_shape, batched=batched)
            if reason is not None:
                raise UnsupportedGraphError(reason)
        if batched and output_dtype not in ("float16", "bfloat16", "float32"):
            raise UnsupportedGraphError("bmm requires matching fp16/bf16/fp32 matrices")
        if (batched or (matrices and output_dtype == "float16")) and lhs_shape[-1] == 1:
            # Ascend bmm and 2-D FP16 mm preserve the sign of a one-term
            # product. Initializing a Cube accumulator to zero can lose -0.
            return self.block_builder.emit(relax.op.multiply(lhs, rhs))
        value = self.block_builder.emit(relax.op.matmul(lhs, rhs, out_dtype="float32"))
        if output_dtype != "float32":
            value = self.block_builder.emit(relax.op.astype(value, output_dtype))
        return value

    def _tensor_input(self, node):
        arg = node.args[0] if node.args else node.kwargs.get("input", node.kwargs.get("self"))
        return self.env[arg]

    def _reduction(self, node, op, *, cast_input=False):
        args = self.retrieve_args(node)
        value = self._tensor_input(node)
        dim = args[1] if len(args) > 1 else node.kwargs.get("dim", None)
        keepdim = args[2] if len(args) > 2 else node.kwargs.get("keepdim", False)
        output_dtype = self._convert_data_type(node.kwargs.get("dtype") or value.struct_info.dtype)
        if output_dtype not in ("float16", "bfloat16", "float32"):
            raise UnsupportedGraphError("Ascend graph reductions support floating point dtypes only")
        if cast_input:
            value = self._cast_value(value, output_dtype)
        if value.struct_info.dtype != "float32":
            value = self.block_builder.emit(relax.op.astype(value, "float32"))
        value = self.block_builder.emit(op(value, axis=dim, keepdims=keepdim))
        if output_dtype != "float32":
            value = self.block_builder.emit(relax.op.astype(value, output_dtype))
        return value

    def _sum(self, node):
        return self._reduction(node, relax.op.sum, cast_input=True)

    def _mean(self, node):
        return self._reduction(node, relax.op.mean, cast_input=True)

    def _amax(self, node):
        return self._reduction(node, relax.op.max)

    def _softmax(self, node):
        module = self.named_modules[node.target] if node.op == "call_module" else None
        args = softmax_args(node, module)
        value = self.env[args.input]
        dim = self._retrieve_args(args.effective_dim(value.struct_info.ndim))
        if dim is None:
            raise UnsupportedGraphError("Softmax requires an explicit dimension")
        dtype = self._retrieve_args(args.dtype)
        return self._softmax_value(value, dim, self._convert_data_type(dtype or value.struct_info.dtype))

    def _softmax_value(self, value, dim, output_dtype):
        if output_dtype not in ("float16", "bfloat16", "float32"):
            raise UnsupportedGraphError("Ascend graph softmax supports floating point dtypes only")
        info = value.struct_info
        if isinstance(info.shape, relax.ShapeExpr) and all(isinstance(n, tirx.IntImm) for n in info.shape.values):
            shape = tuple(int(n) for n in info.shape.values)
            if supports_softmax_last_axis(shape, info.dtype, output_dtype, dim):
                return self.block_builder.emit_te(
                    softmax_last_axis, value, primfunc_name_hint="softmax_last_axis", primfunc_attrs={SOFTMAX_ATTR: 1}
                )
        # Keep an executable decomposed path for the other supported shapes and dtypes.
        value = self._cast_value(value, output_dtype)
        if value.struct_info.dtype != "float32":
            value = self.block_builder.emit(relax.op.astype(value, "float32"))
        maximum = self.block_builder.emit(relax.op.max(value, axis=dim, keepdims=True))
        shifted = self.block_builder.emit(relax.op.subtract(value, maximum))
        exponentials = self.block_builder.emit(relax.op.exp(shifted))
        total = self.block_builder.emit(relax.op.sum(exponentials, axis=dim, keepdims=True))
        value = self.block_builder.emit(relax.op.divide(exponentials, total))
        if output_dtype != "float32":
            value = self.block_builder.emit(relax.op.astype(value, output_dtype))
        return value

    def _cast_value(self, value, dtype):
        # Torch returns the original tensor when its dtype already matches.
        # Emitting an identity cast would allocate a new buffer in the runner.
        if value.struct_info.dtype == dtype:
            return value
        return self.block_builder.emit(relax.op.astype(value, dtype))

    def _dtype_method(self, node, dtype):
        if node.kwargs.get("memory_format") not in (None, torch.preserve_format):
            raise UnsupportedGraphError("Graph casts support dtype conversion without layout changes")
        return self._cast_value(self.retrieve_args(node)[0], dtype)

    def _float(self, node):
        return self._dtype_method(node, "float32")

    def _half(self, node):
        return self._dtype_method(node, "float16")

    def _bfloat16(self, node):
        return self._dtype_method(node, "bfloat16")

    def _type_as(self, node):
        value, other = self.retrieve_args(node)
        return self._cast_value(value, other.struct_info.dtype)

    def _to(self, node):
        args = self.retrieve_args(node)
        value = args[0]
        if len(args) > 2:
            raise UnsupportedGraphError("Graph to() supports a single dtype argument")
        if (
            node.kwargs.get("device") is not None
            or node.kwargs.get("copy", False)
            or node.kwargs.get("memory_format") not in (None, torch.preserve_format)
        ):
            raise UnsupportedGraphError("Graph to() supports dtype conversion without device, copy, or layout changes")
        dtype = node.kwargs.get("dtype")
        if isinstance(dtype, torch.fx.Node):
            dtype = self.env[dtype]
        if dtype is None and len(args) > 1:
            other = args[1]
            dtype = other.struct_info.dtype if isinstance(other, relax.Expr) else other
        if dtype is None:
            return value
        dtype = self._convert_data_type(dtype)
        if dtype not in ("float16", "bfloat16", "float32"):
            raise UnsupportedGraphError("Graph to() supports float16, bfloat16, and float32")
        return self._cast_value(value, dtype)

    def _add(self, node):
        return self._add_sub(node, relax.op.add)

    def _sub(self, node):
        return self._add_sub(node, relax.op.subtract)

    def _mul(self, node):
        return self._binary_arithmetic(node, relax.op.multiply)

    def _div(self, node):
        args = self.retrieve_args(node)
        rounding_mode = args[2] if len(args) > 2 else node.kwargs.get("rounding_mode")
        if rounding_mode is not None:
            return super()._div(node)
        return self._binary_arithmetic(node, relax.op.divide)

    def _binary_arithmetic(self, node, op):
        lhs, rhs = self.retrieve_args(node)[:2]
        if isinstance(lhs, relax.Expr) and isinstance(rhs, relax.Expr):
            left, right = lhs.struct_info, rhs.struct_info
            compute_dtype = self._promote_common_dtype(left.dtype, right.dtype)
            if compute_dtype is None:
                return self.block_builder.emit(op(lhs, rhs))
            result = self.block_builder.emit(op(self._cast_value(lhs, compute_dtype), self._cast_value(rhs, compute_dtype)))
            if (left.ndim == 0) != (right.ndim == 0):
                # Ascend computes the mixed floating-point operation in FP32.
                # Torch's result type also depends on whether an operand is
                # zero-dimensional. Narrow the result after the operation.
                operands = [
                    torch.empty(() if info.ndim == 0 else (1,), dtype=getattr(torch, str(info.dtype)), device="meta")
                    for info in (left, right)
                ]
                result_dtype = self._convert_data_type(torch.result_type(*operands))
                if result_dtype != compute_dtype:
                    # CPU eager can round the scalar before the operation.
                    # A CPU sample may still be used for an offline NPU build.
                    self.requires_ascend_scalar_rounding = True
                    result = self._cast_value(result, result_dtype)
            return result
        tensor = lhs if isinstance(lhs, relax.Expr) else rhs
        scalar = rhs if isinstance(lhs, relax.Expr) else lhs
        if not isinstance(tensor, relax.Expr) or not isinstance(scalar, int | float):
            raise UnsupportedGraphError("Graph arithmetic requires tensors and real numeric scalars")
        dtype = tensor.struct_info.dtype
        # Ascend Torch scalar arithmetic uses fp32 opmath for fp16/bf16.
        # Narrowing the scalar first can change later results even when the
        # first correctness sample happens to agree (for example zero inputs).
        compute_dtype = "float32" if dtype in ("float16", "bfloat16") else dtype
        lhs = self._cast_value(lhs, compute_dtype) if isinstance(lhs, relax.Expr) else relax.const(lhs, compute_dtype)
        rhs = self._cast_value(rhs, compute_dtype) if isinstance(rhs, relax.Expr) else relax.const(rhs, compute_dtype)
        return self._cast_value(self.block_builder.emit(op(lhs, rhs)), dtype)

    def _square_power(self, node):
        args = self.retrieve_args(node)
        if len(args) != 2 or not isinstance(args[1], int | float) or args[1] != 2:
            raise UnsupportedGraphError("Ascend graph pow currently supports only the constant exponent 2")
        return self.block_builder.emit(relax.op.multiply(args[0], args[0]))

    def _add_sub(self, node, op):
        args = self.retrieve_args(node)
        alpha = args[2] if len(args) > 2 else node.kwargs.get("alpha", 1)
        if not isinstance(alpha, int | float) or alpha != 1:
            # Splitting a scaled add into multiply followed by add introduces
            # an intermediate rounding/overflow that Torch's opmath need not
            # have. Keep this atomic operation in Torch until scheduled as one.
            raise UnsupportedGraphError("Graph add/sub currently requires alpha=1")
        return self._binary_arithmetic(node, op)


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
    devices = ("npu",) if next(iter(inputs.values())).device.type == "npu" else ("cpu", "npu")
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


def fx_to_relax(
    gm: torch.fx.GraphModule, example_inputs: Sequence[torch.Tensor], *, matrix_matmul_only: bool = False,
    fuse_bags: bool = False, fuse_gather: bool = False,
) -> tvm.IRModule:
    """Convert one pure FX partition to unscheduled ``relax.call_tir`` IR.

    Tensor values are not executed by conversion. Device validation belongs to
    the backend, so CPU tensors can also be used for hardware-free IR tests.
    Backend partitions restrict generic matmul to matrices. Standalone IR
    conversion also accepts Torch matmul's vector and batch broadcasting forms.
    """
    transpose_views = any(transpose_view_input(node) is not None for node in gm.graph.nodes)
    validate_inputs(example_inputs, require_npu=False, allow_storage_offset=True, allow_transpose=True, transpose_views=transpose_views)
    alignments = tuple(input_offset_alignment(value) for value in example_inputs)
    transposes = tuple(i for i, value in enumerate(example_inputs) if is_dense_transpose(value))
    if _has_forward_hooks(gm):
        raise UnsupportedGraphError("Graph conversion does not support modules with forward hooks")
    input_info = [(tuple(value.shape), str(value.dtype)) for value in example_inputs]
    importer = _AscendFXImporter(matrix_matmul_only=matrix_matmul_only)
    importer.fuse_bags = fuse_bags
    importer.fuse_gather = fuse_gather
    # TVM indexes its FX converters by __name__, which omits the dispatcher
    # namespace. Check identities here too: fx_to_relax is a public entry point.
    custom_map = {}
    submodules = dict(gm.named_modules())
    inputs = dict(zip((node for node in gm.graph.nodes if node.op == "placeholder"), example_inputs))
    for node, value in inputs.items():
        if value.storage_offset() and any(not accepts_offset_input(user, submodules) for user in node.users):
            raise UnsupportedGraphError(f"Nonzero storage offset requires a read-only elementwise consumer of {node.name}")
    for node in gm.graph.nodes:
        if node.op == "call_module":
            module = gm.get_submodule(node.target)
            if type(module) is torch.nn.RMSNorm:
                if not is_plain_module(module, torch.nn.RMSNorm):
                    raise UnsupportedGraphError("Graph conversion requires the standard RMSNorm forward")
                if module.weight is not None:
                    # The Dynamo/backend path lifts this weight before conversion.
                    raise UnsupportedGraphError("RMSNorm module weights must be passed as graph inputs before conversion")
        if node.op != "call_function":
            continue
        target = node.target
        base = function_name(target)
        if node.kwargs.get("out") is not None:
            raise UnsupportedGraphError(f"Cannot convert {target} with an explicit output buffer")
        if isinstance(target, (torch._ops.OpOverload, torch._ops.OpOverloadPacket)) or base in FUNCTION_NAMES or base in ("t", "transpose"):
            reason = native_function_reason(node)
            if reason is not None:
                raise UnsupportedGraphError(f"Cannot convert {target}: {reason}")
        if isinstance(target, torch._ops.OpOverload):
            converter = importer.convert_map[base]
            custom_map[target.__name__] = lambda current, _importer, convert=converter: convert(current)
    mod = importer.from_fx(
        gm,
        input_info,
        keep_params_as_input=False,
        unwrap_unit_return_tuple=False,
        no_bind_return_tuple=False,
        custom_convert_map=custom_map,
    )
    has_transposes = bool(transposes or importer.transpose_views)
    if (any(alignments) or has_transposes) and not all(has_compact_strides(v) or is_dense_transpose(v) for v in example_inputs):
        # A zero-offset operand with unusual singleton strides can determine
        # the output strides of an elementwise operation on a slice.
        raise UnsupportedGraphError("Ascend graph view operands require canonical contiguous strides or a dense matrix transpose")
    output_layouts = _transpose_output_attrs(gm, inputs, importer) if has_transposes else {}
    legalizers = {f"relax.{name}": _legalize_binary for name in ("add", "subtract", "multiply", "divide")}
    legalizers["relax.nn.relu"] = _legalize_relu
    legalizers["relax.nn.silu"] = _legalize_silu
    legalizers["relax.sigmoid"] = _legalize_sigmoid
    mod = tvm.transform.Sequential(
        [
            relax.transform.LegalizeOps(legalizers),
            relax.transform.AnnotateTIROpPattern(),
            relax.transform.DeadCodeElimination(),
        ]
    )(mod)
    if any(alignments):
        mod["main"] = mod["main"].with_attr(OFFSET_ALIGNMENT_ATTR, alignments)
    if transposes:
        mod["main"] = mod["main"].with_attr(TRANSPOSE_INPUTS_ATTR, transposes)
    for attr, value in output_layouts.items():
        mod["main"] = mod["main"].with_attr(attr, value)
    if importer.transpose_views:
        mod["main"] = mod["main"].with_attr(TRANSPOSE_VIEWS_ATTR, 1)
    if importer.requires_ascend_scalar_rounding:
        mod["main"] = mod["main"].with_attr(ASCEND_SCALAR_ROUNDING_ATTR, 1)
    return mod
