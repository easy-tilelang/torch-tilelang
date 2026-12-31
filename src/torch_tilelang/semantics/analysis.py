"""A shared interpreter for partial metadata propagation and strict import."""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import fx
from torch.fx.node import map_aggregate

from ..errors import UnsupportedGraphError
from ..guards import check_storage
from ..ir import Graph, Value, transform
from . import indexing, matrix, reductions  # noqa: F401  Register operator rules.
from .elementwise import TransposedRows
from .layout import TENSOR_TYPES, check_layouts, check_read, describe
from .modules import ParameterRef, expand_module, registered_tensor
from .rules import NeedSpec, bind, check, resolve


class Analysis:
    def __init__(self, gm, *, partial, matrix_matmul_only, fuse_normalization=False, offline=False):
        self.gm = gm
        self.partial = partial
        self.offline = offline
        self.attributes = {}
        self.matrix_matmul_only = matrix_matmul_only
        self.fuse_normalization = fuse_normalization
        self.values = {}
        self.ops = {}
        self.slices = set()
        self.devices = set()
        self.autocast = {}
        self.invalid = {}
        self.reinfer = set()

    def autocast_dtype(self, device):
        if device in self.autocast:
            return self.autocast[device]
        return torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else None

    def input(self, x, name):
        value = describe(x, name, partition=self.partial)
        if x.device.type != "cpu" or x.is_floating_point():
            self.devices.add(x.device)
        if self.partial and type(x) in (torch.Tensor, torch.nn.Parameter) and x.device.type == "npu":
            check_storage(x)
        if x.storage_offset():
            self.slices.add(value)
        return value

    def bind_input(self, node, x):
        """A placeholder or native result starts a new region with its own specification."""
        value = self.input(x, node.name)
        known = node.meta.get("val", node.meta.get("example_value"))
        if type(known) in TENSOR_TYPES and (known.dtype != x.dtype or tuple(known.shape) != value.spec.shape):
            # A capture can use a different input shape or Meta conversion dtype.
            # Only metadata derived from this input then needs to be recomputed.
            self.reinfer.add(node)
        return value

    def attribute(self, path):
        """Bind each registered tensor once. Only the offline exporter may freeze it."""
        if path not in self.attributes:
            x = registered_tensor(self.gm, path)
            check(type(x) in (torch.Tensor, torch.nn.Parameter) and not x.is_meta, "expected a concrete registered tensor attribute")
            value = describe(x, path)
            check(not value.spec.transpose and not x.storage_offset(), "frozen attributes require compact zero-offset storage")
            if x.device.type == "npu":
                check_storage(x)
            self.attributes[path] = value, x
        return self.attributes[path][0]

    def argument(self, x):
        if isinstance(x, fx.Node):
            if x in self.invalid:
                raise UnsupportedGraphError(self.invalid[x])
            return self.values[x]
        if isinstance(x, ParameterRef):
            if self.offline:
                return self.attribute(x.path)
            check(self.partial, "module weights must be passed as graph inputs")
            return self.input(registered_tensor(self.gm, x.path), x.path)
        return x

    def call(self, node):
        if self.reinfer and any(n in self.reinfer for n in node.all_input_nodes):
            self.reinfer.add(node)
        if node.op == "call_module":
            target, args, kwargs = expand_module(self.gm, node, offline=self.offline)
        else:
            target, args, kwargs = node.target, node.args, node.kwargs
        check(not any(k.startswith("out") and k != "out_dtype" and v is not None for k, v in kwargs.items()), "explicit output buffer")
        rule = resolve(target, offline=self.offline)
        self.ops[node] = rule.op
        args, kwargs = map_aggregate((args, kwargs), self.argument)
        args, kwargs = bind(rule.op, target, args, kwargs)
        if indexing.primary_projection(node) and isinstance(args[0], tuple) and self.ops.get(node.args[0]) in ("bag_tuple", "bag_internal"):
            return args[0][0]
        if rule.op in ("bag_tuple", "bag_internal"):
            check(node.users and all(indexing.primary_projection(u) for u in node.users), "bag auxiliary outputs require Torch")
            check(
                len(args) <= len(target._schema.arguments) and kwargs.keys() <= {a.name for a in target._schema.arguments},
                "invalid bag arguments",
            )
        if rule.op == "matmul" and self.matrix_matmul_only:
            check(all(len(x.spec.shape) == 2 for x in args if isinstance(x, Value)), "matmul requires rank-2 operands")
        if not self.matrix_matmul_only and rule.op in ("sum", "mean", "amax", "softmax") and args and isinstance(args[0], Value):
            result = reductions.offline_reduction(rule, target, args, kwargs, self.fuse_normalization)
        else:
            result = rule.infer(rule.op, *args, **kwargs)
        if isinstance(result, Value):
            if any(result is self.values[n] for n in node.all_input_nodes):
                return result
            sensitive = (
                rule.op in {"sum", "softmax", "square", "rsqrt", "exp", "relax"}
                and kwargs.get("dtype") is None
                and result.spec.dtype != "float32"
            )
            result = replace(result, name=node.name, autocast_sensitive=sensitive)
            for device in self.devices:
                autocast = self.autocast_dtype(device.type) if device.type in ("cpu", "npu") else None
                if autocast is not None:
                    if rule.op in {"mm", "matmul", "bmm", "addmm", "linear"}:
                        check(autocast == result.spec.torch_dtype, "autocast changes matrix precision")
                    check(device.type != "npu" or not sensitive, "autocast promotes the operation to float32")
            if node not in self.reinfer:
                known = node.meta.get("val", node.meta.get("example_value"))
                if type(known) in TENSOR_TYPES and all(type(d) is int for d in known.shape):
                    check(
                        known.dtype == result.spec.torch_dtype, f"result dtype {result.spec.dtype} conflicts with FX metadata {known.dtype}"
                    )
                    check(tuple(known.shape) == result.spec.shape, "result shape conflicts with FX metadata")
        if isinstance(result, TransposedRows):
            user = node.next
            while user.op == "placeholder":
                user = user.next
            check(
                len(node.users) == 1
                and user in node.users
                and user.op in ("call_function", "call_method")
                and resolve(user.target).op == "bmm"
                and (user.args[1] if len(user.args) > 1 else user.kwargs.get("mat2")) is node,
                "rank-3 transpose must feed only the following bmm right operand",
            )
        check_read(rule.op, (self.values[n] for n in node.all_input_nodes if isinstance(self.values[n], Value)), self.slices)
        return result


def trace(gm, inputs, *, matrix_matmul_only=False, fuse_normalization=False, frozen=None):
    """Import a pure region. Input order and nested output positions follow the FX signature."""
    check(not (gm._forward_hooks or gm._forward_pre_hooks), "forward hooks require Torch execution")
    state = Analysis(
        gm, partial=False, matrix_matmul_only=matrix_matmul_only, fuse_normalization=fuse_normalization, offline=frozen is not None
    )
    sources = []
    devices = state.devices
    for node in gm.graph.nodes:
        try:
            if node.op == "placeholder":
                check(len(sources) < len(inputs), "missing FX input")
                x = inputs[len(sources)]
                value = state.bind_input(node, x)
                sources.append(value)
            elif node.op == "get_attr":
                check(state.offline, "live attributes must be lifted to region inputs")
                value = state.attribute(node.target)
            elif node.op == "output":
                check(len(sources) == len(inputs), "unexpected extra FX inputs")
                check(len(devices) <= 1, "all floating inputs must be on one device")
                constants = dict(state.attributes.values())

                def output(n):
                    result = state.argument(n)
                    check(isinstance(result, Value), "expected tensors or nested tuples of tensors as outputs")
                    if constants:
                        owner = result
                        while owner.op == "view":
                            owner = owner.args[0]
                        check(owner not in constants, "returning a frozen attribute or its view would change storage ownership")
                    return result

                graph = Graph((*sources, *constants), transform(node.args[0], output))
                check_layouts(graph, (*inputs, *constants.values()))
                if frozen is not None:
                    frozen.update(constants)
                return graph
            else:
                value = state.call(node)
            state.values[node] = value
        except (TypeError, UnsupportedGraphError, OverflowError) as error:
            raise UnsupportedGraphError(f"{node.name}: {error}") from error
        except NeedSpec as error:
            raise UnsupportedGraphError(f"{node.name}: missing tensor metadata") from error
    raise UnsupportedGraphError("FX graph has no output")
