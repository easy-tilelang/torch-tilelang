"""Cut only contiguous pure calls. Native FX instructions stay in source order."""

from __future__ import annotations

import operator
import warnings
from collections import OrderedDict
from threading import RLock

from torch import fx
from torch.fx.node import map_aggregate

from . import optimizer, semantics
from .compat.profiler import profiling_active
from .errors import UnsupportedGraphError
from .guards import fingerprint, validate_inputs
from .report import NativeNodeReport, PartitionReport, target_name
from .runtime import KernelPool, register_inputs


class Region:
    """One cache of verified programs per pure computation, bound on demand."""

    PLAN_LIMIT = 32

    def __init__(self, reference, report, config, debug):
        self.reference = reference
        self.report = report
        self.config = config
        self.__name__ = report.name
        self._lock = RLock()
        self._plans = OrderedDict()
        self._debug = debug

    def _resolve(self, inputs, device):
        key = fingerprint(inputs, device)
        result, step, retry = self._plans.get(key, (None, 1, 1))
        if result is None or (retry and step >= retry and not profiling_active()):
            result = optimizer.prepare(self.reference, inputs, device, self.config, KernelPool())
            retry = min(step * 2, step + 64) if result.retry_measurement else 0
            if self._debug:
                try:
                    self._debug.record(self.report, result, self.reference, inputs, device)
                except OSError as exc:
                    warnings.warn(f"Unable to save partition report: {exc}", stacklevel=2)
                    self._debug = None
            # Only the selected program is needed on subsequent calls.
            result.baseline = None
        else:
            result.runner.check_precision(device)
        self._plans[key] = (result, step + 1, retry)
        self._plans.move_to_end(key)
        if len(self._plans) > self.PLAN_LIMIT:
            self._plans.popitem(last=False)
        return result

    def __call__(self, *inputs):
        with self._lock:
            try:
                device = validate_inputs(inputs)
                result = self._resolve(inputs, device)
            except UnsupportedGraphError as error:
                self.report.record(error=error)
                result = None
            else:
                self.report.record(result)
        if result is None:
            return self.reference(*inputs)
        if result.native:
            register_inputs(inputs, device)
            return self.reference(*inputs)
        return result.runner.execute(inputs, device)


def _isolate(gm, nodes):
    body = fx.Graph()
    refs = {}
    variables = {}
    members = set(nodes)
    exports = []

    def substitute(value):
        if isinstance(value, fx.Node) and value in variables:
            return variables[value]
        if isinstance(value, (fx.Node, semantics.ParameterRef)):
            if value not in refs:
                refs[value] = body.placeholder(f"arg_{len(refs)}")
            return refs[value]
        return value

    for n in nodes:
        if n.op == "call_module":
            target, args, kwargs = semantics.expand_module(gm, n)
            args, kwargs = map_aggregate((args, kwargs), substitute)
            variables[n] = body.create_node("call_function", target, args, kwargs, name=n.name)
        else:
            variables[n] = body.node_copy(n, substitute)
            variables[n].meta.clear()
        if any(user not in members for user in n.users):
            exports.append(n)
    body.output(tuple(variables[n] for n in exports))
    return fx.GraphModule({}, body), tuple(refs), exports


def split(gm, inputs, config, report, target, debug):
    disjoint = set()
    reasons = semantics.partition(gm, inputs, disjoint=disjoint)
    program = fx.Graph()
    program.set_codegen(gm.graph._codegen)
    mapping = {}
    pending = []
    bindings = []

    def flush():
        if not pending:
            return
        reference, refs, exports = _isolate(gm, pending)
        # Even an unused result may have observable custom dispatch. Only a
        # validated plan may eliminate all launches for this region.
        index = len(report.partitions)
        part = PartitionReport(
            f"tilelang_partition_{index}",
            target_backend=target,
            node_names=tuple(n.name for n in pending),
            targets=tuple(target_name(n, compiled=True) for n in pending),
        )
        report.partitions.append(part)
        runner = Region(reference, part, config, debug)
        args = tuple(mapping[n] if isinstance(n, fx.Node) else program.get_attr(n.path) for n in refs)
        result = program.call_function(runner, args)
        for i, n in enumerate(exports):
            mapping[n] = program.call_function(operator.getitem, (result, i))
        pending.clear()

    for node in gm.graph.nodes:
        if node.op == "placeholder":
            mapping[node] = program.node_copy(node, mapping.__getitem__)
            continue
        if node in reasons and reasons[node] is None:
            if node.op == "call_module":
                bindings.append((node, semantics.expand_module(gm, node)))
            pending.append(node)
            continue
        flush()
        if node in reasons:
            report.native_nodes.append(NativeNodeReport(node.name, target_name(node), reasons[node]))
        mapping[node] = program.node_copy(node, mapping.__getitem__)
    return program, bindings, disjoint
