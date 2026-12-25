"""Normalize an FX working copy and guard bindings captured outside Dynamo."""

from copy import deepcopy
import operator

import torch
from torch import fx

from .capabilities.inference import discard_unreliable_cast_metadata
from .capabilities.registry import MODULES
from .frontend import _has_forward_hooks
from .fx_embedding_bag import materialize_embedding_bag_outputs
from .fx_ops import is_plain_module, paired_index, paired_index_args, rms_norm_argument_reason
from .fx_reference import PartitionSources
from .fx_views import materialize_views, rewrite_bmm_transposes


def normalize_graph(gm, example_inputs):
    """Copy only graph structure. The source graph owns the live parameters."""
    working = fx.GraphModule(gm, deepcopy(gm.graph))
    sources = PartitionSources(gm, working)
    placeholders = dict(zip((n for n in working.graph.nodes if n.op == "placeholder"), example_inputs))
    discard_unreliable_cast_metadata(working)
    rewrite_bmm_transposes(working, placeholders)
    materialize_views(working, placeholders)
    materialize_embedding_bag_outputs(working)
    _normalize_paired_indexing(working)
    _expand_rms_norm_modules(working)
    return working, placeholders, sources


def _expand_rms_norm_modules(gm):
    # A weight read in the outer graph remains live when the user replaces a
    # Parameter. Importing it as a Relax constant would freeze the first value.
    for node in gm.graph.nodes:
        if node.op != "call_module":
            continue
        module = gm.get_submodule(node.target)
        if not is_plain_module(module, torch.nn.RMSNorm) or rms_norm_argument_reason(module.normalized_shape, module.eps) is not None:
            continue
        value = node.args[0] if node.args else node.kwargs["x"]
        weight = None
        if module.weight is not None:
            with gm.graph.inserting_before(node):
                weight = gm.graph.get_attr(f"{node.target}.weight")
        node.op = "call_function"
        node.target = torch.rms_norm
        node.args = (value, module.normalized_shape, weight, module.eps)
        node.kwargs = {}


def _normalize_paired_indexing(gm: fx.GraphModule) -> None:
    # Expose the three independent tensor operands of a paired gather.
    changed = False
    for node in gm.graph.nodes:
        if node.target is operator.getitem and (args := paired_index_args(node)) is not None:
            node.target, node.args = paired_index, args
            changed = True
    if changed:
        gm.graph.lint()
        gm.recompile()


def _module_options(module):
    """Only options baked into the partition, leaving live tensor reads alone."""
    if not is_plain_module(module, *MODULES, torch.nn.RMSNorm):
        return None
    if type(module) is torch.nn.ReLU:
        return (module.inplace,)
    if type(module) is torch.nn.Softmax:
        return (module.dim,)
    if type(module) is torch.nn.GELU:
        return (module.approximate,)
    return (tuple(module.normalized_shape), module.eps, module.weight is not None)


def manual_graph_guard(gm):
    # A manually supplied GraphModule has no Dynamo guards. GraphModule's
    # structural copy retains the original objects, not subsequent rebindings.
    bindings = []
    for target in dict.fromkeys(n.target for n in gm.graph.nodes if n.op in ("get_attr", "call_module")):
        read = operator.attrgetter(target)
        original = read(gm)
        bindings.append((read, original, _module_options(original)))

    def changed():
        if _has_forward_hooks(gm):
            return "Graph contains forward hooks"
        for read, original, options in bindings:
            if read(gm) is not original or _module_options(original) != options:
                return "FX graph binding or module options changed"
        return None

    return changed
