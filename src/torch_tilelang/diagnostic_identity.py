"""Structural FX fingerprints for browsing reports, independent of compiler cache keys."""

import hashlib
import json
import re

import torch


def graph_digest(gm, inputs):
    from .ordered import target_name

    indices = {node: i for i, node in enumerate(gm.graph.nodes)}

    def encode(v):
        if isinstance(v, torch.fx.Node):
            return ["ref", indices[v]]
        if isinstance(v, torch.Tensor):
            return ["tensor", str(v.dtype), str(v.device), list(map(str, v.shape)),
                    list(map(str, v.stride())) if v.layout == torch.strided else str(v.layout)]
        if isinstance(v, dict):
            return ["dict", [[encode(k), encode(val)] for k, val in v.items()]]
        if isinstance(v, (tuple, list)):
            return ["tuple" if isinstance(v, tuple) else "list", [encode(x) for x in v]]
        if isinstance(v, slice):
            return ["slice", encode(v.start), encode(v.stop), encode(v.step)]
        if isinstance(v, (int, float, str, bool)) or v is None:
            return v
        if isinstance(v, (torch.dtype, torch.device, torch.layout, torch.memory_format, torch.SymInt, complex)):
            return [type(v).__name__, str(v)]
        return [type(v).__module__, type(v).__qualname__]

    rows = []
    for node in indices:
        target = "" if node.op == "placeholder" else target_name(node)
        if node.op == "call_module":
            cls = type(gm.get_submodule(node.target))
            target = f"{cls.__module__}.{cls.__qualname__}"
        rows.append([node.op, target, encode(node.args), encode(dict(sorted(node.kwargs.items())))])
    payload = json.dumps([rows, encode(list(inputs))], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def model_label(gm, label):
    if label.strip():
        return re.sub(r"[^\w-]+", "_", label.strip())[:48]
    for node in gm.graph.nodes:
        for path, cls in (node.meta.get("nn_module_stack") or {}).values():
            if path in ("", "L['self']"):
                name = getattr(cls, "__name__", str(cls).rstrip("'>").split(".")[-1])
                if re.fullmatch(r"[\w-]{1,64}", name):
                    return name
    return "FX"
