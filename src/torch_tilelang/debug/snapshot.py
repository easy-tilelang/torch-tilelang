"""Describe the selected launches without modifying the schedule or running it again."""

from statistics import median


def launch_origins(result, node_names):
    """Follow eliminated producers through a rewrite, stopping at surviving group boundaries."""
    baseline = (result.baseline or result.runner).program.groups
    original = {v.name: v for g in baseline for v in g.nodes if v.name}
    selected = result.runner.program.groups
    retained = {v.name for g in selected for v in g.nodes if v.name}
    # A single FX operation may lower to anonymous calculations and a named output view.
    # Follow consumers only inside this operation, never through another named value.
    sources = {}
    for group in reversed(selected):
        for value in reversed(group.nodes):
            if value.name:
                sources[value] = {value.name}
            for parent in value.parents:
                if not parent.name:
                    sources.setdefault(parent, set()).update(sources.get(value, ()))
    for group, kernel in result.runner.launches():
        names = {n for v in group.nodes for n in sources.get(v, ())}
        pending = [original[n] for n in names if n in original]
        while pending:
            for parent in pending.pop().parents:
                if parent.name in original and parent.name not in retained and parent.name not in names:
                    names.add(parent.name)
                    pending.append(parent)
        yield tuple(n for n in node_names if n in names), kernel


def _entries(part, version, timings, fallback):
    name = part["name"]
    nodes = part["node_names"]
    if fallback or part["fallback_reason"]:
        yield dict(kind="fallback", node_names=nodes, reason=fallback or part["fallback_reason"])
    elif part["execution_backend"] == "torch":
        # The native trace gives us a sequence, but no one-to-one attribution to FX.
        kernels = [r["kernel"] for r in version["launches"]] if version else []
        yield dict(kind="native", node_names=nodes, kernel=", ".join(kernels), count=part["kernel_count"])
    elif part["compiled"] and not part["kernel_count"]:
        yield dict(kind="view", node_names=nodes)
    elif version:
        launches = (timings or {}).get("launches")
        # Standalone replay compares (reference, runner). Model reports only reuse selection samples.
        device = version["device"]
        samples = launches[1] if launches else device.get("launch_device_ms", ())
        count = len(version["launches"])
        if not samples and count == 1:
            samples = [(t,) for t in device["selected_device_ms"]]
        valid = count == part["kernel_count"] and samples and all(len(s) == count for s in samples)
        for i, row in enumerate(version["launches"]):
            ms = median(s[i] for s in samples) if valid else None
            yield dict(
                kind="fused" if len(row["fx"]) > 1 else "compiled", node_names=row["fx"], kernel=row["kernel"], count=1, ms=ms, launch=i
            )
    else:
        yield dict(kind="unknown", node_names=nodes, reason=f"{name} 未记录执行方案")


def snapshot(data, inputs):
    """Keep actual launch order within partitions, interleaved with native FX calls."""
    positions = {n: i for i, n in enumerate(inputs)}
    groups = []
    before = after = 0
    for part in data["status"]:
        name = part["name"]
        targets = dict(zip(part["node_names"], part["targets"], strict=True))
        record = data["partitions"].get(name, {})
        current = record.get("current")
        version = record["versions"][current] if current is not None else None
        if version:
            before += version["device"]["baseline_kernels"]
            after += version["device"]["selected_kernels"]
        entries = list(_entries(part, version, data["run"]["timings"], data["fallback"]))
        for entry in entries:
            entry.update(partition=name, targets=[targets[n] for n in entry["node_names"]])
        groups.append((positions[part["node_names"][0]], entries))
    for n in data["native_nodes"]:
        groups.append((positions[n["name"]], [dict(kind="native", node_names=[n["name"]], targets=[n["target"]], reason=n["reason"])]))
    plan = [p for _, group in sorted(groups, key=lambda pair: pair[0]) for p in group]
    for i, p in enumerate(plan, 1):
        p["name"] = f"#{i:02}"
    return dict(
        plan=plan,
        baseline_kernels=before,
        selected_kernels=after,
        fx_count=len(data["native_nodes"]) + sum(len(p["node_names"]) for p in data["status"]),
        native_count=len(data["native_nodes"]),
        targets=sorted({p["target_backend"] for p in data["status"] if p["target_backend"]}),
        calls={k: sum(p[k + "_calls"] for p in data["status"]) for k in ("compiled", "native", "fallback")},
        fallback=data["fallback"],
    )


def dependencies(plan, inputs):
    """Connect launches via FX inputs, skipping nodes without a device launch."""
    owners = {node: i for i, entry in enumerate(plan) for node in entry["node_names"]}
    origins = {}
    edges = set()
    for node, parents in inputs.items():
        upstream = {i for parent in parents for i in origins[parent]}
        if node in owners:
            target = owners[node]
            edges.update((i, target) for i in upstream if i != target)
            origins[node] = {target}
        else:
            origins[node] = upstream
    return sorted(edges)
