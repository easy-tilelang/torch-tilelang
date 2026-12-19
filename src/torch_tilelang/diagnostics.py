"""Opt-in compilation snapshots. Never add diagnostic data to executable IR."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, is_dataclass
from datetime import datetime
import json
import logging
from pathlib import Path
from statistics import median
import threading
from weakref import WeakKeyDictionary

import torch
from tvm import relax

from .compat.tilelang import describe_kernel
from .errors import MeasurementUnavailableError
from .layout import compute_device
from .provenance import launch_sources

_log = logging.getLogger(__name__)
_current = ContextVar("torch_tilelang_compilation", default=None)


def record(event, *args, **kwargs):
    """Compiler-only hooks. No graph or runner is held after partition preparation."""
    trace = _current.get()
    if trace is not None:
        try:
            getattr(trace, event)(*args, **kwargs)
        except Exception as exc:
            trace.data["warnings"].append(f"{event}: {exc}")


def report_timing(baseline, selected, args):
    """Use original measurements even when a later rewrite changes its reference."""
    from .compat.profiler import measure_kernel_plans
    from .fusion import MEASUREMENT_ROUNDS

    trace = _current.get()
    if trace is None:
        return
    samples = trace.timings
    counts = dict(baseline_kernels=baseline.kernel_count, selected_kernels=selected.kernel_count)
    if baseline not in samples or selected not in samples:
        # A partition with no viable candidate normally needs no timing.
        runners = (baseline,) if baseline is selected else (baseline, selected)
        try:
            with torch.no_grad():
                values = measure_kernel_plans(runners, args, compute_device(args), MEASUREMENT_ROUNDS)
        except MeasurementUnavailableError as error:
            trace.data["device"] = dict(counts, reason=str(error))
            return
        trace.samples(runners, values)
    trace.data["device"] = dict(
        counts, baseline_device_ms=samples[baseline], selected_device_ms=samples[selected],
        speedup=median(samples[baseline]) / median(samples[selected]),
    )


def _device_summary(partitions):
    """Sum the most recent plan per partition, never mix in failed or missing samples."""
    rows = {}
    for name, part in partitions.items():
        versions = part["versions"]
        if not versions:
            rows[name] = {"reason": "等待首次执行"}
            continue
        version = versions[-1]
        data = version.get("device")
        if not data:
            fallback = next((e["fallback"] for e in version["events"] if e.get("fallback")), None)
            rows[name] = {"reason": version.get("error") or fallback or "未生成可计时的 TileLang 方案"}
            continue
        row = rows[name] = {k: data[k] for k in ("baseline_kernels", "selected_kernels")}
        if "reason" in data:
            row["reason"] = data["reason"]
        else:
            row.update(baseline_us=median(data["baseline_device_ms"]) * 1000,
                       selected_us=median(data["selected_device_ms"]) * 1000, speedup=data["speedup"])
    total = None
    if rows and all("speedup" in row for row in rows.values()):
        total = {k: sum(row[k] for row in rows.values())
                 for k in ("baseline_kernels", "selected_kernels", "baseline_us", "selected_us")}
        total["speedup"] = total["baseline_us"] / total["selected_us"]
    return dict(partitions=rows, total=total)


def _meta(value):
    if isinstance(value, torch.Tensor):
        return dict(shape=list(map(str, value.shape)), dtype=str(value.dtype),
                    stride=list(map(str, value.stride())), device=str(value.device))
    if isinstance(value, (tuple, list)):
        return [_meta(v) for v in value]
    return type(value).__name__ if value is not None else None


def _nodes(gm, inputs):
    from .ordered import target_name

    examples = iter(inputs)
    for n in gm.graph.nodes:
        stack = n.meta.get("nn_module_stack") or {}
        value = next(examples, None) if n.op == "placeholder" else n.meta.get("example_value", n.meta.get("val"))
        yield dict(name=n.name, op=n.op, target=target_name(n), inputs=[v.name for v in n.all_input_nodes],
                   users=[v.name for v in n.users], module=str(list(stack.values())[-1][0]) if stack else
                   (str(n.target) if n.op == "call_module" else ""), tensor=_meta(value), source=n.meta.get("stack_trace", ""))


class _Trace:
    def __init__(self, path, names, inputs):
        self.path = path
        self.names = names
        self.lineage = {}
        self.calls = WeakKeyDictionary()
        self.plans = WeakKeyDictionary()
        self.timings = WeakKeyDictionary()
        self.merged = {}
        self.data = dict(directory=path.name, inputs=_meta(inputs), events=[], warnings=[], launches=[], files={})

    def samples(self, runners, samples):
        # Preserve the original reference. A cached candidate can be timed
        # again in a full search, in which case its last trial decides.
        self.timings.setdefault(runners[0], samples[0])
        self.timings.update(zip(runners[1:], samples[1:], strict=True))

    def write(self, name, text):
        (self.path / name).write_text(text, encoding="utf-8")
        return f"{self.path.name}/{name}"

    def event(self, stage, runner=None, **fields):
        if runner is not None and runner in self.plans:
            fields["plan"] = self.plans[runner]
        self.data["events"].append(dict(stage=stage, **{
            k: asdict(v) if is_dataclass(v) else v for k, v in fields.items()
        }))

    def merge(self, output, *nodes):
        self.merged[output] = nodes

    def lowered(self, mod, env, options):
        origins = {}
        for node, var in env.items():
            if node.op.startswith("call_") and isinstance(var, relax.Var):
                for source in self.merged.get(var, (node,)):
                    origins.setdefault(var.vid, []).extend(self.names.get(source.name, (source.name,)))
        self.merged.clear()
        strategy = " + ".join(options) or "baseline"
        self.lineage[mod["main"]] = (mod["main"], {}, origins, strategy)
        if not options:
            self.data["files"]["baseline"] = self.write("baseline.relax.txt", mod["main"].script())

    def fused(self, before, grouped, after, strategy):
        main, _, origins, previous = self.lineage[before["main"]]
        groups = {gv.name_hint: fn for gv, fn in grouped.functions.items()
                  if isinstance(fn, relax.Function) and gv.name_hint != "main"}
        label = strategy if previous == "baseline" else previous + " + " + strategy
        self.lineage[after["main"]] = (main, groups, origins, label)

    def launch(self, runner, expr):
        self.calls.setdefault(runner, []).append(expr)

    def candidate(self, runner, failed=None, error=None):
        """Keep rejected plans identifiable even if no executable was produced."""
        before, groups, origins, strategy = self.lineage[runner.main]
        number = len(self.data.setdefault("plans", [])) + 1
        self.plans[runner] = number
        plan = dict(id=number, strategy=strategy, operations=[])
        self.data["plans"].append(plan)
        if failed:
            plan.update(failed_primitive=failed, error=error)
            plan["ir"] = self.write(f"failed-{number}.ir.txt", runner.mod.script())
        sources, _ = launch_sources(before, runner.main, groups, origins)
        for i, call in enumerate(self.calls.get(runner, ())):
            item = dict(primitive=call.args[0].name_hint, fx=[n for n in self.data["fx"] if n in sources.get(call, ())])
            if not failed:
                kernel = describe_kernel(runner._launches[i])
                if kernel:
                    item["name"] = kernel.name
            plan["operations"].append(item)

    def finish(self, runner):
        if getattr(runner, "uses_native", False):
            # The capture identifies each launch in order. It does not say
            # which node in the Torch region produced an individual kernel.
            self.data.update(strategy="Torch 原生分区", native_kernels=runner.kernel_count)
            self.data["launches"] = [
                dict(position=i, primitive=None, fx=[], kernel=dict(name=name))
                for i, name in enumerate(runner.kernel_names, 1)
            ]
            return
        runner = getattr(runner, "runner", runner)
        if runner not in self.plans:
            return
        self.data["selected_plan"] = self.plans.get(runner)
        main = runner.main
        files = self.data["files"]
        files["selected"] = self.write("selected.relax.txt", main.script())
        files["lowered"] = self.write("selected.ir.txt", runner.mod.script())
        sources = {}
        try:
            before, groups, origins, strategy = self.lineage[main]
            self.data["strategy"] = strategy
            sources, views = launch_sources(before, main, groups, origins)
            self.data["views"] = sorted(views)
        except Exception as exc:
            self.data["warnings"].append(f"FX provenance unavailable: {exc}")
        for i, (call, kernel) in enumerate(zip(self.calls.get(runner, ()), runner._launches, strict=True), 1):
            name = call.args[0].name_hint
            report = describe_kernel(kernel)
            func = getattr(kernel, "prim_func", None)
            nodes = [n for n in self.data["fx"] if n in sources.get(call, ())]
            entry = dict(position=i, primitive=name, fx=nodes, kernel=asdict(report) if report else None)
            if func is not None:
                entry["tir"] = self.write(f"launch-{i:03}.tir.txt", func.script(show_meta=True))
                entry["script"] = func.script()
                entry["schedule"] = str(func.attrs.get("tl.graph_schedule", "")) if func.attrs is not None else ""
            self.data["launches"].append(entry)
        used = {n for entry in self.data["launches"] for n in entry["fx"]}
        self.data["unmapped"] = [n for n in self.data["fx"] if n not in used and n not in self.data.get("views", ())]


class Diagnostics:
    """One directory per Dynamo invocation, one immutable IR set per specialization."""

    def __init__(self, root, gm, inputs, config):
        root = Path("torch_tilelang_debug" if root is True else root).expanduser().absolute()
        root.mkdir(parents=True, exist_ok=True)
        from .diagnostic_identity import graph_digest, model_label

        digest = graph_digest(gm, inputs)
        now = datetime.now().astimezone()
        model = model_label(gm)
        prefix = f"graph-{model}-{now:%Y%m%d-%H%M%S}-{digest[:8]}"
        self.root = root / prefix
        suffix = 1
        while True:
            try:
                self.root.mkdir(mode=0o700)
                break
            except FileExistsError:
                suffix += 1
                self.root = root / f"{prefix}-{suffix}"
        self.lock = threading.RLock()
        self.data = dict(version=1, graph_hash=digest[:8], graph_digest=digest, model=model,
                         created_at=now.isoformat(timespec="microseconds"), config=asdict(config), nodes=list(_nodes(gm, inputs)), partitions={},
                         native_nodes=[], fallback_reason=None, torch_version=str(torch.__version__))
        self.data["config"]["debug"] = True
        (self.root / "original.fx.py").write_text(gm.code, encoding="utf-8")
        self.names = {}

    def plan(self, run, graph, sources):
        report = run.graph_report
        report.diagnostics_path = str(self.root / "index.html")
        self.data.update(fallback_reason=report.fallback_reason, native_nodes=[asdict(n) for n in report.native_nodes])
        if graph is not None:
            (self.root / "partitioned.fx.py").write_text(graph.code, encoding="utf-8")
            for p in report.partitions:
                part = graph.get_submodule(p.name)
                names = sources.names(part.original)
                self.names[p.name] = names
                members = {n for group in names.values() for n in group}
                calls = [n for n in self.data["nodes"] if n["name"] in members]
                self.data["partitions"][p.name] = dict(
                    nodes=names, targets=p.targets, versions=[],
                    inputs=list(dict.fromkeys(i for n in calls for i in n["inputs"] if i not in members)),
                    outputs=[n["name"] for n in calls if any(u not in members for u in n["users"])],
                )
                for label, gm in (("original", part.reference), ("rewritten", part.original)):
                    (self.root / f"{p.name}.{label}.fx.py").write_text(gm.code, encoding="utf-8")
                part.diagnostics = self
            owned = {n for group in self.names.values() for names in group.values() for n in names}
            native = {n.name for n in report.native_nodes}
            for n in self.data["nodes"]:
                if n["op"].startswith("call_") and n["name"] not in owned and n["name"] not in native:
                    self.data["native_nodes"].append(dict(name=n["name"], target=n["target"],
                        reason="Outside planned partitions (partitioner supplied no detailed reason)"))
        self.save()
        print(f"[torch-tilelang] {report.diagnostics_path}  Graph Hash={self.data['graph_hash']}", flush=True)
        print(f"[torch-tilelang] Search: {self.root.parent / 'graphs.html'}", flush=True)

    def save(self):
        from .diagnostic_html import render

        self.data["device_summary"] = _device_summary(self.data["partitions"])
        for name, content in (("report.json", json.dumps(self.data, indent=2, default=str, ensure_ascii=False)),
                              ("index.html", render(self.data))):
            tmp = self.root / (name + ".tmp")
            tmp.write_text(content, encoding="utf-8")
            tmp.replace(self.root / name)

        try:
            from .diagnostic_index import refresh
            refresh(self.root, self.data)
        except Exception:
            _log.warning("Could not update diagnostics index", exc_info=True)

    @contextmanager
    def capture(self, name, inputs):
        try:
            with self.lock:
                versions = self.data["partitions"][name]["versions"]
                path = self.root / f"{name}-{len(versions)}"
                path.mkdir()
                trace = _Trace(path, self.names[name], inputs)
                trace.data["fx"] = [n for names in self.names[name].values() for n in names]
        except Exception:
            _log.warning("Could not initialize partition diagnostics", exc_info=True)
            yield
            return
        token = _current.set(trace)
        try:
            yield
        except Exception as exc:
            trace.data["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            _current.reset(token)
            with self.lock:
                versions.append(trace.data)
                try:
                    self.save()
                except Exception:
                    _log.warning("Could not write partition diagnostics", exc_info=True)
