"""Opt-in compilation snapshots. Never add debug data to executable IR."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, is_dataclass
from datetime import datetime
import json
import logging
from pathlib import Path
from statistics import median
import sys
import threading
from weakref import WeakKeyDictionary

import torch
from tvm import relax

from ..compat.profiler import CALLS_PER_ROUND, WARMUP_CALLS, capture_kernel_plans
from ..compat.tilelang import describe_kernel
from ..compile_stats import phase
from ..errors import MeasurementUnavailableError
from ..fx_reference import can_profile_reference
from ..layout import compute_device
from ..provenance import launch_sources
from .run import report_directory

DEFAULT_DEBUG_DIR = "torch_tilelang_debug"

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
    from ..compat.profiler import measure_kernel_plans
    from ..fusion import MEASUREMENT_ROUNDS

    trace = _current.get()
    if trace is None:
        return
    samples = trace.timings
    counts = dict(baseline_kernels=baseline.kernel_count, selected_kernels=selected.kernel_count)
    if baseline not in samples or selected not in samples:
        if trace.selection_only:
            trace.data["device"] = dict(counts, reason="选优未采集完整样本，整网调试跳过补测")
            return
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
    from ..ordered import target_name

    examples = iter(inputs)
    for n in gm.graph.nodes:
        stack = n.meta.get("nn_module_stack") or {}
        value = next(examples, None) if n.op == "placeholder" else n.meta.get("example_value", n.meta.get("val"))
        yield dict(name=n.name, op=n.op, target=target_name(n), inputs=[v.name for v in n.all_input_nodes],
                   users=[v.name for v in n.users], module=str(list(stack.values())[-1][0]) if stack else
                   (str(n.target) if n.op == "call_module" else ""), tensor=_meta(value), source=n.meta.get("stack_trace", ""))


class _Trace:
    def __init__(self, path, names, inputs, *, selection_only):
        self.path = path
        self.selection_only = selection_only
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
            self.data["files"]["baseline_ir"] = self.write("baseline.ir.txt", mod.script(show_meta=True))

    def fused(self, before, grouped, after, strategy):
        main, _, origins, previous = self.lineage[before["main"]]
        groups = {gv.name_hint: fn for gv, fn in grouped.functions.items()
                  if isinstance(fn, relax.Function) and gv.name_hint != "main"}
        label = strategy if previous == "baseline" else previous + " + " + strategy
        self.lineage[after["main"]] = (main, groups, origins, label)

    def regrouped(self, before, after, absorbed, strategy):
        """Transfer FX origins to surviving bindings of a direct call-site rewrite."""
        main, groups, origins, previous = self.lineage[before["main"]]
        sources, _ = launch_sources(main, before["main"], groups, origins)
        updated = dict(origins)
        for block in before["main"].body.blocks:
            for binding in block.bindings:
                if binding.value in sources:
                    vid = binding.var.vid
                    calls = (binding.value, *absorbed.get(vid, ()))
                    updated[vid] = [node for call in calls for node in sources[call]]
        label = strategy if previous == "baseline" else previous + " + " + strategy
        self.lineage[after["main"]] = (after["main"], {}, updated, label)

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

    def _save_source(self, entry, kernel, target):
        """Read the selected JIT artifact, including cache hits, without recompiling it."""
        try:
            source = kernel.get_kernel_source()
            if not isinstance(source, str) or not source.strip():
                raise ValueError("TileLang returned empty device source")
            extension = {"ascend": "asc", "pto": "py"}.get(target, "txt")
            entry["source_text"] = source
            entry["source"] = self.write(f"launch-{entry['position']:03}.{extension}", source)
        except Exception as exc:
            entry["source_error"] = f"{type(exc).__name__}: {exc}"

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
            self._save_source(entry, kernel, runner.target_backend)
            self.data["launches"].append(entry)
        used = {n for entry in self.data["launches"] for n in entry["fx"]}
        self.data["unmapped"] = [n for n in self.data["fx"] if n not in used and n not in self.data.get("views", ())]


def _timing_summary(capture, index):
    """Summarize the whole plan and each launch position, including repeated names."""
    def stats(samples):
        return dict(median_us=median(samples) * 1000, samples_ms=samples)

    kernels = [dict(name=name, **stats(samples))
               for name, samples in zip(capture.names[index], capture.launch_samples[index], strict=True)]
    return dict(kernels=kernels, **stats(capture.samples[index]))


def _performance_lines(run):
    if run.get("timing_error"):
        yield f"跳过性能对比  |  {run['timing_error']}"
    elif run.get("timings"):
        timings = run["timings"]
        rounds = len(timings["TileLang"]["samples_ms"])
        longest = max(row["median_us"] for row in timings.values())
        yield f"NPU 内核累计耗时 · {rounds} 轮中位数 · 越短越好"
        for name, row in timings.items():
            us = row["median_us"]
            bar = "█" * round(32 * us / longest)
            yield f"  {name:<8}  {len(row['kernels']):2d} 次启动  {us:8.3f} µs  {bar}"
        ratio = run["speedup"]
        yield f"相对 Eager 加速比 {ratio:.3f}×  |  内核耗时变化 {1 / ratio - 1:+.2%}"


def _log_lines(data):
    """Render the same per-graph events to a text log and the offline page."""
    yield f"{data['created_at']}  Graph Hash={data['graph_hash']}  target={data['config']['target']}"
    for package in ("torch", "torch_npu", "tilelang"):
        if version := data.get(package + "_version"):
            yield f"{package} {version}"
    for node in data["native_nodes"]:
        yield f"native {node['name']}  {node['reason']}"
    for part in data["partitions"].values():
        for version in part["versions"]:
            yield f"[{version['directory']}]  inputs={version['inputs']}"
            for event in version["events"]:
                yield json.dumps(event, default=str, ensure_ascii=False)
            for launch in version["launches"]:
                kernel = (launch["kernel"] or {}).get("name", launch["primitive"])
                yield f"  #{launch['position']} {kernel}  FX={launch['fx']}"
                if launch.get("source_error"):
                    yield launch["source_error"]
            yield from version["warnings"]
            if version.get("error"):
                yield version["error"]
    if data.get("error"):
        yield data["error"]
    run = data.get("run", {})
    if "device" in run:
        yield f"{run['device']}  {run['dtype']}"
    for key, value in run.get("metrics", {}).items():
        yield f"{key} {value}"
    yield from _performance_lines(run)


class DebugSession:
    """One directory per Dynamo invocation, one immutable IR set per specialization."""

    def __init__(self, root, gm, inputs, config):
        root = Path(DEFAULT_DEBUG_DIR if root is True else root).expanduser().absolute()
        root.mkdir(parents=True, exist_ok=True)
        root, sessions = report_directory(root)
        from .identity import graph_digest, model_label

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
        for package in ("torch_npu", "tilelang"):
            version = getattr(sys.modules.get(package), "__version__", None)
            if version:
                self.data[f"{package}_version"] = str(version)
        self.data["config"]["debug"] = True
        (self.root / "original.fx.py").write_text(gm.code, encoding="utf-8")
        self.names = {}
        self.full_graph = False
        self._dirty = False
        self.closed = False
        self.grouped = sessions is not None
        if self.grouped:
            sessions.append(self)

    def plan(self, report, graph, sources):
        report.debug_report_path = str(self.root / "index.html")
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
                part.debug_session = self
            owned = {n for group in self.names.values() for names in group.values() for n in names}
            native = {n.name for n in report.native_nodes}
            for n in self.data["nodes"]:
                if n["op"].startswith("call_") and n["name"] not in owned and n["name"] not in native:
                    self.data["native_nodes"].append(dict(name=n["name"], target=n["target"],
                        reason="Outside planned partitions (partitioner supplied no detailed reason)"))
        if self.grouped:
            self.data["run"] = dict(metrics={"计时方式": "整网调试复用选优样本，跳过单图重放和分区补测"})
            return
        self.full_graph = len(self.data["partitions"]) == 1 and not self.data["native_nodes"] and not report.fallback_reason
        if not self.full_graph:
            native = self.data["native_nodes"]
            reason = native[0]["reason"] if native else report.fallback_reason or "图包含多个独立分区"
            self.data["run"] = dict(timing_error=reason)
            print(*_performance_lines(self.data["run"]), sep="\n", flush=True)
        self.save()
        print(f"[torch-tilelang] {report.debug_report_path}  Graph Hash={self.data['graph_hash']}", flush=True)
        print(f"[torch-tilelang] Search: {self.root.parent / 'graphs.html'}", flush=True)

    def benchmark(self, reference, runner, args):
        """Replay only the validated, pure partition when it covers the entire FX graph."""
        from ..runtime import NativeRunner

        trace = _current.get()
        if trace is None or not self.full_graph:
            return
        if getattr(runner, "uses_native", False):
            trace.data["timing_error"] = "分区选优已选择 Torch 原生执行"
            return
        launches = trace.data["launches"]
        if not launches:
            trace.data["timing_error"] = "没有可测量的内核启动"
            return
        if not can_profile_reference(args):
            trace.data["timing_error"] = "存在自定义张量行为，跳过原生分区重放"
            return
        device = compute_device(args)
        eager = NativeRunner(reference, runner.reshape_inputs, device)
        try:
            with torch.no_grad():
                capture = capture_kernel_plans((eager, runner), args, device, repeats=7, raw=True)
        except MeasurementUnavailableError as error:
            trace.data["timing_error"] = str(error)
            return
        if capture.names[1] != tuple((entry["kernel"] or {}).get("name") for entry in launches):
            trace.data["timing_error"] = "Measured kernels do not match the compiled graph"
            return
        timings = {"Eager": _timing_summary(capture, 0), "TileLang": _timing_summary(capture, 1)}
        name, = self.data["partitions"]
        for row, launch in zip(timings["TileLang"]["kernels"], launches, strict=True):
            row.update(partition=name, fx=launch["fx"], anchor=f"{trace.path.name}-{launch['position']}")
            launch["median_us"] = row["median_us"]
        trace.data["comparison"] = dict(
            timings=timings, warmup_calls=WARMUP_CALLS, calls_per_round=CALLS_PER_ROUND,
            speedup=timings["Eager"]["median_us"] / timings["TileLang"]["median_us"],
        )

    def _publish_comparison(self, trace, inputs):
        """Replace the graph summary on specialization, including failed or skipped plans."""
        version = trace.data
        fallback = next((e["fallback"] for e in version["events"] if e.get("fallback")), None)
        device = compute_device(inputs)
        device_name = str(device)
        if device is not None and device.type == "npu":
            device_name = f"{torch.npu.get_device_name(device)} ({device})"
        dtype = ", ".join(dict.fromkeys(str(x.dtype) for x in inputs if isinstance(x, torch.Tensor)))
        backend = "Torch" if "native_kernels" in version or fallback else "TileLang"
        run = dict(backend=backend, device=device_name, dtype=dtype)
        if not fallback and not version.get("error") and "selected_plan" in version:
            run["metrics"] = {"数值校验": "通过", "FX 节点": len(set(version["fx"])), "内核启动": len(version["launches"])}
        error = version.get("error") or fallback or version.get("timing_error")
        if error:
            run["timing_error"] = error
        else:
            run.update(version.get("comparison", {}))
        self.data["run"] = run
        print(*_performance_lines(run), sep="\n", flush=True)

    @phase("report")
    def save(self):
        from .html import render

        self.data["device_summary"] = _device_summary(self.data["partitions"])
        self.data["log"] = "\n".join(_log_lines(self.data)) + "\n"
        for name, content in (("run.log", self.data["log"]),
                              ("report.json", json.dumps(self.data, indent=2, default=str, ensure_ascii=False)),
                              ("index.html", render(self.data))):
            tmp = self.root / (name + ".tmp")
            tmp.write_text(content, encoding="utf-8")
            tmp.replace(self.root / name)

        if self.grouped:
            from .index import write_summary

            write_summary(self.root, self.data)
            return
        try:
            from .index import refresh
            refresh(self.root, self.data)
        except Exception:
            _log.warning("Could not update debug report index", exc_info=True)

    def compilation_failed(self, error):
        self.data["error"] = f"{type(error).__name__}: {error}"
        self._dirty = True
        self.flush()
        _log.warning("Compilation failed. Debug directory: %s", self.root)

    def flush(self, *, final=False):
        """Save changed plans together. Grouped sessions publish only at the end of the run."""
        if self.grouped and not final:
            return
        with self.lock:
            if not self._dirty and not final:
                return
            self.closed = final
            try:
                self.save()
                self._dirty = False
            except Exception:
                _log.warning("Could not write debug report in %s", self.root, exc_info=True)

    @contextmanager
    def capture(self, name, inputs):
        try:
            with self.lock:
                versions = self.data["partitions"][name]["versions"]
                path = self.root / f"{name}-{len(versions)}"
                path.mkdir()
                trace = _Trace(path, self.names[name], inputs, selection_only=self.grouped)
                trace.data["fx"] = [n for names in self.names[name].values() for n in names]
        except Exception:
            _log.warning("Could not initialize partition debug capture", exc_info=True)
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
                    if self.full_graph:
                        self._publish_comparison(trace, inputs)
                except Exception:
                    _log.warning("Could not publish graph timing", exc_info=True)
                self._dirty = True
