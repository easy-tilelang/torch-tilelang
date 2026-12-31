"""Optional trace publication independent of executable plan selection."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from tempfile import mkdtemp
import warnings

from ..compat import profiler
from ..errors import MeasurementUnavailableError
from ..exchange import write
from .render import atomic_write, index, detail
from .snapshot import dependencies, launch_origins, snapshot

_run = ContextVar("model_report", default=None)


def _json(path, data):
    atomic_write(path, json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n")


def _summaries(root):
    for path in sorted(root.glob("graph-*/summary.json")):
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(entry, dict) and entry.get("format") == 1 and entry.get("directory") == path.parent.name and "rows" in entry:
            yield entry


def _update_index(root, reports=None, **kwargs):
    try:
        # Include the directory scan in the lock so a stale snapshot cannot win.
        with (root / ".graphs.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            index(root, _summaries(root) if reports is None else reports, **kwargs)
    except OSError as exc:
        warnings.warn(f"Unable to update graph index: {exc}", stacklevel=2)


@contextmanager
def model_report(title: str):
    metrics = {}
    folders = {}
    token = _run.set(folders)
    error = None
    try:
        yield metrics
    except BaseException as exc:
        error = str(exc)
        raise
    finally:
        _run.reset(token)
        for root, graphs in folders.items():
            try:
                _publish_run(root, graphs, title, metrics, error)
            except OSError as exc:
                warnings.warn(f"Unable to publish model report: {exc}", stacklevel=2)


def _publish_run(root, graphs, title, metrics, error):
    directory = Path(mkdtemp(prefix="run-", dir=root))
    reports = [graph.write_report(f"../{directory.name}/graphs.html") for graph in graphs]
    run = dict(
        title=title,
        metrics=metrics,
        error=error,
        graphs=reports,
        graph_count=len(reports),
        partition_count=sum(g["partition_count"] for g in reports),
        native_graph_count=sum(g["partition_count"] == 0 for g in reports),
    )
    _json(directory / "run.json", run)
    index(directory, reports, title, metrics, prefix="../", run_link="run.json", error=error)
    _update_index(root, reports, title=title, metrics=metrics, run_link=f"{directory.name}/run.json", error=error)
    print(f"TileLang HTML report  {directory / 'graphs.html'}")


def _times(result):
    fusion = result.decision
    times = fusion.candidate_device_ms if fusion.accepted else fusion.baseline_device_ms
    if result.comparison and result.comparison.candidate_device_ms:
        times = result.comparison.baseline_device_ms if result.native else result.comparison.candidate_device_ms
    return dict(
        baseline_device_ms=fusion.baseline_device_ms,
        selected_device_ms=times,
        launch_device_ms=result.launch_device_ms,
        baseline_kernels=(result.baseline or result.runner).kernel_count,
        selected_kernels=len(result.native_names) if result.native else result.runner.kernel_count,
    )


class Recorder:
    def __init__(self, gm, config, report):
        self.root = Path(config.debug if isinstance(config.debug, str) else "torch_tilelang_debug").resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.fx = str(gm.graph)
        self.digest = sha256(self.fx.encode()).hexdigest()[:12]
        self.directory = Path(mkdtemp(prefix=f"graph-{self.digest}-", dir=self.root))
        self.report = report
        self.partitions = {}
        self.rows = []
        self.inputs = {n.name: tuple(v.name for v in n.all_input_nodes) for n in gm.graph.nodes}
        self.choices = {}
        (self.directory / "fx.txt").write_text(self.fx)

    def record(self, part, result, reference, inputs, device):
        versions = self.partitions.setdefault(part.name, {"versions": []})["versions"]
        folder = self.directory / f"{part.name}-{len(versions) + 1}"
        folder.mkdir()
        times = _times(result)
        warnings = list(result.warnings)
        events = [
            dict(stage="elementwise schedule" if same else "fusion", index=i, kernels=count, decision=asdict(dec), reason=dec.reason)
            for i, count, dec, same in result.trials
        ]
        events.append(dict(stage="算子融合", **asdict(result.decision)))
        if result.comparison:
            events.append(dict(stage="Torch vs TileLang", native_kernels=len(result.native_names), **asdict(result.comparison)))
        version = dict(
            fx=part.node_names,
            targets=part.targets,
            events=events,
            warnings=warnings,
            device=times,
            native_kernels=len(result.native_names),
            launches=[],
            folder=folder.name,
        )
        versions.append(version)
        for label, runner in (("baseline", result.baseline or result.runner), ("selected", result.runner)):
            try:
                (folder / f"{label}.py").write_text(write(runner.program).script())
            except Exception as error:
                warnings.append(f"Relax export failed: {error}")
        if result.native:
            for name in result.native_names:
                self._launch(part.name, version, name, part.node_names)
        else:
            for fx, kernel in launch_origins(result, part.node_names):
                index = len(version["launches"])
                name = result.runner.kernel_reports[index].name
                path = folder / f"launch-{index}"
                path.with_suffix(".tir").write_text(kernel.prim_func.script())
                source = ""
                try:
                    text = kernel.get_kernel_source()
                    if text:
                        path.with_suffix(".txt").write_text(text)
                        source = f"{folder.name}/{path.name}.txt"
                except (AttributeError, RuntimeError) as exc:
                    warnings.append(f"device source unavailable: {exc}")
                self._launch(part.name, version, name, fx, f"{folder.name}/{path.name}.tir", source)
        timings, failure = self._measure(result, inputs, device, reference, times, warnings)
        # Matching by identity also handles a later cache hit on an older input shape.
        self.choices.setdefault(part.name, []).append((result.decision, timings, failure))

    def _launch(self, part, version, name, fx, tir="", source=""):
        row = dict(
            kernel=name,
            fx=fx,
            partition=part,
            launch=len(version["launches"]) + 1,
            tir=tir,
            source=source,
        )
        version["launches"].append(row)
        self.rows.append(row)

    def _measure(self, result, inputs, device, reference, times, warnings):
        if device.type != "npu":
            return None, "NPU measurement unavailable"
        if _run.get() is not None or result.native or not result.runner.kernel_count:
            return None, None
        try:
            if not times["selected_device_ms"]:
                capture = profiler.capture_kernel_plans((result.runner,), inputs, device, 3)
                times["selected_device_ms"] = capture.samples[0]
                if capture.launches:
                    times["launch_device_ms"] = capture.launches[0]
                if result.baseline is result.runner:
                    times["baseline_device_ms"] = capture.samples[0]
            if len(self.report.partitions) == 1 and not self.report.native_nodes:
                return asdict(profiler.capture_kernel_plans((reference, result.runner), inputs, device, 7, raw=True)), None
        except MeasurementUnavailableError as exc:
            warnings.append(str(exc))
            return None, str(exc)
        return None, None

    def publish(self):
        folders = _run.get()
        if folders is not None:
            # Render once, after all batches, with final counters and the last active plan.
            folders.setdefault(self.root, {})[self] = None
            return
        first = not self.report.debug_report_path
        self.write_report("../graphs.html")
        _update_index(self.root)
        if first:
            print(f"TileLang HTML report  {self.report.debug_report_path}")

    def write_report(self, home):
        rows = []
        timings = failure = None
        for part in self.report.partitions:
            if part.name not in self.partitions:
                continue
            record = self.partitions[part.name]
            record["current"] = None
            if not self.report.fallback_reason:
                for i, (choice, capture, error) in enumerate(self.choices.get(part.name, ())):
                    if part.fusion_decision is choice:
                        record["current"] = i
                        rows.append(record["versions"][i]["device"])
                        timings = capture or timings
                        failure = error or failure
                        break
        totals = {
            key: sum(median(r[key]) for r in rows)
            if rows and len(rows) == len(self.report.partitions) and all(r[key] for r in rows)
            else None
            for key in ("baseline_device_ms", "selected_device_ms")
        }
        error = (
            failure or self.report.fallback_reason or next((p.fallback_reason for p in self.report.partitions if p.fallback_reason), None)
        )
        data = dict(
            graph_hash=self.digest,
            fx=self.fx,
            partitions=self.partitions,
            device_summary=totals,
            native_nodes=[asdict(n) for n in self.report.native_nodes],
            fallback=self.report.fallback_reason,
            run=dict(timings=timings, timing_error=error),
            status=[asdict(p) for p in self.report.partitions],
        )
        plan = snapshot(data, self.inputs)
        data.update(plan, edges=dependencies(plan["plan"], self.inputs))
        summary = dict(
            **plan,
            format=1,
            graph_hash=self.digest,
            directory=self.directory.name,
            rows=self.rows,
            partition_count=len(self.report.partitions),
            device_summary=totals,
        )
        _json(self.directory / "report.json", data)
        _json(self.directory / "summary.json", summary)
        events = (str(e) for r in self.partitions.values() for v in r["versions"] for e in v["events"] + v["warnings"])
        atomic_write(self.directory / "run.log", "\n".join(events))
        path = self.directory / "index.html"
        atomic_write(path, detail(data, self.directory, home))
        self.report.debug_report_path = str(path)
        return summary
