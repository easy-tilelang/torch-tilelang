"""Optional trace publication independent of executable plan selection."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from tempfile import mkdtemp

from ..compat import profiler
from ..errors import MeasurementUnavailableError
from ..exchange import write
from .render import index, detail

_run = ContextVar("model_report", default=None)


def _json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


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
        for root, reports in folders.items():
            directory = Path(mkdtemp(prefix="run-", dir=root))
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
            index(directory, reports, title, metrics, prefix="../")
            print(directory / "graphs.html")


def _times(result):
    fusion = result.decision
    times = fusion.candidate_device_ms if fusion.accepted else fusion.baseline_device_ms
    if result.comparison and result.comparison.candidate_device_ms:
        times = result.comparison.baseline_device_ms if result.native else result.comparison.candidate_device_ms
    return dict(
        baseline_device_ms=fusion.baseline_device_ms,
        selected_device_ms=times,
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
        self.timings = None
        self.dirty = True
        self.run = _run.get()
        self.failure = None
        (self.directory / "fx.txt").write_text(self.fx)

    def record(self, part, result, reference, inputs, device):
        self.dirty = True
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
            for group, kernel in result.runner.launches():
                index = len(version["launches"])
                name = result.runner.kernel_reports[index].name
                fx = tuple(v.name for v in group.nodes if v.name) or part.node_names
                path = folder / f"launch-{index}"
                path.with_suffix(".tir").write_text(kernel.prim_func.script())
                try:
                    path.with_suffix(".txt").write_text(kernel.get_kernel_source() or "")
                except (AttributeError, RuntimeError) as exc:
                    warnings.append(f"device source unavailable: {exc}")
                self._launch(part.name, version, name, fx, f"{folder.name}/{path.name}")
        self._measure(result, inputs, device, reference, times, warnings)

    def _launch(self, part, version, name, fx, path=""):
        row = dict(
            kernel=name,
            fx=fx,
            partition=part,
            launch=len(version["launches"]) + 1,
            tir=f"{path}.tir" if path else "",
            source=f"{path}.txt" if path else "",
        )
        version["launches"].append(row)
        self.rows.append(row)

    def _measure(self, result, inputs, device, reference, times, warnings):
        if device.type != "npu":
            self.failure = "NPU measurement unavailable"
            return
        if self.run is not None or result.native or not result.runner.kernel_count:
            return
        try:
            if not times["selected_device_ms"]:
                capture = profiler.capture_kernel_plans((result.runner,), inputs, device, 3)
                times["selected_device_ms"] = capture.samples[0]
                if result.baseline is result.runner:
                    times["baseline_device_ms"] = capture.samples[0]
            if len(self.report.partitions) == 1 and not self.report.native_nodes:
                self.timings = asdict(profiler.capture_kernel_plans((reference, result.runner), inputs, device, 7, raw=True))
        except MeasurementUnavailableError as exc:
            self.failure = str(exc)
            warnings.append(str(exc))

    def publish(self):
        if not self.dirty:
            return
        rows = [r["versions"][-1]["device"] for r in self.partitions.values() if r["versions"]]
        totals = {
            key: sum(median(r[key]) for r in rows)
            if rows and len(rows) == len(self.report.partitions) and all(r[key] for r in rows)
            else None
            for key in ("baseline_device_ms", "selected_device_ms")
        }
        error = (
            self.failure
            or self.report.fallback_reason
            or next((p.fallback_reason for p in self.report.partitions if p.fallback_reason), None)
        )
        data = dict(
            graph_hash=self.digest,
            fx=self.fx,
            partitions=self.partitions,
            device_summary=totals,
            native_nodes=[asdict(n) for n in self.report.native_nodes],
            fallback=self.report.fallback_reason,
            run=dict(timings=self.timings, timing_error=error),
            status=[asdict(p) for p in self.report.partitions],
        )
        summary = dict(
            format=1,
            graph_hash=self.digest,
            directory=self.directory.name,
            rows=self.rows,
            partition_count=len(self.report.partitions),
            device_summary=totals,
        )
        _json(self.directory / "report.json", data)
        _json(self.directory / "summary.json", summary)
        (self.directory / "run.log").write_text(
            "\n".join(str(e) for r in self.partitions.values() for v in r["versions"] for e in v["events"] + v["warnings"])
        )
        path = self.directory / "index.html"
        path.write_text(detail(data))
        self.report.debug_report_path = str(path)
        if self.run is not None:
            reports = self.run.setdefault(self.root, [])
            reports[:] = [row for row in reports if row["directory"] != summary["directory"]]
            reports.append(summary)
        else:
            summaries = []
            for p in sorted(self.root.glob("graph-*/summary.json")):
                try:
                    entry = json.loads(p.read_text())
                except (OSError, ValueError):
                    continue
                if entry.get("format") == 1:
                    summaries.append(entry)
            index(self.root, [s for s in summaries if "directory" in s and "rows" in s])
        self.dirty = False
        print(path)
