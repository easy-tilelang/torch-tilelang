"""Collect debug-enabled FX graphs within an explicit application run."""

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
import logging
from pathlib import Path
from tempfile import mkdtemp

_current_run = ContextVar("torch_tilelang_model_report", default=None)
_log = logging.getLogger(__name__)


def report_directory(root):
    """Keep explicit debug roots separate, including nested applications."""
    groups = _current_run.get()
    if groups is None:
        return root, None
    if root not in groups:
        prefix = datetime.now().strftime("run-%Y%m%d-%H%M%S-")
        groups[root] = (Path(mkdtemp(prefix=prefix, dir=root)), [])
    return groups[root]


@contextmanager
def model_report(title: str):
    """Group graphs compiled with debug enabled and reuse only selection timings.

    Enclose compilation and inference in this scope. The yielded mapping accepts
    application metrics as text. Each debug root gets one snapshot on exit.
    """
    groups = {}
    token = _current_run.set(groups)
    metrics = {}
    try:
        yield metrics
    except Exception as exc:
        metrics["运行异常"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        _current_run.reset(token)
        for directory, sessions in groups.values():
            for session in sessions:
                session.flush(final=True)
            try:
                from .index import publish_run

                path = publish_run(directory, title, metrics)
                print(f"[torch-tilelang] 整网调试报告 {path}", flush=True)
            except Exception:
                _log.warning("Cannot publish model report in %s", directory, exc_info=True)
