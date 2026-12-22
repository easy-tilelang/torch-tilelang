"""Opt-in debug sessions and compiler event hooks."""

from .run import model_report
from .session import DEFAULT_DEBUG_DIR, DebugSession, record, report_timing

__all__ = ["DEFAULT_DEBUG_DIR", "DebugSession", "model_report", "record", "report_timing"]
