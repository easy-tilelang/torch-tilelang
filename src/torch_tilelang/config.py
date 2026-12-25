"""Options shared by named, manually configured and offline entry points."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace

ASCENDC_TARGET = '{"kind": "ascend", "mcpu": "dav-3510"}'


def _default_target():
    return os.getenv("TILELANG_DEFAULT_TARGET") or ASCENDC_TARGET


@dataclass(frozen=True)
class GraphConfig:
    target: str = field(default_factory=_default_target)
    debug: bool | str = False
    compare_native: bool = field(default=False, kw_only=True)

    def __post_init__(self):
        if not isinstance(self.target, str) or not self.target.strip():
            raise ValueError("target must be a nonempty target name or JSON string")
        if not isinstance(self.debug, (str, bool)) or (isinstance(self.debug, str) and not self.debug.strip()):
            raise ValueError("debug must be a boolean or nonempty directory path")
        if not isinstance(self.compare_native, bool):
            raise ValueError("compare_native must be a boolean")

    def override(self, kwargs):
        values = dict(kwargs.get("options") or {})
        values.update({key: kwargs[key] for key in ("target", "debug", "compare_native") if key in kwargs})
        return replace(self, **values)
