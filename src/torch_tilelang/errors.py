"""Errors owned by the external graph compiler."""


class UnsupportedGraphError(ValueError):
    """A graph is outside the supported graph compiler capability contract."""


class MeasurementUnavailableError(RuntimeError):
    """Profiling produced no usable measurements; device failures are separate."""

    retryable = True
