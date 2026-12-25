"""Errors owned by the external graph compiler."""


class UnsupportedGraphError(ValueError):
    """A graph is outside the supported graph compiler capability contract."""


class MeasurementUnavailableError(RuntimeError):
    """Profiling produced no usable measurements; device failures are separate."""

    retryable = True


class UnsupportedScheduleError(ValueError):
    """A target declined a schedule, optionally identifying all rejected functions."""

    def __init__(self, message, *, symbols=()):
        super().__init__(message)
        self.symbols = frozenset(symbols)
