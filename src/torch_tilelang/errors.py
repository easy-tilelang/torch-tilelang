class UnsupportedGraphError(ValueError):
    """A PyTorch computation is outside the statically provable subset."""


class MeasurementUnavailableError(RuntimeError):
    """A device trace could not be collected or attributed reliably."""


class UnsupportedScheduleError(UnsupportedGraphError):
    """An exported tensor computation requires an external kernel compiler."""
