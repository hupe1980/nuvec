"""Backend availability and CUDA counters."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal, NamedTuple, TypeAlias

from . import _native

BackendName: TypeAlias = Literal["cpu", "metal", "cuda"]
BackendStatus: TypeAlias = Literal[
    "ready", "not_built", "kernel_only", "no_device", "unsupported", "driver_error"
]


class CudaStats(NamedTuple):
    """Process-wide managed allocator and kernel counters on CUDA device zero."""

    active_bytes: int
    peak_bytes: int
    cached_bytes: int
    system_allocations: int
    kernel_launches: int


def cuda_stats() -> CudaStats | None:
    """Read shared counters without evaluating work. Return None outside CUDA scopes."""
    row = _native._cuda_stats()
    return None if row is None else CudaStats(*row)


class DeviceReport(NamedTuple):
    """Build capabilities, current thread selection and runtime availability."""

    backend: BackendName
    compiled: bool
    array_support: bool
    selected: bool
    status: BackendStatus
    action: str | None

    @property
    def is_ready(self) -> bool:
        """Whether the backend can run its supported operations now."""
        return self.status == "ready"


def device_report() -> tuple[DeviceReport, ...]:
    """Report CPU, Metal and CUDA in order without changing device selection."""
    # The native rows hold the literal names and codes declared above.
    return tuple(DeviceReport(*row) for row in _native._device_report())  # type: ignore[arg-type]


@contextmanager
def _use(backend: BackendName) -> Iterator[None]:
    """Select a backend by name for new operations on this thread inside the block."""
    previous = _native._current_backend()
    _native._set_backend(backend)
    try:
        yield
    finally:
        _native._set_backend(previous)
