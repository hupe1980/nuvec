"""MLX's ``mlx.core.metal``: the Metal backend's availability, facts, memory, capture and kernel profile."""

from . import _native
from ._native import (
    clear_cache,
    get_active_memory,
    get_cache_memory,
    get_peak_memory,
    reset_peak_memory,
    set_cache_limit,
    set_memory_limit,
    set_wired_limit,
)

is_nax_available = _native._metal.is_nax_available
profile_report = _native._metal.profile_report
start_capture = _native._metal.start_capture
stop_capture = _native._metal.stop_capture


def is_available() -> bool:
    """Whether the Metal backend is available."""
    return _native.is_available(_native.DeviceType.gpu)


def device_info() -> dict[str, str | int]:
    """Facts about the GPU (``nuvec.device_info(nuvec.gpu)``)."""
    return _native.device_info(_native.DeviceType.gpu)


__all__ = [
    "clear_cache",
    "device_info",
    "get_active_memory",
    "get_cache_memory",
    "get_peak_memory",
    "is_available",
    "is_nax_available",
    "profile_report",
    "reset_peak_memory",
    "set_cache_limit",
    "set_memory_limit",
    "set_wired_limit",
    "start_capture",
    "stop_capture",
]
