"""CUDA admission checks and graph validation over trees of arrays."""

from typing import NamedTuple

from . import _native
from ._transforms import _leaves


class CudaProfile(NamedTuple):
    """Static CUDA eligibility for pending operations under default settings."""

    status: str
    code: str
    operation: str
    remedy: str


def cuda_profile(*arrays: object) -> CudaProfile:
    """Inspect pending operations offline. Evaluated arrays count as inputs.

    Returns candidate, experimental or unsupported. Check device readiness separately.
    """
    return CudaProfile(*_native._cuda_profile(_leaves(arrays)))


class CudaSupport(NamedTuple):
    """Current CUDA admission decision for a graph and host."""

    status: str
    code: str
    operation: str
    remedy: str


def cuda_support(*arrays: object) -> CudaSupport:
    """Check graph, host and release support without submitting work.

    May initialize CUDA. A compatible graph alone cannot establish qualification.
    """
    return CudaSupport(*_native._cuda_support(_leaves(arrays)))


def eval_qualified_cuda(*arrays: object) -> None:
    """Recheck CUDA support and raise RuntimeError before submission on refusal.

    Never changes the device or retries on CPU.
    """
    _native._eval_qualified_cuda(_leaves(arrays))


def validate(*arrays: object) -> None:
    """Check the graphs of arrays and trees of arrays without executing pending work."""
    _native._validate(_leaves(arrays))
