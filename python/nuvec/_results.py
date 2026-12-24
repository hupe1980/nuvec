"""Graph validation over trees of arrays."""

from . import _native
from ._transforms import _leaves


def validate(*arrays: object) -> None:
    """Check the graphs of arrays and trees of arrays without executing pending work."""
    _native._validate(_leaves(arrays))
