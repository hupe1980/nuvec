"""Rank-aware least squares on the CPU."""

from typing import NamedTuple

import numpy as np

from . import _native
from ._array import Array, asarray


class LeastSquares(NamedTuple):
    """NumPy tuple order. Residual sums are available even at deficient rank."""

    coefficients: Array
    residuals: Array
    rank: int
    singular_values: Array

    @property
    def is_full_rank(self) -> bool:
        return self.rank == self.singular_values.size


def lstsq(
    a: object,
    b: object,
    rcond: float | None = None,
    *,
    sample_weight: object | None = None,
    require_full_rank: bool = False,
) -> LeastSquares:
    """Fit a real tall matrix to one or more responses in float64.

    sample_weight accepts one finite nonnegative weight per row, with at
    least one positive. Residuals are weighted sums of squares. Rank and
    singular values use the square-root-scaled design. Zero-weight rows
    must remain finite and count toward the default cutoff.

    Singular values strictly above rcond times the largest are retained.
    The default is max(m,n) times float64 epsilon. At deficient rank return
    the minimum-norm fit, or raise ValueError with require_full_rank=True.
    """

    def real(x: object) -> Array:
        if not isinstance(x, Array):
            x = np.asarray(x)
        if x.dtype.kind == "c":
            raise TypeError("lstsq expects real inputs")
        return asarray(x, np.float64)

    weights = None if sample_weight is None else real(sample_weight)._tensor
    x, r, rank, s = _native.lstsq(
        real(a)._tensor, real(b)._tensor, rcond, require_full_rank, weights
    )
    return LeastSquares(Array._wrap(x), Array._wrap(r), rank, Array._wrap(s))
