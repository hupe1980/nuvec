"""MLX's ``mlx.core.linalg``, plus rank-aware least squares.

The decompositions, inverses, solves and determinants run on the CPU, also on a GPU
stream (MLX raises for a GPU stream).
"""

from typing import NamedTuple

from . import _native
from ._native import Dtype, _linalg, array, asarray, issubdtype

cholesky = _linalg.cholesky
cholesky_inv = _linalg.cholesky_inv
cross = _linalg.cross
det = _linalg.det
diagonal = _linalg.diagonal
eig = _linalg.eig
eigh = _linalg.eigh
eigvals = _linalg.eigvals
eigvalsh = _linalg.eigvalsh
inv = _linalg.inv
lu = _linalg.lu
lu_factor = _linalg.lu_factor
matmul = _linalg.matmul
matrix_norm = _linalg.matrix_norm
matrix_transpose = _linalg.matrix_transpose
norm = _linalg.norm
outer = _linalg.outer
pinv = _linalg.pinv
qr = _linalg.qr
slogdet = _linalg.slogdet
solve = _linalg.solve
solve_triangular = _linalg.solve_triangular
svd = _linalg.svd
tensordot = _linalg.tensordot
trace = _linalg.trace
tri_inv = _linalg.tri_inv
vecdot = _linalg.vecdot
vector_norm = _linalg.vector_norm


class LeastSquares(NamedTuple):
    """NumPy tuple order. Residual sums are available even at deficient rank."""

    coefficients: array
    residuals: array
    rank: int
    singular_values: array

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

    def real(x: object) -> array:
        # Lists and NumPy arrays convert straight to float64, without a float32 step.
        x = x if isinstance(x, array) else asarray(x, Dtype.float64)
        if issubdtype(x.dtype, _native.DtypeCategory.complexfloating):
            raise TypeError("lstsq expects real inputs")
        return x.astype(Dtype.float64)

    weights = None if sample_weight is None else real(sample_weight)
    x, r, rank, s = _native._lstsq(real(a), real(b), rcond, require_full_rank, weights)
    return LeastSquares(x, r, rank, s)
