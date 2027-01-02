# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.6"]
# ///
"""Functions of complex numbers in complex128, for `crates/nuvec-core/tests/complex.rs`.

uv run scripts/fixtures/complex_functions.py > crates/nuvec-core/tests/fixtures/complex.txt

A line holds the function, then the real and imaginary parts of its operands and result.
"""

import itertools

import numpy as np

UNARY = "exp log log2 log10 log1p sqrt sin cos tan sinh cosh tanh round sign".split()
UNARY += "arcsin arccos arctan arcsinh arccosh arctanh".split()
PARTS = [0.0, -0.0, 1e-4, -0.3, 0.75, 1.0, -1.0, 1.5707964, -2.5, 12.0]
FAR = [(30.0, 1.0), (-60.0, 2.0), (1e6, -1e6), (-3e10, 2e-3), (1e-12, 3e-12), (0.6, 0.8)]


def line(name, *values):
    parts = [f"{float(p):.9g}" for v in values for p in (v.real, v.imag)]
    return " ".join([name, *parts])


def log1p(z):
    """NumPy's loses the real part of small numbers."""
    real = np.log1p(z.real * (2 + z.real) + z.imag**2) / 2
    return np.complex128(complex(real, np.arctan2(z.imag, 1 + z.real)))


def single(value):
    with np.errstate(all="ignore"):
        return np.complex128(np.complex64(value))


points = [single(complex(*p)) for p in [*itertools.product(PARTS, PARTS), *FAR]]
with np.errstate(all="ignore"):
    for name in UNARY:
        for z in points:
            out = log1p(z) if name == "log1p" else getattr(np, name)(z)
            if np.isfinite(single(out)):
                print(line(name, z, out))
    for a, b in itertools.product(points[::11], points[::9]):
        out = np.power(a, b)
        if a != 0 and np.isfinite(single(out)) and abs(b * np.log(a)) < 20:
            print(line("power", a, b, out))
        print(line("less", a, b, np.complex128(a < b)))
        print(line("maximum", a, b, np.maximum(a, b)))
        print(line("minimum", a, b, np.minimum(a, b)))
