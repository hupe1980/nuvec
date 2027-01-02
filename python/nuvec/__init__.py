"""MLX's array API on a pure-Rust engine: lazy arrays, transforms and offline inference.

``import nuvec as mx`` runs most ``mlx.core`` code unchanged.
"""

import math as _math
import sys as _sys

from . import _native as _native
from . import _random as _random
from ._array_api import ArrayNamespaceInfo as _ArrayNamespaceInfo
from ._native import *
from ._native import __version__ as __version__
from ._native import array as array
from ._native import distributed as distributed
from ._native import fast as fast
from ._native import fft as fft
from ._native import random as random
from ._native import speech as speech

random.state = _random.state  # type: ignore[attr-defined]
_sys.modules[__name__ + ".random"] = random
_sys.modules[__name__ + ".distributed"] = distributed
_sys.modules[__name__ + ".fast"] = fast
_sys.modules[__name__ + ".fft"] = fft
_sys.modules[__name__ + ".speech"] = speech

bool_ = Dtype.bool_
uint8 = Dtype.uint8
uint16 = Dtype.uint16
uint32 = Dtype.uint32
uint64 = Dtype.uint64
int8 = Dtype.int8
int16 = Dtype.int16
int32 = Dtype.int32
int64 = Dtype.int64
float16 = Dtype.float16
bfloat16 = Dtype.bfloat16
float32 = Dtype.float32
float64 = Dtype.float64
complex64 = Dtype.complex64

complexfloating = DtypeCategory.complexfloating
floating = DtypeCategory.floating
inexact = DtypeCategory.inexact
signedinteger = DtypeCategory.signedinteger
unsignedinteger = DtypeCategory.unsignedinteger
integer = DtypeCategory.integer
number = DtypeCategory.number
generic = DtypeCategory.generic

cpu = DeviceType.cpu
gpu = DeviceType.gpu

e = _math.e
pi = _math.pi
inf = _math.inf
nan = _math.nan
euler_gamma = 0.5772156649015329
newaxis = None
__array_api_version__ = "2025.12"


def __array_namespace_info__() -> _ArrayNamespaceInfo:
    """What this Array API namespace supports."""
    return _ArrayNamespaceInfo()


class _PrintOptionsContext:
    def __init__(self, precision: int) -> None:
        self._precision = precision

    def __enter__(self) -> None:
        self._saved = get_printoptions().precision
        set_printoptions(self._precision)

    def __exit__(self, *exc: object) -> None:
        set_printoptions(self._saved)


def printoptions(precision: int = -1) -> _PrintOptionsContext:
    """Set the print options inside a ``with`` block."""
    return _PrintOptionsContext(precision)


from . import linalg as linalg
from . import metal as metal
from ._build import build_id as build_id
from ._device import BackendName as BackendName
from ._device import BackendStatus as BackendStatus
from ._device import CudaStats as CudaStats
from ._device import DeviceReport as DeviceReport
from ._device import cuda_stats as cuda_stats
from ._device import device_report as device_report
from ._io import load as load
from ._io import savez as savez
from ._io import savez_compressed as savez_compressed
from ._results import validate as validate
from ._transforms import checkpoint as checkpoint
from ._transforms import compile as compile
from ._transforms import custom_function as custom_function
from ._transforms import disable_compile as disable_compile
from ._transforms import enable_compile as enable_compile
from ._transforms import grad as grad
from ._transforms import jvp as jvp
from ._transforms import value_and_grad as value_and_grad
from ._transforms import vjp as vjp
from ._transforms import vmap as vmap


def __getattr__(name: str) -> object:
    # `nn`, `optimizers`, `utils` and `lm` load on first use, as MLX's separate packages.
    if name in ("nn", "optimizers", "utils", "lm"):
        import importlib

        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
