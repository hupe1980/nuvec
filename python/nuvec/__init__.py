"""Lazy arrays, composable transforms and offline inference."""

from typing import TYPE_CHECKING as _TYPE_CHECKING

from numpy import bool_ as bool_
from numpy import complex64 as complex64
from numpy import float16 as float16
from numpy import float32 as float32
from numpy import float64 as float64
from numpy import int8 as int8
from numpy import int16 as int16
from numpy import int32 as int32
from numpy import int64 as int64
from numpy import uint8 as uint8
from numpy import uint16 as uint16
from numpy import uint32 as uint32
from numpy import uint64 as uint64

from . import linalg as linalg
from . import lm as lm
from . import nn as nn
from ._array import Array as Array
from ._array import TensorInfo as TensorInfo
from ._array import arange as arange
from ._array import argmax as argmax
from ._array import argmin as argmin
from ._array import argsort as argsort
from ._array import argwhere as argwhere
from ._array import asarray as asarray
from ._array import broadcast_to as broadcast_to
from ._array import concatenate as concatenate
from ._array import cos as cos
from ._array import count_nonzero as count_nonzero
from ._array import erf as erf
from ._array import exp as exp
from ._array import expand_dims as expand_dims
from ._array import flatnonzero as flatnonzero
from ._array import guard_host_reads as guard_host_reads
from ._array import inspect_safetensors as inspect_safetensors
from ._array import load_safetensors as load_safetensors
from ._array import log as log
from ._array import log1p as log1p
from ._array import masked_select as masked_select
from ._array import max as max
from ._array import maximum as maximum
from ._array import mean as mean
from ._array import min as min
from ._array import minimum as minimum
from ._array import moveaxis as moveaxis
from ._array import nonzero as nonzero
from ._array import ones as ones
from ._array import prod as prod
from ._array import ravel as ravel
from ._array import relu as relu
from ._array import reshape as reshape
from ._array import rms_norm as rms_norm
from ._array import rope as rope
from ._array import rsqrt as rsqrt
from ._array import save_safetensors as save_safetensors
from ._array import scaled_dot_product_attention as scaled_dot_product_attention
from ._array import sigmoid as sigmoid
from ._array import silu as silu
from ._array import sin as sin
from ._array import softmax as softmax
from ._array import sort as sort
from ._array import sqrt as sqrt
from ._array import squeeze as squeeze
from ._array import stack as stack
from ._array import std as std
from ._array import sum as sum
from ._array import swapaxes as swapaxes
from ._array import swiglu as swiglu
from ._array import take as take
from ._array import take_along_axis as take_along_axis
from ._array import tanh as tanh
from ._array import transpose as transpose
from ._array import var as var
from ._array import where as where
from ._array import zeros as zeros
from ._device import BackendName as BackendName
from ._device import BackendStatus as BackendStatus
from ._device import CudaStats as CudaStats
from ._device import DeviceReport as DeviceReport
from ._device import cuda_stats as cuda_stats
from ._device import device as device
from ._device import device_report as device_report
from ._native import __version__ as __version__
from ._native import current_device as current_device
from ._native import metal_available as metal_available
from ._quantized import Quantized as Quantized
from ._quantized import dequantize as dequantize
from ._quantized import quantize as quantize
from ._quantized import quantized_matmul as quantized_matmul
from ._results import CudaProfile as CudaProfile
from ._results import CudaSupport as CudaSupport
from ._results import cuda_profile as cuda_profile
from ._results import cuda_support as cuda_support
from ._results import eval as eval
from ._results import eval_qualified_cuda as eval_qualified_cuda
from ._results import validate as validate
from ._transforms import CacheInfo as CacheInfo
from ._transforms import Compiled as Compiled
from ._transforms import compile as compile
from ._transforms import grad as grad
from ._transforms import jvp as jvp
from ._transforms import value_and_grad as value_and_grad
from ._transforms import vjp as vjp
from ._transforms import vmap as vmap

array = Array


if _TYPE_CHECKING:
    import numpy as _np

    bfloat16: type[_np.generic]
else:

    def __getattr__(name: str) -> object:
        if name == "bfloat16":
            from ._array import _bfloat16

            scalar = _bfloat16()
            globals()[name] = scalar
            return scalar
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
