"""The Array API's inspection interface (``nuvec.__array_namespace_info__()``)."""

from typing import Any

from . import _native

_KINDS = {
    "bool": ("bool_",),
    "signed integer": ("int8", "int16", "int32", "int64"),
    "unsigned integer": ("uint8", "uint16", "uint32", "uint64"),
    "real floating": ("float32",),
    "complex floating": ("complex64",),
}
_KINDS["integral"] = _KINDS["signed integer"] + _KINDS["unsigned integer"]
_KINDS["numeric"] = _KINDS["integral"] + _KINDS["real floating"] + _KINDS["complex floating"]
_KINDS["all"] = _KINDS["bool"] + _KINDS["numeric"]


class ArrayNamespaceInfo:
    """What the namespace supports, as the Array API standard asks."""

    def capabilities(self) -> dict[str, Any]:
        return {
            "boolean indexing": False,
            "data-dependent shapes": False,
            "max dimensions": None,
        }

    def default_device(self) -> _native.Device:
        return _native.default_device()

    def default_dtypes(self, *, device: Any = None) -> dict[str, _native.Dtype]:
        d = _native.Dtype
        return {
            "real floating": d.float32,
            "complex floating": d.complex64,
            "integral": d.int32,
            "indexing": d.int32,
        }

    def devices(self) -> tuple[_native.Device, ...]:
        kinds = (_native.DeviceType.cpu, _native.DeviceType.gpu)
        return tuple(
            _native.Device(kind, i)
            for kind in kinds
            if _native.is_available(kind)
            for i in range(_native.device_count(kind))
        )

    def dtypes(
        self, *, device: Any = None, kind: str | tuple[str, ...] | None = None
    ) -> dict[str, _native.Dtype]:
        """The standard's dtypes, all or of a ``kind``, by name."""
        kinds = ("all",) if kind is None else (kind,) if isinstance(kind, str) else kind
        for k in kinds:
            if k not in _KINDS:
                raise ValueError(f"unknown dtype kind {k!r}; expected one of {sorted(_KINDS)}")
        return {n.rstrip("_"): getattr(_native.Dtype, n) for k in kinds for n in _KINDS[k]}
