"""``.npz`` archives: zip files of ``.npy`` arrays, read and written with the native codec."""

import os
import tempfile
import zipfile
from typing import Any

from . import _native


def _savez(file: Any, compressed: bool, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
    arrays = {f"arr_{i}": a for i, a in enumerate(args)}
    for name in kwargs:
        if name in arrays:
            raise ValueError(f"[savez] Cannot use un-named variables and keyword {name}")
    arrays.update(kwargs)
    if isinstance(file, (str, os.PathLike)):
        file = os.fspath(file)
        if not file.endswith(".npz"):
            file += ".npz"
    method = zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(file, "w", method) as archive:
        for name, a in arrays.items():
            path = os.path.join(tmp, "a.npy")
            _native.save(path, a)
            archive.write(path, name + ".npy")


def savez(file: Any, *args: Any, **kwargs: Any) -> None:
    """Save arrays to an uncompressed ``.npz`` archive (positional ones as ``arr_0``, ...)."""
    _savez(file, False, args, kwargs)


def savez_compressed(file: Any, *args: Any, **kwargs: Any) -> None:
    """Save arrays to a compressed ``.npz`` archive (positional ones as ``arr_0``, ...)."""
    _savez(file, True, args, kwargs)


def load(
    file: Any,
    /,
    format: str | None = None,
    return_metadata: bool = False,
    *,
    stream: Any = None,
) -> Any:
    """Load a ``.npy`` array, or a ``.npz``, ``.safetensors`` or ``.gguf`` dictionary of arrays."""
    is_path = isinstance(file, (str, os.PathLike))
    fmt = format or (os.fspath(file).rsplit(".", 1)[-1] if is_path else None)
    if fmt != "npz":
        return _native.load(file, format, return_metadata, stream=stream)
    out = {}
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(file) as archive:
        for name in archive.namelist():
            path = archive.extract(name, tmp)
            out[name.removesuffix(".npy")] = _native.load(path, "npy", stream=stream)
    return out
