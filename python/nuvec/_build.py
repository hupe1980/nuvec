"""What tells one build of this package from another."""

import functools
import hashlib
from pathlib import Path

from . import _native


@functools.cache
def build_id() -> str:
    """The SHA-256 of the installed code: the native extension and every Python file of the
    package, in hexadecimal.

    The same wheel has the same id wherever it is installed. A rebuilt extension or an edited
    file has another, also under the same `__version__`: a key for what was computed with this
    code, such as stored embeddings. The files are read on the first call.
    """
    package = Path(__file__).parent
    files = {path.relative_to(package).as_posix(): path for path in package.rglob("*.py")}
    # Its file name differs between platforms and ways of building.
    files["_native"] = Path(_native.__file__)
    code = hashlib.sha256()
    for name, path in sorted(files.items()):
        code.update(f"{name}\0{hashlib.sha256(path.read_bytes()).hexdigest()}\n".encode())
    return code.hexdigest()
