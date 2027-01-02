class FileError(OSError, RuntimeError):
    """A file cannot be read or written: an `OSError`, as in Python, and a `RuntimeError`, as in
    MLX."""
