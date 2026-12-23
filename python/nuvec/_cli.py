"""The `nuvec` console script: the same command as the Rust `nuvec` binary."""

import signal
import sys

from . import _native


def main() -> None:
    # Ctrl-C ends the command at once, as it ends the native binary.
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    sys.exit(_native._cli(sys.argv[1:]))
