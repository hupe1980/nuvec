#!/usr/bin/env python3
"""Compare nuvec's CUDA driver declarations with NVIDIA's cuda.h.

usage: cuda_driver.py path/to/cuda.h
"""

import re
import sys
from pathlib import Path

RUST = Path(__file__).resolve().parents[2] / "crates/nuvec-gpu/src/cuda/sys.rs"
SCALARS = {
    "c_int": {"int", "CUdevice"},
    "c_uint": {"unsigned int", "CUdevice_attribute", "CUjit_option"},
    "u8": {"unsigned char"},
    "u16": {"unsigned short"},
    "u64": {"unsigned long long"},
    "usize": {"size_t"},
    "[u8; 16]": {"CUuuid"},
    "c_char": {"char"},
    "c_void": {"void"},
}


def split(args: str) -> list[str]:
    args = args.strip()
    return [] if args in ("", "void") else [a.strip() for a in args.split(",")]


def matches(rust: str, c: str) -> bool:
    """Whether the C parameter `c` (type and name) has the ABI of the Rust type."""
    pointers = 0
    while found := re.match(r"\*(?:mut|const) (.*)", rust):
        rust, pointers = found[1], pointers + 1
    kind = re.sub(r"\b\w+$", "", c.replace("*", " * ")).replace("const", "")
    base = " ".join(kind.replace("*", " ").split())
    return kind.count("*") == pointers and base in SCALARS.get(rust, {rust})


def main() -> int:
    header = re.sub(r"/\*.*?\*/|//[^\n]*", "", Path(sys.argv[1]).read_text(), flags=re.S)
    source = RUST.read_text()
    errors = []
    versions = dict(re.findall(r"#\s*define (cu\w+)\s+(?:__CUDA_API_\w+\()?(cu\w+)\)?", header))
    # The end of the header repeats some names with their first, 32-bit form.
    c_functions = {}
    for name, args in re.findall(r"CUresult CUDAAPI (\w+)\(([^)]*)\);", header):
        c_functions.setdefault(versions.get(name, name), split(args))
    table = source[source.index("driver! {") :]
    functions = re.findall(r"^    (cu\w+)\((.*)\);$", table[: table.index("\n}")], flags=re.M)
    for name, args in functions:
        rust = [a.strip() for a in args.split(",")] if args else []
        c = c_functions.get(name)
        if c is None:
            errors.append(f"{name}: not in the header")
        elif len(c) != len(rust) or not all(map(matches, rust, c)):
            errors.append(f"{name}: ({', '.join(rust)}) is not ({', '.join(c)})")
    values = re.findall(r"const (CU\w+): \w+ = (\d+);", source)
    for name, value in values:
        found = re.search(rf"\b{name}\s*=\s*(0x[0-9a-fA-F]+|\d+)", header)
        if found is None or int(found[1], 0) != int(value):
            errors.append(f"{name} = {value}: the header has {found and found[1]}")
    print("\n".join(errors) or f"{len(functions)} functions and {len(values)} constants match")
    return bool(errors) or not functions


if __name__ == "__main__":
    sys.exit(main())
