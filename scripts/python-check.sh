#!/usr/bin/env bash
# Build outside the package and test the installed wheel.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
for file in LICENSE-APACHE LICENSE-MIT THIRD_PARTY_NOTICES; do
    cmp "$file" "python/licenses/$file"
done
env_dir="$PWD/target/python-check"
uv venv --clear --python "${PYTHON:-3.11}" "$env_dir"
bin="$env_dir/bin"
uv pip install --python "$bin/python" "maturin>=1.16,<2" "numpy>=1.26" pytest mypy ruff \
    "ml-dtypes>=0.5; python_version == '3.11'"
"$bin/ruff" check python
"$bin/ruff" format --check python
(cd python && "$bin/mypy" nuvec)
out=$(mktemp -d "$PWD/target/wheel-XXXXXX")
trap 'rm -rf "$out"' EXIT
# Check private metadata without a toolkit or GPU. The standard build follows in the original tree.
bash python/stage-cuda.sh "$out/source"
"$bin/maturin" pep517 write-dist-info --locked -m "$out/source/python/Cargo.toml" --features cuda \
    --metadata-directory "$out" -i "$bin/python"
"$bin/maturin" build --release --locked -m python/Cargo.toml -i "$bin/python" --out "$out"
uv pip install --python "$bin/python" --no-deps "$out"/*.whl
"$bin/python" - "$out" <<'PYCODE'
import sys
import tomllib
from pathlib import Path
from importlib.metadata import PathDistribution, version

public = tomllib.loads(Path("Cargo.toml").read_text())["workspace"]["package"]["version"]
private, = Path(sys.argv[1]).glob("nuvec-*.dist-info")
assert PathDistribution(private).version == public + "+cu13"
assert version("nuvec") == public
PYCODE
"$bin/mypy" --strict python/tests/device_types.py
"$bin/python" -m pytest -q python/tests
