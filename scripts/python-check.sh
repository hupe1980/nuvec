#!/usr/bin/env bash
# Build outside the package and test the installed wheel.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
for file in LICENSE-APACHE LICENSE-MIT THIRD_PARTY_NOTICES; do
    cmp "$file" "python/licenses/$file"
done
env_dir="$PWD/target/python-check"
python=3.11
# uv may otherwise choose an installed Intel build.
[[ $(uname -sm) != "Darwin arm64" ]] || python=cpython-3.11-macos-aarch64
uv venv --clear --python "${PYTHON:-$python}" "$env_dir"
bin="$env_dir/bin"
uv pip install --python "$bin/python" "maturin>=1.16,<2" "numpy>=1.26" pytest mypy ruff \
    "ml-dtypes>=0.5; python_version == '3.11'"
"$bin/ruff" check python
"$bin/ruff" format --check python
(cd python && "$bin/mypy" nuvec)
out=$(mktemp -d "$PWD/target/wheel-XXXXXX")
trap 'rm -rf "$out"' EXIT
"$bin/maturin" build --release --locked -m python/Cargo.toml -i "$bin/python" --out "$out"
uv pip install --python "$bin/python" --no-deps "$out"/*.whl
"$bin/mypy" --strict python/tests/device_types.py
"$bin/python" -m pytest -q python/tests
