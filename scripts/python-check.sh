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
uv pip install --python "$bin/python" "maturin>=1.16,<2" "numpy>=1.26" pytest mypy ruff
"$bin/ruff" check python
"$bin/ruff" format --check python
(cd python && "$bin/mypy" nuvec)
out=$(mktemp -d "$PWD/target/wheel-XXXXXX")
trap 'rm -rf "$out"' EXIT
export MACOSX_DEPLOYMENT_TARGET=15.0
"$bin/maturin" build --release --locked -m python/Cargo.toml -i "$bin/python" --out "$out"
uv pip install --python "$bin/python" --no-deps "$out"/*.whl
"$bin/python" -m pytest -q python/tests
