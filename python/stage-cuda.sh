#!/usr/bin/env bash
# Maturin and PyO3 both read the Python crate version. Keep public builds untouched.
set -euo pipefail
stage=${1:?expected a new staging directory}
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
version=$(sed -n 's/^version = "\([0-9.]*\)"/\1/p' "$root/Cargo.toml")
[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "expected a workspace release version" >&2; exit 1; }
if [[ $stage == --version ]]; then
    echo "$version+cu13"
    exit 0
fi
mkdir -- "$stage"
stage=$(cd "$stage" && pwd)
cd "$root"

ln -s "$PWD/crates" "$stage/crates"
cp Cargo.toml README.md rust-toolchain.toml "$stage/"
mkdir "$stage/python"
cp -R python/{src,licenses,nuvec,README.md,pyproject.toml} "$stage/python/"
sed "s/^version.workspace = true$/version = \"$version+cu13\"/" python/Cargo.toml > "$stage/python/Cargo.toml"
# Only the local, unpublished binding crate changes. Cargo still enforces --locked.
sed '/^name = "nuvec-python"$/ {
    n
    s/"$/+cu13"/
}' Cargo.lock > "$stage/Cargo.lock"
