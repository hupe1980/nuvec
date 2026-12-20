#!/usr/bin/env bash
# Exercise the release boundary without credentials or network access.
set -euo pipefail

node --test javascript/tests/webgpu.mjs
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
version=$(node -p "require('./javascript/package.json').version")
bash javascript/scripts/pack.sh "$version" "$work"
archive="$work/nuvec-$version.tgz"
digest=$(shasum -a 256 "$archive" | cut -d' ' -f1)
check() { echo "$digest  $archive" | shasum -a 256 -c -; }
check
# A bare owner/file argument is GitHub shorthand to npm.
(
  cd "$work"
  mkdir approved
  cp "$archive" approved/
  # Keep the offline dry run independent of cached registry versions.
  npm publish --cache "$work/npm-cache" "./approved/nuvec-$version.tgz" --dry-run --offline --ignore-scripts --access public
)
printf 'unexpected' >> "$archive"
if check 2>/dev/null >/dev/null; then
  echo "accepted changed archive" >&2
  exit 1
fi

mkdir -p "$work/javascript/rust/wasm"
cp LICENSE-* THIRD_PARTY_NOTICES "$work/"
cp javascript/{README.md,package.json} "$work/javascript/"
cp -R javascript/{scripts,src,tests} "$work/javascript/"
cp javascript/rust/dense.rs "$work/javascript/rust/"
cp -R javascript/rust/wasm/{Cargo.toml,Cargo.lock,src} "$work/javascript/rust/wasm/"
cd "$work"
expect_failure() {
  if bash javascript/scripts/pack.sh "$1" "$work" >output.log 2>error.log; then
    echo "Accepted invalid package: $2" >&2
    exit 1
  fi
  grep -Fq "$2" error.log || { cat error.log >&2; exit 1; }
}
expect_failure "invalid" "Expected the exact release version"
mv javascript/src/index.js original.js
ln -s ../../original.js javascript/src/index.js
expect_failure "$version" "Expected regular source file: javascript/src/index.js"
rm javascript/src/index.js
mv original.js javascript/src/index.js

cp javascript/package.json original.json
for field in scripts dependencies bundledDependencies bin; do
  node -e 'const p=require("./original.json"); p[process.argv[1]]={install:"exit 1"}; require("node:fs").writeFileSync("javascript/package.json", JSON.stringify(p))' "$field"
  expect_failure "$version" "Unexpected package field: $field"
done
cp original.json javascript/package.json
for backend in webgpu wasm; do
  worker="javascript/src/$backend/worker.js"
  mv "$worker" old.js
  ln -s ../../../old.js "$worker"
  expect_failure "$version" "Expected regular source file: $worker"
  mv -f old.js "$worker"
done
