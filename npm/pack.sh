#!/usr/bin/env bash
# From the repository root, run bash npm/pack.sh VERSION OUTPUT_DIRECTORY.
set -euo pipefail

version=${1:?expected alpha version}
out=$(cd "${2:?expected output directory}" && pwd)
if [[ ! "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+-alpha\.[0-9]+$ ]] ||
   [[ $(node -p "require('./npm/package.json').version") != "$version" ]]; then
  echo "Expected the exact alpha version in npm/package.json" >&2
  exit 1
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir "$work/package" "$work/consumer"
cp LICENSE-APACHE LICENSE-MIT npm/{README.md,package.json,index.js,index.d.ts} "$work/package/"
cp npm/test.mjs "$work/consumer/"
cd "$work/package"
archive=$(npm pack --silent --ignore-scripts --offline)
[[ "$archive" == "nuvec-$version.tgz" ]]
cd "$work/consumer"
echo '{"private":true}' > package.json
npm install --ignore-scripts --offline --no-audit --no-fund "../package/$archive"
node test.mjs
mv "../package/$archive" "$out/"
