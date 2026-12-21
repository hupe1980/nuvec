#!/usr/bin/env bash
# Build and smoke-test a local platform archive without npm install hooks.
set -euo pipefail
cd "$(dirname "$0")/../.."
backend=${1:-}
case "$(node -p 'process.platform+"-"+process.arch')-$backend" in
  darwin-arm64-metal) lib=libnuvec_node.dylib ;;
  linux-x64-cuda) lib=libnuvec_node.so ;;
  *) echo "Use metal on Apple Silicon or cuda on Linux x64" >&2; exit 1 ;;
esac
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
version=$(node -p 'require("./javascript/package.json").version')
bash javascript/scripts/pack.sh "$version" "$work"
tar -xzf "$work/nuvec-$version.tgz" -C "$work"
args=(--locked --release --manifest-path javascript/rust/native/Cargo.toml --target-dir javascript/rust/native/target)
if [[ $backend == cuda ]]; then args+=(--features cuda); fi
cargo build "${args[@]}"
cp "javascript/rust/native/target/release/$lib" "$work/package/nuvec.node"
cp javascript/src/native.js "$work/package/node.js"
cp javascript/tests/{native,gpu}.mjs "$work/"
mkdir -p javascript/dist
out="$PWD/javascript/dist/nuvec-$version-$backend.tgz"
cd "$work/package"
node --input-type=commonjs <<'JS'
const pkg=require("./package.json");
pkg.files.push("nuvec.node");
pkg.os=[process.platform];
pkg.cpu=[process.arch];
pkg.private=true;
delete pkg.publishConfig;
require("node:fs").writeFileSync("package.json",JSON.stringify(pkg,null,2));
JS
archive=$(npm pack --silent --offline --ignore-scripts)
tar -xOzf "$archive" package/nuvec.node | cmp - nuvec.node
cd "$work"
echo '{"private":true}' >package.json
npm install --ignore-scripts --offline --no-audit --no-fund "./package/$archive"
node native.mjs "$backend"
mv "package/$archive" "$out"
echo "$out"
