#!/usr/bin/env bash
# Build and test this platform's GPU add-on, published as nuvec@VERSION-PLATFORM.
# From the repository root: bash javascript/scripts/pack-native.sh [OUTPUT_DIRECTORY]
set -euo pipefail
cd "$(dirname "$0")/../.."
root=$PWD
target=$(node -p 'process.platform+"-"+process.arch')
case "$target" in
  darwin-arm64) lib=libnuvec_node.dylib backend=metal ;;
  linux-x64|linux-arm64) lib=libnuvec_node.so backend=cuda ;;
  *) echo "GPU add-ons need Apple Silicon or Linux" >&2; exit 1 ;;
esac
mkdir -p "${1:-javascript/dist}"
out=$(cd "${1:-javascript/dist}" && pwd)
version=$(node -p 'require("./javascript/package.json").version')
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir "$work/package" "$work/consumer"

# Avoid shipping local directory names in panic locations.
printf -v CARGO_ENCODED_RUSTFLAGS '%s\037%s\037%s' "--remap-path-prefix=$PWD=/nuvec" \
  "--remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo" "--remap-path-prefix=$(rustc --print sysroot)=/rust"
export CARGO_ENCODED_RUSTFLAGS
cargo build --locked --release --manifest-path javascript/rust/native/Cargo.toml --target-dir javascript/rust/native/target
cp "javascript/rust/native/target/release/$lib" "$work/package/nuvec.node"
if grep -Fq -e "$PWD" -e "$HOME" "$work/package/nuvec.node"; then
  echo "The add-on contains a local build path" >&2; exit 1
fi
cp LICENSE-APACHE LICENSE-MIT THIRD_PARTY_NOTICES "$work/package/"
echo "GPU add-on of [nuvec](https://www.npmjs.com/package/nuvec) for $target. Install \`nuvec\`; npm adds this package." >"$work/package/README.md"
node - "$target" "$work/package/package.json" <<'JS'
const { name, version, license, repository, homepage, bugs } = require("./javascript/package.json");
const [target, file] = process.argv.slice(2), [os, cpu] = target.split("-");
require("node:fs").writeFileSync(file, JSON.stringify({
  name, version: `${version}-${target}`, description: `GPU add-on of nuvec for ${target}`,
  license, repository, homepage, bugs, main: "nuvec.node",
  files: ["nuvec.node", "LICENSE-MIT", "LICENSE-APACHE", "THIRD_PARTY_NOTICES"],
  os: [os], cpu: [cpu], ...(os === "linux" && { libc: ["glibc"] }), preferUnplugged: true,
}, null, 2) + "\n");
JS
addon=$(cd "$work/package" && npm pack --silent --offline --ignore-scripts)

unset CARGO_ENCODED_RUSTFLAGS
bash javascript/scripts/pack.sh "$version" "$work"
cp javascript/tests/{native,gpu,speech,lm}.mjs "$work/consumer/"
cd "$work/consumer"
echo '{"private":true}' >package.json
npm install --ignore-scripts --offline --no-audit --no-fund \
  "$work/nuvec-$version.tgz" "nuvec-$target@file:$work/package/$addon"
# Hosted runners have no usable GPU: there, check only that the add-on loads and reports.
node --input-type=module - "$backend" <<'JS'
import assert from "node:assert/strict";
import { doctor } from "nuvec";
const gpu = (await doctor()).devices[1];
console.log(gpu);
assert.equal(gpu.name, process.argv[2]);
assert(process.env.CI || gpu.status === "ready", "The GPU is not ready");
JS
node speech.mjs "$root/crates/nuvec-lm/tests/fixtures/speech"
node lm.mjs "$root/crates/nuvec-lm/tests/fixtures/qwen3_f32"
if [[ -z "${CI:-}" ]]; then node native.mjs "$backend"; fi
mv "$work/package/$addon" "$work/nuvec-$version.tgz" "$out/"
echo "$out/$addon"
