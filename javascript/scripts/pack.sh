#!/usr/bin/env bash
# From the repository root, run bash javascript/scripts/pack.sh VERSION OUTPUT_DIRECTORY.
set -euo pipefail

version=${1:?expected release version}
for dir in javascript{,/src,/src/webgpu,/src/wasm,/rust,/rust/wasm,/rust/wasm/src,/scripts,/tests}; do
  [[ ! -L "$dir" ]] || exit 1
done
for file in LICENSE-APACHE LICENSE-MIT THIRD_PARTY_NOTICES javascript/{README.md,package.json} \
  javascript/src/{core.js,node.js,addon.js,speech.js,speech.d.ts,lm-node.js,index.js,lazy.js,host.js,index.d.ts,lm.js,lm.d.ts,lm-worker.js} \
  javascript/src/webgpu/{decoder.js,index.js,worker.js,limits.js} \
  javascript/src/wasm/{index.js,execute.js,worker.js,assets.js,planner.js} \
  javascript/rust/{dense.rs,wasm/Cargo.toml,wasm/Cargo.lock,wasm/src/lib.rs,wasm/src/cpu.rs,wasm/src/planner.rs,wasm/src/language.rs} \
  javascript/scripts/build-wasm.sh javascript/tests/{portable.mjs,packed-types.ts}; do
  if [[ ! -f "$file" || -L "$file" ]]; then
    echo "Expected regular source file: $file" >&2
    exit 1
  fi
done
out=$(cd "${2:?expected output directory}" && pwd)
if [[ ! "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] ||
   [[ $(node -p "require('./javascript/package.json').version") != "$version" ]]; then
  echo "Expected the exact release version in javascript/package.json" >&2
  exit 1
fi

node --input-type=commonjs <<'JS'
const assert = require("node:assert/strict");
const pkg = require("./javascript/package.json");
assert.equal(pkg.name, "nuvec");
assert.equal(pkg.repository.directory, "javascript");
assert.deepEqual(pkg.publishConfig, { tag: "latest", access: "public" });
const fields = new Set(["name", "version", "description", "keywords", "license", "repository", "homepage", "bugs",
  "type", "exports", "files", "publishConfig"]);
for (const key of Object.keys(pkg)) {
  assert.ok(fields.has(key), `Unexpected package field: ${key}`);
}
assert.ok(Array.isArray(pkg.keywords) && pkg.keywords.length &&
  pkg.keywords.every(k => typeof k === "string" && k.trim()) &&
  new Set(pkg.keywords).size === pkg.keywords.length, "Expected unique npm keywords");
assert.equal(pkg.type, "module");
assert.deepEqual(pkg.exports, {
  "./lm": { types: "./lm.d.ts", node:"./lm-node.js", browser:"./lm.js" },
  "./speech": { types: "./speech.d.ts", node:"./speech.js" },
  "./lazy": { types: "./index.d.ts", node:"./node.js", default:"./lazy.js" },
  ".": { types: "./index.d.ts", node:"./node.js", default: "./index.js" },
});
for (const entry of [pkg.exports["."],pkg.exports["./lazy"]]) assert.deepEqual(Object.keys(entry), ["types","node","default"], "Node must precede default");
assert.deepEqual(pkg.files, ["core.js","node.js","addon.js","speech.js","speech.d.ts","lm-node.js","index.js","lazy.js","host.js","wasm/cpu.wasm", "index.d.ts", "wasm/execute.js", "wasm/index.js", "wasm/worker.js", "webgpu/decoder.js", "webgpu/index.js", "webgpu/limits.js", "webgpu/worker.js", "LICENSE-MIT", "LICENSE-APACHE", "THIRD_PARTY_NOTICES","lm.js","lm.d.ts","lm-worker.js","wasm/language.wasm","wasm/assets.js","wasm/planner.js"]);
assert.equal(pkg.repository.url, "git+https://github.com/hupe1980/nuvec.git");
JS

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir "$work/package" "$work/consumer"
cp LICENSE-APACHE LICENSE-MIT THIRD_PARTY_NOTICES javascript/{README.md,package.json} javascript/src/{core.js,node.js,addon.js,speech.js,speech.d.ts,lm-node.js,index.js,lazy.js,host.js,index.d.ts,lm.js,lm.d.ts,lm-worker.js} "$work/package/"
bash javascript/scripts/build-wasm.sh
mkdir "$work/package/wasm" "$work/package/webgpu"
# The GPU add-ons are platform versions of this package (pack-native.sh).
node - "$work/package/package.json" <<'JS'
const fs = require("node:fs"), file = process.argv[2], pkg = JSON.parse(fs.readFileSync(file));
pkg.optionalDependencies = Object.fromEntries(["darwin-arm64", "linux-arm64", "linux-x64"]
  .map(target => [`nuvec-${target}`, `npm:nuvec@${pkg.version}-${target}`]));
fs.writeFileSync(file, JSON.stringify(pkg, null, 2) + "\n");
JS
cp javascript/src/webgpu/{decoder.js,index.js,worker.js,limits.js} "$work/package/webgpu/"
cp javascript/src/wasm/{index.js,execute.js,worker.js,assets.js,planner.js} "$work/package/wasm/"
node --input-type=module - "$work/package" <<'JS'
import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { gzipSync, brotliCompressSync } from "node:zlib";
import { homedir } from "node:os";
const root = process.argv[2],dir=root+"/wasm";
const read=file=>readFileSync(root+"/"+file,"utf8");
const write=(file,src)=>writeFileSync(root+"/"+file,src);
function replace(file,token,value){
  const source=read(file);
  assert.equal(source.split(token).length,2);
  write(file,source.replace(token,value));
}
function checkPaths(bytes){
  for(const path of [process.cwd(),homedir()])assert(!bytes.includes(path),"local build path");
}
function binary(name,exports,limit){
  const bytes=readFileSync("javascript/rust/wasm/target/wasm32-unknown-unknown/release/"+name+".wasm");
  checkPaths(bytes);
  const module=new WebAssembly.Module(bytes);
  assert.deepEqual(WebAssembly.Module.imports(module),[]);
  assert.deepEqual(WebAssembly.Module.exports(module).map(e=>e.name).sort(),exports.sort());
  assert(gzipSync(bytes).length<=limit,name+" exceeds gzip budget");
  return bytes;
}
// Keep source line numbers for stack traces. Only strip standalone comments
// from the facade, which has no multiline templates or embedded shader code.
const facade = read("core.js");
assert(!facade.split("\n").some(line => line.split("`").length % 2 === 0),
       "Review multiline template before stripping facade comments");
write("core.js", facade.replace(/^[ \t]*\/\/ .+$/gm, ""));
const planner=binary("planner",["memory","reserve_steps","lower_dense","reserve_header","inspect_header"],45000);
replace("wasm/planner.js","NUVEC_PLANNER_BYTES",planner.toString("hex"));
const language=binary("language",["memory","decoder_block","load_tokenizer","decoder_layout","reserve_data","tokenize","decode_token"],180000);
write("wasm/language.wasm",language);
replace("lm-worker.js","LANGUAGE_ID",JSON.stringify([language.length,createHash("sha256").update(language).digest("hex")]));
const cpu=binary("nuvec_wasm",["memory","push","push_attention","push_layout","reserve","run","affine"],350000);
write("wasm/cpu.wasm",cpu);
replace("wasm/index.js","CPU_ID",JSON.stringify([cpu.length,createHash("sha256").update(cpu).digest("hex")]));
write("wasm/worker.js",read("wasm/execute.js")+"\n"+read("wasm/worker.js"));
const worker=readFileSync(dir+"/worker.js");
checkPaths(worker);
replace("wasm/index.js","WORKER_ID",JSON.stringify([worker.length,createHash("sha256").update(worker).digest("hex")]));
const gpu=["wasm/planner.js","lazy.js","core.js","wasm/execute.js","webgpu/index.js","webgpu/worker.js","webgpu/limits.js"];
const all=[...gpu,"wasm/assets.js","index.js","wasm/cpu.wasm","wasm/index.js","wasm/worker.js"];
const sum=(files,compress)=>files.reduce((total,file)=>total+compress(readFileSync(root+"/"+file)).length,0);
const lazy=sum(gpu,gzipSync),size=sum(all,gzipSync),br=sum(all,brotliCompressSync);
console.log("Lazy GPU gzip bytes:",lazy,"Browser runtime Brotli bytes:",br);
assert(lazy<=80000,"Lazy GPU exceeds 80 KB gzip");
assert(br<=350000,"Browser runtime exceeds 350 KB Brotli");
assert(size<=450000,"Browser runtime exceeds 450 KB gzip");
for (const path of JSON.parse(readFileSync(dir + "/../package.json")).files) {
  if (!/\.(?:js|ts|wasm)$/.test(path)) continue;
  const code = readFileSync(dir + "/../" + path, "utf8");
  assert.doesNotMatch(code, /qwen|151645|151936|335450584|11422654/i, "Checkpoint-specific code: " + path);
  if (path.endsWith(".wasm") || ["node.js","addon.js","speech.js","lm-node.js"].includes(path)) continue;
  assert.doesNotMatch(code, /nuvec\.node|createRequire|node:module|\b(metal|cuda)\b/i,
    "Native GPU code in portable package: " + path);
}
console.log("Browser runtime gzip bytes:",size);
JS
cp javascript/tests/{portable.mjs,packed-types.ts} "$work/consumer/"
cd "$work/package"
archive=$(npm pack --silent --ignore-scripts --offline)
[[ "$archive" == "nuvec-$version.tgz" ]]
tar -tzf "$archive" | LC_ALL=C sort > "$work/files"
diff -u - "$work/files" <<'FILES'
package/LICENSE-APACHE
package/LICENSE-MIT
package/README.md
package/THIRD_PARTY_NOTICES
package/addon.js
package/core.js
package/host.js
package/index.d.ts
package/index.js
package/lazy.js
package/lm-node.js
package/lm-worker.js
package/lm.d.ts
package/lm.js
package/node.js
package/package.json
package/speech.d.ts
package/speech.js
package/wasm/assets.js
package/wasm/cpu.wasm
package/wasm/execute.js
package/wasm/index.js
package/wasm/language.wasm
package/wasm/planner.js
package/wasm/worker.js
package/webgpu/decoder.js
package/webgpu/index.js
package/webgpu/limits.js
package/webgpu/worker.js
FILES
while IFS= read -r entry; do
  tar -xOzf "$archive" "$entry" | cmp - "${entry#package/}"
done < "$work/files"
cd "$work/consumer"
echo '{"private":true,"type":"module"}' > package.json
# Without the add-on, which npm would take from its cache once this version is published.
npm install --omit=optional --ignore-scripts --offline --no-audit --no-fund "../package/$archive"
node portable.mjs
if [[ -n "${NUVEC_TSC:-}" ]]; then
  "$NUVEC_TSC" --strict --noEmit --module nodenext --target es2022 packed-types.ts
fi
mv "../package/$archive" "$out/"
