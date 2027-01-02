// Run against the installed Node package: node lm.mjs FIXTURE, with the tiny random Qwen3
// checkpoint of crates/nuvec-lm/tests/fixtures/qwen3_f32.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { cpSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { doctor } from "nuvec";
import { load } from "nuvec/lm";
import { createRequire } from "node:module";

const { activeMemory } = createRequire(import.meta.url)(`nuvec-${process.platform}-${process.arch}`);

const dir = join(process.cwd(), "qwen3");
cpSync(process.argv[2], dir, { recursive: true });
// One letter per token, so that text and tokens correspond.
const vocab = Object.fromEntries(Array.from({ length: 256 }, (_, i) => [String.fromCodePoint(0x4e00 + i), i]));
delete vocab[String.fromCodePoint(0x4e03)], delete vocab[String.fromCodePoint(0x4e1b)];
Object.assign(vocab, { a: 3, b: 27 });
writeFileSync(join(dir, "tokenizer.json"), JSON.stringify({
  pre_tokenizer: { type: "ByteLevel" }, model: { type: "BPE", vocab, merges: [] },
}));
writeFileSync(join(dir, "chat_template.jinja"),
  "{% for m in messages %}{{ m.content }}{% endfor %}{% if flag %}a{% endif %}");

const gpu = (await doctor()).devices[1].status === "ready";
for (const device of gpu ? ["cpu", "gpu"] : ["cpu"]) {
  const model = await load(device === "cpu" ? dir : pathToFileURL(dir), { device });
  assert.deepEqual(model.encode("ab"), [3, 27]);
  assert.equal(model.decode([3, 27]), "ab");
  const vectors = await model.embed(["ab", "b", "ababab"], { dimensions: 8 });
  assert.deepEqual(vectors.map(v => [v.constructor, v.length]), Array(3).fill([Float32Array, 8]));
  const product = (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0);
  const [single] = await model.embed(["b"], { dimensions: 8 });
  assert(Math.abs(product(single, vectors[1]) - 1) < 1e-4);
  assert.deepEqual(await model.embed([]), []);
  await assert.rejects(model.embed("ab"), /array/);
  await assert.rejects(model.embed(["ab"], { prompt: "query" }), /no prompts/);
  await assert.rejects(model.embed(["ab"], { dimensions: 0 }), /positive/);
  const scores = await model.score(["ab", [3, 27], [{ role: "user", content: "ab" }], "b"], ["a", "b"]);
  assert.deepEqual(scores.map(s => [s.constructor, s.length]), Array(4).fill([Float32Array, 2]));
  const near = (a, b) => a.every((x, i) => Math.abs(x - b[i]) < 1e-4);
  assert(near(scores[0], scores[1]) && near(scores[0], scores[2]) && !near(scores[0], scores[3]));
  const flagged = await model.score([[{ role: "user", content: "b" }], [27, 3]], ["a", "b"], { template: { flag: true } });
  assert(near(flagged[0], flagged[1]));
  const exact = await load(dir, { device, float32: true });
  assert(near((await exact.score(["ab"], ["a", "b"]))[0], scores[0]));
  exact.dispose();
  const adapterPath = join(process.argv[2], "../adapters_qwen3");
  const adapted = await load(dir, { device, adapterPath });
  assert.deepEqual((await adapted.generate("a", { maxTokens: 1 })).tokens, [77]);
  adapted.dispose();
  await assert.rejects(load(dir, { device, adapterPath: dir }), /adapter_config/);
  assert.deepEqual(await model.score([], ["a"]), []);
  await assert.rejects(model.score("ab", ["a"]), /array/);
  await assert.rejects(model.score(["ab"], ["ab"]), /2 tokens/);
  await assert.rejects(model.score([[]], ["a"]), /0 tokens/);
  await assert.rejects(model.score([[1.5]], ["a"]), /token id/);
  const maxTokens = 12;
  const whole = await model.generate("a", { maxTokens });
  assert.equal(whole.promptTokens, 1);
  assert.equal(whole.tokens[0], 27); // As the Rust and Python tests of this checkpoint.
  assert(whole.text.startsWith("b"));
  assert(["length", "eos"].includes(whole.finishReason));
  assert(whole.promptTps > 0 && whole.generationTps >= 0);
  // A stream, ids and messages say the same, also side by side and through onText.
  const stream = async (prompt, options) => {
    let text = "", chunks = [];
    for await (const chunk of model.stream(prompt, { maxTokens, ...options })) chunks.push(chunk), text += chunk.text;
    assert(chunks.slice(0, -1).every(c => c.finishReason === undefined && c.text));
    assert.equal(chunks.at(-1).finishReason, whole.finishReason);
    return [text, chunks.flatMap(c => c.tokens)];
  };
  const said = [whole.text, whole.tokens];
  const message = [{ role: "user", content: "a" }];
  for (const got of await Promise.all([stream("a"), stream([3]), stream(message), stream("a")])) {
    assert.deepEqual(got, said);
  }
  assert.equal((await model.generate(message, { maxTokens: 1, template: { flag: true } })).promptTokens, 2);
  let heard = "";
  await model.generate("a", { maxTokens, onText: text => { heard += text; } });
  assert.equal(heard, whole.text);
  // Seeds repeat, their absence does not.
  const drawn = seed => model.generate("a", { maxTokens: 30, temperature: 5, seed }).then(r => r.tokens.join());
  assert.equal(await drawn(7), await drawn(7));
  assert.equal(new Set(await Promise.all(Array.from({ length: 6 }, () => drawn()))).size, 6);
  const stopped = await model.generate("a", { stop: "b" });
  assert.deepEqual([stopped.text, stopped.finishReason, stopped.tokens], ["", "stop", [27]]);
  const biased = await model.generate("a", { maxTokens: 1, logitBias: { 3: 1e6 } });
  assert.equal(biased.text, "a");
  assert.equal((await model.generate("a", { maxTokens: 0 })).text, "");
  // Leaving, aborting and failing callbacks end a generation; the model stays usable.
  for await (const _ of model.stream("a", { maxTokens })) break;
  const controller = new AbortController();
  await assert.rejects(async () => {
    for await (const _ of model.stream("a", { maxTokens: 1000, signal: controller.signal })) controller.abort();
  }, { name: "AbortError" });
  await assert.rejects(model.generate("a", { signal: AbortSignal.abort() }), { name: "AbortError" });
  await assert.rejects(model.generate("a", { onText() { throw new RangeError("mine"); } }), /mine/);
  assert.deepEqual(await stream("a"), said);
  // Streams that are left, aborted or fail release their caches.
  const before = activeMemory();
  const open = Array.from({ length: 8 }, () => model.stream("a", { maxTokens: 1000 }));
  await Promise.all(open.map(s => s.next()));
  assert(device === "cpu" || activeMemory() > before);
  await Promise.all(open.map(s => s.return()));
  for (let i = 0; i < 30; i++) {
    for await (const _ of model.stream("a", { maxTokens: 1000 })) break;
    await model.generate("a", { onText() { throw new RangeError("mine"); } }).catch(() => {});
  }
  assert.equal(activeMemory(), before);
  // A session reads only what is new, also from a file and after a stream was left.
  const session = await model.session();
  assert.deepEqual([session.tokens, whole.cachedTokens], [0, 0]);
  for await (const _ of model.stream("aaaa", { maxTokens: 1000, session })) break;
  const again = await model.generate("aaaab", { maxTokens, session });
  assert.deepEqual(again.tokens, (await model.generate("aaaab", { maxTokens })).tokens);
  assert.deepEqual([again.promptTokens, again.cachedTokens], [5, 4]);
  const file = join(process.cwd(), `talk-${device}.safetensors`);
  await session.save(pathToFileURL(file));
  const loaded = await model.session(file);
  assert.equal(loaded.tokens, session.tokens);
  const longer = await model.generate("aaaaba", { maxTokens, session: loaded });
  assert.deepEqual(longer.tokens, (await model.generate("aaaaba", { maxTokens })).tokens);
  assert.equal(longer.cachedTokens, 5);
  const busy = model.stream("aaaa", { maxTokens: 1000, session });
  await busy.next();
  await assert.rejects(model.generate("a", { session }), /another answer/);
  await busy.return();
  const other = await load(dir, { device });
  await assert.rejects(other.generate("a", { session }), /another model/);
  await assert.rejects(model.generate("a", { session: {} }), /model.session/);
  await assert.rejects(model.session(join(dir, "missing")));
  await assert.rejects(model.generate(message, { tools: [{ name: "f" }] }), /takes no tools/);
  assert.throws(() => model.stream("a", { onText() {} }), /loop over stream/);
  // A batch answers as the model does, more requests at once than there are threads to wait on.
  const batch = model.batch({ maxBatch: 6 });
  const prompts = Array.from({ length: 12 }, (_, i) => "ab".repeat(i + 1));
  const each = { maxTokens, regex: "[ab]{4}" };
  const alone = [];
  for (const prompt of prompts) alone.push((await model.generate(prompt, each)).tokens);
  const together = await Promise.all(prompts.map(prompt => batch.generate(prompt, each)));
  assert.deepEqual(together.map(a => a.tokens), alone);
  assert.deepEqual((await batch.generate(message, { maxTokens })).tokens, whole.tokens);
  for await (const _ of batch.stream("aaaa", { maxTokens: 1000, session })) break;
  assert(session.tokens >= 4);
  const stop = new AbortController();
  await assert.rejects(async () => {
    for await (const _ of batch.stream("a", { maxTokens: 1000, signal: stop.signal })) stop.abort();
  }, { name: "AbortError" });
  await assert.rejects(batch.generate("a", { temperature: -1 }), /temperature/);
  const { running: left, waiting, generatedTokens } = batch.stats();
  assert(left <= 1 && waiting === 0 && generatedTokens > 0);
  const going = batch.stream("a", { maxTokens });
  await going.next();
  await batch.close();
  for await (const _ of going);
  await assert.rejects(batch.generate("a"), /closed/);
  const small = model.batch({ maxBatch: 1, maxWaiting: 1 });
  const many = await Promise.allSettled(Array.from({ length: 9 }, () => small.generate("a", { maxTokens: 200 })));
  assert(many.some(r => r.reason?.code === "QueueFull") && many.some(r => r.status === "fulfilled"));
  await small.close();
  assert.throws(() => model.batch({ max: 1 }), /Unknown option max/);
  assert.throws(() => model.batch({ maxBatch: 0 }), /max_batch/);
  // Wrong input names what is wrong.
  for (const [options, message] of [
    [{ max_tokens: 3 }, /Unknown option max_tokens/], [{ maxTokens: "3" }, /maxTokens must be a number/],
    [{ maxTokens: -1 }, /maxTokens/], [{ maxTokens: 1.5 }, /maxTokens/], [{ topK: NaN }, /topK/],
    [{ temperature: -1 }, /temperature/], [{ temperature: NaN }, /temperature/], [{ topP: 2 }, /top_p/],
    [{ seed: 2 ** 60 }, /seed/], [{ stop: "" }, /stop/], [{ logitBias: { a: 1 } }, /logitBias/],
    [{ template: { flag: true } }, /template/],
  ]) await assert.rejects(model.generate("a", options), message);
  for (const prompt of ["", [], 3, null, [1.5], [-1], [1e9]]) await assert.rejects(model.generate(prompt));
  await assert.rejects(model.stream([{ content: "a" }], { template: { flag: "x".repeat(3) }, maxTokens: -1 }).next());
  // A disposed model finishes what it started.
  const running = model.stream("a", { maxTokens });
  let text = (await running.next()).value.text;
  model.dispose();
  for await (const chunk of running) text += chunk.text;
  assert.equal(text, whole.text);
  await assert.rejects(model.generate("a"), /disposed/);
}
await assert.rejects(load(join(dir, "missing")), Error);
await assert.rejects(load(dir, { device: "tpu" }), /cpu or gpu/);
await assert.rejects(load(undefined), TypeError);
const bare = join(process.cwd(), "qwen3-bare");
cpSync(dir, bare, { recursive: true });
rmSync(join(bare, "chat_template.jinja"), { force: true });
const plain = await load(bare, { device: "cpu" });
await assert.rejects(plain.generate([{ role: "user", content: "a" }]), /no chat template/);
assert.equal((await plain.generate("a", { maxTokens: 1 })).tokens[0], 27);

// The checkpoint's tokens after `a`, named so that they spell reasoning, text and a tool call.
const talk = join(process.cwd(), "qwen3-tools");
cpSync(dir, talk, { recursive: true });
const markers = { "<think>": 3, "</think>": 83, "<tool_call>": 19, "</tool_call>": 39 };
writeFileSync(join(talk, "tokenizer.json"), JSON.stringify({
  added_tokens: Object.entries(markers).map(([content, id]) => ({ id, content })),
  pre_tokenizer: { type: "ByteLevel" },
  model: { type: "BPE", vocab: { plan: 27, ok: 51, '{"name":"ls","arguments":{"path":"/"}}': 107 }, merges: [] },
}));
writeFileSync(join(talk, "chat_template.jinja"), "{# <tool_call> tool_call.name #}{% if tools %}{% endif %}<think>");
const agent = await load(talk, { device: "cpu" });
const ask = [{ role: "user", content: "list" }];
const tools = [{ name: "ls", parameters: { properties: { path: { type: "string" } } } }];
const reply = await agent.generate(ask, { tools, maxTokens: 6 });
assert.deepEqual([reply.reasoning, reply.text], ["plan", "ok"]);
assert.equal(reply.toolCalls.length, 1);
assert.equal(reply.toolCalls[0].name, "ls");
assert.deepEqual(JSON.parse(reply.toolCalls[0].arguments), { path: "/" });
assert.equal(reply.toolCalls[0].valid, true);
assert.equal(reply.message.tool_calls[0].function.name, "ls");
let thought = "", spoken = "", called = [];
for await (const chunk of agent.stream(ask, { tools, maxTokens: 6 })) {
  thought += chunk.reasoning ?? "", spoken += chunk.text ?? "";
  if (chunk.toolCall) called.push(chunk.toolCall);
}
assert.deepEqual([thought, spoken, called], ["plan", "ok", reply.toolCalls]);
// Only the closing marker is missing.
assert.deepEqual((await agent.generate(ask, { tools, maxTokens: 5 })).toolCalls, reply.toolCalls);
// Reasoning stays free, and the answer after it is what was asked for.
const forced = await agent.generate(ask, { tools, toolChoice: "ls", maxTokens: 99 });
assert.deepEqual([forced.reasoning, forced.text, forced.finishReason], ["plan", "", "eos"]);
assert.deepEqual(forced.toolCalls, reply.toolCalls);
// One or more calls: this model repeats its own until the tokens run out.
const several = (await agent.generate(ask, { tools, toolChoice: "required", maxTokens: 9 })).toolCalls;
assert.ok(several.length > 1);
for (const call of several) assert.deepEqual(JSON.parse(call.arguments), { path: "/" });
const schema = { type: "object", properties: { name: { const: "ls" }, arguments: {} } };
const shaped = await agent.generate(ask, { schema, maxTokens: 99 });
assert.deepEqual([shaped.reasoning, JSON.parse(shaped.text).name], ["plan", "ls"]);
assert.equal((await agent.generate(ask, { regex: /(ok){3}/, maxTokens: 99 })).text, "okokok");
assert.equal((await agent.generate(ask, { grammar: 'start: "ok"', maxTokens: 99 })).text, "ok");
await assert.rejects(agent.generate(ask, { schema: { type: "array", uniqueItems: true } }), /uniqueItems/);
await assert.rejects(agent.generate(ask, { tools, toolChoice: "rm" }), /rm/);
await assert.rejects(agent.generate(ask, { schema, regex: "a" }), /Only one/);
await assert.rejects(agent.generate(ask, { toolChoice: "required" }), /needs tools/);
await assert.rejects(agent.generate(ask, { strict: true }), /strict needs tools/);

// A download, from a local server that answers as the Hub does.
const commit = "0123456789abcdef0123456789abcdef01234567";
const names = ["config.json", "tokenizer.json", "chat_template.jinja", "model.safetensors"];
const files = new Map(names.map(name => [name, readFileSync(join(dir, name))]));
const siblings = names.map(rfilename => {
  const data = files.get(rfilename), size = data.length;
  const blobId = createHash("sha1").update(`blob ${size}\0`).update(data).digest("hex");
  return { rfilename, size, blobId };
});
const server = createServer((request, response) => {
  if (request.url.startsWith("/api/models/o/m/revision/v1")) return response.end(JSON.stringify({ sha: commit, siblings }));
  const data = files.get(request.url.split(`/o/m/resolve/${commit}/`)[1]);
  if (!data) return response.writeHead(404).end();
  const range = /bytes=(\d+)-(\d+)/.exec(request.headers.range ?? "");
  if (!range) return response.end(data);
  const [from, to] = [Number(range[1]), Math.min(Number(range[2]), data.length - 1)];
  response.writeHead(206, { "Content-Range": `bytes ${from}-${to}/${data.length}` }).end(data.subarray(from, to + 1));
});
await new Promise(done => server.listen(0, "127.0.0.1", done));
process.env.HF_ENDPOINT = `http://127.0.0.1:${server.address().port}`;
process.env.HF_HUB_CACHE = mkdtempSync(join(tmpdir(), "nuvec-hub-"));
delete process.env.HF_HUB_OFFLINE;
const options = { revision: "v1", device: "cpu" }, total = siblings.reduce((sum, file) => sum + file.size, 0);
await assert.rejects(load("o/m", { ...options, onProgress: 3 }), /onProgress must be a function/);
await assert.rejects(load("o/m", { ...options, onProgress() { throw new RangeError("mine"); } }), /mine/);
process.env.HF_HUB_CACHE = mkdtempSync(join(tmpdir(), "nuvec-hub-"));
const seen = [];
const fetched = await load("o/m", { ...options, onProgress: progress => seen.push(progress) });
assert.deepEqual(seen.at(-1), { loaded: total, total });
assert.equal((await fetched.generate("a", { maxTokens: 1 })).tokens[0], 27);
const calls = seen.length;
await load("o/m", { ...options, onProgress: progress => seen.push(progress) });
assert.equal(seen.length, calls); // Cached.
await assert.rejects(load("o/none", options), /o\/none/);
// Bytes that do not match the listed digest never become a model.
process.env.HF_HUB_CACHE = mkdtempSync(join(tmpdir(), "nuvec-hub-"));
const changed = Buffer.from(files.get("config.json"));
changed[changed.length - 2] ^= 1;
files.set("config.json", changed);
await assert.rejects(load("o/m", options), /config\.json/);
server.close();
console.log(`Language models run on ${gpu ? "the CPU and the GPU" : "the CPU"}`);
