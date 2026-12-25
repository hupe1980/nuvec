// Run against the installed Node package: node speech.mjs FIXTURES, with the tiny random
// Parakeet and Whisper checkpoints of crates/nuvec-lm/tests/fixtures/speech.
import assert from "node:assert/strict";
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { doctor } from "nuvec";
import { load } from "nuvec/speech";

const fixtures = process.argv[2];
const rate = 16_000;
const clip = Float32Array.from({ length: 4 * rate }, (_, i) => 0.3 * Math.sin((i * i) / 9e5));
// The same clip as a 16-bit WAV file.
const wav = Buffer.alloc(44 + 2 * clip.length);
wav.write("RIFF"), wav.writeUInt32LE(wav.length - 8, 4), wav.write("WAVEfmt ", 8);
wav.writeUInt32LE(16, 16), wav.writeUInt16LE(1, 20), wav.writeUInt16LE(1, 22);
wav.writeUInt32LE(rate, 24), wav.writeUInt32LE(2 * rate, 28), wav.writeUInt16LE(2, 32);
wav.writeUInt16LE(16, 34), wav.write("data", 36), wav.writeUInt32LE(2 * clip.length, 40);
const pcm = clip.map((v, i) => {
  const value = Math.round(v * 32768);
  wav.writeInt16LE(value, 44 + 2 * i);
  return value / 32768;
});
writeFileSync("clip.wav", wav);

const gpu = (await doctor()).devices[1].status === "ready";
for (const device of gpu ? ["cpu", "gpu"] : ["cpu"]) {
  for (const name of ["parakeet", "whisper"]) {
    const dir = join(fixtures, name);
    const model = await load(name === "whisper" ? pathToFileURL(dir) : dir, { device });
    const heard = await model.transcribe(pcm);
    assert(heard.tokens.length > 0, `${name} wrote nothing`);
    const spans = [heard.segments, heard.words, heard.tokens].flat();
    for (const { text, start, end } of spans) {
      assert.equal(typeof text, "string");
      assert(start >= 0 && start <= end && end <= 30, `${name}: ${start}–${end}`);
    }
    assert.equal(typeof heard.language, name === "whisper" ? "string" : "undefined");
    // A path, a URL, reused memory and concurrent calls read the same clip.
    const own = pcm.slice();
    const calls = [model.transcribe("clip.wav"), model.transcribe(pathToFileURL("clip.wav")), model.transcribe(own)];
    own.fill(0);
    for (const other of await Promise.all(calls)) assert.deepEqual(other, heard);
    assert.equal(typeof (await model.transcribe(pcm, { sampleRate: 8_000 })).text, "string");
    for (const sampleRate of [0, -1, 1.5, 2 ** 32 + 16_000, NaN]) {
      await assert.rejects(model.transcribe(pcm, { sampleRate }), RangeError);
    }
    await assert.rejects(model.transcribe("missing.wav"), /missing\.wav/);
    await assert.rejects(model.transcribe([0, 1]), TypeError);
    // A disposed model finishes what it started.
    const last = model.transcribe(pcm);
    model.dispose();
    assert.deepEqual(await last, heard);
    await assert.rejects(model.transcribe(pcm), /disposed/);
  }
}
const whisper = await load(join(fixtures, "whisper"), { language: "de", device: "cpu" });
assert.equal((await whisper.transcribe(pcm)).language, "de");
await assert.rejects(load(join(fixtures, "whisper"), { language: "xx" }), /xx/);
await assert.rejects(load(join(fixtures, "parakeet"), { language: "de" }), /language/);
await assert.rejects(load(join(fixtures, "parakeet"), { device: "tpu" }), /cpu or gpu/);
await assert.rejects(load(42), TypeError);
console.log(`Speech runs on ${gpu ? "the CPU and the GPU" : "the CPU"}`);
