import { withDevice, nn, array, rope, swiglu, doctor } from "nuvec";

const report = await doctor();
const gpu: "ready" | "not_built" | "no_device" | "unsupported" | "driver_error" = report.devices[1].status;
void gpu;

const format = { bits: 4, groupSize: 64 } as const;
const bytes = nn.QuantizedLinear.loadMany(new Uint8Array(), format);
const response = nn.QuantizedLinear.loadMany(new Response(), format);
const layer: nn.QuantizedLinear | undefined = bytes.get("encoder.up");
const streamed: typeof bytes = await response;
// @ts-expect-error A lookup may miss.
const missing: nn.QuantizedLinear = streamed.get("unknown");
// @ts-expect-error The public map is read-only.
bytes.clear();
// @ts-expect-error Only affine four-bit checkpoints are supported.
nn.QuantizedLinear.loadMany(new Uint8Array(), { bits: 8, groupSize: 64 });

import { deleteModel, listModels, loadDecoder } from "nuvec/lm";
declare const checkpoint: import("nuvec/lm").Checkpoint;
const controller = new AbortController();
const model = await loadDecoder({ checkpoint, weights: new Blob(), tokenizer: new Blob(), signal: controller.signal });
const kept = await loadDecoder({ checkpoint, weights: "model.safetensors", tokenizer: new URL("https://example.com/tokenizer.json"),
  onProgress: ({ loaded, total = 0 }) => loaded / total });
kept.dispose();
for (const { chunksSHA256, bytes } of await listModels()) if (bytes > 0) await deleteModel(chunksSHA256);
const reply = await model.generate("Hello", { maxTokens: 1, signal: controller.signal, onText: chunk => chunk.toUpperCase() });
const completion: string = reply.text;
const reason: "length" | "eos" = reply.finishReason;
const promptTokens: number = reply.promptTokens;
// @ts-expect-error Raw completions require a string.
await model.generate([12]);
model.dispose();

const x = array([[1, 2]]);
swiglu(x, x).eval({ device: "gpu" });
// @ts-expect-error Both arguments must be tensors.
swiglu(x, [1, 2]);

rope(array([[[1, 2]]]), { offset: 3, traditional: true, base: 256 }).evalSync();
// @ts-expect-error Offsets count tokens.
rope(x, { offset: "3" });

withDevice("gpu", async (device) => {
  const cache = new nn.AttentionCache(32, device);
  const x = array(new Float32Array(64), [1, 1, 1, 64]);
  (await cache.attend(x, x, x)).toList();
  const input = array([[[1]]]);
  const z = new nn.RMSNorm().forward(input);
  const project = () => z.matmul(array(new Float32Array(64), [1, 64]))
    .reshape([1, 1, 1, 64]).transpose([0, 2, 1, 3]);
  const output = new nn.Linear(array(new Float32Array(64), [1, 64]));
  await cache.attend(project(), project(), project(), { output });
  await cache.attend(project(), project(), project(), { output, residual: input });
  const layer = new nn.Linear(array([[1]]));
  const feedForward = { norm: new nn.RMSNorm(), gate: layer, up: layer, down: layer };
  await cache.attend(project(), project(), project(), { output, residual: input, feedForward });
  // @ts-expect-error A cached block requires RMSNorm.
  await cache.attend(project(), project(), project(), { output, residual: input, feedForward: { ...feedForward, norm: new nn.LayerNorm() } });
  // @ts-expect-error A complete block requires the original residual.
  await cache.attend(project(), project(), project(), { output, feedForward });
  // @ts-expect-error A residual requires a projected output.
  await cache.attend(project(), project(), project(), { residual: input });
  // @ts-expect-error The output must be a Linear layer.
  await cache.attend(project(), project(), project(), { output: x });
  cache.truncate(cache.length - 1);
  cache.clear();
});

import { load } from "nuvec/speech";
import { load as loadModel } from "nuvec/lm";
const speech = await load("mlx-community/whisper-large-v3-turbo", { language: "de", device: "gpu" });
const heard = await speech.transcribe(new Float32Array(16_000), { sampleRate: 48_000 });
const spoken: string | undefined = heard.language;
const begin: number = heard.words[0].start + heard.tokens[0].id;
(await speech.transcribe(new URL("file:///clip.wav"))).segments.map(s => s.text);
// @ts-expect-error A WAV file has its own sample rate.
await speech.transcribe("clip.wav", { sampleRate: 48_000 });
// @ts-expect-error Devices are cpu or gpu.
await load("model", { device: "metal" });
void [spoken, begin];
speech.dispose();

const lm = await loadModel("mlx-community/Qwen3-0.6B-4bit", { revision: "main", device: "gpu" });
for await (const { text, tokens, finishReason } of lm.stream([{ role: "user", content: "Hi" }], { topP: 0.9, stop: "." })) {
  const seen: [string, number[], "length" | "eos" | "stop" | undefined] = [text, tokens, finishReason];
  void seen;
}
const ended: "length" | "eos" | "stop" = (await lm.generate(lm.encode("Hi"), { onText: t => t.trim() })).finishReason;
void ended;
// @ts-expect-error Options are in camel case.
await lm.generate("Hi", { max_tokens: 3 });
