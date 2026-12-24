// Attention flips the sign of the input embedding. For "b" the residual
// is now +1. The MLP gives 1 + 3 * SiLU(1) * (-1) < 0, selecting "b".
// Swapping gate and up gives 1 + 3 * SiLU(-1) > 0, selecting "a".
import { loadDecoder } from "./package/lm.js";

const digest = bytes => crypto.subtle.digest("SHA-256", bytes);
const hex = bytes => Array.from(new Uint8Array(bytes), x => x.toString(16).padStart(2, "0")).join("");

async function fixture(tokenizer, malformed = false) {
  const header = {}, parts = [];
  let length = 0;
  function tensor(name, shape, values) {
    const start = length;
    parts.push(values);
    length += values.byteLength;
    const dtype = values instanceof Uint32Array ? "U32" : "BF16";
    header[name] = { dtype, shape, data_offsets: [start, length] };
  }
  function norm(name, n) {
    tensor(name + ".weight", [n], new Uint16Array(n).fill(0x3f80));
  }
  function matrix(name, k, n, offset = 0) {
    tensor(name + ".weight", [n,k/8], new Uint32Array(n*k/8));
    tensor(name + ".scales", [n,k/64], new Uint16Array(n*k/64));
    const biases = new Uint16Array(n*k/64).fill(offset);
    tensor(name + ".biases", [n,k/64], biases);
    return biases;
  }
  const layer = "model.layers.0.", attention = layer + "self_attn.";
  norm(layer + "input_layernorm", 256);
  norm(layer + "post_attention_layernorm", 256);
  norm(attention + "q_norm", malformed ? 64 : 128);
  norm(attention + "k_norm", 128);
  matrix(attention + "q_proj", 256, 512);
  matrix(attention + "k_proj", 256, 256);
  matrix(attention + "v_proj", 256, 256, 0x3b80); // 1/256
  matrix(attention + "o_proj", 512, 256, 0xbb80);
  matrix(layer + "mlp.gate_proj", 256, 768, 0x3b80); // +1/256
  matrix(layer + "mlp.up_proj", 256, 768, 0xbb80); // -1/256
  matrix(layer + "mlp.down_proj", 768, 256, 0x3b80);
  norm("model.norm", 256);
  const table = matrix("model.embed_tokens", 256, 128);
  table.fill(0x3f80, 64*4, 65*4);
  table.fill(0xbf80, 65*4, 66*4);
  const json = JSON.stringify(header);
  const padded = json.padEnd(Math.ceil(json.length/8)*8);
  const prefix = new Blob([BigUint64Array.of(BigInt(padded.length)), padded]);
  const weights = new Blob([prefix, ...parts]);
  const checkpoint = {
    eos: 0,
    headerSHA256: hex(await digest(await prefix.arrayBuffer())),
    chunksSHA256: hex(await digest(await digest(await weights.arrayBuffer()))),
    tokenizerSHA256: hex(await digest(await tokenizer.arrayBuffer())),
  };
  return { checkpoint, weights, tokenizer };
}

export async function trial() {
  const tokenizer = new Blob([JSON.stringify({
    pre_tokenizer: { type: "ByteLevel" },
    model: { type: "BPE", vocab: { a: 64, b: 65 }, merges: [] },
  })]);
  await loadDecoder(await fixture(tokenizer, true)).then(
    () => { throw Error("accepted wrong norm width"); },
    error => { if (error.code !== "checkpoint") throw error; },
  );
  const files = await fixture(tokenizer);
  const model = await loadDecoder(files);
  try {
    let result;
    for (const [letter, length] of [["a", 1], ["b", 1], ["b", 32], ["b", 33],
      ["b", 65], ["a", 66], ["b", 4096], ["a", 1]]) {
      result = await model.generate(letter.repeat(length), { maxTokens: 1 });
      const { tokens, text } = result;
      if (tokens.length !== 1 || tokens[0] !== 65 || text !== "b")
        throw Error(JSON.stringify({ letter, length, tokens, text }));
    }
    return result;
  } finally { model.dispose(); }
}
