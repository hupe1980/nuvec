import { binding, loading, path, unavailable } from "./addon.js";

const counts = ["maxTokens", "minTokens", "minTokensToKeep", "topK", "repetitionContextSize",
  "presenceContextSize", "frequencyContextSize", "seed"];
const reals = ["temperature", "topP", "minP", "xtcProbability", "xtcThreshold",
  "repetitionPenalty", "presencePenalty", "frequencyPenalty"];
const known = new Set([...counts, ...reals, "xtcSpecialTokens", "logitBias", "stop", "template", "signal", "onText"]);

function parse(prompt, { template, stop, logitBias, signal, onText, ...options }) {
  for (const name of Object.keys(options)) {
    if (!known.has(name)) throw new TypeError(`Unknown option ${name}`);
    if (options[name] === undefined) delete options[name];
    else if (name !== "xtcSpecialTokens" && typeof options[name] !== "number") {
      throw new TypeError(`${name} must be a number`);
    }
  }
  // Steps run on several threads, whose own random sequences would repeat each other.
  options.seed ??= Number(crypto.getRandomValues(new BigUint64Array(1))[0] >> 11n);
  if (stop !== undefined) options.stop = typeof stop === "string" ? [stop] : [...stop];
  if (logitBias) options.logitBias = Object.entries(logitBias).map(([id, bias]) => [Number(id), bias]);
  let input;
  if (typeof prompt === "string") input = { text: prompt };
  else if (!Array.isArray(prompt)) throw new TypeError("The prompt must be text, messages or token ids");
  else if (typeof prompt[0] === "number") input = { tokens: prompt };
  else input = { messages: JSON.stringify(prompt), template: template && JSON.stringify(template) };
  if (template && !input.messages) throw new TypeError("template needs messages as the prompt");
  return [input, options];
}

class LanguageModel {
  #model;
  constructor(model) {
    this.#model = model;
  }
  async *stream(prompt, options = {}) {
    const { signal } = options;
    const request = parse(prompt, options);
    signal?.throwIfAborted();
    const stream = await this.#model.start(...request);
    try {
      for (;;) {
        signal?.throwIfAborted();
        const chunk = await stream.next();
        signal?.throwIfAborted();
        yield chunk;
        if (chunk.finishReason) return;
      }
    } finally {
      await stream.close();
    }
  }
  async generate(prompt, options = {}) {
    let text = "", last;
    const tokens = [];
    for await (last of this.stream(prompt, options)) {
      text += last.text;
      tokens.push(...last.tokens);
      if (last.text) options.onText?.(last.text);
    }
    return { ...last, text, tokens };
  }
  encode(text) {
    return this.#model.encode(text);
  }
  decode(tokens) {
    return this.#model.decode(tokens);
  }
  dispose() {
    this.#model.dispose();
  }
}

export async function load(source, { revision, device, onProgress } = {}) {
  const from = path(source, "source"), { loadModel } = binding(unavailable);
  return new LanguageModel(await loading(report => loadModel(from, revision, device, report), onProgress));
}
