import { binding, loading, path, unavailable } from "./addon.js";

const counts = ["maxTokens", "minTokens", "minTokensToKeep", "topK", "repetitionContextSize",
  "presenceContextSize", "frequencyContextSize", "seed"];
const reals = ["temperature", "topP", "minP", "xtcProbability", "xtcThreshold",
  "repetitionPenalty", "presencePenalty", "frequencyPenalty"];
const known = new Set([...counts, ...reals, "xtcSpecialTokens", "logitBias", "stop", "tools", "toolChoice", "strict",
  "schema", "regex", "grammar", "template", "session", "signal", "onText"]);

function inputOf(prompt, template) {
  if (typeof prompt === "string") return { text: prompt };
  if (!Array.isArray(prompt)) throw new TypeError("The prompt must be text, messages or token ids");
  if (prompt.length === 0 || typeof prompt[0] === "number") return { tokens: prompt };
  return { messages: JSON.stringify(prompt), template: JSON.stringify(template) };
}

function parse(prompt, {
  tools, toolChoice = "auto", strict = false, schema, regex, grammar, template, session, stop, logitBias, signal, onText, ...options
}) {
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
  if (toolChoice === "none") [tools, toolChoice, strict] = [undefined, "auto", false];
  const calls = strict || toolChoice !== "auto" ? toolChoice : undefined;
  if ([schema, regex, grammar, calls].filter(v => v !== undefined).length > 1) {
    throw new TypeError("Only one of schema, regex, grammar and strict or forced tool calls can apply");
  }
  if (schema !== undefined) options.schema = JSON.stringify(schema);
  if (regex !== undefined) options.regex = typeof regex === "string" ? regex : regex.source;
  if (grammar !== undefined) options.grammar = grammar;
  const input = inputOf(prompt, { ...template, tools });
  if ((tools || template) && !input.messages) {
    throw new TypeError(`${tools ? "tools" : "template"} needs messages as the prompt`);
  }
  if (calls) {
    if (!tools?.length) throw new TypeError(`${strict ? "strict" : "toolChoice"} needs tools`);
    input.toolChoice = calls;
  }
  if (session !== undefined && !(session instanceof Session)) throw new TypeError("session must come from model.session()");
  return [input, options, session && Session.native(session)];
}

class Session {
  #native;
  constructor(native) {
    this.#native = native;
  }
  static native(session) {
    return session.#native;
  }
  get tokens() {
    return this.#native.tokens;
  }
  save(file) {
    return this.#native.save(path(file, "file"));
  }
}

/** What a model and a batch have in common: `open` starts a request and gives its next chunks. */
class Answers {
  #open;
  constructor(open) {
    this.#open = open;
  }
  stream(prompt, options = {}) {
    if (options.onText) throw new TypeError("onText belongs to generate(); loop over stream() instead");
    return this.#stream(prompt, options);
  }
  async *#stream(prompt, options) {
    const { signal } = options;
    const request = parse(prompt, options);
    signal?.throwIfAborted();
    const { next, close } = await this.#open(request, signal);
    try {
      for (;;) {
        signal?.throwIfAborted();
        const chunk = await next();
        signal?.throwIfAborted();
        if (chunk.message) chunk.message = JSON.parse(chunk.message);
        yield chunk;
        if (chunk.finishReason) return;
      }
    } finally {
      await close();
    }
  }
  async generate(prompt, options = {}) {
    let text = "", reasoning = "", last;
    const tokens = [], toolCalls = [];
    for await (last of this.#stream(prompt, options)) {
      text += last.text;
      reasoning += last.reasoning ?? "";
      if (last.toolCall) toolCalls.push(last.toolCall);
      tokens.push(...last.tokens);
      if (last.text) options.onText?.(last.text);
    }
    return { ...last, text, reasoning, toolCalls, tokens };
  }
}

class LanguageModel extends Answers {
  #model;
  constructor(model) {
    super(async request => {
      const stream = await model.start(...request);
      return { next: () => stream.next(), close: () => stream.close() };
    });
    this.#model = model;
  }
  async session(file) {
    return new Session(await this.#model.session(file === undefined ? undefined : path(file, "file")));
  }
  batch(options = {}) {
    for (const [name, value] of Object.entries(options)) {
      if (!["maxBatch", "maxWaiting", "sharedPrefixes", "memory"].includes(name)) throw new TypeError(`Unknown option ${name}`);
      if (value !== undefined && typeof value !== "number") throw new TypeError(`${name} must be a number`);
    }
    return new Batch(this.#model.batch(options));
  }
  async embed(texts, { prompt, dimensions } = {}) {
    if (!Array.isArray(texts)) throw new TypeError("embed takes an array of texts");
    if (dimensions !== undefined && !(Number.isInteger(dimensions) && dimensions > 0)) {
      throw new TypeError("dimensions must be a positive integer");
    }
    return this.#model.embed(texts, prompt, dimensions);
  }
  async score(prompts, answers, { template = {} } = {}) {
    if (!Array.isArray(prompts) || !Array.isArray(answers)) {
      throw new TypeError("score takes an array of prompts and an array of answers");
    }
    return this.#model.score(prompts.map(prompt => inputOf(prompt, template)), answers);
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

class Batch extends Answers {
  #batch;
  constructor(batch) {
    super(async ([input, options, session], signal) => {
      let wake;
      const ready = () => wake?.();
      const stream = await batch.start(input, options, session, ready);
      signal?.addEventListener("abort", ready);
      return {
        async next() {
          for (;;) {
            const chunk = stream.poll();
            if (chunk) return chunk;
            await new Promise(resolve => { wake = resolve; });
            signal?.throwIfAborted();
          }
        },
        close() {
          signal?.removeEventListener("abort", ready);
          return stream.close();
        },
      };
    });
    this.#batch = batch;
  }
  stats() {
    return this.#batch.stats();
  }
  close() {
    return this.#batch.close();
  }
}

export async function load(source, { revision, device, float32, adapterPath, onProgress } = {}) {
  const from = path(source, "source"), { loadModel } = binding(unavailable);
  const adapter = adapterPath === undefined ? undefined : path(adapterPath, "adapterPath");
  return new LanguageModel(await loading(
    report => loadModel(from, revision, device, float32, adapter, report), onProgress));
}
