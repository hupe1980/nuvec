/** A function the model wants called. */
export interface ToolCall {
  /** The model's own ID, if it writes one. */
  id?: string;
  name: string;
  /** JSON text. */
  arguments: string;
  /** The arguments are a complete JSON object. Not checked against the tool's schema. */
  valid: boolean;
}

/** A piece of a generation. Counts and speeds are those reached so far. */
export interface Chunk {
  /** May span several tokens, and is empty in a last chunk without text. */
  text: string;
  /** Of answers to messages: a piece of the model's reasoning, which is not part of the text. */
  reasoning?: string;
  /** Of answers to messages: a whole tool call. */
  toolCall?: ToolCall;
  /** Only in the last chunk: the answer, to append to the messages. */
  message?: Message;
  /** IDs generated since the chunk before. */
  tokens: number[];
  promptTokens: number;
  /** Prompt tokens that had been read before, by the session or in the batch. */
  cachedTokens: number;
  /** Prompt tokens read per second, up to the first token. */
  promptTps: number;
  /** Tokens per second after the first. */
  generationTps: number;
  /** Only in the last chunk. */
  finishReason?: "length" | "eos" | "stop";
}

export interface Message {
  role: string;
  content: unknown;
  [field: string]: unknown;
}

/** As mlx-lm's, where a default is not given here. */
export interface GenerateOptions {
  /** Default 2048. */
  maxTokens?: number;
  minTokens?: number;
  /** Default 0: the most likely token. */
  temperature?: number;
  topP?: number;
  minP?: number;
  minTokensToKeep?: number;
  topK?: number;
  xtcProbability?: number;
  xtcThreshold?: number;
  /** Default: the line break and the end-of-sequence tokens. */
  xtcSpecialTokens?: number[];
  /** Added to the scores of these token IDs. */
  logitBias?: Record<number, number>;
  repetitionPenalty?: number;
  repetitionContextSize?: number;
  presencePenalty?: number;
  presenceContextSize?: number;
  frequencyPenalty?: number;
  frequencyContextSize?: number;
  /** The same seed gives the same tokens. Default: random. */
  seed?: number;
  /** Text that ends the generation and is not part of it. */
  stop?: string | string[];
  /** Functions the model may call, as JSON schemas: `{ type: "function", function: { name, parameters } }`. */
  tools?: object[];
  /**
   * "auto", the default, lets the model decide; "required" makes it call; the name of a tool
   * makes it call that one; "none" withholds the tools. Forced calls fit the tools' schemas.
   */
  toolChoice?: "auto" | "required" | "none" | (string & {});
  /** Holds calls to the tools' schemas also when the model decides whether to call. Default: false. */
  strict?: boolean;
  /** A JSON schema that the text fits, once generation ends by itself. Reasoning stays free. */
  schema?: object | boolean;
  /** A regular expression, in Rust's syntax, that matches the whole text. */
  regex?: string | RegExp;
  /** A Lark grammar in llguidance's dialect. */
  grammar?: string;
  /** Variables of the chat template, such as `{ enable_thinking: false }`. */
  template?: Record<string, unknown>;
  /** Only what this session of the same model has not read of the prompt runs. */
  session?: Session;
  /** Ends the generation at the next token. */
  signal?: AbortSignal;
}

/** Text is completed as it is, messages go through the chat template, IDs are taken as they are. */
export type Prompt = string | Message[] | number[];

/** A whole answer. */
export interface Answer extends Omit<Chunk, "toolCall"> {
  reasoning: string;
  toolCalls: ToolCall[];
  message: Message;
  finishReason: "length" | "eos" | "stop";
}

/**
 * Keeps what a model has read, so that the next prompt runs only from where it differs. Pass
 * it to every request of a conversation, with the whole conversation as the prompt. It
 * answers one request at a time.
 */
export interface Session {
  /** How many tokens it holds. */
  readonly tokens: number;
  /** Write it to a file for {@link LanguageModel.session}. */
  save(file: string | URL): Promise<void>;
}

/** What a model and a {@link Batch} answer. */
export interface Answers {
  /** Yields the answer as it is generated. Leaving the loop ends the generation. */
  stream(prompt: Prompt, options?: GenerateOptions): AsyncGenerator<Chunk, void, void>;
  /** `onText` receives each piece of text. */
  generate(prompt: Prompt, options?: GenerateOptions & { onText?: (text: string) => void }): Promise<Answer>;
}

export interface BatchOptions {
  /** Requests that run at once. Default 32. */
  maxBatch?: number;
  /** Requests that wait. One more rejects with `code` "QueueFull". Default 1024. */
  maxWaiting?: number;
  /**
   * How many finished requests keep what they have read for others that start alike. Default 16.
   * 0 keeps requests from learning, by how fast they are, what others have sent.
   */
  sharedPrefixes?: number;
  /** Bytes that the state of all requests may take. Default: 90% of what is free. */
  memory?: number;
}

/** Answers many requests together. */
export interface Batch extends Answers {
  stats(): {
    waiting: number;
    /** Requests whose prompts are being read. */
    reading: number;
    running: number;
    /** Finished requests whose state is kept for others. */
    kept: number;
    /** Bytes of all state. */
    nbytes: number;
    memoryLimit: number;
    /** Since the batch was made, as all below. */
    preemptions: number;
    promptTokens: number;
    cachedTokens: number;
    generatedTokens: number;
  };
  /** Take no more requests. Running answers go on. */
  close(): Promise<void>;
}

/** A model in Node.js, on the GPU or the CPU. */
export interface LanguageModel extends Answers {
  /** Answers requests that come at the same time together, with this model's methods. */
  batch(options?: BatchOptions): Batch;
  /** An empty session, or the one that {@link Session.save} wrote. */
  session(file?: string | URL): Promise<Session>;
  /**
   * One vector of length 1 per text, from an embedding checkpoint. The dot product of two is
   * their cosine similarity.
   */
  embed(texts: string[], options?: {
    /** The checkpoint's name for the instruction in front of every text, often "query" for questions. */
    prompt?: string;
    /** Keep the first features only, of a model trained for it. */
    dimensions?: number;
  }): Promise<Float32Array[]>;
  /**
   * How strongly the model expects each answer next after each prompt, without generating:
   * logits, one array per prompt in the order of `answers`. An answer is one token, such as
   * "yes" or "A".
   */
  score(prompts: Prompt[], answers: string[], options?: {
    /** Variables of the messages' chat template. */
    template?: Record<string, unknown>;
  }): Promise<Float32Array[]>;
  encode(text: string): number[];
  decode(tokens: number[]): string;
  /** Release the weights. Running generations finish first, and batches have to be closed. */
  dispose(): void;
}

/**
 * Node.js: load a checkpoint from a directory or by its Hugging Face Hub id, "owner/name".
 * Browsers use {@link loadDecoder}.
 */
export function load(source: string | URL, options?: {
  /** Branch, tag or commit on the Hub. Default "main". */
  revision?: string;
  /** Default: the GPU if there is one, otherwise the CPU. */
  device?: "cpu" | "gpu";
  /**
   * Compute in float32 instead of the checkpoint's bfloat16: slower, but scores and
   * embeddings then hardly depend on what runs together. Default: false.
   */
  float32?: boolean;
  /** The directory of a LoRA or DoRA adapter that `nuvec lora` or `mlx_lm.lora` wrote. */
  adapterPath?: string | URL;
  /** Bytes downloaded so far, of all files. Not called for a directory or a cached model. */
  onProgress?: (progress: { loaded: number; total: number }) => void;
}): Promise<LanguageModel>;

/** A model in a browser WebGPU worker. */
export interface Decoder {
  /** GPU buffer bytes excluding the request-local KV cache. */
  readonly residentBytes: number;
  /**
   * Start a greedy completion with a fresh history. Reuse the model after
   * cancellation rejects with "cancelled". Reload after a timeout.
   * Token overflow reports "context", promptTokens, maxPromptTokens and maxTokens.
   * "memory" means the GPU cannot hold the request's cache. The model stays usable.
   */
  generate(prompt: string, options?: {
    maxTokens?: number;
    /** Stop between prompt chunks or generated tokens. Submitted GPU work can finish. */
    signal?: AbortSignal;
    /** Receives complete text synchronously. Throwing cancels and disposes the model. */
    onText?: (chunk: string) => void;
  }): Promise<{
    text: string;
    /** Generated IDs, excluding the end-of-sequence token. */
    tokens: number[];
    /** Number of IDs encoded from the prompt. */
    promptTokens: number;
    /** "length" means generation used the entire output budget. */
    finishReason: "length" | "eos";
  }>;
  dispose(): void;
}

/** Digests are lowercase hex supplied by the application, independent of the selected files. */
export interface Checkpoint {
  eos: number;
  /** SHA-256 of the eight-byte length prefix and safetensors JSON header. */
  headerSHA256: string;
  tokenizerSHA256: string;
  /** SHA-256 of concatenated binary SHA-256 digests of consecutive 16 MiB weight chunks. */
  chunksSHA256: string;
}

/**
 * Browsers: load a tied-embedding four-bit decoder in a WebGPU worker.
 * Files given by URL are downloaded once and kept in the origin's private file system.
 * Every load verifies them. Damaged files are deleted, so the next load downloads them again.
 * Aborting discards the worker and any unfinished download.
 */
export function loadDecoder(files: {
  checkpoint: Checkpoint;
  weights: Blob | URL | string;
  tokenizer: Blob | URL | string;
  signal?: AbortSignal;
  /** Bytes of the weights downloaded so far. Not called for stored weights. */
  onProgress?: (progress: { loaded: number; total?: number }) => void;
}): Promise<Decoder>;

/** Models kept by loadDecoder for this origin. */
export function listModels(): Promise<{ chunksSHA256: string; bytes: number }[]>;

/** Delete a kept model. Unknown digests are ignored. */
export function deleteModel(chunksSHA256: string): Promise<void>;
