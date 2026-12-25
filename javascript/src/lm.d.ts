/** A piece of a generation. Counts and speeds are those reached so far. */
export interface Chunk {
  /** May span several tokens, and is empty in a last chunk without text. */
  text: string;
  /** IDs generated since the chunk before. */
  tokens: number[];
  promptTokens: number;
  /** Prompt tokens per second, up to the first token. */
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

/** Defaults and meaning are those of mlx-lm. */
export interface GenerateOptions {
  /** Default 256. */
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
  /** Variables of the chat template, such as `{ enable_thinking: false }` or `{ tools }`. */
  template?: Record<string, unknown>;
  /** Ends the generation at the next token. */
  signal?: AbortSignal;
}

/** Text is completed as it is, messages go through the chat template, IDs are taken as they are. */
export type Prompt = string | Message[] | number[];

/** A model in Node.js, on the GPU or the CPU. */
export interface LanguageModel {
  /** Yields text as it is generated. Leaving the loop ends the generation. */
  stream(prompt: Prompt, options?: GenerateOptions): AsyncGenerator<Chunk, void, void>;
  /** The whole answer: `text` and `tokens` of all chunks. `onText` receives each piece of text. */
  generate(prompt: Prompt, options?: GenerateOptions & { onText?: (text: string) => void }):
    Promise<Chunk & { finishReason: "length" | "eos" | "stop" }>;
  encode(text: string): number[];
  decode(tokens: number[]): string;
  /** Release the weights. Running generations finish first. */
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
