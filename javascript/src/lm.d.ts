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
 * Load a tied-embedding four-bit decoder in a WebGPU worker.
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
