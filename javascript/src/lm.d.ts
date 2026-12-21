export interface Decoder {
  /** GPU buffer bytes excluding the request-local KV cache. */
  readonly residentBytes: number;
  /** Raw greedy completion. After abort, await rejection with code "cancelled" before reusing the model. Timeout requires reload. */
  generate(prompt: string, options?: {
    maxTokens?: number;
    /** Stop between prompt chunks or generated tokens. Submitted GPU work can finish. */
    signal?: AbortSignal;
    /** Receives complete text synchronously. Throwing cancels and disposes the model. */
    onText?: (chunk: string) => void;
  }): Promise<{
    text: string;
    tokens: number[];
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

/** Load a tied-embedding four-bit decoder in a WebGPU worker. Aborting a load discards the worker. */
export function loadDecoder(files: {
  checkpoint: Checkpoint;
  weights: Blob;
  tokenizer: Blob;
  signal?: AbortSignal;
}): Promise<Decoder>;
