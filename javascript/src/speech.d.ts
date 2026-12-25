/** A stretch of text with its start and end in seconds. */
export interface Span {
  text: string;
  start: number;
  end: number;
}

export interface Transcript {
  text: string;
  /** Sentences from Parakeet, the text between two time marks from Whisper. */
  segments: Span[];
  words: Span[];
  /** A leading space in `text` starts a word. */
  tokens: (Span & { id: number })[];
  /** A code such as "en", from models that tell the language. */
  language?: string;
}

export interface Transcriber {
  /**
   * Transcribe a WAV file, given by path or file URL, or mono samples in −1..1 at `sampleRate`
   * (default 16000) of any length. Runs off the main thread.
   */
  transcribe(recording: string | URL): Promise<Transcript>;
  transcribe(recording: Float32Array, options?: { sampleRate?: number }): Promise<Transcript>;
  /** Release the weights. Running transcriptions finish first. */
  dispose(): void;
}

/**
 * Load a Parakeet-TDT or Whisper checkpoint from a directory or the Hugging Face Hub, such as
 * "mlx-community/parakeet-tdt-0.6b-v3" or "mlx-community/whisper-large-v3-turbo".
 */
export function load(source: string | URL, options?: {
  /** Branch, tag or commit on the Hub. Default "main". */
  revision?: string;
  /** Whisper's language, a code such as "de". Default: detected. */
  language?: string;
  /** Default: the GPU if there is one, otherwise the CPU. */
  device?: "cpu" | "gpu";
  /** Bytes downloaded so far, of all files. Not called for a directory or a cached model. */
  onProgress?: (progress: { loaded: number; total: number }) => void;
}): Promise<Transcriber>;
