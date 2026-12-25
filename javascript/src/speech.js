import { binding, loading, path, unavailable } from "./addon.js";

class Transcriber {
  #model;
  constructor(model) {
    this.#model = model;
  }
  async transcribe(recording, { sampleRate = 16_000 } = {}) {
    if (!(recording instanceof Float32Array)) {
      return this.#model.transcribe(path(recording, "A recording that is no Float32Array"), undefined, 0);
    }
    // The add-on would wrap other numbers to 32 bits.
    if (!Number.isInteger(sampleRate) || sampleRate < 1 || sampleRate > 768_000) {
      throw new RangeError("sampleRate must be an integer from 1 to 768000");
    }
    return this.#model.transcribe(undefined, recording, sampleRate);
  }
  dispose() {
    this.#model.dispose();
  }
}

export async function load(source, { revision, language, device, onProgress } = {}) {
  const from = path(source, "source"), { loadTranscriber } = binding(unavailable);
  return new Transcriber(await loading(
    report => loadTranscriber(from, revision, language, device, report), onProgress,
  ));
}
