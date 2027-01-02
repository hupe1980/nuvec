+++
title = "Speech recognition: Parakeet, Whisper and log-mel features"
description = "Transcribe speech with NVIDIA's Parakeet-TDT or OpenAI's Whisper in Rust, Python or Node.js, with word times, on Metal, CUDA or the CPU."
weight = 105
[extra]
group = "Libraries"
+++

`nuvec::speech` transcribes speech with NVIDIA's Parakeet-TDT or OpenAI's Whisper and computes the log-mel features speech models read.

## How do I transcribe a recording?

```rust
use nuvec::speech::{self, parakeet::Parakeet};

let model = Parakeet::from_hub("mlx-community/parakeet-tdt-0.6b-v3")?;
let transcript = model.transcribe(&speech::read_wav("meeting.wav")?)?;
println!("{}", transcript.text);
for word in &transcript.words {
    println!("{:7.2} s  {}", word.start, word.text);
}
```

```python
import nuvec as nv

model = nv.speech.Parakeet("mlx-community/parakeet-tdt-0.6b-v3")
transcript = model.transcribe(nv.speech.read_wav("meeting.wav"))
print(transcript.text, transcript.words[0].start)
```

```js
import { load } from "nuvec/speech"; // Node.js

const model = await load("mlx-community/parakeet-tdt-0.6b-v3");
const { text, words } = await model.transcribe("meeting.wav");
console.log(text, words[0].start);
```

From a shell, with `--json` for the segments, the words and their times:

```sh
nuvec transcribe meeting.wav
nuvec transcribe meeting.wav mlx-community/whisper-large-v3-turbo --language de
```

| Model | Reads | Choose it for |
|---|---|---|
| [Parakeet-TDT-0.6B-v3](#how-accurate-and-how-fast-is-parakeet) | 25 European languages | Speed: three to seven times Whisper's |
| [Whisper large-v3-turbo](#how-do-i-transcribe-with-whisper) | 100 languages, detected or set | Languages Parakeet does not read |

Both run on Metal, CUDA and the CPU: on the default device, or on the one `with_stream` sets.

`speech::Transcriber::open(dir)` loads either kind of checkpoint and `Transcriber::from_hub(repo)` downloads it first; in Python, `nv.speech.load(source)` returns the `Parakeet` or the `Whisper`. In Node.js `load(source, { language, device })` is the one entry point and `transcribe` takes a WAV file or [samples of any rate](@/docs/javascript.md#how-do-i-transcribe-speech-in-node-js).

- **Checkpoints:** MLX conversions of Parakeet-TDT (`config.json` and `model.safetensors`), from a directory or the Hugging Face Hub. Parakeet-TDT-0.6B-v3 reads 25 European languages and writes punctuation and capitals.
- **Result:** the text, its sentences (`segments`), its words and its tokens, each with start and end in seconds. A closing mark such as `.` ends with its word.
- **Length:** any. A recording over 120 s is read in windows that overlap by 15 s and are joined at a word. The decoder runs up to 32 windows side by side. A stretch of 2 s or more that is as loud as speech but has no word is read again on its own.
- **Sound:** `speech::read_wav` reads integer PCM of 16, 24 or 32 bits and 32-bit float, averages the channels and resamples to 16 kHz. `speech::resample` does the same for samples decoded elsewhere, at rates from 1 to 768 kHz.
- **Precision:** the encoder runs in bfloat16 on a GPU and in float32 on the CPU (`Parakeet::open(dir, dtype)` sets it), the greedy decoder in float32.

### How accurate and how fast is Parakeet?

LibriSpeech test-clean, one recording at a time, against parakeet-mlx 0.8.2 on MLX 0.33.0 with the same checkpoint in bfloat16. Speed counts seconds of sound per second. Words are compared in lower case without punctuation.

| Recordings | nuvec: word errors | Speed | parakeet-mlx: word errors | Speed |
|---|---:|---:|---:|---:|
| All 2,620 short ones, M4 Pro | 2.17 % | 117 | 2.14 % | 45 |
| 24 of 1 to 8 minutes, M4 Pro | 2.03 % | 211 | 2.01 % | 78 |
| 600 short ones, A40 | 2.02 % | 183 | 2.01 % | 96 |
| 24 of 1 to 8 minutes, A40 | 2.02 % | 387 | 2.01 % | 106 |

The long recordings are chapters joined from the short ones. The Mac ran other programs at the same time, and the two libraries took turns.

```sh
cargo run --release --example transcribe -- recording.wav
```

## How do I transcribe with Whisper?

```rust
use nuvec::speech::{self, whisper::Whisper};

let model = Whisper::from_hub("mlx-community/whisper-large-v3-turbo")?;
let transcript = model.transcribe(&speech::read_wav("meeting.wav")?)?;
println!("{:?}: {}", transcript.language, transcript.text);
```

```python
model = nv.speech.Whisper("mlx-community/whisper-large-v3-turbo")   # language="de" sets it
transcript = model.transcribe(nv.speech.read_wav("meeting.wav"))
print(transcript.language, transcript.segments[0], transcript.words[0])
```

- **Checkpoints:** MLX conversions of OpenAI's multilingual Whisper models with `config.json` and `weights.safetensors`, in float16 or float32. English-only models and `weights.npz` are not read. The vocabulary is built in.
- **Language:** detected from the first 30 s, or set: `model.language("de")?` in Rust, `language="de"` in Python, `{ language: "de" }` in Node.js, `--language de` in the shell.
- **Result:** the text, its segments, and words and tokens with times from the alignment heads' attention, as OpenAI's `word_timestamps`. A segment starts and ends with its words; each window is read on from the last word of the one before.
- **Decoding:** greedy by OpenAI's rules, in windows of 30 s that continue at the last time mark. Each window is read on its own: earlier text is not fed back, which keeps long recordings free of repeating loops.
- **Precision:** float16 on a GPU and float32 on the CPU (`Whisper::open(dir, dtype)` sets it); the scores of each step are compared in float32.

### How accurate and how fast is Whisper?

Whisper large-v3-turbo in float16 on the same recordings, against mlx-whisper 0.4.3 on MLX 0.33.0 and, on the A40, faster-whisper 1.2.1. All compute word times and decode greedily without the text of earlier windows.

| Recordings | nuvec: word errors | Speed | mlx-whisper: word errors | Speed | faster-whisper: word errors | Speed |
|---|---:|---:|---:|---:|---:|---:|
| 600 short ones, M4 Pro | 2.00 % | 17 | 2.00 % | 6 | | |
| 24 of 1 to 8 minutes, M4 Pro | 2.11 % | 41 | 2.07 % | 21 | | |
| 24 of 1 to 8 minutes, A40 | 2.11 % | 118 | 2.10 % | 28 | 2.09 % | 99 |

mlx-whisper's defaults feed each window the text of the one before, which can start repeating loops: between 2.0 % and 7.1 % word errors on the long recordings, from run to run.

nuvec's word times agree with mlx-whisper's, but for single steps of 0.02 s. [speech_wer.py](https://github.com/hupe1980/nuvec/blob/main/scripts/benchmarks/speech_wer.py) measures both tables.

```sh
cargo run --release --example transcribe -- recording.wav mlx-community/whisper-large-v3-turbo
```

## How do I compute log-mel features?

`nuvec::speech::LogMel` turns 16 kHz samples into the features a speech model reads. It runs on Metal, CUDA and the CPU and takes batches.

```rust
use nuvec::prelude::*;
use nuvec::speech::LogMel;

let samples = nuvec::ops::zeros([16_000 * 30], DType::F32);   // 30 s, values in −1..1
let whisper = LogMel::whisper(128).features(&samples);        // large-v3 and turbo
let parakeet = LogMel::nemo(512, 400, 160, 128).guard(1e-5).features(&samples);
assert_eq!(whisper.shape(), [3000, 128]);                     // frames, mel bands
assert_eq!(parakeet.shape(), [3000, 128]);
```

```python
import nuvec as nv

samples = nv.zeros((16_000 * 30,))   # 30 s, values in -1..1
features = nv.speech.LogMel.whisper(128)(samples)   # [..., frames, 128]
features = nv.speech.LogMel.nemo(guard=1e-5)(samples)   # Parakeet-TDT-0.6B-v3
```

| Front end | Window | Scale |
|---|---|---|
| `LogMel::whisper(n_mels)` | 25 ms periodic Hann every 10 ms, reflected ends | `log10`, at most 8 below the clip's maximum, mapped to about −1..1 |
| `LogMel::nemo(n_fft, window, hop, n_mels)` | pre-emphasis 0.97, symmetric Hann centered in `n_fft`, zero-padded ends | natural logarithm, each band to mean 0 and deviation 1 over the clip |

- **Frames:** one per `hop` samples: `samples / hop`.
- **Batches:** `[.., samples]` gives `[.., frames, bands]`. Each clip is scaled on its own.
- **Filters:** `speech::mel_filters(sample_rate, n_fft, n_mels)` returns librosa's Slaney filters, bit for bit.
- **Input:** mono float32 at 16 kHz, such as `speech::read_wav` returns.

### Do the features match the reference implementations?

`LogMel::whisper` agrees with mlx-whisper 0.4.3 and OpenAI's definition within 3e-5.

`LogMel::nemo` follows NVIDIA NeMo's `AudioToMelSpectrogramPreprocessor`, which trained the models. parakeet-mlx 0.8.2 uses another window, padding and magnitude, with the same word error rate on LibriSpeech test-clean.

`Parakeet` adds 1e-5 before the logarithm, as parakeet-mlx does. NeMo's 2⁻²⁴, the default of `LogMel::nemo`, gives 4.35 % word errors instead of 1.81 % on recordings of 1 to 8 minutes. `guard(value)` sets it.

### How fast are the features?

Milliseconds for one clip on an M4 Pro, against mlx-whisper 0.4.3 and parakeet-mlx 0.8.2 on MLX 0.33.0.

| Features | nuvec | MLX |
|---|---:|---:|
| Whisper, 128 bands, 30 s | 0.29 | 0.34 |
| Parakeet, 128 bands, 30 s | 0.35 | 0.46 |
| Whisper, 128 bands, 5 min | 1.36 | 2.84 |
| Parakeet, 128 bands, 5 min | 2.25 | 4.35 |

One kernel writes the power spectrum of every window ([`fft::spectrogram`](@/docs/arrays.md#fourier-transforms)); the complex spectrum is never stored.

```sh
pip install mlx mlx-whisper parakeet-mlx
python scripts/benchmarks/speech.py
```
