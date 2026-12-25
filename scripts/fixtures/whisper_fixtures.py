# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.33.0", "mlx-whisper==0.4.3", "numpy"]
# ///
"""A tiny random Whisper checkpoint and what mlx-whisper's model computes with it.

    uv run scripts/fixtures/whisper_fixtures.py    # crates/nuvec-lm/tests/fixtures/speech/whisper

Writes `config.json`, `weights.safetensors` and `expected.safetensors`: the encoder's output
and some logits for a clip, and the tokens, segments and word times of greedy decoding by OpenAI's rules
(`whisper/decoding.py` and `whisper/transcribe.py`, written out below over mlx-whisper's
model) for a clip of one window and a clip of several.
"""

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten
from mlx_whisper.audio import log_mel_spectrogram
from mlx_whisper.timing import add_word_timestamps, find_alignment
from mlx_whisper.tokenizer import get_tokenizer
from mlx_whisper.whisper import ModelDimensions, Whisper

OUT = Path(__file__).resolve().parents[2] / "crates/nuvec-lm/tests/fixtures/speech/whisper"
CONFIG = {
    "n_mels": 80,
    "n_audio_ctx": 1500,
    "n_audio_state": 8,
    "n_audio_head": 2,
    "n_audio_layer": 2,
    "n_vocab": 51866,
    "n_text_ctx": 448,
    "n_text_state": 8,
    "n_text_head": 2,
    "n_text_layer": 2,
}
FRAMES, MARK_SECONDS = 3000, 0.02
# How far each token that was read led the next best one.
MARGINS = []
from mlx_whisper.tokenizer import LANGUAGES

CODES = list(LANGUAGES)


def clip(seconds: float) -> np.ndarray:
    """Two tones that move, the same in the Rust test."""
    t = np.arange(int(16000 * seconds), dtype=np.float64) / 16000
    x = 0.4 * np.sin(2 * np.pi * (200 + 50 * t) * t) + 0.2 * np.sin(2 * np.pi * 1300 * t + 3 * np.sin(2 * np.pi * 3 * t))
    return x.astype(np.float32)


def log_sum_exp(v: np.ndarray) -> float:
    m = v.max()
    return float(m + np.log(np.exp(v - m).sum())) if np.isfinite(m) else float(m)


def rules(logits: np.ndarray, sampled: list[int], tok) -> np.ndarray:
    logits = logits.astype(np.float32).copy()
    mark, eot = tok.timestamp_begin, tok.eot
    if not sampled:
        logits[tok.encode(" ") + [eot]] = -np.inf
    suppress = list(tok.non_speech_tokens) + [tok.transcribe, tok.translate, tok.sot, tok.sot_prev, tok.sot_lm, tok.no_speech]
    logits[suppress] = -np.inf
    logits[tok.no_timestamps] = -np.inf
    last = len(sampled) >= 1 and sampled[-1] >= mark
    before = len(sampled) < 2 or sampled[-2] >= mark
    if last:
        if before:
            logits[mark:] = -np.inf
        else:
            logits[:eot] = -np.inf
    marks = [t for t in sampled if t >= mark]
    if marks:
        latest = marks[-1] if last and not before else marks[-1] + 1
        logits[mark:latest] = -np.inf
    if not sampled:
        logits[:mark] = -np.inf
        logits[mark + 50 + 1 :] = -np.inf
    total = log_sum_exp(logits)
    if log_sum_exp(logits[mark:]) - total > logits[:mark].max() - total:
        logits[:mark] = -np.inf
    return logits


def decode(model, tok, encoded, language: int):
    prompt, sampled, total, silence, margins = [tok.sot, language, tok.transcribe], [], 0.0, 0.0, []
    for _ in range(CONFIG["n_text_ctx"] // 2):
        all_logits = np.array(model.logits(mx.array([prompt + sampled]), encoded)[0].astype(mx.float32))
        if not sampled:
            first = all_logits[0]
            silence = float(np.exp(first[tok.no_speech] - log_sum_exp(first)))
        logits = rules(all_logits[-1], sampled, tok)
        token = int(logits.argmax())
        best = np.partition(logits, -2)[-2:]
        margins.append(float(best[1] - best[0]))
        total += float(logits[token]) - log_sum_exp(logits)
        if token == tok.eot:
            break
        sampled.append(token)
    return sampled, total / (len(sampled) + 1), silence, margins


def transcribe(model, tok, samples: np.ndarray):
    mel = log_mel_spectrogram(samples, n_mels=CONFIG["n_mels"], padding=480000)
    content = mel.shape[0] - FRAMES
    mark, seek, language, spoken = tok.timestamp_begin, 0, None, 0.0
    tokens, segments, times, words = [], [], [], []
    while seek < content:
        size = min(FRAMES, content - seek)
        window = mx.pad(mel[seek : seek + size], [(0, FRAMES - size), (0, 0)])
        encoded = model.encoder(window[None])
        if language is None:
            logits = np.array(model.logits(mx.array([[tok.sot]]), encoded)[0, 0].astype(mx.float32))
            language = tok.sot + 1 + int(logits[tok.sot + 1 : tok.sot + 101].argmax())
        sampled, mean, silence, margins = decode(model, tok, encoded, language)
        offset = seek * 0.01
        if silence > 0.6 and mean <= -1.0:
            seek += size
            continue

        current = []

        def segment(piece, start, end):
            text = [t for t in piece if t < tok.eot]
            if text:
                current.append({"seek": seek, "start": start, "end": end, "tokens": piece, "text": tok.decode(text)})

        is_mark = [t >= mark for t in sampled]
        cuts = [i for i in range(1, len(sampled)) if is_mark[i - 1] and is_mark[i]]
        # A window cut at the token limit did not end where its last mark is.
        one = len(sampled) < CONFIG["n_text_ctx"] // 2 and (is_mark[-2:] == [False, True] or is_mark == [True])
        # Tokens after the last pair of marks are not read, unless the window ends on one mark.
        MARGINS.extend(margins if one or not cuts else margins[: cuts[-1]])
        previous = seek
        if not cuts:
            later = [t for t in sampled if t > mark]
            duration = (later[-1] - mark) * MARK_SECONDS if later else size * 0.01
            segment(sampled, offset, offset + duration)
            seek += size
        else:
            if one:
                cuts.append(len(sampled))
            start = 0
            for cut in cuts:
                piece = sampled[start:cut]
                segment(piece, offset + (piece[0] - mark) * MARK_SECONDS, offset + (piece[-1] - mark) * MARK_SECONDS)
                start = cut
            seek += size if one else max((sampled[start - 1] - mark) * 2, 1)
        if not current:
            continue
        tokenizer = get_tokenizer(True, num_languages=100, language=CODES[language - tok.sot - 1])
        kept = [t for s in current for t in s["tokens"] if t < tok.eot]
        # mlx-whisper's alignment of the text: per word its tokens, start and end.
        aligned = [
            [len(word.tokens), offset + word.start, offset + word.end]
            for word in find_alignment(model, tokenizer, kept, window, size)
            if word.tokens and word.tokens[0] < tok.eot
        ]
        # mlx-whisper's words: they move the segments' times and where the next window starts.
        add_word_timestamps(
            segments=current,
            model=model,
            tokenizer=tokenizer,
            mel=window,
            num_frames=size,
            prepend_punctuations="\"'“¿([{-",
            append_punctuations="\"'.。,，!！?？:：”)]}、",
            last_speech_timestamp=spoken,
        )
        ends = [s["words"][-1]["end"] for s in current if s["words"]]
        if ends:
            spoken = ends[-1]
            if not one and spoken > offset:
                least = min(100, size) if len(sampled) >= CONFIG["n_text_ctx"] // 2 else 1
                seek = previous + min(max(round((spoken - offset) * 100), least), size)
        at = 0
        for s in current:
            text = [t for t in s["tokens"] if t < tok.eot]
            mine, count = [], 0
            while count < len(text):
                mine.append(aligned[at])
                count += aligned[at][0]
                at += 1
            assert count == len(text), "a word over two segments"
            # A segment without duration or text goes.
            if s["start"] == s["end"] or not s["text"].strip():
                continue
            times.extend(mine)
            tokens.extend(text)
            segments.append([s["start"], s["end"], len(text)])
            words.extend([w["start"], w["end"]] for w in s["words"] if w["word"].strip())
    return language, tokens, segments, times, words


def main() -> None:
    mx.random.seed(7)
    model = Whisper(ModelDimensions(**CONFIG), mx.float32)
    weights = {}
    for name, value in tree_flatten(model.parameters()):
        if name.startswith("_") or "._" in name or name == "alignment_heads":
            continue
        scale = 0.6 if value.ndim > 1 else 0.2
        base = 1.0 if name.endswith("ln.weight") or name.endswith("ln_post.weight") else 0.0
        weights[name] = (base + scale * mx.random.normal(value.shape)).astype(mx.float16)
    model.load_weights(list(weights.items()), strict=False)
    mx.eval(model.parameters())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "config.json").write_text(json.dumps({**CONFIG, "model_type": "whisper"}, indent=1) + "\n")
    mx.save_safetensors(str(OUT / "weights.safetensors"), weights)

    tok = get_tokenizer(True, num_languages=100)
    short = clip(8.0)
    mel = log_mel_spectrogram(short, n_mels=CONFIG["n_mels"], padding=480000)[:FRAMES]
    encoded = model.encoder(mel[None])
    fed = [tok.sot, tok.sot + 3, tok.transcribe, tok.timestamp_begin, 1000, 31337]
    logits = model.logits(mx.array([fed]), encoded)[0].astype(mx.float32)
    expected = {
        "encoded": encoded.astype(mx.float32),
        "fed": mx.array(fed, dtype=mx.int32),
        # The first 300 and the last 1,700 entries of each row.
        "logits": mx.concatenate([logits[:, :300], logits[:, -1700:]], axis=1),
    }
    # Clips whose tokens lead by more than rounding moves a score.
    for name, seconds in [("short", 16.0), ("long", 45.0)]:
        MARGINS.clear()
        language, tokens, segments, times, words = transcribe(model, tok, clip(seconds))
        assert min(MARGINS) > 0.01, f"{name}: two tokens within {min(MARGINS)}; choose another length"
        # Per word of mlx-whisper's alignment: its token count, start and end.
        expected[f"{name}.times"] = mx.array(np.array(times, np.float32).reshape(-1, 3))
        expected[f"{name}.language"] = mx.array([language], dtype=mx.int32)
        # Per word of the transcript: its start and end.
        expected[f"{name}.words"] = mx.array(np.array(words, np.float32).reshape(-1, 2))
        expected[f"{name}.tokens"] = mx.array(tokens, dtype=mx.int32)
        expected[f"{name}.segments"] = mx.array(np.array(segments, np.float32).reshape(-1, 3))
        print(name, "language", language, len(tokens), "tokens", len(segments), "segments", segments[:4])
    mx.save_safetensors(str(OUT / "expected.safetensors"), expected)
    for f in sorted(OUT.iterdir()):
        print(f.name, f.stat().st_size)


main()
