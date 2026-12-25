# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx-whisper==0.4.3"]
# ///
"""Writes Whisper's multilingual vocabulary as nuvec embeds it, and prints the constants
`crates/nuvec-lm/src/speech/whisper.rs` holds.

    uv run scripts/fixtures/whisper_vocab.py    # crates/nuvec-lm/src/speech/whisper/vocab.bin

The vocabulary is OpenAI's `multilingual.tiktoken` (MIT): one length byte and the token's
bytes for each of the 50,257 ids below the special tokens.
"""

import base64
from pathlib import Path

import mlx_whisper
from mlx_whisper.tokenizer import LANGUAGES, get_tokenizer

OUT = Path(__file__).resolve().parents[2] / "crates/nuvec-lm/src/speech/whisper/vocab.bin"
lines = (Path(mlx_whisper.__file__).parent / "assets/multilingual.tiktoken").read_text().splitlines()
tokens = {int(rank): base64.b64decode(token) for token, rank in (line.split() for line in lines if line)}
assert sorted(tokens) == list(range(50257)) and max(map(len, tokens.values())) < 256
OUT.write_bytes(b"".join(bytes([len(tokens[i])]) + tokens[i] for i in range(50257)))
tokenizer = get_tokenizer(True, num_languages=100)
print("languages:", " ".join(LANGUAGES))
print("blank:", tokenizer.encode(" "), "eot:", tokenizer.eot, "sot:", tokenizer.sot)
print("non-speech:", sorted(t for t in tokenizer.non_speech_tokens))
print("specials:", tokenizer.transcribe, tokenizer.translate, tokenizer.sot_prev, tokenizer.sot_lm,
      tokenizer.no_speech, tokenizer.no_timestamps, tokenizer.timestamp_begin)
print(OUT, OUT.stat().st_size, "bytes")
