"""Word error rate and speed of ``nuvec.speech`` against parakeet-mlx, mlx-whisper and faster-whisper.

    pip install mlx mlx-whisper parakeet-mlx soundfile
    python scripts/benchmarks/speech_wer.py LibriSpeech/test-clean whisper --clips 600
    python scripts/benchmarks/speech_wer.py LibriSpeech/test-clean whisper --chapters 24
    python scripts/benchmarks/speech_wer.py LibriSpeech/test-clean parakeet

`LibriSpeech/test-clean` is the unpacked https://www.openslr.org/resources/12/test-clean.tar.gz.
`--clips N` reads the first N recordings one by one (all without it); `--chapters N` joins
each of the first N chapters into one recording of several minutes. Prints, per system, the
word error rate and how many times faster than real time it ran. Run it on a quiet machine:
the systems run one after the other.
"""

import argparse
import glob
import importlib.util
import os
import re
import tempfile
import time

import numpy as np
import soundfile as sf

WHISPER = "mlx-community/whisper-large-v3-turbo"
PARAKEET = "mlx-community/parakeet-tdt-0.6b-v3"


def words(text: str) -> list[str]:
    # Apostrophes inside a word count; quotation marks around one do not.
    split = re.sub(r"[^a-z0-9' ]+", " ", text.lower().replace("’", "'")).split()
    return [word for word in (w.strip("'") for w in split) if word]


def edits(a: list[str], b: list[str]) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def recordings(root: str, clips: int | None, chapters: int | None):
    """(samples, reference words) per recording."""
    out = []
    for trans in sorted(glob.glob(os.path.join(root, "*", "*", "*.trans.txt")))[:chapters]:
        chapter = []
        for line in open(trans):
            key, text = line.rstrip("\n").split(" ", 1)
            samples, rate = sf.read(os.path.join(os.path.dirname(trans), key + ".flac"), dtype="float32")
            assert rate == 16_000 and samples.ndim == 1
            chapter.append((samples, words(text)))
        if chapters is None:
            out += chapter
        else:
            out.append((np.concatenate([s for s, _ in chapter]), [w for _, r in chapter for w in r]))
    return out[:clips]


def systems(model: str):
    import nuvec as nv

    if model == "whisper":
        import mlx_whisper

        ours = nv.speech.Whisper(WHISPER)
        theirs = lambda x, **options: mlx_whisper.transcribe(x, path_or_hf_repo=WHISPER, **options)["text"]
        greedy = dict(temperature=0.0, condition_on_previous_text=False)
        runs = {
            "nuvec": lambda x: ours.transcribe(x).text,
            "mlx-whisper, greedy with word times": lambda x: theirs(x, word_timestamps=True, **greedy),
            "mlx-whisper, greedy": lambda x: theirs(x, **greedy),
            "mlx-whisper, defaults": theirs,
        }
        # On an NVIDIA GPU also against CTranslate2, if installed.
        if importlib.util.find_spec("faster_whisper"):
            from faster_whisper import WhisperModel

            fast = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")
            for name, times in (("greedy with word times", True), ("greedy", False)):
                runs[f"faster-whisper, {name}"] = lambda x, times=times: "".join(
                    part.text
                    for part in fast.transcribe(
                        x,
                        beam_size=1,
                        temperature=0.0,
                        condition_on_previous_text=False,
                        word_timestamps=times,
                    )[0]
                )
        return runs
    import mlx.core as mx
    from parakeet_mlx import from_pretrained
    from parakeet_mlx.audio import get_logmel

    ours = nv.speech.Parakeet(PARAKEET)
    theirs = from_pretrained(PARAKEET)
    mx.eval(theirs.parameters())

    # parakeet-mlx reads a recording over two minutes from a file, in its own windows. The
    # files are written before the clock starts.
    folder = tempfile.TemporaryDirectory()

    def file(x):
        if isinstance(x, str) or x.size <= 120 * 16_000:
            return x
        path = os.path.join(folder.name, f"{len(os.listdir(folder.name))}.wav")
        sf.write(path, x, 16_000, subtype="FLOAT")
        return path

    def whole(x):
        if isinstance(x, str):
            return theirs.transcribe(x, chunk_duration=120.0, overlap_duration=15.0).text
        return theirs.generate(get_logmel(mx.array(x), theirs.preprocessor_config))[0].text

    whole.prepare, whole.folder = file, folder
    return {"nuvec": lambda x: ours.transcribe(x).text, "parakeet-mlx": whole}


def clear_caches():
    """Both libraries keep freed GPU memory, which the next system needs."""
    import mlx.core as mx
    import nuvec as nv

    nv.clear_cache()
    mx.clear_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root")
    parser.add_argument("model", choices=["whisper", "parakeet"])
    parser.add_argument("--clips", type=int)
    parser.add_argument("--chapters", type=int)
    args = parser.parse_args()
    data = recordings(args.root, args.clips, args.chapters)
    seconds = sum(s.size for s, _ in data) / 16_000
    print(f"{len(data)} recordings, {seconds / 60:.1f} min")
    for name, run in systems(args.model).items():
        clear_caches()
        run(data[0][0][:160_000])
        inputs = [getattr(run, "prepare", lambda x: x)(samples) for samples, _ in data]
        start = time.perf_counter()
        heard = [run(x) for x in inputs]
        took = time.perf_counter() - start
        wrong = sum(edits(reference, words(text)) for (_, reference), text in zip(data, heard))
        total = sum(len(reference) for _, reference in data)
        print(
            f"{name}: WER {100 * wrong / total:.2f} % ({wrong}/{total}), {took:.1f} s, "
            f"{seconds / took:.0f}x real time",
            flush=True,
        )


main()
