"""Time the log-mel front ends of ``nuvec.speech`` against mlx-whisper and parakeet-mlx.

    pip install mlx mlx-whisper parakeet-mlx
    python scripts/benchmarks/speech.py

Prints the median milliseconds of evaluating the features of one clip on the GPU, and
MLX's time over nuvec's.
"""

import time

import mlx.core as mx
import numpy as np
from mlx_whisper import audio as whisper
from parakeet_mlx import audio as parakeet

import nuvec as nv

TIMES, ROUNDS = 8, 25
NEMO = parakeet.PreprocessArgs(
    sample_rate=16_000,
    normalize="per_feature",
    window_size=0.025,
    window_stride=0.01,
    window="hann",
    features=128,
    n_fft=512,
    dither=0,
)


def median_ms(run) -> float:
    run()
    seconds = []
    for _ in range(ROUNDS):
        start = time.perf_counter()
        for _ in range(TIMES):
            run()
        seconds.append((time.perf_counter() - start) / TIMES)
    return float(np.median(seconds)) * 1e3


def main() -> None:
    rng = np.random.default_rng(0)
    print(f"{'features':28s} {'nuvec':>8s} {'MLX':>8s} {'MLX / nuvec':>12s}")
    for seconds in (30, 300):
        clip = (0.2 * rng.standard_normal(16_000 * seconds)).astype(np.float32)
        ours, theirs = nv.array(clip), mx.array(clip)
        nv.eval(ours)
        mx.eval(theirs)
        as_whisper, as_nemo = nv.speech.LogMel.whisper(128), nv.speech.LogMel.nemo()
        cases = {
            "Whisper, 128 bands": (
                lambda: nv.eval(as_whisper(ours)),
                lambda: mx.eval(whisper.log_mel_spectrogram(theirs, n_mels=128)),
            ),
            "Parakeet, 128 bands": (
                lambda: nv.eval(as_nemo(ours)),
                lambda: mx.eval(parakeet.get_logmel(theirs, NEMO)),
            ),
        }
        for name, (a, b) in cases.items():
            # Alternate, so that a busy moment reaches both.
            pairs = [(median_ms(a), median_ms(b)) for _ in range(3)]
            a_ms, b_ms = (float(np.median(column)) for column in zip(*pairs))
            print(f"{name + f', {seconds} s':28s} {a_ms:8.3f} {b_ms:8.3f} {b_ms / a_ms:11.2f}x")


if __name__ == "__main__":
    main()
