"""``nuvec.speech`` against float64 references and, when installed, mlx-whisper and
parakeet-mlx."""

from typing import Any

import numpy as np
import pytest

import nuvec as nv

RNG = np.random.default_rng(5)
STREAMS = [nv.cpu, nv.gpu] if nv.is_available(nv.gpu) else [nv.cpu]
TIME = np.arange(16_000 * 3) / 16_000
CLIP = (
    0.5 * np.sin(2 * np.pi * (200 + 300 * TIME) * TIME) + 0.1 * RNG.standard_normal(TIME.size)
).astype(np.float32)


@pytest.fixture(params=STREAMS, ids=str, autouse=True)
def stream(request: pytest.FixtureRequest) -> Any:
    before = nv.default_device()
    nv.set_default_device(request.param)
    yield request.param
    nv.set_default_device(before)


def frames(x: np.ndarray, n_fft: int, window: np.ndarray, mode: str) -> np.ndarray:
    """The power of each centered window's spectrum, in float64: ``[frames, n_fft // 2 + 1]``."""
    padded = np.pad(x.astype(np.float64), n_fft // 2, mode=mode)
    starts = np.arange(0, x.size // 160 * 160, 160)
    cut = padded[starts[:, None] + np.arange(n_fft)] * window
    return np.abs(np.fft.rfft(cut, axis=-1)) ** 2


def test_whisper_matches_its_definition() -> None:
    for bands in (80, 128):
        power = frames(CLIP, 400, np.hanning(401)[:-1], "reflect")
        filters = np.asarray(nv.speech.mel_filters(16_000, 400, bands), dtype=np.float64)
        log = np.log10(np.maximum(power @ filters.T, 1e-10))
        want = (np.maximum(log, log.max() - 8.0) + 4.0) / 4.0
        got = np.asarray(nv.speech.LogMel.whisper(bands)(nv.array(CLIP)))
        assert got.shape == (300, bands) and got.dtype == np.float32
        np.testing.assert_allclose(got, want, atol=2e-4)


def test_nemo_matches_its_definition() -> None:
    emphasized = np.concatenate([CLIP[:1], CLIP[1:] - np.float32(0.97) * CLIP[:-1]])
    window = np.pad(np.hanning(400), 56)
    power = frames(emphasized, 512, window, "constant")
    filters = np.asarray(nv.speech.mel_filters(16_000, 512, 128), dtype=np.float64)
    for guard, front in [
        (2.0**-24, nv.speech.LogMel.nemo()),
        (1e-5, nv.speech.LogMel.nemo(guard=1e-5)),
    ]:
        log = np.log(power @ filters.T + guard)
        want = (log - log.mean(0)) / (log.std(0, ddof=1) + 1e-5)
        got = np.asarray(front(nv.array(CLIP)))
        assert got.shape == (300, 128)
        np.testing.assert_allclose(got, want, atol=2e-3)


def test_batches_and_spectrogram() -> None:
    batch = np.stack([CLIP, 0.01 * CLIP[::-1]])
    for front in (nv.speech.LogMel.whisper(80), nv.speech.LogMel.nemo(n_mels=80)):
        both = np.asarray(front(nv.array(batch)))
        assert both.shape == (2, 300, 80)
        np.testing.assert_allclose(both[1], np.asarray(front(nv.array(batch[1]))), atol=1e-4)
    window = nv.array(np.hanning(400).astype(np.float32))
    power = np.asarray(nv.fft.spectrogram(nv.array(CLIP), 400, 160, window=window))
    spectrum = np.asarray(nv.fft.stft(nv.array(CLIP), 400, 160, window=window))
    assert power.dtype == np.float32
    np.testing.assert_allclose(power, np.abs(spectrum) ** 2, rtol=1e-4, atol=1e-4 * power.max())


def test_filters_are_librosas() -> None:
    audio = pytest.importorskip("mlx_whisper.audio")
    for bands in (80, 128):
        ours = np.asarray(nv.speech.mel_filters(16_000, 400, bands))
        assert np.array_equal(ours, np.asarray(audio.mel_filters(bands)))


def test_whisper_matches_mlx_whisper() -> None:
    audio = pytest.importorskip("mlx_whisper.audio")
    mx = pytest.importorskip("mlx.core")
    for bands in (80, 128):
        want = np.asarray(audio.log_mel_spectrogram(mx.array(CLIP), n_mels=bands))
        got = np.asarray(nv.speech.LogMel.whisper(bands)(nv.array(CLIP)))
        np.testing.assert_allclose(got, want, atol=2e-4)


def test_parakeet_mlx_differs_only_where_it_leaves_nemo() -> None:
    """parakeet-mlx 0.8.2 sums the absolute parts instead of taking the magnitude, pads its
    periodic window on the right, reflects the ends, guards the logarithm with 1e-5 and keeps
    the last frame. With those choices, the same arithmetic reproduces it."""
    audio = pytest.importorskip("parakeet_mlx.audio")
    mx = pytest.importorskip("mlx.core")
    args = audio.PreprocessArgs(
        sample_rate=16_000,
        normalize="per_feature",
        window_size=0.025,
        window_stride=0.01,
        window="hann",
        features=128,
        n_fft=512,
        dither=0,
    )
    want = np.asarray(audio.get_logmel(mx.array(CLIP), args))[0]
    emphasized = np.concatenate([CLIP[:1], CLIP[1:] - np.float32(0.97) * CLIP[:-1]])
    window = np.zeros(512, np.float32)
    window[:400] = np.hanning(401)[:-1]
    z = np.asarray(nv.fft.stft(nv.array(emphasized), 512, 160, window=nv.array(window))).T
    power = (np.abs(z.real) + np.abs(z.imag)).astype(np.float64) ** 2
    filters = np.asarray(nv.speech.mel_filters(16_000, 512, 128), dtype=np.float64)
    log = np.log(power @ filters.T + 1e-5)
    np.testing.assert_allclose((log - log.mean(0)) / (log.std(0) + 1e-5), want, atol=2e-3)


def test_wav_files_and_other_rates_become_16_khz_samples(tmp_path: Any) -> None:
    import wave

    path = tmp_path / "clip.wav"
    tone = np.sin(2 * np.pi * 440 * np.arange(48_000) / 48_000)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(48_000)
        f.writeframes((np.repeat(tone, 2) * 32767).astype("<i2").tobytes())
    samples = np.asarray(nv.speech.read_wav(path))
    assert samples.shape == (16_000,) and samples.dtype == np.float32
    want = np.sin(2 * np.pi * 440 * np.arange(16_000) / 16_000)
    assert np.abs(samples - want)[400:-400].max() < 1e-3
    again = np.asarray(nv.speech.resample(tone.astype(np.float32), 48_000))
    assert np.abs(again - want)[400:-400].max() < 1e-3
    with pytest.raises(ValueError, match="clip"):
        nv.speech.resample(np.zeros((2, 8), np.float32), 48_000)
    path.write_bytes(b"RIFF")
    with pytest.raises(ValueError, match="clip.wav"):
        nv.speech.read_wav(path)


def test_parakeet_transcribes_with_times() -> None:
    from pathlib import Path

    fixture = Path(__file__).parents[2] / "crates/nuvec-lm/tests/fixtures/speech/parakeet"
    model = nv.speech.Parakeet(fixture, nv.float32)
    transcript = model.transcribe(CLIP)
    assert len(transcript.tokens) > 0
    assert str(transcript) == transcript.text == " ".join(w.text for w in transcript.words)
    starts = [t.start for t in transcript.tokens]
    assert starts == sorted(starts) and transcript.tokens[-1].end <= CLIP.size / 16_000 + 1
    assert "".join(t.text for t in transcript.tokens).split() == transcript.text.split()
    assert model.transcribe(np.zeros(0, np.float32)).text == ""
    with pytest.raises(ValueError, match="one clip"):
        model.transcribe(np.zeros((2, 16_000), np.float32))
    with pytest.raises(ValueError, match="config.json"):
        nv.speech.Parakeet(str(fixture.parent))


def test_whisper_transcribes_with_segments_and_times() -> None:
    from pathlib import Path

    fixture = Path(__file__).parents[2] / "crates/nuvec-lm/tests/fixtures/speech/whisper"
    model = nv.speech.Whisper(fixture, nv.float32)
    transcript = model.transcribe(np.tile(CLIP, 3))
    assert len(transcript.language) in (2, 3)
    assert len(transcript.tokens) == sum(1 for t in transcript.tokens if t.start <= t.end)
    assert all(s.start <= s.end for s in transcript.segments)
    assert all(w.start <= w.end and w.text for w in transcript.words)
    assert str(transcript) == transcript.text
    # A set language is the one reported.
    assert nv.speech.Whisper(str(fixture), language="de").transcribe(CLIP).language == "de"
    assert model.transcribe(np.zeros(0, np.float32)).text == ""
    with pytest.raises(ValueError, match="one clip"):
        model.transcribe(np.zeros((2, 16_000), np.float32))
    with pytest.raises(ValueError, match="language"):
        nv.speech.Whisper(str(fixture), language="klingon")
    with pytest.raises(ValueError, match="config.json"):
        nv.speech.Whisper(str(fixture.parent))


def test_load_chooses_the_model_of_a_checkpoint() -> None:
    from pathlib import Path

    fixtures = Path(__file__).parents[2] / "crates/nuvec-lm/tests/fixtures/speech"
    parakeet = nv.speech.load(fixtures / "parakeet")
    whisper = nv.speech.load(fixtures / "whisper", language="de")
    assert isinstance(parakeet, nv.speech.Parakeet) and isinstance(whisper, nv.speech.Whisper)
    assert parakeet.transcribe(CLIP).language is None
    transcript = whisper.transcribe(CLIP)
    assert transcript.language == "de"
    # Characters split over tokens are whole in the tokens' texts.
    assert "".join(t.text for t in transcript.tokens).strip() == transcript.text
    with pytest.raises(ValueError, match="parakeet"):
        nv.speech.load(fixtures / "parakeet", language="de")
    with pytest.raises(ValueError, match="config.json"):
        nv.speech.load(fixtures)
    with pytest.raises(ValueError, match="resample"):
        nv.speech.resample(CLIP, 12)
