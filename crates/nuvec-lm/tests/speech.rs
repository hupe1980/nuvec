//! The log-mel front ends against a float64 reference written from the definitions
//! (OpenAI's `log_mel_spectrogram`, NeMo's `FilterbankFeatures`).

use std::f64::consts::PI;

use nuvec::{Array, Device, with_stream};
use nuvec_lm::speech::{self, LogMel, mel_filters};

/// A chirp with noise, in −1..1.
fn clip(samples: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..samples)
        .map(|i| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let noise = (state >> 40) as f64 / (1u64 << 24) as f64 - 0.5;
            let t = i as f64 / 16_000.0;
            (0.6 * (2.0 * PI * (200.0 + 900.0 * t) * t).sin() + 0.2 * noise) as f32
        })
        .collect()
}

/// The power of each frame's transform: `[frames][n_fft / 2 + 1]`.
fn power(padded: &[f64], window: &[f64], n_fft: usize, hop: usize, frames: usize) -> Vec<Vec<f64>> {
    (0..frames)
        .map(|f| {
            (0..n_fft / 2 + 1)
                .map(|k| {
                    let (mut re, mut im) = (0.0, 0.0);
                    for (j, w) in window.iter().enumerate() {
                        let a = -2.0 * PI * ((k * j) % n_fft) as f64 / n_fft as f64;
                        let v = padded[f * hop + j] * w;
                        re += v * a.cos();
                        im += v * a.sin();
                    }
                    re * re + im * im
                })
                .collect()
        })
        .collect()
}

fn mel(power: &[Vec<f64>], filters: &[f32], bands: usize) -> Vec<Vec<f64>> {
    let bins = power[0].len();
    power
        .iter()
        .map(|frame| {
            (0..bands)
                .map(|b| {
                    (0..bins)
                        .map(|k| frame[k] * f64::from(filters[b * bins + k]))
                        .sum()
                })
                .collect()
        })
        .collect()
}

fn whisper(x: &[f32], bands: usize) -> Vec<f64> {
    let (n, hop) = (400, 160);
    let at = |i: isize| -> f64 {
        let last = x.len() as isize - 1;
        let i = if i < 0 {
            -i
        } else if i > last {
            2 * last - i
        } else {
            i
        };
        f64::from(x[i as usize])
    };
    let padded: Vec<f64> = (0..x.len() + n)
        .map(|i| at(i as isize - (n / 2) as isize))
        .collect();
    let window: Vec<f64> = (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / n as f64).cos())
        .collect();
    let filters = mel_filters(16_000, n as i32, bands as i32)
        .to_vec::<f32>()
        .unwrap();
    let mel = mel(
        &power(&padded, &window, n, hop, x.len() / hop),
        &filters,
        bands,
    );
    let log: Vec<f64> = mel.iter().flatten().map(|v| v.max(1e-10).log10()).collect();
    let top = log.iter().cloned().fold(f64::MIN, f64::max);
    log.iter().map(|v| (v.max(top - 8.0) + 4.0) / 4.0).collect()
}

fn nemo(x: &[f32], bands: usize, guard: f64) -> Vec<f64> {
    let (n, win, hop) = (512usize, 400usize, 160usize);
    let mut padded = vec![0.0; x.len() + n];
    for (i, v) in x.iter().enumerate() {
        let before = if i == 0 {
            0.0
        } else {
            0.97 * f64::from(x[i - 1])
        };
        padded[n / 2 + i] = f64::from(*v) - before;
    }
    let mut window = vec![0.0; n];
    for i in 0..win {
        window[(n - win) / 2 + i] = 0.5 - 0.5 * (2.0 * PI * i as f64 / (win - 1) as f64).cos();
    }
    let filters = mel_filters(16_000, n as i32, bands as i32)
        .to_vec::<f32>()
        .unwrap();
    let frames = x.len() / hop;
    let mut log = mel(&power(&padded, &window, n, hop, frames), &filters, bands);
    for row in &mut log {
        for v in row.iter_mut() {
            *v = (*v + guard).ln();
        }
    }
    for b in 0..bands {
        let mean = log.iter().map(|r| r[b]).sum::<f64>() / frames as f64;
        let var = log.iter().map(|r| (r[b] - mean).powi(2)).sum::<f64>() / (frames as f64 - 1.0);
        let deviation = if frames > 1 { var.sqrt() } else { 0.0 } + 1e-5;
        for row in &mut log {
            row[b] = (row[b] - mean) / deviation;
        }
    }
    log.into_iter().flatten().collect()
}

fn devices() -> Vec<Device> {
    let mut devices = vec![Device::cpu()];
    if nuvec::metal::is_available() {
        devices.push(Device::gpu(0));
    }
    // An error without Linux, the `cuda` feature or a driver.
    if let Ok(cuda) = Device::cuda(0) {
        devices.push(cuda);
    }
    devices
}

fn close(got: &Array, want: &[f64], tolerance: f64) {
    let got = got.to_vec::<f32>().unwrap();
    assert_eq!(got.len(), want.len());
    let worst = got
        .iter()
        .zip(want)
        .map(|(g, w)| (f64::from(*g) - w).abs())
        .fold(0.0, f64::max);
    assert!(worst <= tolerance, "largest error {worst}");
}

#[test]
fn whisper_features_match_the_definition() {
    for device in devices() {
        for (samples, bands) in [(4_000, 80), (5_117, 128)] {
            let x = clip(samples, 7);
            with_stream(device, || {
                let audio = Array::from_slice(&x, [samples as i32]);
                let features = LogMel::whisper(bands).features(&audio);
                assert_eq!(features.shape(), [samples as i32 / 160, bands]);
                close(&features, &whisper(&x, bands as usize), 2e-4);
            });
        }
    }
}

#[test]
fn nemo_features_match_the_definition() {
    for device in devices() {
        for samples in [4_000, 5_117] {
            let x = clip(samples, 11);
            with_stream(device, || {
                let audio = Array::from_slice(&x, [samples as i32]);
                let features = LogMel::nemo(512, 400, 160, 128).features(&audio);
                assert_eq!(features.shape(), [samples as i32 / 160, 128]);
                close(&features, &nemo(&x, 128, 2f64.powi(-24)), 2e-3);
                let guarded = LogMel::nemo(512, 400, 160, 128).guard(1e-5);
                close(&guarded.features(&audio), &nemo(&x, 128, 1e-5), 2e-3);
            });
        }
    }
}

#[test]
fn clips_of_a_batch_are_scaled_on_their_own() {
    let (a, b) = (clip(3_200, 1), clip(3_200, 2));
    let quiet: Vec<f32> = b.iter().map(|v| v * 1e-3).collect();
    let both: Vec<f32> = a.iter().chain(&quiet).copied().collect();
    let batch = Array::from_slice(&both, [2, 3_200]);
    for front in [LogMel::whisper(80), LogMel::nemo(512, 400, 160, 80)] {
        let together = front.features(&batch);
        assert_eq!(together.shape(), [2, 20, 80]);
        let alone = front.features(&Array::from_slice(&quiet, [3_200]));
        let row = together.i(1).to_vec::<f32>().unwrap();
        for (g, w) in row.iter().zip(alone.to_vec::<f32>().unwrap()) {
            assert!((g - w).abs() <= 1e-4, "{g} and {w}");
        }
    }
}

#[test]
fn misuse_is_an_error() {
    let audio = Array::from_slice(&clip(1_600, 3), [1_600]);
    for (rate, n_fft, bands) in [
        (0, 400, 80),
        (16_000, 0, 80),
        (16_000, 400, 0),
        (16_000, -4, 80),
    ] {
        assert!(mel_filters(rate, n_fft, bands).check().is_err());
    }
    assert!(mel_filters(16_000, 400, i32::MAX).check().is_err());
    assert!(mel_filters(16_000, i32::MAX, 4_096).check().is_err());
    for front in [
        LogMel::whisper(0),
        LogMel::whisper(-1),
        LogMel::nemo(512, 400, 0, 80),
        LogMel::nemo(512, 400, -160, 80),
        LogMel::nemo(512, 600, 160, 80),
        LogMel::nemo(0, 400, 160, 80),
        LogMel::nemo(512, -1, 160, 80),
    ] {
        assert!(front.features(&audio).to_vec::<f32>().is_err());
    }
    // No samples axis.
    let scalar = Array::from_slice(&[0.5f32], [0i32; 0]);
    assert!(
        LogMel::whisper(80)
            .features(&scalar)
            .to_vec::<f32>()
            .is_err()
    );
}

#[test]
fn a_clip_shorter_than_one_hop_has_no_frames() {
    let audio = Array::from_slice(&clip(100, 3), [100]);
    let features = LogMel::whisper(80).features(&audio);
    assert_eq!(features.shape(), [0, 80]);
    assert!(features.to_vec::<f32>().unwrap().is_empty());
}

fn tone(hz: f64, rate: f64, samples: usize) -> Vec<f32> {
    (0..samples)
        .map(|i| (2.0 * std::f64::consts::PI * hz * i as f64 / rate).sin() as f32)
        .collect()
}

#[test]
fn resampling_keeps_speech_and_removes_what_would_alias() {
    for rate in [8_000u32, 22_050, 44_100, 48_000, 44_101] {
        let seconds = 0.25;
        let n = (f64::from(rate) * seconds) as usize;
        let got = speech::resample(&tone(1_000.0, f64::from(rate), n), rate).unwrap();
        assert_eq!(
            got.len(),
            (n as u64 * 16_000).div_ceil(u64::from(rate)) as usize
        );
        let want = tone(1_000.0, 16_000.0, got.len());
        // Away from the ends, where the filter reads past the clip.
        for i in 400..got.len() - 400 {
            assert!(
                (got[i] - want[i]).abs() < 2e-4,
                "{rate} Hz at {i}: {} {}",
                got[i],
                want[i]
            );
        }
        if rate > 32_000 {
            // 10 kHz would fold to 6 kHz: at least 80 dB down.
            let folded = speech::resample(&tone(10_000.0, f64::from(rate), n), rate).unwrap();
            let peak = folded[400..folded.len() - 400]
                .iter()
                .fold(0f32, |m, v| m.max(v.abs()));
            assert!(peak < 1e-4, "{rate} Hz leaves {peak}");
        }
    }
    let same = tone(440.0, 16_000.0, 100);
    assert_eq!(speech::resample(&same, 16_000).unwrap(), same);
    assert!(speech::resample(&[], 48_000).unwrap().is_empty());
    // Rates that would need an unbounded filter are refused.
    for rate in [0, 999, 768_001, u32::MAX] {
        let message = speech::resample(&same, rate).unwrap_err().to_string();
        assert!(message.contains("resample"), "{rate}: {message}");
    }
}

fn wav_bytes(tag: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
    let mut b = b"RIFF\0\0\0\0WAVE".to_vec();
    // An odd-sized chunk in front, padded.
    b.extend(b"LIST\x03\0\0\0abc\0");
    b.extend(b"fmt \x10\0\0\0");
    b.extend(tag.to_le_bytes());
    b.extend(channels.to_le_bytes());
    b.extend(rate.to_le_bytes());
    b.extend([0; 6]);
    b.extend(bits.to_le_bytes());
    b.extend(b"data");
    b.extend((data.len() as u32).to_le_bytes());
    b.extend(data);
    b
}

#[test]
fn wav_files_become_mono_samples() {
    let dir = std::env::temp_dir().join(format!("nuvec-wav-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let read = |bytes: &[u8]| {
        let path = dir.join("clip.wav");
        std::fs::write(&path, bytes).unwrap();
        speech::read_wav(&path)
    };
    let pcm16: Vec<u8> = [16384i16, -16384, -32768, 0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mono = read(&wav_bytes(1, 1, 16_000, 16, &pcm16)).unwrap();
    assert_eq!(mono.to_vec::<f32>().unwrap(), [0.5, -0.5, -1.0, 0.0]);
    let stereo = read(&wav_bytes(1, 2, 16_000, 16, &pcm16)).unwrap();
    assert_eq!(stereo.to_vec::<f32>().unwrap(), [0.0, -0.5]);
    let pcm24 = [0, 0, 0x40, 0, 0, 0xC0];
    let got = read(&wav_bytes(1, 1, 16_000, 24, &pcm24)).unwrap();
    assert_eq!(got.to_vec::<f32>().unwrap(), [0.5, -0.5]);
    let float: Vec<u8> = [0.25f32, -0.75]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let got = read(&wav_bytes(3, 1, 16_000, 32, &float)).unwrap();
    assert_eq!(got.to_vec::<f32>().unwrap(), [0.25, -0.75]);
    let pcm32: Vec<u8> = [1i32 << 30, i32::MIN]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let got = read(&wav_bytes(1, 1, 16_000, 32, &pcm32)).unwrap();
    assert_eq!(got.to_vec::<f32>().unwrap(), [0.5, -1.0]);
    // Another rate is resampled.
    let slow = read(&wav_bytes(1, 1, 8_000, 16, &pcm16)).unwrap();
    assert_eq!(slow.shape(), [8]);

    // Files that are not such WAV files are errors that name the file.
    let good = wav_bytes(1, 1, 16_000, 16, &pcm16);
    let mut claims_more = good.clone();
    let at = claims_more.len() - pcm16.len() - 4;
    claims_more[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(read(&claims_more).unwrap().shape(), [4]);
    for (bytes, what) in [
        (b"RIFF".to_vec(), "not a RIFF WAVE file"),
        (
            good[..good.len() - pcm16.len() - 8].to_vec(),
            "no data chunk",
        ),
        (wav_bytes(1, 1, 16_000, 16, &[1]), "no samples"),
        (
            wav_bytes(1, 0, 16_000, 16, &pcm16),
            "unsupported channel count",
        ),
        (wav_bytes(1, 1, 0, 16, &pcm16), "unsupported channel count"),
        // A rate that would stretch a small file into gigabytes.
        (
            wav_bytes(1, 1, 999, 16, &pcm16),
            "unsupported channel count",
        ),
        (
            wav_bytes(1, 1, 768_001, 16, &pcm16),
            "unsupported channel count",
        ),
        (wav_bytes(1, 1, 16_000, 8, &pcm16), "only 16, 24"),
        (wav_bytes(2, 1, 16_000, 16, &pcm16), "only 16, 24"),
        (good[..40].to_vec(), "no data chunk"),
        (
            wav_bytes(3, 1, 16_000, 32, &f32::NAN.to_le_bytes()),
            "not a sound level",
        ),
        (
            wav_bytes(3, 1, 16_000, 32, &1e30f32.to_le_bytes()),
            "not a sound level",
        ),
    ] {
        let message = read(&bytes).unwrap_err().to_string();
        assert!(
            message.contains(what) && message.contains("clip.wav"),
            "{message}"
        );
    }
    assert!(matches!(
        speech::read_wav(dir.join("missing.wav")),
        Err(nuvec::Error::Io(message)) if message.contains("missing.wav")
    ));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_transcriber_opens_either_checkpoint() {
    use nuvec_lm::speech::Transcriber;
    let fixtures =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/speech");
    let samples = Array::from_slice(&tone(440.0, 16_000.0, 48_000), [48_000]);
    let parakeet = Transcriber::open(fixtures.join("parakeet")).unwrap();
    assert!(matches!(parakeet, Transcriber::Parakeet(_)));
    assert!(parakeet.transcribe(&samples).unwrap().language.is_none());
    let message = parakeet.language("de").err().unwrap().to_string();
    assert!(message.contains("parakeet"), "{message}");
    let whisper = Transcriber::open(fixtures.join("whisper")).unwrap();
    assert!(matches!(whisper, Transcriber::Whisper(_)));
    let whisper = whisper.language("de").unwrap();
    assert_eq!(
        whisper.transcribe(&samples).unwrap().language.as_deref(),
        Some("de")
    );
    assert!(whisper.language("klingon").is_err());
    // A directory that is neither says so, with its path.
    let dir = std::env::temp_dir().join(format!("nuvec-transcriber-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let missing = Transcriber::open(&dir).err().unwrap().to_string();
    assert!(missing.contains("config.json"), "{missing}");
    std::fs::write(dir.join("config.json"), "{\"model_type\": \"qwen3\"}").unwrap();
    let other = Transcriber::open(&dir).err().unwrap().to_string();
    assert!(
        other.contains("neither") && other.contains("config.json"),
        "{other}"
    );
    std::fs::remove_dir_all(dir).unwrap();
}
