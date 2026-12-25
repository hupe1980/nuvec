//! Transcribe a WAV file with Parakeet-TDT or Whisper.
//!
//! ```sh
//! cargo run --release --example transcribe -- clip.wav
//! cargo run --release --example transcribe -- clip.wav mlx-community/whisper-large-v3-turbo
//! ```

use std::time::Instant;

use nuvec::speech::{self, Transcriber};

fn main() -> nuvec::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: transcribe <clip.wav> [model]");
    let repo = args
        .get(2)
        .map_or("mlx-community/parakeet-tdt-0.6b-v3", String::as_str);
    let audio = speech::read_wav(path)?;
    let seconds = f64::from(audio.shape()[0]) / 16_000.0;
    let start = Instant::now();
    let model = Transcriber::from_hub(repo)?;
    println!("loaded in {:.2} s", start.elapsed().as_secs_f64());
    // The first run compiles the kernels; the second shows the speed.
    model.transcribe(&audio)?;
    let start = Instant::now();
    let transcript = model.transcribe(&audio)?;
    let took = start.elapsed().as_secs_f64();
    println!(
        "{seconds:.1} s of sound in {:.1} ms ({:.0} times real time)",
        took * 1e3,
        seconds / took
    );
    for segment in transcript.segments.iter().take(5) {
        println!(
            "{:7.2} to {:7.2} s  {}",
            segment.start, segment.end, segment.text
        );
    }
    println!("{}", transcript.text);
    Ok(())
}
