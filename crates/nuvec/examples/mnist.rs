//! Trains MLX's MNIST example model (an MLP with two hidden layers of 32 units, ReLU,
//! SGD with learning rate 0.1, batch 256) on the default device (the GPU when available).
//!
//! ```text
//! cargo run --release -p nuvec --example mnist -- <dir with the four MNIST idx files> [--input shuffled|ordered|npy|npy-prefetch] [--cpu] [--epochs N] [--async] [--compile]
//! ```
//!
//! With `--async`, each step's parameters are submitted with `async_eval`, so the next batch
//! and graph are built while the GPU runs the step. With `--compile`, the training step
//! (forward, gradients and update) is compiled with `compile_mut`, the model and the
//! optimizer as its state, as MLX's example does with
//! `mx.compile(step, inputs=state, outputs=state)`.
//!
//! The npy modes read uint8 train-images.npy [N,28,28] and train-labels.npy [N] in file order.
//! `npy-prefetch` prepares one extra batch while the current step runs.
//!
//! For synchronous shuffled Adam training use `--adam`. Save with `--checkpoint FILE`
//! and optionally `--stop-after UPDATE`. Continue with `--resume FILE` up to the
//! absolute `--epochs` target. Use `--export FILE` for weights and `--evaluate FILE`
//! for a separate inference run. Checkpoint and export options select Adam.
//!
//! `just mnist` downloads MNIST and compares with MLX.

#[path = "mnist/checkpoint.rs"]
mod checkpoint;

use std::time::{Duration, Instant};

use nuvec::nn::losses::{Reduction, cross_entropy};
use nuvec::nn::optim::{Optimizer, Sgd};
use nuvec::nn::{Linear, Module, relu};
use nuvec::{
    Array, DType, Device, Error, Result, Stream, data::Batches, io, random, set_default_stream,
    value_and_grad,
};

#[derive(Clone, Module)]
struct Mlp {
    layers: Vec<Linear>,
}

impl Mlp {
    fn new(sizes: &[i32]) -> Self {
        let layers = sizes.windows(2).map(|w| Linear::new(w[0], w[1])).collect();
        Self { layers }
    }

    fn forward(&self, x: &Array) -> Array {
        let (last, hidden) = self.layers.split_last().expect("at least one layer");
        let mut h = x.clone();
        for layer in hidden {
            h = relu(&layer.forward(&h));
        }
        last.forward(&h)
    }
}

/// Images as float32 rows in `[0, 1]` and labels as uint32, as in MLX's example.
fn load(dir: &str, prefix: &str) -> Result<(Array, Array)> {
    prepare(
        io::read_idx(format!("{dir}/{prefix}-images-idx3-ubyte"))?,
        io::read_idx(format!("{dir}/{prefix}-labels-idx1-ubyte"))?,
    )
}

fn prepare(images: Array, labels: Array) -> Result<(Array, Array)> {
    let [n, height, width] = images.shape_n::<3>()?;
    if n == 0
        || (height, width) != (28, 28)
        || labels.shape() != [n]
        || images.dtype() != DType::U8
        || labels.dtype() != DType::U8
        || labels.max(..).item::<u8>()? > 9
    {
        return Err(Error::InvalidArgument(
            "expected [N, 28, 28] MNIST bytes and N labels in 0..10".into(),
        ));
    }
    let data = normalize(images, labels);
    nuvec::eval(&data)?;
    Ok(data)
}

fn normalize(images: Array, labels: Array) -> (Array, Array) {
    (
        images.reshape([-1, 784]).astype(DType::F32) / 255.0,
        labels.astype(DType::U32),
    )
}

const BATCH: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Input {
    Shuffled,
    Ordered,
    Npy,
    NpyPrefetch,
}

enum Training {
    Resident {
        x: Array,
        y: Array,
        shuffle: bool,
    },
    File {
        x: io::NpyRows,
        y: io::NpyRows,
        prefetch: bool,
    },
}

#[derive(Default)]
struct Stats {
    rows: usize,
    updates: usize,
    input: Duration,
}

// A rendezvous lets the reader prepare one more batch while the caller trains.
// Dropping the receiver on early exit releases a blocked sender before the join.
fn one_ahead<T: Send>(
    source: impl Iterator<Item = Result<T>> + Send,
    mut visit: impl FnMut(T) -> Result<()>,
) -> Result<()> {
    std::thread::scope(|scope| {
        let (tx, rx) = std::sync::mpsc::sync_channel(0);
        std::thread::Builder::new()
            .spawn_scoped(scope, move || {
                for item in source {
                    let failed = item.is_err();
                    if tx.send(item).is_err() || failed {
                        break;
                    }
                }
            })
            .map_err(|e| Error::Io(format!("start input reader: {e}")))?;
        for item in rx {
            visit(item?)?;
        }
        Ok(())
    })
}

impl Training {
    fn open(dir: &str, input: Input) -> Result<Self> {
        if matches!(input, Input::Shuffled | Input::Ordered) {
            let (x, y) = load(dir, "train")?;
            return Ok(Self::Resident {
                x,
                y,
                shuffle: input == Input::Shuffled,
            });
        }
        let x = io::NpyRows::open(format!("{dir}/train-images.npy"))?;
        let y = io::NpyRows::open(format!("{dir}/train-labels.npy"))?;
        if x.is_empty()
            || x.shape() != [x.len(), 28, 28]
            || y.shape() != [x.len()]
            || x.dtype() != DType::U8
            || y.dtype() != DType::U8
        {
            return Err(Error::InvalidArgument(
                "expected uint8 images [N, 28, 28] and labels [N] with N > 0".into(),
            ));
        }
        Ok(Self::File {
            x,
            y,
            prefetch: input == Input::NpyPrefetch,
        })
    }

    fn epoch(
        &self,
        epoch: u32,
        mut update: impl FnMut((Array, Array)) -> Result<()>,
    ) -> Result<Stats> {
        let mut stats = Stats::default();
        let mut start = Instant::now();
        let mut submit = |x: Array, y: Array| -> Result<()> {
            stats.input += start.elapsed();
            stats.rows += x.shape()[0] as usize;
            update((x, y))?;
            stats.updates += 1;
            start = Instant::now();
            Ok(())
        };
        let plan = Batches::new(BATCH);
        match self {
            Self::Resident { x, y, shuffle } => {
                let plan = if *shuffle { plan.shuffle(epoch) } else { plan };
                for [x, y] in plan.iter([x, y])? {
                    submit(x, y)?;
                }
            }
            Self::File { x, y, prefetch } => {
                let batches = plan.read_npy([x, y], BATCH * (784 + 1))?;
                let mut row = 0;
                let mut consume = |[x, y]: [Array; 2]| {
                    if let Some(pos) = y.to_vec::<u8>()?.iter().position(|&v| v > 9) {
                        return Err(Error::InvalidArgument(format!(
                            "MNIST label outside 0..10 at row {}",
                            row + pos
                        )));
                    }
                    row += y.size();
                    let (x, y) = normalize(x, y);
                    submit(x, y)
                };
                if *prefetch {
                    one_ahead(batches, consume)?;
                } else {
                    for item in batches {
                        consume(item?)?;
                    }
                }
            }
        }
        Ok(stats)
    }
}

struct Options {
    run: checkpoint::Run,
    input: Input,
    dir: String,
    epochs: u32,
    asynchronous: bool,
    compiled: bool,
    cpu: bool,
}

impl Options {
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Self> {
        let mut run = checkpoint::Run::default();
        let mut dir = None;
        let mut input = None;
        let mut epochs = 10;
        let (mut asynchronous, mut compiled, mut cpu) = (false, false, false);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--input" if input.is_none() => {
                    input = Some(match args.next().as_deref() {
                        Some("shuffled") => Input::Shuffled,
                        Some("ordered") => Input::Ordered,
                        Some("npy") => Input::Npy,
                        Some("npy-prefetch") => Input::NpyPrefetch,
                        _ => {
                            return Err(Error::InvalidArgument(
                                "--input expects shuffled, ordered, npy or npy-prefetch".into(),
                            ));
                        }
                    });
                }
                "--epochs" => {
                    epochs = args
                        .next()
                        .and_then(|v| v.parse().ok())
                        .filter(|&n| n > 0)
                        .ok_or_else(|| {
                            Error::InvalidArgument("--epochs needs a positive integer".into())
                        })?
                }
                "--adam" => run.adam = true,
                "--trace" => run.trace = true,
                "--checkpoint" | "--resume" | "--export" | "--evaluate" => {
                    let path = args
                        .next()
                        .filter(|s| !s.is_empty() && !s.starts_with('-'))
                        .ok_or_else(|| Error::InvalidArgument(format!("{arg} needs a path")))?;
                    let slot = match arg.as_str() {
                        "--checkpoint" => &mut run.checkpoint,
                        "--resume" => &mut run.resume,
                        "--export" => &mut run.export,
                        _ => &mut run.evaluate,
                    };
                    if slot.replace(path.into()).is_some() {
                        return Err(Error::InvalidArgument(format!("duplicate {arg}")));
                    }
                }
                "--stop-after" if run.stop.is_none() => {
                    run.stop = Some(
                        args.next()
                            .and_then(|v| v.parse().ok())
                            .filter(|&n| n > 0)
                            .ok_or_else(|| {
                                Error::InvalidArgument(
                                    "--stop-after needs a positive update".into(),
                                )
                            })?,
                    );
                }
                "--async" => asynchronous = true,
                "--compile" => compiled = true,
                "--cpu" => cpu = true,
                _ if !arg.starts_with('-') && dir.is_none() => dir = Some(arg),
                _ => return Err(Error::InvalidArgument(format!("unexpected argument {arg}"))),
            }
        }
        Ok(Self {
            run,
            input: input.unwrap_or(Input::Shuffled),
            dir: dir.unwrap_or_else(|| "target/mnist".into()),
            epochs,
            asynchronous,
            compiled,
            cpu,
        })
    }
}

fn median(times: &mut [f64]) -> f64 {
    let offset = usize::from(times.len() > 1);
    let warm = &mut times[offset..];
    warm.sort_by(f64::total_cmp);
    (warm[(warm.len() - 1) / 2] + warm[warm.len() / 2]) / 2.
}

fn update<O: Optimizer>((model, opt): &mut (Mlp, O), (x, y): &(Array, Array)) -> Result<Array> {
    let loss_fn = |m: &Mlp| cross_entropy(&m.forward(x), y, Reduction::Mean);
    let (loss, grads) = value_and_grad(loss_fn)(model)?;
    opt.update(model, &grads)?;
    Ok(loss)
}

fn main() -> Result<()> {
    let options = Options::parse(std::env::args().skip(1))?;
    if options.cpu {
        set_default_stream(Stream::default_for(Device::cpu()));
    }
    if options.run != checkpoint::Run::default() {
        return checkpoint::run(&options);
    }
    let Options {
        input,
        dir,
        epochs,
        asynchronous,
        compiled,
        ..
    } = options;
    let train = Training::open(&dir, input)?;
    let (test_x, test_y) = load(&dir, "t10k")?;

    let lr = 0.1;
    random::seed(0);
    let mut state = (Mlp::new(&[784, 32, 32, 10]), Sgd::new(lr));
    state.1.init(&state.0); // the optimizer's state exists before the first step
    nuvec::eval(&state)?;
    // The training step, compiled with the model and the optimizer as its state.
    let step = nuvec_compile::compile_mut(update::<Sgd>);
    let device = nuvec::default_stream().device;
    let mut times = Vec::new();
    let mut accuracy = 0.0;
    for epoch in 0..epochs {
        let tic = Instant::now();
        let stats = train.epoch(epoch, |batch| {
            if compiled {
                let _loss = step(&mut state, &batch)?;
            } else {
                let _loss = update(&mut state, &batch)?;
            }
            if asynchronous {
                nuvec::async_eval(&state.0)?;
            } else {
                nuvec::eval(&state.0)?;
            }
            Ok(())
        })?;
        let predictions = state.0.forward(&test_x).argmax(1);
        let hits = predictions
            .equal(&test_y)
            .astype(DType::I32)
            .sum(..)
            .item::<i32>()?;
        accuracy = hits as f32 / test_y.size() as f32;
        let seconds = tic.elapsed().as_secs_f64();
        times.push(seconds);
        println!(
            "EPOCH epoch={epoch} input={input:?} rows={} updates={} input_seconds={:.6} correct={hits} total={} epoch_seconds={seconds:.6}",
            stats.rows,
            stats.updates,
            stats.input.as_secs_f64(),
            test_y.size()
        );
    }
    let median = median(&mut times);
    println!(
        "RESULT device={device} async={asynchronous} compiled={compiled} accuracy={accuracy:.4} epoch_seconds={median:.4}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epoch_arguments() {
        for args in [
            vec!["--epochs"],
            vec!["--epochs", "0"],
            vec!["--epochs", "bad"],
            vec!["--typo"],
            vec!["--checkpoint"],
            vec!["--resume", "--compile"],
            vec!["--export", "a", "--export", "b"],
            vec!["--stop-after", "0"],
            vec!["--input"],
            vec!["--input", "unknown"],
            vec!["--input", "ordered", "--input", "npy"],
        ] {
            assert!(Options::parse(args.into_iter().map(String::from)).is_err());
        }
        let args = Options::parse(
            ["--epochs", "2", "my-data", "--async"]
                .map(String::from)
                .into_iter(),
        )
        .unwrap();
        assert_eq!(args.dir, "my-data");
        assert_eq!(args.epochs, 2);
        assert!(args.asynchronous);
    }

    #[test]
    fn warm_median() {
        assert_eq!(median(&mut [3.]), 3.);
        assert_eq!(median(&mut [100., 4., 2.]), 3.);
        assert_eq!(median(&mut [100., 4., 2., 3.]), 3.);
    }

    #[test]
    fn invalid_columns() {
        let images = Array::from(vec![0u8; 784]).reshape([1, 28, 28]);
        for labels in [
            Array::from([0u8, 1]),
            Array::from([10u8]),
            Array::from([1i32]),
        ] {
            assert!(prepare(images.clone(), labels).is_err());
        }
        assert!(prepare(Array::from([0u8]), Array::from([0u8])).is_err());
    }

    #[test]
    fn streamed_steps() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("nuvec-mnist-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let image_path = dir.join("train-images.npy");
        let label_path = dir.join("train-labels.npy");
        let images = Array::from((0..257 * 784).map(|i| (i % 256) as u8).collect::<Vec<_>>())
            .reshape([257, 28, 28]);
        let mut labels = (0..257).map(|i| (i % 10) as u8).collect::<Vec<_>>();
        let name = dir.to_str().unwrap();
        io::save_npy(&image_path, &images)?;
        io::save_npy(&label_path, &Array::from([0u8]))?;
        assert!(Training::open(name, Input::Npy).is_err());
        io::save_npy(&label_path, &Array::from(labels.clone()))?;
        let (x, y) = prepare(images.clone(), Array::from(labels.clone()))?;
        for mode in [Input::Npy, Input::NpyPrefetch] {
            let mut expected = Batches::new(256).iter([&x, &y])?;
            let stats = Training::open(name, mode)?.epoch(0, |(a, b)| {
                let [u, v] = expected.next().unwrap();
                assert_eq!(a.to_vec::<f32>()?, u.to_vec::<f32>()?);
                assert_eq!(b.to_vec::<u32>()?, v.to_vec::<u32>()?);
                Ok(())
            })?;
            assert_eq!((stats.rows, stats.updates), (257, 2));
        }
        labels[256] = 10;
        io::save_npy(&label_path, &Array::from(labels))?;
        for mode in [Input::Npy, Input::NpyPrefetch] {
            let mut updates = 0;
            assert!(
                Training::open(name, mode)?
                    .epoch(0, |_| {
                        updates += 1;
                        Ok(())
                    })
                    .is_err()
            );
            assert_eq!(updates, 1);
        }
        let source = Training::open(name, Input::NpyPrefetch)?;
        std::fs::File::create(&label_path).unwrap();
        assert!(matches!(
            source.epoch(0, |_| panic!("truncated labels reached update")),
            Err(Error::Io(_))
        ));
        io::save_npy(&image_path, &images.astype(DType::F32))?;
        assert!(Training::open(name, Input::Npy).is_err());
        std::fs::remove_dir_all(dir).unwrap();
        Ok(())
    }

    #[test]
    fn bounded_lookahead() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let count = AtomicUsize::new(0);
        let (ready, rx) = std::sync::mpsc::channel();
        let source = (0..100).map(|i| {
            count.fetch_add(1, Ordering::SeqCst);
            if i == 1 {
                ready.send(()).unwrap();
            }
            Ok(i)
        });
        let result = one_ahead(source, |i| {
            assert_eq!(i, 0);
            rx.recv_timeout(Duration::from_secs(5)).unwrap();
            Err(Error::InvalidArgument("cancel".into()))
        });
        assert_eq!(result, Err(Error::InvalidArgument("cancel".into())));
        assert_eq!(count.load(Ordering::SeqCst), 2);
        let broken = [Ok(1), Err(Error::Io("short".into()))];
        let mut seen = Vec::new();
        let result = one_ahead(broken.into_iter(), |i| {
            seen.push(i);
            Ok(())
        });
        assert_eq!(result, Err(Error::Io("short".into())));
        assert_eq!(seen, [1]);
    }
}
