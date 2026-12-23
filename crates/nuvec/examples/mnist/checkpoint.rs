use super::*;
use nuvec::nn::optim::Adam;
use nuvec::{LoadMode, Tree};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

const LIMIT: u64 = 16 << 20;
const RATE: f32 = 0.001;
type Metadata = BTreeMap<String, String>;

#[derive(Default, PartialEq)]
pub(super) struct Run {
    pub adam: bool,
    pub trace: bool,
    pub checkpoint: Option<PathBuf>,
    pub resume: Option<PathBuf>,
    pub export: Option<PathBuf>,
    pub evaluate: Option<PathBuf>,
    pub stop: Option<u64>,
}

fn invalid(message: impl ToString) -> Error {
    Error::InvalidArgument(message.to_string())
}

fn read(path: &Path) -> Result<Vec<u8>> {
    let file = File::open(path).map_err(invalid)?;
    let info = file.metadata().map_err(invalid)?;
    if !info.is_file() || info.len() > LIMIT {
        return Err(invalid("expected a regular file up to 16 MiB"));
    }
    let mut bytes = Vec::with_capacity(info.len() as usize);
    file.take(LIMIT + 1)
        .read_to_end(&mut bytes)
        .map_err(invalid)?;
    if bytes.len() as u64 > LIMIT {
        return Err(invalid("file exceeds 16 MiB"));
    }
    Ok(bytes)
}

fn replace(
    path: &Path,
    bytes: &[u8],
    commit: impl FnOnce(&Path, &Path) -> std::io::Result<()>,
) -> Result<()> {
    let mut name = path
        .file_name()
        .ok_or_else(|| invalid("missing output name"))?
        .to_owned();
    name.push(format!(".{}.tmp", std::process::id()));
    let tmp = path.with_file_name(name);
    let mut file = File::create_new(&tmp).map_err(invalid)?;
    let result = (|| {
        file.write_all(bytes).map_err(invalid)?;
        file.sync_all().map_err(invalid)?;
        drop(file);
        if read(&tmp)? != bytes {
            return Err(invalid("incomplete checkpoint write"));
        }
        commit(&tmp, path).map_err(invalid)
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

fn save(path: &Path, tree: &impl Tree, metadata: Metadata) -> Result<()> {
    let flat = tree.flatten();
    let tensors = flat
        .iter()
        .map(|(k, v)| (k.as_str(), v))
        .collect::<Vec<_>>();
    let fields = metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect::<Vec<_>>();
    let bytes = io::encode_safetensors(&tensors, &fields)?;
    replace(path, &bytes, |a, b| fs::rename(a, b))
}

fn restore(file: io::SafeTensors, tree: &mut impl Tree, expected: &Metadata) -> Result<()> {
    if file.metadata != *expected {
        return Err(invalid(
            "incompatible MNIST checkpoint settings, cursor or dataset",
        ));
    }
    for (name, tensor) in tree.flatten() {
        if !file
            .tensors
            .get(&name)
            .is_some_and(|t| t.dtype() == tensor.dtype() && t.shape() == tensor.shape())
        {
            return Err(invalid(format!("incompatible tensor {name}")));
        }
    }
    tree.load_flat(file.tensors, LoadMode::Strict)
}

fn hex(hash: Sha256) -> String {
    use std::fmt::Write;
    let mut output = String::new();
    for byte in hash.finalize() {
        write!(output, "{byte:02x}").unwrap();
    }
    output
}

fn validate(model: &Mlp, test: &(Array, Array)) -> Result<()> {
    let classes = model
        .forward(&test.0)
        .argmax(1)
        .astype(DType::U8)
        .to_vec::<u8>()?;
    let labels = test.1.astype(DType::U8).to_vec::<u8>()?;
    let hits = classes.iter().zip(&labels).filter(|(a, b)| a == b).count();
    println!(
        "VALIDATE correct={hits} total={} predictions={}",
        classes.len(),
        hex(Sha256::new().chain_update(classes))
    );
    Ok(())
}

pub(super) fn run(options: &Options) -> Result<()> {
    let start = Instant::now();
    let run = &options.run;
    if options.input != Input::Shuffled || options.asynchronous {
        return Err(invalid("use synchronous shuffled inputs with Adam"));
    }
    random::seed(0);
    let mut model = Mlp::new(&[784, 32, 32, 10]);
    if let Some(path) = &run.evaluate {
        if run.adam
            || run.trace
            || run.stop.is_some()
            || run.export.is_some()
            || run.checkpoint.is_some()
            || run.resume.is_some()
            || options.compiled
        {
            return Err(invalid("--evaluate takes only the dataset and device"));
        }
        restore(
            io::decode_safetensors(&read(path)?)?,
            &mut model,
            &Metadata::new(),
        )?;
        return validate(&model, &load(&options.dir, "t10k")?);
    }
    if run.stop.is_some() && run.checkpoint.is_none() {
        return Err(invalid("--stop-after requires --checkpoint"));
    }
    let output = |path: &PathBuf| -> Result<PathBuf> {
        if path.exists() {
            return path.canonicalize().map_err(invalid);
        }
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        Ok(parent.canonicalize().map_err(invalid)?.join(
            path.file_name()
                .ok_or_else(|| invalid("missing output name"))?,
        ))
    };
    let checkpoint = run.checkpoint.as_ref().map(output).transpose()?;
    let export = run.export.as_ref().map(output).transpose()?;
    if export.is_some()
        && (export == checkpoint || export == run.resume.as_ref().map(output).transpose()?)
    {
        return Err(invalid("use separate checkpoint and export paths"));
    }
    let mut digest = Sha256::new();
    let mut split = |prefix: &str| {
        let mut column = |suffix: &str| {
            let path = Path::new(&options.dir).join(format!("{prefix}-{suffix}"));
            let input = path.canonicalize().map_err(invalid)?;
            if [checkpoint.as_ref(), export.as_ref()].contains(&Some(&input)) {
                return Err(invalid("cannot replace dataset files"));
            }
            let bytes = fs::read(path).map_err(invalid)?;
            digest.update(&bytes);
            io::parse_idx(&bytes)
        };
        prepare(column("images-idx3-ubyte")?, column("labels-idx1-ubyte")?)
    };
    let (x, y) = split("train")?;
    let test = split("t10k")?;
    let dataset = hex(digest);
    let batches = (y.size() as u64).div_ceil(BATCH as u64);
    let target = batches * u64::from(options.epochs);
    let end = run.stop.unwrap_or(target);
    if end > target {
        return Err(invalid("--stop-after exceeds the --epochs target"));
    }
    let device = nuvec::default_stream().device;
    let metadata = |step: u64| {
        Metadata::from([
            ("format".into(), "mnist-adam-bias-corrected-v1".into()),
            ("dataset".into(), dataset.clone()),
            ("device".into(), device.to_string()),
            ("compiled".into(), options.compiled.to_string()),
            ("batch_size".into(), BATCH.to_string()),
            ("learning_rate".into(), RATE.to_string()),
            ("updates".into(), step.to_string()),
            ("epoch".into(), (step / batches).to_string()),
            ("shuffle_seed".into(), (step / batches).to_string()),
            ("next_batch".into(), (step % batches).to_string()),
        ])
    };
    let mut state = (model, Adam::new(RATE).bias_correction());
    state.1.init(&state.0);
    let mut done = 0;
    if let Some(path) = &run.resume {
        let tic = Instant::now();
        let file = io::decode_safetensors(&read(path)?)?;
        done = file
            .tensors
            .get("1.step")
            .ok_or_else(|| invalid("missing Adam step"))?
            .item::<u64>()?;
        if done == 0
            || file
                .tensors
                .get("1.learning_rate")
                .ok_or_else(|| invalid("missing Adam rate"))?
                .item::<f32>()?
                != RATE
        {
            return Err(invalid("invalid Adam step or learning rate"));
        }
        if done >= end {
            return Err(invalid("target must advance the checkpoint"));
        }
        restore(file, &mut state, &metadata(done))?;
        nuvec::eval(&state)?;
        println!(
            "RESUME updates={done} restore_ms={:.3}",
            tic.elapsed().as_secs_f64() * 1000.
        );
    } else {
        nuvec::eval(&state)?;
    }
    let step = nuvec_compile::compile_mut(update::<Adam>);
    println!(
        "START device={device} compiled={} startup_ms={:.3}",
        options.compiled,
        start.elapsed().as_secs_f64() * 1000.
    );
    while done < end {
        let tic = Instant::now();
        let epoch = (done / batches) as u32;
        let skip = (done % batches) as usize;
        let plan = Batches::new(BATCH).shuffle(epoch);
        let mut advance = |batch, rows: Option<Array>| -> Result<bool> {
            let loss = if options.compiled {
                step(&mut state, &batch)?
            } else {
                update(&mut state, &batch)?
            };
            nuvec::eval(&state)?;
            done += 1;
            if let Some(indices) = rows {
                println!(
                    "STEP {done} {:08x} {:?}",
                    loss.item::<f32>()?.to_bits(),
                    indices.to_vec::<u32>()?
                );
            }
            Ok(done == end)
        };
        if run.trace {
            let ids = Array::from((0..y.size() as u32).collect::<Vec<_>>());
            for [a, b, rows] in plan.iter([&x, &y, &ids])?.skip(skip) {
                if advance((a, b), Some(rows))? {
                    break;
                }
            }
        } else {
            for [a, b] in plan.iter([&x, &y])?.skip(skip) {
                if advance((a, b), None)? {
                    break;
                }
            }
        }
        validate(&state.0, &test)?;
        println!(
            "EPOCH epoch={epoch} updates={done} epoch_seconds={:.6}",
            tic.elapsed().as_secs_f64()
        );
    }
    if let Some(path) = &run.checkpoint {
        let tic = Instant::now();
        save(path, &state, metadata(done))?;
        println!(
            "SAVE updates={done} save_ms={:.3}",
            tic.elapsed().as_secs_f64() * 1000.
        );
    }
    if let Some(path) = &run.export {
        // On a case-insensitive volume two new names may resolve to the same file.
        if run.checkpoint.is_some()
            && run.checkpoint.as_ref().map(output).transpose()? == Some(output(path)?)
        {
            return Err(invalid("use separate checkpoint and export paths"));
        }
        save(path, &state.0, Metadata::new())?;
    }
    Ok(())
}

#[test]
fn interrupted_save_keeps_previous_generation() {
    let dir = std::env::temp_dir().join(format!("mnist-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let path = dir.join("checkpoint");
    fs::write(&path, b"previous").unwrap();
    assert!(
        replace(&path, b"next", |_, _| Err(std::io::Error::other(
            "interrupted"
        )))
        .is_err()
    );
    assert_eq!(read(&path).unwrap(), b"previous");
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
    replace(&path, b"next", |a, b| fs::rename(a, b)).unwrap();
    assert_eq!(read(&path).unwrap(), b"next");
    fs::remove_file(path).unwrap();
    fs::remove_dir(dir).unwrap();
}
