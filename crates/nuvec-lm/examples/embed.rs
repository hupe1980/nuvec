//! Rank local passages with Qwen3-Embedding-0.6B. One UTF-8 line per text,
//! query first. Output is a zero-based passage index and cosine similarity.
//! See the language model guide for the exact checkpoint revision.

use nuvec::{Array, DType, Device, Error, Result};
use nuvec_lm::{Config, Model, Tokenizer};
use nuvec_nn::Module;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    env,
    fs::File,
    io::{self, BufRead, Read},
    path::Path,
};

const PREFIX: &str =
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ";
const MAX_BYTES: usize = 16 * 1024;
const USAGE: &str =
    "usage: embed DIR [cpu|metal] < texts.txt (query, then 1–32 passages, one per line)";

fn invalid(reason: &str) -> Error {
    Error::InvalidArgument(reason.into())
}

fn read_texts(mut reader: impl BufRead) -> Result<Vec<String>> {
    let mut texts = Vec::new();
    loop {
        let mut line = String::new();
        if reader
            .by_ref()
            .take((MAX_BYTES + 2) as u64)
            .read_line(&mut line)
            .map_err(|_| invalid("expected UTF-8 text"))?
            == 0
        {
            break;
        }
        if texts.len() == 33 {
            return Err(invalid("expected at most 32 passages"));
        }
        if line.ends_with('\n') {
            line.pop();
            if line.ends_with('\r') {
                line.pop();
            }
        }
        if line.len() > MAX_BYTES || line.trim().is_empty() {
            return Err(invalid("each text must be nonblank and at most 16 KiB"));
        }
        texts.push(line);
    }
    if texts.len() < 2 {
        return Err(invalid(USAGE));
    }
    Ok(texts)
}

fn encode(tok: &Tokenizer, text: &str, query: bool) -> Result<Vec<u32>> {
    let ids = if query {
        tok.encode(&format!("{PREFIX}{text}"))
    } else {
        tok.encode(text)
    };
    if !(1..=512).contains(&ids.len()) {
        return Err(invalid(
            "shorten the text to 512 tokens including instructions and special tokens",
        ));
    }
    Ok(ids)
}

// Revision 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3. Pin the sidecars
// as well as weights so a different tokenizer cannot silently change pooling.
fn matches(bytes: &[u8], digest: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == digest
}

fn read_asset(path: &Path, len: usize, digest: &str) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)
        .and_then(|f| f.take((len + 1) as u64).read_to_end(&mut bytes))
        .map_err(|_| invalid("cannot read the local checkpoint"))?;
    if bytes.len() != len || !matches(&bytes, digest) {
        return Err(invalid(
            "unexpected checkpoint file, check the Qwen3-Embedding-0.6B revision",
        ));
    }
    Ok(bytes)
}

fn tokenizer(dir: &Path) -> Result<Tokenizer> {
    let bytes = read_asset(
        &dir.join("tokenizer.json"),
        11_423_705,
        "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a",
    )?;
    Tokenizer::from_json(&nuvec::io::json::parse(&bytes)?)
}

fn model(dir: &Path) -> Result<Model> {
    let bytes = read_asset(
        &dir.join("config.json"),
        727,
        "b5bf1f51fc45be473a54718cef92448d90a1be001bf9b9a44b8c7f10a19feaa9",
    )?;
    let config = Config::from_json(&nuvec::io::json::parse(&bytes)?)?;
    let path = dir.join("model.safetensors");
    // Reject different names, duplicates and shapes before allocating a snapshot.
    let mut header = [0; 33_392];
    File::open(&path)
        .and_then(|mut f| f.read_exact(&mut header))
        .map_err(|_| invalid("missing or truncated model.safetensors"))?;
    if !matches(
        &header,
        "1ff013283b0190994f5557f04301841482bcba6c006dd557fcb15563d4f1768b",
    ) {
        return Err(invalid(
            "unexpected tensor header, check the checkpoint revision",
        ));
    }
    let file = nuvec::io::load_safetensors_checked(path, 1_191_586_416, |data| {
        matches(
            data,
            "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd",
        )
    })?;
    let mut weights: BTreeMap<_, _> = file
        .tensors
        .into_iter()
        .map(|(key, value)| (format!("model.{key}"), value))
        .collect();
    if nuvec::default_stream().device == Device::cpu() {
        // Widen once so each passage uses the native f32 matrix product.
        for value in weights.values_mut() {
            *value = value.astype(DType::F32);
            value.eval()?;
        }
    }
    let mut model = Model::new(&config, &|_| None)?;
    model.load_weights(weights)?;
    model.train(false);
    Ok(model)
}

fn normalize(mut v: Vec<f32>) -> Result<Vec<f32>> {
    let norm = dot(&v, &v).sqrt();
    if norm == 0. || !norm.is_finite() {
        return Err(invalid("expected a finite nonzero embedding"));
    }
    for x in &mut v {
        *x /= norm;
    }
    Ok(v)
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn embed(model: &Model, ids: &[u32]) -> Result<Vec<f32>> {
    let tokens = Array::from_slice(ids, [1, ids.len()]);
    let hidden = model.forward_hidden_uncached(&tokens);
    normalize(hidden.i((0, -1, ..)).astype(DType::F32).to_vec::<f32>()?)
}

fn rank(model: &Model, inputs: &[Vec<u32>]) -> Result<Vec<(usize, f32)>> {
    let query = embed(model, &inputs[0])?;
    let mut scores = Vec::new();
    for (index, ids) in inputs[1..].iter().enumerate() {
        scores.push((index, dot(&query, &embed(model, ids)?)));
    }
    scores.sort_by(|a, b| b.1.total_cmp(&a.1));
    Ok(scores)
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let path = args.next().ok_or_else(|| invalid(USAGE))?;
    let device = match args.next().as_deref() {
        None => Device::cpu(),
        Some(name) if name == "cpu" => Device::cpu(),
        Some(name) if name == "metal" => Device::from_backend("metal")?,
        _ => return Err(invalid(USAGE)),
    };
    if args.next().is_some() {
        return Err(invalid(USAGE));
    }
    let texts = read_texts(io::stdin().lock())?;
    let dir = Path::new(&path);
    let tok = tokenizer(dir)?;
    let inputs = texts
        .iter()
        .enumerate()
        .map(|(i, s)| encode(&tok, s, i == 0))
        .collect::<Result<Vec<_>>>()?;
    let scores = nuvec::with_stream(device, || rank(&model(dir)?, &inputs))?;
    for (index, score) in scores {
        println!("{index}\t{score}");
    }
    Ok(())
}

#[cfg(test)]
#[path = "embed/tests.rs"]
mod tests;
