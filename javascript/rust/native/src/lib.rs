//! Node-API owns the JS boundary. Only owned buffers and Rust arrays enter a task.
use napi::{
    Env, Error, Result, Status, Task,
    bindgen_prelude::{AsyncTask, Float32Array, FnArgs, Uint32Array},
    threadsafe_function::{ThreadsafeFunction, ThreadsafeFunctionCallMode},
};
use napi_derive::napi;
use nuvec::{Array, Device, DeviceReport, with_stream};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

#[path = "../../dense.rs"]
mod dense;
mod lm;
mod speech;
use dense::{DensePlan, GELU, SKIP, SOFTMAX, SWIGLU, dense_plan};

fn error(e: impl std::fmt::Display) -> Error {
    Error::from_reason(e.to_string())
}

/// The device a model is loaded on: the GPU if there is one, unless named.
fn choose(device: Option<&str>) -> Result<Device> {
    match device {
        None => Ok(nuvec::default_device()),
        Some("gpu") => Device::from_backend(BACKEND).map_err(error),
        Some("cpu") => Ok(Device::cpu()),
        Some(other) => Err(error(format!("device must be cpu or gpu, not {other}"))),
    }
}

/// Receives the bytes downloaded so far and the bytes of all files.
type OnProgress = ThreadsafeFunction<FnArgs<(f64, f64)>, (), FnArgs<(f64, f64)>, Status, false>;

/// A checkpoint: a directory, or a repository on the Hugging Face Hub.
struct Source {
    name: String,
    revision: Option<String>,
    progress: Option<Arc<OnProgress>>,
}

impl Source {
    fn new(name: String, revision: Option<String>, progress: Option<OnProgress>) -> Self {
        Self {
            name,
            revision,
            progress: progress.map(Arc::new),
        }
    }

    /// Its directory, after downloading what the cache does not have.
    fn fetch(&mut self) -> Result<PathBuf> {
        let dir = PathBuf::from(&self.name);
        if dir.is_dir() {
            return Ok(dir);
        }
        let mut options = nuvec::lm::hub::Options::default();
        if let Some(revision) = self.revision.take() {
            options.revision = revision;
        }
        if let Some(call) = self.progress.take() {
            options.progress = Some(Arc::new(move |p| {
                let bytes = (p.done as f64, p.total as f64);
                call.call(bytes.into(), ThreadsafeFunctionCallMode::NonBlocking);
            }));
        }
        nuvec::lm::hub::download(&self.name, &options).map_err(error)
    }
}

/// The GPU backend of this platform.
const CUDA: bool = cfg!(target_os = "linux");

/// Compiled route only. Device discovery runs when the task executes.
#[napi]
pub const BACKEND: &str = if CUDA { "cuda" } else { "metal" };

/// Bytes of the arrays alive in this process.
#[napi]
pub fn active_memory() -> f64 {
    nuvec::memory::active_memory() as f64
}

/// Whether the GPU can run, and what to do if it cannot.
#[napi(object, object_from_js = false)]
pub struct Gpu {
    pub status: &'static str,
    pub action: &'static str,
    pub name: &'static str,
}

#[napi]
pub fn gpu() -> Gpu {
    let report = if CUDA {
        DeviceReport::cuda()
    } else {
        DeviceReport::metal()
    };
    Gpu {
        status: report.status.code(),
        action: report.action().unwrap_or_default(),
        name: BACKEND,
    }
}

// Compile the same planner directly into the add-on. GPU-only Node programs
// need neither a Wasm instance nor an extra CPU copy of the input tensors.
#[napi]
pub fn lower_dense(words: Uint32Array) -> Option<Uint32Array> {
    let (rows, extra) = words.as_chunks::<4>();
    if !extra.is_empty() || !(1..=65536).contains(&rows.len()) {
        return None;
    }
    let steps: Vec<_> = rows.iter().map(|row| row.map(|v| v as usize)).collect();
    let mut plan: DensePlan = [[0; 13]; 33];
    dense_plan(&steps, &mut plan)?;
    Some(
        plan[..=plan[0][0]]
            .iter()
            .flatten()
            .map(|&v| v as u32)
            .collect::<Vec<_>>()
            .into(),
    )
}

#[napi(object, object_to_js = false)]
pub struct Stage {
    pub shape: Vec<f64>,
    pub flags: f64,
    pub weights: Option<Float32Array>,
    pub eps: Option<f64>,
    pub attention: Option<Vec<f64>>,
    pub bias: Option<Float32Array>,
}

struct Layer<T> {
    weight: Option<T>,
    eps: Option<f32>,
    attention: Option<[usize; 8]>,
    bias: Option<T>,
    shape: [usize; 2],
    transpose: bool,
    flags: usize,
    skip: usize,
}

type Model = Arc<OnceLock<Vec<Layer<Array>>>>;

#[napi]
pub struct Dense {
    input: [usize; 2],
    upload: Option<Vec<Layer<Vec<f32>>>>,
    model: Option<Model>,
}

fn invalid() -> Error {
    Error::from_reason("Expected 1–32 connected dense layers within 64 MiB and 2^30 multiply-adds")
}

fn validate(stages: &[Stage]) -> Result<[usize; 2]> {
    if !(1..=32).contains(&stages.len()) {
        return Err(invalid());
    }
    let mut previous = None;
    let (mut values, mut work) = (0u64, 0u64);
    for (i, stage) in stages.iter().enumerate() {
        let [m, k, n] = stage.shape.as_slice() else {
            return Err(invalid());
        };
        if !stage
            .shape
            .iter()
            .all(|d| (1.0..=16777216.0).contains(d) && d.fract() == 0.)
            || (!(0.0..=4095.0).contains(&stage.flags)
                && stage.flags != SWIGLU as f64
                && stage.flags != SOFTMAX as f64)
            || stage.flags.fract() != 0.
        {
            return Err(invalid());
        }
        let (m, k, n) = (*m as u64, *k as u64, *n as u64);
        let flags = stage.flags as usize;
        let gated = flags == SWIGLU;
        if gated && (n % 2 != 0 || stage.eps.is_some() || stage.attention.is_some()) {
            return Err(invalid());
        }
        let skip = (flags & SKIP) >> 3;
        let gelu = flags & (GELU | GELU << 1);
        if skip > i + 1
            || flags & 512 != 0
            || (skip == 0 && flags & (4 | GELU << 1) != 0)
            || (gelu != 0
                && (stage.eps.is_some() || stage.attention.is_some() || (flags << 9) & gelu != 0))
        {
            return Err(invalid());
        }
        if skip != 0 {
            let shape = &stages[skip - 1].shape;
            if shape[0] as u64 * shape[1] as u64 != m * n {
                return Err(invalid());
            }
        }
        if let Some(fields) = &stage.attention {
            if flags == SOFTMAX
                || !matches!(fields.len(), 6 | 8)
                || !fields
                    .iter()
                    .all(|v| (0.0..=u32::MAX as f64).contains(v) && v.fract() == 0.)
            {
                return Err(invalid());
            }
            let [batch, heads, kv, keys, bits, mode] = std::array::from_fn(|j| fields[j] as u64);
            let packed = mode & 16 != 0;
            let shared = mode & 18 != 0;
            if fields.len() == 8 {
                let base = f32::from_bits(fields[7] as u32);
                if !packed
                    || k % 2 != 0
                    || !base.is_finite()
                    || base < 1.
                    || (fields[6] as u64 & 0x7fff_ffff) + keys > 1 << 24
                {
                    return Err(invalid());
                }
            }
            if stage.eps.is_some()
                || flags & 1 != 0
                || mode > 31
                || (packed && (mode & 6 != 0 || previous.is_none()))
                || batch == 0
                || kv == 0
                || heads == 0
                || keys == 0
                || !heads.is_multiple_of(kv)
                || !m.is_multiple_of(batch * heads)
                || !f32::from_bits(bits as u32).is_finite()
                || m * keys > 1 << 24
            {
                return Err(invalid());
            }
            let input = if packed {
                (m + 2 * (m / heads) * kv) * k
            } else {
                m * k
            };
            if previous.is_some_and(|size| size != input) {
                return Err(invalid());
            }
            let length = m / batch / heads;
            if CUDA && (k != n || !matches!(k, 64 | 128 | 256) || (mode & 1 != 0 && length > keys))
            {
                return Err(Error::from_reason(
                    "CUDA attention requires matching widths of 64, 128 or 256 and enough causal keys. Use CPU for other shapes.",
                ));
            }
            if previous.is_none() {
                values = m * k;
            }
            if shared {
                if (!packed && kv != heads)
                    || keys != length
                    || n != k
                    || stage.weights.is_some()
                    || stage.bias.is_some()
                {
                    return Err(invalid());
                }
            } else {
                let rows = batch * kv * keys;
                if mode & 4 != 0
                    || stage.weights.as_ref().map(|w| w.len() as u64) != Some(rows * k)
                    || stage.bias.as_ref().map(|v| v.len() as u64) != Some(rows * n)
                {
                    return Err(invalid());
                }
                values += rows * (k + n);
            }
            values += m * n + m * keys;
            work += m * keys * (k + n);
            if values > 1 << 24 || work > 1 << 30 {
                return Err(invalid());
            }
            previous = Some(m * n);
            continue;
        }
        let weight_len = if flags == SOFTMAX {
            if i + 1 != stages.len()
                || k != n
                || n > 1024
                || stage.weights.is_some()
                || stage.bias.is_some()
                || stage.eps.is_some()
            {
                return Err(invalid());
            }
            0
        } else if let Some(eps) = stage.eps {
            if k != n
                || !(eps as f32).is_normal()
                || eps < 0.
                || (flags & 1 == 0 && stage.bias.is_some())
            {
                return Err(invalid());
            }
            if CUDA && flags & 1 != 0 {
                return Err(Error::from_reason(
                    "LayerNorm requires CPU or Metal in Node.js",
                ));
            }
            n
        } else {
            k * n
        };
        if previous.is_none() {
            values = m * k;
        }
        if previous.is_some_and(|size| size != m * k)
            || stage
                .weights
                .as_ref()
                .map_or(flags != SOFTMAX && stage.eps.is_none(), |v| {
                    v.len() as u64 != weight_len
                })
            || stage
                .bias
                .as_ref()
                .is_some_and(|bias| bias.len() as u64 != n)
        {
            return Err(invalid());
        }
        values += weight_len + m * n + if stage.bias.is_some() { n } else { 0 };
        if values > 1 << 24 {
            return Err(invalid());
        }
        // Both matrix areas are now bounded, so the product fits in u64.
        work += if flags == SOFTMAX || stage.eps.is_some() {
            m * n
        } else {
            m * k * n
        };
        if work > 1 << 30 {
            return Err(invalid());
        }
        previous = Some(if gated { m * n / 2 } else { m * n });
    }
    Ok([stages[0].shape[0] as usize, stages[0].shape[1] as usize])
}

#[napi]
impl Dense {
    #[napi(constructor)]
    pub fn new(stages: Vec<Stage>) -> Result<Self> {
        let input = validate(&stages)?;
        let upload = stages
            .into_iter()
            .map(|stage| Layer {
                shape: [stage.shape[1] as usize, stage.shape[2] as usize],
                weight: stage.weights.map(|w| w.to_vec()),
                eps: stage.eps.map(|eps| eps as f32),
                attention: stage.attention.map(|a| {
                    std::array::from_fn(|i| a.get(i).copied().unwrap_or_default() as usize)
                }),
                bias: stage.bias.map(|v| v.to_vec()),
                transpose: stage.flags as usize & 1 != 0,
                flags: stage.flags as usize,
                skip: (stage.flags as usize & SKIP) >> 3,
            })
            .collect();
        Ok(Self {
            input,
            upload: Some(upload),
            model: Some(Arc::default()),
        })
    }

    #[napi]
    pub fn run(&mut self, x: Float32Array) -> Result<AsyncTask<Inference>> {
        Ok(AsyncTask::new(self.task(x, None)?))
    }

    #[napi]
    pub fn dispose(&mut self) {
        self.model = None;
        self.upload = None;
    }
}

impl Dense {
    fn task(&mut self, x: Float32Array, cache: Option<(SharedCache, i32)>) -> Result<Inference> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| Error::from_reason("Disposed dense model"))?;
        if x.is_empty()
            || x.len() > 1 << 24
            || !x.len().is_multiple_of(self.input[1])
            || (cache.is_none() && x.len() != self.input[0] * self.input[1])
        {
            return Err(invalid());
        }
        if self.upload.is_none() && model.get().is_none() {
            return Err(Error::from_reason("Model is not ready"));
        }
        Ok(Inference {
            cache,
            input: self.input,
            x: x.to_vec(),
            upload: self.upload.take(),
            model: model.clone(),
        })
    }
}

type SharedCache = Arc<Mutex<nuvec_nn::AttentionCache>>;

pub struct Inference {
    cache: Option<(SharedCache, i32)>,
    input: [usize; 2],
    x: Vec<f32>,
    upload: Option<Vec<Layer<Vec<f32>>>>,
    model: Model,
}

impl Layer<Vec<f32>> {
    fn prepare(self) -> Layer<Array> {
        let [k, n] = self.shape;
        let weight = self.weight.map(|w| {
            if let Some([b, _, h, l, ..]) = self.attention {
                Array::from_slice(&w, [b, h, l, k])
            } else if self.eps.is_some() {
                Array::from_slice(&w, [n])
            } else if self.transpose {
                let t = Array::from_slice(&w, [n, k]).t();
                // The CUDA product requires a dense right operand. Pack it once.
                if CUDA { t.contiguous() } else { t }
            } else {
                Array::from_slice(&w, [k, n])
            }
        });
        Layer {
            weight,
            eps: self.eps,
            attention: self.attention,
            bias: self.bias.map(|v| {
                if let Some([b, _, h, l, ..]) = self.attention {
                    Array::from_slice(&v, [b, h, l, n])
                } else {
                    Array::from_slice(&v, [n])
                }
            }),
            shape: self.shape,
            transpose: self.transpose,
            flags: self.flags,
            skip: self.skip,
        }
    }
}

impl Task for Inference {
    type Output = Vec<f32>;
    type JsValue = Float32Array;

    fn compute(&mut self) -> Result<Self::Output> {
        let device =
            Device::from_backend(BACKEND).map_err(|e| Error::from_reason(e.to_string()))?;
        with_stream(device, || {
            if let Some(upload) = self.upload.take() {
                self.model
                    .set(upload.into_iter().map(Layer::prepare).collect())
                    .map_err(|_| invalid())?;
            }
            let rows = self.x.len() / self.input[1];
            let layers = self.model.get().ok_or_else(invalid)?;
            let mut cache = if let Some((cache, start)) = &self.cache {
                let mut cache = cache.lock().map_err(|_| invalid())?;
                // RMSNorm feeds QKV, but skip slot one still names the raw input.
                let norm = usize::from(layers[0].eps.is_some());
                let stages = &layers[norm..];
                let [projection, attention, tail @ ..] = stages else {
                    return Err(invalid());
                };
                if projection.eps.is_some()
                    || projection.attention.is_some()
                    || projection.flags != 0
                    || attention.flags != 0
                {
                    return Err(invalid());
                }
                let Some([batch, heads, kv, original, _, mode, pos, _]) = attention.attention
                else {
                    return Err(invalid());
                };
                match (mode, tail) {
                    (17, []) => {}
                    (25, [out, rest @ ..])
                        if matches!(out.flags, 1 | 9)
                            && out.eps.is_none()
                            && out.attention.is_none()
                            && out.shape[0] == heads * attention.shape[0] =>
                    {
                        if !rest.is_empty() {
                            let [rms, gate, down] = rest else {
                                return Err(invalid());
                            };
                            let width = out.shape[1];
                            // The second skip must read the sum before post-attention RMSNorm.
                            if out.flags != 9
                                || rms.flags != 0
                                || rms.eps.is_none()
                                || rms.shape[0] != width
                                || gate.flags != SWIGLU
                                || gate.shape[0] != width
                                || down.flags != 1 + ((norm + 4) << 3)
                                || down.attention.is_some()
                                || down.eps.is_some()
                                || down.shape != [gate.shape[1] / 2, width]
                            {
                                return Err(invalid());
                            }
                        }
                    }
                    _ => return Err(invalid()),
                }
                let n = rows / batch;
                if !rows.is_multiple_of(batch)
                    || layers[0].flags != 0
                    || self.input != [batch * original, projection.shape[0]]
                    || pos & 0x7fff_ffff != 0
                    || *start < 0
                    || *start > cache.len()
                    || n > (cache.capacity() - *start) as usize
                    || batch * kv * attention.shape[0] > (1 << 23) / cache.capacity() as usize
                {
                    return Err(invalid());
                }
                // Prepared matrices are independent of token count. Charge the current
                // rows and live prefix before rolling back any committed keys.
                let live = *start as usize + n;
                if rows * heads > (1 << 24) / live {
                    return Err(invalid());
                }
                let mut values = self.x.len() + rows * heads * (attention.shape[0] + n);
                let mut work = 2 * rows * heads * live * attention.shape[0];
                for layer in layers.iter().filter(|l| l.attention.is_none()) {
                    let [k, width] = layer.shape;
                    let coefficients = if layer.eps.is_some() {
                        width
                    } else {
                        k * width
                    };
                    values += coefficients + (rows + usize::from(layer.bias.is_some())) * width;
                    work += rows * coefficients;
                }
                if values > 1 << 24 || work > 1 << 30 {
                    return Err(invalid());
                }
                cache.truncate(*start).map_err(|_| invalid())?;
                Some(cache)
            } else {
                None
            };
            let mut x = Array::from_slice(&self.x, [rows, self.input[1]]);
            let retained = layers.iter().map(|l| l.skip).max().unwrap_or(0);
            let mut inputs = Vec::with_capacity(retained);
            for layer in layers {
                let k = layer.shape[0];
                if x.shape()[1] as usize != k {
                    x = x.reshape([x.size() / k, k]);
                }
                if inputs.len() < retained {
                    inputs.push(x.clone());
                }
                x = if layer.flags == SOFTMAX {
                    x.softmax(-1)
                } else if let Some([batch, heads, kv, _, bits, mode, position, base]) =
                    layer.attention
                {
                    let packed = mode & 16 != 0;
                    let stride = if packed { heads + 2 * kv } else { heads };
                    let len = x.size() / k / batch / stride;
                    let rows = batch * len * heads;
                    let to_heads = |tokens: &Array, heads: usize| {
                        tokens
                            .reshape([batch, len, heads, k])
                            .transpose([0, 2, 1, 3])
                    };
                    let (q, key, value);
                    let (key, value) = if packed {
                        let parts = x
                            .reshape([batch * len, stride * k])
                            .split_at(&[(heads * k) as i32, ((heads + kv) * k) as i32], 1);
                        let offset = (base != 0).then(|| {
                            Array::from(
                                cache
                                    .as_ref()
                                    .map_or((position & 0x7fff_ffff) as i32, |c| c.len()),
                            )
                        });
                        let rotate = |head: Array| match &offset {
                            None => head,
                            Some(offset) => nuvec::fast::rope(
                                &head,
                                k as i32,
                                position >> 31 != 0,
                                Some(f32::from_bits(base as u32)),
                                1.,
                                offset,
                                None,
                            ),
                        };
                        q = rotate(to_heads(&parts[0], heads));
                        key = rotate(to_heads(&parts[1], kv));
                        value = to_heads(&parts[2], kv);
                        (&key, &value)
                    } else {
                        q = if mode & 4 != 0 {
                            to_heads(&x, heads)
                        } else {
                            x.reshape([batch, heads, len, k])
                        };
                        (
                            layer.weight.as_ref().unwrap_or(&q),
                            layer.bias.as_ref().unwrap_or(&q),
                        )
                    };
                    let y = if let Some(cache) = cache.as_mut() {
                        cache
                            .attend(&q, key, value)
                            .map_err(|e| Error::from_reason(e.to_string()))?
                    } else {
                        let options = if mode & 1 != 0 {
                            nuvec::fast::AttentionOptions::causal()
                        } else {
                            Default::default()
                        };
                        nuvec::fast::scaled_dot_product_attention(
                            &q,
                            key,
                            value,
                            f32::from_bits(bits as u32),
                            &options,
                        )
                    };
                    let ordered = if mode & 8 != 0 {
                        y.transpose([0, 2, 1, 3])
                    } else {
                        y
                    };
                    ordered.reshape([rows, layer.shape[1]])
                } else if let Some(eps) = layer.eps {
                    if layer.transpose {
                        nuvec::fast::layer_norm(&x, layer.weight.as_ref(), layer.bias.as_ref(), eps)
                    } else {
                        nuvec::fast::rms_norm(&x, layer.weight.as_ref(), eps)
                    }
                } else {
                    let weight = layer.weight.as_ref().ok_or_else(invalid)?;
                    match &layer.bias {
                        Some(b) if !CUDA => b.addmm(&x, weight, 1., 1.),
                        Some(b) => x.matmul(weight).add(b),
                        None => x.matmul(weight),
                    }
                };
                if layer.flags == SWIGLU {
                    let parts = x.split(2, 1);
                    x = nuvec_nn::swiglu(&parts[0], &parts[1]);
                }
                if layer.skip != 0 {
                    if layer.flags & (GELU << 1) != 0 {
                        x = nuvec_nn::gelu(&x);
                    } else if layer.flags & 4 != 0 {
                        x = x.maximum(0.0);
                    }
                    let source = inputs.get(layer.skip - 1).ok_or_else(invalid)?;
                    x = x.add(source.reshape(x.shape()));
                }
                if layer.flags & GELU != 0 {
                    x = nuvec_nn::gelu(&x);
                } else if layer.flags & 2 != 0 {
                    x = x.maximum(0.0);
                }
            }
            x.to_vec::<f32>()
                .map_err(|e| Error::from_reason(e.to_string()))
        })
    }

    fn resolve(&mut self, _: Env, output: Self::Output) -> Result<Self::JsValue> {
        Ok(output.into())
    }
}

/// A layer owns its device buffers. The task retains them if the JS scope ends.
#[napi]
pub struct Cache(SharedCache);

#[napi]
impl Cache {
    #[napi(constructor)]
    pub fn new(capacity: i32) -> Result<Self> {
        let cache = nuvec_nn::AttentionCache::new(capacity).map_err(|_| invalid())?;
        Ok(Self(Arc::new(Mutex::new(cache))))
    }

    #[napi]
    pub fn project(
        &self,
        start: i32,
        model: &mut Dense,
        x: Float32Array,
    ) -> Result<AsyncTask<Inference>> {
        Ok(AsyncTask::new(
            model.task(x, Some((self.0.clone(), start)))?,
        ))
    }

    #[napi]
    pub fn attend(
        &self,
        start: i32,
        dims: Vec<u32>,
        q: Float32Array,
        k: Float32Array,
        v: Float32Array,
    ) -> Result<AsyncTask<Append>> {
        let [b, h, kv, n, d]: [u32; 5] = dims.try_into().map_err(|_| invalid())?;
        let cache = self.0.try_lock().map_err(|_| invalid())?;
        let capacity = cache.capacity() as u32;
        let elements = |heads: u32, tokens: u32| {
            b.checked_mul(heads)?
                .checked_mul(d)?
                .checked_mul(tokens)
                .map(|x| x as usize)
        };
        if [b, h, kv, n, d].contains(&0)
            || !h.is_multiple_of(kv)
            || start < 0
            || start > cache.len()
            || n > capacity - start as u32
            || elements(h, n) != Some(q.len())
            || q.len() > 1 << 24
            || elements(kv, n) != Some(k.len())
            || k.len() != v.len()
            || elements(kv, capacity).is_none_or(|x| x > 1 << 23)
        {
            return Err(invalid());
        }
        Ok(AsyncTask::new(Append {
            cache: self.0.clone(),
            start,
            dims: [b, h, kv, n, d].map(|x| x as usize),
            inputs: [q, k, v].map(|x| x.to_vec()),
        }))
    }
}

pub struct Append {
    cache: SharedCache,
    start: i32,
    dims: [usize; 5],
    inputs: [Vec<f32>; 3],
}

impl Task for Append {
    type Output = Vec<f32>;
    type JsValue = Float32Array;

    fn compute(&mut self) -> Result<Self::Output> {
        let device =
            Device::from_backend(BACKEND).map_err(|e| Error::from_reason(e.to_string()))?;
        let mut cache = self.cache.lock().map_err(|_| invalid())?;
        let [b, h, kv, n, d] = self.dims;
        let [q, k, v] = &self.inputs;
        with_stream(device, || {
            cache.truncate(self.start)?;
            cache
                .attend(
                    &Array::from_slice(q, [b, h, n, d]),
                    &Array::from_slice(k, [b, kv, n, d]),
                    &Array::from_slice(v, [b, kv, n, d]),
                )?
                .to_vec::<f32>()
        })
        .map_err(|e| Error::from_reason(e.to_string()))
    }

    fn resolve(&mut self, _: Env, output: Self::Output) -> Result<Self::JsValue> {
        Ok(output.into())
    }
}
