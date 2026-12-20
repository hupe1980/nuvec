//! Node-API owns the JS boundary. Only owned buffers and Rust arrays enter a task.
use napi::{
    Env, Error, Result, Task,
    bindgen_prelude::{AsyncTask, Float32Array},
};
use napi_derive::napi;
use nuvec::{Array, Device, with_stream};
use std::sync::{Arc, OnceLock};

#[path = "../../dense.rs"]
mod dense;
use dense::{DensePlan, GELU, SKIP, dense_plan};

/// Compiled route only. Device discovery runs when the task executes.
#[napi]
pub const BACKEND: &str = if cfg!(feature = "cuda") {
    "cuda"
} else {
    "metal"
};

// Compile the same planner directly into the add-on. GPU-only Node programs
// need neither a Wasm instance nor an extra CPU copy of the input tensors.
#[napi]
pub fn lower_dense(steps: Vec<Vec<u32>>) -> Option<Vec<u32>> {
    if steps.len() > 65536 {
        return None;
    }
    let steps = steps
        .into_iter()
        .map(|row| {
            let row: [u32; 4] = row.try_into().ok()?;
            Some(row.map(|v| v as usize))
        })
        .collect::<Option<Vec<_>>>()?;
    let mut plan: DensePlan = [[0; 13]; 33];
    dense_plan(&steps, &mut plan)?;
    Some(
        plan[..=plan[0][0]]
            .iter()
            .flatten()
            .map(|&v| v as u32)
            .collect(),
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
    attention: Option<[usize; 6]>,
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
            || !(0.0..=4095.0).contains(&stage.flags)
            || stage.flags.fract() != 0.
        {
            return Err(invalid());
        }
        let (m, k, n) = (*m as u64, *k as u64, *n as u64);
        let flags = stage.flags as usize;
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
            if fields.len() != 6
                || !fields
                    .iter()
                    .all(|v| (0.0..=u32::MAX as f64).contains(v) && v.fract() == 0.)
            {
                return Err(invalid());
            }
            let [batch, heads, kv, keys, bits, mode] = std::array::from_fn(|j| fields[j] as u64);
            let packed = mode & 16 != 0;
            let shared = mode & 18 != 0;
            let input = m * k * if packed { 3 } else { 1 };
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
                || previous.is_some_and(|size| size != input)
            {
                return Err(invalid());
            }
            let length = m / batch / heads;
            if cfg!(feature = "cuda")
                && (k != n || !matches!(k, 64 | 128 | 256) || (mode & 1 != 0 && length > keys))
            {
                return Err(Error::from_reason(
                    "CUDA attention requires matching widths of 64, 128 or 256 and enough causal keys. Use CPU for other shapes.",
                ));
            }
            if previous.is_none() {
                values = m * k;
            }
            if shared {
                if kv != heads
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
        let weight_len = if let Some(eps) = stage.eps {
            if k != n
                || !(eps as f32).is_normal()
                || eps < 0.
                || (flags & 1 == 0 && stage.bias.is_some())
            {
                return Err(invalid());
            }
            if cfg!(feature = "cuda") && flags & 1 != 0 {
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
                .map_or(stage.eps.is_none(), |v| v.len() as u64 != weight_len)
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
        work += if stage.eps.is_some() {
            m * n
        } else {
            m * k * n
        };
        if work > 1 << 30 {
            return Err(invalid());
        }
        previous = Some(m * n);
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
                attention: stage
                    .attention
                    .map(|a| std::array::from_fn(|i| a[i] as usize)),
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
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| Error::from_reason("Disposed dense model"))?;
        if x.len() != self.input[0] * self.input[1] {
            return Err(invalid());
        }
        if self.upload.is_none() && model.get().is_none() {
            return Err(Error::from_reason("Model is not ready"));
        }
        Ok(AsyncTask::new(Inference {
            input: self.input,
            x: x.to_vec(),
            upload: self.upload.take(),
            model: model.clone(),
        }))
    }

    #[napi]
    pub fn dispose(&mut self) {
        self.model = None;
        self.upload = None;
    }
}

pub struct Inference {
    input: [usize; 2],
    x: Vec<f32>,
    upload: Option<Vec<Layer<Vec<f32>>>>,
    model: Model,
}

impl Layer<Vec<f32>> {
    fn prepare(self) -> Layer<Array> {
        let [k, n] = self.shape;
        let weight = self.weight.map(|w| {
            if let Some([b, _, h, l, _, _]) = self.attention {
                Array::from_slice(&w, [b, h, l, k])
            } else if self.eps.is_some() {
                Array::from_slice(&w, [n])
            } else if self.transpose {
                let t = Array::from_slice(&w, [n, k]).t();
                // The CUDA product requires a dense right operand. Pack it once.
                if cfg!(feature = "cuda") {
                    t.contiguous()
                } else {
                    t
                }
            } else {
                Array::from_slice(&w, [k, n])
            }
        });
        Layer {
            weight,
            eps: self.eps,
            attention: self.attention,
            bias: self.bias.map(|v| {
                if let Some([b, _, h, l, _, _]) = self.attention {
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
            let mut x = Array::from_slice(&self.x, self.input);
            let layers = self.model.get().ok_or_else(invalid)?;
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
                x = if let Some([batch, heads, _, _, bits, mode]) = layer.attention {
                    let packed = mode & 16 != 0;
                    let rows = x.size() / k / if packed { 3 } else { 1 };
                    let len = rows / batch / heads;
                    let to_heads = |tokens: &Array| {
                        tokens
                            .reshape([batch, len, heads, k])
                            .transpose([0, 2, 1, 3])
                    };
                    let (q, key, value);
                    let (key, value) = if packed {
                        let parts = x.reshape([batch * len, 3 * heads * k]).split(3, 1);
                        q = to_heads(&parts[0]);
                        key = to_heads(&parts[1]);
                        value = to_heads(&parts[2]);
                        (&key, &value)
                    } else {
                        q = if mode & 4 != 0 {
                            to_heads(&x)
                        } else {
                            x.reshape([batch, heads, len, k])
                        };
                        (
                            layer.weight.as_ref().unwrap_or(&q),
                            layer.bias.as_ref().unwrap_or(&q),
                        )
                    };
                    let options = if mode & 1 != 0 {
                        nuvec::fast::AttentionOptions::causal()
                    } else {
                        Default::default()
                    };
                    let y = nuvec::fast::scaled_dot_product_attention(
                        &q,
                        key,
                        value,
                        f32::from_bits(bits as u32),
                        &options,
                    );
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
                        Some(b) if !cfg!(feature = "cuda") => b.addmm(&x, weight, 1., 1.),
                        Some(b) => x.matmul(weight).add(b),
                        None => x.matmul(weight),
                    }
                };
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
