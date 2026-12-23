//! `mlx.core.fast`, the transform and compile entry points the Python layer wraps, and
//! nuvec's own runtime services (language models, attention caches, CUDA diagnostics).

use std::cell::RefCell;

use nuvec::{Array, Error, linalg};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::array::{PyArr, out};
use crate::convert::{ArrayArg, Arrays};
use crate::device::{StreamArg, on};
use crate::error;

fn outs(xs: Vec<Array>) -> PyResult<Vec<PyArr>> {
    xs.into_iter().map(out).collect()
}

// ── mlx.core.fast ───────────────────────────────────────────────────────────

/// Root-mean-square normalization over the last axis.
#[pyfunction]
#[pyo3(signature = (x, weight, eps, *, stream = None))]
pub(crate) fn rms_norm(
    x: ArrayArg,
    weight: Option<ArrayArg>,
    eps: f32,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || {
        nuvec::fast::rms_norm(&x.0, weight.as_ref().map(|w| &w.0), eps)
    }))
}

/// Layer normalization over the last axis.
#[pyfunction]
#[pyo3(signature = (x, weight, bias, eps, *, stream = None))]
pub(crate) fn layer_norm(
    x: ArrayArg,
    weight: Option<ArrayArg>,
    bias: Option<ArrayArg>,
    eps: f32,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || {
        nuvec::fast::layer_norm(
            &x.0,
            weight.as_ref().map(|w| &w.0),
            bias.as_ref().map(|b| &b.0),
            eps,
        )
    }))
}

/// Rotary positional encoding of the first ``dims`` features.
#[pyfunction]
#[pyo3(signature = (a, dims, *, traditional, base, scale, offset, freqs = None, stream = None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn rope(
    a: ArrayArg,
    dims: i32,
    traditional: bool,
    base: Option<f32>,
    scale: f32,
    offset: ArrayArg,
    freqs: Option<ArrayArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || {
        nuvec::fast::rope(
            &a.0,
            dims,
            traditional,
            base,
            scale,
            &offset.0,
            freqs.as_ref().map(|f| &f.0),
        )
    }))
}

/// ``softmax(q @ k.T * scale + mask) @ v`` with grouped-query heads, fused.
#[pyfunction]
#[pyo3(signature = (q, k, v, *, scale, window_size = -1, mask = None, sinks = None, force_fused = false, stream = None), text_signature = "(q, k, v, *, scale, window_size=-1, mask=None, sinks=None, force_fused=False, stream=None)")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn scaled_dot_product_attention(
    q: ArrayArg,
    k: ArrayArg,
    v: ArrayArg,
    scale: f32,
    window_size: i32,
    mask: Option<&Bound<'_, PyAny>>,
    sinks: Option<ArrayArg>,
    force_fused: bool,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let _ = force_fused;
    let mask_array = match mask {
        None => None,
        Some(m) => match m.extract::<String>() {
            Ok(s) if s == "causal" => None,
            Ok(s) => {
                return Err(PyValueError::new_err(format!(
                    "[scaled_dot_product_attention] Invalid mask_mode {s}: use 'causal'."
                )));
            }
            Err(_) => Some(crate::convert::to_array(m, None)?),
        },
    };
    let causal = mask.is_some() && mask_array.is_none();
    out(on(stream, || {
        let mut opts = if causal {
            nuvec::fast::AttentionOptions::causal()
        } else {
            nuvec::fast::AttentionOptions::default()
        };
        if let Some(m) = &mask_array {
            opts = opts.mask(m);
        }
        opts = opts.sinks(sinks.as_ref().map(|s| &s.0));
        if window_size >= 0 {
            opts.window = Some(window_size);
        }
        nuvec::fast::scaled_dot_product_attention(&q.0, &k.0, &v.0, scale, &opts)
    }))
}

/// Cross entropy of ``logits`` (classes on the last axis) against integer ``targets``.
#[pyfunction]
#[pyo3(signature = (logits, targets, *, stream = None))]
pub(crate) fn cross_entropy(
    logits: ArrayArg,
    targets: ArrayArg,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || {
        nuvec::fast::cross_entropy(&logits.0, &targets.0)
    }))
}

/// Gated delta network forward pass: ``[y, state]``.
#[pyfunction]
#[pyo3(signature = (q, k, v, gamma, beta, initial_state = None, mask = None, state_at = None, intermediate_states = false, stream = None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gated_delta_update(
    q: ArrayArg,
    k: ArrayArg,
    v: ArrayArg,
    gamma: ArrayArg,
    beta: ArrayArg,
    initial_state: Option<ArrayArg>,
    mask: Option<ArrayArg>,
    state_at: Option<i64>,
    intermediate_states: bool,
    stream: Option<StreamArg>,
) -> PyResult<Vec<PyArr>> {
    let t = q.0.shape().get(1).copied().unwrap_or(0);
    let states = match (state_at, intermediate_states) {
        (Some(_), true) => {
            return Err(PyValueError::new_err(
                "[gated_delta_update] Pass at most one of state_at and intermediate_states.",
            ));
        }
        (Some(c), _) if c <= 0 || c >= i64::from(t) => {
            return Err(PyValueError::new_err(format!(
                "[gated_delta_update] state_at must be in (0, T) but got {c} with T = {t}."
            )));
        }
        (Some(c), _) => nuvec::fast::DeltaStates::At(c as usize),
        (None, true) => nuvec::fast::DeltaStates::Every,
        (None, false) => nuvec::fast::DeltaStates::Final,
    };
    let (y, s) = on(stream, || {
        let mut options = nuvec::fast::GatedDeltaOptions::default();
        options.states = states;
        if let Some(s) = &initial_state {
            options = options.state(&s.0);
        }
        if let Some(m) = &mask {
            options = options.mask(&m.0);
        }
        nuvec::fast::gated_delta_update(&q.0, &k.0, &v.0, &gamma.0, &beta.0, &options)
    });
    outs(vec![y, s])
}

// ── Transforms ──────────────────────────────────────────────────────────────

/// Runs a transform of `f`, a Python callable from a list of arrays to a list of arrays.
/// Python only builds the graph; the original exception survives the Rust `Result`.
#[pyfunction]
#[pyo3(signature = (mode, f, inputs, axes, out_axes, vectors))]
pub(crate) fn _transform(
    py: Python<'_>,
    mode: &str,
    f: &Bound<'_, PyAny>,
    inputs: Arrays,
    axes: Vec<Option<i32>>,
    out_axes: Vec<i32>,
    vectors: Arrays,
) -> PyResult<Vec<PyArr>> {
    let xs = inputs.0;
    let exception = RefCell::new(None);
    let call = |args: &[Array]| -> nuvec::Result<Vec<Array>> {
        let wrapped = args.iter().cloned().map(PyArr::from).collect::<Vec<_>>();
        f.call1((wrapped,))
            .and_then(|o| o.extract::<Arrays>())
            .map(|a| a.0)
            .map_err(|e| {
                exception.replace(Some(e));
                Error::InvalidArgument("callback failed".into())
            })
    };
    let result = match mode {
        "grad" => {
            // `f` returns the loss, then any auxiliary outputs (values without gradients).
            let loss = |p: &Vec<Array>| -> nuvec::Result<(Array, Vec<Array>)> {
                let mut v = call(p)?;
                if v.is_empty() {
                    return Err(Error::InvalidArgument(
                        "[value_and_grad] The function must return a scalar array.".into(),
                    ));
                }
                let first = v.remove(0);
                Ok((first, v))
            };
            nuvec::value_and_grad(loss)(&xs).map(|((value, aux), grads)| {
                let mut all = vec![value];
                all.extend(aux);
                all.extend(grads);
                all
            })
        }
        "vmap" => nuvec::vmap_flat(call, &axes, &out_axes)(&xs),
        "jvp" | "vjp" => {
            let directions = vectors.0;
            let pair = if mode == "jvp" {
                nuvec::jvp_flat(call, &xs, &directions)
            } else {
                nuvec::vjp_flat(call, &xs, &directions)
            };
            pair.map(|(mut a, b)| {
                // Outputs, then the products: the caller knows how many products.
                a.extend(b);
                a
            })
        }
        _ => return Err(PyValueError::new_err("unknown transform")),
    };
    py.check_signals()?;
    if let Some(err) = exception.into_inner().or_else(|| TRACE_ERROR.take()) {
        return Err(err);
    }
    outs(result.map_err(error)?)
}

// compile_flat traces synchronously on the calling thread. Keep any Python exception
// only until that call returns, including nested compilations.
thread_local! {
    static TRACE_ERROR: std::cell::Cell<Option<PyErr>> = const { std::cell::Cell::new(None) };
}

// A preorder sequence of container lengths (zero denotes an array). The empty layout is
// the single-array fast path. No Python objects live in the cache.
type Layout = Vec<usize>;
type Trace = Box<dyn Fn(&[Array]) -> nuvec::Result<(Vec<Array>, Layout)> + Send + Sync>;

/// A traced program with its own signature cache.
#[pyclass(frozen, name = "_Compiled", module = "nuvec")]
pub(crate) struct Compiled(nuvec::compile::FlatProgram<Trace, Layout>);

#[pymethods]
impl Compiled {
    #[new]
    #[pyo3(signature = (trace, capacity, shapeless = false))]
    fn new(trace: Py<PyAny>, capacity: usize, shapeless: bool) -> Self {
        let callback: Trace = Box::new(move |xs| {
            Python::attach(|py| {
                let inputs = xs.iter().cloned().map(PyArr::from).collect::<Vec<_>>();
                trace
                    .bind(py)
                    .call1((inputs,))
                    .and_then(|v| v.extract::<(Arrays, Layout)>())
                    .map(|(xs, layout)| (xs.0, layout))
                    .map_err(|e| {
                        TRACE_ERROR.set(Some(e));
                        Error::InvalidArgument("compilation callback failed".into())
                    })
            })
        });
        Self(nuvec::compile::FlatProgram::new(
            nuvec::compile::Options::default()
                .cache_capacity(capacity)
                .shapeless(shapeless),
            callback,
        ))
    }

    fn cache_info(&self) -> (u64, u64, u64, usize, usize) {
        let c = self.0.cache_info();
        (c.hits, c.misses, c.evictions, c.currsize, c.maxsize)
    }

    fn __call__(&self, inputs: Arrays) -> PyResult<(Vec<PyArr>, Layout)> {
        let result = self.0.call(&inputs.0);
        if let Some(err) = TRACE_ERROR.take() {
            return Err(err);
        }
        let (outputs, layout) = result.map_err(error)?;
        Ok((outs(outputs)?, layout))
    }
}

// ── Custom functions ────────────────────────────────────────────────────────

/// Calls a Python callback with lists of arrays; a Python exception is kept in
/// `TRACE_ERROR` (the first one wins) and re-raised by the native call that ran it.
fn callback<T>(
    f: &Py<PyAny>,
    args: impl for<'py> FnOnce(Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyTuple>>,
    extract: impl for<'py> FnOnce(&Bound<'py, PyAny>) -> PyResult<T>,
) -> nuvec::Result<T> {
    Python::attach(|py| {
        args(py)
            .and_then(|a| f.bind(py).call1(a))
            .and_then(|o| extract(&o))
            .map_err(|e| {
                TRACE_ERROR.with(|c| {
                    let first = c.take().unwrap_or(e);
                    c.set(Some(first));
                });
                Error::InvalidArgument("custom function callback failed".into())
            })
    })
}

fn wrap<'py>(py: Python<'py>, xs: &[Array]) -> PyResult<Bound<'py, pyo3::types::PyList>> {
    pyo3::types::PyList::new(py, xs.iter().cloned().map(PyArr::from))
}

/// A function of positional arrays with Python transform rules (`body`, and optional
/// `vjp(primals, outputs, cotangents)`, `jvp(primals, tangents)` and `vmap(inputs, axes)`
/// over lists of arrays). Without rules, transforms recompute `body`; with `checkpoint`,
/// the recomputation also replays the random numbers of the first call.
#[pyclass(frozen, name = "_CustomFunction", module = "nuvec")]
pub(crate) struct CustomFunction {
    flat: Option<nuvec::CustomFunctionFlat>,
    checkpoint: Option<Checkpointed>,
}

/// A checkpointed function of positional arrays.
type Checkpointed = Box<dyn Fn(&[Array]) -> nuvec::Result<Vec<Array>> + Send + Sync>;

#[pymethods]
impl CustomFunction {
    #[new]
    #[pyo3(signature = (body, vjp = None, jvp = None, vmap = None, checkpoint = false))]
    fn new(
        body: Py<PyAny>,
        vjp: Option<Py<PyAny>>,
        jvp: Option<Py<PyAny>>,
        vmap: Option<Py<PyAny>>,
        checkpoint: bool,
    ) -> Self {
        let run = move |xs: &[Array]| {
            callback(
                &body,
                |py| (wrap(py, xs)?,).into_pyobject(py),
                |o| o.extract::<Arrays>().map(|a| a.0),
            )
        };
        if checkpoint {
            return Self {
                flat: None,
                checkpoint: Some(Box::new(nuvec::checkpoint_flat(run))),
            };
        }
        let mut flat = nuvec::custom_function_flat(run);
        if let Some(rule) = vjp {
            flat = flat.with_vjp(move |p, o, c| {
                callback(
                    &rule,
                    |py| (wrap(py, p)?, wrap(py, o)?, wrap(py, c)?).into_pyobject(py),
                    |o| o.extract::<Arrays>().map(|a| a.0),
                )
            });
        }
        if let Some(rule) = jvp {
            flat = flat.with_jvp(move |p, t| {
                callback(
                    &rule,
                    |py| (wrap(py, p)?, wrap(py, t)?).into_pyobject(py),
                    |o| o.extract::<Arrays>().map(|a| a.0),
                )
            });
        }
        if let Some(rule) = vmap {
            flat = flat.with_vmap(move |xs, axes| {
                callback(
                    &rule,
                    |py| (wrap(py, xs)?, axes.to_vec()).into_pyobject(py),
                    |o| o.extract::<(Arrays, i32)>().map(|(a, axis)| (a.0, axis)),
                )
            });
        }
        Self {
            flat: Some(flat),
            checkpoint: None,
        }
    }

    fn __call__(&self, py: Python<'_>, inputs: Arrays) -> PyResult<Vec<PyArr>> {
        let result = match (&self.flat, &self.checkpoint) {
            (Some(f), _) => f.call(&inputs.0),
            (None, Some(c)) => c(&inputs.0),
            (None, None) => unreachable!("one of the two is set"),
        };
        py.check_signals()?;
        if let Some(err) = TRACE_ERROR.take() {
            return Err(err);
        }
        outs(result.map_err(error)?)
    }
}

// ── Scheduling and CUDA diagnostics ─────────────────────────────────────────

/// The backend that holds or will compute `a` (``"cpu"``, ``"metal"`` or ``"cuda"``).
#[pyfunction]
pub(crate) fn _backend(a: &PyArr) -> &'static str {
    a.lock().device().backend()
}

/// Whether `a` holds its values (it is not pending).
#[pyfunction]
pub(crate) fn _is_evaluated(a: &PyArr) -> bool {
    a.lock().is_evaluated()
}

/// The backend new operations use on this thread.
#[pyfunction]
pub(crate) fn _current_backend() -> &'static str {
    nuvec::default_stream().device.backend()
}

/// Selects a backend by name on this thread (`None` for the default).
#[pyfunction]
pub(crate) fn _set_backend(name: &str) -> PyResult<()> {
    let device = nuvec::Device::from_backend(name).map_err(error)?;
    nuvec::set_default_stream(nuvec::Stream::default_for(device));
    Ok(())
}

type Report = (&'static str, &'static str, &'static str, &'static str);

#[pyfunction]
pub(crate) fn _cuda_profile(py: Python<'_>, xs: Arrays) -> PyResult<Report> {
    let r = py
        .detach(|| nuvec::schedule(&xs.0).cuda_profile())
        .map_err(error)?;
    Ok((r.status, r.code, r.operation, r.remedy))
}

#[pyfunction]
pub(crate) fn _cuda_support(py: Python<'_>, xs: Arrays) -> PyResult<Report> {
    let r = py
        .detach(|| nuvec::schedule(&xs.0).cuda_support())
        .map_err(error)?;
    Ok((r.status, r.code, r.operation, r.remedy))
}

#[pyfunction]
pub(crate) fn _eval_qualified_cuda(py: Python<'_>, xs: Arrays) -> PyResult<()> {
    py.detach(|| nuvec::schedule(&xs.0).eval_qualified_cuda())
        .map_err(error)
}

#[pyfunction]
pub(crate) fn _validate(py: Python<'_>, xs: Arrays) -> PyResult<()> {
    py.detach(|| nuvec::schedule(&xs.0).validate())
        .map_err(error)
}

type BackendRow = (
    &'static str,
    bool,
    bool,
    bool,
    &'static str,
    Option<&'static str>,
);

#[pyfunction]
pub(crate) fn _device_report() -> Vec<BackendRow> {
    nuvec::device_report()
        .into_iter()
        .map(|r| {
            (
                r.backend,
                r.compiled(),
                r.array_support(),
                r.selected,
                r.status.code(),
                r.action(),
            )
        })
        .collect()
}

#[pyfunction]
pub(crate) fn _cuda_stats() -> Option<(usize, usize, usize, u64, u64)> {
    nuvec::memory::cuda_stats().map(|s| {
        (
            s.active_bytes,
            s.peak_bytes,
            s.cached_bytes,
            s.system_allocations,
            s.kernel_launches,
        )
    })
}

/// Process-wide Metal counters for the installed-wheel benchmark.
#[pyfunction]
pub(crate) fn _metal_allocator() -> (u64, usize) {
    let stats = nuvec::memory::stats();
    (stats.system_allocations, stats.peak_with_mapped)
}

#[pyfunction]
#[pyo3(signature = (a, b, rcond, require_full_rank, weights))]
pub(crate) fn _lstsq(
    py: Python<'_>,
    a: ArrayArg,
    b: ArrayArg,
    rcond: Option<f64>,
    require_full_rank: bool,
    weights: Option<ArrayArg>,
) -> PyResult<(PyArr, PyArr, usize, PyArr)> {
    let fit = py
        .detach(|| {
            let options = linalg::LeastSquaresOptions {
                rcond,
                require_full_rank,
            };
            match &weights {
                Some(w) => linalg::weighted_lstsq(&a.0, &b.0, &w.0, options),
                None => linalg::lstsq(&a.0, &b.0, options),
            }
        })
        .map_err(error)?;
    Ok((
        out(fit.coefficients)?,
        out(fit.residuals)?,
        fit.rank,
        out(fit.singular_values)?,
    ))
}

// ── Language models ─────────────────────────────────────────────────────────

/// The `nuvec` command (run, generate, pull, inspect, bench, doctor) with `args` after the
/// program name; its exit code.
#[pyfunction]
pub(crate) fn _cli(py: Python<'_>, args: Vec<String>) -> u8 {
    py.detach(|| nuvec::cli::main(args))
}

#[pyfunction]
pub(crate) fn _inspect(py: Python<'_>, path: &str) -> PyResult<String> {
    py.detach(|| nuvec::lm::inspect(path).map(|report| report.to_json()))
        .map_err(error)
}

/// A local language model checkpoint.
#[pyclass(frozen, name = "_Model", module = "nuvec")]
pub(crate) struct Model(std::sync::Arc<nuvec::lm::LocalModel>);

/// mlx-lm's sampler settings: temperature, top-p, min-p, min tokens to keep, top-k, XTC
/// probability, threshold and special tokens.
type SamplerArgs = (f32, f32, f32, usize, usize, f32, f32, Vec<u32>);
/// mlx-lm's logits processors: logit bias, then repetition, presence and frequency
/// penalties with their context sizes.
type PenaltyArgs = (Vec<(u32, f32)>, f32, usize, f32, usize, f32, usize);

type Reply = (String, usize, usize, &'static str, Option<f64>, Option<f64>);

#[pymethods]
impl Model {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        py.detach(|| nuvec::lm::LocalModel::open(path))
            .map(|m| Self(m.into()))
            .map_err(error)
    }

    /// A local directory, or a Hub id downloaded into the Hugging Face cache.
    #[staticmethod]
    #[pyo3(signature = (source, revision=None))]
    fn load(py: Python<'_>, source: &str, revision: Option<String>) -> PyResult<Self> {
        py.detach(|| {
            if std::path::Path::new(source).is_dir() {
                return nuvec::lm::LocalModel::open(source);
            }
            let mut options = nuvec::lm::hub::Options::default();
            if let Some(revision) = revision {
                options.revision = revision;
            }
            nuvec::lm::LocalModel::from_hub_with(source, &options)
        })
        .map(|m| Self(m.into()))
        .map_err(error)
    }

    fn encode(&self, py: Python<'_>, text: &str, add_special_tokens: bool) -> Vec<u32> {
        let tokenizer = self.0.tokenizer();
        py.detach(|| match add_special_tokens {
            true => tokenizer.encode(text),
            false => tokenizer.encode_text(text),
        })
    }

    fn decode(&self, py: Python<'_>, ids: Vec<u32>) -> String {
        py.detach(|| self.0.tokenizer().decode(&ids))
    }

    /// The chat template applied to `messages` (JSON), with extra template variables
    /// (`kwargs`, a JSON object).
    fn chat(
        &self,
        py: Python<'_>,
        messages: &str,
        add_generation_prompt: bool,
        continue_final_message: bool,
        kwargs: &str,
    ) -> PyResult<String> {
        use nuvec::io::json::{Json, parse};
        py.detach(|| {
            let template = self.0.template()?.ok_or_else(|| {
                Error::InvalidArgument(
                    "this checkpoint has no chat template; pass the prompt as text, or add \
                     chat_template.jinja to the model directory"
                        .into(),
                )
            })?;
            let Json::Array(messages) = parse(messages.as_bytes())? else {
                return Err(Error::InvalidArgument("messages must be a list".into()));
            };
            let mut options = nuvec::lm::RenderOptions::new()
                .generation_prompt(add_generation_prompt)
                .continue_final_message(continue_final_message);
            if let Json::Object(args) = parse(kwargs.as_bytes())? {
                for (name, value) in args {
                    options = options.arg(name, value);
                }
            }
            template.render(&messages, &options)
        })
        .map_err(error)
    }

    #[getter]
    fn eos_token_ids(&self) -> Vec<u32> {
        self.0.model().config.eos_token_ids.clone()
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.0.tokenizer().vocab_size()
    }

    /// Starts generating after `ids`, one response per token ([`Stream`]).
    #[pyo3(signature = (ids, max_tokens, sampler, penalties, seed))]
    fn stream(
        &self,
        py: Python<'_>,
        ids: Vec<u32>,
        max_tokens: usize,
        sampler: SamplerArgs,
        penalties: PenaltyArgs,
        seed: Option<u64>,
    ) -> PyResult<Stream> {
        let (
            temperature,
            top_p,
            min_p,
            min_tokens_to_keep,
            top_k,
            xtc_probability,
            xtc_threshold,
            xtc_special_tokens,
        ) = sampler;
        let (
            logit_bias,
            repetition_penalty,
            repetition_context_size,
            presence_penalty,
            presence_context_size,
            frequency_penalty,
            frequency_context_size,
        ) = penalties;
        let mut options = nuvec::lm::GenerateOptions {
            max_tokens,
            seed,
            ..Default::default()
        };
        let s = &mut options.sampler;
        (
            s.temperature,
            s.top_p,
            s.min_p,
            s.min_tokens_to_keep,
            s.top_k,
        ) = (temperature, top_p, min_p, min_tokens_to_keep, top_k);
        (s.xtc_probability, s.xtc_threshold, s.xtc_special_tokens) =
            (xtc_probability, xtc_threshold, xtc_special_tokens);
        options.penalties = nuvec::lm::Penalties {
            logit_bias,
            repetition_penalty,
            repetition_context_size,
            presence_penalty,
            presence_context_size,
            frequency_penalty,
            frequency_context_size,
        };
        let prompt_tokens = ids.len();
        let lm = self.0.clone();
        let start = std::time::Instant::now();
        let generation = py
            .detach(|| nuvec::lm::generate(lm.model(), &ids, options).map(|g| g.into_owned()))
            .map_err(error)?;
        Ok(Stream {
            state: std::sync::Mutex::new(StreamState {
                lm,
                generation: Some(generation),
                decoder: Default::default(),
                prompt_tokens,
                max_tokens,
                count: 0,
                last: None,
                start,
                first: None,
                latest: None,
            }),
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (prompt, chat, max_tokens, temperature, seed, stops, on_text))]
    fn generate(
        &self,
        py: Python<'_>,
        prompt: &str,
        chat: bool,
        max_tokens: usize,
        temperature: f32,
        seed: Option<u64>,
        stops: Vec<String>,
        on_text: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Reply> {
        use nuvec::lm::{FinishReason, GenerateOptions, Prompt, Stop};
        let mut options = GenerateOptions {
            max_tokens,
            seed,
            ..Default::default()
        };
        options.sampler.temperature = temperature;
        options.validate().map_err(error)?;
        let prompt = if chat {
            Prompt::Chat(prompt)
        } else {
            Prompt::Raw(prompt)
        };
        let mut stream = py
            .detach(|| {
                options.stop = Stop::strings(self.0.tokenizer(), stops)?;
                self.0.stream_text(prompt, options)
            })
            .map_err(error)?;
        let mut text = String::new();
        while let Some(part) = py.detach(|| stream.next()) {
            let part = part.map_err(error)?;
            py.check_signals()?;
            if let Some(callback) = on_text {
                callback.call1((&part,))?;
            }
            text.push_str(&part);
        }
        let reason = match stream.finish_reason() {
            Some(FinishReason::Length) => "length",
            Some(FinishReason::EndOfSequence) => "eos",
            Some(FinishReason::Stop(_)) => "stop",
            Some(FinishReason::Error(e)) => return Err(error(e.clone())),
            _ => return Err(PyRuntimeError::new_err("incomplete generation")),
        };
        Ok((
            text,
            stream.prompt_tokens(),
            stream.generated_tokens(),
            reason,
            stream.first_token_time().map(|d| d.as_secs_f64()),
            stream.first_text_time().map(|d| d.as_secs_f64()),
        ))
    }
}

/// One mlx-lm response: text, token, prompt tokens, prompt and generation tokens per
/// second, generation tokens, peak memory in GB and finish reason.
type Response = (
    String,
    u32,
    usize,
    f64,
    usize,
    f64,
    f64,
    Option<&'static str>,
);

struct StreamState {
    lm: std::sync::Arc<nuvec::lm::LocalModel>,
    /// `None` once finished.
    generation: Option<nuvec::lm::Generation<'static>>,
    decoder: nuvec::lm::StreamDecoder,
    prompt_tokens: usize,
    max_tokens: usize,
    count: usize,
    last: Option<u32>,
    start: std::time::Instant,
    first: Option<std::time::Duration>,
    latest: Option<std::time::Duration>,
}

impl StreamState {
    fn response(&self, text: String, reason: Option<&'static str>) -> Response {
        let first = self.first.map_or(0.0, |t| t.as_secs_f64().max(1e-9));
        let prompt_tps = if first > 0.0 {
            self.prompt_tokens as f64 / first
        } else {
            0.0
        };
        let generation_tps = match (self.first, self.latest) {
            (Some(a), Some(b)) if self.count > 1 => {
                (self.count - 1) as f64 / (b - a).as_secs_f64().max(1e-9)
            }
            _ => 0.0,
        };
        (
            text,
            self.last.unwrap_or(0),
            self.prompt_tokens,
            prompt_tps,
            self.count,
            generation_tps,
            nuvec::memory::peak_memory() as f64 / 1e9,
            reason,
        )
    }

    /// The next response; the last one has a finish reason.
    fn next(&mut self) -> Option<nuvec::Result<Response>> {
        use nuvec::lm::FinishReason;
        let generation = self.generation.as_mut()?;
        match generation.next() {
            Some(Ok(id)) => {
                let now = self.start.elapsed();
                self.first.get_or_insert(now);
                self.latest = Some(now);
                self.count += 1;
                self.last = Some(id);
                let mut text = self.decoder.push(self.lm.tokenizer(), id);
                if self.count < self.max_tokens {
                    return Some(Ok(self.response(text, None)));
                }
                self.generation = None;
                text.push_str(&self.decoder.finish());
                Some(Ok(self.response(text, Some("length"))))
            }
            Some(Err(e)) => {
                self.generation = None;
                Some(Err(e))
            }
            None => {
                let reason = match generation.finish_reason() {
                    Some(FinishReason::Error(e)) => {
                        let e = e.clone();
                        self.generation = None;
                        return Some(Err(e));
                    }
                    Some(FinishReason::Length) => "length",
                    _ => "stop",
                };
                self.generation = None;
                let text = self.decoder.finish();
                Some(Ok(self.response(text, Some(reason))))
            }
        }
    }
}

/// A generation in progress: one response per token, as mlx-lm's `stream_generate`.
#[pyclass(frozen, name = "_Stream", module = "nuvec")]
pub(crate) struct Stream {
    state: std::sync::Mutex<StreamState>,
}

#[pymethods]
impl Stream {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&self, py: Python<'_>) -> PyResult<Option<Response>> {
        let next = py.detach(|| {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.next()
        });
        py.check_signals()?;
        next.transpose().map_err(error)
    }
}

/// A key-value cache that appends and attends in one call.
#[pyclass(name = "_AttentionCache", module = "nuvec")]
pub(crate) struct AttentionCache(nuvec::nn::AttentionCache);

#[pymethods]
impl AttentionCache {
    #[new]
    fn new(capacity: i32) -> PyResult<Self> {
        nuvec::nn::AttentionCache::new(capacity)
            .map(Self)
            .map_err(error)
    }
    fn __len__(&self) -> usize {
        self.0.len() as usize
    }
    #[getter]
    fn capacity(&self) -> i32 {
        self.0.capacity()
    }
    fn clear(&mut self) {
        self.0.clear();
    }
    fn truncate(&mut self, length: i32) -> PyResult<()> {
        self.0.truncate(length).map_err(error)
    }
    fn attend(&mut self, py: Python<'_>, q: ArrayArg, k: ArrayArg, v: ArrayArg) -> PyResult<PyArr> {
        let r = py
            .detach(|| self.0.attend(&q.0, &k.0, &v.0))
            .map_err(error)?;
        out(r)
    }
}
