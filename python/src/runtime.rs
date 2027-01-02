//! `mlx.core.fast`, the transform and compile entry points the Python layer wraps, and
//! nuvec's own runtime services (language models, attention caches, CUDA diagnostics).

use std::cell::RefCell;

use nuvec::lm::{OutputFormat, OutputParser, output::Specials};
use nuvec::{Array, Error, linalg};
use pyo3::exceptions::PyValueError;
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

#[pyfunction]
pub(crate) fn _validate(py: Python<'_>, xs: Arrays) -> PyResult<()> {
    py.detach(|| nuvec::schedule(&xs.0).validate())
        .map_err(error)
}

type BackendRow = (&'static str, bool, bool, &'static str, Option<&'static str>);

#[pyfunction]
pub(crate) fn _device_report() -> Vec<BackendRow> {
    nuvec::device_report()
        .into_iter()
        .map(|r| {
            (
                r.backend,
                r.compiled(),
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
#[pyo3(signature = (path, revision=None))]
pub(crate) fn _inspect(py: Python<'_>, path: &str, revision: Option<&str>) -> PyResult<String> {
    py.detach(|| match revision {
        Some(revision) => nuvec::lm::inspect_revision(path, revision),
        None => nuvec::lm::inspect(path),
    })
    .map(|report| report.to_json())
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

fn sampling(sampler: SamplerArgs, penalties: PenaltyArgs) -> nuvec::lm::GenerateOptions {
    let mut options = nuvec::lm::GenerateOptions::default();
    let s = &mut options.sampler;
    (
        s.temperature,
        s.top_p,
        s.min_p,
        s.min_tokens_to_keep,
        s.top_k,
        s.xtc_probability,
        s.xtc_threshold,
        s.xtc_special_tokens,
    ) = sampler;
    let p = &mut options.penalties;
    (
        p.logit_bias,
        p.repetition_penalty,
        p.repetition_context_size,
        p.presence_penalty,
        p.presence_context_size,
        p.frequency_penalty,
        p.frequency_context_size,
    ) = penalties;
    options
}

impl Model {
    fn opened(
        mut model: nuvec::lm::LocalModel,
        float32: bool,
        adapter: Option<std::path::PathBuf>,
    ) -> nuvec::Result<Self> {
        if let Some(dir) = adapter {
            model.load_adapter(dir)?;
        }
        if float32 {
            model.model_mut().to_float32()?;
        }
        Ok(Self(model.into()))
    }

    /// The chat template, with what it is applied to: `messages` and its variables, in JSON.
    fn conversation(
        &self,
        messages: &str,
        add_generation_prompt: bool,
        continue_final_message: bool,
        variables: &str,
    ) -> nuvec::Result<(
        &nuvec::lm::ChatTemplate,
        Vec<nuvec::io::json::Json>,
        nuvec::lm::RenderOptions,
    )> {
        use nuvec::io::json::{Json, parse};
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
        if let Json::Object(variables) = parse(variables.as_bytes())? {
            for (name, value) in variables {
                options = options.arg(name, value);
            }
        }
        let options = nuvec::lm::chat::mlx_lm_options(self.0.tokenizer(), options);
        Ok((template, messages, options))
    }
}

#[pymethods]
impl Model {
    #[new]
    fn new(
        py: Python<'_>,
        path: &str,
        float32: bool,
        adapter: Option<std::path::PathBuf>,
    ) -> PyResult<Self> {
        py.detach(|| Self::opened(nuvec::lm::LocalModel::open(path)?, float32, adapter))
            .map_err(error)
    }

    /// A local directory, or a Hub id downloaded into the Hugging Face cache.
    #[staticmethod]
    fn load(
        py: Python<'_>,
        source: &str,
        revision: Option<String>,
        float32: bool,
        adapter: Option<std::path::PathBuf>,
    ) -> PyResult<Self> {
        py.detach(|| {
            if std::path::Path::new(source).is_dir() {
                return Self::opened(nuvec::lm::LocalModel::open(source)?, float32, adapter);
            }
            let mut options = nuvec::lm::hub::Options::default();
            if let Some(revision) = revision {
                options.revision = revision;
            }
            Self::opened(
                nuvec::lm::LocalModel::from_hub_with(source, &options)?,
                float32,
                adapter,
            )
        })
        .map_err(error)
    }

    fn encode(&self, py: Python<'_>, text: &str, add_special_tokens: bool) -> Vec<u32> {
        let tokenizer = self.0.tokenizer();
        py.detach(|| match add_special_tokens {
            true => tokenizer.encode(text),
            false => tokenizer.encode_text(text),
        })
    }

    fn embed(
        &self,
        py: Python<'_>,
        texts: Vec<String>,
        prompt: Option<String>,
        dimensions: Option<usize>,
    ) -> PyResult<crate::array::PyArr> {
        let options = nuvec::lm::EmbedOptions { prompt, dimensions };
        py.detach(|| self.0.embed(&texts, &options))
            .map(|e| e.vectors.into())
            .map_err(error)
    }

    /// The token ids of `messages` (JSON) in the chat template, with its variables `template`
    /// (a JSON object). What a message says cannot spell a control token.
    #[pyo3(signature = (messages, template, add_generation_prompt = true, continue_final_message = false))]
    fn chat_ids(
        &self,
        py: Python<'_>,
        messages: &str,
        template: &str,
        add_generation_prompt: bool,
        continue_final_message: bool,
    ) -> PyResult<Vec<u32>> {
        py.detach(|| {
            let (chat, messages, options) = self.conversation(
                messages,
                add_generation_prompt,
                continue_final_message,
                template,
            )?;
            chat.encode(self.0.tokenizer(), &messages, &options)
        })
        .map_err(error)
    }

    fn score(
        &self,
        py: Python<'_>,
        prompts: Vec<Vec<u32>>,
        answers: Vec<String>,
    ) -> PyResult<crate::array::PyArr> {
        py.detach(|| self.0.score(&prompts, &answers))
            .map(Into::into)
            .map_err(error)
    }

    fn decode(&self, py: Python<'_>, mut ids: Vec<u32>, skip_special_tokens: bool) -> String {
        let tokenizer = self.0.tokenizer();
        if skip_special_tokens {
            ids.retain(|&id| !tokenizer.is_special(id));
        }
        py.detach(|| tokenizer.decode(&ids))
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
        py.detach(|| {
            let (chat, messages, options) = self.conversation(
                messages,
                add_generation_prompt,
                continue_final_message,
                kwargs,
            )?;
            chat.render(&messages, &options)
        })
        .map_err(error)
    }

    /// Those of `names` that the chat template does not read.
    fn unread(&self, names: Vec<String>, tools: bool) -> PyResult<Vec<String>> {
        let Some(template) = self.0.template().map_err(error)? else {
            return Ok(Vec::new());
        };
        let mut options = nuvec::lm::RenderOptions::new();
        if tools {
            options = options.tools(nuvec::io::json::Json::Array(Vec::new()));
        }
        let read = template.variables(&options).map_err(error)?;
        Ok(names.into_iter().filter(|n| !read.contains(n)).collect())
    }

    #[getter]
    fn eos_token_ids(&self) -> Vec<u32> {
        self.0.model().config.eos_token_ids.clone()
    }

    /// The checkpoint's `bos_token` or `eos_token` and its id.
    fn special_token(&self, name: &str) -> Option<(String, u32)> {
        self.0.special_token(name)
    }

    /// The source of the chat template.
    #[getter]
    fn chat_template(&self) -> PyResult<Option<String>> {
        let template = self.0.template().map_err(error)?;
        Ok(template.map(|t| t.source().to_owned()))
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
        let mut options = sampling(sampler, penalties);
        (options.max_tokens, options.seed) = (max_tokens, seed);
        // mlx-lm's last response has the token that ended the generation.
        options.ignore_eos = true;
        let prompt_tokens = ids.len();
        let lm = self.0.clone();
        let start = std::time::Instant::now();
        let generation = py
            .detach(|| lm.model().generate(&ids, options).map(|g| g.into_owned()))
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

    /// Starts answering `messages` (JSON) with the template's variables `template` (a JSON
    /// object), or completing `prompt` ([`Chunks`]). `constraint` is a kind of grammar and its
    /// text: `schema`, `regex` or `grammar`, or `tools` and the tool choice. `batch`: where to
    /// run it, together with others.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (prompt, messages, template, max_tokens, min_tokens, sampler, penalties, seed, stops, constraint, session, batch=None))]
    fn chunks(
        &self,
        py: Python<'_>,
        prompt: Option<&str>,
        messages: &str,
        template: &str,
        max_tokens: usize,
        min_tokens: usize,
        sampler: SamplerArgs,
        penalties: PenaltyArgs,
        seed: Option<u64>,
        stops: Vec<String>,
        constraint: Option<(String, String)>,
        session: Option<&Session>,
        batch: Option<&Batch>,
    ) -> PyResult<Chunks> {
        use nuvec::io::json::{Json, parse};
        use nuvec::lm::Grammar;
        let mut options = sampling(sampler, penalties);
        (options.max_tokens, options.min_tokens, options.seed) = (max_tokens, min_tokens, seed);
        options.session = session.map(|s| s.checked(&self.0)).transpose()?;
        options.validate().map_err(error)?;
        let batch = batch.map(Batch::open).transpose()?;
        py.detach(|| {
            options.stop = nuvec::lm::Stop::strings(self.0.tokenizer(), stops)?;
            let grammar = match &constraint {
                Some((kind, text)) => match kind.as_str() {
                    "schema" => Some(Grammar::json_schema(text)?),
                    "regex" => Some(Grammar::Regex(text.clone())),
                    "grammar" => Some(Grammar::Lark(text.clone())),
                    _ => None,
                },
                None => None,
            };
            if let Some(grammar) = grammar {
                options.constraint = Some(self.0.constraint(&grammar)?);
            }
            if let Some(prompt) = prompt {
                let text = match &batch {
                    Some(batch) => batch.stream_text(prompt, options),
                    None => self.0.stream_text(prompt, options),
                };
                let plain = OutputParser::new(OutputFormat::default(), Specials::default(), &[]);
                return text.map(|text| text.parsed(plain).into_owned());
            }
            let Json::Array(messages) = parse(messages.as_bytes())? else {
                return Err(Error::InvalidArgument("messages must be a list".into()));
            };
            let mut render = nuvec::lm::RenderOptions::new();
            if let Json::Object(args) = parse(template.as_bytes())? {
                for (name, value) in args {
                    render = match name.as_str() {
                        "tools" => {
                            if let Some(("tools", choice)) =
                                constraint.as_ref().map(|(k, t)| (k.as_str(), t.as_str()))
                            {
                                let tools = value.as_array().unwrap_or(&[]);
                                options.constraint = Some(self.0.tool_calls(tools, choice.into())?);
                            }
                            render.tools(value)
                        }
                        _ => render.arg(name, value),
                    };
                }
            }
            match &batch {
                Some(batch) => batch.stream_chat(&messages, render, options),
                None => self
                    .0
                    .stream_chat(&messages, render, options)
                    .map(|c| c.into_owned()),
            }
        })
        .map(|stream| {
            Chunks(std::sync::Mutex::new((
                Some(stream),
                nuvec::lm::Output::default(),
            )))
        })
        .map_err(error)
    }

    /// A batch for requests from any thread; `None` for a default.
    #[pyo3(signature = (max_batch, max_waiting, shared_prefixes, memory))]
    fn batch(
        &self,
        py: Python<'_>,
        max_batch: Option<usize>,
        max_waiting: Option<usize>,
        shared_prefixes: Option<usize>,
        memory: Option<usize>,
    ) -> PyResult<Batch> {
        let default = nuvec::lm::BatcherOptions::default();
        let options = nuvec::lm::BatcherOptions {
            max_batch: max_batch.unwrap_or(default.max_batch),
            max_waiting: max_waiting.unwrap_or(default.max_waiting),
            shared_prefixes: shared_prefixes.unwrap_or(default.shared_prefixes),
            memory,
            ..default
        };
        py.detach(|| nuvec::lm::Batch::new(self.0.clone(), options))
            .map(|batch| Batch(std::sync::Mutex::new(Some(batch))))
            .map_err(error)
    }

    /// The tokens after each of `prompts`, whose limits are `max_tokens`, with the seconds until
    /// the first token and after it. `finished` is called after each prompt.
    #[allow(clippy::too_many_arguments)]
    fn batch_generate(
        &self,
        py: Python<'_>,
        prompts: Vec<Vec<u32>>,
        max_tokens: Vec<usize>,
        sampler: SamplerArgs,
        penalties: PenaltyArgs,
        max_batch: usize,
        prefill_step: usize,
        finished: Bound<'_, PyAny>,
    ) -> PyResult<(Vec<Vec<u32>>, f64, f64)> {
        use nuvec::lm::{Batcher, BatcherOptions, Event, FinishReason};
        let mut options = sampling(sampler, penalties);
        options.prefill_step = prefill_step;
        let sizes = BatcherOptions {
            max_batch,
            max_waiting: prompts.len().max(1),
            ..Default::default()
        };
        let mut tokens = vec![Vec::new(); prompts.len()];
        let start = std::time::Instant::now();
        let mut first = None;
        let mut batcher = Batcher::new(self.0.model(), sizes).map_err(error)?;
        for (prompt, max_tokens) in std::iter::zip(prompts, max_tokens) {
            let options = nuvec::lm::GenerateOptions {
                max_tokens,
                ..options.clone()
            };
            batcher.submit(prompt, options).map_err(error)?;
        }
        while batcher.is_busy() {
            py.check_signals()?;
            for event in py.detach(|| batcher.step()) {
                match event {
                    // Ids count from 0.
                    Event::Token { id, token } => {
                        first.get_or_insert_with(|| start.elapsed());
                        tokens[id].push(token);
                    }
                    Event::Finished { reason, .. } => match reason {
                        FinishReason::Error(e) => return Err(error(e)),
                        FinishReason::CacheFull => {
                            let message =
                                "batch_generate: a prompt and its answer outgrew the memory";
                            return Err(pyo3::exceptions::PyMemoryError::new_err(message));
                        }
                        _ => drop(finished.call0()?),
                    },
                }
            }
        }
        let all = start.elapsed();
        let first = first.unwrap_or(all);
        Ok((tokens, first.as_secs_f64(), (all - first).as_secs_f64()))
    }
}

/// Answers requests from any thread together.
#[pyclass(frozen, name = "_Batch", module = "nuvec")]
pub(crate) struct Batch(std::sync::Mutex<Option<nuvec::lm::Batch>>);

impl Batch {
    fn open(&self) -> PyResult<nuvec::lm::Batch> {
        let batch = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let closed = || PyValueError::new_err("the batch was closed");
        batch.clone().ok_or_else(closed)
    }
}

#[pymethods]
impl Batch {
    /// Takes no more requests; those it has go on.
    fn close(&self, py: Python<'_>) {
        let batch = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        py.detach(|| drop(batch));
    }

    fn stats(&self) -> PyResult<std::collections::BTreeMap<&'static str, usize>> {
        let s = self.open()?.stats();
        Ok([
            ("waiting", s.waiting),
            ("reading", s.reading),
            ("running", s.running),
            ("kept", s.kept),
            ("nbytes", s.nbytes),
            ("memory_limit", s.memory_limit),
            ("preemptions", s.preemptions),
            ("prompt_tokens", s.prompt_tokens),
            ("cached_tokens", s.cached_tokens),
            ("generated_tokens", s.generated_tokens),
        ]
        .into())
    }
}

/// Wakes the thread that made it.
struct Unpark(std::thread::Thread);

impl std::task::Wake for Unpark {
    fn wake(self: std::sync::Arc<Self>) {
        self.0.unpark();
    }
}

/// What a model has read of a conversation.
#[pyclass(frozen, name = "_Session", module = "nuvec")]
pub(crate) struct Session {
    session: nuvec::lm::Session,
    model: std::sync::Arc<nuvec::lm::LocalModel>,
}

impl Session {
    fn checked(
        &self,
        model: &std::sync::Arc<nuvec::lm::LocalModel>,
    ) -> PyResult<nuvec::lm::Session> {
        match std::sync::Arc::ptr_eq(model, &self.model) {
            true => Ok(self.session.clone()),
            false => Err(error(Error::InvalidArgument(
                "the session belongs to another model".into(),
            ))),
        }
    }
}

#[pymethods]
impl Session {
    #[new]
    #[pyo3(signature = (model, path=None))]
    fn new(py: Python<'_>, model: &Model, path: Option<std::path::PathBuf>) -> PyResult<Self> {
        let session = match path {
            Some(path) => py.detach(|| nuvec::lm::Session::load(path, model.0.model())),
            None => Ok(nuvec::lm::Session::new()),
        };
        Ok(Self {
            session: session.map_err(error)?,
            model: model.0.clone(),
        })
    }

    fn save(&self, py: Python<'_>, path: std::path::PathBuf) -> PyResult<()> {
        py.detach(|| self.session.save(path, self.model.model()))
            .map_err(error)
    }

    #[getter]
    fn tokens(&self) -> PyResult<usize> {
        let context = self.session.context().map_err(error)?;
        Ok(context.map_or(0, |c| c.len()))
    }
}

/// One tool call: id, name, arguments as JSON and whether they are complete.
type Call = (Option<String>, String, String, bool);
/// Token counts (prompt, read before, generated), finish reason, seconds to the first token and text, and the assistant's
/// message as JSON.
type End = (
    usize,
    usize,
    usize,
    &'static str,
    Option<f64>,
    Option<f64>,
    String,
);

/// Text, reasoning or a tool call at a time; the last chunk has an [`End`].
#[pyclass(frozen, name = "_Chunks", module = "nuvec")]
pub(crate) struct Chunks(
    std::sync::Mutex<(
        Option<nuvec::lm::ChatGeneration<'static>>,
        nuvec::lm::Output,
    )>,
);

#[pymethods]
impl Chunks {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    #[allow(clippy::type_complexity)]
    fn __next__(
        &self,
        py: Python<'_>,
    ) -> PyResult<Option<(String, String, Option<Call>, Option<End>)>> {
        use nuvec::lm::{FinishReason, OutputEvent};
        use std::task::{Context, Poll};
        let waker = std::sync::Arc::new(Unpark(std::thread::current())).into();
        loop {
            // Between waits, Ctrl-C comes through.
            py.check_signals()?;
            let next = py.detach(|| {
                let mut state = self
                    .0
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let (running, output) = &mut *state;
                let Some(mut stream) = running.take() else {
                    return Ok(Poll::Ready(None));
                };
                let (mut text, mut reasoning, mut call) = (String::new(), String::new(), None);
                loop {
                    let event = match stream.poll_next(&mut Context::from_waker(&waker)) {
                        Poll::Ready(Some(event)) => event?,
                        Poll::Ready(None) => break,
                        Poll::Pending => {
                            *running = Some(stream);
                            return Ok(Poll::Pending);
                        }
                    };
                    output.push(event.clone());
                    match event {
                        OutputEvent::Text(s) => text = s,
                        OutputEvent::Reasoning(s) => reasoning = s,
                        OutputEvent::CallEnd { call: c, .. } => {
                            call = Some((c.id, c.name, c.arguments, c.valid));
                        }
                        _ => continue,
                    }
                    *running = Some(stream);
                    return Ok(Poll::Ready(Some((text, reasoning, call, None))));
                }
                let generation = stream.generation();
                let reason = match generation.finish_reason() {
                    Some(FinishReason::Error(e)) => return Err(e.clone()),
                    Some(reason) => reason.code(),
                    None => return Err(Error::Backend("incomplete generation".into())),
                };
                let end = (
                    generation.prompt_tokens(),
                    generation.cached_tokens(),
                    generation.generated_tokens(),
                    reason,
                    generation.first_token_time().map(|d| d.as_secs_f64()),
                    generation.first_text_time().map(|d| d.as_secs_f64()),
                    output.message().to_string(),
                );
                Ok(Poll::Ready(Some((text, reasoning, call, Some(end)))))
            });
            if let Poll::Ready(chunk) = next.map_err(error)? {
                return Ok(chunk);
            }
            py.detach(|| std::thread::park_timeout(std::time::Duration::from_millis(100)));
        }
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
    generation: Option<nuvec::lm::TokenGeneration<'static>>,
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
                if self.lm.model().config.eos_token_ids.contains(&id) {
                    self.generation = None;
                    let text = self.decoder.finish();
                    return Some(Ok(self.response(text, Some("stop"))));
                }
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
