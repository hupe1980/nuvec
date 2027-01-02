//! Function compilation: tracing, graph simplification and kernel fusion.
//!
//! [`compile`] works as MLX's `mx.compile`. The first call with a given input structure and
//! signature traces the function on placeholders and simplifies the graph:
//!
//! - identity views and same-type conversions are removed (explicit copies and
//!   dependencies, `Primitive::Copy` and `Primitive::Depends`, are kept);
//! - equal scalar constants are merged;
//! - equal operations on equal inputs are computed once (common-subexpression
//!   elimination).
//!
//! Later calls replay the simplified graph without running the function again.
//! On Metal and CUDA, eligible element-wise chains fuse into a generated kernel. Scalar
//! constants become literals. Fused `power` can differ in the low bits because
//! it uses Metal's fast math. A CUDA kernel has the bits of its separate steps. The CPU replays without this fusion pass.
//!
//! ```
//! use nuvec_compile::compile;
//! use nuvec_core::{Array, Result, array};
//!
//! # fn main() -> Result<()> {
//! // x * x + 1, as one kernel on Metal
//! let f = compile(|x: &Array| x.multiply(x).add(1.0));
//! assert_eq!(f(&array![1.0, 2.0])?.to_vec::<f32>()?, [2.0, 5.0]);
//! assert_eq!(f(&array![3.0, 4.0])?.to_vec::<f32>()?, [10.0, 17.0]); // replayed
//! # Ok(())
//! # }
//! ```
//!
//! With [`Options::shapeless`] a function is traced once per input structure, dtypes and
//! ranks, and replayed for any shapes (MLX's `shapeless=True`).
//!
//! [`compile_mut`] compiles a stateful step (MLX's `mx.compile(step, inputs=state,
//! outputs=state)`): a training step over `(model, optimizer)` whose leaves are inputs and
//! outputs of the tape.
//!
//! **Stability:** no promise when this crate is depended on directly; depend on `nuvec`,
//! whose re-exports are semver-tracked.

#![forbid(unsafe_code)]

use std::cell::Cell;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use nuvec_core::graph::{self, Fused, FusedRef, Primitive};
use nuvec_core::tree::{Tree, TreeDef};
use nuvec_core::{
    Array, Complex64, DType, Device, DeviceKind, Error, IntoResult, Result, Stream, bf16,
    default_stream, f16, random,
};
use smallvec::SmallVec;

/// Dimension sizes as `usize`.
fn dims(a: &Array) -> Vec<usize> {
    a.shape().iter().map(|&d| d as usize).collect()
}

/// The version of this crate.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// The most operations fused into one kernel.
const MAX_FUSED_STEPS: usize = 32;
/// The most inputs and outputs of one fused kernel (Metal binds at most 31 buffers per
/// kernel; a fused kernel uses five more), as MLX's `max_compile_arrays`.
const MAX_FUSED_ARRAYS: usize = 24;

thread_local! {
    /// The traces made on this thread ([`__trace_count`]).
    static TRACES: Cell<usize> = const { Cell::new(0) };
}

/// The number of traces compiled functions have made on this thread. A test diagnostic,
/// not a stable API.
#[doc(hidden)]
pub fn __trace_count() -> usize {
    TRACES.with(Cell::get)
}

/// Options of [`compile`], [`compile_mut`] and [`compile_flat_with`]:
/// `Options::default().cache_capacity(8)`.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Options {
    /// The most traced signatures a compiled function keeps (least recently used first
    /// out); 0 never caches. Default 64.
    pub cache_capacity: usize,
    /// Trace once per input structure, dtypes and ranks, and replay for any shapes
    /// ([`Options::shapeless`]). Default off.
    pub shapeless: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            cache_capacity: 64,
            shapeless: false,
        }
    }
}

impl Options {
    /// Sets the cache capacity.
    pub fn cache_capacity(mut self, n: usize) -> Self {
        self.cache_capacity = n;
        self
    }

    /// Shapeless compilation (MLX's `shapeless=True`): the function is traced once per
    /// input structure, dtypes, ranks and positions of empty and size-1 axes, and replayed
    /// for any other lengths. Each
    /// replay infers the shapes again, and element-wise operations broadcast their operands
    /// as the uncompiled ones do, so the results are the shaped compile's bit for bit.
    ///
    /// ```
    /// use nuvec_compile::Options;
    /// use nuvec_core::{Array, DType, ops};
    ///
    /// # fn main() -> nuvec_core::Result<()> {
    /// let swiglu = Options::default()
    ///     .shapeless(true)
    ///     .compile(|(g, u): &(Array, Array)| g.multiply(g.sigmoid()).multiply(u));
    /// for rows in [7, 512, 2048] {
    ///     let g = ops::ones([rows, 64], DType::F32);
    ///     swiglu(&(g.clone(), g))?.eval()?; // traced once, for every row count
    /// }
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// - A function with an operation that holds traced sizes is traced once per shape, as
    ///   without the option: reshapes, slices and slice updates, broadcasts other than an
    ///   element-wise operation's own, random draws, custom Metal kernels and attention
    ///   (whose kernel choice depends on the lengths).
    /// - As in MLX, Rust code that reads a shape while tracing (`x.shape()[0]`, a branch on
    ///   a size) bakes the first call's value in, and constants built from a traced shape
    ///   keep it: a replay on another shape then fails in the operation that uses them.
    /// - [`compile_mut`] keys its state exactly and its inputs shapelessly.
    pub fn shapeless(mut self, on: bool) -> Self {
        self.shapeless = on;
        self
    }

    /// [`compile`] with these options.
    pub fn compile<'f, I, O, F, R>(self, f: F) -> impl Fn(&I) -> Result<O> + 'f
    where
        I: Tree,
        O: Tree,
        F: Fn(&I) -> R + 'f,
        R: IntoResult<Ok = O>,
    {
        let traces: Traces<O> = Traces::new(self);
        move |inputs: &I| {
            let leaves = inputs.leaves();
            if leaves.iter().any(|a| graph::is_tracer(a) || a.is_failed()) {
                // Inside another transform, or on failed inputs (whose failure the direct
                // call carries to the outputs): no trace.
                return f(inputs).into_result();
            }
            let traced = traces.get(
                |shapeless| Key::new(vec![inputs.def()], &leaves, shapeless.then_some(0)),
                |stream, shapeless| {
                    let mut out = None;
                    let mut body = |xs: &[Array]| -> Result<Vec<Array>> {
                        let o = f(&inputs.unflatten(xs.iter().cloned())?).into_result()?;
                        let leaves = o.leaves();
                        out = Some(o.map(|_, a| light(a)));
                        Ok(leaves)
                    };
                    let tape = Tape::trace(&mut body, &leaves, stream, shapeless)?;
                    Ok(tape.zip(out))
                },
            )?;
            traced.extra.unflatten(traced.tape.replay(&leaves)?)
        }
    }

    /// [`compile_mut`] with these options.
    pub fn compile_mut<'f, S, I, O, F, R>(self, f: F) -> impl Fn(&mut S, &I) -> Result<O> + 'f
    where
        S: Tree,
        I: Tree,
        O: Tree,
        F: Fn(&mut S, &I) -> R + 'f,
        R: IntoResult<Ok = O>,
    {
        let traces: Traces<Stateful<S, O>> = Traces::new(self);
        let changed_last = Cell::new(false);
        move |state: &mut S, inputs: &I| {
            let state_leaves = state.leaves();
            let input_leaves = inputs.leaves();
            let direct = state_leaves
                .iter()
                .chain(&input_leaves)
                .any(|a| graph::is_tracer(a) || a.is_failed());
            if direct {
                // Inside another transform (or on failed arrays): run `f` itself.
                return f(state, inputs).into_result();
            }
            let key0 = random::sequence_key();
            let pre_def = state.def();
            let mut all = Vec::with_capacity(1 + state_leaves.len() + input_leaves.len());
            all.push(key0.clone());
            all.extend(state_leaves.iter().cloned());
            all.extend(input_leaves.iter().cloned());
            let states = 1 + state_leaves.len();
            let traced = traces.get(
                |shapeless| {
                    let defs = vec![pre_def.clone(), inputs.def()];
                    Key::new(defs, &all, shapeless.then_some(states))
                },
                |stream, shapeless| Stateful::trace(&f, state, inputs, &all, stream, shapeless),
            )?;
            let (tape, entry) = (&traced.tape, &traced.extra);
            let changed = entry.post_def != pre_def;
            if changed && changed_last.get() {
                return Err(Error::InvalidArgument(
                    "compile_mut: state structure keeps changing; call opt.init(&model) before \
                     the loop, or make changing host fields arrays (or `static_unchecked`)"
                        .into(),
                ));
            }
            let mut outputs = tape.replay(&all)?;
            let next_key = outputs.pop().expect("the key is the last output");
            let state_out = outputs.split_off(entry.outputs);
            let out = entry.out.unflatten(outputs)?;
            let next = entry.post.unflatten(state_out)?;
            changed_last.set(changed);
            *state = next;
            random::set_sequence_key(next_key);
            Ok(out)
        }
    }
}

/// Returns `f` compiled: a function with the same results that traces `f` once per input
/// structure (the [`TreeDef`]: paths, leaf kinds, trainable bits, enum variants, mode flags
/// and static fields), leaf dtypes and shapes, default stream and row-exact mode, and replays the
/// simplified graph on later calls. GPUs also fuse eligible element-wise chains.
///
/// `f` takes a tree (an array, a tuple, a struct) and returns one, directly or as a
/// `Result`; it may borrow locals (the cache stores tapes, not `f`). Write the closure's
/// parameter type (`|x: &Array|`).
///
/// As in MLX, `f` must be pure:
///
/// - arrays it captures are constants, frozen at the first trace (so is random state
///   drawn inside it; [`compile_mut`] threads the random key instead);
/// - arrays cannot be evaluated inside it.
///
/// Called on arrays being traced by a transform (`grad`, `vmap`, another `compile`), or on
/// failed arrays, it runs `f` directly, so transforms see the original operations and
/// failures stay sticky.
///
/// Each compiled function keeps the tapes of its 64 most recently used signatures
/// ([`Options::cache_capacity`]). A trace whose constants include an array being traced by
/// a running transform (a tracer `f` captures) is used once and not kept.
pub fn compile<'f, I, O, F, R>(f: F) -> impl Fn(&I) -> Result<O> + 'f
where
    I: Tree,
    O: Tree,
    F: Fn(&I) -> R + 'f,
    R: IntoResult<Ok = O>,
{
    Options::default().compile(f)
}

/// Compiles a stateful step, as MLX's `mx.compile(step, inputs=state, outputs=state)`:
/// `f(&mut state, &inputs)` where `state` is a tree (typically `(model, optimizer)`).
///
/// ```
/// use nuvec_compile::compile_mut;
/// use nuvec_core::{Array, Result, array, value_and_grad};
///
/// # fn main() -> Result<()> {
/// // Gradient descent on w for loss(w) = sum((w x - y)^2), compiled.
/// let step = compile_mut(|w: &mut Array, (x, y): &(Array, Array)| {
///     let loss = |w: &Array| {
///         let r = w.multiply(x).subtract(y);
///         r.multiply(&r).sum(..)
///     };
///     let (l, g) = value_and_grad(loss)(w)?;
///     *w = w.subtract(g.multiply(0.1));
///     Ok(l)
/// });
/// let mut w = array![0.0];
/// for _ in 0..50 {
///     step(&mut w, &(array![1.0], array![2.0]))?;
/// }
/// assert!((w.item::<f32>()? - 2.0).abs() < 1e-3);
/// # Ok(())
/// # }
/// ```
///
/// - The state's leaves (and the thread's random key) are traced inputs; after the call the
///   state is rebuilt from the tape's outputs. So the step traces once, an optimizer's
///   learning-rate array set between calls is just a new input, and random draws inside
///   (dropout) advance the thread's key sequence exactly as an uncompiled call would.
/// - The tape is keyed by the state's and the inputs' structure: switching train/eval,
///   freezing, changing a hashed hyperparameter retraces once.
/// - A step that changes the state's structure (an optimizer creating its slots at the
///   first update) retraces once; a structure that changes on two consecutive calls is an
///   error (call `opt.init(&model)` first). Host fields mutated in `f` are hashed statics,
///   so mutating one counts as a structure change; `#[tree(skip, static_unchecked)]` fields
///   are baked into the trace.
/// - On error the state is unchanged. Called inside another transform, it runs `f`
///   directly.
pub fn compile_mut<'f, S, I, O, F, R>(f: F) -> impl Fn(&mut S, &I) -> Result<O> + 'f
where
    S: Tree,
    I: Tree,
    O: Tree,
    F: Fn(&mut S, &I) -> R + 'f,
    R: IntoResult<Ok = O>,
{
    Options::default().compile_mut(f)
}

/// [`compile`] over positional arrays: traces once per input signature (dtypes and
/// shapes), default stream and row-exact mode.
///
/// ```
/// use nuvec_compile::compile_flat;
/// use nuvec_core::{Array, Result, array};
///
/// # fn main() -> Result<()> {
/// let f = compile_flat(|xs: &[Array]| Ok(vec![xs[0].multiply(&xs[0]).add(1.0)]));
/// assert_eq!(f(&[array![1.0, 2.0]])?[0].to_vec::<f32>()?, [2.0, 5.0]);
/// # Ok(())
/// # }
/// ```
pub fn compile_flat<F>(f: F) -> impl Fn(&[Array]) -> Result<Vec<Array>>
where
    F: Fn(&[Array]) -> Result<Vec<Array>>,
{
    compile_flat_with(Options::default(), f)
}

/// [`compile_flat`] with options ([`Options::shapeless`], the cache capacity).
pub fn compile_flat_with<F>(options: Options, f: F) -> impl Fn(&[Array]) -> Result<Vec<Array>>
where
    F: Fn(&[Array]) -> Result<Vec<Array>>,
{
    let program = FlatProgram::new(options, move |xs: &[Array]| Ok((f(xs)?, ())));
    move |inputs| program.call(inputs).map(|(arrays, ())| arrays)
}

/// A snapshot of one compiled function's signature cache.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheInfo {
    /// Successful lookups.
    pub hits: u64,
    /// Unsuccessful lookups, including traces which later failed.
    pub misses: u64,
    /// Entries displaced by a different signature.
    pub evictions: u64,
    /// Number of retained signatures.
    pub currsize: usize,
    /// Maximum number of retained signatures.
    pub maxsize: usize,
}

/// Flat compilation with per-signature output metadata and cache statistics.
///
/// Return `()` for metadata when only the arrays matter. Metadata should describe
/// output structure only. It must not hold arrays or other traced state.
pub struct FlatProgram<F, M> {
    f: F,
    traces: Traces<M>,
}

impl<F, M> FlatProgram<F, M>
where
    F: Fn(&[Array]) -> Result<(Vec<Array>, M)>,
    M: Clone,
{
    /// Start with an empty cache. The callback runs outside the cache lock.
    pub fn new(options: Options, f: F) -> Self {
        Self {
            f,
            traces: Traces::new(options),
        }
    }

    /// Read counters without updating recency or evaluating any results.
    pub fn cache_info(&self) -> CacheInfo {
        let cache = lock(&self.traces.cache);
        CacheInfo {
            currsize: cache.tapes.len(),
            ..cache.info
        }
    }

    /// Replay or trace one signature. Tracers and failed inputs bypass lookup.
    pub fn call(&self, inputs: &[Array]) -> Result<(Vec<Array>, M)> {
        if inputs.iter().any(|a| graph::is_tracer(a) || a.is_failed()) {
            return (self.f)(inputs);
        }
        let traced = self.traces.get(
            |shapeless| Key::new(Vec::new(), inputs, shapeless.then_some(0)),
            |stream, shapeless| {
                let mut metadata = None;
                let mut body = |xs: &[Array]| {
                    let (outputs, layout) = (self.f)(xs)?;
                    metadata = Some(layout);
                    Ok(outputs)
                };
                let tape = Tape::trace(&mut body, inputs, stream, shapeless)?;
                Ok(tape.zip(metadata))
            },
        )?;
        Ok((traced.tape.replay(inputs)?, traced.extra.clone()))
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A placeholder like `a` (a template leaf: only its dtype and shape matter).
fn light(a: &Array) -> Array {
    graph::placeholder(a.dtype(), a.shape()).unwrap_or_else(|_| a.clone())
}

/// What a [`compile_mut`] trace keeps with its tape (whose outputs are `f`'s, then the
/// post-call state's, then the advanced random key): the output and post-state templates, and
/// the post-call structure.
struct Stateful<S, O> {
    outputs: usize,
    out: O,
    post: S,
    post_def: TreeDef,
}

impl<S: Tree, O: Tree> Stateful<S, O> {
    /// Traces `f` with the thread's random key (`all[0]`), the state's leaves and the
    /// inputs' as placeholders; `state` itself is not changed.
    fn trace<I: Tree, R: IntoResult<Ok = O>>(
        f: &dyn Fn(&mut S, &I) -> R,
        state: &S,
        inputs: &I,
        all: &[Array],
        stream: Stream,
        shapeless: bool,
    ) -> Result<Option<(Tape, Self)>> {
        let ns = state.len();
        let key0 = all[0].clone();
        let mut traced: Option<(O, S)> = None;
        let mut body = |xs: &[Array]| -> Result<Vec<Array>> {
            random::set_sequence_key(xs[0].clone());
            let mut s = state.unflatten(xs[1..1 + ns].iter().cloned())?;
            let i = inputs.unflatten(xs[1 + ns..].iter().cloned())?;
            let out = f(&mut s, &i).into_result();
            let key = random::sequence_key();
            random::set_sequence_key(key0.clone());
            let out = out?;
            let mut leaves = out.leaves();
            leaves.extend(s.leaves());
            leaves.push(key);
            traced = Some((out, s));
            Ok(leaves)
        };
        let result = Tape::trace(&mut body, all, stream, shapeless);
        random::set_sequence_key(key0.clone());
        Ok(result?.zip(traced).map(|(tape, (out, post))| {
            let extra = Self {
                outputs: out.len(),
                out: out.map(|_, a| light(a)),
                post_def: post.def(),
                post: post.map(|_, a| light(a)),
            };
            (tape, extra)
        }))
    }
}

/// A tape and what its caller keeps with it.
struct Traced<T> {
    tape: Tape,
    extra: T,
}

/// A compiled function's tapes.
struct Traces<T> {
    cache: Mutex<Cache<Traced<T>>>,
    /// Whether tapes are replayed on other shapes. Cleared by the first trace that holds for
    /// its shapes only: from then on the function is traced once per shape.
    shapeless: AtomicBool,
}

impl<T> Traces<T> {
    fn new(options: Options) -> Self {
        Self {
            cache: Mutex::new(Cache::new(options.cache_capacity)),
            shapeless: AtomicBool::new(options.shapeless),
        }
    }

    /// The tape of the inputs' key (`key(shapeless)`), traced by `trace(stream, shapeless)`
    /// when there is none; a shapeless `trace` gives `None` when it fixes a shape. The cache
    /// is not locked while tracing.
    fn get(
        &self,
        key: impl Fn(bool) -> Key,
        trace: impl Fn(Stream, bool) -> Result<Option<(Tape, T)>>,
    ) -> Result<Arc<Traced<T>>> {
        loop {
            let shapeless = self.shapeless.load(Ordering::Relaxed);
            let key = key(shapeless);
            if let Some(found) = lock(&self.cache).get(&key) {
                return Ok(found);
            }
            let Some((tape, extra)) = trace(key.stream, shapeless)? else {
                if !shapeless {
                    return Err(Error::InvalidArgument("compile: no output".into()));
                }
                self.shapeless.store(false, Ordering::Relaxed);
                continue;
            };
            let traced = Arc::new(Traced { tape, extra });
            if !traced.tape.captures_tracer() {
                lock(&self.cache).insert(key, traced.clone());
            }
            return Ok(traced);
        }
    }
}

/// A compiled function's tapes by key, least recently used evicted first.
struct Cache<T> {
    tapes: HashMap<Key, (Arc<T>, u64)>,
    /// Incremented on every use; a tape's stamp is its last use.
    clock: u64,
    info: CacheInfo,
}

impl<T> Cache<T> {
    fn new(capacity: usize) -> Self {
        Self {
            tapes: HashMap::new(),
            clock: 0,
            info: CacheInfo {
                maxsize: capacity,
                ..CacheInfo::default()
            },
        }
    }

    fn get(&mut self, key: &Key) -> Option<Arc<T>> {
        self.clock += 1;
        let Some((tape, used)) = self.tapes.get_mut(key) else {
            self.info.misses += 1;
            return None;
        };
        self.info.hits += 1;
        *used = self.clock;
        Some(tape.clone())
    }

    fn insert(&mut self, key: Key, tape: Arc<T>) {
        if self.info.maxsize == 0 {
            return;
        }
        self.clock += 1;
        if self.tapes.len() >= self.info.maxsize
            && !self.tapes.contains_key(&key)
            && let Some(oldest) = self
                .tapes
                .iter()
                .min_by_key(|(_, (_, used))| *used)
                .map(|(k, _)| k.clone())
        {
            self.tapes.remove(&oldest);
            self.info.evictions += 1;
        }
        self.tapes.insert(key, (tape, self.clock));
    }
}

/// What a traced graph depends on: the inputs' structures, dtypes and shapes, the stream and
/// the row-exact mode.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Key {
    stream: Stream,
    row_exact: bool,
    defs: Vec<TreeDef>,
    inputs: Vec<(DType, Sizes)>,
}

/// The sizes of an input that a trace depends on.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Sizes {
    Exact(Vec<usize>),
    /// A shapeless input's axes: 0, 1 or longer. Operations treat empty and size-1 axes
    /// (which broadcast) differently, so a trace is only replayed on the same kinds.
    Kinds(Vec<u8>),
}

impl Key {
    /// The key of `inputs`; those from position `shapeless` on are shapeless.
    fn new(defs: Vec<TreeDef>, inputs: &[Array], shapeless: Option<usize>) -> Self {
        let from = shapeless.unwrap_or(inputs.len());
        Self {
            stream: default_stream(),
            row_exact: nuvec_core::row_exact(),
            defs,
            inputs: inputs
                .iter()
                .enumerate()
                .map(|(i, a)| {
                    (
                        a.dtype(),
                        match i < from {
                            true => Sizes::Exact(dims(a)),
                            false => {
                                Sizes::Kinds(dims(a).iter().map(|&n| n.min(2) as u8).collect())
                            }
                        },
                    )
                })
                .collect(),
        }
    }
}

/// A value of the traced graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Ref {
    /// The input at this position.
    Input(usize),
    /// A constant (captured or independent of the inputs).
    Const(usize),
    /// Output `.1` of step `.0`.
    Step(usize, usize),
}

#[derive(Debug, Clone)]
struct Step {
    primitive: Primitive,
    /// Recorded inside `with_row_exact`.
    row_exact: bool,
    inputs: Vec<Ref>,
    /// Dtype and shape of each output.
    outputs: Vec<(DType, Vec<usize>)>,
}

/// A simplified graph, replayed on each call.
#[derive(Debug)]
struct Tape {
    /// Prefix sums of output counts after simplification and fusion.
    offsets: Vec<usize>,
    consts: Vec<Array>,
    steps: Vec<Step>,
    outputs: Vec<Ref>,
    /// Replayed on any shapes: element-wise steps broadcast their operands.
    shapeless: bool,
    /// Shapeless replays' broadcast views of constants, by constant and shape: the same on
    /// every call of a shape, so made once (at most [`MAX_VIEWS`]).
    views: Mutex<HashMap<(usize, Vec<usize>), Array>>,
}

/// The most broadcast constants a shapeless tape keeps (it starts over when full).
const MAX_VIEWS: usize = 64;

impl Tape {
    /// Traces `f` on placeholders like `inputs`, simplifies the graph and, on a GPU,
    /// fuses element-wise chains. `None` for a shapeless trace that fixes a shape.
    fn trace(
        f: &mut dyn FnMut(&[Array]) -> Result<Vec<Array>>,
        inputs: &[Array],
        stream: Stream,
        shapeless: bool,
    ) -> Result<Option<Self>> {
        TRACES.with(|n| n.set(n.get() + 1));
        let placeholders = inputs
            .iter()
            .map(|a| graph::placeholder(a.dtype(), a.shape()))
            .collect::<Result<Vec<_>>>()?;
        let (outputs, fixed) = graph::with_dynamic_shapes(shapeless, || f(&placeholders));
        let outputs = outputs?;
        if fixed {
            return Ok(None);
        }
        let mut tape = Builder::new(&placeholders, shapeless).build(&outputs);
        if shapeless && !tape.make_shapeless() {
            return Ok(None);
        }
        if stream.device.kind != DeviceKind::Cpu {
            tape.fuse(inputs, stream.device);
        }
        tape.offsets.reserve(tape.steps.len() + 1);
        tape.offsets.push(0);
        for (i, step) in tape.steps.iter().enumerate() {
            tape.offsets.push(tape.offsets[i] + step.outputs.len());
        }
        Ok(Some(tape))
    }

    /// Whether a constant is an array being traced by a running transform (a tracer `f`
    /// captured): such a tape is used once and not cached.
    fn captures_tracer(&self) -> bool {
        self.consts.iter().any(graph::is_tracer)
    }

    fn replay(&self, inputs: &[Array]) -> Result<Vec<Array>> {
        // Each invocation owns its handles. A step can produce multiple outputs.
        let mut values = Vec::with_capacity(self.offsets[self.steps.len()]);
        let get = |r: &Ref, values: &[Array]| match *r {
            Ref::Input(i) => inputs[i].clone(),
            Ref::Const(c) => self.consts[c].clone(),
            Ref::Step(s, o) => values[self.offsets[s] + o].clone(),
        };
        for step in &self.steps {
            if let Primitive::NumberOfElements {
                axes,
                inverted,
                dtype,
            } = &step.primitive
            {
                let of = get(&step.inputs[0], &values);
                values.push(graph::element_count(&dims(&of), axes, *inverted, *dtype)?);
            } else if self.shapeless && is_element_wise(&step.primitive) {
                let mut args: Vec<Array> = step.inputs.iter().map(|r| get(r, &values)).collect();
                self.broadcast_operands(step, &mut args)?;
                graph::append_primitive(step.primitive.clone(), args, &mut values)?;
            } else {
                let args: SmallVec<[Array; 2]> =
                    step.inputs.iter().map(|r| get(r, &values)).collect();
                let append = || graph::append_primitive(step.primitive.clone(), args, &mut values);
                match step.row_exact {
                    true => nuvec_core::with_row_exact(append)?,
                    false => append()?,
                }
            }
        }
        Ok(self.outputs.iter().map(|r| get(r, &values)).collect())
    }

    /// Broadcasts an element-wise step's `args` to their common shape, as the binary
    /// operations do; a constant's view of a shape is made once.
    fn broadcast_operands(&self, step: &Step, args: &mut [Array]) -> Result<()> {
        let shapes: Vec<Vec<usize>> = args.iter().map(dims).collect();
        if shapes.windows(2).all(|w| w[0] == w[1]) {
            return Ok(());
        }
        let mut shape = Vec::new();
        for s in &shapes {
            shape = graph::broadcast_shapes(step.primitive.name(), &shape, s)?;
        }
        let expand = |a: &Array| {
            graph::from_primitive(
                Primitive::Broadcast(shape.as_slice().into()),
                vec![a.clone()],
            )
            .map(|mut v| v.remove(0))
        };
        for ((a, s), r) in args.iter_mut().zip(&shapes).zip(&step.inputs) {
            if *s == shape {
                continue;
            }
            *a = match *r {
                Ref::Const(c) => {
                    let mut views = lock(&self.views);
                    if views.len() >= MAX_VIEWS {
                        views.clear();
                    }
                    match views.entry((c, shape.clone())) {
                        std::collections::hash_map::Entry::Occupied(v) => v.get().clone(),
                        std::collections::hash_map::Entry::Vacant(v) => {
                            v.insert(expand(a)?).clone()
                        }
                    }
                }
                _ => expand(a)?,
            };
        }
        Ok(())
    }

    /// Makes a traced tape replayable on any shapes of the traced ranks. The operations
    /// broadcast an element-wise operation's operands to the result's shape; a shapeless
    /// replay re-derives that broadcast from the operands (as MLX's `Broadcast` does from
    /// its partner inputs). So an element-wise step's broadcast operands are replaced by
    /// their sources, and so are the broadcast views among the constants (scalar operands,
    /// captured weights). Steps left without a use are dropped. False when a step's
    /// parameters still fix a shape.
    fn make_shapeless(&mut self) -> bool {
        self.shapeless = true;
        // The constant each broadcast-view constant was expanded from.
        let mut sources: HashMap<usize, usize> = HashMap::new();
        for c in 0..self.consts.len() {
            let a = &self.consts[c];
            if graph::is_tracer(a) {
                continue;
            }
            if let (Some(Primitive::Broadcast(_)), [x]) =
                (graph::primitive(a), graph::inputs(a).as_slice())
            {
                let x = x.clone();
                self.consts.push(x);
                sources.insert(c, self.consts.len() - 1);
            }
        }
        for k in 0..self.steps.len() {
            if !is_element_wise(&self.steps[k].primitive) {
                continue;
            }
            for i in 0..self.steps[k].inputs.len() {
                let mut r = self.steps[k].inputs[i];
                loop {
                    r = match r {
                        Ref::Step(j, 0)
                            if matches!(self.steps[j].primitive, Primitive::Broadcast(_)) =>
                        {
                            self.steps[j].inputs[0]
                        }
                        Ref::Const(c) if sources.contains_key(&c) => Ref::Const(sources[&c]),
                        _ => break,
                    };
                }
                self.steps[k].inputs[i] = r;
            }
        }
        self.drop_unused();
        // A constant broadcast for another operation has the traced sizes too.
        let fixed = |r: &Ref| matches!(r, Ref::Const(c) if sources.contains_key(c));
        let fixes = |s: &Step| s.primitive.fixes_shape() || s.inputs.iter().any(fixed);
        !self.steps.iter().any(fixes) && !self.outputs.iter().any(fixed)
    }

    /// Removes the steps no output depends on.
    fn drop_unused(&mut self) {
        let n = self.steps.len();
        let step_of = |r: &Ref| match *r {
            Ref::Step(j, _) => Some(j),
            _ => None,
        };
        let mut live = vec![false; n];
        let mut stack: Vec<usize> = self.outputs.iter().filter_map(step_of).collect();
        while let Some(j) = stack.pop() {
            if !std::mem::replace(&mut live[j], true) {
                stack.extend(self.steps[j].inputs.iter().filter_map(step_of));
            }
        }
        let mut index = vec![0; n];
        let remap = |r: Ref, index: &[usize]| match r {
            Ref::Step(j, o) => Ref::Step(index[j], o),
            r => r,
        };
        let mut steps = Vec::with_capacity(n);
        for (k, mut step) in std::mem::take(&mut self.steps).into_iter().enumerate() {
            if live[k] {
                step.inputs = step.inputs.iter().map(|&r| remap(r, &index)).collect();
                index[k] = steps.len();
                steps.push(step);
            }
        }
        self.outputs = self.outputs.iter().map(|&r| remap(r, &index)).collect();
        self.steps = steps;
    }

    /// A constant a fused kernel writes as a literal: a float scalar (or a broadcast one, as
    /// the operations make for scalar operands) with a known value, not a tracer.
    fn literal(&self, r: Ref) -> Option<(DType, u64)> {
        let Ref::Const(c) = r else { return None };
        let a = &self.consts[c];
        if graph::is_tracer(a) || !matches!(a.dtype(), DType::F32 | DType::F16 | DType::BF16) {
            return None;
        }
        let value = scalar_bits(a).or_else(|| {
            match (graph::primitive(a), graph::inputs(a).as_slice()) {
                (Some(Primitive::Broadcast(_)), [x]) if x.dtype() == a.dtype() => scalar_bits(x),
                _ => None,
            }
        })?;
        Some((a.dtype(), value))
    }

    fn dtype(&self, r: Ref, inputs: &[Array]) -> DType {
        match r {
            Ref::Input(i) => inputs[i].dtype(),
            Ref::Const(c) => self.consts[c].dtype(),
            Ref::Step(s, o) => self.steps[s].outputs[o].0,
        }
    }

    /// Replaces chains of element-wise steps by fused steps (MLX's `compile_fuse`). Walking
    /// back from a group's last step, an element-wise step joins the group when every step
    /// that consumes it is in the group and the kernel limits hold. A joining step that is
    /// also an output of the function becomes another output of the fused step. So nothing
    /// outside a group consumes its inner values, and the graph stays acyclic.
    fn fuse(&mut self, inputs: &[Array], device: Device) {
        // A CUDA kernel writes one output.
        let single = device.kind != DeviceKind::Gpu;
        let n = self.steps.len();
        let fusable: Vec<bool> = self
            .steps
            .iter()
            .map(|s| {
                let dtypes: Vec<DType> = s.inputs.iter().map(|&r| self.dtype(r, inputs)).collect();
                s.outputs.len() == 1 && Fused::supports_on(device, &s.primitive, &dtypes)
            })
            .collect();
        let mut consumers: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (k, s) in self.steps.iter().enumerate() {
            for r in &s.inputs {
                if let Ref::Step(j, _) = *r {
                    consumers[j].push(k);
                }
            }
        }
        let mut is_output = vec![false; n];
        for r in &self.outputs {
            if let Ref::Step(j, _) = *r {
                is_output[j] = true;
            }
        }
        let step_inputs = |k: usize| {
            self.steps[k].inputs.iter().filter_map(|r| match *r {
                Ref::Step(j, _) => Some(j),
                _ => None,
            })
        };
        // Per step: its group's root (last step), if fused.
        let mut group: Vec<Option<usize>> = vec![None; n];
        // Per root: the members (ascending) and the external inputs.
        let mut groups: HashMap<usize, (Vec<usize>, Vec<Ref>)> = HashMap::new();
        for root in (0..n).rev() {
            if group[root].is_some() || !fusable[root] {
                continue;
            }
            let mut members = HashSet::from([root]);
            let mut external: Vec<Ref> = Vec::new();
            let mut outputs = 1;
            let add_inputs = |k: usize, external: &mut Vec<Ref>| {
                for &r in &self.steps[k].inputs {
                    if !external.contains(&r) {
                        external.push(r);
                    }
                }
            };
            add_inputs(root, &mut external);
            // Highest first: a step is decided after every step that could consume it.
            let mut candidates: BinaryHeap<usize> = step_inputs(root).collect();
            let mut seen = HashSet::new();
            while let Some(j) = candidates.pop() {
                // Shapeless: a fused kernel computes every member at the group's shape, and
                // a member's own shape can be smaller, so the function's outputs stay out.
                if !seen.insert(j)
                    || group[j].is_some()
                    || !fusable[j]
                    || ((single || self.shapeless) && is_output[j])
                    || members.len() >= MAX_FUSED_STEPS
                    || !consumers[j].iter().all(|c| members.contains(c))
                {
                    continue;
                }
                let new = self.steps[j]
                    .inputs
                    .iter()
                    .filter(|r| !external.contains(r))
                    .collect::<HashSet<_>>()
                    .len();
                let arrays = external.len() - 1 + new + outputs + usize::from(is_output[j]);
                if arrays > MAX_FUSED_ARRAYS {
                    continue;
                }
                members.insert(j);
                outputs += usize::from(is_output[j]);
                external.retain(|&r| r != Ref::Step(j, 0));
                add_inputs(j, &mut external);
                candidates.extend(step_inputs(j));
            }
            if members.len() < 2 || external.len() + outputs > MAX_FUSED_ARRAYS {
                continue;
            }
            let mut members: Vec<usize> = members.into_iter().collect();
            members.sort_unstable();
            for &m in &members {
                group[m] = Some(root);
            }
            groups.insert(root, (members, external));
        }
        if groups.is_empty() {
            return;
        }
        // Rebuild: each group becomes one step at its root's position. `index` maps a
        // kept or fused step's outputs to the new step (and the output offset in it).
        let mut index: Vec<Option<(usize, usize)>> = vec![None; n];
        let remap = |r: Ref, index: &[Option<(usize, usize)>]| match r {
            Ref::Step(j, o) => {
                let (k, offset) = index[j].expect("defined before use");
                Ref::Step(k, offset + o)
            }
            r => r,
        };
        let mut steps = Vec::with_capacity(n);
        for k in 0..n {
            let step = match (group[k], groups.get(&k)) {
                (Some(_), None) => continue, // inside a group: defined with its root
                (Some(_), Some((members, external))) => {
                    let position: HashMap<usize, usize> =
                        members.iter().enumerate().map(|(p, &m)| (m, p)).collect();
                    // Scalar float constants go into the kernel as literals (MLX's compiled
                    // kernels write theirs into the source); the rest are its inputs.
                    let mut constants: Vec<(DType, u64)> = Vec::new();
                    let mut literal: HashMap<Ref, usize> = HashMap::new();
                    for &r in external {
                        if let Some(value) = self.literal(r) {
                            literal.insert(r, constants.len());
                            constants.push(value);
                        }
                    }
                    let external: Vec<Ref> = external
                        .iter()
                        .copied()
                        .filter(|r| !literal.contains_key(r))
                        .collect();
                    let external = &external;
                    let graph = members
                        .iter()
                        .map(|&m| {
                            let args = self.steps[m]
                                .inputs
                                .iter()
                                .map(|r| match *r {
                                    Ref::Step(j, _) if position.contains_key(&j) => {
                                        FusedRef::Step(position[&j])
                                    }
                                    r if literal.contains_key(&r) => {
                                        FusedRef::Constant(literal[&r])
                                    }
                                    r => FusedRef::Input(
                                        external.iter().position(|&e| e == r).expect("external"),
                                    ),
                                })
                                .collect();
                            (self.steps[m].primitive.clone(), args)
                        })
                        .collect();
                    // Outputs: the members the function returns, then the root.
                    let outs: Vec<usize> = members
                        .iter()
                        .copied()
                        .filter(|&m| m != k && is_output[m])
                        .chain([k])
                        .collect();
                    for (o, &m) in outs.iter().enumerate() {
                        index[m] = Some((steps.len(), o));
                    }
                    let dtypes: Vec<DType> =
                        external.iter().map(|&r| self.dtype(r, inputs)).collect();
                    let positions: Vec<usize> = outs.iter().map(|m| position[m]).collect();
                    let Ok(f) = Fused::with_constants(&dtypes, &constants, graph, &positions)
                    else {
                        unreachable!("every member is fusable")
                    };
                    steps.push(Step {
                        primitive: Primitive::Compiled(f),
                        // Element-wise: the mode changes nothing.
                        row_exact: false,
                        inputs: external.iter().map(|&r| remap(r, &index)).collect(),
                        outputs: outs
                            .iter()
                            .map(|&m| self.steps[m].outputs[0].clone())
                            .collect(),
                    });
                    continue;
                }
                (None, _) => {
                    let s = &self.steps[k];
                    Step {
                        primitive: s.primitive.clone(),
                        row_exact: s.row_exact,
                        inputs: s.inputs.iter().map(|&r| remap(r, &index)).collect(),
                        outputs: s.outputs.clone(),
                    }
                }
            };
            index[k] = Some((steps.len(), 0));
            steps.push(step);
        }
        self.outputs = self.outputs.iter().map(|&r| remap(r, &index)).collect();
        self.steps = steps;
    }
}

/// Builds a tape from a traced graph, simplifying as it goes.
struct Builder {
    /// Whether the tape is for other shapes too: a reshape to the traced shape stays.
    shapeless: bool,
    /// Resolved arrays, by operation id and output index.
    refs: HashMap<(usize, usize), Ref>,
    consts: Vec<Array>,
    /// Constant scalars by value, for merging.
    scalars: HashMap<(DType, Vec<usize>, u64), usize>,
    steps: Vec<Step>,
    /// Steps by primitive, mode and inputs, for common-subexpression elimination.
    seen: HashMap<(Primitive, bool, Vec<Ref>), usize>,
}

impl Builder {
    fn new(placeholders: &[Array], shapeless: bool) -> Self {
        let refs = placeholders
            .iter()
            .enumerate()
            .map(|(i, p)| ((graph::id(p), graph::output_index(p)), Ref::Input(i)))
            .collect();
        Self {
            shapeless,
            refs,
            consts: Vec::new(),
            scalars: HashMap::new(),
            steps: Vec::new(),
            seen: HashMap::new(),
        }
    }

    fn key(a: &Array) -> (usize, usize) {
        (graph::id(a), graph::output_index(a))
    }

    /// Visits the graph of `outputs` inputs first (iteratively, so depth is limited only
    /// by memory) and returns the tape.
    fn build(mut self, outputs: &[Array]) -> Tape {
        let mut stack: Vec<(Array, bool)> = outputs.iter().map(|a| (a.clone(), false)).collect();
        while let Some((a, expanded)) = stack.pop() {
            if self.refs.contains_key(&Self::key(&a)) {
                continue;
            }
            let inputs = graph::inputs(&a);
            if expanded || inputs.is_empty() {
                self.resolve(&a, &inputs);
                continue;
            }
            stack.push((a, true));
            stack.extend(
                inputs
                    .into_iter()
                    .filter(|i| !self.refs.contains_key(&Self::key(i)))
                    .map(|i| (i, false)),
            );
        }
        let outputs = outputs.iter().map(|a| self.refs[&Self::key(a)]).collect();
        Tape {
            offsets: Vec::new(),
            consts: self.consts,
            steps: self.steps,
            outputs,
            shapeless: false,
            views: Mutex::default(),
        }
    }

    /// Records the operation producing `a` (whose inputs are resolved): a constant if it
    /// does not depend on an input, an existing value if it is an identity or computed
    /// already, else a new step.
    fn resolve(&mut self, a: &Array, inputs: &[Array]) {
        let siblings = graph::siblings(a);
        let args: Vec<Ref> = inputs.iter().map(|i| self.refs[&Self::key(i)]).collect();
        let primitive = graph::primitive(a);
        // A collective communicates on every call: never a constant.
        let effect = |p: &Primitive| matches!(p, Primitive::Collective { .. });
        let Some(primitive) =
            primitive.filter(|p| effect(p) || !args.iter().all(|r| matches!(r, Ref::Const(_))))
        else {
            // Released siblings (evaluated, every handle dropped) are not needed by anyone.
            for s in siblings.iter().filter(|s| !graph::is_released(s)) {
                let c = self.constant(s);
                self.refs.insert(Self::key(s), Ref::Const(c));
            }
            return;
        };
        let kept = self.shapeless && matches!(primitive, Primitive::Reshape(_));
        if siblings.len() == 1 && !kept && is_identity(&primitive, &inputs[0], a) {
            self.refs.insert(Self::key(a), args[0]);
            return;
        }
        // A collective is never merged with an identical one: each call communicates (two
        // equal `recv`s receive two messages).
        let row_exact = graph::row_exact(a);
        let merged = match effect(&primitive) {
            true => None,
            false => self
                .seen
                .get(&(primitive.clone(), row_exact, args.clone()))
                .copied(),
        };
        let k = match merged {
            Some(k) => k,
            None => {
                self.steps.push(Step {
                    primitive: primitive.clone(),
                    row_exact,
                    inputs: args.clone(),
                    outputs: siblings.iter().map(|s| (s.dtype(), dims(s))).collect(),
                });
                let k = self.steps.len() - 1;
                if !effect(&primitive) {
                    self.seen.insert((primitive, row_exact, args), k);
                }
                k
            }
        };
        for (o, s) in siblings.iter().enumerate() {
            self.refs.insert(Self::key(s), Ref::Step(k, o));
        }
    }

    /// The constant index of `a`, shared with an equal scalar constant if there is one. A
    /// tracer (an array an outer transform differentiates, captured by `f`) is never merged
    /// with an equal value: the outer transform must see it.
    fn constant(&mut self, a: &Array) -> usize {
        if graph::is_tracer(a) {
            self.consts.push(a.clone());
            return self.consts.len() - 1;
        }
        let value = scalar_bits(a).or_else(|| {
            // A broadcast scalar, as the operations make for scalar operands.
            match (graph::primitive(a), graph::inputs(a).as_slice()) {
                (Some(Primitive::Broadcast(_)), [x]) => scalar_bits(x),
                _ => None,
            }
        });
        let key = value.map(|v| (a.dtype(), dims(a), v));
        if let Some(&c) = key.as_ref().and_then(|k| self.scalars.get(k)) {
            return c;
        }
        self.consts.push(a.clone());
        let c = self.consts.len() - 1;
        if let Some(key) = key {
            self.scalars.insert(key, c);
        }
        c
    }
}

/// Whether `primitive` is element-wise over operands of one shape, which the operations
/// broadcast to the result's shape.
fn is_element_wise(primitive: &Primitive) -> bool {
    matches!(
        primitive,
        Primitive::Binary(_) | Primitive::Select | Primitive::Compiled(_)
    )
}

/// Whether `primitive` maps `input` to `output` unchanged.
fn is_identity(primitive: &Primitive, input: &Array, output: &Array) -> bool {
    let same = input.shape() == output.shape() && graph::strides(input) == graph::strides(output);
    match primitive {
        // Not `StopGradient`: a replay under an outer transform must still stop gradients.
        Primitive::Broadcast(_) | Primitive::Reshape(_) => same,
        Primitive::Transpose(axes) => axes.iter().enumerate().all(|(i, &a)| i == a),
        Primitive::ExpandDims(axes) | Primitive::Squeeze(axes) => axes.is_empty(),
        Primitive::AsType(d) => *d == input.dtype(),
        _ => false,
    }
}

/// The bits of an evaluated one-element array's value.
fn scalar_bits(a: &Array) -> Option<u64> {
    if a.size() != 1 || !a.is_evaluated() {
        return None;
    }
    Some(match a.dtype() {
        DType::Bool => u64::from(a.item::<bool>().ok()?),
        DType::U8 => u64::from(a.item::<u8>().ok()?),
        DType::U16 => u64::from(a.item::<u16>().ok()?),
        DType::U32 => u64::from(a.item::<u32>().ok()?),
        DType::U64 => a.item::<u64>().ok()?,
        DType::I8 => a.item::<i8>().ok()? as u64,
        DType::I16 => a.item::<i16>().ok()? as u64,
        DType::I32 => a.item::<i32>().ok()? as u64,
        DType::I64 => a.item::<i64>().ok()? as u64,
        DType::F16 => u64::from(a.item::<f16>().ok()?.to_bits()),
        DType::BF16 => u64::from(a.item::<bf16>().ok()?.to_bits()),
        DType::F32 => u64::from(a.item::<f32>().ok()?.to_bits()),
        DType::F64 => a.item::<f64>().ok()?.to_bits(),
        DType::Complex64 => {
            let z = a.item::<Complex64>().ok()?;
            u64::from(z.re.to_bits()) << 32 | u64::from(z.im.to_bits())
        }
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use nuvec_core::{Device, array, set_default_stream};

    use super::*;

    fn trace(f: &dyn Fn(&[Array]) -> Result<Vec<Array>>, inputs: &[Array], device: Device) -> Tape {
        Tape::trace(
            &mut |xs: &[Array]| f(xs),
            inputs,
            Stream::default_for(device),
            false,
        )
        .unwrap()
        .expect("no shapeless trace")
    }

    fn names(tape: &Tape) -> Vec<&'static str> {
        tape.steps.iter().map(|s| s.primitive.name()).collect()
    }

    #[test]
    fn flat_signature_cache() {
        set_default_stream(Stream::default_for(Device::cpu()));
        let f = FlatProgram::new(Options::default().cache_capacity(2), |xs: &[Array]| {
            Ok((xs.to_vec(), xs[0].dtype()))
        });
        for n in [1, 2, 1, 3, 2] {
            let (out, dtype) = f.call(&[nuvec_core::ops::ones([n], DType::F32)]).unwrap();
            assert_eq!(dtype, DType::F32);
            assert_eq!(out[0].shape(), &[n]);
        }
        assert_eq!(
            f.cache_info(),
            CacheInfo {
                hits: 1,
                misses: 4,
                evictions: 2,
                currsize: 2,
                maxsize: 2
            }
        );
        assert_eq!(
            f.call(&[nuvec_core::ops::ones([2], DType::I32)]).unwrap().1,
            DType::I32
        );
        assert_eq!(f.cache_info().misses, 5);
    }

    #[test]
    fn version_is_set() {
        assert!(!VERSION.is_empty());
    }

    #[test]
    fn simplifies_identities_constants_and_common_subexpressions() {
        set_default_stream(Stream::default_for(Device::cpu()));
        let x = array![1.0, 2.0];
        let f = |xs: &[Array]| {
            let x = xs[0].astype(DType::F32).reshape([2]);
            let a = x.multiply(2.0); // a scalar constant ...
            let b = x.multiply(2.0); // ... merged with this one, so `b` is `a`
            Ok(vec![a.add(&b), x.exp(), x.exp()])
        };
        let tape = trace(&f, std::slice::from_ref(&x), Device::cpu());
        let mut ops = names(&tape);
        ops.sort_unstable();
        assert_eq!(ops, ["add", "exp", "multiply"]);
        assert_eq!(tape.outputs[1], tape.outputs[2]);
        let outs = tape.replay(&[x]).unwrap();
        assert_eq!(outs[0].to_vec::<f32>().unwrap(), [4.0, 8.0]);
    }

    #[test]
    fn fuses_element_wise_chains_on_metal() {
        set_default_stream(Stream::default_for(Device::cpu()));
        let x = array![1.0, 2.0];
        let w = array![[1.0, 0.0], [0.0, 1.0]];
        // matmul, then a chain whose middle value is also an output of the function: one
        // kernel with two outputs.
        let f = |xs: &[Array]| {
            let h = xs[0].reshape([1, 2]).matmul(&w);
            let a = h.multiply(2.0).exp();
            let b = a.multiply(&a).add(1.0);
            Ok(vec![a, b.sigmoid()])
        };
        assert_eq!(
            names(&trace(&f, std::slice::from_ref(&x), Device::cpu())),
            [
                "reshape", "matmul", "multiply", "exp", "multiply", "add", "sigmoid"
            ]
        );
        let tape = trace(&f, &[x], Device::gpu(0));
        assert_eq!(names(&tape), ["reshape", "matmul", "compiled"]);
        let Primitive::Compiled(fused) = &tape.steps[2].primitive else {
            unreachable!()
        };
        assert_eq!((fused.len(), fused.dtypes().len()), (5, 2));
        assert_eq!(tape.outputs, [Ref::Step(2, 0), Ref::Step(2, 1)]);
    }

    #[test]
    fn copies_and_dependencies_are_kept() {
        set_default_stream(Stream::default_for(Device::cpu()));
        let x = array![1.0, 2.0];
        let y = array![3.0, 4.0];
        let f = |xs: &[Array]| {
            let copy = graph::from_primitive(Primitive::Copy, vec![xs[0].clone()])?.remove(0);
            let ordered = graph::from_primitive(
                Primitive::Depends { n_deps: 1 },
                vec![xs[0].clone(), xs[1].clone()],
            )?
            .remove(0);
            // A same-dtype conversion is still an identity.
            Ok(vec![copy.add(ordered.astype(DType::F32))])
        };
        let tape = trace(&f, &[x.clone(), y.clone()], Device::cpu());
        let mut ops = names(&tape);
        ops.sort_unstable();
        assert_eq!(ops, ["add", "copy", "depends"]);
        let out = tape.replay(&[x, y]).unwrap().remove(0);
        assert_eq!(out.to_vec::<f32>().unwrap(), [2.0, 4.0]);
    }

    #[test]
    fn a_shared_value_used_outside_a_group_stays_outside() {
        let x = array![1.0, 2.0];
        // `t` feeds the chain and a reduction: it cannot be fused into the chain. The
        // broadcast sum is a view the fused kernel reads.
        let f = |xs: &[Array]| {
            let t = xs[0].exp();
            let s = t.sum_keepdims(..);
            Ok(vec![t.multiply(3.0).add(&s)])
        };
        let tape = trace(&f, &[x], Device::gpu(0));
        assert_eq!(names(&tape), ["exp", "sum", "broadcast_to", "compiled"]);
    }
}
