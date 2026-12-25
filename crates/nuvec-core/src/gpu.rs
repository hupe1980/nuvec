//! GPU evaluation: encodes supported primitives as Metal kernels on unified memory.
//!
//! Work is committed in chunks without waiting; an evaluation's chunks are ordered on the GPU
//! by a timeline. Outputs of encoded kernels stay *pending* (exposed to later GPU work as
//! in-flight data, not yet in the nodes' slots) until their chunk has completed; completion
//! publishes them, chunk by chunk in commit order, so data in a slot is always complete,
//! and a failure marks the outputs of its chunk and of every later chunk of the evaluation
//! as failed.
//! Primitives without a GPU kernel fall back to the CPU after [`GpuEval::flush`], which waits
//! for this evaluation's outstanding work (unified memory needs no copies); collectives run
//! on their group's worker instead, without a flush (`GpuEval::collective`).

use std::sync::Arc;

use crate::array::{Data, Node, Output};
use crate::kernels::Operand;
use crate::primitive::Primitive;
use crate::{Device, Result};

#[cfg(test)]
thread_local! {
    /// Command buffers committed by evaluations on this thread (tests count them).
    pub(crate) static COMMITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// GPU dispatches encoded by this process (for [`crate::__gpu_dispatches`]).
pub(crate) static DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a Metal GPU is available to evaluate on.
pub(crate) fn available() -> bool {
    #[cfg(all(feature = "metal", target_os = "macos", not(miri)))]
    return nuvec_gpu::Device::shared().is_some();
    #[cfg(not(all(feature = "metal", target_os = "macos", not(miri))))]
    false
}

/// The shared GPU's class letter for routing decisions (`'g'` when unknown).
pub(crate) fn class() -> char {
    #[cfg(all(feature = "metal", target_os = "macos", not(miri)))]
    if let Some(device) = nuvec_gpu::Device::shared() {
        return device.info().class.unwrap_or('g');
    }
    'g'
}

/// The function constants that specialise the vector attention kernels' pipelines.
// Read only by the Metal encoder.
#[cfg_attr(
    not(all(feature = "metal", target_os = "macos", not(miri))),
    allow(dead_code)
)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct VectorFlags {
    pub(crate) has_mask: bool,
    /// Causal masking over several query rows.
    pub(crate) causal: bool,
    pub(crate) bool_mask: bool,
    pub(crate) float_mask: bool,
    pub(crate) sinks: bool,
    /// A sliding window.
    pub(crate) window: bool,
}

/// Threads per threadgroup the first pass of two-pass vector attention (four keys per
/// step) allows for these types and constants on the shared GPU, a fixed property of the
/// compiled pipeline (1024 without a GPU).
pub(crate) fn vector_threads(
    dtype: crate::DType,
    d: usize,
    dv: usize,
    flags: VectorFlags,
    blocks: usize,
) -> usize {
    #[cfg(all(feature = "metal", target_os = "macos", not(miri)))]
    if let Some(device) = nuvec_gpu::Device::shared() {
        use nuvec_gpu::Constant;
        let w = if flags.window { "_w" } else { "" };
        let name = format!("nuvec_sdpa_vector_2pass_1_{}_{d}_{dv}{w}", dtype.name());
        let constants = [
            (30, Constant::Bool(flags.has_mask)),
            (31, Constant::Bool(false)),
            (32, Constant::Bool(flags.causal)),
            (33, Constant::Bool(flags.bool_mask)),
            (34, Constant::Bool(flags.float_mask)),
            (35, Constant::Bool(flags.sinks)),
            (36, Constant::Int(blocks as i32)),
            (37, Constant::Bool(flags.window)),
        ];
        if let Ok(p) = device.pipeline_with_constants(&name, &constants) {
            return p.max_threads_per_threadgroup();
        }
    }
    let _ = (dtype, d, dv, flags, blocks);
    1024
}

#[cfg(all(test, feature = "metal", target_os = "macos", not(miri)))]
pub(crate) use metal::fault;
#[cfg(all(feature = "metal", target_os = "macos", not(miri)))]
pub(crate) use metal::{BufferSignal, ChunkStatus, GpuEval};
#[cfg(not(all(feature = "metal", target_os = "macos", not(miri))))]
pub(crate) use stub::GpuEval;

/// Whether `data` can be written in place as `meta`'s storage: the whole of a writable
/// Metal buffer (not a mapped file), from offset 0.
pub(crate) fn writable(data: &Data, meta: &Output) -> bool {
    #[cfg(all(feature = "metal", target_os = "macos", not(miri)))]
    return data.offset == 0
        && data.buffer.len() == meta.size * meta.dtype.size()
        && data.buffer.metal().is_some_and(|b| !b.is_mapped());
    #[cfg(not(all(feature = "metal", target_os = "macos", not(miri))))]
    {
        let _ = (data, meta);
        false
    }
}

/// Whether the element-wise kernels address `metas`, operands of an output of `shape` with
/// 2^32 elements or more: every operand flat (the output's layout) or a scalar (dispatched
/// in chunks of 2^31 elements), or all of them strided with a 3-D grid of 32-bit
/// positions (64-bit offsets).
#[cfg_attr(
    not(all(feature = "metal", target_os = "macos", not(miri))),
    allow(dead_code)
)]
pub(crate) fn large_elementwise(metas: &[&Output], shape: &[usize]) -> bool {
    let scalar = |m: &Output| m.size == 1 || m.strides.iter().all(|&s| s == 0);
    let flat = |m: &Output| m.flags.row_contiguous && m.shape.as_slice() == shape;
    if metas.iter().all(|m| scalar(m) || flat(m)) {
        return true;
    }
    if metas.is_empty() || metas.len() > 3 {
        return false;
    }
    let strides: Vec<&[isize]> = metas.iter().map(|m| m.strides.as_slice()).collect();
    let (mut merged, _) = collapse(shape, &strides);
    while merged.len() < 3 {
        merged.insert(0, 1);
    }
    grid3(&merged).is_some()
}

#[cfg_attr(
    not(all(feature = "metal", target_os = "macos", not(miri))),
    allow(dead_code)
)]
/// The 3-D grid of a layout padded to at least three dimensions (MLX's general
/// kernels): x and y the two innermost dimensions, z the leading ones flattened.
/// `None` past 32-bit grid positions.
fn grid3(shape: &[usize]) -> Option<[usize; 3]> {
    let n = shape.len();
    let grid = [shape[n - 1], shape[n - 2], shape[..n - 2].iter().product()];
    grid.iter().all(|&d| d <= u32::MAX as usize).then_some(grid)
}

#[cfg_attr(
    not(all(feature = "metal", target_os = "macos", not(miri))),
    allow(dead_code)
)]
/// Merges dimensions contiguous for every operand (fewer index divisions per element).
fn collapse(shape: &[usize], strides: &[&[isize]]) -> (Vec<usize>, Vec<Vec<isize>>) {
    match strides {
        [a] => {
            let (s, [x]) = nuvec_cpu::collapse_dims(shape, [a]);
            (s, vec![x])
        }
        [a, b] => {
            let (s, [x, y]) = nuvec_cpu::collapse_dims(shape, [a, b]);
            (s, vec![x, y])
        }
        [a, b, c] => {
            let (s, [x, y, z]) = nuvec_cpu::collapse_dims(shape, [a, b, c]);
            (s, vec![x, y, z])
        }
        _ => unreachable!("element-wise kernels take one to three operands"),
    }
}

#[cfg(not(all(feature = "metal", target_os = "macos", not(miri))))]
mod stub {
    use super::*;

    /// No Metal on this target (or under Miri): GPU streams are unsupported.
    pub(crate) struct GpuEval;

    impl GpuEval {
        pub(crate) fn new() -> Self {
            GpuEval
        }
        pub(crate) fn available(&self, _: Device) -> bool {
            false
        }
        pub(crate) fn release_unreferenced(&mut self) {}
        pub(crate) fn supports(&self, _: &Primitive, _: &[Operand<'_>], _: &[Output]) -> bool {
            false
        }
        pub(crate) fn run(
            &mut self,
            _: &Primitive,
            _: &[Operand<'_>],
            _: &[Output],
        ) -> Result<Vec<Data>> {
            unreachable!("no GPU kernels on this target")
        }
        pub(crate) fn collective(
            &mut self,
            _: &crate::distributed::CollectiveOp,
            _: usize,
            _: &[crate::Array],
            _: Vec<Data>,
            _: &Output,
            _: Option<Data>,
        ) -> Result<Vec<Data>> {
            unreachable!("no GPU on this target")
        }
        pub(crate) fn collectives_pending(&self) -> bool {
            false
        }
        pub(crate) fn defer(&mut self, node: Arc<Node>, outputs: Vec<Data>) {
            for (output, data) in node.outputs.iter().zip(outputs) {
                output.slot.set(Ok(data));
            }
        }
        pub(crate) fn slice_update_in_place(
            &mut self,
            _: Data,
            _: &Output,
            _: Operand<'_>,
            _: &[crate::view::DimSlice],
        ) -> Result<Data> {
            unreachable!("nothing is writable without Metal")
        }
        pub(crate) fn norm_rope_in_place(
            &mut self,
            _: Data,
            _: &crate::fast::imp::FastOp,
            _: &[Operand<'_>],
            _: &Output,
        ) -> Result<Data> {
            unreachable!("nothing is writable without Metal")
        }
        pub(crate) fn paged_write_in_place(
            &mut self,
            _: Data,
            _: &[Operand<'_>],
            _: &Output,
        ) -> Result<Data> {
            unreachable!("nothing is writable without Metal")
        }
        pub(crate) fn softmax_in_place(
            &mut self,
            _: Data,
            _: &Output,
            _: Option<usize>,
            _: bool,
        ) -> Result<Data> {
            unreachable!("nothing is writable without Metal")
        }
        pub(crate) fn gated_delta_slots_in_place(
            &mut self,
            _: &[Operand<'_>],
            _: &Output,
            _: Data,
            _: &[Output],
        ) -> Result<Vec<Data>> {
            unreachable!("nothing is writable without Metal")
        }
        pub(crate) fn conv_slots_in_place(
            &mut self,
            _: &[Operand<'_>],
            _: &Output,
            _: Data,
            _: &[Output],
            _: bool,
        ) -> Result<Vec<Data>> {
            unreachable!("nothing is writable without Metal")
        }
        pub(crate) fn elementwise_in_place(
            &mut self,
            _: &Primitive,
            _: &[&Output],
            _: &[Option<&Data>],
            _: Data,
            _: &Output,
        ) -> Result<Data> {
            unreachable!("nothing is writable without Metal")
        }
        pub(crate) fn commit(&mut self) {}
        pub(crate) fn depend_on(&mut self, _: &[&crate::Array]) {}
        pub(crate) fn read_in_flight(&mut self, _: &crate::Array) {}
        pub(crate) fn lookup(&self, _: &Arc<Node>, _: u32) -> Option<Data> {
            None
        }
        pub(crate) fn take_pending(
            &mut self,
            _: &Arc<Node>,
            _: usize,
            _: impl Fn(&Data, usize) -> bool,
        ) -> Option<Data> {
            None
        }
        pub(crate) fn flush(&mut self) -> Result<()> {
            Ok(())
        }
    }
}

#[cfg(all(feature = "metal", target_os = "macos", not(miri)))]
mod metal {
    use crate::array::{CollectiveStatus, NodeMap};

    use std::sync::{Mutex, PoisonError, Weak};

    use nuvec_gpu::{Arg, CommandBuffer, Device as MetalDevice, Pending};

    use super::*;
    use crate::buffer::Buffer;
    use crate::primitive::{ArgReduceOp, BinaryOp, ReduceOp, UnaryOp};
    use crate::quantized::prompt_tiles;
    use crate::{Category, DType, DeviceKind, Error};

    mod fft;
    mod reduce;

    use crate::fused::Load;

    /// What the attention plan decided for one fused attention dispatch.
    #[derive(Debug, Clone, Copy)]
    struct AttentionFlags {
        scale: f32,
        causal: bool,
        has_mask: bool,
        has_sinks: bool,
        /// A sliding window of this many keys (0: none).
        window: u32,
        /// 1 or 2 for the vector kernels, 0 for the tiled kernel.
        passes: u8,
        blocks: usize,
        gqa_kernel: bool,
        tk1: bool,
    }

    /// The most dispatches per command buffer.
    const MAX_DISPATCHES: usize = 256;

    /// Outputs from this size on are released as soon as nothing refers to them.
    const LARGE: usize = 16 << 20;
    /// Dispatches in an evaluation's first command buffer, and in the next one whenever
    /// the GPU is idle.
    const IDLE_DISPATCHES: usize = 8;
    /// Command buffers in flight per device before submission blocks (MLX: 10).
    const MAX_IN_FLIGHT: usize = 10;
    /// Dispatches at which a command buffer that made new buffers is committed, as MLX
    /// commits every 50 ops (`max_ops_per_buffer`): later work then reuses its
    /// intermediates instead of making its own (the first steps after `clear_cache`).
    /// Command buffers that only reuse cached buffers grow up to [`MAX_DISPATCHES`].
    const FRESH_DISPATCHES: usize = 50;

    type Chunk = Vec<(Arc<Node>, Vec<Data>)>;

    /// A committed chunk's nodes, weakly: their data is in flight in the nodes themselves
    /// (exposed at commit) and is published from there. Nodes nothing refers to any more
    /// are dropped at once (their memory returns to the allocator, for later GPU work to
    /// reuse after these uses), and a consumer may take a pending output over (donation),
    /// so neither nodes nor data are held until completion.
    /// With its outputs' in-flight cells, which publishing locks before it upgrades the node:
    /// a consumer that holds a cell's lock (donation) sees no handle of publishing's.
    type Committed = Vec<(Weak<Node>, Vec<Arc<crate::array::InFlight>>)>;

    fn weak(chunk: &[(Arc<Node>, Vec<Data>)]) -> Committed {
        chunk
            .iter()
            .map(|(node, _)| {
                let cells = node.outputs.iter().map(|o| o.inflight().clone()).collect();
                (Arc::downgrade(node), cells)
            })
            .collect()
    }

    /// Publishes a completed node's in-flight outputs (`states`: their locked cells, in
    /// order); donated outputs are never published.
    fn publish_committed(
        node: &Node,
        states: &[std::sync::MutexGuard<'_, crate::array::InFlightState>],
        result: &Result<()>,
    ) {
        for (output, state) in node.outputs.iter().zip(states) {
            let data = match &**state {
                crate::array::InFlightState::Set(d) => Some(d.clone()),
                _ => None,
            };
            let value = match (result, data) {
                (Err(e), _) => Err(e.clone()),
                (Ok(()), Some(d)) => Ok(d),
                (Ok(()), None) => continue,
            };
            output.slot.set(value);
        }
    }

    /// Completion state shared with an evaluation's completion handlers.
    #[derive(Default)]
    struct Shared {
        state: Mutex<Publishing>,
        published: std::sync::Condvar,
    }

    pub(crate) type ChunkStatus = Arc<Mutex<Outcome>>;

    #[derive(Default)]
    pub(crate) struct Outcome {
        result: Option<Result<()>>,
        readers: Vec<Reader>,
    }

    // A reader parks on one unresolved input at a time. Never wait on Metal's
    // callback thread or retain an array just to propagate its result.
    struct Reader {
        owner: Arc<Shared>,
        index: usize,
        remaining: Vec<ChunkStatus>,
    }

    #[derive(Default)]
    struct Publishing {
        /// Per committed chunk: its outputs, until published.
        chunks: Vec<Option<Committed>>,
        /// Per committed chunk: its result, once complete.
        results: Vec<Option<Result<()>>>,
        /// Per committed chunk: whether its outputs are exposed as in-flight data (they are
        /// published only then).
        exposed: Vec<bool>,
        /// Chunks published so far (in commit order).
        next: usize,
        /// Chunks with a final result, including predecessors, regardless of exposure.
        resolved: usize,
        /// Only the evaluation owner can flush.
        flushing: bool,
        statuses: Vec<ChunkStatus>,
        /// The first failure; it fails every later chunk too.
        error: Option<Error>,
    }

    /// Lets later evaluations' GPU work read these outputs while they are in flight.
    fn expose(chunk: &Chunk, status: &ChunkStatus) {
        for (node, outputs) in chunk {
            for (output, data) in node.outputs.iter().zip(outputs) {
                output.inflight().set_from(data.clone(), status);
            }
        }
    }

    fn chunk_result(result: Result<()>, collectives: &[CollectiveStatus]) -> Result<()> {
        if let Some(e) = collectives.iter().find_map(|s| s.get()) {
            return Err(e.clone());
        }
        result
    }

    impl Shared {
        // A waiter can finish a command before its producer's callback runs.
        // Resume dependents iteratively, always outside the producer's locks.
        fn complete(self: &Arc<Self>, k: usize, result: Result<()>, reads: Vec<ChunkStatus>) {
            let mut ready = Vec::new();
            self.resolve(k, result, reads, &mut ready);
            while let Some((reader, result)) = ready.pop() {
                reader
                    .owner
                    .resolve(reader.index, result, reader.remaining, &mut ready);
            }
        }

        fn resolve(
            self: &Arc<Self>,
            k: usize,
            mut result: Result<()>,
            mut reads: Vec<ChunkStatus>,
            ready: &mut Vec<(Reader, Result<()>)>,
        ) {
            while result.is_ok() {
                let Some(status) = reads.pop() else { break };
                let mut outcome = status.lock().unwrap_or_else(PoisonError::into_inner);
                if let Some(done) = &outcome.result {
                    result = done.clone();
                } else {
                    outcome.readers.push(Reader {
                        owner: self.clone(),
                        index: k,
                        remaining: reads,
                    });
                    return;
                }
            }
            let mut p = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            p.results[k] = Some(result);
            while let Some(Some(raw)) = p.results.get(p.resolved) {
                let index = p.resolved;
                if let (Err(e), None) = (raw, &p.error) {
                    p.error = Some(e.clone());
                }
                let result = p.error.clone().map_or(Ok(()), Err);
                p.results[index] = Some(result.clone());
                p.resolved += 1;
                let mut outcome = p.statuses[index]
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                ready.extend(
                    outcome
                        .readers
                        .drain(..)
                        .map(|reader| (reader, result.clone())),
                );
                outcome.result = Some(result);
            }
            self.publish_ready(&mut p);
        }

        /// Records that chunk `k`'s outputs are exposed, and publishes what is ready.
        fn exposed(&self, k: usize) {
            let mut p = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            p.exposed[k] = true;
            self.publish_ready(&mut p);
        }

        /// Publishes, in order, every chunk that is complete and exposed.
        fn publish_ready(&self, p: &mut Publishing) {
            while p.next < p.resolved && p.exposed[p.next] {
                let next = p.next;
                let result = p.results[next].take().expect("resolved chunk");
                for (node, cells) in p.chunks[next].take().unwrap_or_default() {
                    // Locked first, released only after every handle of publishing's to the
                    // node (the upgraded one, then the weak one) is dropped: a consumer that
                    // takes the lock sees the node's own handles only.
                    let states: Vec<_> = cells.iter().map(|c| c.lock()).collect();
                    if let Some(node) = node.upgrade() {
                        publish_committed(&node, &states, &result);
                    }
                    drop(node);
                    drop(states);
                }
                p.next += 1;
            }
            if p.flushing && p.next == p.chunks.len() {
                self.published.notify_one();
            }
        }
    }

    /// The input signals of one command buffer's collectives: its event, raised after each
    /// collective's input copy, and whether the command buffer has completed (a completed
    /// buffer that did not reach a value failed before it).
    pub(crate) struct BufferSignal {
        event: nuvec_gpu::Event,
        issued: std::sync::atomic::AtomicU64,
        done: std::sync::atomic::AtomicBool,
    }

    impl BufferSignal {
        fn new(device: &MetalDevice) -> Result<Self> {
            Ok(Self {
                event: nuvec_gpu::Event::new(device).map_err(backend)?,
                issued: Default::default(),
                done: Default::default(),
            })
        }

        fn next(&self) -> u64 {
            self.issued
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                + 1
        }

        /// Waits until the command buffer has signalled `value`; an error if it completed
        /// without (its GPU work failed).
        pub(crate) fn wait(&self, value: u64) -> Result<()> {
            use std::sync::atomic::Ordering;
            loop {
                if self.event.wait(value, std::time::Duration::from_millis(5)) {
                    return Ok(());
                }
                if self.done.load(Ordering::Acquire) {
                    if self.event.value() >= value {
                        return Ok(());
                    }
                    return Err(Error::Backend(
                        "the GPU work producing this collective's input failed".into(),
                    ));
                }
            }
        }
    }

    /// Commits `deferred` once every collective of `gates` is done.
    fn commit_after(
        mut gates: Vec<(Arc<dyn std::any::Any + Send + Sync>, u64)>,
        deferred: nuvec_gpu::Deferred,
    ) {
        match gates.pop() {
            None => deferred.commit(),
            Some((worker, value)) => crate::distributed::after_gpu(&*worker, value, move || {
                commit_after(gates, deferred)
            }),
        }
    }

    pub(crate) struct GpuEval {
        device: Option<&'static MetalDevice>,
        cmd: Option<CommandBuffer>,
        dispatches: usize,
        /// Dispatches at which the open command buffer is committed (chosen at the first
        /// dispatch).
        limit: Option<usize>,
        /// Outputs encoded into the open command buffer.
        chunk: Chunk,
        /// Whether the open chunk holds an output of at least [`LARGE`] bytes: unreferenced
        /// outputs are then released after every dispatch, not only at commits.
        large: bool,
        /// Every pending output of this evaluation, for consumers encoded later.
        index: NodeMap<*const Node, (Weak<Node>, Vec<Data>)>,
        shared: Arc<Shared>,
        /// This evaluation's committed command buffers.
        submitted: Vec<Pending>,
        /// Other evaluations' in-flight outputs that deferred views of the open chunk read.
        foreign: Vec<crate::Array>,
        /// Failure cells of other evaluations' chunks whose in-flight outputs the open
        /// chunk reads.
        reads: Vec<ChunkStatus>,
        /// Failure cells of the collectives the open chunk waits for.
        collectives: Vec<CollectiveStatus>,
        /// The open command buffer's collective input signals.
        signal: Option<Arc<BufferSignal>>,
        /// The collectives whose results the open command buffer reads, as (worker, value):
        /// it is committed only once they are done.
        gates: Vec<(Arc<dyn std::any::Any + Send + Sync>, u64)>,
        /// Holds back the dispatch policy's commits (between a collective's input copy and
        /// its signal).
        hold: bool,
        /// The device's system allocations when the open command buffer began.
        made: u64,
        /// The last element-wise pipeline (name, in-place slot): chains repeat it.
        last_elementwise: Option<(String, Option<usize>, nuvec_gpu::Pipeline)>,
    }

    fn backend(e: nuvec_gpu::GpuError) -> Error {
        Error::Backend(e.to_string())
    }

    /// Elements one threadgroup folds per slice in a split reduction.
    const SLICE: usize = 4096;

    /// Slices per output for a reduction of `n` elements into `groups` outputs: several
    /// when there are too few outputs to occupy the GPU, each slice non-empty.
    fn slices(groups: usize, n: usize) -> usize {
        if groups >= 64 || n <= 2 * SLICE {
            return 1;
        }
        let wanted = n.div_ceil(SLICE).min(1024 / groups.max(1)).max(1);
        n.div_ceil(n.div_ceil(wanted))
    }

    /// Kept and reduced dimensions of a reduction's input.
    struct Layout<'a> {
        offset: isize,
        ks: &'a [usize],
        kt: &'a [isize],
        rs: &'a [usize],
        rt: &'a [isize],
    }

    /// `GEMMParams` (MLX steel), with the trailing padding Metal's layout has.
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct GemmParams {
        m: i32,
        n: i32,
        k: i32,
        lda: i32,
        ldb: i32,
        ldd: i32,
        tiles_n: i32,
        tiles_m: i32,
        batch_stride_a: i64,
        batch_stride_b: i64,
        batch_stride_d: i64,
        swizzle_log: i32,
        gemm_k_iterations_aligned: i32,
        batch_ndim: i32,
        _pad: i32,
    }

    /// Scalar arguments shared with the wide GEMV Metal kernel.
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct WideGemvParams {
        m: i32,
        n: i32,
        k: i32,
        matrix_ld: i32,
        vector_ld: i32,
        batch_ndim: i32,
        bias_ld: i64,
        bias_fd: i64,
        alpha: f32,
        beta: f32,
    }

    /// `GEMMSpiltKParams` (MLX steel).
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct SplitKParams {
        m: i32,
        n: i32,
        k: i32,
        lda: i32,
        ldb: i32,
        ldc: i32,
        tiles_n: i32,
        tiles_m: i32,
        partitions: i32,
        partition_stride: i32,
        partition_size: i32,
        swizzle_log: i32,
        gemm_k_iterations_aligned: i32,
    }

    /// `AttnParams` (MLX steel attention).
    #[repr(C)]
    #[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
    struct AttnParams {
        b: i32,
        h: i32,
        d: i32,
        ql: i32,
        kl: i32,
        gqa_factor: i32,
        scale: f32,
        nq: i32,
        nk: i32,
        nq_aligned: i32,
        nk_aligned: i32,
        ql_rem: i32,
        kl_rem: i32,
        ql_off: i32,
        q_strides: [i64; 3],
        k_strides: [i64; 3],
        v_strides: [i64; 3],
        o_strides: [i64; 3],
    }

    /// `GEMMAddMMParams` (MLX steel).
    #[repr(C)]
    #[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
    struct AddMmParams {
        ldc: i32,
        fdc: i32,
        batch_stride_c: i64,
        alpha: f32,
        beta: f32,
    }

    enum GemmBuffer<'a> {
        View(&'a nuvec_gpu::Buffer),
        Copy(Buffer),
    }

    /// A GEMM operand: buffer, byte offset, layout of its last two dimensions, batch strides.
    struct Gemmand<'a> {
        buffer: GemmBuffer<'a>,
        offset: usize,
        transposed: bool,
        ld: i32,
        batch_strides: Vec<isize>,
    }

    impl<'a> Gemmand<'a> {
        /// The operand as it is, if its last two dimensions (`rows × cols`) are row-major
        /// (`transposed = false`) or column-major, with non-negative strides (MLX's
        /// `check_transpose`; size-1 dimensions fit either).
        fn view((meta, data): Operand<'a>, rows: usize, cols: usize) -> Option<Self> {
            let nd = meta.shape.len();
            if meta.strides.iter().any(|&s| s < 0) || data.offset < 0 {
                return None;
            }
            let (sr, sc) = (meta.strides[nd - 2], meta.strides[nd - 1]);
            let (transposed, ld) = if sc == 1 || cols == 1 {
                (false, if rows == 1 { cols as isize } else { sr })
            } else if sr == 1 || rows == 1 {
                (true, if cols == 1 { rows as isize } else { sc })
            } else {
                return None;
            };
            Some(Self {
                buffer: GemmBuffer::View(data.buffer.metal()?),
                offset: data.offset as usize * meta.dtype.size(),
                transposed,
                ld: i32::try_from(ld).ok()?,
                batch_strides: meta.strides[..nd - 2].to_vec(),
            })
        }

        fn arg(&self) -> Arg<'_> {
            match &self.buffer {
                GemmBuffer::View(b) => Arg::Read(b, self.offset),
                GemmBuffer::Copy(b) => Arg::Read(b.metal().expect("device storage"), 0),
            }
        }
    }

    /// Whether consecutive batch matrices begin `matrix_stride` elements apart.
    fn batch_strides_follow(shape: &[usize], strides: &[isize], mut matrix_stride: isize) -> bool {
        for (&d, &s) in shape.iter().zip(strides).rev() {
            if d > 1 && s != matrix_stride {
                return false;
            }
            matrix_stride = matrix_stride.saturating_mul(d as isize);
        }
        true
    }

    /// How the few-row kernel takes `m ≥ 2` row-exact rows: groups of `(rows, r, s)` — `rows`
    /// rows, `r` per threadgroup, `s` outputs per SIMD-group — in order, as fastest on an M4
    /// Pro (`just bench-rows`): triples at 8 bits; at 3 and 6 bits triples for multiples of
    /// three, else fours; at 4 bits pairs (one triple at two outputs for an odd count); other
    /// widths pairs (one triple for an odd count).
    fn row_groups(m: usize, bits: usize) -> Vec<(usize, usize, usize)> {
        let mut groups = Vec::new();
        let mut add = |rows: usize, r: usize, s: usize| {
            if rows > 0 {
                groups.push((rows, r, s));
            }
        };
        match bits {
            8 => {
                let threes = match m % 3 {
                    0 => m,
                    1 => m - 4,
                    _ => m - 2,
                };
                add(threes, 3, 4);
                add(m - threes, 2, 4);
            }
            3 | 6 if m.is_multiple_of(3) => add(m, 3, 4),
            3 | 6 => {
                let (fours, rest) = match m % 4 {
                    1 => (m - 5, 5),
                    r => (m - r, r),
                };
                add(fours, 4, 4);
                match rest {
                    5 => {
                        add(3, 3, 4);
                        add(2, 2, 4);
                    }
                    3 => add(3, 3, 4),
                    r => add(r, 2, 4),
                }
            }
            4 => {
                let odd = m % 2;
                add(3 * odd, 3, 2);
                add(m - 3 * odd, 2, 4);
            }
            _ => {
                let odd = m % 2;
                add(3 * odd, 3, 4);
                add(m - 3 * odd, 2, 4);
            }
        }
        groups
    }

    /// A matrix-vector kernel's block shape (MLX's choice in `gemv_axbpy`/`gemv`).
    struct GemvConfig {
        kind: &'static str,
        bm: usize,
        bn: usize,
        sm: usize,
        sn: usize,
        tm: usize,
        tn: usize,
        /// Outputs per threadgroup.
        per_group: usize,
    }

    /// The block shape of a product of a vector of `in_len` with a matrix giving
    /// `out_len` outputs, read along its rows (`gemv`) or columns (`gemv_t`,
    /// `transpose_mat`). Independent of how many vectors a call multiplies, so one-row and
    /// multi-row products share it.
    fn gemv_config(transpose_mat: bool, in_len: usize, out_len: usize) -> GemvConfig {
        let (mut bm, mut bn, mut sm, mut sn, mut tm, mut tn) = (1, 1, 1, 32, 4, 4);
        let (kind, per_group) = if transpose_mat {
            (sm, sn) = if in_len >= 8192 && out_len >= 2048 {
                (4, 8)
            } else {
                (8, 4)
            };
            bn = if out_len >= 2048 {
                16
            } else if out_len >= 512 {
                4
            } else {
                2
            };
            tn = if out_len < tn { 1 } else { tn };
            ("gemv_t", bn * sn * tn)
        } else {
            bm = if out_len >= 4096 { 8 } else { 4 };
            if in_len <= 64 {
                (bm, sm, sn) = (1, 8, 4);
            } else if in_len >= 16 * out_len {
                (bm, bn) = (1, 8);
            }
            tm = if out_len < tm { 1 } else { tm };
            ("gemv", bm * sm * tm)
        };
        GemvConfig {
            kind,
            bm,
            bn,
            sm,
            sn,
            tm,
            tn,
            per_group,
        }
    }

    /// The NAX GEMM's output tile for an `m × n` product: 64 × 64, or 16- or 32-row (or
    /// column) tiles when a side is shorter (`nax/gemm.metal`'s instantiations).
    fn nax_tile(m: usize, n: usize) -> (usize, usize) {
        let thin = |x: usize| if x > 16 { 32 } else { 16 };
        match (m >= 64, n >= 64) {
            (true, true) => (64, 64),
            (false, true) => (thin(m), 64),
            (true, false) => (64, thin(n)),
            (false, false) => (32, 32),
        }
    }

    /// MLX's tile choice (`GEMM_TPARAM_MACRO`) by GPU class letter: `(bm, bn, bk, wm, wn)`.
    #[allow(clippy::too_many_arguments)]
    fn gemm_tiles(
        class: char,
        dtype: DType,
        transpose_a: bool,
        transpose_b: bool,
        out_elements: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> (usize, usize, usize, usize, usize) {
        let half = dtype != DType::F32;
        let nt = !transpose_a && transpose_b;
        match class {
            // Small devices.
            'g' | 'p' if nt => (64, 32, 32, 2, 2),
            'g' | 'p' if half => (64, 64, 16, 1, 2),
            'g' | 'p' => (64, 64, 16, 2, 2),
            // Large devices.
            'd' if out_elements >= 1 << 20 => match (half, 2 * m.max(n) > k, nt) {
                (true, true, _) => (64, 64, 16, 1, 2),
                (true, false, true) => (64, 32, 32, 2, 2),
                (true, false, false) => (32, 64, 16, 1, 2),
                (false, ..) => (64, 64, 16, 2, 2),
            },
            'd' => match (half, nt) {
                (true, true) => (64, 32, 32, 2, 2),
                (true, false) => (64, 64, 16, 1, 2),
                (false, true) => (32, 64, 16, 1, 2),
                (false, false) => (64, 32, 32, 2, 2),
            },
            // Medium devices.
            _ => (64, 64, 16, 2, 2),
        }
    }

    /// How an element-wise operand maps onto the output's row-major index.
    enum Mode {
        /// Same layout as the output.
        Flat,
        /// A single element, broadcast.
        Scalar,
        /// Anything else.
        Strided,
    }

    fn mode(meta: &Output, out_shape: &[usize]) -> Mode {
        // A broadcast scalar has the output's size but only zero strides: one element.
        if meta.size == 1 || meta.strides.iter().all(|&s| s == 0) {
            Mode::Scalar
        } else if meta.flags.row_contiguous && meta.shape.as_slice() == out_shape {
            Mode::Flat
        } else {
            Mode::Strided
        }
    }

    fn bytes<T: bytemuck::Pod>(x: &T) -> Vec<u8> {
        bytemuck::bytes_of(x).to_vec()
    }

    /// Shape as `i32`s, never empty (Metal rejects zero-length inline data).
    fn shape_bytes(shape: &[usize]) -> Vec<u8> {
        let v: Vec<i32> = if shape.is_empty() {
            vec![1]
        } else {
            shape.iter().map(|&d| d as i32).collect()
        };
        bytemuck::cast_slice(&v).to_vec()
    }

    fn strides_bytes(strides: &[isize]) -> Vec<u8> {
        let v: Vec<i64> = if strides.is_empty() {
            vec![0]
        } else {
            strides.iter().map(|&s| s as i64).collect()
        };
        bytemuck::cast_slice(&v).to_vec()
    }

    fn unary_name(op: UnaryOp) -> &'static str {
        match op {
            UnaryOp::Negative => "neg",
            UnaryOp::Abs => "abs",
            UnaryOp::Exp => "exp",
            UnaryOp::Log => "log",
            UnaryOp::Sqrt => "sqrt",
            UnaryOp::Sin => "sin",
            UnaryOp::Cos => "cos",
            UnaryOp::Tanh => "tanh",
            UnaryOp::Sigmoid => "sigmoid",
            UnaryOp::Conjugate => "conj",
            op => op.name(),
        }
    }

    fn binary_name(op: BinaryOp) -> &'static str {
        match op {
            BinaryOp::Add => "add",
            BinaryOp::Subtract => "sub",
            BinaryOp::Multiply => "mul",
            BinaryOp::Divide => "div",
            BinaryOp::Maximum => "max",
            BinaryOp::Minimum => "min",
            BinaryOp::LogAddExp => "logaddexp",
            BinaryOp::FloorDivide => "floor_divide",
            BinaryOp::Power => "power",
            BinaryOp::Equal => "eq",
            BinaryOp::NotEqual => "ne",
            BinaryOp::Less => "lt",
            BinaryOp::LessEqual => "le",
            BinaryOp::Greater => "gt",
            BinaryOp::GreaterEqual => "ge",
            op => op.name(),
        }
    }

    fn is_float(d: DType) -> bool {
        matches!(d, DType::F16 | DType::BF16 | DType::F32)
    }

    /// The kernel family suffix for element size `bytes`.
    fn bits(bytes: usize) -> usize {
        bytes * 8
    }

    /// A 3-D copy's geometry in 16-byte units when the innermost dimension is contiguous
    /// in every layout and every stride and offset is a multiple of the unit (fewer, wider
    /// memory accesses); the element width in bits to copy with.
    fn widen(
        size: usize,
        shape: &mut [usize],
        strides: &mut [&mut Vec<isize>],
        offsets: &mut [&mut isize],
    ) -> usize {
        let n = 16 / size;
        let last = shape.len() - 1;
        let aligned = n > 1
            && shape[last].is_multiple_of(n)
            && strides
                .iter()
                .all(|s| s[last] == 1 && s[..last].iter().all(|&x| x.rem_euclid(n as isize) == 0))
            && offsets.iter().all(|o| o.rem_euclid(n as isize) == 0);
        if !aligned {
            return bits(size);
        }
        shape[last] /= n;
        for s in strides.iter_mut() {
            for x in &mut s[..last] {
                *x /= n as isize;
            }
        }
        for o in offsets.iter_mut() {
            **o /= n as isize;
        }
        128
    }

    /// An operand of the quantized kernels: its buffer and byte offset, in a layout the
    /// kernels read (MLX's `ensure_row_contiguous[_matrix]`).
    struct Packed<'a> {
        buffer: GemmBuffer<'a>,
        offset: usize,
        shape: Vec<usize>,
        strides: Vec<isize>,
    }

    impl<'a> Packed<'a> {
        /// A whole new buffer (no shape: read through [`Packed::arg`] only).
        fn owned(buffer: Buffer) -> Self {
            Self {
                buffer: GemmBuffer::Copy(buffer),
                offset: 0,
                shape: Vec::new(),
                strides: Vec::new(),
            }
        }

        /// `p` read from `bytes` further on.
        fn offset(p: &'a Packed<'_>, bytes: usize) -> Packed<'a> {
            let b = match &p.buffer {
                GemmBuffer::View(b) => *b,
                GemmBuffer::Copy(b) => b.metal().expect("device storage"),
            };
            Packed {
                buffer: GemmBuffer::View(b),
                offset: p.offset + bytes,
                shape: Vec::new(),
                strides: Vec::new(),
            }
        }
    }

    /// Winograd for 3 × 3 convolutions (`NUVEC_CONV_WINOGRAD`, as MLX's `MLX_CONV_WINOGRAD`):
    /// `0` off; `fast` MLX's half-precision tiles for float16 and bfloat16 (MLX's speed and
    /// bits, up to 2% and 13% of the output's scale off); otherwise float32 tiles, as
    /// accurate as the direct convolution.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Winograd {
        Off,
        Accurate,
        Fast,
    }

    fn winograd_mode() -> Winograd {
        static MODE: std::sync::OnceLock<Winograd> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| match std::env::var("NUVEC_CONV_WINOGRAD").as_deref() {
            Ok("0") => Winograd::Off,
            Ok("fast") => Winograd::Fast,
            _ => Winograd::Accurate,
        })
    }

    /// `⌈a / b⌉` for positive `i32`s.
    fn cdiv(a: i32, b: i32) -> i32 {
        (a + b - 1) / b
    }

    /// MLX's `MLXConvParams<2>` or `<3>` for a [`FastOp::Conv`](crate::fast::imp::FastOp::Conv)
    /// over contiguous operands (a 1-D convolution as 2-D with a unit width, as MLX).
    #[derive(Clone)]
    struct MlxConv {
        /// Whether the padding after each axis equals the padding before it.
        symmetric: bool,
        spatial: usize,
        one_d: bool,
        n: i32,
        c: i32,
        o: i32,
        is: Vec<i32>,
        ws: Vec<i32>,
        os: Vec<i32>,
        str: Vec<i32>,
        pad: Vec<i32>,
        kdil: Vec<i32>,
        idil: Vec<i32>,
        ins: Vec<i64>,
        wts: Vec<i64>,
        outs: Vec<i64>,
        groups: i32,
        flip: bool,
    }

    impl MlxConv {
        fn new(x: &Output, w: &Output, o: &Output, op: &crate::fast::imp::FastOp) -> Result<Self> {
            let crate::fast::imp::FastOp::Conv {
                stride,
                pad_lo,
                pad_hi,
                kernel_dilation,
                input_dilation,
                groups,
                flip,
            } = op
            else {
                unreachable!("a convolution")
            };
            let int = |v: usize| {
                i32::try_from(v).map_err(|_| Error::InvalidArgument("conv: too large".into()))
            };
            let d = stride.len();
            let ints = |v: &[usize]| v.iter().map(|&v| int(v)).collect::<Result<Vec<i32>>>();
            let mut is = ints(&x.shape[1..=d])?;
            let mut ws = ints(&w.shape[1..=d])?;
            let mut os = ints(&o.shape[1..=d])?;
            let mut st = ints(stride)?;
            let mut pad = pad_lo.iter().map(|&p| p as i32).collect::<Vec<_>>();
            let mut kdil = ints(kernel_dilation)?;
            let mut idil = ints(input_dilation)?;
            let contiguous = |shape: &[usize]| -> Vec<i64> {
                let mut s = vec![1i64; shape.len()];
                for i in (0..shape.len() - 1).rev() {
                    s[i] = s[i + 1] * shape[i + 1] as i64;
                }
                s
            };
            let (mut ins, mut wts, mut outs) = (
                contiguous(&x.shape),
                contiguous(&w.shape),
                contiguous(&o.shape),
            );
            let one_d = d == 1;
            if one_d {
                // [N, L, C] as [N, L, 1, C] with a zero width stride (MLX's `conv_1D_gpu`).
                for v in [&mut is, &mut ws, &mut os, &mut st, &mut kdil, &mut idil] {
                    v.push(1);
                }
                pad.push(0);
                for s in [&mut ins, &mut wts, &mut outs] {
                    s.insert(2, 0);
                }
            }
            Ok(Self {
                symmetric: pad_lo == pad_hi,
                spatial: if d == 3 { 3 } else { 2 },
                one_d,
                n: int(x.shape[0])?,
                c: int(x.shape[d + 1])?,
                o: int(w.shape[0])?,
                is,
                ws,
                os,
                str: st,
                pad,
                kdil,
                idil,
                ins,
                wts,
                outs,
                groups: int(*groups)?,
                flip: *flip,
            })
        }

        /// The parameters with `c` input channels (MLX's `with_padded_channels`, inputs only).
        fn with_channels(&self, c: i32) -> Self {
            let mut q = self.clone();
            let scale = |s: &mut Vec<i64>| {
                let last = s.len() - 1;
                for v in &mut s[..last] {
                    *v = *v / i64::from(self.c) * i64::from(c);
                }
            };
            scale(&mut q.ins);
            scale(&mut q.wts);
            q.c = c;
            q
        }

        /// MLX's `winograd_padded_size`: the input padded to whole 6 × 6 output tiles.
        fn winograd_padded(&self) -> (i32, i32) {
            let side = |i: usize| 6 * cdiv(self.is[i] + 2 * self.pad[i] - 2, 6) + 2;
            (side(0), side(1))
        }

        /// The C layout: the `int`s, the `int64_t` strides aligned to 8, `groups`, `flip`,
        /// padded to 8.
        fn bytes(&self) -> Vec<u8> {
            let mut b: Vec<u8> = Vec::with_capacity(224);
            for v in [self.n, self.c, self.o] {
                b.extend(v.to_ne_bytes());
            }
            for v in [
                &self.is, &self.ws, &self.os, &self.str, &self.pad, &self.kdil, &self.idil,
            ] {
                for x in v.iter() {
                    b.extend(x.to_ne_bytes());
                }
            }
            b.resize(b.len().next_multiple_of(8), 0);
            for v in [&self.ins, &self.wts, &self.outs] {
                for x in v.iter() {
                    b.extend(x.to_ne_bytes());
                }
            }
            b.extend(self.groups.to_ne_bytes());
            b.push(u8::from(self.flip));
            b.resize(b.len().next_multiple_of(8), 0);
            b
        }
    }

    /// The `nuvec_arange_*` kernel's `start` and `step` bytes, if its arithmetic is exact:
    /// then the GPU writes nuvec's CPU values (float64, rounded once). Floats: both bounds
    /// are integers in units of some `2^-k` and every value stays below 2^24 units, so float32
    /// holds each product and sum exactly. Integers: integral bounds with every value in the
    /// dtype's range (and float64's exact integers).
    fn arange_args(primitive: &Primitive) -> Option<(Vec<u8>, Vec<u8>)> {
        let Primitive::Arange {
            start,
            step,
            len,
            dtype,
        } = primitive
        else {
            return None;
        };
        let (start, step) = (f64::from_bits(*start), f64::from_bits(*step));
        let last = len.checked_sub(1)? as f64;
        if !start.is_finite() || !step.is_finite() {
            return None;
        }
        const EXACT: f64 = (1u64 << 24) as f64;
        if matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            let scale = (0..64)
                .map(|k| 2f64.powi(k))
                .find(|s| (start * s).fract() == 0.0 && (step * s).fract() == 0.0)?;
            let reach = (start * scale).abs() + last * (step * scale).abs();
            return (reach < EXACT).then(|| {
                (
                    (start as f32).to_ne_bytes().to_vec(),
                    (step as f32).to_ne_bytes().to_vec(),
                )
            });
        }
        let end = start + last * step;
        let (lo, hi) = match dtype {
            DType::I8 => (i8::MIN as f64, i8::MAX as f64),
            DType::I16 => (i16::MIN as f64, i16::MAX as f64),
            DType::I32 => (i32::MIN as f64, i32::MAX as f64),
            DType::I64 => (i64::MIN as f64, i64::MAX as f64),
            DType::U8 => (0.0, u8::MAX as f64),
            DType::U16 => (0.0, u16::MAX as f64),
            DType::U32 => (0.0, u32::MAX as f64),
            DType::U64 => (0.0, u64::MAX as f64),
            _ => return None,
        };
        let fits = |v: f64| v.fract() == 0.0 && v.abs() < 2f64.powi(53) && v >= lo && v <= hi;
        (step.fract() == 0.0 && fits(start) && fits(end)).then(|| {
            (
                (start as i64).to_ne_bytes().to_vec(),
                (step as i64).to_ne_bytes().to_vec(),
            )
        })
    }

    /// Metal's name of a kernel dtype.
    fn msl_type(dtype: DType) -> &'static str {
        match dtype {
            DType::F16 => "half",
            DType::BF16 => "bfloat",
            _ => "float",
        }
    }

    /// mlx-lm's generic gated delta kernel (`_make_gated_delta_kernel`, scalar gates, no
    /// mask; MIT, Apple): one SIMD-group per value row, `Dk / 32` state values per lane.
    const GATED_DELTA: &str = r#"
        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;

        auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
        y += b_idx * T * Hv * Dv + hv_idx * Dv;

        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_idx = thread_position_in_grid.y;
        if (dv_idx >= Dv) {
          return;
        }

        auto i_state = state_in + (n * Dv + dv_idx) * Dk;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk;

        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          state[i] = static_cast<float>(i_state[s_idx]);
        }

        auto g_ = g + b_idx * T * Hv;
        auto beta_ = beta + b_idx * T * Hv;

        for (int t = 0; t < T; ++t) {
          float kv_mem = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] * static_cast<float>(g_[hv_idx]);
            kv_mem += state[i] * static_cast<float>(k_[s_idx]);
          }
          kv_mem = simd_sum(kv_mem);

          auto delta = (static_cast<float>(v_[dv_idx]) - kv_mem) * static_cast<float>(beta_[hv_idx]);

          float out = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] + static_cast<float>(k_[s_idx]) * delta;
            out += state[i] * static_cast<float>(q_[s_idx]);
          }
          out = simd_sum(out);
          if (thread_index_in_simdgroup == 0) {
            y[dv_idx] = static_cast<InT>(out);
          }
          q_ += Hk * Dk;
          k_ += Hk * Dk;
          v_ += Hv * Dv;
          y += Hv * Dv;
          g_ += Hv;
          beta_ += Hv;
        }
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          o_state[s_idx] = static_cast<StT>(state[i]);
        }
"#;

    /// Whether the packed gated delta kernel may run: mlx-lm's `MLX_GDN_PACKED` switch,
    /// read once (`0` keeps every shape on the generic kernel, for A/B checks).
    fn gdn_packed_enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("MLX_GDN_PACKED").as_deref() != Ok("0"))
    }

    /// mlx-lm's packed gated delta kernel (`_make_gated_delta_packed_kernel`, `Dk = 128`,
    /// float32 gates and state; MIT, Apple): four lanes per value row, eight rows per
    /// SIMD-group, the same reduction tree as the generic kernel.
    const GATED_DELTA_PACKED: &str = r#"
        constexpr int lanes_per_row = 4;
        constexpr int rows_per_simdgroup = 32 / lanes_per_row;
        constexpr int values_per_lane = Dk / lanes_per_row;
        constexpr int partials_per_lane = values_per_lane / 4;

        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);

        auto lane = thread_index_in_simdgroup;
        auto row_in_simdgroup = lane / lanes_per_row;
        auto lane_in_row = lane & (lanes_per_row - 1);
        auto row_group = thread_position_in_grid.y;
        auto dv_idx = row_group * rows_per_simdgroup + row_in_simdgroup;

        auto q_ = q + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
        auto k_ = k + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
        auto v_ = v + (b_idx * T * Hv + hv_idx) * Dv;
        y += (b_idx * T * Hv + hv_idx) * Dv;

        auto i_state = state_in + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;

        float state[values_per_lane];
        for (int i = 0; i < values_per_lane; ++i) {
          state[i] = static_cast<float>(i_state[i]);
        }

        auto g_ = g + b_idx * T * Hv;
        auto beta_ = beta + b_idx * T * Hv;

        for (int t = 0; t < T; ++t) {
          float gt = static_cast<float>(g_[hv_idx]);
          float part[partials_per_lane];
          for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
              int e = pb * 4 + i;
              state[e] = state[e] * gt;
              acc += state[e] * static_cast<float>(k_[e]);
            }
            part[pb] = acc;
          }
          float kv_mem =
              ((part[0] + part[1]) + (part[2] + part[3])) +
              ((part[4] + part[5]) + (part[6] + part[7]));
          kv_mem += simd_shuffle_xor(kv_mem, 1);
          kv_mem += simd_shuffle_xor(kv_mem, 2);

          auto delta =
              (static_cast<float>(v_[dv_idx]) - kv_mem) *
              static_cast<float>(beta_[hv_idx]);

          for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
              int e = pb * 4 + i;
              state[e] = state[e] + static_cast<float>(k_[e]) * delta;
              acc += state[e] * static_cast<float>(q_[e]);
            }
            part[pb] = acc;
          }
          float out =
              ((part[0] + part[1]) + (part[2] + part[3])) +
              ((part[4] + part[5]) + (part[6] + part[7]));
          out += simd_shuffle_xor(out, 1);
          out += simd_shuffle_xor(out, 2);
          if (lane_in_row == 0) {
            y[dv_idx] = static_cast<InT>(out);
          }

          q_ += Hk * Dk;
          k_ += Hk * Dk;
          v_ += Hv * Dv;
          y += Hv * Dv;
          g_ += Hv;
          beta_ += Hv;
        }

        for (int i = 0; i < values_per_lane; ++i) {
          o_state[i] = static_cast<StT>(state[i]);
        }
"#;

    /// The final state store of [`GATED_DELTA`] and its output pointer.
    const GENERIC_STORE: &str = "        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          o_state[s_idx] = static_cast<StT>(state[i]);
        }
";
    const GENERIC_STATE: (&str, &str) = (
        "auto o_state = state_out + (n * Dv + dv_idx) * Dk;",
        "auto o_state = state_out + ((b_idx * T * Hv + hv_idx) * Dv + dv_idx) * Dk;",
    );
    /// The final state store of [`GATED_DELTA_PACKED`] and its output pointer.
    const PACKED_STORE: &str = "        for (int i = 0; i < values_per_lane; ++i) {
          o_state[i] = static_cast<StT>(state[i]);
        }
";
    const PACKED_STATE: (&str, &str) = (
        "auto o_state = state_out + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;",
        "auto o_state = state_out + ((b_idx * T * Hv + hv_idx) * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;",
    );

    /// A generic gated delta kernel body with a gate per head and key dimension (`g` is
    /// `[B, T, Hv, Dk]`), as MLX's sequential kernel reads vector gates.
    fn vector_gates(body: &str) -> String {
        let edits = [
            (
                "auto g_ = g + b_idx * T * Hv;",
                "auto g_ = g + b_idx * T * Hv * Dk;",
            ),
            ("g_[hv_idx]", "g_[hv_idx * Dk + s_idx]"),
            ("g_ += Hv;", "g_ += Hv * Dk;"),
        ];
        edits.iter().fold(body.to_owned(), |body, (from, to)| {
            assert!(
                body.matches(from).count() == 1,
                "gated delta kernel source changed"
            );
            body.replace(from, to)
        })
    }

    /// The state handling of a gated delta kernel.
    #[derive(Clone, Copy)]
    enum DeltaMode {
        /// The final state, from its own input.
        Final,
        /// Every step's state (`[B, T, ...]`).
        Steps,
        /// States at `slots[b]` of a pool, read and written in place.
        Slots,
    }

    /// A gated delta kernel body reading and writing sequence `b`'s state at slot
    /// `slots[b]` of a state pool (`[slots, Hv, Dv, Dk]`): each thread reads its state
    /// elements first and writes the same ones last, so the pool is updated in place.
    fn at_slots(body: &str) -> String {
        let from = "(n * Dv + dv_idx) * Dk";
        let to = "((slots[b_idx] * Hv + hv_idx) * Dv + dv_idx) * Dk";
        assert!(
            body.matches(from).count() == 2,
            "gated delta kernel source changed"
        );
        body.replace(from, to)
    }

    /// A gated delta kernel body that stores the state after every step (`[B, T, Hv, Dv,
    /// Dk]`) instead of once at the end: the final store moves into the step loop, before
    /// the pointers advance, and the output pointer starts at step 0 of `[B, T, ...]`. The
    /// arithmetic is untouched, so outputs and states equal the plain kernel's.
    fn every_step(body: &str, store: &str, (state, state_steps): (&str, &str)) -> String {
        let advance = "          q_ += Hk * Dk;";
        assert!(
            body.matches(store).count() == 1
                && body.matches(state).count() == 1
                && body.matches(advance).count() == 1,
            "gated delta kernel source changed"
        );
        let in_loop = format!(
            "  {}        o_state += Hv * Dv * Dk;\n",
            store.replace("\n  ", "\n    ")
        );
        body.replace(store, "")
            .replace(state, state_steps)
            .replace(advance, &format!("{in_loop}{advance}"))
    }

    impl Packed<'_> {
        fn arg(&self) -> Arg<'_> {
            match &self.buffer {
                GemmBuffer::View(b) => Arg::Read(b, self.offset),
                GemmBuffer::Copy(b) => Arg::Read(b.metal().expect("device storage"), 0),
            }
        }

        fn row_contiguous(&self) -> bool {
            crate::shape::flags_for(&self.shape, &self.strides).row_contiguous
        }
    }

    /// Pads `shape` and each of `strides` to at least three dimensions.
    fn pad3(shape: &mut Vec<usize>, strides: &mut [&mut Vec<isize>]) {
        while shape.len() < 3 {
            shape.insert(0, 1);
            strides.iter_mut().for_each(|s| s.insert(0, 0));
        }
    }

    /// MLX's `get_block_dims`: power-of-two threadgroup sides with at most 1024 threads, or
    /// `max` where the pipeline allows fewer.
    fn block_dims(dims: [usize; 3], max: usize) -> [usize; 3] {
        let most = max.max(1).ilog2().min(10);
        let mut pows = [0usize; 3];
        let mut sum = 0;
        loop {
            let before = sum;
            for i in 0..3 {
                if sum == most {
                    return pows.map(|p| 1 << p);
                }
                if dims[i] >= 1 << (pows[i] + 1) {
                    pows[i] += 1;
                    sum += 1;
                }
            }
            if sum == before {
                return pows.map(|p| 1 << p);
            }
        }
    }

    /// Threads per row for MLX's single-row kernels: whole simdgroups covering the row at
    /// `reads` values per thread.
    fn row_threads(axis: usize, reads: usize) -> usize {
        axis.div_ceil(reads).div_ceil(32) * 32
    }

    /// Whether a grid of `shape` (also the output's row-contiguous layout) and operands at
    /// `(offset, strides)` (in elements) stay below 2^31 elements, for 32-bit offsets.
    fn fits32(shape: &[usize], operands: &[(isize, &[isize])]) -> bool {
        let limit = i32::MAX as usize;
        let size: usize = shape.iter().product();
        size < limit
            && operands.iter().all(|(offset, strides)| {
                offset.unsigned_abs()
                    + strides
                        .iter()
                        .zip(shape)
                        .map(|(s, &n)| s.unsigned_abs() * n.saturating_sub(1))
                        .sum::<usize>()
                    < limit
            })
    }

    /// Values per packing unit of `bits`-bit codes (MLX's `get_pack_factor`, in `word` bits).
    fn pack_factor(bits: usize, word: usize) -> usize {
        match bits {
            3 | 5 => 8,
            6 => 4,
            _ => word / bits,
        }
    }

    /// Rows up to which a transposed quantized product runs as matrix-vector products
    /// (MLX's `get_qmv_batch_limit`), by GPU generation and class letter.
    fn qmv_batch_limit(k: usize, n: usize, generation: u32, class: char) -> usize {
        let (small, medium) = (k <= 2048 && n <= 2048, k <= 4096 && n <= 4096);
        let pick = |a, b, c| {
            if small {
                a
            } else if medium {
                b
            } else {
                c
            }
        };
        if generation >= 17 && class != 'd' {
            pick(33, 25, 13)
        } else if generation >= 15 && class != 'd' {
            pick(13, 15, 13)
        } else if class == 'd' {
            pick(32, 18, 12)
        } else if generation >= 13 {
            pick(
                14,
                10,
                if generation == 13 && class == 's' {
                    7
                } else {
                    6
                },
            )
        } else {
            pick(18, 12, 10)
        }
    }

    impl GpuEval {
        pub(crate) fn new() -> Self {
            GpuEval {
                device: None,
                cmd: None,
                dispatches: 0,
                limit: None,
                chunk: Vec::new(),
                large: false,
                index: NodeMap::default(),
                shared: Arc::default(),
                submitted: Vec::new(),
                foreign: Vec::new(),
                reads: Vec::new(),
                collectives: Vec::new(),
                gates: Vec::new(),
                signal: None,
                hold: false,
                made: 0,
                last_elementwise: None,
            }
        }

        fn device(&mut self) -> Option<&'static MetalDevice> {
            if self.device.is_none() {
                self.device = MetalDevice::shared();
                self.made = self.device.map_or(0, |d| d.system_allocations());
            }
            self.device
        }

        /// Whether `device` is the GPU this evaluator drives.
        pub(crate) fn available(&self, device: Device) -> bool {
            device.kind == DeviceKind::Gpu && device.index == 0 && MetalDevice::shared().is_some()
        }

        /// Whether a GPU kernel exists for `primitive` on these operands.
        pub(crate) fn supports(
            &self,
            primitive: &Primitive,
            operands: &[Operand<'_>],
            outputs: &[Output],
        ) -> bool {
            let fits = |m: &Output| m.size < u32::MAX as usize;
            if !operands.iter().all(|(_, d)| d.buffer.metal().is_some()) {
                return false;
            }
            if !(operands.iter().all(|(m, _)| fits(m)) && outputs.iter().all(fits))
                && !large_supported(primitive, operands, outputs)
            {
                return false;
            }
            let dtype = operands.first().map(|(m, _)| m.dtype);
            let not64 = |d: DType| d != DType::F64;
            match (primitive, dtype) {
                (Primitive::MetalKernel(_), _) => true,
                (Primitive::Unary(op), Some(d)) => {
                    not64(d)
                        && match op {
                            UnaryOp::Negative => d != DType::Bool,
                            UnaryOp::Abs => true,
                            UnaryOp::Conjugate => d == DType::Complex64,
                            UnaryOp::BitwiseInvert => !is_float(d) && d != DType::Complex64,
                            _ => is_float(d),
                        }
                }
                (Primitive::Binary(op), Some(d)) => {
                    not64(d)
                        && match op {
                            BinaryOp::Divide => is_float(d) || d == DType::Complex64,
                            BinaryOp::LogAddExp | BinaryOp::ArcTan2 => is_float(d),
                            op if op.is_bitwise() => !is_float(d) && d != DType::Complex64,
                            BinaryOp::Add | BinaryOp::Subtract | BinaryOp::Multiply => true,
                            BinaryOp::Equal | BinaryOp::NotEqual => true,
                            _ => d != DType::Complex64,
                        }
                }
                (Primitive::Select, _) => true,
                (Primitive::AsType(to), Some(d)) => not64(d) && not64(*to),
                (
                    Primitive::Reshape(_)
                    | Primitive::Squeeze(_)
                    | Primitive::ExpandDims(_)
                    | Primitive::Copy
                    | Primitive::View(_),
                    _,
                ) => true,
                (Primitive::ToFp8, Some(d)) => is_float(d),
                (Primitive::SortedOffsets { .. }, _) => true,
                (Primitive::FromFp8(d), _) => is_float(*d),
                (Primitive::Reduce { op, .. }, Some(d)) => match op {
                    ReduceOp::And | ReduceOp::Or => d == DType::Bool,
                    ReduceOp::Max | ReduceOp::Min => not64(d) && d != DType::Complex64,
                    ReduceOp::Sum | ReduceOp::Prod => {
                        not64(d) && !matches!(d.category(), Category::Bool | Category::Complex)
                    }
                },
                (Primitive::ArgReduce { .. }, Some(d)) => not64(d) && d != DType::Complex64,
                (Primitive::Matmul | Primitive::AddMM { .. }, Some(d)) => {
                    is_float(d) && operands[0].0.shape.last().is_some_and(|&k| k > 0)
                }
                (Primitive::Quantize { .. }, Some(d)) => is_float(d) && operands[0].0.size > 0,
                (Primitive::Fast(_), Some(d)) => is_float(d) && operands[0].0.size > 0,
                (Primitive::Compiled(_), _) => true,
                (Primitive::Fft(op), _) => fft::supported(op, operands, &outputs[0]),
                (
                    Primitive::GatherAxis { .. }
                    | Primitive::Concatenate { .. }
                    | Primitive::SliceUpdate { .. },
                    _,
                ) => true,
                (Primitive::Sort { .. } | Primitive::ArgSort { .. }, Some(d)) => {
                    // MLX's kernels: integers and the GPU's floats (no bool, f64, complex).
                    !matches!(d, DType::Bool | DType::F64 | DType::Complex64)
                        && operands[0].0.size < i32::MAX as usize
                }
                (Primitive::Scan { op, .. }, Some(d)) => match op {
                    crate::graph::ScanOp::LogAddExp => is_float(d),
                    _ => !matches!(d, DType::Bool | DType::F64 | DType::Complex64),
                },
                (Primitive::ScatterAxis { reduce, .. }, Some(d)) => {
                    *reduce == crate::graph::ScatterReduce::None
                        || matches!(
                            d,
                            DType::F32 | DType::F16 | DType::BF16 | DType::I32 | DType::U32
                        )
                }
                (Primitive::Dequantize { .. }, _) => outputs[0].size > 0,
                (Primitive::RandomBits { .. }, _) => outputs[0].size > 0,
                (Primitive::Arange { .. }, _) => {
                    outputs[0].size > 0 && arange_args(primitive).is_some()
                }
                (Primitive::QuantizedMatmul { .. }, Some(d)) => {
                    is_float(d) && operands[0].0.size > 0 && outputs[0].size > 0
                }
                _ => false,
            }
        }

        /// Encodes `primitive` and returns its (pending) output data.
        pub(crate) fn run(
            &mut self,
            primitive: &Primitive,
            operands: &[Operand<'_>],
            outputs: &[Output],
        ) -> Result<Vec<Data>> {
            if let Primitive::Fast(op) = primitive {
                return self.fast(op, operands, outputs);
            }
            if let Primitive::MetalKernel(call) = primitive {
                return self.metal_kernel(call, operands, outputs);
            }
            if let Primitive::Compiled(fused) = primitive {
                return self.fused(fused, operands, outputs);
            }
            if let Primitive::Quantize { quant } = primitive {
                let (group_size, bits) = quant.checked("quantize")?;
                if quant.mode != crate::QuantMode::Affine {
                    return self.fp_quantize(operands, outputs, quant.mode);
                }
                return self.quantize(operands[0], outputs, group_size, bits);
            }
            let out = &outputs[0];
            let mut buffer = Buffer::try_alloc_gpu(out.size * out.dtype.size())?;
            match primitive {
                Primitive::Unary(_) | Primitive::Binary(_) | Primitive::Select => {
                    let name = Self::elementwise_name(primitive, operands[0].0.dtype, out);
                    self.elementwise(&name, operands, out, &mut buffer)?;
                }
                Primitive::AsType(to) => {
                    let name = format!("nuvec_cast_{}_{}", operands[0].0.dtype.name(), to.name());
                    self.elementwise(&name, operands, out, &mut buffer)?;
                }
                Primitive::ToFp8 => {
                    let name = format!("nuvec_to_fp8_{}", operands[0].0.dtype.name());
                    self.elementwise(&name, operands, out, &mut buffer)?;
                }
                Primitive::SortedOffsets { groups } => {
                    self.sorted_offsets(operands[0], *groups, &mut buffer)?
                }
                Primitive::FromFp8(to) => {
                    let name = format!("nuvec_from_fp8_{}", to.name());
                    self.elementwise(&name, operands, out, &mut buffer)?;
                }
                Primitive::Reshape(_)
                | Primitive::Squeeze(_)
                | Primitive::ExpandDims(_)
                | Primitive::Copy
                | Primitive::View(_) => self.copy(operands[0], &mut buffer)?,
                Primitive::GatherAxis { axis } => {
                    self.gather(operands[0], operands[1], *axis, &mut buffer)?
                }
                Primitive::ScatterAxis { axis, reduce } => {
                    self.copy(operands[0], &mut buffer)?;
                    self.scatter(operands, *axis, *reduce, &mut buffer)?
                }
                Primitive::Concatenate { axis } => {
                    self.concatenate(operands, out, *axis, &mut buffer)?
                }
                Primitive::Sort { axis } => self.sort(operands[0], *axis, false, &mut buffer)?,
                Primitive::ArgSort { axis } => self.sort(operands[0], *axis, true, &mut buffer)?,
                Primitive::Scan {
                    op,
                    axis,
                    reverse,
                    inclusive,
                } => self.scan(*op, operands[0], *axis, (*reverse, *inclusive), &mut buffer)?,
                Primitive::RandomBits { shape, width } => {
                    let per_key = shape.iter().product::<usize>() * usize::from(*width);
                    self.random_bits(operands[0], per_key, &mut buffer)?;
                }
                Primitive::Arange { len, dtype, .. } => {
                    let (start, step) = arange_args(primitive).expect("supported");
                    let out = buffer.metal_mut().expect("device storage");
                    let args = [Arg::bytes(&start), Arg::bytes(&step), Arg::write(out)];
                    self.dispatch(&format!("nuvec_arange_{}", dtype.name()), &args, *len)?;
                }
                Primitive::SliceUpdate { .. } => {
                    self.copy(operands[0], &mut buffer)?;
                    let slices = primitive.dim_slices(out.shape.len())?;
                    let strides = crate::shape::row_contiguous_strides(&out.shape);
                    let (region, delta) = crate::view::slice_geometry(&strides, &slices);
                    self.copy_into(operands[1], &region, delta, &mut buffer)?;
                }
                Primitive::Reduce { op, axes } => {
                    self.reduce(*op, axes, operands[0], &mut buffer)?
                }
                Primitive::ArgReduce { op, axis } => {
                    self.arg_reduce(*op, *axis, operands[0], out, &mut buffer)?
                }
                Primitive::Matmul => self.matmul(operands, out, &mut buffer)?,
                Primitive::Fft(op) => self.fft(op, operands, &mut buffer)?,
                Primitive::AddMM { .. } => {
                    let (alpha, beta) = primitive.addmm_factors();
                    let c = Some((operands[2], alpha, beta));
                    self.gemm(operands[0], operands[1], c, out, &mut buffer)?
                }
                Primitive::Dequantize { quant, .. } => {
                    let (group_size, bits) = quant.checked("dequantize")?;
                    match quant.mode {
                        crate::QuantMode::Affine => {
                            self.dequantize(operands, out, group_size, bits, &mut buffer)?
                        }
                        mode => self.fp_dequantize(operands, out, mode, bits, &mut buffer)?,
                    }
                }
                Primitive::QuantizedMatmul {
                    quant,
                    transpose,
                    rows,
                    row_exact,
                } => {
                    let (group_size, bits) = quant.checked("quantized_matmul")?;
                    if quant.mode == crate::QuantMode::Affine {
                        self.quantized_matmul(
                            operands,
                            out,
                            (group_size, bits, *transpose, *row_exact),
                            &mut buffer,
                        )?
                    } else {
                        self.fp_quantized_matmul(
                            operands,
                            out,
                            *quant,
                            (*transpose, *rows, *row_exact),
                            &mut buffer,
                        )?
                    }
                }
                _ => unreachable!("supports() rejects other primitives"),
            }
            Ok(vec![Data::new(buffer)])
        }

        /// Element-wise kernels: the `_c` variant when every operand is flat or a scalar
        /// (`_cn` from 2^16 elements), else `_g`.
        fn elementwise(
            &mut self,
            base: &str,
            operands: &[Operand<'_>],
            out: &Output,
            buffer: &mut Buffer,
        ) -> Result<()> {
            let metas: Vec<&Output> = operands.iter().map(|(m, _)| *m).collect();
            let datas: Vec<Option<&Data>> = operands.iter().map(|(_, d)| Some(*d)).collect();
            self.elementwise_with(base, &metas, &datas, out, buffer)
        }

        /// The kernel of element-wise `primitive` over operands of dtype `dtype`.
        fn elementwise_name(primitive: &Primitive, dtype: DType, out: &Output) -> String {
            match primitive {
                Primitive::Unary(op) => format!("nuvec_unary_{}_{}", unary_name(*op), dtype.name()),
                Primitive::Binary(op) => {
                    format!("nuvec_binary_{}_{}", binary_name(*op), dtype.name())
                }
                Primitive::Select => format!("nuvec_select_{}", bits(out.dtype.size())),
                _ => unreachable!("an element-wise primitive"),
            }
        }

        /// Element-wise `primitive` written into the donated buffer of its input whose
        /// data is `None` (read through the output pointer: each element is read before it
        /// is written, at the same position).
        pub(crate) fn elementwise_in_place(
            &mut self,
            primitive: &Primitive,
            metas: &[&Output],
            datas: &[Option<&Data>],
            mut base: Data,
            out: &Output,
        ) -> Result<Data> {
            let name = Self::elementwise_name(primitive, metas[0].dtype, out);
            let buffer = Arc::get_mut(&mut base.buffer).expect("donated data has one handle");
            self.elementwise_with(&name, metas, datas, out, buffer)?;
            Ok(base)
        }

        /// Element-wise kernel `base` over operands `metas` with their data (`None`: the
        /// output buffer itself, an in-place operand at offset 0).
        fn elementwise_with(
            &mut self,
            base: &str,
            metas: &[&Output],
            datas: &[Option<&Data>],
            out: &Output,
            buffer: &mut Buffer,
        ) -> Result<()> {
            if out.size == 0 {
                return Ok(());
            }
            let modes: Vec<Mode> = metas.iter().map(|m| mode(m, &out.shape)).collect();
            let general = modes.iter().any(|m| matches!(m, Mode::Strided));
            let mut consts: Vec<Vec<u8>> = datas
                .iter()
                .map(|d| bytes(&(d.map_or(0, |d| d.offset) as i64)))
                .collect();
            let mut grid = None;
            let name = if general {
                let strides: Vec<&[isize]> = metas.iter().map(|m| m.strides.as_slice()).collect();
                let (mut shape, mut collapsed) = collapse(&out.shape, &strides);
                // A 3-D grid: the two innermost dimensions without index divisions.
                pad3(&mut shape, &mut collapsed.iter_mut().collect::<Vec<_>>());
                let mut threads = grid3(&shape).expect("at most 2^32 elements or checked");
                // 32-bit offsets when the output and every operand's reachable offsets
                // stay below 2^31 (64-bit integer products are emulated on Apple GPUs).
                let reach = |offset: isize, strides: &[isize]| -> usize {
                    offset.unsigned_abs()
                        + strides
                            .iter()
                            .zip(&shape)
                            .map(|(s, &n)| s.unsigned_abs() * n.saturating_sub(1))
                            .sum::<usize>()
                };
                let limit = i32::MAX as usize;
                let fits32 = out.size < limit
                    && collapsed
                        .iter()
                        .zip(datas)
                        .all(|(st, d)| reach(d.map_or(0, |d| d.offset), st) < limit);
                consts.push(shape_bytes(&shape));
                consts.extend(collapsed.iter().map(|s| strides_bytes(s)));
                consts.push(bytes(&(shape.len() as i32)));
                let name = if fits32 {
                    threads[0] = threads[0].div_ceil(ROW_ELEMENTS);
                    "_g"
                } else {
                    "_g3"
                };
                grid = Some(threads);
                name
            } else {
                let flags: u32 = modes
                    .iter()
                    .enumerate()
                    .map(|(i, m)| u32::from(matches!(m, Mode::Scalar)) << i)
                    .sum();
                consts.push(bytes(&flags));
                "_c"
            };
            // From 2^16 elements a flat kernel computes `8 / itemsize` of them per thread
            // (MLX's work per thread), bounded by a size argument. The last operand holds
            // the data type (a select's first is its condition).
            let per_thread = match metas.last() {
                Some(m) if !general && out.size >= 1 << 16 => (8 / m.dtype.size()).max(1),
                _ => 1,
            };
            let variant = if per_thread > 1 {
                consts.push(Vec::new());
                "_cn"
            } else {
                name
            };
            let slot = datas.iter().position(Option::is_none);
            let pipeline = self.elementwise_pipeline(base, variant, slot)?;
            // The flat kernels index with 32 bits: 2^32 elements and more run in chunks of
            // 2^31, the output (and an in-place operand) bound at the chunk's first element
            // and every other flat operand offset to it (MLX's `_v2` kernels, without them).
            let chunk = match (&grid, general) {
                (None, false) => FLAT_CHUNK,
                _ => out.size,
            };
            let mut start = 0;
            while start < out.size {
                let n = chunk.min(out.size - start);
                let at = start * out.dtype.size();
                for (i, (d, m)) in datas.iter().zip(&modes).enumerate() {
                    if let (Some(d), Mode::Flat) = (d, m) {
                        consts[i] = bytes(&(d.offset as i64 + start as i64));
                    }
                }
                if per_thread > 1 {
                    *consts.last_mut().expect("the size slot") = bytes(&(n as u32));
                }
                let mut args: Vec<Arg<'_>> = datas
                    .iter()
                    .map(|d| match d {
                        Some(d) => Arg::read(d.buffer.metal().expect("checked")),
                        None => Arg::Unused,
                    })
                    .collect();
                args.push(Arg::Write(buffer.metal_mut().expect("device storage"), at));
                args.extend(consts.iter().map(|c| Arg::bytes(c)));
                match grid {
                    Some(grid) => self.encode_grid(&pipeline, &args, grid)?,
                    None => self.encode_dispatch(&pipeline, &args, n.div_ceil(per_thread))?,
                }
                self.counted()?;
                start += n;
            }
            Ok(())
        }

        /// The pipeline of kernel `{base}{variant}`, specialised for an in-place operand in
        /// `slot`; the last one is kept, so a chain of one operation looks it up once.
        fn elementwise_pipeline(
            &mut self,
            base: &str,
            variant: &str,
            slot: Option<usize>,
        ) -> Result<nuvec_gpu::Pipeline> {
            if let Some((name, last, pipeline)) = &self.last_elementwise
                && *last == slot
                && name.len() == base.len() + variant.len()
                && name.starts_with(base)
                && name.ends_with(variant)
            {
                return Ok(pipeline.clone());
            }
            let name = format!("{base}{variant}");
            let pipeline = match slot {
                Some(slot) => self
                    .device()
                    .ok_or(Error::UnsupportedDevice(Device::gpu(0)))?
                    .pipeline_with_constants(&name, &[(450, nuvec_gpu::Constant::Int(slot as i32))])
                    .map_err(backend)?,
                None => self.pipeline(&name)?,
            };
            self.last_elementwise = Some((name, slot, pipeline.clone()));
            Ok(pipeline)
        }

        /// One thread per position of a 3-D grid (`[x, y, z]`, x innermost).
        fn dispatch_grid(&mut self, name: &str, args: &[Arg<'_>], grid: [usize; 3]) -> Result<()> {
            if grid.contains(&0) {
                return Ok(());
            }
            let pipeline = self.pipeline(name)?;
            self.encode_grid(&pipeline, args, grid)?;
            self.counted()
        }

        /// A fused element-wise graph as one generated kernel: each input is read as a
        /// scalar, flat or through its (collapsed) strides, and the kernel is compiled once
        /// per graph and combination of reads. Without strided inputs, a thread computes
        /// `8 / itemsize` elements of arrays of at least 65,536 (MLX's rule).
        fn fused(
            &mut self,
            fused: &crate::graph::Fused,
            operands: &[Operand<'_>],
            outputs: &[Output],
        ) -> Result<Vec<Data>> {
            let out = &outputs[0];
            let mut buffers = outputs
                .iter()
                .map(|o| Buffer::try_alloc_gpu(o.size * o.dtype.size()))
                .collect::<Result<Vec<_>>>()?;
            let mut strided: Vec<&[isize]> = Vec::new();
            let loads: Vec<Load> = operands
                .iter()
                .map(|(m, _)| match mode(m, &out.shape) {
                    Mode::Scalar => Load::Scalar,
                    Mode::Flat => Load::Flat,
                    Mode::Strided => {
                        strided.push(&m.strides);
                        Load::Strided(strided.len() - 1)
                    }
                })
                .collect();
            let (shape, strides) = collapse_all(&out.shape, &strided);
            // With several destinations, keep adjacent stores on adjacent threads. Strided
            // reads take four elements of a row per thread: one index computation, then a
            // step by the innermost stride.
            let per_thread = match (outputs.len(), strided.is_empty()) {
                (1, true) if out.size >= 1 << 16 => (8 / out.dtype.size()).max(1),
                (1, false) if out.size >= 1 << 16 && !shape.is_empty() => 4,
                _ => 1,
            };
            let offsets: Vec<i64> = operands.iter().map(|(_, d)| d.offset as i64).collect();
            let strides: Vec<isize> = strides.concat();
            let consts = [
                bytemuck::cast_slice(&offsets).to_vec(),
                shape_bytes(&shape),
                strides_bytes(&strides),
                bytes(&(shape.len() as i32)),
                bytes(&(out.size as u32)),
            ];
            let name = fused.kernel_name(&loads, per_thread);
            let device = self
                .device()
                .ok_or(Error::UnsupportedDevice(Device::gpu(0)))?;
            let pipeline = device
                .pipeline_from_source(&name, || fused.metal_source(&name, &loads, per_thread))
                .map_err(backend)?;
            let mut args: Vec<Arg<'_>> = operands
                .iter()
                .map(|(_, d)| Arg::read(d.buffer.metal().expect("checked")))
                .collect();
            args.extend(
                buffers
                    .iter_mut()
                    .map(|b| Arg::write(b.metal_mut().expect("device storage"))),
            );
            args.extend(consts.iter().map(|c| Arg::bytes(c)));
            self.encode_dispatch(&pipeline, &args, out.size.div_ceil(per_thread))?;
            self.counted()?;
            Ok(buffers.into_iter().map(Data::new).collect())
        }

        /// `take_along_axis`: one thread per output element.
        fn gather(
            &mut self,
            (src, src_data): Operand<'_>,
            (ind, ind_data): Operand<'_>,
            axis: usize,
            buffer: &mut Buffer,
        ) -> Result<()> {
            // Whole contiguous rows with one index each (`take` along a leading axis).
            let nd = ind.shape.len();
            let row: usize = ind.shape[axis + 1..].iter().product();
            let rows_layout = ind.shape[..axis].iter().all(|&d| d == 1)
                && (axis + 1..nd).all(|d| ind.strides[d] == 0 || ind.shape[d] == 1)
                && crate::shape::row_contiguous_strides(&src.shape[axis + 1..])
                    .iter()
                    .zip(&src.strides[axis + 1..])
                    .zip(&src.shape[axis + 1..])
                    .all(|((want, got), &n)| n == 1 || want == got)
                && row <= u32::MAX as usize
                && ind.shape[axis] <= u32::MAX as usize;
            if rows_layout && row > 0 {
                let name = format!(
                    "nuvec_gather_rows_{}_{}",
                    bits(src.dtype.size()),
                    ind.dtype.name()
                );
                let consts = [
                    bytes(&(src_data.offset as i64)),
                    bytes(&(ind_data.offset as i64)),
                    bytes(&(ind.strides[axis] as i64)),
                    bytes(&(src.strides[axis] as i64)),
                    bytes(&(src.shape[axis] as i64)),
                    bytes(&(row as i64)),
                ];
                let mut args = vec![
                    Arg::read(src_data.buffer.metal().expect("checked")),
                    Arg::read(ind_data.buffer.metal().expect("checked")),
                    Arg::write(buffer.metal_mut().expect("device storage")),
                ];
                args.extend(consts.iter().map(|c| Arg::bytes(c)));
                return self.dispatch_grid(&name, &args, [row, ind.shape[axis], 1]);
            }
            let name = format!(
                "nuvec_gather_{}_{}",
                bits(src.dtype.size()),
                ind.dtype.name()
            );
            let consts = [
                bytes(&(src_data.offset as i64)),
                bytes(&(ind_data.offset as i64)),
                shape_bytes(&ind.shape),
                strides_bytes(&src.strides),
                strides_bytes(&ind.strides),
                bytes(&(ind.shape.len() as i32)),
                bytes(&(axis as i32)),
                bytes(&(src.shape[axis] as i64)),
            ];
            let mut args = vec![
                Arg::read(src_data.buffer.metal().expect("checked")),
                Arg::read(ind_data.buffer.metal().expect("checked")),
                Arg::write(buffer.metal_mut().expect("device storage")),
            ];
            args.extend(consts.iter().map(|c| Arg::bytes(c)));
            self.dispatch(&name, &args, ind.size)
        }

        /// `put_along_axis` or a reducing scatter into `buffer`, which already holds the
        /// destination (row-contiguous): one thread per update.
        fn scatter(
            &mut self,
            operands: &[Operand<'_>],
            axis: usize,
            reduce: crate::graph::ScatterReduce,
            buffer: &mut Buffer,
        ) -> Result<()> {
            let ((dst, _), (ind, ind_data), (upd, upd_data)) =
                (operands[0], operands[1], operands[2]);
            let name = match reduce {
                crate::graph::ScatterReduce::None => format!(
                    "nuvec_scatter_{}_{}",
                    bits(dst.dtype.size()),
                    ind.dtype.name()
                ),
                op => format!(
                    "nuvec_scatter_{}_{}_{}",
                    match op {
                        crate::graph::ScatterReduce::Prod => "prod",
                        crate::graph::ScatterReduce::Max => "max",
                        crate::graph::ScatterReduce::Min => "min",
                        _ => "add",
                    },
                    dst.dtype.name(),
                    ind.dtype.name()
                ),
            };
            let consts = [
                bytes(&(upd_data.offset as i64)),
                bytes(&(ind_data.offset as i64)),
                shape_bytes(&upd.shape),
                strides_bytes(&upd.strides),
                strides_bytes(&ind.strides),
                strides_bytes(&crate::shape::row_contiguous_strides(&dst.shape)),
                bytes(&(upd.shape.len() as i32)),
                bytes(&(axis as i32)),
                bytes(&(dst.shape[axis] as i64)),
            ];
            let mut args = vec![
                Arg::read(upd_data.buffer.metal().expect("checked")),
                Arg::read(ind_data.buffer.metal().expect("checked")),
                Arg::write(buffer.metal_mut().expect("device storage")),
            ];
            args.extend(consts.iter().map(|c| Arg::bytes(c)));
            self.dispatch(&name, &args, upd.size)
        }

        /// `slice_update` written into its base's own buffer (`base`, donated: no other
        /// handle exists): only the update's region is written.
        pub(crate) fn slice_update_in_place(
            &mut self,
            mut base: Data,
            out: &Output,
            update: Operand<'_>,
            slices: &[crate::view::DimSlice],
        ) -> Result<Data> {
            let strides = crate::shape::row_contiguous_strides(&out.shape);
            let (region, delta) = crate::view::slice_geometry(&strides, slices);
            let buffer = Arc::get_mut(&mut base.buffer).expect("donated data has one handle");
            self.copy_into(update, &region, delta, buffer)?;
            Ok(base)
        }

        /// MLX's merge sort (`gpu_merge_sort`): one threadgroup per lane for axes that fit a
        /// block, else block sorts and merge passes in temporary buffers. With `arg`, the
        /// output is the sorting indices (uint32).
        fn sort(
            &mut self,
            (meta, data): Operand<'_>,
            axis: usize,
            arg: bool,
            buffer: &mut Buffer,
        ) -> Result<()> {
            if meta.size == 0 {
                return Ok(());
            }
            let n = meta.shape[axis];
            let rows = meta.size / n;
            let tn = 4;
            let mut bn = match n.div_ceil(tn) {
                p if p > 256 => 512,
                p if p > 128 => 256,
                p if p > 64 => 128,
                p if p > 32 => 64,
                _ => 32,
            };
            if bn == 512 && meta.dtype.size() > 4 {
                bn = 256;
            }
            let blocks = n.div_ceil(bn * tn);
            let dtype = meta.dtype.name();
            let i32b = |v: usize| bytes(&(v as i32));
            let mut nc_shape: Vec<usize> = meta.shape.to_vec();
            let mut nc_strides: Vec<isize> = meta.strides.to_vec();
            nc_shape.remove(axis);
            nc_strides.remove(axis);
            let input = Arg::Read(
                data.buffer.metal().expect("checked"),
                data.offset as usize * meta.dtype.size(),
            );
            if blocks == 1 {
                let out_strides = crate::shape::row_contiguous_strides(&meta.shape);
                let mut out_nc: Vec<isize> = out_strides.to_vec();
                out_nc.remove(axis);
                let name = if arg {
                    format!("nuvec_ncarg_block_sort_{dtype}_uint32_bn{bn}_tn{tn}")
                } else {
                    format!("nuvec_nc_block_sort_{dtype}_{dtype}_bn{bn}_tn{tn}")
                };
                let consts = [
                    i32b(n),
                    i32b(meta.strides[axis] as usize),
                    i32b(out_strides[axis] as usize),
                    i32b(nc_shape.len()),
                    shape_bytes(&nc_shape),
                    strides_bytes(&nc_strides),
                    strides_bytes(&out_nc),
                ];
                let mut args = vec![
                    input,
                    Arg::write(buffer.metal_mut().expect("device storage")),
                ];
                args.extend(consts.iter().map(|c| Arg::bytes(c)));
                return self.dispatch_groups(&name, &args, [1, rows, 1], [bn, 1, 1]);
            }
            // Multi-block: sorted lanes as `[rows, n]` values and indices, ping-ponged.
            let lane = rows * n;
            let mut vals = [
                Buffer::try_alloc_gpu(lane * meta.dtype.size())?,
                Buffer::try_alloc_gpu(lane * meta.dtype.size())?,
            ];
            let mut idxs = [
                Buffer::try_alloc_gpu(lane * 4)?,
                Buffer::try_alloc_gpu(lane * 4)?,
            ];
            let mut partitions = Buffer::try_alloc_gpu(rows * (blocks + 1) * 4)?;
            let suffix = format!("{dtype}_uint32_bn{bn}_tn{tn}");
            {
                let consts = [
                    i32b(n),
                    i32b(meta.strides[axis] as usize),
                    i32b(nc_shape.len().max(1)),
                    shape_bytes(if nc_shape.is_empty() { &[0] } else { &nc_shape }),
                    strides_bytes(if nc_strides.is_empty() {
                        &[1]
                    } else {
                        &nc_strides
                    }),
                ];
                let [v0, _] = &mut vals;
                let [i0, _] = &mut idxs;
                let mut args = vec![
                    input,
                    Arg::write(v0.metal_mut().expect("device storage")),
                    Arg::write(i0.metal_mut().expect("device storage")),
                ];
                args.extend(consts.iter().map(|c| Arg::bytes(c)));
                let name = format!("nuvec_sort_mbsort_{suffix}");
                self.dispatch_groups(&name, &args, [blocks, rows, 1], [bn, 1, 1])?;
            }
            let threads = (blocks + 1).min(1024);
            let mut current = 0;
            let mut merge_tiles = 2;
            while merge_tiles / 2 < blocks {
                let (from, to) = (current, 1 - current);
                let [v0, v1] = &mut vals;
                let [i0, i1] = &mut idxs;
                let (vin, vout) = if from == 0 { (v0, v1) } else { (v1, v0) };
                let (iin, iout) = if from == 0 { (i0, i1) } else { (i1, i0) };
                let consts = [i32b(n), i32b(merge_tiles), i32b(blocks)];
                {
                    let mut args = vec![
                        Arg::write(partitions.metal_mut().expect("device storage")),
                        Arg::read(vin.metal().expect("device storage")),
                        Arg::read(iin.metal().expect("device storage")),
                    ];
                    args.extend(consts.iter().map(|c| Arg::bytes(c)));
                    let name = format!("nuvec_partition_mbsort_{suffix}");
                    self.dispatch_groups(&name, &args, [1, rows, 1], [threads, 1, 1])?;
                }
                let mut args = vec![
                    Arg::read(partitions.metal().expect("device storage")),
                    Arg::read(vin.metal().expect("device storage")),
                    Arg::read(iin.metal().expect("device storage")),
                    Arg::write(vout.metal_mut().expect("device storage")),
                    Arg::write(iout.metal_mut().expect("device storage")),
                ];
                args.extend(consts.iter().map(|c| Arg::bytes(c)));
                let name = format!("nuvec_merge_mbsort_{suffix}");
                self.dispatch_groups(&name, &args, [blocks, rows, 1], [bn, 1, 1])?;
                current = to;
                merge_tiles *= 2;
            }
            // `[rows, n]` (the sorted axis innermost) into the output's layout.
            let [v0, v1] = vals;
            let [i0, i1] = idxs;
            let (result, dtype) = match (arg, current) {
                (true, 0) => (i0, DType::U32),
                (true, _) => (i1, DType::U32),
                (false, 0) => (v0, meta.dtype),
                (false, _) => (v1, meta.dtype),
            };
            let mut src_strides = vec![0isize; meta.shape.len()];
            let mut step = n as isize;
            for d in (0..meta.shape.len()).rev() {
                if d == axis {
                    src_strides[d] = 1;
                } else {
                    src_strides[d] = step;
                    step *= meta.shape[d] as isize;
                }
            }
            let src_meta = crate::kernels::strided(dtype, &meta.shape, &src_strides);
            let src = Data::new(result);
            let out_strides = crate::shape::row_contiguous_strides(&meta.shape);
            self.copy_into((&src_meta, &src), &out_strides, 0, buffer)
        }

        /// MLX's scans (`scan_gpu_inplace`): the contiguous kernel when the axis is
        /// innermost, else the strided one, over a row-contiguous input (copied first if
        /// needed).
        fn scan(
            &mut self,
            op: crate::graph::ScanOp,
            operand: Operand<'_>,
            axis: usize,
            (reverse, inclusive): (bool, bool),
            buffer: &mut Buffer,
        ) -> Result<()> {
            let (meta, data) = operand;
            if meta.size == 0 {
                return Ok(());
            }
            let packed;
            let (in_buffer, offset) = if meta.flags.row_contiguous {
                (data.buffer.metal().expect("checked"), data.offset as usize)
            } else {
                let mut copy = Buffer::try_alloc_gpu(meta.size * meta.dtype.size())?;
                self.copy(operand, &mut copy)?;
                packed = copy;
                (packed.metal().expect("device storage"), 0)
            };
            let n = meta.shape[axis];
            let strides = crate::shape::row_contiguous_strides(&meta.shape);
            let stride = strides[axis] as usize;
            let op_name = match op {
                crate::graph::ScanOp::Sum => "sum",
                crate::graph::ScanOp::Prod => "prod",
                crate::graph::ScanOp::Max => "max",
                crate::graph::ScanOp::Min => "min",
                crate::graph::ScanOp::LogAddExp => "logaddexp",
            };
            let variant = format!(
                "{}{}_{op_name}_{}",
                if reverse { "reverse_" } else { "" },
                if inclusive { "inclusive" } else { "exclusive" },
                meta.dtype.name()
            );
            let n_reads = if meta.dtype.size() <= 4 { 4 } else { 2 };
            let size = bytes(&(n as u64));
            let mut args = vec![
                Arg::Read(in_buffer, offset * meta.dtype.size()),
                Arg::write(buffer.metal_mut().expect("device storage")),
                Arg::bytes(&size),
            ];
            if stride == 1 {
                let per_simd = n_reads * 32;
                let max = 1024;
                let threads = if n <= n_reads * 1024 {
                    n.div_ceil(per_simd) * 32
                } else if n <= n_reads * 2048 {
                    (n / 2).div_ceil(per_simd) * 32
                } else {
                    max
                }
                .min(max);
                let name = format!("nuvec_contig_scan_{variant}");
                self.dispatch_groups(&name, &args, [1, meta.size / n, 1], [threads, 1, 1])
            } else {
                let blocks = stride.div_ceil(32);
                let (stride_b, blocks_b) = (bytes(&(stride as u64)), bytes(&(blocks as u64)));
                args.extend([Arg::bytes(&stride_b), Arg::bytes(&blocks_b)]);
                let threads = (32 / n_reads) * 32;
                let groups = meta.size / (n * stride) * blocks;
                let name = format!("nuvec_strided_scan_{variant}");
                self.dispatch_groups(&name, &args, [1, groups, 1], [threads, 1, 1])
            }
        }

        /// Copies an operand into the region of `buffer` at element `offset` with `strides`.
        fn copy_into(
            &mut self,
            (meta, data): Operand<'_>,
            strides: &[isize],
            offset: isize,
            buffer: &mut Buffer,
        ) -> Result<()> {
            if meta.size == 0 {
                return Ok(());
            }
            // Dimensions contiguous in both layouts merged, then a 3-D grid.
            let (mut shape, [mut from, mut to]) =
                nuvec_cpu::collapse_dims(&meta.shape, [&meta.strides, strides]);
            pad3(&mut shape, &mut [&mut from, &mut to]);
            let (mut from_off, mut to_off) = (data.offset, offset);
            let width = widen(
                meta.dtype.size(),
                &mut shape,
                &mut [&mut from, &mut to],
                &mut [&mut from_off, &mut to_off],
            );
            let consts = [
                bytes(&(from_off as i64)),
                bytes(&(to_off as i64)),
                shape_bytes(&shape),
                strides_bytes(&from),
                strides_bytes(&to),
                bytes(&(shape.len() as i32)),
            ];
            let mut args = vec![
                Arg::read(data.buffer.metal().expect("checked")),
                Arg::write(buffer.metal_mut().expect("device storage")),
            ];
            args.extend(consts.iter().map(|c| Arg::bytes(c)));
            let s = match fits32(&shape, &[(from_off, &from), (to_off, &to)]) {
                true => "s",
                false => "",
            };
            let grid = grid3(&shape).expect("fewer than 2^32 elements");
            self.dispatch_grid(&format!("nuvec_copy_into_{width}_g3{s}"), &args, grid)
        }

        /// `concatenate`: each input copied into its region of the output.
        fn concatenate(
            &mut self,
            operands: &[Operand<'_>],
            out: &Output,
            axis: usize,
            buffer: &mut Buffer,
        ) -> Result<()> {
            let out_strides = crate::shape::row_contiguous_strides(&out.shape);
            let mut start = 0isize;
            for &operand in operands {
                let offset = start * out_strides[axis];
                start += operand.0.shape[axis] as isize;
                self.copy_into(operand, &out_strides, offset, buffer)?;
            }
            Ok(())
        }

        /// Gathers an operand into contiguous memory, walking its own logical shape (a
        /// reshape keeps the row-major element order of its input).
        fn copy(&mut self, (meta, data): Operand<'_>, buffer: &mut Buffer) -> Result<()> {
            // One element broadcast (`zeros`, `full`): 16 bytes per thread, as MLX's
            // scalar copy.
            if meta.size > 1
                && meta.size <= u32::MAX as usize
                && meta.strides.iter().all(|&s| s == 0)
            {
                let width = bits(meta.dtype.size());
                let consts = [bytes(&(data.offset as i64)), bytes(&(meta.size as u32))];
                let mut args = vec![
                    Arg::read(data.buffer.metal().expect("checked")),
                    Arg::write(buffer.metal_mut().expect("device storage")),
                ];
                args.extend(consts.iter().map(|c| Arg::bytes(c)));
                let per = (16 / meta.dtype.size()).max(1);
                return self.dispatch(
                    &format!("nuvec_fill_{width}"),
                    &args,
                    meta.size.div_ceil(per),
                );
            }
            let (mut shape, [mut strides]) = nuvec_cpu::collapse_dims(&meta.shape, [&meta.strides]);
            pad3(&mut shape, &mut [&mut strides]);
            let mut from_off = data.offset;
            // The output is row-contiguous: aligned with the input's innermost run.
            let width = widen(
                meta.dtype.size(),
                &mut shape,
                &mut [&mut strides],
                &mut [&mut from_off],
            );
            let consts = [
                bytes(&(from_off as i64)),
                shape_bytes(&shape),
                strides_bytes(&strides),
                bytes(&(shape.len() as i32)),
            ];
            let mut grid = grid3(&shape).expect("fewer than 2^32 elements");
            // 16-byte units already hold several elements per thread.
            let suffix = match fits32(&shape, &[(from_off, &strides)]) {
                false => "3",
                true if width < 128 => {
                    grid[0] = grid[0].div_ceil(ROW_ELEMENTS);
                    ""
                }
                true => "3s",
            };
            let name = format!("nuvec_copy_{width}_g{suffix}");
            let mut args = vec![
                Arg::read(data.buffer.metal().expect("checked")),
                Arg::write(buffer.metal_mut().expect("device storage")),
            ];
            args.extend(consts.iter().map(|c| Arg::bytes(c)));
            self.dispatch_grid(&name, &args, grid)
        }

        fn reduce(
            &mut self,
            op: ReduceOp,
            axes: &[usize],
            (meta, data): Operand<'_>,
            buffer: &mut Buffer,
        ) -> Result<()> {
            if self.reduce_mlx(op, axes, (meta, data), buffer)? {
                return Ok(());
            }
            let (kept, reduced): (Vec<usize>, Vec<usize>) =
                (0..meta.shape.len()).partition(|d| !axes.contains(d));
            let pick = |dims: &[usize]| -> (Vec<usize>, Vec<isize>) {
                (
                    dims.iter().map(|&d| meta.shape[d]).collect(),
                    dims.iter().map(|&d| meta.strides[d]).collect(),
                )
            };
            let (ks, kt) = pick(&kept);
            let (rs, rt) = pick(&reduced);
            let (ks, [kt]) = nuvec_cpu::collapse_dims(&ks, [&kt]);
            let (rs, [rt]) = nuvec_cpu::collapse_dims(&rs, [&rt]);
            let groups: usize = ks.iter().product();
            let n: usize = rs.iter().product();
            let name = format!(
                "nuvec_reduce_{}_{}",
                match op {
                    ReduceOp::Sum => "sum",
                    ReduceOp::Prod => "prod",
                    ReduceOp::Max => "max",
                    ReduceOp::Min => "min",
                    ReduceOp::And => "and",
                    ReduceOp::Or => "or",
                },
                meta.dtype.name()
            );
            let input = data.buffer.metal().expect("checked");
            let slices = slices(groups, n);
            if slices == 1 {
                let out = buffer.metal_mut().expect("device storage");
                let layout = Layout {
                    offset: data.offset,
                    ks: &ks,
                    kt: &kt,
                    rs: &rs,
                    rt: &rt,
                };
                return self.reduce_launch(&name, input, &layout, n, 1, out);
            }
            // Pass 1 folds slices of each output's range into partial results; pass 2 folds
            // the partial results (contiguous, `slices` per output).
            let mut partial = Buffer::try_alloc_gpu(groups * slices * meta.dtype.size())?;
            let layout = Layout {
                offset: data.offset,
                ks: &ks,
                kt: &kt,
                rs: &rs,
                rt: &rt,
            };
            let pass1 = partial.metal_mut().expect("device storage");
            self.reduce_launch(&name, input, &layout, n, slices, pass1)?;
            let (ks2, kt2, rs2, rt2) = ([groups], [slices as isize], [slices], [1isize]);
            let layout = Layout {
                offset: 0,
                ks: &ks2,
                kt: &kt2,
                rs: &rs2,
                rt: &rt2,
            };
            let out = buffer.metal_mut().expect("device storage");
            self.reduce_launch(
                &name,
                partial.metal().expect("device storage"),
                &layout,
                slices,
                1,
                out,
            )
        }

        /// One reduction launch over a `[outputs, slices]` grid of threadgroups.
        fn reduce_launch(
            &mut self,
            name: &str,
            input: &nuvec_gpu::Buffer,
            layout: &Layout<'_>,
            n: usize,
            slices: usize,
            out: &mut nuvec_gpu::Buffer,
        ) -> Result<()> {
            let groups: usize = layout.ks.iter().product();
            let chunk = n.div_ceil(slices).max(1);
            let threads = chunk.next_power_of_two().clamp(1, 256);
            let consts = [
                bytes(&(layout.offset as i64)),
                shape_bytes(layout.ks),
                strides_bytes(layout.kt),
                bytes(&(layout.ks.len() as i32)),
                shape_bytes(layout.rs),
                strides_bytes(layout.rt),
                bytes(&(layout.rs.len() as i32)),
                bytes(&(n as u32)),
                bytes(&(chunk as u32)),
            ];
            let mut args = vec![Arg::read(input), Arg::write(out)];
            args.extend(consts.iter().map(|c| Arg::bytes(c)));
            self.dispatch_groups(name, &args, [groups, slices, 1], [threads, 1, 1])
        }

        fn arg_reduce(
            &mut self,
            op: ArgReduceOp,
            axis: usize,
            (meta, data): Operand<'_>,
            out: &Output,
            buffer: &mut Buffer,
        ) -> Result<()> {
            let kept: Vec<usize> = (0..meta.shape.len()).filter(|&d| d != axis).collect();
            let ks: Vec<usize> = kept.iter().map(|&d| meta.shape[d]).collect();
            let kt: Vec<isize> = kept.iter().map(|&d| meta.strides[d]).collect();
            let (ks, [kt]) = nuvec_cpu::collapse_dims(&ks, [&kt]);
            let name = format!(
                "nuvec_{}_{}",
                if op == ArgReduceOp::Max {
                    "argmax"
                } else {
                    "argmin"
                },
                meta.dtype.name()
            );
            let consts = [
                bytes(&(data.offset as i64)),
                shape_bytes(&ks),
                strides_bytes(&kt),
                bytes(&(ks.len() as i32)),
                bytes(&(meta.shape[axis] as u32)),
                bytes(&(meta.strides[axis] as i64)),
            ];
            let input = data.buffer.metal().expect("checked");
            let mut args = vec![
                Arg::read(input),
                Arg::write(buffer.metal_mut().expect("device storage")),
            ];
            args.extend(consts.iter().map(|c| Arg::bytes(c)));
            // One threadgroup per output, up to 1024 threads (a power of two) scanning
            // at least 4 elements each.
            let n = meta.shape[axis];
            let threads = (n / 4).clamp(1, 1024).next_power_of_two().min(1024);
            self.dispatch_groups(&name, &args, [out.size, 1, 1], [threads, 1, 1])
        }

        fn matmul(
            &mut self,
            operands: &[Operand<'_>],
            out: &Output,
            buffer: &mut Buffer,
        ) -> Result<()> {
            self.gemm(operands[0], operands[1], None, out, buffer)
        }

        /// MLX's steel GEMM: `D = A·B`, or `D = alpha·A·B + beta·C` for `addmm` (ported
        /// from `steel_matmul_regular_axpby`: tile table, transpose detection, a copy for
        /// other layouts, batching).
        pub(crate) fn gemm(
            &mut self,
            a: Operand<'_>,
            b: Operand<'_>,
            c: Option<(Operand<'_>, f32, f32)>,
            out: &Output,
            buffer: &mut Buffer,
        ) -> Result<()> {
            if out.size == 0 {
                return Ok(());
            }
            let nd = out.shape.len();
            let (m, n, k) = (out.shape[nd - 2], out.shape[nd - 1], a.0.shape[nd - 1]);
            let batch_shape = &out.shape[..nd - 2];
            let batch: usize = batch_shape.iter().product();
            // A vector operand: matrix-vector kernels (MLX's routing).
            if m.min(n) == 1 {
                return self.gemv(a, b, c, (m, n, k), out, buffer);
            }
            // A few rows: the multi-row matrix-vector kernels, each row with the bits of
            // its one-row product (the row-independence contract).
            if m <= crate::ROW_INDEPENDENT_ROWS {
                return self.gemv_rows(a, b, c, (m, n, k), out, buffer);
            }
            let ga = self.gemmand(a, m, k)?;
            let gb = self.gemmand(b, k, n)?;
            // The small-M transposed product uses MLX's vector dot/reduction order.
            // The 1–8 row contract has already selected its independent kernels above.
            let aligned = |g: &Gemmand<'_>| {
                g.offset.is_multiple_of(8)
                    && g.ld % 4 == 0
                    && batch_shape
                        .iter()
                        .zip(&g.batch_strides)
                        .all(|(&d, s)| d == 1 || s % 4 == 0)
            };
            // MLX folds contiguous batches that share a matrix into M. Two batches of
            // nine or more rows already exceed the wide route after folding.
            let folds_batch = || {
                batch > 1
                    && ga.ld as usize == k
                    && batch_strides_follow(batch_shape, &ga.batch_strides, (m * k) as isize)
                    && batch_strides_follow(batch_shape, &gb.batch_strides, 0)
                    && c.is_none_or(|((cm, _), _, _)| {
                        batch_strides_follow(
                            batch_shape,
                            &cm.strides[..nd - 2],
                            m as isize * cm.strides[nd - 2],
                        )
                    })
            };
            if m <= 15
                && matches!(out.dtype, DType::F16 | DType::BF16)
                && k.is_multiple_of(4)
                && !ga.transposed
                && gb.transposed
                && aligned(&ga)
                && aligned(&gb)
                && !folds_batch()
                && self
                    .device()
                    .and_then(|d| d.info().generation)
                    .is_some_and(|g| g >= 15)
            {
                return self.gemv_wide(&ga, &gb, c, (m, n, k), out, buffer);
            }
            let class = self
                .device()
                .and_then(|d| d.info().architecture.chars().last())
                .unwrap_or('s');
            if splits_k(class, batch, m, n, k) {
                if self.nax_gemm(out.dtype) {
                    return self.nax_gemm_splitk(&ga, &gb, c, (m, n, k), out, buffer);
                }
                return self.gemm_splitk(&ga, &gb, c, (m, n, k), out, buffer);
            }
            // On the GPU's matrix units (Metal 4 TensorOps: the Neural Accelerators of
            // M5-class GPUs) when active: 64 × 64 tiles, and 16- or 32-row (or column)
            // tiles for thin products.
            let nax = self.nax_gemm(out.dtype);
            let (bm, bn, bk, wm, wn) = match nax {
                true => {
                    let (bm, bn) = nax_tile(m, n);
                    (bm, bn, 64, 0, 0)
                }
                // MLX 0.33: a few rows take a 32 × 32 tile, which holds them all and gives
                // more threadgroups.
                false if m <= 32 && batch * k * n >= 1 << 18 => (32, 32, 16, 2, 2),
                false => gemm_tiles(
                    class,
                    out.dtype,
                    ga.transposed,
                    gb.transposed,
                    batch * m * n,
                    m,
                    n,
                    k,
                ),
            };
            let has_batch = batch_shape.len() > 1;
            let source = c.filter(|&(_, alpha, beta)| alpha != 0.0 || beta != 1.0);
            let axpby = source.is_some_and(|(_, alpha, beta)| alpha != 1.0 || beta != 1.0);
            let layout = format!(
                "{}{}_{}",
                if ga.transposed { 't' } else { 'n' },
                if gb.transposed { 't' } else { 'n' },
                out.dtype.name()
            );
            let name = match nax {
                true => format!("nuvec_nax_gemm_{layout}_bm{bm}_bn{bn}"),
                false => format!("nuvec_gemm_{layout}_bm{bm}_bn{bn}_bk{bk}_wm{wm}_wn{wn}"),
            };
            let all = [
                (10, has_batch),
                (100, source.is_some()),
                (110, axpby),
                (200, m % bm == 0),
                (201, n % bn == 0),
                (202, k % bk == 0),
            ];
            // The NAX kernel has no alignment constants.
            let constants = &all[..if nax { 3 } else { 6 }];
            let first = |strides: &[isize]| strides.first().map_or(0, |&s| s as i64);
            let params = GemmParams {
                m: m as i32,
                n: n as i32,
                k: k as i32,
                lda: ga.ld,
                ldb: gb.ld,
                ldd: n as i32,
                tiles_n: n.div_ceil(bn) as i32,
                tiles_m: m.div_ceil(bm) as i32,
                batch_stride_a: first(&ga.batch_strides),
                batch_stride_b: first(&gb.batch_strides),
                batch_stride_d: (m * n) as i64,
                swizzle_log: 0,
                gemm_k_iterations_aligned: (k / bk) as i32,
                batch_ndim: batch_shape.len() as i32,
                _pad: 0,
            };
            let mut batch_strides: Vec<i64> = ga
                .batch_strides
                .iter()
                .chain(&gb.batch_strides)
                .map(|&s| s as i64)
                .collect();
            let mut addmm = AddMmParams::default();
            if let Some(((cm, _), alpha, beta)) = source {
                addmm = AddMmParams {
                    ldc: cm.strides[nd - 2] as i32,
                    fdc: cm.strides[nd - 1] as i32,
                    batch_stride_c: first(&cm.strides[..nd - 2]),
                    alpha,
                    beta,
                };
                batch_strides.extend(cm.strides[..nd - 2].iter().map(|&s| s as i64));
            }
            batch_strides.push(0); // never empty (Metal rejects empty inline data)
            let pipeline = match self.pipeline_with(&name, constants) {
                Ok(pipeline) => pipeline,
                // A NAX failure turns NAX off: the same product on the SIMD kernels.
                Err(_) if nax => return self.gemm(a, b, c, out, buffer),
                Err(e) => return Err(e),
            };
            let (params, addmm) = (bytemuck::bytes_of(&params), bytemuck::bytes_of(&addmm));
            let (shape, strides) = (
                shape_bytes(batch_shape),
                bytemuck::cast_slice(&batch_strides),
            );
            let unused = [0u8; 4];
            let c_arg = match source {
                Some(((cm, cd), _, _)) => Arg::Read(
                    cd.buffer.metal().expect("checked"),
                    cd.offset as usize * cm.dtype.size(),
                ),
                None => Arg::bytes(&unused),
            };
            let args = [
                ga.arg(),
                gb.arg(),
                c_arg,
                Arg::write(buffer.metal_mut().expect("device storage")),
                Arg::bytes(params),
                Arg::bytes(addmm),
                Arg::bytes(&shape),
                Arg::bytes(strides),
                Arg::bytes(&[0u8; 8]), // the NAX kernel's split-K sizes (unused)
            ];
            let threads = match nax {
                true => [32 * bm * bn / 1024, 1, 1], // `execution_simdgroups<BM·BN/1024>`
                false => [32, wn, wm],
            };
            self.encode_groups(
                &pipeline,
                &args,
                [n.div_ceil(bn), m.div_ceil(bm), batch],
                threads,
            )?;
            self.counted()
        }

        /// Whether a product of `dtype` runs on the NAX GEMM ([`nuvec_gpu::Device::nax`]):
        /// half types, and float32 with [`crate::set_tf32`], since TensorOps multiplies it at
        /// relaxed precision, unless [`crate::__nax_route`] turned it off on this thread.
        fn nax_gemm(&mut self, dtype: DType) -> bool {
            (matches!(dtype, DType::F16 | DType::BF16) || (dtype == DType::F32 && crate::tf32()))
                && crate::NAX_ROUTE.with(std::cell::Cell::get)
                && self.device().is_some_and(|d| d.nax().is_active())
        }

        /// MLX's split-K GEMM (`steel_gemm_splitk_axpby`): partial products of K partitions
        /// in float32, summed (and, for `addmm`, scaled and added to `c`) by an accumulation
        /// kernel.
        fn gemm_splitk(
            &mut self,
            ga: &Gemmand<'_>,
            gb: &Gemmand<'_>,
            c: Option<(Operand<'_>, f32, f32)>,
            (m, n, k): (usize, usize, usize),
            out: &Output,
            buffer: &mut Buffer,
        ) -> Result<()> {
            let (bm, bn, bk, wm, wn) = (
                if m < 40 { 16 } else { 32 },
                if n < 40 { 16 } else { 32 },
                16,
                2,
                2,
            );
            let tiles = m.div_ceil(32) * n.div_ceil(32);
            let partitions = ((k / 16) / tiles).next_power_of_two().clamp(2, 32);
            let iterations = (k / bk) / partitions;
            let mut partial = Buffer::try_alloc_gpu(partitions * m * n * 4)?;
            let name = format!(
                "nuvec_gemm_splitk_{}{}_{}_bm{bm}_bn{bn}_MN_{}_K_{}",
                if ga.transposed { 't' } else { 'n' },
                if gb.transposed { 't' } else { 'n' },
                out.dtype.name(),
                if m % bm == 0 && n % bn == 0 { 't' } else { 'n' },
                if k % bk == 0 { 't' } else { 'n' },
            );
            let params = SplitKParams {
                m: m as i32,
                n: n as i32,
                k: k as i32,
                lda: ga.ld,
                ldb: gb.ld,
                ldc: n as i32,
                tiles_n: n.div_ceil(bn) as i32,
                tiles_m: m.div_ceil(bm) as i32,
                partitions: partitions as i32,
                partition_stride: (m * n) as i32,
                partition_size: (iterations * bk) as i32,
                swizzle_log: 0,
                gemm_k_iterations_aligned: iterations as i32,
            };
            let pipeline = self.pipeline_with(&name, &[])?;
            let params = bytemuck::bytes_of(&params);
            let args = [
                ga.arg(),
                gb.arg(),
                Arg::write(partial.metal_mut().expect("device storage")),
                Arg::bytes(params),
            ];
            self.encode_groups(
                &pipeline,
                &args,
                [n.div_ceil(bn), m.div_ceil(bm), partitions],
                [32, wn, wm],
            )?;
            self.counted()?;
            self.splitk_accum(&partial, partitions, c, (m, n), out, buffer)
        }

        /// The NAX split-K GEMM: float32 partial products of K partitions (multiples of 64)
        /// on the matrix units, summed by [`Self::splitk_accum`].
        fn nax_gemm_splitk(
            &mut self,
            ga: &Gemmand<'_>,
            gb: &Gemmand<'_>,
            c: Option<(Operand<'_>, f32, f32)>,
            (m, n, k): (usize, usize, usize),
            out: &Output,
            buffer: &mut Buffer,
        ) -> Result<()> {
            let (bm, bn) = nax_tile(m, n);
            let tiles = m.div_ceil(bm) * n.div_ceil(bn);
            let partitions = ((k / 64) / tiles).next_power_of_two().clamp(2, 32);
            let size = k.div_ceil(partitions).next_multiple_of(64);
            let partitions = k.div_ceil(size);
            let mut partial = Buffer::try_alloc_gpu(partitions * m * n * 4)?;
            let name = format!(
                "nuvec_nax_gemm_splitk_{}{}_{}_bm{bm}_bn{bn}",
                if ga.transposed { 't' } else { 'n' },
                if gb.transposed { 't' } else { 'n' },
                out.dtype.name(),
            );
            let params = GemmParams {
                m: m as i32,
                n: n as i32,
                k: k as i32,
                lda: ga.ld,
                ldb: gb.ld,
                ldd: n as i32,
                tiles_n: n.div_ceil(bn) as i32,
                tiles_m: m.div_ceil(bm) as i32,
                batch_stride_a: 0,
                batch_stride_b: 0,
                batch_stride_d: 0,
                swizzle_log: 0,
                gemm_k_iterations_aligned: 0,
                batch_ndim: 0,
                _pad: 0,
            };
            let pipeline =
                match self.pipeline_with(&name, &[(10, false), (100, false), (110, false)]) {
                    Ok(pipeline) => pipeline,
                    // A NAX failure turns NAX off: MLX's split-K on the SIMD kernels.
                    Err(_) => return self.gemm_splitk(ga, gb, c, (m, n, k), out, buffer),
                };
            let params = bytemuck::bytes_of(&params);
            let split = [size as i32, (m * n) as i32];
            let unused = [0u8; 4];
            let args = [
                ga.arg(),
                gb.arg(),
                Arg::bytes(&unused),
                Arg::write(partial.metal_mut().expect("device storage")),
                Arg::bytes(params),
                Arg::bytes(&unused),
                Arg::bytes(&unused),
                Arg::bytes(&unused),
                Arg::bytes(bytemuck::cast_slice(&split)),
            ];
            self.encode_groups(
                &pipeline,
                &args,
                [n.div_ceil(bn), m.div_ceil(bm), partitions],
                [32 * bm * bn / 1024, 1, 1],
            )?;
            self.counted()?;
            self.splitk_accum(&partial, partitions, c, (m, n), out, buffer)
        }

        /// Sums `partitions` float32 partial products of `m × n` into `buffer` (and, for
        /// `addmm`, scales them and adds `c`): `nuvec_gemm_splitk_accum[_axpby]`.
        fn splitk_accum(
            &mut self,
            partial: &Buffer,
            partitions: usize,
            c: Option<(Operand<'_>, f32, f32)>,
            (m, n): (usize, usize),
            out: &Output,
            buffer: &mut Buffer,
        ) -> Result<()> {
            let axpby = c.filter(|&(_, alpha, beta)| alpha != 1.0 || beta != 0.0);
            let name = match axpby {
                Some(_) => format!("nuvec_gemm_splitk_accum_axpby_{}", out.dtype.name()),
                None => format!("nuvec_gemm_splitk_accum_{}", out.dtype.name()),
            };
            let pipeline = self.pipeline_with(&name, &[])?;
            let ints = |v: usize| (v as i32).to_le_bytes();
            let (parts, stride, ldd) = (ints(partitions), ints(m * n), ints(n));
            let mut args = vec![
                Arg::read(partial.metal().expect("device storage")),
                Arg::write(buffer.metal_mut().expect("device storage")),
                Arg::bytes(&parts),
                Arg::bytes(&stride),
                Arg::bytes(&ldd),
            ];
            let epilogue = axpby.map(|((cm, cd), alpha, beta)| {
                let nd = cm.shape.len();
                let scalars = [
                    (cm.strides[nd - 2] as i32).to_le_bytes(),
                    (cm.strides[nd - 1] as i32).to_le_bytes(),
                    alpha.to_le_bytes(),
                    beta.to_le_bytes(),
                ];
                (cm, cd, scalars)
            });
            if let Some((cm, cd, scalars)) = &epilogue {
                args.push(Arg::Read(
                    cd.buffer.metal().expect("checked"),
                    cd.offset as usize * cm.dtype.size(),
                ));
                args.extend(scalars.iter().map(|b| Arg::bytes(b)));
            }
            self.encode_threads(&pipeline, &args, [n, m, 1], [n.min(32), m.min(32), 1])?;
            self.counted()
        }

        /// MLX's matrix-vector product (`gemv_axbpy`) for `M = 1` or `N = 1`: `gemv` when the
        /// matrix is traversed by rows, `gemv_t` when by columns.
        fn gemv(
            &mut self,
            a: Operand<'_>,
            b: Operand<'_>,
            c: Option<(Operand<'_>, f32, f32)>,
            (m, n, k): (usize, usize, usize),
            out: &Output,
            buffer: &mut Buffer,
        ) -> Result<()> {
            let nd = out.shape.len();
            let is_b_matrix = n != 1;
            let (mat, vec) = if is_b_matrix { (b, a) } else { (a, b) };
            let mat = if is_b_matrix {
                self.gemmand(mat, k, n)?
            } else {
                self.gemmand(mat, m, k)?
            };
            // The vector is read contiguously along K.
            let vec_k_stride = if is_b_matrix {
                vec.0.strides[nd - 1]
            } else {
                vec.0.strides[nd - 2]
            };
            let vec = if k == 1 || vec_k_stride == 1 {
                match Gemmand::view(
                    vec,
                    if is_b_matrix { 1 } else { k },
                    if is_b_matrix { k } else { 1 },
                ) {
                    Some(g) => g,
                    None => self.gemmand_copy(vec)?,
                }
            } else {
                self.gemmand_copy(vec)?
            };
            let transpose_mat = if is_b_matrix {
                !mat.transposed
            } else {
                mat.transposed
            };
            let (in_len, out_len) = (k, if is_b_matrix { n } else { m });
            let GemvConfig {
                kind,
                bm,
                bn,
                sm,
                sn,
                tm,
                tn,
                per_group,
            } = gemv_config(transpose_mat, in_len, out_len);
            let axpby = c.filter(|&(_, alpha, beta)| alpha != 1.0 || beta != 0.0);
            let batch_shape: Vec<usize> = match &out.shape[..nd - 2] {
                [] => vec![1],
                s => s.to_vec(),
            };
            let batch: usize = batch_shape.iter().product();
            let nc = batch_shape.len() > 1;
            let name = format!(
                "nuvec_{kind}_{}_bm{bm}_bn{bn}_sm{sm}_sn{sn}_tm{tm}_tn{tn}_nc{}_axpby{}",
                out.dtype.name(),
                u8::from(nc),
                u8::from(axpby.is_some())
            );
            let strides = |v: &[isize]| -> Vec<u8> {
                let v: Vec<i64> = if v.is_empty() {
                    vec![0]
                } else {
                    v.iter().map(|&s| s as i64).collect()
                };
                bytemuck::cast_slice(&v).to_vec()
            };
            let (vec_strides, mat_strides) =
                (strides(&vec.batch_strides), strides(&mat.batch_strides));
            let (bias_strides, bias_stride, alpha, beta) = match axpby {
                Some(((cm, _), alpha, beta)) => (
                    strides(&cm.strides[..nd - 2]),
                    // Along the output vector: N when the matrix is B, else M.
                    cm.strides[if is_b_matrix { nd - 1 } else { nd - 2 }] as i32,
                    alpha,
                    beta,
                ),
                None => (strides(&[]), 0, 1.0, 0.0),
            };
            let ints = |v: usize| (v as i32).to_le_bytes();
            let scalars = [
                ints(in_len),
                ints(out_len),
                mat.ld.to_le_bytes(),
                alpha.to_le_bytes(),
                beta.to_le_bytes(),
                ints(nd.saturating_sub(2).max(1)),
                bias_stride.to_le_bytes(),
            ];
            let shape = shape_bytes(&batch_shape);
            let unused = [0u8; 4];
            let pipeline = self.pipeline_with(&name, &[])?;
            let bias_arg = match axpby {
                Some(((cm, cd), _, _)) => Arg::Read(
                    cd.buffer.metal().expect("checked"),
                    cd.offset as usize * cm.dtype.size(),
                ),
                None => Arg::bytes(&unused),
            };
            let args = [
                mat.arg(),
                vec.arg(),
                bias_arg,
                Arg::write(buffer.metal_mut().expect("device storage")),
                Arg::bytes(&scalars[0]),
                Arg::bytes(&scalars[1]),
                Arg::bytes(&scalars[2]),
                Arg::bytes(&scalars[3]),
                Arg::bytes(&scalars[4]),
                Arg::bytes(&scalars[5]),
                Arg::bytes(&shape),
                Arg::bytes(&vec_strides),
                Arg::bytes(&mat_strides),
                Arg::bytes(&bias_strides),
                Arg::bytes(&scalars[6]),
            ];
            self.encode_groups(
                &pipeline,
                &args,
                [out_len.div_ceil(per_group), 1, batch],
                [32, bn, bm],
            )?;
            self.counted()
        }

        /// MLX's wide GEMV for aligned float16/bfloat16 rows and transposed weights.
        fn gemv_wide(
            &mut self,
            vec: &Gemmand<'_>,
            mat: &Gemmand<'_>,
            c: Option<(Operand<'_>, f32, f32)>,
            (m, n, k): (usize, usize, usize),
            out: &Output,
            buffer: &mut Buffer,
        ) -> Result<()> {
            let passes = m.div_ceil(5);
            let vectors = m.div_ceil(passes);
            let lanes = if n <= 64 { 32 } else { 16 };
            let nd = out.shape.len();
            let batch_shape = &out.shape[..nd - 2];
            let name = format!("nuvec_gemv_wide_{}_nv{vectors}_kl{lanes}", out.dtype.name());
            let pipeline =
                self.pipeline_with(&name, &[(0, batch_shape.len() > 1), (1, c.is_some())])?;
            let unused = [0u8; 8];
            let (bias, alpha, beta, ld, fd, bias_strides) = match c {
                Some(((cm, cd), alpha, beta)) => (
                    Arg::Read(
                        cd.buffer.metal().expect("device storage"),
                        cd.offset as usize * cm.dtype.size(),
                    ),
                    alpha,
                    beta,
                    cm.strides[nd - 2] as i64,
                    cm.strides[nd - 1] as i64,
                    &cm.strides[..nd - 2],
                ),
                None => (Arg::bytes(&unused), 1.0, 0.0, 0, 0, &[][..]),
            };
            let shape = shape_bytes(batch_shape);
            let vector_strides = strides_bytes(&vec.batch_strides);
            let matrix_strides = strides_bytes(&mat.batch_strides);
            let bias_strides = strides_bytes(bias_strides);
            let params = WideGemvParams {
                m: m as i32,
                n: n as i32,
                k: k as i32,
                matrix_ld: mat.ld,
                vector_ld: vec.ld,
                batch_ndim: batch_shape.len() as i32,
                bias_ld: ld,
                bias_fd: fd,
                alpha,
                beta,
            };
            let args = [
                mat.arg(),
                vec.arg(),
                Arg::write(buffer.metal_mut().expect("device storage")),
                Arg::bytes(bytemuck::bytes_of(&params)),
                Arg::bytes(&shape),
                Arg::bytes(&vector_strides),
                Arg::bytes(&matrix_strides),
                bias,
                Arg::bytes(&bias_strides),
            ];
            let args = if c.is_some() { &args[..] } else { &args[..7] };
            let grid_x = if n >= 65536 { 1 } else { passes };
            self.encode_groups(
                &pipeline,
                args,
                [grid_x, n.div_ceil(4), batch_shape.iter().product()],
                [32, lanes / 8, 1],
            )?;
            self.counted()
        }

        /// `a · b` for `2 ≤ m ≤ ROW_INDEPENDENT_ROWS` rows of `a`: the matrix-vector
        /// kernels' multi-row variants, which read `b` once and give each row the bits of
        /// [`Self::gemv`] on that row alone (same block shape, same accumulation order).
        fn gemv_rows(
            &mut self,
            a: Operand<'_>,
            b: Operand<'_>,
            c: Option<(Operand<'_>, f32, f32)>,
            (m, n, k): (usize, usize, usize),
            out: &Output,
            buffer: &mut Buffer,
        ) -> Result<()> {
            let nd = out.shape.len();
            let mat = self.gemmand(b, k, n)?;
            // The rows are read contiguously along K, each `ld` apart.
            let vec = match Gemmand::view(a, m, k) {
                Some(g) if !g.transposed => g,
                _ => self.gemmand_copy(a)?,
            };
            let transpose_mat = !mat.transposed;
            let GemvConfig {
                kind,
                bm,
                bn,
                sm,
                sn,
                tm,
                tn,
                per_group,
            } = gemv_config(transpose_mat, k, n);
            // Groups of rows of one tile are neighbours in the grid, so the matrix block
            // comes from the cache for all but the first group: four rows per group in
            // half precision (more registers per thread are slower), eight in float32
            // (whose larger matrices fall out of the cache between groups). Measured on
            // an M4 Pro (`just bench-rows`).
            let rows = match m {
                ..=2 => 2,
                _ if m <= 4 || out.dtype != DType::F32 => 4,
                _ => 8,
            };
            let groups = m.div_ceil(rows);
            let axpby = c.filter(|&(_, alpha, beta)| alpha != 1.0 || beta != 0.0);
            let batch_shape: Vec<usize> = match &out.shape[..nd - 2] {
                [] => vec![1],
                s => s.to_vec(),
            };
            let batch: usize = batch_shape.iter().product();
            let nc = batch_shape.len() > 1;
            let name = format!(
                "nuvec_{kind}_rows{rows}_{}_bm{bm}_bn{bn}_sm{sm}_sn{sn}_tm{tm}_tn{tn}_nc{}_axpby{}",
                out.dtype.name(),
                u8::from(nc),
                u8::from(axpby.is_some())
            );
            let strides = |v: &[isize]| -> Vec<u8> {
                let v: Vec<i64> = if v.is_empty() {
                    vec![0]
                } else {
                    v.iter().map(|&s| s as i64).collect()
                };
                bytemuck::cast_slice(&v).to_vec()
            };
            let (vec_strides, mat_strides) =
                (strides(&vec.batch_strides), strides(&mat.batch_strides));
            let (bias_strides, bias_stride, bias_row_stride, alpha, beta) = match axpby {
                Some(((cm, _), alpha, beta)) => (
                    strides(&cm.strides[..nd - 2]),
                    cm.strides[nd - 1] as i32,
                    cm.strides[nd - 2] as i32,
                    alpha,
                    beta,
                ),
                None => (strides(&[]), 0, 0, 1.0, 0.0),
            };
            let ints = |v: usize| (v as i32).to_le_bytes();
            let scalars = [
                ints(k),
                ints(n),
                mat.ld.to_le_bytes(),
                alpha.to_le_bytes(),
                beta.to_le_bytes(),
                ints(nd.saturating_sub(2).max(1)),
                bias_stride.to_le_bytes(),
                ints(m),
                bias_row_stride.to_le_bytes(),
                ints(groups),
            ];
            let row_stride = i64::from(vec.ld).to_le_bytes();
            let shape = shape_bytes(&batch_shape);
            let unused = [0u8; 4];
            let pipeline = self.pipeline_with(&name, &[])?;
            let bias_arg = match axpby {
                Some(((cm, cd), _, _)) => Arg::Read(
                    cd.buffer.metal().expect("checked"),
                    cd.offset as usize * cm.dtype.size(),
                ),
                None => Arg::bytes(&unused),
            };
            let args = [
                mat.arg(),
                vec.arg(),
                bias_arg,
                Arg::write(buffer.metal_mut().expect("device storage")),
                Arg::bytes(&scalars[0]),
                Arg::bytes(&scalars[1]),
                Arg::bytes(&scalars[2]),
                Arg::bytes(&scalars[3]),
                Arg::bytes(&scalars[4]),
                Arg::bytes(&scalars[5]),
                Arg::bytes(&shape),
                Arg::bytes(&vec_strides),
                Arg::bytes(&mat_strides),
                Arg::bytes(&bias_strides),
                Arg::bytes(&scalars[6]),
                Arg::bytes(&scalars[7]),
                Arg::bytes(&row_stride),
                Arg::bytes(&scalars[8]),
                Arg::bytes(&scalars[9]),
            ];
            self.encode_groups(
                &pipeline,
                &args,
                [n.div_ceil(per_group) * groups, 1, batch],
                [32, bn, bm],
            )?;
            self.counted()
        }

        /// The operand as it is if its last two dimensions (all of it with `whole`) are
        /// row-contiguous, else a row-contiguous copy (encoded now).
        fn packed<'a>(&mut self, operand: Operand<'a>, whole: bool) -> Result<Packed<'a>> {
            let (meta, data) = operand;
            let nd = meta.shape.len();
            let (sh, st) = (&meta.shape, &meta.strides);
            let fits = if whole || nd < 2 {
                meta.flags.row_contiguous
            } else {
                (sh[nd - 1] == 1 || st[nd - 1] == 1)
                    && (sh[nd - 2] == 1 || st[nd - 2] == sh[nd - 1] as isize)
                    && st.iter().all(|&s| s >= 0)
            };
            if fits
                && data.offset >= 0
                && let Some(b) = data.buffer.metal()
            {
                return Ok(Packed {
                    buffer: GemmBuffer::View(b),
                    offset: data.offset as usize * meta.dtype.size(),
                    shape: sh.to_vec(),
                    strides: st.to_vec(),
                });
            }
            let mut copy = Buffer::try_alloc_gpu(meta.size * meta.dtype.size())?;
            self.copy(operand, &mut copy)?;
            Ok(Packed {
                buffer: GemmBuffer::Copy(copy),
                offset: 0,
                shape: sh.to_vec(),
                strides: crate::shape::row_contiguous_strides(sh).to_vec(),
            })
        }

        /// A 1-D launch of `threads` threads in groups of at most the pipeline's maximum.
        fn dispatch_linear(&mut self, name: &str, args: &[Arg<'_>], threads: usize) -> Result<()> {
            let pipeline = self.pipeline(name)?;
            let group = pipeline.max_threads_per_threadgroup().min(threads);
            self.encode_threads(&pipeline, args, [threads, 1, 1], [group, 1, 1])?;
            self.counted()
        }

        /// One threadgroup of `group` threads per row, `rows` rows.
        fn dispatch_rows(
            &mut self,
            pipeline: &nuvec_gpu::Pipeline,
            args: &[Arg<'_>],
            rows: usize,
            group: usize,
        ) -> Result<()> {
            self.encode_threads(pipeline, args, [rows * group, 1, 1], [group, 1, 1])?;
            self.counted()
        }

        /// `temp` (`[rows, axis]`, row-contiguous) summed over its rows into `out`.
        fn sum_rows(
            &mut self,
            temp: Buffer,
            dtype: DType,
            (rows, axis): (usize, usize),
            out: &mut Buffer,
        ) -> Result<()> {
            let meta = crate::kernels::strided(dtype, &[rows, axis], &[axis as isize, 1]);
            let data = Data::new(temp);
            self.reduce(ReduceOp::Sum, &[0], (&meta, &data), out)
        }

        /// MLX's `segmented_mm`: one steel GEMM per segment of the inner axis (MLX's tiles).
        fn segmented_mm(&mut self, operands: &[Operand<'_>], o: &Output) -> Result<Vec<Data>> {
            let mut out = Buffer::try_alloc_gpu(o.size * o.dtype.size())?;
            if o.size == 0 {
                return Ok(vec![Data::new(out)]);
            }
            let a = self.packed(operands[0], true)?;
            let b = self.packed(operands[1], true)?;
            let segments = self.packed(operands[2], true)?;
            let (m, k, n) = (a.shape[0], a.shape[1], b.shape[1]);
            let batch = o.size / (m * n);
            let class = self
                .device()
                .and_then(|d| d.info().architecture.chars().last())
                .unwrap_or('s');
            let (bm, bn, bk, wm, wn) = gemm_tiles(class, o.dtype, false, false, o.size, m, n, k);
            let (tiles_n, tiles_m) = (n.div_ceil(bn), m.div_ceil(bm));
            let params = GemmParams {
                m: m as i32,
                n: n as i32,
                k: k as i32,
                lda: k as i32,
                ldb: n as i32,
                ldd: n as i32,
                tiles_n: tiles_n as i32,
                tiles_m: tiles_m as i32,
                batch_stride_a: 0,
                batch_stride_b: 0,
                batch_stride_d: (m * n) as i64,
                swizzle_log: 0,
                gemm_k_iterations_aligned: 0,
                batch_ndim: 0,
                _pad: 0,
            };
            let name = format!(
                "nuvec_segmented_mm_nn_{}_bm{bm}_bn{bn}_bk{bk}_wm{wm}_wn{wn}",
                o.dtype.name()
            );
            let constants = [
                (199, true),
                (200, m.is_multiple_of(bm)),
                (201, n.is_multiple_of(bn)),
            ];
            let pipeline = self.pipeline_with(&name, &constants)?;
            let args = [
                a.arg(),
                b.arg(),
                segments.arg(),
                Arg::write(out.metal_mut().expect("device storage")),
                Arg::bytes(bytemuck::bytes_of(&params)),
            ];
            self.encode_groups(&pipeline, &args, [tiles_n, tiles_m, batch], [32, wn, wm])?;
            self.counted()?;
            Ok(vec![Data::new(out)])
        }

        /// MLX's `block_masked_mm`: its masked steel GEMM (`bm = bn` = the block size,
        /// `bk = 16`, 2 × 2 simdgroups), which writes zeros for masked output blocks and
        /// skips masked operand blocks.
        fn block_masked_mm(
            &mut self,
            operands: &[Operand<'_>],
            o: &Output,
            (block_size, out_mask, op_mask): (usize, bool, bool),
        ) -> Result<Vec<Data>> {
            let mut out = Buffer::try_alloc_gpu(o.size * o.dtype.size())?;
            if o.size == 0 {
                return Ok(vec![Data::new(out)]);
            }
            let nd = o.shape.len();
            let (m, n, k) = (
                o.shape[nd - 2],
                o.shape[nd - 1],
                operands[0].0.shape[nd - 1],
            );
            let ga = self.gemmand(operands[0], m, k)?;
            let gb = self.gemmand(operands[1], k, n)?;
            let masks = operands[2..]
                .iter()
                .map(|&op| self.packed(op, false))
                .collect::<Result<Vec<_>>>()?;
            // At least one batch dimension (MLX's kernel reads the first batch stride).
            let batch_shape = match &o.shape[..nd - 2] {
                [] => vec![1],
                shape => shape.to_vec(),
            };
            let batch: usize = batch_shape.iter().product();
            let bnd = batch_shape.len();
            let batch_of = |strides: &[isize]| -> Vec<i64> {
                match strides.len() < 2 + bnd {
                    true => vec![0; bnd],
                    false => strides[..strides.len() - 2]
                        .iter()
                        .map(|&s| s as i64)
                        .collect(),
                }
            };
            let pad = |s: &[isize]| -> Vec<i64> {
                match s.is_empty() {
                    true => vec![0; bnd],
                    false => s.iter().map(|&s| s as i64).collect(),
                }
            };
            let mut batch_strides = pad(&ga.batch_strides);
            batch_strides.extend(pad(&gb.batch_strides));
            let mut mask_strides: Vec<i32> = Vec::new();
            for mask in &masks {
                batch_strides.extend(batch_of(&mask.strides));
                let l = mask.strides.len();
                mask_strides.extend([mask.strides[l - 1] as i32, mask.strides[l - 2] as i32]);
            }
            let kind = |at: Option<usize>| match at.map(|i| operands[i].0.dtype) {
                None => "nomask",
                Some(DType::Bool) => "bool",
                Some(_) => "typed",
            };
            let out_kind = kind(out_mask.then_some(2));
            let op_kind = kind(op_mask.then_some(2 + usize::from(out_mask)));
            let name = format!(
                "nuvec_block_masked_mm_{out_kind}_{op_kind}_{}{}_{}_bs{block_size}",
                if ga.transposed { 't' } else { 'n' },
                if gb.transposed { 't' } else { 'n' },
                o.dtype.name()
            );
            let (bm, bk) = (block_size, 16);
            let constants = [
                (200, m.is_multiple_of(bm)),
                (201, n.is_multiple_of(bm)),
                (202, k.is_multiple_of(bk)),
            ];
            let pipeline = self.pipeline_with(&name, &constants)?;
            let (tiles_n, tiles_m) = (n.div_ceil(bm), m.div_ceil(bm));
            let params = GemmParams {
                m: m as i32,
                n: n as i32,
                k: k as i32,
                lda: ga.ld,
                ldb: gb.ld,
                ldd: n as i32,
                tiles_n: tiles_n as i32,
                tiles_m: tiles_m as i32,
                batch_stride_a: batch_strides[0],
                batch_stride_b: batch_strides[bnd],
                batch_stride_d: (m * n) as i64,
                swizzle_log: 0,
                gemm_k_iterations_aligned: (k / bk) as i32,
                batch_ndim: bnd as i32,
                _pad: 0,
            };
            mask_strides.push(0); // never empty (Metal rejects empty inline data)
            let shape = shape_bytes(&batch_shape);
            // Absent masks: any buffer (the kernel does not read it).
            let mask_arg = |i: usize| masks.get(i).map_or_else(|| ga.arg(), Packed::arg);
            let (out_at, op_at) = (0, usize::from(out_mask));
            let args = [
                ga.arg(),
                gb.arg(),
                Arg::write(out.metal_mut().expect("device storage")),
                Arg::bytes(bytemuck::bytes_of(&params)),
                Arg::bytes(&shape),
                Arg::bytes(bytemuck::cast_slice(&batch_strides)),
                if out_mask { mask_arg(out_at) } else { ga.arg() },
                if op_mask { mask_arg(op_at) } else { ga.arg() },
                if op_mask {
                    mask_arg(op_at + 1)
                } else {
                    ga.arg()
                },
                Arg::bytes(bytemuck::cast_slice(&mask_strides)),
            ];
            self.encode_groups(&pipeline, &args, [tiles_n, tiles_m, batch], [32, 2, 2])?;
            self.counted()?;
            Ok(vec![Data::new(out)])
        }

        /// MLX's `hadamard_mn_contiguous`: `n = m · n1 · n2` with passes over `n1` (strided by
        /// `n2`) and `n2` of at most 8,192, then the order-`m` stage, in place.
        fn hadamard(&mut self, x: Operand<'_>, o: &Output, scale: f32) -> Result<Vec<Data>> {
            let dtype = o.dtype;
            let n = *o.shape.last().expect("an axis");
            let (pow2, m) = crate::hadamard::decompose(n)?;
            let (mut n1, mut n2) = (1usize, pow2);
            if pow2 > 8192 {
                n2 = 2;
                while n2 * n2 < pow2 {
                    n2 *= 2;
                }
                n1 = pow2 / n2;
            }
            let size = o.size;
            let mut out = Buffer::try_alloc_gpu(size * dtype.size())?;
            // The passes in order, each (kind, N, stride, scale).
            let mut stages: Vec<(char, usize, usize, f32)> = Vec::new();
            if n1 > 1 {
                stages.push(('n', n1, n2, 1.0));
            }
            if n2 > 1 {
                stages.push(('n', n2, 1, if m == 1 { scale } else { 1.0 }));
            }
            if m > 1 {
                stages.push(('m', m, pow2, scale));
            }
            let x = self.packed(x, true)?;
            let dt = dtype.name();
            for (s, &(kind, k, stride, sc)) in stages.iter().enumerate() {
                // One dtype throughout (MLX rounds to it between passes).
                let (ti, to) = (dt, dt);
                let (name, grid, group, arg) = if kind == 'n' {
                    let r = k.min(16);
                    let threads = k / r;
                    let grid = if stride == 1 {
                        [threads, size / k, 1]
                    } else {
                        [threads, size / (k * stride), stride]
                    };
                    (
                        format!("nuvec_hadamard_n{k}_{ti}_{to}"),
                        grid,
                        [threads, 1, 1],
                        stride as i32,
                    )
                } else {
                    let rw = if pow2 == 1 {
                        1
                    } else if pow2 == 2 || m == 28 {
                        2
                    } else {
                        4
                    };
                    let g = (pow2 / rw).min(256);
                    (
                        format!("nuvec_hadamard_m{m}_r{rw}_{ti}_{to}"),
                        [g, size / m / rw / g, 1],
                        [g, 1, 1],
                        pow2 as i32,
                    )
                };
                let pipeline = self.pipeline_with(&name, &[(452, s != 0)])?;
                let (sc, arg) = (
                    bytemuck::bytes_of(&sc).to_vec(),
                    bytemuck::bytes_of(&arg).to_vec(),
                );
                // The first pass from the input, the others in place (each threadgroup
                // owns its elements).
                let args = [
                    if s == 0 { x.arg() } else { Arg::Unused },
                    Arg::write(out.metal_mut().expect("device storage")),
                    Arg::bytes(&sc),
                    Arg::bytes(&arg),
                ];
                self.encode_threads(&pipeline, &args, grid, group)?;
                self.counted()?;
            }
            Ok(vec![Data::new(out)])
        }

        /// MLX's convolution routing (`dispatch_conv_2D_gpu`, 1-D as 2-D with a unit
        /// width, and `dispatch_conv_3D_gpu`) over its Winograd, depthwise and implicit-GEMM
        /// kernels: `false` where MLX unfolds explicitly (the caller's columns and GEMM).
        fn mlx_conv(
            &mut self,
            p: &MlxConv,
            x: &Packed<'_>,
            w: &Packed<'_>,
            out: &mut Buffer,
            dtype: DType,
        ) -> Result<bool> {
            let (cg, og) = (p.c / p.groups, p.o / p.groups);
            let unit = |v: &[i32]| v.iter().all(|&v| v == 1);
            let idil_one = unit(&p.idil);
            let channels = (cg <= 4 || cg == 8 || cg % 16 == 0) && (og <= 16 || og % 16 == 0);
            let dt = dtype.name();
            if p.spatial == 3 {
                let mod16 = cg % 16 == 0 && (og <= 16 || og % 16 == 0);
                if !(idil_one && mod16 && p.groups == 1) {
                    return Ok(false);
                }
                self.implicit_conv(p, x, w, out, dt)?;
                return Ok(true);
            }
            if p.groups > 1 {
                if !idil_one {
                    return Ok(false);
                }
                let depthwise = cg == 1
                    && og == 1
                    && unit(&p.kdil)
                    && p.ws.iter().all(|&k| k <= 7)
                    && p.str.iter().all(|&s| s <= 2)
                    && p.c % 8 == 0
                    && p.c == p.o;
                if depthwise {
                    self.depthwise_conv_2d(p, x, w, out, dt)?;
                    return Ok(true);
                }
                if !channels {
                    return Ok(false);
                }
                self.implicit_conv(p, x, w, out, dt)?;
                return Ok(true);
            }
            if p.one_d {
                // MLX's `conv_1D_gpu`: the 2-D routing only for these channels.
                if !(idil_one && channels) {
                    return Ok(false);
                }
            }
            let stride_one = unit(&p.str);
            let in_large = i64::from(p.n) * i64::from(p.is[0]) * i64::from(p.is[1]) >= 4096;
            // Half precision takes float32 tiles unless `fast`: MLX's half-precision tiles
            // lose up to 2% (float16) and 13% (bfloat16) of the output's scale.
            let winograd = winograd_mode() != Winograd::Off
                && !p.flip
                && !p.one_d
                && stride_one
                && unit(&p.kdil)
                && idil_one
                && p.ws == [3, 3]
                && p.symmetric
                && p.c % 32 == 0
                && p.o % 32 == 0
                && in_large
                && p.c + p.o >= 256;
            if winograd && let Some(step) = self.winograd_step(p, dtype) {
                self.winograd_conv(p, x, w, out, dtype, step)?;
                return Ok(true);
            }
            let specialized = (p.c <= 4 || p.c % 16 == 0) && (p.o <= 16 || p.o % 16 == 0);
            let out_large = i64::from(p.n) * i64::from(p.os[0]) * i64::from(p.os[1]) >= 256;
            let o_aligned = p.o <= 16 || p.o % 16 == 0;
            if idil_one
                && stride_one
                && out_large
                && !specialized
                && o_aligned
                && p.ws[0] * p.ws[1] >= 9
            {
                // MLX's `pad_in_channels_conv_2D_gpu`: zero channels up to a multiple of 16.
                let c16 = cdiv(p.c, 16) * 16;
                let xp = self.conv_pad(
                    x,
                    [p.n * p.is[0], p.is[1], p.c],
                    [p.is[0] * p.n, p.is[1], c16],
                    (0, 0),
                    dtype,
                    p.n,
                )?;
                let wp = self.conv_pad(
                    w,
                    [p.o * p.ws[0], p.ws[1], p.c],
                    [p.o * p.ws[0], p.ws[1], c16],
                    (0, 0),
                    dtype,
                    p.o,
                )?;
                let q = p.with_channels(c16);
                let (xp, wp) = (Packed::owned(xp), Packed::owned(wp));
                self.implicit_conv(&q, &xp, &wp, out, dt)?;
                return Ok(true);
            }
            if idil_one && specialized {
                self.implicit_conv(p, x, w, out, dt)?;
            } else if (p.c % 16 == 0 && p.o % 16 == 0) || out_large {
                self.implicit_conv_general(p, x, w, out, dt)?;
            } else {
                return Ok(false);
            }
            Ok(true)
        }

        /// `x` (`[N · H_x, W_x, C_x]` as `[n, H_x / n, W_x, C_x]` rows) zero-padded into a new
        /// `[n, H_y, W_y, C_y]` buffer at `(top, left)`; `hy` and `hx` count all `n` images.
        fn conv_pad(
            &mut self,
            x: &Packed<'_>,
            [hx, wx, cx]: [i32; 3],
            [hy, wy, cy]: [i32; 3],
            (top, left): (i32, i32),
            dtype: DType,
            n: i32,
        ) -> Result<Buffer> {
            let (hx1, hy1) = (hx / n, hy / n);
            let size = (hy as usize) * (wy as usize) * (cy as usize);
            let mut y = Buffer::try_alloc_gpu(size * dtype.size())?;
            let sizes = [hx1, wx, cx, hy1, wy, cy, top, left];
            let args = [
                x.arg(),
                Arg::write(y.metal_mut().expect("device storage")),
                Arg::bytes(bytemuck::cast_slice(&sizes)),
            ];
            let grid = [cy as usize, wy as usize, hy as usize];
            let pipeline = self.pipeline(&format!("nuvec_conv_pad_{}", dtype.name()))?;
            self.encode_grid(&pipeline, &args, grid)?;
            self.counted()?;
            Ok(y)
        }

        /// MLX's `winograd_batch_step`: images per step whose scratch fits three quarters
        /// of the working set, `None` where the steps would be too small to pay off.
        fn winograd_step(&mut self, p: &MlxConv, dtype: DType) -> Option<i32> {
            let size = dtype.size();
            // The transformed weights and tiles: float32 unless `fast`.
            let tsize = if winograd_mode() == Winograd::Fast {
                size
            } else {
                4
            };
            let (ph, pw) = p.winograd_padded();
            let tiles = (cdiv(p.os[0], 6) * cdiv(p.os[1], 6)) as usize;
            let working = self.device()?.info().recommended_working_set as usize;
            let limit = working / 4 * 3;
            let (n, c, o) = (p.n as usize, p.c as usize, p.o as usize);
            let filt = 64 * c * o * tsize;
            let io = size
                * (n * (p.is[0] * p.is[1]) as usize * c + n * (p.os[0] * p.os[1]) as usize * o);
            let budget = limit.saturating_sub(io + filt);
            let per_n = (ph * pw) as usize * c * size + 64 * tiles * (c + o) * tsize;
            let step = (budget / per_n).min(n);
            if step == 0 || (step < n && step * tiles < 32) {
                return None;
            }
            Some(step as i32)
        }

        /// MLX's `winograd_conv_2D_gpu`: F(6×6, 3×3) with the weights transformed once, then
        /// per step of images the padded input transformed, 64 batched GEMMs and the output
        /// transform.
        fn winograd_conv(
            &mut self,
            p: &MlxConv,
            x: &Packed<'_>,
            w: &Packed<'_>,
            out: &mut Buffer,
            dtype: DType,
            step: i32,
        ) -> Result<()> {
            // Half-precision inputs take float32 tiles and a float32 product unless `fast`.
            let fast = winograd_mode() == Winograd::Fast;
            let tiles_dtype = if fast { dtype } else { DType::F32 };
            let kt = match dtype {
                DType::F32 => "float32".to_string(),
                d if fast => d.name().to_string(),
                d => format!("{}_tf32", d.name()),
            };
            let (size, tsize) = (dtype.size(), tiles_dtype.size());
            let (c, o) = (p.c, p.o);
            let (ph, pw) = p.winograd_padded();
            let (th, tw) = (cdiv(p.os[0], 6), cdiv(p.os[1], 6));
            let tiles = th * tw;
            // The weights as [64, C, O].
            let mut filt = Buffer::try_alloc_gpu(64 * (c * o) as usize * tsize)?;
            {
                let args = [
                    w.arg(),
                    Arg::write(filt.metal_mut().expect("device storage")),
                    Arg::bytes(bytemuck::bytes_of(&c)),
                    Arg::bytes(bytemuck::bytes_of(&o)),
                ];
                let name = format!("nuvec_winograd_conv_2d_weight_transform_{kt}_bc32");
                self.dispatch_groups(&name, &args, [(o / 4) as usize, 1, 1], [32, 4, 1])?;
            }
            let filt = Data::new(filt);
            let image = (p.is[0] * p.is[1] * c) as usize;
            let out_image = (p.os[0] * p.os[1] * o) as usize;
            let mut n0 = 0;
            while n0 < p.n {
                let tile_n = step.min(p.n - n0);
                let n_tiles = tile_n * tiles;
                // This step's images, zero-padded to the tiles.
                let xs = Packed::offset(x, n0 as usize * image * size);
                let padded = self.conv_pad(
                    &xs,
                    [tile_n * p.is[0], p.is[1], c],
                    [tile_n * ph, pw, c],
                    (p.pad[0], p.pad[1]),
                    dtype,
                    tile_n,
                )?;
                let mut q = p.clone();
                q.n = tile_n;
                q.is = vec![ph, pw];
                q.pad = vec![0, 0];
                q.ins = vec![i64::from(ph * pw * c), i64::from(pw * c), i64::from(c), 1];
                let params = q.bytes();
                let mut inp = Buffer::try_alloc_gpu(64 * (n_tiles * c) as usize * tsize)?;
                {
                    let args = [
                        Arg::read(padded.metal().expect("device storage")),
                        Arg::write(inp.metal_mut().expect("device storage")),
                        Arg::bytes(&params),
                    ];
                    let name = format!("nuvec_winograd_conv_2d_input_transform_{kt}_bc32");
                    self.dispatch_groups(
                        &name,
                        &args,
                        [tw as usize, th as usize, tile_n as usize],
                        [32, 2, 2],
                    )?;
                }
                // [64, tiles, C] · [64, C, O].
                let (nt, cu, ou) = (n_tiles as usize, c as usize, o as usize);
                let a_meta = crate::kernels::strided(
                    tiles_dtype,
                    &[64, nt, cu],
                    &[(nt * cu) as isize, cu as isize, 1],
                );
                let b_meta = crate::kernels::strided(
                    tiles_dtype,
                    &[64, cu, ou],
                    &[(cu * ou) as isize, ou as isize, 1],
                );
                let y_meta = crate::kernels::strided(
                    tiles_dtype,
                    &[64, nt, ou],
                    &[(nt * ou) as isize, ou as isize, 1],
                );
                let inp = Data::new(inp);
                let mut prod = Buffer::try_alloc_gpu(64 * nt * ou * tsize)?;
                self.gemm((&a_meta, &inp), (&b_meta, &filt), None, &y_meta, &mut prod)?;
                {
                    let offset = n0 as usize * out_image * size;
                    let args = [
                        Arg::read(prod.metal().expect("device storage")),
                        Arg::Write(out.metal_mut().expect("device storage"), offset),
                        Arg::bytes(&params),
                    ];
                    let name = format!("nuvec_winograd_conv_2d_output_transform_{kt}_bo32");
                    self.dispatch_groups(
                        &name,
                        &args,
                        [tw as usize, th as usize, tile_n as usize],
                        [32, 2, 2],
                    )?;
                }
                n0 += tile_n;
            }
            Ok(())
        }

        /// MLX's `implicit_gemm_conv_2D_gpu` and `implicit_gemm_conv_3D_gpu`.
        fn implicit_conv(
            &mut self,
            p: &MlxConv,
            x: &Packed<'_>,
            w: &Packed<'_>,
            out: &mut Buffer,
            dt: &str,
        ) -> Result<()> {
            let (cg, og) = (p.c / p.groups, p.o / p.groups);
            let taps: i32 = p.ws.iter().product();
            let m: i64 = i64::from(p.n) * p.os.iter().map(|&v| i64::from(v)).product::<i64>();
            let m =
                i32::try_from(m).map_err(|_| Error::InvalidArgument("conv: too large".into()))?;
            let (n, k) = (og, taps * cg);
            let (mut wm, mut wn) = (2, 2);
            let mut bm = if m >= 8192 && cg >= 64 { 64 } else { 32 };
            let mut bn = if bm == 64 || n >= 64 { 64 } else { 32 };
            let bk = 16;
            if n <= 16 {
                (bn, wm, wn) = (8, 4, 1);
            }
            let three = p.spatial == 3;
            if !three && cg == 8 {
                bm = 64;
            }
            let (tn, tm) = (cdiv(n, bn), cdiv(m, bm));
            let mut channel = 0;
            let mut k_iters = taps * cdiv(cg, bk);
            if !three {
                if cg <= 2 {
                    k_iters = cdiv(k, bk);
                    channel = cg;
                } else if cg <= 4 {
                    k_iters = cdiv(taps * 4, bk);
                    channel = cg;
                } else if cg == 8 {
                    k_iters = cdiv(taps * 8, bk);
                    channel = 8;
                }
            }
            let small = channel == 0 && p.ws.iter().all(|&s| s <= 16);
            let sign = if p.flip { -1 } else { 1 };
            let d = p.ws.len();
            // Input jumps per kernel axis (innermost last), then to the next channel block.
            let ij: Vec<i32> = (0..d)
                .map(|i| (p.ins[1 + i] * i64::from(p.kdil[i])) as i32)
                .collect();
            let mut jumps = Vec::with_capacity(d + 1);
            jumps.push(sign * ij[d - 1]);
            for i in (0..d - 1).rev() {
                let inner: i32 = (i + 1..d).map(|j| (p.ws[j] - 1) * ij[j]).sum();
                jumps.push(sign * (ij[i] - inner));
            }
            let all: i32 = (0..d).map(|j| (p.ws[j] - 1) * ij[j]).sum();
            jumps.push(bk - sign * all);
            // `ImplicitGemmConv{2,3}DParams`: M, N, K, iterations, jumps (w, h[, d], c),
            // tiles_n, tiles_m, swizzle_log.
            let mut gp = vec![m, n, k, k_iters];
            gp.extend(&jumps);
            gp.extend([tn, tm, 0]);
            let name = if three {
                format!(
                    "nuvec_implicit_gemm_conv_3d_{dt}_bm{bm}_bn{bn}_bk{bk}_wm{wm}_wn{wn}_filter_{}",
                    if small { 's' } else { 'l' }
                )
            } else {
                let ch = if channel == 0 {
                    "l".to_string()
                } else {
                    channel.to_string()
                };
                format!(
                    "nuvec_implicit_gemm_conv_2d_{dt}_bm{bm}_bn{bn}_bk{bk}_wm{wm}_wn{wn}_channel_{ch}_filter_{}",
                    if small { 's' } else { 'l' }
                )
            };
            let params = p.bytes();
            let args = [
                x.arg(),
                w.arg(),
                Arg::write(out.metal_mut().expect("device storage")),
                Arg::bytes(&params),
                Arg::bytes(bytemuck::cast_slice(&gp)),
            ];
            let groups = [tn as usize, tm as usize, p.groups as usize];
            self.dispatch_groups(&name, &args, groups, [32, wn as usize, wm as usize])
        }

        /// MLX's `implicit_gemm_conv_2D_general_gpu` (strides, dilations and flips, one
        /// group).
        fn implicit_conv_general(
            &mut self,
            p: &MlxConv,
            x: &Packed<'_>,
            w: &Packed<'_>,
            out: &mut Buffer,
            dt: &str,
        ) -> Result<()> {
            fn gcd(a: i32, b: i32) -> i32 {
                if b == 0 { a } else { gcd(b, a % b) }
            }
            let lcm = |a: i32, b: i32| a / gcd(a, b) * b;
            let m = i64::from(p.n) * i64::from(p.os[0]) * i64::from(p.os[1]);
            let m =
                i32::try_from(m).map_err(|_| Error::InvalidArgument("conv: too large".into()))?;
            let (n, k) = (p.o, p.ws[0] * p.ws[1] * p.c);
            let (wm, wn) = (2, 2);
            let f_wgt = [
                lcm(p.idil[0], p.kdil[0]) / p.kdil[0],
                lcm(p.idil[1], p.kdil[1]) / p.kdil[1],
            ];
            let f_out = [
                lcm(p.idil[0], p.str[0]) / p.str[0],
                lcm(p.idil[1], p.str[1]) / p.str[1],
            ];
            let adj = [cdiv(p.os[0], f_out[0]), cdiv(p.os[1], f_out[1])];
            let adj_m = p.n * adj[0] * adj[1];
            let jump = [
                f_wgt[0],
                f_wgt[1],
                f_out[0],
                f_out[1],
                adj[0],
                adj[1],
                adj[0] * adj[1],
                adj_m,
            ];
            // Per output phase: the first kernel offset reading a real input row, and how
            // many offsets (every `f_wgt`-th) follow.
            let base = |a: usize| -> Vec<i32> {
                let step = if p.flip { -p.kdil[a] } else { p.kdil[a] };
                let init = if p.flip { (p.ws[a] - 1) * p.kdil[a] } else { 0 };
                let mut v = Vec::with_capacity(2 * f_out[a] as usize);
                for i in 0..f_out[a] {
                    let mut at = i * p.str[a] - p.pad[a] + init;
                    let mut b = 0;
                    while b < p.ws[a] && at % p.idil[a] != 0 {
                        b += 1;
                        at += step;
                    }
                    v.extend([b, cdiv(p.ws[a] - b, f_wgt[a])]);
                }
                v
            };
            let (base_h, base_w) = (base(0), base(1));
            let bm = if adj_m >= 8192 && p.c >= 64 { 64 } else { 32 };
            let bn = if bm == 64 && n >= 64 { 64 } else { 32 };
            let bk = 16;
            let (tn, tm) = (cdiv(n, bn), cdiv(adj_m, bm));
            let k_iters = cdiv(p.c, bk);
            let align_c = p.c % bk == 0;
            let sign = if p.flip { -1 } else { 1 };
            let ijw = (p.ins[2] * i64::from(p.kdil[1])) as i32;
            let ijh = (p.ins[1] * i64::from(p.kdil[0])) as i32;
            let gp = [
                m,
                n,
                k,
                k_iters,
                sign * ijw,
                sign * (ijh - (p.ws[1] - 1) * ijw),
                bk - sign * (p.ws[0] - 1) * ijh - sign * (p.ws[1] - 1) * ijw,
                tn,
                tm,
                0,
            ];
            let name = format!(
                "nuvec_implicit_gemm_conv_2d_general_{dt}_bm{bm}_bn{bn}_bk{bk}_wm{wm}_wn{wn}"
            );
            let pipeline = self
                .device()
                .ok_or(Error::UnsupportedDevice(Device::gpu(0)))?
                .pipeline_with_constants(&name, &[(400, nuvec_gpu::Constant::Bool(align_c))])
                .map_err(backend)?;
            let params = p.bytes();
            let args = [
                x.arg(),
                w.arg(),
                Arg::write(out.metal_mut().expect("device storage")),
                Arg::bytes(&params),
                Arg::bytes(bytemuck::cast_slice(&gp)),
                Arg::bytes(bytemuck::cast_slice(&jump)),
                Arg::bytes(bytemuck::cast_slice(&base_h)),
                Arg::bytes(bytemuck::cast_slice(&base_w)),
            ];
            let groups = [tn as usize, tm as usize, (f_out[0] * f_out[1]) as usize];
            self.encode_groups(&pipeline, &args, groups, [32, wn, wm])?;
            self.counted()
        }

        /// MLX's `depthwise_conv_2D_gpu`: 4 × 8 output pixels of 8 channels per threadgroup.
        fn depthwise_conv_2d(
            &mut self,
            p: &MlxConv,
            x: &Packed<'_>,
            w: &Packed<'_>,
            out: &mut Buffer,
            dt: &str,
        ) -> Result<()> {
            use nuvec_gpu::Constant::{Bool, Int};
            let (tc, tw, th) = (8, 8, 4);
            let constants = [
                (410, Int(p.ws[0])),
                (411, Int(p.ws[1])),
                (412, Int(p.str[0])),
                (413, Int(p.str[1])),
                (414, Int(th)),
                (415, Int(tw)),
                (416, Bool(p.flip)),
            ];
            let pipeline = self
                .device()
                .ok_or(Error::UnsupportedDevice(Device::gpu(0)))?
                .pipeline_with_constants(&format!("nuvec_depthwise_conv_2d_{dt}"), &constants)
                .map_err(backend)?;
            let params = p.bytes();
            let args = [
                x.arg(),
                w.arg(),
                Arg::write(out.metal_mut().expect("device storage")),
                Arg::bytes(&params),
            ];
            let groups = [
                (p.c / tc) as usize,
                cdiv(p.os[1], tw) as usize,
                (cdiv(p.os[0], th) * p.n) as usize,
            ];
            self.encode_groups(
                &pipeline,
                &args,
                groups,
                [tc as usize, tw as usize, th as usize],
            )?;
            self.counted()
        }

        /// [`FastOp::Conv`]: MLX's kernels where MLX routes to them (`mlx_conv`);
        /// otherwise one kernel for depthwise convolutions, or the columns (unfold) and one
        /// GEMM per group, the columns skipped when they are the input.
        fn conv(
            &mut self,
            op: &crate::fast::imp::FastOp,
            operands: &[Operand<'_>],
            outputs: &[Output],
        ) -> Result<Vec<Data>> {
            let crate::fast::imp::FastOp::Conv {
                stride,
                pad_lo,
                pad_hi,
                kernel_dilation,
                input_dilation,
                groups,
                flip,
            } = op
            else {
                unreachable!("a convolution")
            };
            let (xm, wm, o) = (operands[0].0, operands[1].0, &outputs[0]);
            let (dtype, d, groups) = (xm.dtype, stride.len(), *groups);
            let i32_ = |v: isize| {
                i32::try_from(v).map_err(|_| Error::InvalidArgument("conv: too large".into()))
            };
            let (n, c_in, c_out) = (xm.shape[0], xm.shape[d + 1], wm.shape[0]);
            let (cg, per_out) = (c_in / groups, c_out / groups);
            let taps: usize = wm.shape[1..=d].iter().product();
            let pixels: usize = o.shape[1..=d].iter().product();
            let rows = n * pixels;
            // The kernel's `ConvGeometry`: unused leading axes have size 1.
            let mut geo = [1i32; 25];
            geo[12..15].fill(0);
            let lead = 3 - d;
            for i in 0..d {
                let at = lead + i;
                geo[at] = i32_(xm.shape[1 + i] as isize)?;
                geo[3 + at] = i32_(o.shape[1 + i] as isize)?;
                geo[6 + at] = i32_(wm.shape[1 + i] as isize)?;
                geo[9 + at] = i32_(stride[i] as isize)?;
                geo[12 + at] = i32_(pad_lo[i])?;
                geo[15 + at] = i32_(kernel_dilation[i] as isize)?;
                geo[18 + at] = i32_(input_dilation[i] as isize)?;
            }
            geo[21] = i32_(c_in as isize)?;
            geo[22] = i32_(c_out as isize)?;
            geo[23] = i32_(groups as isize)?;
            geo[24] = i32::from(*flip);
            let mut out = Buffer::try_alloc_gpu(o.size * dtype.size())?;
            if o.size == 0 {
                return Ok(vec![Data::new(out)]);
            }
            // MLX's kernels where MLX routes to them (1-D depthwise keeps nuvec's kernel,
            // bit for bit with the composition).
            let depthwise = groups == c_in && cg == 1;
            if pad_lo.iter().all(|&p| p >= 0) && !(depthwise && d == 1) {
                let p = MlxConv::new(xm, wm, o, op)?;
                let x = self.packed(operands[0], true)?;
                let w = self.packed(operands[1], true)?;
                if self.mlx_conv(&p, &x, &w, &mut out, dtype)? {
                    return Ok(vec![Data::new(out)]);
                }
            }
            if depthwise {
                let x = self.packed(operands[0], true)?;
                let w = self.packed(operands[1], true)?;
                let args = [
                    x.arg(),
                    w.arg(),
                    Arg::write(out.metal_mut().expect("device storage")),
                    Arg::bytes(bytemuck::bytes_of(&geo)),
                ];
                let grid = [c_out, pixels, n];
                let pipeline = self.pipeline(&format!("nuvec_depthwise_conv_{}", dtype.name()))?;
                self.encode_grid(&pipeline, &args, grid)?;
                self.counted()?;
                return Ok(vec![Data::new(out)]);
            }
            let k = taps * cg;
            // The columns `[groups, rows, k]`: the input itself for an unpadded, undilated
            // single tap with unit strides.
            let identity = taps == 1
                && groups == 1
                && stride
                    .iter()
                    .chain(kernel_dilation)
                    .chain(input_dilation)
                    .all(|&v| v == 1)
                && pad_lo.iter().chain(pad_hi).all(|&p| p == 0)
                && xm.flags.row_contiguous
                && operands[0].1.offset >= 0;
            let cols_meta = crate::kernels::strided(
                dtype,
                &[groups, rows, k],
                &[(rows * k) as isize, k as isize, 1],
            );
            let cols = if identity {
                None
            } else {
                let mut cols = Buffer::try_alloc_gpu(groups * rows * k * dtype.size())?;
                let x = self.packed(operands[0], true)?;
                let args = [
                    x.arg(),
                    Arg::write(cols.metal_mut().expect("device storage")),
                    Arg::bytes(bytemuck::bytes_of(&geo)),
                ];
                // MLX's `naive_unfold_Nd` launch: channels across 32 to 64 threads.
                let grid = [cg, taps, groups * rows];
                let x_group = 32 * cg.clamp(1, 64).div_ceil(32);
                let group_dims = [x_group.min(cg), (256 / x_group).min(taps), 1];
                let pipeline = self.pipeline(&format!("nuvec_conv_unfold_{}", dtype.name()))?;
                self.encode_threads(&pipeline, &args, grid, group_dims)?;
                self.counted()?;
                Some(Data::new(cols))
            };
            let a = (&cols_meta, cols.as_ref().unwrap_or(operands[0].1));
            // The weight `[C_out, k]` read as `[groups, k, C_out / groups]`.
            let w_copy = if wm.flags.row_contiguous && operands[1].1.offset >= 0 {
                None
            } else {
                let mut copy = Buffer::try_alloc_gpu(wm.size * dtype.size())?;
                self.copy(operands[1], &mut copy)?;
                Some(Data::new(copy))
            };
            let w_meta = crate::kernels::strided(
                dtype,
                &[groups, k, per_out],
                &[(per_out * k) as isize, 1, k as isize],
            );
            let b = (&w_meta, w_copy.as_ref().unwrap_or(operands[1].1));
            let y_meta = crate::kernels::strided(
                dtype,
                &[groups, rows, per_out],
                &[(rows * per_out) as isize, per_out as isize, 1],
            );
            if groups == 1 {
                self.gemm(a, b, None, &y_meta, &mut out)?;
                return Ok(vec![Data::new(out)]);
            }
            // `[groups, rows, C_out / groups]` → `[rows, groups, C_out / groups]`.
            let mut y = Buffer::try_alloc_gpu(o.size * dtype.size())?;
            self.gemm(a, b, None, &y_meta, &mut y)?;
            let view = crate::kernels::strided(
                dtype,
                &[rows, groups, per_out],
                &[per_out as isize, (rows * per_out) as isize, 1],
            );
            self.copy((&view, &Data::new(y)), &mut out)?;
            Ok(vec![Data::new(out)])
        }

        /// The fused operations (MLX's `fast` kernels and its softmax and log-sum-exp).
        fn fast(
            &mut self,
            op: &crate::fast::imp::FastOp,
            operands: &[Operand<'_>],
            outputs: &[Output],
        ) -> Result<Vec<Data>> {
            use crate::fast::imp::FastOp;
            let alloc = |o: &Output| Buffer::try_alloc_gpu(o.size * o.dtype.size());
            if let FastOp::Attention {
                scale,
                causal,
                mask,
                sinks,
                window,
                passes,
                blocks,
                gqa_kernel,
                tk1,
                lse,
            } = *op
            {
                let mut out = alloc(&outputs[0])?;
                let mut lse_buf = match lse {
                    true => Some(alloc(&outputs[1])?),
                    false => None,
                };
                let flags = AttentionFlags {
                    scale: f32::from_bits(scale),
                    causal,
                    has_mask: mask,
                    has_sinks: sinks,
                    window,
                    passes,
                    blocks: blocks as usize,
                    gqa_kernel,
                    tk1,
                };
                self.attention(operands, &outputs[0], flags, &mut out, lse_buf.as_mut())?;
                let mut data = vec![Data::new(out)];
                data.extend(lse_buf.map(Data::new));
                return Ok(data);
            }
            if let FastOp::GatedDelta { steps } = *op {
                return self.gated_delta(operands, outputs, steps);
            }
            if *op == FastOp::GatedDeltaSlots {
                return self.gated_delta_slots(operands, outputs);
            }
            if let FastOp::AttentionVjp { scale, causal } = *op {
                return self.attention_vjp(operands, outputs, f32::from_bits(scale), causal);
            }
            if let FastOp::MoeRoute { k, normalize } = *op {
                return self.moe_route(operands[0], (k, normalize), outputs);
            }
            if *op == FastOp::WeightedSum {
                return self.weighted_sum(operands, &outputs[0]);
            }
            if let FastOp::ConvSlots { silu } = *op {
                let mut pool = Buffer::try_alloc_gpu(outputs[1].size * outputs[1].dtype.size())?;
                self.copy(operands[2], &mut pool)?;
                let y = self.conv_slots_into(operands, outputs, &mut pool, silu)?;
                return Ok(vec![y, Data::new(pool)]);
            }
            if let FastOp::GatherQmm {
                quant,
                transpose,
                global_scale,
            } = *op
            {
                let (group_size, bits) = quant.checked("gather_qmm")?;
                let mut out = alloc(&outputs[0])?;
                if outputs[0].size == 0 {
                    return Ok(vec![Data::new(out)]);
                }
                if quant.mode != crate::QuantMode::Affine {
                    let options = (quant, transpose, global_scale);
                    self.fp_gather_qmm(operands, &outputs[0], options, &mut out)?;
                    return Ok(vec![Data::new(out)]);
                }
                self.gather_qmm(
                    operands,
                    &outputs[0],
                    (group_size, bits as u8),
                    transpose,
                    &mut out,
                )?;
                return Ok(vec![Data::new(out)]);
            }
            if *op == FastOp::GatherMm {
                let mut out = alloc(&outputs[0])?;
                self.gather_mm(operands, &outputs[0], &mut out)?;
                return Ok(vec![Data::new(out)]);
            }
            if let FastOp::AddRmsNorm { eps } = *op {
                return self.add_rms_norm(operands, outputs, eps);
            }
            if let FastOp::ResidualRmsNorm { eps, scaled, next } = *op {
                return self.residual_rms_norm(operands, outputs, (eps, scaled, next));
            }
            if let FastOp::Conv { .. } = op {
                return self.conv(op, operands, outputs);
            }
            if *op == FastOp::SegmentedMm {
                return self.segmented_mm(operands, &outputs[0]);
            }
            if let FastOp::QuantizeDequantize { quant } = *op {
                return self.quantize_dequantize(operands, &outputs[0], quant.mode);
            }
            if let FastOp::BlockMaskedMm {
                block_size,
                out_mask,
                op_mask,
            } = *op
            {
                return self.block_masked_mm(
                    operands,
                    &outputs[0],
                    (block_size, out_mask, op_mask),
                );
            }
            if let FastOp::Hadamard { scale } = *op {
                return self.hadamard(operands[0], &outputs[0], f32::from_bits(scale));
            }
            if let FastOp::PagedQuantizedAttention { scale } = *op {
                let mut out = alloc(&outputs[0])?;
                self.quantized_attention(
                    operands,
                    (f32::from_bits(scale), 64, 8, false),
                    true,
                    &mut out,
                )?;
                return Ok(vec![Data::new(out)]);
            }
            if let FastOp::QuantizedAttention {
                scale,
                group_size,
                bits,
                sinks,
            } = *op
            {
                let mut out = alloc(&outputs[0])?;
                let options = (f32::from_bits(scale), group_size, bits, sinks);
                self.quantized_attention(operands, options, false, &mut out)?;
                return Ok(vec![Data::new(out)]);
            }
            if let FastOp::PagedAttention {
                scale,
                window,
                sinks,
            } = *op
            {
                let mut out = alloc(&outputs[0])?;
                let options = (f32::from_bits(scale), window, sinks);
                self.paged_attention(operands, options, &mut out)?;
                return Ok(vec![Data::new(out)]);
            }
            if *op == FastOp::PagedWrite {
                let mut out = alloc(&outputs[0])?;
                self.copy(operands[0], &mut out)?;
                self.paged_write_into(&operands[1..], &outputs[0].shape, &mut out)?;
                return Ok(vec![Data::new(out)]);
            }
            if let FastOp::NormRope { cache, .. } = *op {
                let mut out = alloc(&outputs[0])?;
                if !cache {
                    self.norm_rope_into(op, operands, &outputs[0].shape, &mut out)?;
                    return Ok(vec![Data::new(out)]);
                }
                self.copy(operands[0], &mut out)?;
                self.norm_rope_into(op, &operands[1..], &outputs[0].shape, &mut out)?;
                return Ok(vec![Data::new(out)]);
            }
            let mut out = alloc(&outputs[0])?;
            let x = self.packed(operands[0], true)?;
            let dt = operands[0].0.dtype;
            let dtn = dt.name();
            let axis = x.shape[x.shape.len() - 1];
            let rows = x.shape.iter().product::<usize>() / axis;
            let u32b = |v: usize| (v as u32).to_le_bytes();
            let i32b = |v: usize| (v as i32).to_le_bytes();
            // A 1-D parameter's stride (0 for the scalar placeholders).
            let stride = |p: &Packed<'_>| u32b(usize::from(!p.shape.is_empty()));
            let mut extra = Vec::new();
            match op {
                FastOp::Softmax { .. } | FastOp::LogSumExp => {
                    // Float32 accumulates in float32 either way (MLX's names).
                    let kind = match op {
                        FastOp::Softmax { precise: true } if dt != DType::F32 => "softmax_precise",
                        FastOp::Softmax { .. } => "softmax",
                        _ => "logsumexp",
                    };
                    self.row_softmax(kind, dt, (rows, axis), Some(x.arg()), None, &mut out)?;
                }
                FastOp::CausalSoftmax { rows: tile } => {
                    let tile = Some(*tile as usize);
                    self.row_softmax("softmax", dt, (rows, axis), Some(x.arg()), tile, &mut out)?;
                }
                FastOp::RmsNorm { eps } | FastOp::LayerNorm { eps } => {
                    let layer = matches!(op, FastOp::LayerNorm { .. });
                    let w = self.packed(operands[1], true)?;
                    let b = match layer {
                        true => Some(self.packed(operands[2], true)?),
                        false => None,
                    };
                    let (limit, reads) = if layer { (6656, 8) } else { (4096, 4) };
                    let name = |looped: bool| {
                        format!(
                            "nuvec_{}{}_{dtn}",
                            if layer { "layer_norm" } else { "rms" },
                            if looped { "_looped" } else { "" }
                        )
                    };
                    let mut looped = axis > limit;
                    let mut pipeline = self.pipeline(&name(looped))?;
                    if !looped && row_threads(axis, reads) > pipeline.max_threads_per_threadgroup()
                    {
                        looped = true;
                        pipeline = self.pipeline(&name(true))?;
                    }
                    let group = if looped {
                        pipeline.max_threads_per_threadgroup()
                    } else {
                        row_threads(axis, reads)
                    };
                    let (e, n, ws) = (eps.to_le_bytes(), u32b(axis), stride(&w));
                    let bs = b.as_ref().map(stride).unwrap_or_default();
                    let mut args = vec![x.arg(), w.arg()];
                    if let Some(b) = &b {
                        args.push(b.arg());
                    }
                    args.push(Arg::write(out.metal_mut().expect("device storage")));
                    args.extend([Arg::bytes(&e), Arg::bytes(&n), Arg::bytes(&ws)]);
                    if layer {
                        args.push(Arg::bytes(&bs));
                    }
                    self.dispatch_rows(&pipeline, &args, rows, group)?;
                }
                FastOp::RmsNormVjp { eps } | FastOp::LayerNormVjp { eps } => {
                    let layer = matches!(op, FastOp::LayerNormVjp { .. });
                    let w = self.packed(operands[1], true)?;
                    let g = self.packed(operands[if layer { 3 } else { 2 }], true)?;
                    let has_w = !w.shape.is_empty();
                    let (limit, reads) = if layer { (8192, 8) } else { (4096, 4) };
                    let name = |looped: bool| {
                        format!(
                            "nuvec_vjp_{}{}_{dtn}",
                            if layer { "layer_norm" } else { "rms" },
                            if looped { "_looped" } else { "" }
                        )
                    };
                    let mut looped = axis > limit;
                    let mut pipeline = self.pipeline_with(&name(looped), &[(20, has_w)])?;
                    if !looped && row_threads(axis, reads) > pipeline.max_threads_per_threadgroup()
                    {
                        looped = true;
                        pipeline = self.pipeline_with(&name(true), &[(20, has_w)])?;
                    }
                    // RMS rows are grouped (about 512 threadgroups); layer norm: one row each.
                    let per_group = if !layer && !looped {
                        rows.div_ceil(512)
                    } else {
                        1
                    };
                    let groups = rows.div_ceil(per_group);
                    let group = if looped {
                        pipeline.max_threads_per_threadgroup()
                    } else {
                        row_threads(axis, reads)
                    };
                    let mut temp = Buffer::try_alloc_gpu(if has_w {
                        groups * axis * dt.size()
                    } else {
                        dt.size()
                    })?;
                    let (e, n, ws) = (eps.to_le_bytes(), u32b(axis), stride(&w));
                    let (nr, rpg) = (u32b(rows), u32b(per_group));
                    let mut args = vec![
                        x.arg(),
                        w.arg(),
                        g.arg(),
                        Arg::write(out.metal_mut().expect("device storage")),
                        Arg::write(temp.metal_mut().expect("device storage")),
                        Arg::bytes(&e),
                        Arg::bytes(&n),
                        Arg::bytes(&ws),
                    ];
                    if !layer && !looped {
                        args.extend([Arg::bytes(&nr), Arg::bytes(&rpg)]);
                    }
                    let launches = if !layer && !looped { groups } else { rows };
                    self.dispatch_rows(&pipeline, &args, launches, group)?;
                    drop(args);
                    let mut dw = alloc(&outputs[1])?;
                    if has_w {
                        self.sum_rows(temp, dt, (groups, axis), &mut dw)?;
                    } else {
                        dw.bytes_mut().fill(0);
                    }
                    extra.push(dw);
                    if layer {
                        let mut db = alloc(&outputs[2])?;
                        if operands[2].0.shape.is_empty() {
                            db.bytes_mut().fill(0);
                        } else {
                            let g = operands[3];
                            let axes: Vec<usize> = (0..g.0.shape.len() - 1).collect();
                            self.reduce(ReduceOp::Sum, &axes, g, &mut db)?;
                        }
                        extra.push(db);
                    }
                }
                FastOp::Rope {
                    dims,
                    traditional,
                    base,
                    scale,
                    forward,
                } => {
                    let nd = x.shape.len();
                    let (b, t, d) = (x.shape[0], x.shape[nd - 2], x.shape[nd - 1]);
                    let heads = x.shape[1..nd - 2].iter().product::<usize>();
                    if *dims < d {
                        // The features past `dims` pass through unchanged.
                        self.copy(operands[0], &mut out)?;
                    }
                    let offset = self.packed(operands[1], true)?;
                    let freqs = match operands.get(2) {
                        Some(f) => Some(self.packed(*f, true)?),
                        None => None,
                    };
                    let size = x.shape.iter().product::<usize>();
                    let large = size > i32::MAX as usize;
                    let single = t == 1 && operands[1].0.size == 1 && !large;
                    let name = format!(
                        "nuvec_rope_{}{}{}{dtn}",
                        if single { "single_" } else { "" },
                        if freqs.is_some() { "freqs_" } else { "" },
                        if large { "large_" } else { "" }
                    );
                    let constants = [(21, *forward), (22, *traditional), (23, false)];
                    let pipeline = self.pipeline_with(&name, &constants)?;
                    let mat = (t * d) as i64;
                    let strides: [i64; 3] = [mat, d as i64, 1];
                    let strides = bytemuck::bytes_of(&strides).to_vec();
                    let offset_stride = i64::from(operands[1].0.size > 1).to_le_bytes();
                    let (sc, nh) = (scale.to_le_bytes(), i32b(heads));
                    let log_base = f32::from_bits(*base).log2().to_le_bytes();
                    let mat_b = mat.to_le_bytes();
                    let freq_stride = 1i64.to_le_bytes();
                    let mut args = vec![
                        x.arg(),
                        Arg::write(out.metal_mut().expect("device storage")),
                        offset.arg(),
                        Arg::bytes(&sc),
                    ];
                    let grid = if single {
                        args.push(Arg::bytes(&mat_b));
                        [dims / 2, b * heads, 1]
                    } else {
                        args.extend([
                            Arg::bytes(&strides),
                            Arg::bytes(&strides),
                            Arg::bytes(&offset_stride),
                            Arg::bytes(&nh),
                        ]);
                        [dims / 2, t, b * heads.div_ceil(4)]
                    };
                    // Buffers 10 and 11: the frequencies (or the base) sit at fixed indices.
                    let unused = [0u8; 4];
                    while args.len() < 10 {
                        args.push(Arg::bytes(&unused));
                    }
                    match &freqs {
                        Some(f) => args.extend([f.arg(), Arg::bytes(&freq_stride)]),
                        None => args.push(Arg::bytes(&log_base)),
                    }
                    self.encode_grid(&pipeline, &args, grid)?;
                    self.counted()?;
                }
                FastOp::Attention { .. }
                | FastOp::AddRmsNorm { .. }
                | FastOp::ResidualRmsNorm { .. }
                | FastOp::NormRope { .. }
                | FastOp::Conv { .. }
                | FastOp::Hadamard { .. }
                | FastOp::SegmentedMm
                | FastOp::BlockMaskedMm { .. }
                | FastOp::QuantizeDequantize { .. }
                | FastOp::PagedAttention { .. }
                | FastOp::PagedQuantizedAttention { .. }
                | FastOp::QuantizedAttention { .. }
                | FastOp::PagedWrite
                | FastOp::MoeRoute { .. }
                | FastOp::WeightedSum
                | FastOp::ConvSlots { .. }
                | FastOp::GatedDelta { .. }
                | FastOp::GatedDeltaSlots
                | FastOp::GatherQmm { .. }
                | FastOp::AttentionVjp { .. }
                | FastOp::GatherMm => {
                    unreachable!("handled above")
                }
                FastOp::CrossEntropy | FastOp::CrossEntropyVjp => {
                    let vjp = *op == FastOp::CrossEntropyVjp;
                    let name =
                        format!("nuvec_cross_entropy{}_{dtn}", if vjp { "_vjp" } else { "" });
                    let pipeline = self.pipeline(&name)?;
                    let max = pipeline.max_threads_per_threadgroup() / 32 * 32;
                    let group = row_threads(axis, 4).clamp(32, max);
                    let rest = (1..operands.len())
                        .map(|i| self.packed(operands[i], true))
                        .collect::<Result<Vec<_>>>()?;
                    let n = i32b(axis);
                    let mut args = vec![x.arg()];
                    args.extend(rest.iter().map(Packed::arg));
                    args.extend([
                        Arg::write(out.metal_mut().expect("device storage")),
                        Arg::bytes(&n),
                    ]);
                    self.dispatch_rows(&pipeline, &args, rows, group)?;
                }
            }
            let mut data = vec![Data::new(out)];
            data.extend(extra.into_iter().map(Data::new));
            Ok(data)
        }

        /// A custom kernel ([`crate::fast::MetalKernel`]): its source generated for the inputs'
        /// dtypes, compiled once per source, and dispatched over its grid. Outputs with an
        /// initial value start as copies of it.
        fn metal_kernel(
            &mut self,
            call: &crate::kernel::KernelCall,
            operands: &[Operand<'_>],
            outputs: &[Output],
        ) -> Result<Vec<Data>> {
            use crate::kernel::{Binding, InputLayout};
            let n = call.input_count();
            let ins = operands[..n]
                .iter()
                .map(|&o| match call.row_contiguous_inputs() {
                    true => self.packed(o, true),
                    false => self.view_if(o, true),
                })
                .collect::<Result<Vec<_>>>()?;
            let layouts: Vec<InputLayout> = operands[..n]
                .iter()
                .map(|(m, _)| InputLayout {
                    dtype: m.dtype,
                    scalar: m.shape.is_empty(),
                })
                .collect();
            let mut outs = outputs
                .iter()
                .map(|o| Buffer::try_alloc_gpu(o.size * o.dtype.size()))
                .collect::<Result<Vec<_>>>()?;
            for (i, out) in outs.iter_mut().enumerate() {
                if let Some(&init) = operands.get(n + i) {
                    self.copy(init, out)?;
                }
            }
            let (name, source) = call.source(&layouts);
            if call.verbose {
                println!("Generated source code for `{name}`:\n```\n{source}\n```");
            }
            let device = self
                .device()
                .ok_or(Error::UnsupportedDevice(Device::gpu(0)))?;
            let pipeline = device
                .pipeline_from_source(&name, || source)
                .map_err(backend)?;
            let bindings = call.bindings(&layouts);
            let consts: Vec<Vec<u8>> = bindings
                .iter()
                .map(|b| match *b {
                    Binding::Shape(i) => shape_bytes(&ins[i].shape),
                    Binding::Strides(i) => strides_bytes(&ins[i].strides),
                    Binding::Ndim(i) => (ins[i].shape.len() as i32).to_le_bytes().to_vec(),
                    _ => Vec::new(),
                })
                .collect();
            let mut writes = outs
                .iter_mut()
                .map(|b| Some(b.metal_mut().expect("device storage")))
                .collect::<Vec<_>>();
            let mut args = Vec::with_capacity(bindings.len());
            for (b, c) in bindings.iter().zip(&consts) {
                args.push(match *b {
                    Binding::Input(i) => ins[i].arg(),
                    Binding::Output(i) => Arg::write(writes[i].take().expect("bound once")),
                    _ => Arg::bytes(c),
                });
            }
            self.encode_threads(&pipeline, &args, call.grid, call.threadgroup)?;
            drop(args);
            self.counted()?;
            Ok(outs.into_iter().map(Data::new).collect())
        }

        /// mlx-lm's gated delta kernels (`gated_delta.py`), generated for the head sizes and
        /// dtypes as its `metal_kernel`s are: `(q, k, v, g, beta, state)` to `(y, state)`.
        /// One SIMD-group per value row, or, for `Dk = 128` with float32 gates and state,
        /// the packed kernel (eight rows per SIMD-group).
        /// [`crate::fast::FastOp::AddRmsNorm`]: `x + r` and its RMS normalisation, one
        /// threadgroup per row (looped over long rows, as the RMS kernels).
        fn add_rms_norm(
            &mut self,
            operands: &[Operand<'_>],
            outputs: &[Output],
            eps: u32,
        ) -> Result<Vec<Data>> {
            let x = self.packed(operands[0], true)?;
            let r = self.packed(operands[1], true)?;
            let w = self.packed(operands[2], true)?;
            let dtn = operands[0].0.dtype.name();
            let axis = x.shape[x.shape.len() - 1];
            let rows = x.shape.iter().product::<usize>() / axis;
            let name = |looped: bool| {
                format!("nuvec_add_rms{}_{dtn}", if looped { "_looped" } else { "" })
            };
            let mut looped = axis > 4096;
            let mut pipeline = self.pipeline(&name(looped))?;
            if !looped && row_threads(axis, 4) > pipeline.max_threads_per_threadgroup() {
                looped = true;
                pipeline = self.pipeline(&name(true))?;
            }
            let group = if looped {
                pipeline.max_threads_per_threadgroup()
            } else {
                row_threads(axis, 4)
            };
            let alloc = |o: &Output| Buffer::try_alloc_gpu(o.size * o.dtype.size());
            let (mut sum, mut out) = (alloc(&outputs[0])?, alloc(&outputs[1])?);
            let e = eps.to_le_bytes();
            let n = (axis as u32).to_le_bytes();
            let ws = u32::from(!w.shape.is_empty()).to_le_bytes();
            let args = [
                x.arg(),
                r.arg(),
                w.arg(),
                Arg::write(sum.metal_mut().expect("device storage")),
                Arg::write(out.metal_mut().expect("device storage")),
                Arg::bytes(&e),
                Arg::bytes(&n),
                Arg::bytes(&ws),
            ];
            self.dispatch_rows(&pipeline, &args, rows, group)?;
            Ok(vec![Data::new(sum), Data::new(out)])
        }

        /// [`crate::fast::FastOp::ResidualRmsNorm`]: `(h + rms(x)) · scale` and its RMS
        /// normalisation, one threadgroup per row. The single-row or looped variant and the
        /// threadgroup size are the RMS kernel's, so both reductions add as it adds.
        fn residual_rms_norm(
            &mut self,
            operands: &[Operand<'_>],
            outputs: &[Output],
            (eps, scaled, next): (u32, bool, Option<u32>),
        ) -> Result<Vec<Data>> {
            let packed = operands
                .iter()
                .map(|&o| self.packed(o, true))
                .collect::<Result<Vec<_>>>()?;
            let (h, x, w) = (&packed[0], &packed[1], &packed[2]);
            let dtn = operands[0].0.dtype.name();
            let axis = h.shape[h.shape.len() - 1];
            let rows = h.shape.iter().product::<usize>() / axis;
            let rms =
                |looped: bool| format!("nuvec_rms{}_{dtn}", if looped { "_looped" } else { "" });
            let mut looped = axis > 4096;
            let mut pipeline = self.pipeline(&rms(looped))?;
            if !looped && row_threads(axis, 4) > pipeline.max_threads_per_threadgroup() {
                looped = true;
                pipeline = self.pipeline(&rms(true))?;
            }
            let group = if looped {
                pipeline.max_threads_per_threadgroup()
            } else {
                row_threads(axis, 4)
            };
            let name = format!(
                "nuvec_residual_rms{}_{dtn}_s{}_n{}",
                if looped { "_looped" } else { "" },
                u8::from(scaled),
                u8::from(next.is_some())
            );
            let pipeline = self.pipeline(&name)?;
            if pipeline.max_threads_per_threadgroup() < group {
                return Err(Error::Backend(format!(
                    "{name}: {group} threads per threadgroup needed, {} available",
                    pipeline.max_threads_per_threadgroup()
                )));
            }
            let alloc = |o: &Output| Buffer::try_alloc_gpu(o.size * o.dtype.size());
            let mut outs = outputs.iter().map(alloc).collect::<Result<Vec<_>>>()?;
            let stride = |p: &Packed<'_>| u32::from(!p.shape.is_empty()).to_le_bytes();
            let (e, e2) = (eps.to_le_bytes(), next.unwrap_or(0).to_le_bytes());
            let n = (axis as u32).to_le_bytes();
            let (ws, ws2) = (stride(w), stride(&packed[packed.len() - 1]));
            let mut args = vec![h.arg(), x.arg(), w.arg()];
            // Absent operands bind the weight again (never read).
            args.push(if scaled { packed[3].arg() } else { w.arg() });
            args.push(if next.is_some() {
                packed[packed.len() - 1].arg()
            } else {
                w.arg()
            });
            let (first, rest) = outs.split_at_mut(1);
            args.push(Arg::write(first[0].metal_mut().expect("device storage")));
            match rest.first_mut() {
                Some(o) => args.push(Arg::write(o.metal_mut().expect("device storage"))),
                None => args.push(Arg::bytes(&e2)),
            }
            args.extend([Arg::bytes(&e), Arg::bytes(&e2), Arg::bytes(&n)]);
            args.extend([Arg::bytes(&ws), Arg::bytes(&ws2)]);
            self.dispatch_rows(&pipeline, &args, rows, group)?;
            Ok(outs.into_iter().map(Data::new).collect())
        }

        /// MLX's softmax or log-sum-exp kernel (`kind`) over `rows` rows of `axis` values,
        /// from `input` (`None`: in place, reading `out`).
        fn row_softmax(
            &mut self,
            kind: &str,
            dt: DType,
            (rows, axis): (usize, usize),
            input: Option<Arg<'_>>,
            causal: Option<usize>,
            out: &mut Buffer,
        ) -> Result<()> {
            // The causal variants (`FastOp::CausalSoftmax`) take the rows per block.
            let prefix = if causal.is_some() { "causal_" } else { "" };
            let name = |looped: bool| {
                format!(
                    "nuvec_{prefix}{kind}_{}_{}",
                    if looped { "looped" } else { "block" },
                    dt.name()
                )
            };
            // One block per row while the row fits the pipeline's threadgroup limit (which
            // depends on the GPU), else the looped kernel.
            let constants: &[(usize, bool)] = if input.is_none() { &[(451, true)] } else { &[] };
            let mut pipeline = self.pipeline_with(&name(axis > 4096), constants)?;
            let mut looped = axis > 4096;
            if !looped && row_threads(axis, 4) > pipeline.max_threads_per_threadgroup() {
                looped = true;
                pipeline = self.pipeline_with(&name(true), constants)?;
            }
            let group = if looped {
                pipeline.max_threads_per_threadgroup()
            } else {
                row_threads(axis, 4)
            };
            let n = (axis as i32).to_le_bytes();
            let tile = (causal.unwrap_or(1) as i32).to_le_bytes();
            let args = [
                input.unwrap_or(Arg::Unused),
                Arg::write(out.metal_mut().expect("device storage")),
                Arg::bytes(&n),
                Arg::bytes(&tile),
            ];
            self.dispatch_rows(&pipeline, &args, rows, group)
        }

        /// Softmax over the last axis written into its donated input's buffer (`base`): each
        /// thread writes only the values it read.
        /// With `causal` ([`crate::fast::FastOp::CausalSoftmax`]'s rows per block), masked.
        pub(crate) fn softmax_in_place(
            &mut self,
            mut base: Data,
            out: &Output,
            causal: Option<usize>,
            precise: bool,
        ) -> Result<Data> {
            let axis = out.shape.last().copied().unwrap_or(1);
            let rows = out.size / axis.max(1);
            let buffer = Arc::get_mut(&mut base.buffer).expect("donated data has one handle");
            // The causal variants are precise (MLX's attention composition).
            let kind = match precise && causal.is_none() && out.dtype != DType::F32 {
                true => "softmax_precise",
                false => "softmax",
            };
            self.row_softmax(kind, out.dtype, (rows, axis), None, causal, buffer)?;
            Ok(base)
        }

        /// [`crate::fast::FastOp::QuantizedAttention`]: the quantized first pass
        /// (`sdpa_vector_q_2pass_1`, one SIMD-group per query head, MLX's key partitions)
        /// and MLX's second.
        fn quantized_attention(
            &mut self,
            operands: &[Operand<'_>],
            (scale, group_size, bits, sinks): (f32, u32, u32, bool),
            paged: bool,
            buffer: &mut Buffer,
        ) -> Result<()> {
            // Threads per threadgroup (the kernel's tile of keys).
            const TG: usize = 128;
            let q = self.packed(operands[0], true)?;
            let (b, hq, d) = (q.shape[0], q.shape[1], q.shape[3]);
            let shape = &operands[1].0.shape;
            let hkv = shape[1];
            let lk = if paged {
                shape[2] * operands[7].0.shape[1]
            } else {
                shape[2]
            };
            let gqa = hq / hkv;
            // Each (batch, key head) a whole stride apart, positions a stride apart, the
            // last axis contiguous.
            let ok = |m: &Output| {
                if paged {
                    return false;
                }
                m.strides[3] == 1
                    && (m.shape[0] == 1
                        || m.shape[1] == 1
                        || m.strides[0] == m.strides[1] * m.shape[1] as isize)
            };
            let mut sides = Vec::with_capacity(2);
            for at in [1, 4] {
                let w = self.view_if(operands[at], ok(operands[at].0))?;
                let same = operands[at + 1].0.strides == operands[at + 2].0.strides;
                let s = self.view_if(operands[at + 1], same && ok(operands[at + 1].0))?;
                let bi = self.view_if(operands[at + 2], same && ok(operands[at + 2].0))?;
                sides.push((w, s, bi));
            }
            let head = |p: &Packed<'_>| match p.shape[1] {
                1 => p.strides[0],
                _ => p.strides[1],
            } as i64;
            let mut strides = [0i64; 8];
            for (i, (w, s, _)) in sides.iter().enumerate() {
                strides[4 * i..4 * i + 4].copy_from_slice(&[
                    head(w),
                    w.strides[2] as i64,
                    head(s),
                    s.strides[2] as i64,
                ]);
            }
            let sinks = match sinks {
                true => Some(self.packed(operands[7], true)?),
                false => None,
            };
            // Key partitions (multiples of 32, as MLX's second pass reads them): 32 up to
            // 8K keys, else about 512 threadgroups (M4 Pro, `just bench-kv-attention`).
            let blocks = match lk {
                ..=8192 => 32,
                _ => (512 / (hkv * b).max(1)).next_power_of_two().clamp(32, 1024),
            };
            let rows = b * hq;
            let dtype = operands[0].0.dtype;
            let dtn = dtype.name();
            let mut partial = Buffer::try_alloc_gpu(rows * blocks * d * dtype.size())?;
            let mut sums = Buffer::try_alloc_gpu(rows * blocks * 4)?;
            let mut maxs = Buffer::try_alloc_gpu(rows * blocks * 4)?;
            let n = i32::try_from(lk)
                .map_err(|_| Error::InvalidArgument("quantized_attention: too long".into()))?
                .to_le_bytes();
            let sc = scale.to_le_bytes();
            {
                let mut args = vec![q.arg()];
                for (w, s, bi) in &sides {
                    args.extend([w.arg(), s.arg(), bi.arg()]);
                }
                args.extend([
                    Arg::write(partial.metal_mut().expect("device storage")),
                    Arg::write(sums.metal_mut().expect("device storage")),
                    Arg::write(maxs.metal_mut().expect("device storage")),
                    Arg::bytes(&n),
                    Arg::bytes(bytemuck::bytes_of(&strides)),
                    Arg::bytes(&sc),
                ]);
                match &sinks {
                    Some(s) => args.push(s.arg()),
                    None => args.push(q.arg()),
                }
                let (table, lengths, layout);
                if paged {
                    table = self.packed(operands[7], true)?;
                    lengths = self.packed(operands[8], true)?;
                    layout = [
                        shape[2].trailing_zeros() as i32,
                        table.shape[1] as i32,
                        shape[0] as i32,
                    ];
                    args.extend([
                        table.arg(),
                        lengths.arg(),
                        Arg::bytes(bytemuck::bytes_of(&layout)),
                    ]);
                }
                let name = format!(
                    "nuvec_sdpa_vector_q_2pass_1_{dtn}_{d}_b{bits}_gs{group_size}_g{gqa}{}",
                    if sinks.is_some() { "_sinks" } else { "" }
                );
                let pipeline = self.pipeline_with(&name, &[(48, paged)])?;
                self.encode_groups(&pipeline, &args, [hkv, b, blocks], [TG, 1, 1])?;
                self.counted()?;
            }
            let bl = (blocks as i32).to_le_bytes();
            let args = [
                Arg::read(partial.metal().expect("device storage")),
                Arg::read(sums.metal().expect("device storage")),
                Arg::read(maxs.metal().expect("device storage")),
                Arg::write(buffer.metal_mut().expect("device storage")),
                Arg::bytes(&bl),
            ];
            let name = format!("nuvec_sdpa_vector_2pass_2_{dtn}_{d}");
            self.dispatch_groups(&name, &args, [b * hq, 1, 1], [1024, 1, 1])
        }

        /// [`crate::fast::FastOp::PagedAttention`]: one threadgroup of 32 SIMD-groups per
        /// (sequence, query head, query), as MLX's single-pass vector attention.
        fn paged_attention(
            &mut self,
            operands: &[Operand<'_>],
            (scale, window, sinks): (f32, u32, bool),
            buffer: &mut Buffer,
        ) -> Result<()> {
            use nuvec_gpu::Constant;
            let ins = operands
                .iter()
                .map(|&o| self.packed(o, true))
                .collect::<Result<Vec<_>>>()?;
            let constants = [
                (40, Constant::Bool(sinks)),
                (41, Constant::Bool(window > 0)),
            ];
            let wb = (window as i32).to_le_bytes();
            // The windowed kernels (`_w`).
            let w = if window > 0 { "_w" } else { "" };
            let (q, cache, tables) = (operands[0].0, operands[1].0, operands[3].0);
            let (b, hq, lq, d) = (q.shape[0], q.shape[1], q.shape[2], q.shape[3]);
            let (num_blocks, hkv, block_size) = (cache.shape[0], cache.shape[1], cache.shape[2]);
            let max_blocks = tables.shape[1];
            let as_i32 = |v: usize| {
                i32::try_from(v)
                    .map_err(|_| Error::InvalidArgument("paged_attention: too large".into()))
            };
            // The kernels clamp positions to the capacity in `int`s, with headroom for the
            // key loops' strides.
            let capacity = max_blocks * block_size;
            as_i32(capacity.saturating_mul(2).saturating_add(1 << 16))?;
            let shift = block_size.trailing_zeros() as usize;
            let sc = scale.to_le_bytes();
            let dtn = q.dtype.name();
            // Two passes as MLX's vector attention would take over the keys read (the
            // lengths are not known here: the table's capacity, or the window's keys), with
            // its key partitions.
            let class = self
                .device()
                .and_then(|dev| dev.info().class)
                .unwrap_or('g');
            let gqa = hq / hkv;
            let span = match window {
                0 => capacity,
                w => capacity.min(w as usize + lq - 1),
            };
            if crate::fast::plan::vector_two_pass(class, span, hkv < hq) && 32 * gqa * lq <= 1024 {
                let blocks = crate::fast::plan::vector_blocks(class, span, gqa * lq);
                let rows = b * hq * lq;
                let mut partial = Buffer::try_alloc_gpu(rows * blocks * d * q.dtype.size())?;
                let mut sums = Buffer::try_alloc_gpu(rows * blocks * 4)?;
                let mut maxs = Buffer::try_alloc_gpu(rows * blocks * 4)?;
                let params = [
                    as_i32(hkv)?,
                    as_i32(lq)?,
                    as_i32(shift)?,
                    as_i32(max_blocks)?,
                    as_i32(blocks)?,
                    as_i32(num_blocks)?,
                ];
                {
                    let mut args: Vec<Arg<'_>> = ins.iter().take(3).map(Packed::arg).collect();
                    args.extend([
                        Arg::write(partial.metal_mut().expect("device storage")),
                        Arg::write(sums.metal_mut().expect("device storage")),
                        Arg::write(maxs.metal_mut().expect("device storage")),
                        ins[3].arg(),
                        ins[4].arg(),
                        Arg::bytes(bytemuck::bytes_of(&params)),
                        Arg::bytes(&sc),
                    ]);
                    if sinks {
                        args.push(ins[5].arg());
                    }
                    if window > 0 {
                        while args.len() < 11 {
                            args.push(Arg::bytes(&wb));
                        }
                        args.push(Arg::bytes(&wb));
                    }
                    let name = format!("nuvec_paged_attention_2pass_1_{dtn}_{d}{w}");
                    let pipeline = self
                        .device()
                        .ok_or(Error::UnsupportedDevice(Device::gpu(0)))?
                        .pipeline_with_constants(&name, &constants)
                        .map_err(backend)?;
                    self.encode_groups(&pipeline, &args, [hkv, b, blocks], [32, gqa, lq])?;
                    self.counted()?;
                }
                let bl = as_i32(blocks)?.to_le_bytes();
                let args = [
                    Arg::read(partial.metal().expect("device storage")),
                    Arg::read(sums.metal().expect("device storage")),
                    Arg::read(maxs.metal().expect("device storage")),
                    Arg::write(buffer.metal_mut().expect("device storage")),
                    Arg::bytes(&bl),
                ];
                let name = format!("nuvec_sdpa_vector_2pass_2_{dtn}_{d}");
                return self.dispatch_groups(&name, &args, [b * hq, lq, 1], [1024, 1, 1]);
            }
            let params = [
                as_i32(hq)?,
                as_i32(hkv)?,
                as_i32(lq)?,
                as_i32(shift)?,
                as_i32(max_blocks)?,
                as_i32(num_blocks)?,
            ];
            let mut args: Vec<Arg<'_>> = ins.iter().take(3).map(Packed::arg).collect();
            args.push(Arg::write(buffer.metal_mut().expect("device storage")));
            args.extend([ins[3].arg(), ins[4].arg()]);
            args.extend([Arg::bytes(bytemuck::bytes_of(&params)), Arg::bytes(&sc)]);
            if sinks {
                args.push(ins[5].arg());
            }
            if window > 0 {
                while args.len() < 9 {
                    args.push(Arg::bytes(&wb));
                }
                args.push(Arg::bytes(&wb));
            }
            let name = format!("nuvec_paged_attention_{dtn}_{d}{w}");
            let pipeline = self
                .device()
                .ok_or(Error::UnsupportedDevice(Device::gpu(0)))?
                .pipeline_with_constants(&name, &constants)
                .map_err(backend)?;
            self.encode_groups(&pipeline, &args, [b * hq, lq, 1], [1024, 1, 1])?;
            self.counted()
        }

        /// [`crate::fast::FastOp::PagedWrite`]'s kernel over `(new, slots)` into a cache
        /// buffer of `cache_shape`: one thread per element of `new` (`[T, H, D]` or
        /// `[B, T, H, D]`), read through its strides.
        fn paged_write_into(
            &mut self,
            operands: &[Operand<'_>],
            cache_shape: &[usize],
            buffer: &mut Buffer,
        ) -> Result<()> {
            let (new, slots) = (
                self.view_if(operands[0], true)?,
                self.packed(operands[1], true)?,
            );
            let (b, s) = match new.shape.len() {
                3 => (1, [0, new.strides[0], new.strides[1], new.strides[2]]),
                _ => (
                    new.shape[0],
                    [
                        new.strides[0],
                        new.strides[1],
                        new.strides[2],
                        new.strides[3],
                    ],
                ),
            };
            let r = new.shape.len();
            let (t, hkv, d) = (new.shape[r - 3], new.shape[r - 2], new.shape[r - 1]);
            if b * t == 0 {
                return Ok(());
            }
            // Slots past `num_blocks · block_size` are skipped by the kernel.
            let as_i32 = |v: usize| {
                i32::try_from(v)
                    .map_err(|_| Error::InvalidArgument("paged_write: too large".into()))
            };
            let params = [
                as_i32(hkv)?,
                as_i32(cache_shape[2])?,
                as_i32(d)?,
                as_i32(cache_shape[0])?,
                as_i32(t)?,
            ];
            as_i32(b * t)?;
            let strides = s.map(|v| v as i64);
            let args = [
                new.arg(),
                slots.arg(),
                Arg::write(buffer.metal_mut().expect("device storage")),
                Arg::bytes(bytemuck::bytes_of(&params)),
                Arg::bytes(bytemuck::bytes_of(&strides)),
            ];
            let name = format!("nuvec_paged_write_{}", operands[0].0.dtype.name());
            let pipeline = self.pipeline(&name)?;
            let grid = [d, hkv, b * t];
            self.encode_grid(&pipeline, &args, grid)?;
            self.counted()
        }

        /// [`crate::fast::FastOp::PagedWrite`] into its cache's own buffer (donated as for
        /// `slice_update`): only the new positions are written.
        pub(crate) fn paged_write_in_place(
            &mut self,
            mut base: Data,
            operands: &[Operand<'_>],
            out: &Output,
        ) -> Result<Data> {
            let buffer = Arc::get_mut(&mut base.buffer).expect("donated data has one handle");
            self.paged_write_into(operands, &out.shape, buffer)?;
            Ok(base)
        }

        /// [`crate::fast::FastOp::NormRope`] into its cache's own buffer (`base`, donated
        /// as for `slice_update`): only the new positions are written.
        pub(crate) fn norm_rope_in_place(
            &mut self,
            mut base: Data,
            op: &crate::fast::imp::FastOp,
            operands: &[Operand<'_>],
            out: &Output,
        ) -> Result<Data> {
            let buffer = Arc::get_mut(&mut base.buffer).expect("donated data has one handle");
            self.norm_rope_into(op, operands, &out.shape, buffer)?;
            Ok(base)
        }

        /// [`crate::fast::FastOp::NormRope`]'s kernel over `([slots,] x, w[, positions]
        /// [, freqs])`, writing rows of a row-contiguous `[B, H, rows, D]` output
        /// (`out_shape`) from row `offset` (a cache) or 0, or of a pool `[blocks, H,
        /// block_size, D]` at their slots: one threadgroup per row, reading `x` through its
        /// strides.
        fn norm_rope_into(
            &mut self,
            op: &crate::fast::imp::FastOp,
            operands: &[Operand<'_>],
            out_shape: &[usize],
            buffer: &mut Buffer,
        ) -> Result<()> {
            let crate::fast::imp::FastOp::NormRope {
                eps,
                dims,
                traditional,
                base,
                scale,
                offset,
                cache,
                positions,
                paged,
            } = *op
            else {
                unreachable!("a norm_rope")
            };
            let at = usize::from(paged);
            let (meta, _) = operands[at];
            let (b, h, l, d) = (meta.shape[0], meta.shape[1], meta.shape[2], meta.shape[3]);
            if b * h * l == 0 {
                return Ok(());
            }
            let x = self.view_if(operands[at], d == 1 || meta.strides[3] == 1)?;
            let w = self.packed(operands[at + 1], true)?;
            let at_freqs = at + 2 + usize::from(positions);
            let freqs = match operands.get(at_freqs) {
                Some(&f) => Some(self.packed(f, true)?),
                None => None,
            };
            let per_row = match positions {
                true => Some(self.packed(operands[at + 2], true)?),
                false => None,
            };
            let slots = match paged {
                true => Some(self.packed(operands[0], true)?),
                false => None,
            };
            let name = format!(
                "nuvec_{}_rope_{}{}",
                if eps.is_some() { "norm" } else { "plain" },
                if freqs.is_some() { "freqs_" } else { "" },
                meta.dtype.name()
            );
            let pipeline =
                self.pipeline_with(&name, &[(22, traditional), (25, positions), (26, paged)])?;
            let rows = out_shape[2];
            let x_strides: [i64; 3] = [
                x.strides[0] as i64,
                x.strides[1] as i64,
                x.strides[2] as i64,
            ];
            let out_strides: [i64; 3] = [(h * rows * d) as i64, (rows * d) as i64, d as i64];
            let sizes: [i32; 4] = [h as i32, l as i32, d as i32, dims as i32];
            let e = f32::from_bits(eps.unwrap_or(0)).to_le_bytes();
            let at_row = (offset as i32).to_le_bytes();
            let write_at = (if cache && !paged { offset as i32 } else { 0 }).to_le_bytes();
            let sc = scale.to_le_bytes();
            let log_base = f32::from_bits(base).log2().to_le_bytes();
            // The pool's positions per block and blocks.
            let pool: [i32; 2] = [rows as i32, out_shape[0] as i32];
            let unused = [0u8; 4];
            let mut args = vec![
                x.arg(),
                w.arg(),
                Arg::write(buffer.metal_mut().expect("device storage")),
                Arg::bytes(&e),
                Arg::bytes(&at_row),
                Arg::bytes(&write_at),
                Arg::bytes(&sc),
                Arg::bytes(bytemuck::bytes_of(&x_strides)),
                Arg::bytes(bytemuck::bytes_of(&out_strides)),
                Arg::bytes(bytemuck::bytes_of(&sizes)),
                Arg::bytes(&log_base),
            ];
            args.push(match &freqs {
                Some(f) => f.arg(),
                None => Arg::bytes(&unused),
            });
            args.push(match &per_row {
                Some(p) => p.arg(),
                None => Arg::bytes(&unused),
            });
            args.push(match &slots {
                Some(s) => s.arg(),
                None => Arg::bytes(&unused),
            });
            args.push(Arg::bytes(bytemuck::bytes_of(&pool)));
            self.dispatch_rows(&pipeline, &args, b * h * l, row_threads(d, 4))
        }

        /// [`crate::fast::FastOp::MoeRoute`]: one threadgroup per row of experts.
        fn moe_route(
            &mut self,
            probs: Operand<'_>,
            (k, normalize): (usize, bool),
            outputs: &[Output],
        ) -> Result<Vec<Data>> {
            let p = self.packed(probs, true)?;
            let e = p.shape.last().copied().unwrap_or(0);
            let rows = p.shape.iter().product::<usize>() / e.max(1);
            let mut indices = Buffer::try_alloc_gpu(outputs[0].size * 4)?;
            let mut scores = Buffer::try_alloc_gpu(outputs[1].size * outputs[1].dtype.size())?;
            if rows > 0 {
                let sizes = [e as i32, k as i32, i32::from(normalize)].map(i32::to_le_bytes);
                let args = [
                    p.arg(),
                    Arg::write(indices.metal_mut().expect("device storage")),
                    Arg::write(scores.metal_mut().expect("device storage")),
                    Arg::bytes(&sizes[0]),
                    Arg::bytes(&sizes[1]),
                    Arg::bytes(&sizes[2]),
                ];
                let name = format!("nuvec_moe_route_{}", probs.0.dtype.name());
                self.dispatch_groups(&name, &args, [rows, 1, 1], [e.next_multiple_of(32), 1, 1])?;
            }
            Ok(vec![Data::new(indices), Data::new(scores)])
        }

        /// [`crate::fast::FastOp::ConvSlots`] into its donated pool (`base`): `operands` are
        /// all inputs but the pool (its metadata is `pool_meta`).
        pub(crate) fn conv_slots_in_place(
            &mut self,
            operands: &[Operand<'_>],
            pool_meta: &Output,
            mut base: Data,
            outputs: &[Output],
            silu: bool,
        ) -> Result<Vec<Data>> {
            let buffer = Arc::get_mut(&mut base.buffer).expect("donated data has one handle");
            let empty = Data::new(Buffer::try_alloc(0)?);
            let all = [operands[0], operands[1], (pool_meta, &empty), operands[2]];
            let y = self.conv_slots_into(&all, outputs, buffer, silu)?;
            Ok(vec![y, base])
        }

        /// The convolution at `slots` of `pool` (read and written in place); returns the
        /// outputs. `operands[2]` gives only the pool's metadata.
        fn conv_slots_into(
            &mut self,
            operands: &[Operand<'_>],
            outputs: &[Output],
            pool: &mut Buffer,
            silu: bool,
        ) -> Result<Data> {
            let mut y = Buffer::try_alloc_gpu(outputs[0].size * outputs[0].dtype.size())?;
            let (x, w, slots) = (
                self.packed(operands[0], true)?,
                self.packed(operands[1], true)?,
                self.packed(operands[3], true)?,
            );
            let (b, l, c) = (x.shape[0], x.shape[1], x.shape[2]);
            let (k, s) = (w.shape[1], operands[2].0.shape[0]);
            if b * c == 0 || (s == 0 && k > 1) {
                return Ok(Data::new(y));
            }
            let sizes = [l as i32, c as i32, k as i32, s.max(1) as i32];
            let flag = i32::from(silu).to_le_bytes();
            let args = [
                x.arg(),
                w.arg(),
                Arg::write(pool.metal_mut().expect("device storage")),
                slots.arg(),
                Arg::write(y.metal_mut().expect("device storage")),
                Arg::bytes(bytemuck::bytes_of(&sizes)),
                Arg::bytes(&flag),
            ];
            let name = format!("nuvec_causal_conv1d_slots_{}", operands[0].0.dtype.name());
            let pipeline = self.pipeline(&name)?;
            let grid = [c, b, 1];
            self.encode_grid(&pipeline, &args, grid)?;
            self.counted()?;
            Ok(Data::new(y))
        }

        /// [`crate::fast::FastOp::WeightedSum`]: one thread per output element.
        fn weighted_sum(&mut self, operands: &[Operand<'_>], out: &Output) -> Result<Vec<Data>> {
            let (x, w) = (
                self.packed(operands[0], true)?,
                self.packed(operands[1], true)?,
            );
            let n = x.shape.len();
            let (k, d) = (x.shape[n - 2], x.shape[n - 1]);
            let rows = out.size / d.max(1);
            let mut buffer = Buffer::try_alloc_gpu(out.size * out.dtype.size())?;
            if out.size > 0 {
                let sizes = [k as i32, d as i32].map(i32::to_le_bytes);
                let args = [
                    x.arg(),
                    w.arg(),
                    Arg::write(buffer.metal_mut().expect("device storage")),
                    Arg::bytes(&sizes[0]),
                    Arg::bytes(&sizes[1]),
                ];
                let name = format!("nuvec_weighted_sum_{}", out.dtype.name());
                let pipeline = self.pipeline(&name)?;
                let grid = [d, rows, 1];
                self.encode_grid(&pipeline, &args, grid)?;
                self.counted()?;
            }
            Ok(vec![Data::new(buffer)])
        }

        fn gated_delta(
            &mut self,
            operands: &[Operand<'_>],
            outputs: &[Output],
            steps: bool,
        ) -> Result<Vec<Data>> {
            let ins = operands
                .iter()
                .map(|&o| self.packed(o, true))
                .collect::<Result<Vec<_>>>()?;
            let mut y = Buffer::try_alloc_gpu(outputs[0].size * outputs[0].dtype.size())?;
            let mut s = Buffer::try_alloc_gpu(outputs[1].size * outputs[1].dtype.size())?;
            if operands[0].0.shape[1] == 0 {
                if !steps {
                    self.copy(operands[5], &mut s)?;
                }
                return Ok(vec![Data::new(y), Data::new(s)]);
            }
            let mode = if steps {
                DeltaMode::Steps
            } else {
                DeltaMode::Final
            };
            let metas: Vec<&Output> = operands.iter().map(|(m, _)| *m).collect();
            self.gated_delta_into(
                &ins[..5],
                Some(&ins[5]),
                &metas,
                None,
                mode,
                (&mut y, &mut s),
            )?;
            Ok(vec![Data::new(y), Data::new(s)])
        }

        /// [`crate::fast::FastOp::GatedDeltaSlots`] into a copy of the state pool.
        fn gated_delta_slots(
            &mut self,
            operands: &[Operand<'_>],
            outputs: &[Output],
        ) -> Result<Vec<Data>> {
            let mut pool = Buffer::try_alloc_gpu(outputs[1].size * outputs[1].dtype.size())?;
            self.copy(operands[5], &mut pool)?;
            let y = self.gated_delta_slots_into(operands, outputs, &mut pool)?;
            Ok(vec![y, Data::new(pool)])
        }

        /// [`crate::fast::FastOp::GatedDeltaSlots`] into its donated state pool (`base`):
        /// `operands` are all inputs but the pool (its metadata is `pool_meta`).
        pub(crate) fn gated_delta_slots_in_place(
            &mut self,
            operands: &[Operand<'_>],
            pool_meta: &Output,
            mut base: Data,
            outputs: &[Output],
        ) -> Result<Vec<Data>> {
            let buffer = Arc::get_mut(&mut base.buffer).expect("donated data has one handle");
            let mut all: Vec<Operand<'_>> = operands[..5].to_vec();
            // The pool's metadata for the kernel's types; its data is the output buffer.
            let empty = Data::new(Buffer::try_alloc(0)?);
            all.push((pool_meta, &empty));
            all.push(operands[5]);
            let y = self.gated_delta_slots_into(&all, outputs, buffer)?;
            Ok(vec![y, base])
        }

        /// The gated delta rule over the states at `slots` of `pool` (read and written in
        /// place); returns the outputs. `operands[5]` gives only the pool's metadata.
        fn gated_delta_slots_into(
            &mut self,
            operands: &[Operand<'_>],
            outputs: &[Output],
            pool: &mut Buffer,
        ) -> Result<Data> {
            let mut y = Buffer::try_alloc_gpu(outputs[0].size * outputs[0].dtype.size())?;
            if operands[0].0.shape[1] == 0 {
                return Ok(Data::new(y));
            }
            let ins = operands[..5]
                .iter()
                .map(|&o| self.packed(o, true))
                .collect::<Result<Vec<_>>>()?;
            let slots = self.packed(operands[6], true)?;
            let metas: Vec<&Output> = operands[..6].iter().map(|(m, _)| *m).collect();
            self.gated_delta_into(
                &ins,
                None,
                &metas,
                Some(&slots),
                DeltaMode::Slots,
                (&mut y, pool),
            )?;
            Ok(Data::new(y))
        }

        /// The gated delta kernel (mlx-lm's, generated per head size; transformed for every
        /// step's state or for states at slots of a pool) over `ins` (q, k, v, g, beta),
        /// with the state read from `state` (or, without, from `out.1` in place).
        #[allow(clippy::too_many_arguments)]
        fn gated_delta_into(
            &mut self,
            ins: &[Packed<'_>],
            state: Option<&Packed<'_>>,
            metas: &[&Output],
            slots: Option<&Packed<'_>>,
            mode: DeltaMode,
            (y, s): (&mut Buffer, &mut Buffer),
        ) -> Result<()> {
            let (q, v, g, st) = (metas[0], metas[2], metas[3], metas[5]);
            let (b, t, hk, dk) = (q.shape[0], q.shape[1], q.shape[2], q.shape[3]);
            let (hv, dv) = (v.shape[2], v.shape[3]);
            let vector = g.shape.len() == 4;
            let packed = dk == 128
                && dv % 8 == 0
                && !vector
                && g.dtype == DType::F32
                && st.dtype == DType::F32
                && gdn_packed_enabled();
            let types: Vec<&str> = metas.iter().map(|m| msl_type(m.dtype)).collect();
            let name = format!(
                "nuvec_gated_delta{}{}{}_{}_{}_{}_{}_dk{dk}_dv{dv}_hk{hk}_hv{hv}",
                if packed { "_packed" } else { "" },
                if vector { "_vecg" } else { "" },
                match mode {
                    DeltaMode::Final => "",
                    DeltaMode::Steps => "_steps",
                    DeltaMode::Slots => "_slots",
                },
                types[0],
                types[3],
                types[4],
                types[5],
            );
            let device = self
                .device()
                .ok_or(Error::UnsupportedDevice(Device::gpu(0)))?;
            let source = || {
                let (base, store, state_ptr) = match (packed, vector) {
                    (true, _) => (GATED_DELTA_PACKED.to_owned(), PACKED_STORE, PACKED_STATE),
                    (false, false) => (GATED_DELTA.to_owned(), GENERIC_STORE, GENERIC_STATE),
                    (false, true) => (vector_gates(GATED_DELTA), GENERIC_STORE, GENERIC_STATE),
                };
                let body = match mode {
                    DeltaMode::Final => base,
                    DeltaMode::Steps => every_step(&base, store, state_ptr),
                    DeltaMode::Slots => at_slots(&base).replace("state_in +", "state_out +"),
                };
                let state_param = match mode {
                    DeltaMode::Slots => String::new(),
                    _ => format!("const device {}* state_in [[buffer(5)]],", types[5]),
                };
                let slots_param = match mode {
                    DeltaMode::Slots => "const device int* slots [[buffer(9)]],\n",
                    _ => "",
                };
                format!(
                    "#include <metal_stdlib>\nusing namespace metal;\n\
                     [[kernel]] void {name}(\n\
                     const device {in_t}* q [[buffer(0)]], const device {in_t}* k [[buffer(1)]],\n\
                     const device {in_t}* v [[buffer(2)]], const device {g_t}* g [[buffer(3)]],\n\
                     const device {b_t}* beta [[buffer(4)]], {state_param}\n\
                     device {in_t}* y [[buffer(6)]], device {st_t}* state_out [[buffer(7)]],\n\
                     constant int& T [[buffer(8)]],\n{slots_param}\
                     uint3 thread_position_in_grid [[thread_position_in_grid]],\n\
                     uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],\n\
                     uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{\n\
                     typedef {in_t} InT;\ntypedef {st_t} StT;\n\
                     constexpr int Dk = {dk};\nconstexpr int Dv = {dv};\n\
                     constexpr int Hk = {hk};\nconstexpr int Hv = {hv};\n{body}\n}}\n",
                    in_t = types[0],
                    g_t = types[3],
                    b_t = types[4],
                    st_t = types[5],
                )
            };
            let pipeline = device
                .pipeline_from_source(&name, source)
                .map_err(backend)?;
            let steps = (t as i32).to_le_bytes();
            let mut args: Vec<Arg<'_>> = ins.iter().map(Packed::arg).collect();
            // The state input: its own buffer, or (slots) the pool written in place.
            args.push(match state {
                Some(state) => state.arg(),
                None => Arg::Unused,
            });
            args.extend([
                Arg::write(y.metal_mut().expect("device storage")),
                Arg::write(s.metal_mut().expect("device storage")),
                Arg::bytes(&steps),
            ]);
            if let Some(slots) = slots {
                args.push(slots.arg());
            }
            let (grid, group) = if packed {
                ([32, dv / 8, b * hv], [32, 2, 1])
            } else {
                ([32, dv, b * hv], [32, 4, 1])
            };
            self.encode_threads(&pipeline, &args, grid, group)?;
            self.counted()
        }

        /// The operand as it is if `ok` (and its strides are non-negative), else a
        /// row-contiguous copy.
        fn view_if<'a>(&mut self, operand: Operand<'a>, ok: bool) -> Result<Packed<'a>> {
            let (meta, data) = operand;
            if ok
                && data.offset >= 0
                && meta.strides.iter().all(|&s| s >= 0)
                && let Some(b) = data.buffer.metal()
            {
                return Ok(Packed {
                    buffer: GemmBuffer::View(b),
                    offset: data.offset as usize * meta.dtype.size(),
                    shape: meta.shape.to_vec(),
                    strides: meta.strides.to_vec(),
                });
            }
            self.packed(operand, true)
        }

        /// MLX's `ScaledDotProductAttention::eval_gpu` (without NAX): the vector kernels
        /// (one or two passes) or the tiled steel kernel, as the attention plan decided
        /// (`crate::fast::plan`; the encoder makes no routing decisions).
        /// `lse`: the tiled kernel also writes each query row's log-sum-exp there.
        fn attention(
            &mut self,
            operands: &[Operand<'_>],
            out: &Output,
            flags: AttentionFlags,
            buffer: &mut Buffer,
            lse: Option<&mut Buffer>,
        ) -> Result<()> {
            let AttentionFlags {
                scale,
                causal,
                has_mask,
                has_sinks,
                window,
                passes,
                blocks,
                gqa_kernel,
                tk1,
            } = flags;
            use nuvec_gpu::Constant;
            let wb = (window as i32).to_le_bytes();
            // The windowed kernels (`_w`).
            let w = if window > 0 { "_w" } else { "" };
            let (qm, km) = (operands[0].0, operands[1].0);
            let (b, hq, lq, d) = (qm.shape[0], qm.shape[1], qm.shape[2], qm.shape[3]);
            let (hkv, lk) = (km.shape[1], km.shape[2]);
            let dv = operands[2].0.shape[3];
            let gqa = hq / hkv;
            let dtn = qm.dtype.name();
            let class = self
                .device()
                .and_then(|dev| dev.info().class)
                .unwrap_or('g');
            let unit = |m: &Output| m.shape[3] == 1 || m.strides[3] == 1;
            let mask_op = has_mask.then(|| operands[3]);
            let sinks = match has_sinks {
                true => Some(self.packed(operands[operands.len() - 1], true)?),
                false => None,
            };
            let bool_mask = mask_op.is_some_and(|(m, _)| m.dtype == DType::Bool);
            let i32b = |v: usize| (v as i32).to_le_bytes();
            let u64b = |v: isize| (v as u64).to_le_bytes();
            let unused = [0u8; 4];
            if passes > 0 {
                let q = self.packed(operands[0], true)?;
                let kv_ok = |m: &Output| {
                    unit(m)
                        && (m.shape[0] == 1
                            || m.shape[1] == 1
                            || m.strides[0] == m.strides[1] * m.shape[1] as isize)
                };
                let k = self.view_if(operands[1], kv_ok(km))?;
                let v = self.view_if(operands[2], kv_ok(operands[2].0))?;
                let mask = match mask_op {
                    Some(m) => {
                        let ok = m.0.flags.row_contiguous
                            || b == 1
                            || hq == 1
                            || m.0.strides[0] == m.0.strides[1] * m.0.shape[1] as isize;
                        Some(self.view_if(m, ok)?)
                    }
                    None => None,
                };
                let head = |p: &Packed<'_>| {
                    if p.shape[1] == 1 {
                        p.strides[0]
                    } else {
                        p.strides[1]
                    }
                };
                let strides = [
                    u64b(head(&k)),
                    u64b(k.strides[2]),
                    u64b(head(&v)),
                    u64b(v.strides[2]),
                ];
                let mask_strides = mask.as_ref().map(|m| {
                    let pick = |i: usize| {
                        if m.shape[i] > 1 {
                            m.strides[i] as i32
                        } else {
                            0
                        }
                    };
                    let head = if m.shape[1] > 1 { pick(1) } else { pick(0) };
                    [
                        pick(3).to_le_bytes(),
                        pick(2).to_le_bytes(),
                        head.to_le_bytes(),
                    ]
                });
                let constants = |extra: Option<i32>| {
                    let mut c = vec![
                        (30, Constant::Bool(has_mask)),
                        (31, Constant::Bool(false)),
                        (32, Constant::Bool(causal && lq > 1)),
                        (33, Constant::Bool(bool_mask)),
                        (34, Constant::Bool(has_mask && !bool_mask)),
                        (35, Constant::Bool(has_sinks)),
                        (37, Constant::Bool(window > 0)),
                    ];
                    if let Some(n) = extra {
                        c.push((36, Constant::Int(n)));
                    }
                    c
                };
                let (sc, n, nh) = (scale.to_le_bytes(), i32b(lk), i32b(hq));
                // Pads unbound argument slots up to `at`.
                fn pad<'a>(args: &mut Vec<Arg<'a>>, at: usize, filler: &'a [u8]) {
                    while args.len() < at {
                        args.push(Arg::bytes(filler));
                    }
                }
                let push_mask = |args: &mut Vec<Arg<'_>>, at: usize| pad(args, at, &[0u8; 4]);
                if passes == 1 {
                    let name = format!("nuvec_sdpa_vector_{dtn}_{d}_{dv}{w}");
                    let device = self
                        .device()
                        .ok_or(Error::UnsupportedDevice(Device::gpu(0)))?;
                    let pipeline = device
                        .pipeline_with_constants(&name, &constants(None))
                        .map_err(backend)?;
                    let g = i32b(gqa);
                    let mut args = vec![
                        q.arg(),
                        k.arg(),
                        v.arg(),
                        Arg::write(buffer.metal_mut().expect("device storage")),
                        Arg::bytes(&g),
                        Arg::bytes(&n),
                        Arg::bytes(&strides[0]),
                        Arg::bytes(&strides[1]),
                        Arg::bytes(&strides[2]),
                        Arg::bytes(&strides[3]),
                        Arg::bytes(&sc),
                    ];
                    if let (Some(m), Some(ms)) = (&mask, &mask_strides) {
                        push_mask(&mut args, 11 + usize::from(!bool_mask));
                        args.push(m.arg());
                        push_mask(&mut args, 13);
                        args.extend(ms.iter().map(|s| Arg::bytes(s)));
                    }
                    if let Some(s) = &sinks {
                        push_mask(&mut args, 16);
                        args.extend([s.arg(), Arg::bytes(&nh)]);
                    }
                    if window > 0 {
                        push_mask(&mut args, 18);
                        args.push(Arg::bytes(&wb));
                    }
                    self.encode_groups(&pipeline, &args, [b * hq, lq, 1], [1024, 1, 1])?;
                    return self.counted();
                }
                let mut name = format!(
                    "nuvec_sdpa_vector_2pass_1_{}{dtn}_{d}_{dv}",
                    if gqa_kernel {
                        format!("gqa_{gqa}_")
                    } else {
                        String::new()
                    }
                );
                let device = self
                    .device()
                    .ok_or(Error::UnsupportedDevice(Device::gpu(0)))?;
                if tk1 {
                    name.push_str("_tk1");
                }
                name.push_str(w);
                let consts = constants(Some(blocks as i32));
                let mut pipeline = device
                    .pipeline_with_constants(&name, &consts)
                    .map_err(backend)?;
                if gqa_kernel && !pipeline.static_threadgroup_memory_fits() {
                    // The instrumented GQA reduction can exceed the device's shared memory.
                    // The regular first pass has the same arguments and partial-output layout.
                    let name = format!("nuvec_sdpa_vector_2pass_1_{dtn}_{d}_{dv}");
                    pipeline = device
                        .pipeline_with_constants(&name, &consts)
                        .map_err(backend)?;
                }
                let rows = b * hq * lq;
                let mut partial = Buffer::try_alloc_gpu(rows * blocks * dv * qm.dtype.size())?;
                let mut sums = Buffer::try_alloc_gpu(rows * blocks * 4)?;
                let mut maxs = Buffer::try_alloc_gpu(rows * blocks * 4)?;
                {
                    let mut args = vec![
                        q.arg(),
                        k.arg(),
                        v.arg(),
                        Arg::write(partial.metal_mut().expect("device storage")),
                        Arg::write(sums.metal_mut().expect("device storage")),
                        Arg::write(maxs.metal_mut().expect("device storage")),
                        Arg::bytes(&unused),
                        Arg::bytes(&n),
                        Arg::bytes(&strides[0]),
                        Arg::bytes(&strides[1]),
                        Arg::bytes(&strides[2]),
                        Arg::bytes(&strides[3]),
                        Arg::bytes(&sc),
                    ];
                    if let (Some(m), Some(ms)) = (&mask, &mask_strides) {
                        push_mask(&mut args, 13 + usize::from(!bool_mask));
                        args.push(m.arg());
                        push_mask(&mut args, 15);
                        args.extend(ms.iter().map(|s| Arg::bytes(s)));
                    }
                    if let Some(s) = &sinks {
                        push_mask(&mut args, 18);
                        args.push(s.arg());
                    }
                    if window > 0 {
                        push_mask(&mut args, 19);
                        args.push(Arg::bytes(&wb));
                    }
                    self.encode_groups(&pipeline, &args, [hkv, b, blocks], [32, gqa, lq])?;
                    self.counted()?;
                }
                let name = format!("nuvec_sdpa_vector_2pass_2_{dtn}_{dv}");
                let bl = i32b(blocks);
                let args = [
                    Arg::read(partial.metal().expect("device storage")),
                    Arg::read(sums.metal().expect("device storage")),
                    Arg::read(maxs.metal().expect("device storage")),
                    Arg::write(buffer.metal_mut().expect("device storage")),
                    Arg::bytes(&bl),
                ];
                return self.dispatch_groups(&name, &args, [b * hq, lq, 1], [1024, 1, 1]);
            }
            // Tiled attention: inputs need a unit stride along the head dimension.
            let q = self.view_if(operands[0], unit(qm))?;
            let k = self.view_if(operands[1], unit(km))?;
            let v = self.view_if(operands[2], unit(operands[2].0))?;
            let mask = match mask_op {
                Some(m) => Some(self.view_if(m, unit(m.0))?),
                None => None,
            };
            let (bq, wm) = (32usize, 4usize);
            let bk = if (d == 256 && qm.dtype != DType::F32 && class == 'd') || d < 128 {
                32
            } else {
                16
            };
            let wn = if d == 256 { 2 } else { 1 };
            let mask_name = match mask_op {
                Some((m, _)) if m.dtype == DType::Bool => "bool",
                _ => dtn,
            };
            let name = format!(
                "nuvec_steel_attention_{dtn}_bq{bq}_bk{bk}_bd{d}_bv{dv}_wm{wm}_wn{wn}_mask{mask_name}{w}"
            );
            let constants = [
                (210, lq % bq == 0),
                (211, lk % bk == 0),
                (310, has_mask),
                (311, causal),
                (312, has_sinks),
                (313, lse.is_some()),
                (314, window > 0),
            ];
            let pipeline = self.pipeline_with(&name, &constants)?;
            let (nq, nk) = (lq.div_ceil(bq), lk.div_ceil(bk));
            let s3 = |p: &Packed<'_>| {
                [
                    p.strides[0] as i64,
                    p.strides[1] as i64,
                    p.strides[2] as i64,
                ]
            };
            let params = AttnParams {
                b: b as i32,
                h: hq as i32,
                d: d as i32,
                ql: lq as i32,
                kl: lk as i32,
                gqa_factor: gqa as i32,
                scale,
                nq: nq as i32,
                nk: nk as i32,
                nq_aligned: (lq / bq) as i32,
                nk_aligned: (lk / bk) as i32,
                ql_rem: (lq % bq) as i32,
                kl_rem: (lk % bk) as i32,
                ql_off: lk as i32 - lq as i32,
                q_strides: s3(&q),
                k_strides: s3(&k),
                v_strides: s3(&v),
                // The output's layout: `[B, L, H, D]` in memory (MLX's full attention).
                o_strides: [
                    out.strides[0] as i64,
                    out.strides[1] as i64,
                    out.strides[2] as i64,
                ],
            };
            let params = bytes(&params);
            let mask_params = mask.as_ref().map(|m| bytes(&s3(m)));
            let mut args = vec![
                q.arg(),
                k.arg(),
                v.arg(),
                Arg::write(buffer.metal_mut().expect("device storage")),
                Arg::bytes(&params),
            ];
            if let (Some(m), Some(mp)) = (&mask, &mask_params) {
                args.extend([Arg::bytes(mp), m.arg()]);
            }
            if let Some(s) = &sinks {
                while args.len() < 7 {
                    args.push(Arg::bytes(&unused));
                }
                args.push(s.arg());
            }
            if let Some(l) = lse {
                while args.len() < 8 {
                    args.push(Arg::bytes(&unused));
                }
                args.push(Arg::write(l.metal_mut().expect("device storage")));
            }
            if window > 0 {
                while args.len() < 9 {
                    args.push(Arg::bytes(&unused));
                }
                args.push(Arg::bytes(&wb));
            }
            if pipeline.static_threadgroup_memory_fits() {
                self.encode_groups(&pipeline, &args, [nq, hq, b], [32, wm, wn])?;
            } else {
                // One SIMD-group streams each row, keeping the planned zero score workspace.
                let name = format!("nuvec_attention_row_{dtn}_mask{mask_name}");
                let pipeline = self.pipeline_with(&name, &constants)?;
                let width = i32b(dv);
                while args.len() < 10 {
                    args.push(Arg::bytes(&unused));
                }
                args.push(Arg::bytes(&width));
                self.encode_groups(&pipeline, &args, [lq, hq, b], [32, 1, 1])?;
            }
            self.counted()
        }

        /// [`crate::fast::imp::FastOp::AttentionVjp`]: MLX's `ScaledDotProductAttentionVJP`
        /// (`eval_gpu`, `sdpa_vjp_blocked`). The inputs are made contiguous, δ = rowsum(O ⊙
        /// dO) is one kernel, and one set of tiles serves every query × key tile: `S = Q·Kᵀ`
        /// and `dP = dO·Vᵀ` (GEMMs over `{B, Hk, G}` batches, the key head broadcast over its
        /// query group), `P` and `dS` (dS over S), then `dQ = dS·K`, `dK = dSᵀ·Q` and `dV =
        /// Pᵀ·dO`, each summed over the group into a float32 accumulator that also writes the
        /// output. Causal tiles wholly above the diagonal are skipped.
        fn attention_vjp(
            &mut self,
            operands: &[Operand<'_>],
            outputs: &[Output],
            scale: f32,
            causal: bool,
        ) -> Result<Vec<Data>> {
            let (q, k, v) = (operands[0].0, operands[1].0, operands[2].0);
            let dtype = q.dtype;
            // Score reconstruction uses float32 to preserve large logits. Float16
            // also needs float32 dS and dQ/dK products to preserve tiny cotangents.
            let grad_dtype = crate::fast::imp::attention_grad_dtype(dtype);
            let mut data = Vec::with_capacity(operands.len());
            for (index, &(meta, d)) in operands.iter().enumerate() {
                if index < 2 && grad_dtype != dtype {
                    let out =
                        Output::new(grad_dtype, meta.shape.clone(), None, Default::default())?;
                    data.extend(self.run(&Primitive::AsType(grad_dtype), &[(meta, d)], &[out])?);
                } else if meta.flags.row_contiguous && d.offset >= 0 && d.buffer.metal().is_some() {
                    data.push(d.clone());
                } else {
                    let mut copy = Buffer::try_alloc_gpu(meta.size * meta.dtype.size())?;
                    self.copy((meta, d), &mut copy)?;
                    data.push(Data::new(copy));
                }
            }
            // BF16 uses its original Q/K for derivative products and wide Q/K
            // for the score GEMM. Float16 already widened them above.
            let score_inputs = if dtype == DType::BF16 {
                let mut wide = |operand: Operand<'_>| -> Result<Data> {
                    let out = Output::new(
                        DType::F32,
                        operand.0.shape.clone(),
                        None,
                        Default::default(),
                    )?;
                    Ok(self
                        .run(&Primitive::AsType(DType::F32), &[operand], &[out])?
                        .remove(0))
                };
                Some((wide(operands[0])?, wide(operands[1])?))
            } else {
                None
            };
            let (b, h, ql, d) = (q.shape[0], q.shape[1], q.shape[2], q.shape[3]);
            let (hk, kl, dv) = (k.shape[1], k.shape[2], v.shape[3]);
            let (g, bh, bhk) = (h / hk, b * h, b * hk);
            let diag_off = kl as i32 - ql as i32;
            // Smaller causal tiles skip more work above the diagonal and bound
            // the widened half-precision workspace. Unrestricted attention uses every tile.
            let block = if causal && dtype != DType::F32 {
                256
            } else {
                crate::fast::imp::VJP_BLOCK
            };
            // BF16 needs a distinct probability tile because its scores are wider.
            // Halve the key workspace and keep a full tile of query rows.
            let k_block = if !causal && dtype == DType::BF16 {
                block / 2
            } else {
                block
            };
            let (bq, bk) = (ql.min(block), kl.min(k_block));
            let alloc = |n: usize, dt: DType| Buffer::try_alloc_gpu(n * dt.size());
            let mut grads = [
                alloc(outputs[0].size, dtype)?,
                alloc(outputs[1].size, dtype)?,
                alloc(outputs[2].size, dtype)?,
            ];
            let name = |kernel: &str| format!("nuvec_sdpa_vjp_{kernel}_{}", dtype.name());
            let at = |i: usize| {
                (
                    &data[i],
                    data[i].offset as usize * operands[i].0.dtype.size(),
                )
            };

            let mut odo = alloc(bh * ql, DType::F32)?;
            {
                let ((o, oo), (dout, doo)) = (at(3), at(5));
                let pipeline = self.pipeline(&name("odo"))?;
                let (qlb, dvb) = (bytes(&(ql as i32)), bytes(&(dv as i32)));
                let args = [
                    Arg::Read(o.buffer.metal().expect("checked"), oo),
                    Arg::Read(dout.buffer.metal().expect("checked"), doo),
                    Arg::write(odo.metal_mut().expect("device storage")),
                    Arg::bytes(&qlb),
                    Arg::bytes(&dvb),
                ];
                self.encode_threads(&pipeline, &args, [32, ql, bh], [32, 1, 1])?;
                self.counted()?;
            }

            let tile = |n, dt| -> Result<Arc<Buffer>> { Ok(Arc::new(alloc(n, dt)?)) };
            let mut s_buf = tile(bh * bq * bk, DType::F32)?;
            let mut dp_buf = tile(bh * bq * bk, dtype)?;
            let mut separate_p = (dtype == DType::BF16)
                .then(|| tile(bh * bq * bk, dtype))
                .transpose()?;
            let (mut dq_tile, mut dk_tile, mut dv_tile) = (
                tile(bh * bq * d, grad_dtype)?,
                tile(bh * bk * d, grad_dtype)?,
                tile(bh * bk * dv, dtype)?,
            );
            let mut accs = [
                alloc(b * h * ql * d, DType::F32)?,
                alloc(b * hk * kl * d, DType::F32)?,
                alloc(b * hk * kl * dv, DType::F32)?,
            ];
            fn unshared(a: &mut Arc<Buffer>) -> &mut Buffer {
                Arc::get_mut(a).expect("the backward's own tile")
            }

            // Views: `{B, Hk, G}` batches of row slices (element strides and offsets).
            let i = |n: usize| n as isize;
            let view = |dt, shape: [usize; 5], strides: [isize; 5]| {
                crate::kernels::strided(dt, &shape, &strides)
            };
            let slice = |x: &Data, off: usize| Data {
                buffer: x.buffer.clone(),
                offset: x.offset + i(off),
            };
            let own = |x: &Arc<Buffer>| Data {
                buffer: x.clone(),
                offset: 0,
            };
            let rows = |dt, len: usize, w: usize, t: usize| {
                view(
                    dt,
                    [b, hk, g, len, w],
                    [i(h * t * w), i(g * t * w), i(t * w), i(w), 1],
                )
            };
            let keys = |dt, len: usize, w: usize, transposed: bool| {
                let (shape, inner) = match transposed {
                    true => ([b, hk, g, w, len], [1, i(w)]),
                    false => ([b, hk, g, len, w], [i(w), 1]),
                };
                view(
                    dt,
                    shape,
                    [i(hk * kl * w), i(kl * w), 0, inner[0], inner[1]],
                )
            };
            let scores = |dt, r: usize, c: usize, transposed: bool| {
                let ss = i(r * c);
                let (shape, inner) = match transposed {
                    true => ([b, hk, g, c, r], [1, i(c)]),
                    false => ([b, hk, g, r, c], [i(c), 1]),
                };
                view(
                    dt,
                    shape,
                    [i(hk * g) * ss, i(g) * ss, ss, inner[0], inner[1]],
                )
            };

            #[repr(C)]
            #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
            struct TileParams {
                bq: i32,
                bk: i32,
                ql: i32,
                i0: i32,
                j0: i32,
                scale: f32,
                diag_off: i32,
                causal: i32,
            }
            let ds_pipeline = self.pipeline(&name("ds"))?;
            let reduce = [
                self.pipeline(&name("reduce_set"))?,
                self.pipeline(&name("reduce_add"))?,
            ];
            let grad_reduce = if grad_dtype != dtype {
                [
                    self.pipeline(&name("reduce_set_f32"))?,
                    self.pipeline(&name("reduce_add_f32"))?,
                ]
            } else {
                reduce.clone()
            };
            let (lse, lse_off) = at(4);
            let (qd, kd, vd, dod) = (&data[0], &data[1], &data[2], &data[5]);
            let (score_q, score_k) = score_inputs.as_ref().map_or((qd, kd), |(q, k)| (q, k));
            for j0 in (0..kl).step_by(bk) {
                let bk_len = bk.min(kl - j0);
                let mut kv_accum = false;
                for i0 in (0..ql).step_by(bq) {
                    let bq_len = bq.min(ql - i0);
                    if causal && j0 as i32 > (i0 + bq_len) as i32 - 1 + diag_off {
                        continue;
                    }
                    let (qs, ks) = (slice(qd, i0 * d), slice(kd, j0 * d));
                    let (os, vs) = (slice(dod, i0 * dv), slice(vd, j0 * dv));
                    // S = Q·Kᵀ, dP = dO·Vᵀ
                    let sm = scores(DType::F32, bq_len, bk_len, false);
                    let dpm = scores(dtype, bq_len, bk_len, false);
                    let qm = rows(DType::F32, bq_len, d, ql);
                    let ktm = keys(DType::F32, bk_len, d, true);
                    self.gemm(
                        (&qm, &slice(score_q, i0 * d)),
                        (&ktm, &slice(score_k, j0 * d)),
                        None,
                        &sm,
                        unshared(&mut s_buf),
                    )?;
                    let (om, vtm) = (rows(dtype, bq_len, dv, ql), keys(dtype, bk_len, dv, true));
                    self.gemm((&om, &os), (&vtm, &vs), None, &dpm, unshared(&mut dp_buf))?;
                    // P = exp(scale·S − lse), dS = P ⊙ (dP − δ) · scale
                    let params = bytes(&TileParams {
                        bq: bq_len as i32,
                        bk: bk_len as i32,
                        ql: ql as i32,
                        i0: i0 as i32,
                        j0: j0 as i32,
                        scale,
                        diag_off,
                        causal: i32::from(causal),
                    });
                    {
                        // Each lane reads its element and overwrites it through the same
                        // Metal argument. BF16 dS occupies dP and uses a separate P.
                        let scores = if separate_p.is_some() {
                            Arg::read(s_buf.metal().expect("device storage"))
                        } else {
                            Arg::write(unshared(&mut s_buf).metal_mut().expect("device storage"))
                        };
                        let args = [
                            scores,
                            Arg::write(unshared(&mut dp_buf).metal_mut().expect("device storage")),
                            Arg::Read(lse.buffer.metal().expect("checked"), lse_off),
                            Arg::read(odo.metal().expect("device storage")),
                            Arg::bytes(&params),
                            match &mut separate_p {
                                Some(p) => {
                                    Arg::write(unshared(p).metal_mut().expect("device storage"))
                                }
                                None => Arg::bytes(&[0u8; 4]), // unused shader argument
                            },
                        ];
                        self.encode_threads(&ds_pipeline, &args, [bk_len, bq_len, bh], [32, 8, 1])?;
                        self.counted()?;
                    }
                    // dQ = dS·K, dK = dSᵀ·Q, dV = Pᵀ·dO
                    let ds = own(if dtype == DType::BF16 {
                        &dp_buf
                    } else {
                        &s_buf
                    });
                    let p = own(separate_p.as_ref().unwrap_or(&dp_buf));
                    let qm = rows(grad_dtype, bq_len, d, ql);
                    let km = keys(grad_dtype, bk_len, d, false);
                    let dqm = scores(grad_dtype, bq_len, d, false);
                    let dsm = scores(grad_dtype, bq_len, bk_len, false);
                    self.gemm((&dsm, &ds), (&km, &ks), None, &dqm, unshared(&mut dq_tile))?;
                    let dstm = scores(grad_dtype, bq_len, bk_len, true);
                    let dkm = scores(grad_dtype, bk_len, d, false);
                    self.gemm((&dstm, &ds), (&qm, &qs), None, &dkm, unshared(&mut dk_tile))?;
                    let dvm = scores(dtype, bk_len, dv, false);
                    let ptm = scores(dtype, bq_len, bk_len, true);
                    self.gemm((&ptm, &p), (&om, &os), None, &dvm, unshared(&mut dv_tile))?;
                    drop((ds, p));
                    // dQ[i0] (+)= dQ_tile, dK[j0] (+)= Σ_G dK_tile, dV[j0] (+)= Σ_G dV_tile
                    let [dq, dk, dvg] = &mut grads;
                    let [dq_acc, dk_acc, dv_acc] = &mut accs;
                    let jobs = [
                        (&dq_tile, dq_acc, dq, bq_len, d, 1, ql, i0, bh, j0 != 0),
                        (&dk_tile, dk_acc, dk, bk_len, d, g, kl, j0, bhk, kv_accum),
                        (&dv_tile, dv_acc, dvg, bk_len, dv, g, kl, j0, bhk, kv_accum),
                    ];
                    for (
                        (src, acc, out, r, dim, group, acc_rows, row_off, nbh, accum),
                        pipelines,
                    ) in jobs.into_iter().zip([&grad_reduce, &grad_reduce, &reduce])
                    {
                        let consts = [r, dim, group, acc_rows, row_off].map(|x| bytes(&(x as i32)));
                        let mut args = vec![
                            Arg::read(src.metal().expect("device storage")),
                            Arg::write(acc.metal_mut().expect("device storage")),
                            Arg::write(out.metal_mut().expect("device storage")),
                        ];
                        args.extend(consts.iter().map(|c| Arg::bytes(c)));
                        let pipeline = &pipelines[usize::from(accum)];
                        self.encode_threads(pipeline, &args, [dim, r, nbh], [dim.min(32), 8, 1])?;
                        self.counted()?;
                    }
                    kv_accum = true;
                }
            }
            Ok(grads.into_iter().map(Data::new).collect())
        }

        /// MLX's `affine_quantize`: one simdgroup per group of values.
        fn quantize(
            &mut self,
            w: Operand<'_>,
            outputs: &[Output],
            group_size: usize,
            bits: usize,
        ) -> Result<Vec<Data>> {
            let w = self.packed(w, true)?;
            let n = w.shape.iter().product::<usize>();
            let alloc = |o: &Output| Buffer::try_alloc_gpu(o.size * o.dtype.size());
            let mut packed = Buffer::try_alloc_gpu(n * bits / 8)?;
            let (mut scales, mut biases) = (alloc(&outputs[1])?, alloc(&outputs[2])?);
            let name = format!(
                "nuvec_affine_quantize_{}_gs{group_size}_b{bits}",
                outputs[1].dtype.name()
            );
            let args = [
                w.arg(),
                Arg::write(packed.metal_mut().expect("device storage")),
                Arg::write(scales.metal_mut().expect("device storage")),
                Arg::write(biases.metal_mut().expect("device storage")),
            ];
            self.dispatch_linear(&name, &args, n / (group_size / 32))?;
            Ok(vec![
                Data::new(packed),
                Data::new(scales),
                Data::new(biases),
            ])
        }

        /// MLX's `fp_quantize` (mxfp4, mxfp8, nvfp4): one thread per value, a group in
        /// adjacent lanes of a SIMD group (MLX's `get_quantize_kernel_dims`).
        /// MLX's `fp_quantize_dequantize` (`qqmm`'s activations); an NVFP4 global scale
        /// (`operands[1]`) selects `_hgs`.
        fn quantize_dequantize(
            &mut self,
            operands: &[Operand<'_>],
            o: &Output,
            mode: crate::QuantMode,
        ) -> Result<Vec<Data>> {
            let hgs = if operands.len() > 1 { "_hgs" } else { "" };
            let name = format!("nuvec_{mode}_quantize_dequantize_{}{hgs}", o.dtype.name());
            let x = self.packed(operands[0], true)?;
            let g = operands.get(1).map(|&g| self.packed(g, true)).transpose()?;
            let mut out = Buffer::try_alloc_gpu(o.size * o.dtype.size())?;
            let args = [
                x.arg(),
                g.as_ref().map_or_else(|| x.arg(), Packed::arg),
                Arg::write(out.metal_mut().expect("device storage")),
            ];
            self.dispatch_linear(&name, &args, o.size)?;
            Ok(vec![Data::new(out)])
        }

        /// MLX's `fp_quantize`; an NVFP4 global scale (`operands[1]`) selects `_hgs`.
        fn fp_quantize(
            &mut self,
            operands: &[Operand<'_>],
            outputs: &[Output],
            mode: crate::QuantMode,
        ) -> Result<Vec<Data>> {
            let hgs = if operands.len() > 1 { "_hgs" } else { "" };
            let name = format!("nuvec_{mode}_quantize_{}{hgs}", operands[0].0.dtype.name());
            let w = self.packed(operands[0], true)?;
            let g = operands.get(1).map(|&g| self.packed(g, true)).transpose()?;
            let n = w.shape.iter().product::<usize>();
            let alloc = |o: &Output| Buffer::try_alloc_gpu(o.size * o.dtype.size());
            let (mut packed, mut scales) = (alloc(&outputs[0])?, alloc(&outputs[1])?);
            let args = [
                w.arg(),
                Arg::write(packed.metal_mut().expect("device storage")),
                Arg::write(scales.metal_mut().expect("device storage")),
                // Without a global scale the kernel does not read it.
                g.as_ref().map_or_else(|| w.arg(), Packed::arg),
            ];
            self.dispatch_linear(&name, &args, n)?;
            Ok(vec![Data::new(packed), Data::new(scales)])
        }

        /// The floating-point modes' products (MLX's `QuantizedMatmul::eval_gpu` for mxfp4,
        /// mxfp8 and nvfp4), except where the row-independence contract governs:
        ///
        /// - Transposed weights: up to `ROW_INDEPENDENT_ROWS` rows, one matrix-vector product
        ///   per row (`qmv_quad` for `K` of 64 or 128, else `qmv_fast` for aligned `K`, else
        ///   `qmv`), each row with MLX's one-row bits; up to MLX's vector limit, MLX's
        ///   `qmv_quad` or `qmv_wide`; from it on, split-K (one batch) or `qmm_t`.
        /// - Untransposed weights: up to `ROW_INDEPENDENT_ROWS` rows, `qvm` (`K` below 1024)
        ///   or `qvm_split_k`, each row with MLX's one-row bits (MLX: below 4 rows); `qmm_n`
        ///   above.
        fn fp_quantized_matmul(
            &mut self,
            operands: &[Operand<'_>],
            out: &Output,
            quant: crate::Quant,
            (transpose, vector_rows, built_exact): (bool, bool, bool),
            buffer: &mut Buffer,
        ) -> Result<()> {
            let (group_size, bits) = quant.checked("quantized_matmul")?;
            let x = self.packed(operands[0], false)?;
            let w = self.packed(operands[1], false)?;
            let s = self.packed(operands[2], false)?;
            let nd = x.shape.len();
            let k = x.shape[nd - 1];
            let n = out.shape[out.shape.len() - 1];
            let flat = w.shape.len() == 2 && x.row_contiguous();
            let m = if flat { out.size / n } else { x.shape[nd - 2] };
            let batch = out.size / m / n;
            let batched = batch > 1;
            // Routed by one item's rows (`[B, L, K]`'s L), as the affine path: prompts
            // prefilled together take the kernels each takes alone.
            let item = if flat && nd >= 3 { x.shape[nd - 2] } else { m };
            let info = self
                .device()
                .map(|d| d.info())
                .ok_or(Error::UnsupportedDevice(Device::gpu(0)))?;
            let (generation, class) = (info.generation.unwrap_or(0), info.class.unwrap_or('g'));
            let rows = crate::ROW_INDEPENDENT_ROWS;
            let mode = quant.mode;
            let dtype = out.dtype.name();
            let ints = |v: usize| (v as i32).to_le_bytes();
            let (kb, nb, mb) = (ints(k), ints(n), ints(m));
            // Batch layout, as MLX's `add_strides_and_shapes` (no biases).
            let batch_info = [
                ints(nd - 2).to_vec(),
                shape_bytes(&x.shape),
                strides_bytes(&x.strides),
                ints(w.shape.len() - 2).to_vec(),
                shape_bytes(&w.shape),
                strides_bytes(&w.strides),
                strides_bytes(&s.strides),
            ];
            let b = u8::from(batched);
            let output = buffer.metal_mut().expect("device storage");
            if let Some(&g) = operands.get(3) {
                // An NVFP4 global scale (transposed, one batch: the recording's condition):
                // MLX's `QQMatmul` routing, `qmm_t` for bf16 quantized weights from the
                // vector limit, else `dispatch_qmv` without `qmv_quad`: `qmv_wide` from
                // two rows, the scale applied to the float32 sums (MLX 0.33).
                let g = self.packed(g, true)?;
                let fast = k % (32 / bits * 2 * 32) == 0;
                let matrix = !vector_rows
                    && out.dtype == DType::BF16
                    && k.is_multiple_of(32)
                    && m >= qmv_batch_limit(k, n, generation, class);
                let mut args = vec![w.arg(), s.arg(), g.arg(), x.arg(), Arg::write(output)];
                args.extend([Arg::bytes(&kb), Arg::bytes(&nb)]);
                if matrix {
                    args.push(Arg::bytes(&mb));
                    let al = u8::from(n.is_multiple_of(32));
                    let name = format!("nuvec_{mode}_qmm_t_{dtype}_al{al}_batch0_hgs");
                    let grid = [n.div_ceil(32), m.div_ceil(32), 1];
                    return self.dispatch_groups(&name, &args, grid, [32, 2, 2]);
                }
                if m >= 2 {
                    let tiles = m.div_ceil(5);
                    let vecs = m.div_ceil(tiles);
                    args.push(Arg::bytes(&mb));
                    let name = format!("nuvec_{mode}_qmv_wide_{dtype}_nv{vecs}_batch0_hgs");
                    let grid = [m.div_ceil(vecs), n.div_ceil(4), 1];
                    return self.dispatch_groups(&name, &args, grid, [32, 2, 1]);
                }
                let name = match fast {
                    true => format!(
                        "nuvec_{mode}_qmv_fast_{dtype}_batch0_pr{}_r4_hgs",
                        u8::from(!n.is_multiple_of(8))
                    ),
                    false => format!("nuvec_{mode}_qmv_{dtype}_batch0_hgs"),
                };
                return self.dispatch_groups(&name, &args, [m, n.div_ceil(8), 1], [32, 2, 1]);
            }
            let quad = k == 128 || k == 64;
            // Row-exact (built or evaluated inside `with_row_exact`): matrix-vector products
            // up to `rows` rows; else MLX's routing, with `qmv_wide` from 2 rows.
            let exact = built_exact || crate::row_exact();
            if transpose && !exact && !vector_rows && flat && (6..=16).contains(&m) {
                // MLX `main`'s `qmv_mma` for the floating-point modes (`use_qmv_mma` without
                // the Neural Accelerators): from 6 rows, large aligned matrices; Ultra parts
                // from 4096 × 4096; 8 SIMD-groups over K from generation 15.
                let nax = crate::NAX_ROUTE.with(std::cell::Cell::get)
                    && self.device().is_some_and(|d| d.nax().is_active());
                let offset = |p: &Packed<'_>| match p.arg() {
                    Arg::Read(_, o) => o,
                    _ => 0,
                };
                let size = out.dtype.size();
                let large = match class {
                    'd' => n >= 4096 && k >= 4096,
                    _ => n >= 512 && k >= 512 && n * k >= 1 << 22,
                };
                if !nax
                    && large
                    && n.is_multiple_of(16)
                    && k.is_multiple_of(128)
                    && offset(&x).is_multiple_of(8 * size)
                    && offset(&w).is_multiple_of(16)
                    && offset(&s).is_multiple_of(2)
                {
                    let tm = if m > 8 { 2 } else { 1 };
                    let wk = if generation >= 15 { 8 } else { 4 };
                    let args = [
                        w.arg(),
                        s.arg(),
                        x.arg(),
                        Arg::write(output),
                        Arg::bytes(&kb),
                        Arg::bytes(&nb),
                        Arg::bytes(&mb),
                    ];
                    let name = format!("nuvec_{mode}_qmv_mma_{dtype}_wk{wk}_bn16_tm{tm}");
                    return self.dispatch_groups(&name, &args, [n / 16, 1, 1], [32, wk, 1]);
                }
            }
            if transpose {
                let limit = if vector_rows {
                    usize::MAX
                } else if exact {
                    qmv_batch_limit(k, n, generation, class).max(rows + 1)
                } else {
                    qmv_batch_limit(k, n, generation, class)
                };
                if item >= limit {
                    // As the affine path: MLX splits K only for one batch item.
                    if !batched && (exact || item == m) {
                        return self.fp_qmm_splitk(
                            [&w, &s, &x],
                            (m, n, k, item),
                            quant,
                            out,
                            output,
                        );
                    }
                    // The global-scale slot is not read: the scales again.
                    let mut args = vec![w.arg(), s.arg(), s.arg(), x.arg(), Arg::write(output)];
                    args.extend([Arg::bytes(&kb), Arg::bytes(&nb), Arg::bytes(&mb)]);
                    if batched {
                        args.extend(batch_info.iter().map(|v| Arg::bytes(v)));
                    }
                    let al = u8::from(n.is_multiple_of(32));
                    let name = format!("nuvec_{mode}_qmm_t_{dtype}_al{al}_batch{b}");
                    let grid = [n.div_ceil(32), m.div_ceil(32), batch];
                    return self.dispatch_groups(&name, &args, grid, [32, 2, 2]);
                }
                if quad {
                    let mut args = vec![w.arg(), s.arg(), x.arg(), Arg::write(output)];
                    args.extend([Arg::bytes(&kb), Arg::bytes(&nb)]);
                    if batched {
                        args.extend(batch_info.iter().map(|v| Arg::bytes(v)));
                    }
                    let name = format!("nuvec_{mode}_qmv_quad_{dtype}_d{k}_batch{b}");
                    return self.dispatch_groups(
                        &name,
                        &args,
                        [m, n.div_ceil(64), batch],
                        [32, 1, 1],
                    );
                }
                if item > rows || (!exact && m >= 2) {
                    // MLX's `qmv_wide`: up to five vectors per threadgroup, each weight group
                    // decoded once for them.
                    let tiles = m.div_ceil(5);
                    let vecs = m.div_ceil(tiles);
                    // The global-scale slot is not read: the scales again.
                    let mut args = vec![w.arg(), s.arg(), s.arg(), x.arg(), Arg::write(output)];
                    args.extend([Arg::bytes(&kb), Arg::bytes(&nb), Arg::bytes(&mb)]);
                    if batched {
                        args.extend(batch_info.iter().map(|v| Arg::bytes(v)));
                    }
                    let name = format!("nuvec_{mode}_qmv_wide_{dtype}_nv{vecs}_batch{b}");
                    let grid = [m.div_ceil(vecs), n.div_ceil(4), batch];
                    return self.dispatch_groups(&name, &args, grid, [32, 2, 1]);
                }
                let fast = k % (32 / bits * 2 * 32) == 0;
                if m >= 2 && !batched {
                    // nuvec's few-row kernel: the weights read once for 2 or 4 rows, each
                    // row with the one-row kernel's bits.
                    let per_group = if m >= 4 { 4 } else { 2 };
                    let pr = u8::from(fast && !n.is_multiple_of(8));
                    let args = [
                        w.arg(),
                        s.arg(),
                        x.arg(),
                        Arg::write(output),
                        Arg::bytes(&kb),
                        Arg::bytes(&nb),
                        Arg::bytes(&mb),
                    ];
                    let name = format!(
                        "nuvec_{mode}_qmv_rows_{dtype}_fast{}_pr{pr}_r{per_group}",
                        u8::from(fast)
                    );
                    let grid = [m.div_ceil(per_group), n.div_ceil(8), 1];
                    return self.dispatch_groups(&name, &args, grid, [32, 2, 1]);
                }
                // One matrix-vector product per row: MLX's one-row kernels.
                let narrow = fast
                    && n >= 4096
                    && generation == 17
                    && class == 's'
                    && mode == crate::QuantMode::Nvfp4;
                let per_simdgroup = if narrow { 2 } else { 4 };
                let bn = 2 * per_simdgroup;
                let mut args = vec![w.arg(), s.arg(), s.arg(), x.arg(), Arg::write(output)];
                args.extend([Arg::bytes(&kb), Arg::bytes(&nb)]);
                if batched {
                    args.extend(batch_info.iter().map(|v| Arg::bytes(v)));
                }
                let name = if fast {
                    let pr = u8::from(!n.is_multiple_of(bn));
                    format!("nuvec_{mode}_qmv_fast_{dtype}_batch{b}_pr{pr}_r{per_simdgroup}")
                } else {
                    format!("nuvec_{mode}_qmv_{dtype}_batch{b}")
                };
                let _ = group_size;
                return self.dispatch_groups(&name, &args, [m, n.div_ceil(bn), batch], [32, 2, 1]);
            }
            if m > rows {
                let mut args = vec![w.arg(), s.arg(), x.arg(), Arg::write(output)];
                args.extend([Arg::bytes(&kb), Arg::bytes(&nb), Arg::bytes(&mb)]);
                if batched {
                    args.extend(batch_info.iter().map(|v| Arg::bytes(v)));
                }
                let name = format!("nuvec_{mode}_qmm_n_{dtype}_batch{b}");
                let grid = [n.div_ceil(32), m.div_ceil(32), batch];
                return self.dispatch_groups(&name, &args, grid, [32, 2, 2]);
            }
            if k >= 1024 {
                // MLX's `qvm_split_k` (MLX: M < 4; here every row up to R, so each row has
                // the bits of its one-row product).
                let name = |split| format!("nuvec_{mode}_qvm_split_k_{dtype}_spk{split}");
                let sizes = (m, n, k, batch, group_size);
                return self.qvm_split_k([&w, &s, &x], None, sizes, name, out, output);
            }
            let mut args = vec![w.arg(), s.arg(), s.arg(), x.arg(), Arg::write(output)];
            args.extend([Arg::bytes(&kb), Arg::bytes(&nb)]);
            if batched {
                args.extend(batch_info.iter().map(|v| Arg::bytes(v)));
            }
            let name = format!("nuvec_{mode}_qvm_{dtype}_batch{b}");
            let bn = group_size.min(32) * 2;
            self.dispatch_groups(&name, &args, [m, n.div_ceil(bn), batch], [32, 2, 1])
        }

        /// MLX's `qvm_split_k` (affine with `biases`, or a floating-point mode): `K` in 8
        /// partitions (32 above 8192), each a `qvm` into `[..., split, M, N]` partials of the
        /// output dtype, then MLX's column sum over the partitions in that dtype. `name` is
        /// the kernel's for a split.
        fn qvm_split_k(
            &mut self,
            [w, s, x]: [&Packed<'_>; 3],
            biases: Option<&Packed<'_>>,
            (m, n, k, batch, group_size): (usize, usize, usize, usize, usize),
            name: impl Fn(usize) -> String,
            out: &Output,
            output: &mut nuvec_gpu::Buffer,
        ) -> Result<()> {
            let split = if k > 8192 { 32 } else { 8 };
            let part = k.div_ceil(split);
            let final_block = k - (split - 1) * part;
            // One item: x as `[M, K]` (MLX's reshape); otherwise its batch dimensions.
            let nd = x.shape.len();
            let (mut x_shape, mut x_strides) = if batch == 1 {
                (vec![m, k], vec![x.strides[nd - 2], x.strides[nd - 1]])
            } else {
                (x.shape.clone(), x.strides.clone())
            };
            // The split as one more batch dimension (MLX's reshapes, kept verbatim).
            let xn = x_shape.len();
            x_shape.insert(xn - 2, split);
            *x_shape.last_mut().expect("matrix") /= split;
            x_strides.insert(xn - 2, part as isize);
            x_strides[xn - 1] = part as isize;
            let wn = w.shape.len();
            let (mut w_shape, mut w_strides, mut s_strides) =
                (w.shape.clone(), w.strides.clone(), s.strides.clone());
            w_shape.insert(wn - 2, split);
            w_shape[wn - 1] /= split;
            w_strides.insert(wn - 2, (part * w.shape[wn - 1]) as isize);
            s_strides.insert(wn - 2, (part * s.shape[s.shape.len() - 1]) as isize);
            let b_strides = biases.map(|b| {
                let mut t = b.strides.clone();
                t.insert(wn - 2, (part * b.shape[b.shape.len() - 1]) as isize);
                strides_bytes(&t)
            });
            let mut temp = out.shape[..out.shape.len().saturating_sub(2)].to_vec();
            if batch == 1 {
                temp.clear();
            }
            temp.extend([split, m, n]);
            let dtype = out.dtype;
            let mut partial = Buffer::try_alloc_gpu(temp.iter().product::<usize>() * dtype.size())?;
            let ints = |v: usize| (v as i32).to_le_bytes();
            let (pb, nb, fb) = (ints(part), ints(n), ints(final_block));
            let mut batch_info = vec![
                ints(xn - 1).to_vec(),
                shape_bytes(&x_shape),
                strides_bytes(&x_strides),
                ints(wn - 1).to_vec(),
                shape_bytes(&w_shape),
                strides_bytes(&w_strides),
                strides_bytes(&s_strides),
            ];
            batch_info.extend(b_strides);
            {
                let mut args = vec![w.arg(), s.arg()];
                args.extend(biases.map(Packed::arg));
                args.extend([
                    x.arg(),
                    Arg::write(partial.metal_mut().expect("device storage")),
                    Arg::bytes(&pb),
                    Arg::bytes(&nb),
                ]);
                args.extend(batch_info.iter().map(|v| Arg::bytes(v)));
                args.push(Arg::bytes(&fb));
                let name = name(split);
                let bn = group_size.min(32) * 2;
                let grid = [m, n.div_ceil(bn), batch * split];
                self.dispatch_groups(&name, &args, grid, [32, 2, 1])?;
            }
            self.split_k_sum(dtype, &temp, &partial, output)
        }

        /// MLX's `qmm_splitk` for the floating-point modes: about 512 threadgroups over `K`
        /// partitions (from one item's rows, as the affine path), each partition in float32,
        /// summed and rounded once; `qmm_t` when `K` does not split.
        fn fp_qmm_splitk(
            &mut self,
            [w, s, x]: [&Packed<'_>; 3],
            (m, n, k, item): (usize, usize, usize, usize),
            quant: crate::Quant,
            out: &Output,
            output: &mut nuvec_gpu::Buffer,
        ) -> Result<()> {
            let (group_size, _) = quant.checked("quantized_matmul")?;
            let mode = quant.mode;
            let dtype = out.dtype.name();
            let (n_tiles, m_tiles) = (n.div_ceil(32), m.div_ceil(32));
            let k_align = group_size.max(32);
            let item_tiles = item.div_ceil(32).max(1);
            let mut split = (512 / (n_tiles * item_tiles)).max(1).min(k / k_align);
            while split > 1 && k % (split * k_align) != 0 {
                split -= 1;
            }
            let ints = |v: usize| (v as i32).to_le_bytes();
            let (kb, nb, mb) = (ints(k), ints(n), ints(m));
            let al = u8::from(n % 32 == 0);
            if split <= 1 {
                let args = [
                    w.arg(),
                    s.arg(),
                    s.arg(),
                    x.arg(),
                    Arg::write(output),
                    Arg::bytes(&kb),
                    Arg::bytes(&nb),
                    Arg::bytes(&mb),
                ];
                let name = format!("nuvec_{mode}_qmm_t_{dtype}_al{al}_batch0");
                return self.dispatch_groups(&name, &args, [n_tiles, m_tiles, 1], [32, 2, 2]);
            }
            let mut partial = Buffer::try_alloc_gpu(split * m * n * 4)?;
            let (size, stride) = (ints(k / split), ints(m * n));
            let args = [
                w.arg(),
                s.arg(),
                x.arg(),
                Arg::write(partial.metal_mut().expect("device storage")),
                Arg::bytes(&kb),
                Arg::bytes(&nb),
                Arg::bytes(&mb),
                Arg::bytes(&size),
                Arg::bytes(&stride),
            ];
            let name = format!("nuvec_{mode}_qmm_t_splitk_{dtype}_al{al}");
            self.dispatch_groups(&name, &args, [n_tiles, m_tiles, split], [32, 2, 2])?;
            let parts = ints(split);
            let args = [
                Arg::read(partial.metal().expect("device storage")),
                Arg::write(output),
                Arg::bytes(&parts),
                Arg::bytes(&stride),
                Arg::bytes(&nb),
            ];
            let name = format!("nuvec_gemm_splitk_accum_{dtype}");
            let pipeline = self.pipeline(&name)?;
            self.encode_threads(&pipeline, &args, [n, m, 1], [n.min(32), m.min(32), 1])?;
            self.counted()
        }

        /// MLX's `GatherQMM::eval_gpu` for the floating-point modes: rows sorted by weight
        /// batch with their `offsets` run the grouped `gather_qmm_rhs`; otherwise, with
        /// transposed weights, `gather_qmv(_fast)` per row below MLX's vector limit and
        /// `gather_qmm_t` from it on; with untransposed weights `gather_qvm` per row up to
        /// `ROW_INDEPENDENT_ROWS` rows (MLX tiles from 4) and `gather_qmm_n` above. An nvfp4
        /// global scale (one per weight batch) takes the `_hgs` kernels.
        /// MLX's `gather_mm_offsets` (one thread per group and row of the last axis).
        fn sorted_offsets(
            &mut self,
            indices: Operand<'_>,
            groups: usize,
            buffer: &mut Buffer,
        ) -> Result<()> {
            let indices = self.packed(indices, true)?;
            let m = *indices.shape.last().expect("checked: at least one axis");
            let rows = indices.shape.iter().product::<usize>() / m.max(1);
            if groups == 0 || rows == 0 {
                return Ok(());
            }
            let (mb, gb) = ((m as i32).to_le_bytes(), (groups as i32).to_le_bytes());
            let output = buffer.metal_mut().expect("device storage");
            let args = [
                indices.arg(),
                Arg::write(output),
                Arg::bytes(&mb),
                Arg::bytes(&gb),
            ];
            let pipeline = self.pipeline("nuvec_sorted_offsets")?;
            let group = pipeline.max_threads_per_threadgroup().min(groups);
            self.encode_threads(&pipeline, &args, [groups, rows, 1], [group, 1, 1])?;
            self.counted()
        }

        fn fp_gather_qmm(
            &mut self,
            operands: &[Operand<'_>],
            out: &Output,
            (quant, transpose, global_scale): (crate::Quant, bool, bool),
            buffer: &mut Buffer,
        ) -> Result<()> {
            let (group_size, bits) = quant.checked("gather_qmm")?;
            let mode = quant.mode;
            let dtype = out.dtype.name();
            let hgs = if global_scale { "_hgs" } else { "" };
            // The sorted kernel indexes rows and experts densely (as `gather_qmm`).
            let sorted = operands.len() > 5 + usize::from(global_scale);
            let x = self.packed(operands[0], sorted)?;
            let w = self.packed(operands[1], sorted)?;
            let s = self.packed(operands[2], sorted)?;
            let gs = match global_scale {
                true => Some(self.packed(operands[3], true)?),
                false => None,
            };
            let at = 3 + usize::from(global_scale);
            let (lhs, rhs) = (operands[at], operands[at + 1]);
            let nd = x.shape.len();
            let (m, k) = (x.shape[nd - 2], x.shape[nd - 1]);
            let n = out.shape[out.shape.len() - 1];
            let batch = out.size / m / n;
            let ints = |v: usize| (v as i32).to_le_bytes();
            let output = buffer.metal_mut().expect("device storage");
            // The global-scale slot is read only by the `_hgs` kernels: the scales again
            // otherwise.
            if let Some(&offsets) = operands.get(at + 2) {
                // `x` is `[rows, 1, K]`, sorted by weight batch.
                let offsets = self.packed(offsets, true)?;
                let groups = offsets.shape.iter().product::<usize>();
                let (rows, nb, kb, gb) = (ints(batch), ints(n), ints(k), ints(groups));
                let args = [
                    x.arg(),
                    w.arg(),
                    s.arg(),
                    gs.as_ref().map_or(s.arg(), Packed::arg),
                    offsets.arg(),
                    Arg::write(output),
                    Arg::bytes(&rows),
                    Arg::bytes(&nb),
                    Arg::bytes(&kb),
                    Arg::bytes(&gb),
                ];
                let t = if transpose { "nt" } else { "nn" };
                let name = format!("nuvec_{mode}_gather_qmm_rhs_{dtype}_{t}{hgs}");
                let constants = [(201, n.is_multiple_of(32)), (202, k.is_multiple_of(32))];
                if transpose && prompt_tiles(quant, out.dtype) {
                    return self.expert_tiles(&name, &constants, &args, (batch, n, groups));
                }
                let pipeline = self.pipeline_with(&name, &constants)?;
                // Every expert adds at most one partial row tile.
                let tiles = batch.div_ceil(16) + groups;
                self.encode_groups(&pipeline, &args, [n.div_ceil(32), tiles, 1], [32, 2, 1])?;
                return self.counted();
            }
            let lhs = self.view_if(lhs, true)?;
            let rhs = self.view_if(rhs, true)?;
            let info = self
                .device()
                .map(|d| d.info())
                .ok_or(Error::UnsupportedDevice(Device::gpu(0)))?;
            let (generation, class) = (info.generation.unwrap_or(0), info.class.unwrap_or('g'));
            let batch_shape = &out.shape[..out.shape.len() - 2];
            // MLX's `add_strides_and_shapes` (no biases) and `add_gather_strides_and_shapes`.
            let layout = [
                ints(nd - 2).to_vec(),
                shape_bytes(&x.shape),
                strides_bytes(&x.strides),
                ints(w.shape.len() - 2).to_vec(),
                shape_bytes(&w.shape),
                strides_bytes(&w.strides),
                strides_bytes(&s.strides),
                ints(batch_shape.len()).to_vec(),
                shape_bytes(batch_shape),
                strides_bytes(&lhs.strides),
                strides_bytes(&rhs.strides),
            ];
            let mut args = vec![
                w.arg(),
                s.arg(),
                gs.as_ref().map_or(s.arg(), Packed::arg),
                x.arg(),
                lhs.arg(),
                rhs.arg(),
                Arg::write(output),
            ];
            let (kb, nb, mb) = (ints(k), ints(n), ints(m));
            let tiled = match transpose {
                true => m >= qmv_batch_limit(k, n, generation, class),
                false => m > crate::ROW_INDEPENDENT_ROWS,
            };
            if tiled {
                args.extend([Arg::bytes(&kb), Arg::bytes(&nb), Arg::bytes(&mb)]);
                args.extend(layout.iter().map(|v| Arg::bytes(v)));
                let name = match transpose {
                    true => {
                        let al = u8::from(n.is_multiple_of(32));
                        format!("nuvec_{mode}_gather_qmm_t_{dtype}_al{al}{hgs}")
                    }
                    false => format!("nuvec_{mode}_gather_qmm_n_{dtype}{hgs}"),
                };
                let grid = [n.div_ceil(32), m.div_ceil(32), batch];
                return self.dispatch_groups(&name, &args, grid, [32, 2, 2]);
            }
            args.extend([Arg::bytes(&kb), Arg::bytes(&nb)]);
            args.extend(layout.iter().map(|v| Arg::bytes(v)));
            if !transpose {
                let name = format!("nuvec_{mode}_gather_qvm_{dtype}{hgs}");
                let bn = group_size.min(32) * 2;
                return self.dispatch_groups(&name, &args, [m, n.div_ceil(bn), batch], [32, 2, 1]);
            }
            let fast = k % (32 / bits * 2 * 32) == 0 && n.is_multiple_of(8);
            let name = match fast {
                true => format!("nuvec_{mode}_gather_qmv_fast_{dtype}{hgs}"),
                false => format!("nuvec_{mode}_gather_qmv_{dtype}{hgs}"),
            };
            self.dispatch_groups(&name, &args, [m, n.div_ceil(8), batch], [32, 2, 1])
        }

        /// MLX's `fp_dequantize`: one thread per packed byte (two E2M1 values or one E4M3).
        fn fp_dequantize(
            &mut self,
            operands: &[Operand<'_>],
            out: &Output,
            mode: crate::QuantMode,
            bits: usize,
            buffer: &mut Buffer,
        ) -> Result<()> {
            let (w, s) = (
                self.packed(operands[0], true)?,
                self.packed(operands[1], true)?,
            );
            // An NVFP4 global scale is the third operand (MLX's convention: no biases).
            let g = operands.get(2).map(|&g| self.packed(g, true)).transpose()?;
            let hgs = if g.is_some() { "_hgs" } else { "" };
            let name = format!("nuvec_{mode}_dequantize_{}{hgs}", out.dtype.name());
            let args = [
                w.arg(),
                s.arg(),
                g.as_ref().map_or_else(|| s.arg(), Packed::arg),
                Arg::write(buffer.metal_mut().expect("device storage")),
            ];
            self.dispatch_linear(&name, &args, out.size / (8 / bits))
        }

        /// MLX's `affine_dequantize`: one thread per packing unit.
        fn dequantize(
            &mut self,
            operands: &[Operand<'_>],
            out: &Output,
            group_size: usize,
            bits: usize,
            buffer: &mut Buffer,
        ) -> Result<()> {
            let [w, s, b] = [0, 1, 2].map(|i| operands[i]);
            let (w, s, b) = (
                self.packed(w, true)?,
                self.packed(s, true)?,
                self.packed(b, true)?,
            );
            let name = format!(
                "nuvec_affine_dequantize_{}_gs{group_size}_b{bits}",
                out.dtype.name()
            );
            let args = [
                w.arg(),
                s.arg(),
                b.arg(),
                Arg::write(buffer.metal_mut().expect("device storage")),
            ];
            self.dispatch_linear(&name, &args, out.size / pack_factor(bits, 8))
        }

        /// MLX's `QuantizedMatmul::eval_gpu`: tiled products (`qmm_t`, split-K, `qmm_n`) from
        /// the GPU's vector limit on, matrix-vector products (`qmv_fast`, `qmv`, `qvm`) below.
        fn quantized_matmul(
            &mut self,
            operands: &[Operand<'_>],
            out: &Output,
            (group_size, bits, transpose, built_exact): (usize, usize, bool, bool),
            buffer: &mut Buffer,
        ) -> Result<()> {
            let x = self.packed(operands[0], false)?;
            let w = self.packed(operands[1], false)?;
            let s = self.packed(operands[2], false)?;
            let b = self.packed(operands[3], false)?;
            let nd = x.shape.len();
            let k = x.shape[nd - 1];
            let n = out.shape[out.shape.len() - 1];
            let flat = w.shape.len() == 2 && x.row_contiguous();
            let m = if flat { out.size / n } else { x.shape[nd - 2] };
            let batch = out.size / m / n;
            let info = self
                .device()
                .map(|d| d.info())
                .ok_or(Error::UnsupportedDevice(Device::gpu(0)))?;
            let (generation, class) = (info.generation.unwrap_or(0), info.class.unwrap_or('g'));
            // Row-exact (built or evaluated inside `with_row_exact`): matrix-vector products
            // up to `ROW_INDEPENDENT_ROWS` rows; else MLX's limits (4 untransposed), and
            // `qmv_wide` from 2 rows on GPUs from generation 15.
            let exact = built_exact || crate::row_exact();
            let rows = crate::ROW_INDEPENDENT_ROWS + 1;
            let limit = match (transpose, exact) {
                (true, true) => qmv_batch_limit(k, n, generation, class).max(rows),
                (true, false) => qmv_batch_limit(k, n, generation, class),
                (false, true) => rows,
                (false, false) => 4,
            };
            let dtype = out.dtype.name();
            let base = format!("{dtype}_gs{group_size}_b{bits}");
            let batched = batch > 1;
            // Routed by one item's rows (`[B, L, K]`'s L), not all of them: prompts prefilled
            // together then take the kernel each takes alone, so each keeps its bits (with
            // all rows, two prompts below the matrix-vector limit could cross it together).
            let item = if flat && nd >= 3 { x.shape[nd - 2] } else { m };
            // MLX splits K only for one batch item (`B == 1`); row-exact, every item's rows
            // are partitioned as alone (`item`), so prompts prefilled together keep their
            // solo bits.
            let split = !batched && (exact || item == m);
            if transpose && !exact && flat && m <= 16 {
                // MLX's `qmv_mma` (`use_qmv_mma`, without the Neural Accelerators; with
                // ml-explore/mlx#4890): 4 and 8 bits, from 3 rows (4 from generation 15 and
                // on M1/M2 Ultra), large aligned matrices, not on M3 Ultra and newer.
                let nax = crate::NAX_ROUTE.with(std::cell::Cell::get)
                    && self.device().is_some_and(|d| d.nax().is_active());
                let offset = |p: &Packed<'_>| match p.arg() {
                    Arg::Read(_, o) => o,
                    _ => 0,
                };
                let size = out.dtype.size();
                let ultra = class == 'd';
                if !nax
                    && !(ultra && generation >= 15)
                    && m >= if ultra || generation >= 15 { 4 } else { 3 }
                    && k.is_multiple_of(128)
                    && offset(&x).is_multiple_of(8 * size)
                    && offset(&w).is_multiple_of(16)
                    && offset(&s).is_multiple_of(2)
                    && matches!(bits, 4 | 8)
                    && n >= 512
                    && k >= 512
                    && n * k >= 1 << 21
                    && n.is_multiple_of(16)
                {
                    let tm = if m > 8 { 2 } else { 1 };
                    let bn = if generation < 15 && tm == 1 && n.is_multiple_of(32) {
                        32
                    } else {
                        16
                    };
                    let ints = |v: usize| (v as i32).to_le_bytes();
                    let (kb, nb, mb) = (ints(k), ints(n), ints(m));
                    let output = buffer.metal_mut().expect("device storage");
                    let args = [
                        w.arg(),
                        s.arg(),
                        b.arg(),
                        x.arg(),
                        Arg::write(output),
                        Arg::bytes(&kb),
                        Arg::bytes(&nb),
                        Arg::bytes(&mb),
                    ];
                    let name = format!("nuvec_affine_qmv_mma_{base}_wk4_bn{bn}_tm{tm}");
                    return self.dispatch_groups(&name, &args, [n / bn, 1, 1], [32, 4, 1]);
                }
            }
            if item >= limit && transpose && split {
                // The K partitions are chosen from one item's rows (`x`'s second-to-last
                // dimension), not from all of them: each item of `[B, L, K]` then gets the
                // bits of its product alone (`B = 1`, as MLX chooses).
                return self.qmm_splitk(
                    [&w, &s, &b, &x],
                    (m, n, k, item),
                    &base,
                    out,
                    buffer,
                    group_size,
                );
            }
            let ints = |v: usize| (v as i32).to_le_bytes();
            let output = buffer.metal_mut().expect("device storage");
            // Batch layout (buffers after the sizes), as MLX's `add_strides_and_shapes`.
            let batch_info = [
                ints(nd - 2).to_vec(),
                shape_bytes(&x.shape),
                strides_bytes(&x.strides),
                ints(w.shape.len() - 2).to_vec(),
                shape_bytes(&w.shape),
                strides_bytes(&w.strides),
                strides_bytes(&s.strides),
                strides_bytes(&b.strides),
            ];
            if !transpose && item < limit && k >= 1024 {
                // MLX's `qvm_split_k` (MLX: M < 4; here every row up to R, so each row has
                // the bits of its one-row product).
                let name = |split| format!("nuvec_affine_qvm_split_k_{base}_spk{split}");
                let sizes = (m, n, k, batch, group_size);
                return self.qvm_split_k([&w, &s, &x], Some(&b), sizes, name, out, output);
            }
            let mut args = vec![w.arg(), s.arg(), b.arg(), x.arg(), Arg::write(output)];
            let (kb, nb, mb) = (ints(k), ints(n), ints(m));
            if item >= limit {
                args.extend([Arg::bytes(&kb), Arg::bytes(&nb), Arg::bytes(&mb)]);
                if batched {
                    args.extend(batch_info.iter().map(|v| Arg::bytes(v)));
                }
                let name = if transpose {
                    format!(
                        "nuvec_affine_qmm_t_{base}_al{}_batch{}",
                        u8::from(n.is_multiple_of(32)),
                        u8::from(batched)
                    )
                } else {
                    format!("nuvec_affine_qmm_n_{base}_batch{}", u8::from(batched))
                };
                return self.dispatch_groups(
                    &name,
                    &args,
                    [n.div_ceil(32), m.div_ceil(32), batch],
                    [32, 2, 2],
                );
            }
            args.extend([Arg::bytes(&kb), Arg::bytes(&nb)]);
            if transpose && (k == 128 || (k == 64 && bits >= 2)) && bits.is_power_of_two() {
                // MLX's `qmv_quad` for a small inner dimension (`dispatch_qmv`): one row per
                // threadgroup row, so rows stay independent.
                if batched {
                    args.extend(batch_info.iter().map(|v| Arg::bytes(v)));
                }
                let name = format!(
                    "nuvec_affine_qmv_quad_{base}_d{k}_batch{}",
                    u8::from(batched)
                );
                return self.dispatch_groups(&name, &args, [m, n.div_ceil(64), batch], [32, 1, 1]);
            }
            if transpose && !exact && m >= 2 && generation >= 15 {
                // MLX's `qmv_wide`: up to five vectors per threadgroup, each weight group
                // decoded once for them.
                let tiles = m.div_ceil(5);
                let vecs = m.div_ceil(tiles);
                args.push(Arg::bytes(&mb));
                if batched {
                    args.extend(batch_info.iter().map(|v| Arg::bytes(v)));
                }
                let name = format!(
                    "nuvec_affine_qmv_wide_{base}_nv{vecs}_batch{}",
                    u8::from(batched)
                );
                let grid = [m.div_ceil(vecs), n.div_ceil(8), batch];
                return self.dispatch_groups(&name, &args, grid, [32, 2, 1]);
            }
            let fast = k % (pack_factor(bits, 32) * if bits == 2 { 1 } else { 2 } * 32) == 0;
            if transpose && fast && !batched && m >= 2 {
                // nuvec's few-row kernel: weights loaded once for two to four rows, each
                // with `qmv_fast`'s arithmetic (lanes: two cost about one).
                drop(args);
                let size = out.dtype.size();
                let Arg::Read(xb, xo) = x.arg() else {
                    unreachable!("an operand is read")
                };
                let mut first = 0;
                for (rows, r, sps) in row_groups(m, bits) {
                    let partial = u8::from(!n.is_multiple_of(2 * sps));
                    let suffix = if sps == 4 {
                        String::new()
                    } else {
                        format!("_s{sps}")
                    };
                    let rb = ints(rows);
                    let output = buffer.metal_mut().expect("device storage");
                    let args = [
                        w.arg(),
                        s.arg(),
                        b.arg(),
                        Arg::Read(xb, xo + first * k * size),
                        Arg::Write(output, first * n * size),
                        Arg::bytes(&kb),
                        Arg::bytes(&nb),
                        Arg::bytes(&rb),
                    ];
                    let name = format!("nuvec_affine_qmv_rows_{base}_pr{partial}_r{r}{suffix}");
                    let grid = [rows.div_ceil(r), n.div_ceil(2 * sps), 1];
                    let pipeline = self.pipeline(&name)?;
                    match first {
                        0 => self.encode_groups(&pipeline, &args, grid, [32, 2, 1])?,
                        _ => self.encode_groups_beside(&pipeline, &args, grid, [32, 2, 1])?,
                    }
                    first += rows;
                }
                return self.counted();
            }
            if batched {
                args.extend(batch_info.iter().map(|v| Arg::bytes(v)));
            }
            let (name, per_group) = if transpose {
                let name = if fast {
                    format!(
                        "nuvec_affine_qmv_fast_{base}_batch{}_pr{}",
                        u8::from(batched),
                        u8::from(!n.is_multiple_of(8))
                    )
                } else {
                    format!("nuvec_affine_qmv_{base}_batch{}", u8::from(batched))
                };
                (name, 8)
            } else {
                (
                    format!("nuvec_affine_qvm_{base}_batch{}", u8::from(batched)),
                    group_size.min(32) * 2,
                )
            };
            self.dispatch_groups(&name, &args, [m, n.div_ceil(per_group), batch], [32, 2, 1])
        }

        /// MLX's gather kernels (`GatherQMM::eval_gpu`, transposed weights): rows sorted by
        /// weight batch with their `offsets` run the grouped `gather_qmm_rhs` (each batch's
        /// weights read once per column tile); otherwise `gather_qmv(_fast)` below the
        /// matrix-vector limit and `gather_qmm_t` above it, one output batch per grid layer.
        fn gather_qmm(
            &mut self,
            operands: &[Operand<'_>],
            out: &Output,
            (group_size, bits): (usize, u8),
            transpose: bool,
            buffer: &mut Buffer,
        ) -> Result<()> {
            // The sorted kernels index rows and experts densely: dense operands for them
            // (copied only when not already row-contiguous).
            let sorted = operands.len() > 6;
            let x = self.packed(operands[0], sorted)?;
            let w = self.packed(operands[1], sorted)?;
            let s = self.packed(operands[2], sorted)?;
            let b = self.packed(operands[3], sorted)?;
            let lhs = self.view_if(operands[4], true)?;
            let rhs = self.view_if(operands[5], true)?;
            let nd = x.shape.len();
            let (m, k) = (x.shape[nd - 2], x.shape[nd - 1]);
            let n = out.shape[out.shape.len() - 1];
            let batch = out.size / m / n;
            let base = format!("{}_gs{group_size}_b{bits}", out.dtype.name());
            let ints = |v: usize| (v as i32).to_le_bytes();
            if let Some(&offsets) = operands.get(6) {
                // `x` is `[rows, 1, K]`, sorted by weight batch.
                let offsets = self.packed(offsets, true)?;
                let groups = operands[6].0.size;
                let (rows, nb, kb, gb) = (ints(batch), ints(n), ints(k), ints(groups));
                let args = [
                    x.arg(),
                    w.arg(),
                    s.arg(),
                    b.arg(),
                    offsets.arg(),
                    Arg::write(buffer.metal_mut().expect("device storage")),
                    Arg::bytes(&rows),
                    Arg::bytes(&nb),
                    Arg::bytes(&kb),
                    Arg::bytes(&gb),
                ];
                // On the matrix units (NAX) when active: 64 × 64 tiles within each
                // expert's rows, for the bit widths whose 32 values fill whole words. With
                // fewer than 4 rows per expert most of a tile would be empty.
                if transpose
                    && batch >= 64.max(4 * groups)
                    && n >= 64
                    && k.is_multiple_of(64)
                    && matches!(bits, 2 | 4 | 8)
                    && self.nax_gemm(out.dtype)
                {
                    // A NAX failure turns NAX off: the SIMD kernel below then.
                    let name = format!("nuvec_nax_gather_qmm_rhs_{base}");
                    if let Ok(pipeline) = self.pipeline_with(&name, &[]) {
                        // At most `batch` experts have rows (most of a large model's none).
                        let tiles = batch.div_ceil(64) + groups.min(batch);
                        let grid = [n.div_ceil(64), tiles, 1];
                        self.encode_groups(&pipeline, &args, grid, [128, 1, 1])?;
                        return self.counted();
                    }
                }
                let orientation = if transpose { "nt" } else { "nn" };
                let name = format!("nuvec_affine_gather_qmm_rhs_{base}_{orientation}");
                let constants = [(201, n.is_multiple_of(32)), (202, k.is_multiple_of(32))];
                if transpose
                    && prompt_tiles(
                        crate::Quant::affine(group_size as i32, i32::from(bits)),
                        out.dtype,
                    )
                {
                    return self.expert_tiles(&name, &constants, &args, (batch, n, groups));
                }
                let pipeline = self.pipeline_with(&name, &constants)?;
                // Every expert adds at most one partial row tile.
                let tiles = batch.div_ceil(16) + groups;
                self.encode_groups(&pipeline, &args, [n.div_ceil(32), tiles, 1], [32, 2, 1])?;
                return self.counted();
            }
            let info = self
                .device()
                .map(|d| d.info())
                .ok_or(Error::UnsupportedDevice(Device::gpu(0)))?;
            let (generation, class) = (info.generation.unwrap_or(0), info.class.unwrap_or('g'));
            let limit = qmv_batch_limit(k, n, generation, class);
            let batch_shape = &out.shape[..out.shape.len() - 2];
            let layout = [
                ints(nd - 2).to_vec(),
                shape_bytes(&x.shape),
                strides_bytes(&x.strides),
                ints(w.shape.len() - 2).to_vec(),
                shape_bytes(&w.shape),
                strides_bytes(&w.strides),
                strides_bytes(&s.strides),
                strides_bytes(&b.strides),
                ints(batch_shape.len()).to_vec(),
                shape_bytes(batch_shape),
                strides_bytes(&lhs.strides),
                strides_bytes(&rhs.strides),
            ];
            let mut args = vec![
                w.arg(),
                s.arg(),
                b.arg(),
                x.arg(),
                lhs.arg(),
                rhs.arg(),
                Arg::write(buffer.metal_mut().expect("device storage")),
            ];
            let (kb, nb, mb) = (ints(k), ints(n), ints(m));
            if m >= limit {
                args.extend([Arg::bytes(&kb), Arg::bytes(&nb), Arg::bytes(&mb)]);
                args.extend(layout.iter().map(|v| Arg::bytes(v)));
                let name = format!(
                    "nuvec_affine_gather_qmm_t_{base}_al{}",
                    u8::from(n.is_multiple_of(32))
                );
                return self.dispatch_groups(
                    &name,
                    &args,
                    [n.div_ceil(32), m.div_ceil(32), batch],
                    [32, 2, 2],
                );
            }
            args.extend([Arg::bytes(&kb), Arg::bytes(&nb)]);
            args.extend(layout.iter().map(|v| Arg::bytes(v)));
            let bits = usize::from(bits);
            let fast = k % (pack_factor(bits, 32) * if bits == 2 { 1 } else { 2 } * 32) == 0
                && n.is_multiple_of(8);
            let name = match fast {
                true => format!("nuvec_affine_gather_qmv_fast_{base}"),
                false => format!("nuvec_affine_gather_qmv_{base}"),
            };
            self.dispatch_groups(&name, &args, [m, n.div_ceil(8), batch], [32, 2, 1])
        }

        /// A sorted expert product (`name`, `rows × n`) in tiles of 64 rows, then of 16, then
        /// one of 8 for an expert's last part of up to 8 rows: with few rows per expert, most
        /// of a 16-row tile would compute nothing. Each row keeps its bits.
        fn expert_tiles(
            &mut self,
            name: &str,
            constants: &[(usize, bool)],
            args: &[Arg<'_>],
            (rows, n, experts): (usize, usize, usize),
        ) -> Result<()> {
            // At most this many tiles each: a middle tile holds at least 9 rows.
            let parts = [
                ("whole", rows / 64, 2),
                ("middle", (rows / 9).min(4 * experts), 1),
                ("last", rows.min(experts), 1),
            ];
            let mut first = true;
            for (part, tiles, depth) in parts {
                if tiles == 0 {
                    continue;
                }
                let pipeline = self.pipeline_with(&format!("{name}_{part}"), constants)?;
                let (grid, threads) = ([n.div_ceil(32), tiles, 1], [32, 2, depth]);
                match std::mem::take(&mut first) {
                    true => self.encode_groups(&pipeline, args, grid, threads)?,
                    false => self.encode_groups_beside(&pipeline, args, grid, threads)?,
                }
            }
            self.counted()
        }

        /// MLX's `GatherMM::eval_gpu` (without the matrix-vector kernels): rows sorted by
        /// weight batch take `gather_mm_rhs`, which walks each batch of `b` once; anything
        /// else `gather_mm`, one output batch per threadgroup slice.
        fn gather_mm(
            &mut self,
            operands: &[Operand<'_>],
            out: &Output,
            buffer: &mut Buffer,
        ) -> Result<()> {
            if out.size == 0 {
                return Ok(());
            }
            let nd = operands[0].0.shape.len();
            let (m, k) = (operands[0].0.shape[nd - 2], operands[0].0.shape[nd - 1]);
            let n = out.shape[out.shape.len() - 1];
            let batch = out.size / m / n;
            // The kernels read `a` row-major only.
            let mut ga = self.gemmand(operands[0], m, k)?;
            if ga.transposed {
                ga = self.gemmand_copy(operands[0])?;
            }
            let mut gb = self.gemmand(operands[1], k, n)?;
            let name = |kind: &str, gb: &Gemmand<'_>| {
                let tb = if gb.transposed { 't' } else { 'n' };
                format!("nuvec_gather_mm{kind}_{}_n{tb}", out.dtype.name())
            };
            let first = |strides: &[isize]| strides.first().map_or(0, |&s| s as i64);
            let ints = |v: usize| (v as i32).to_le_bytes();
            if m == 1 && batch <= crate::quantized::ROW_TOKENS {
                // Few gathered rows: one matrix-vector product each (MLX's `gather_mv`),
                // whose rows are independent.
                return self.gather_mv(operands, &ga, &gb, (n, k, batch), out, buffer);
            }
            if let Some(&offsets) = operands.get(4) {
                // `a` is `[rows, 1, K]`, sorted by weight batch: one stride walks the batches.
                if gb.batch_strides.len() != 1 {
                    gb = self.gemmand_copy(operands[1])?;
                }
                let groups = offsets.0.size;
                let offsets = self.packed(offsets, true)?;
                let params = GemmParams {
                    m: batch as i32,
                    n: n as i32,
                    k: k as i32,
                    lda: first(&ga.batch_strides) as i32,
                    ldb: gb.ld,
                    ldd: n as i32,
                    tiles_n: n.div_ceil(64) as i32,
                    tiles_m: batch.div_ceil(16) as i32,
                    batch_stride_a: 0,
                    batch_stride_b: gb.batch_strides.last().map_or(0, |&s| s as i64),
                    batch_stride_d: 0,
                    swizzle_log: 0,
                    gemm_k_iterations_aligned: (k / 16) as i32,
                    batch_ndim: 0,
                    _pad: 0,
                };
                let constants = [
                    (200, batch.is_multiple_of(16)),
                    (201, n.is_multiple_of(64)),
                    (202, k.is_multiple_of(16)),
                ];
                let pipeline = self.pipeline_with(&name("_rhs", &gb), &constants)?;
                let groups_b = ints(groups);
                let args = [
                    ga.arg(),
                    gb.arg(),
                    offsets.arg(),
                    Arg::write(buffer.metal_mut().expect("device storage")),
                    Arg::bytes(bytemuck::bytes_of(&params)),
                    Arg::bytes(&groups_b),
                ];
                // Every batch of `b` adds at most one partial row tile.
                let tiles = batch.div_ceil(16) + groups;
                self.encode_groups(&pipeline, &args, [n.div_ceil(64), tiles, 1], [32, 2, 1])?;
                return self.counted();
            }
            let lhs = self.view_if(operands[2], true)?;
            let rhs = self.view_if(operands[3], true)?;
            let batch_shape = &out.shape[..out.shape.len() - 2];
            let has_batch = batch_shape.len() > 1;
            let params = GemmParams {
                m: m as i32,
                n: n as i32,
                k: k as i32,
                lda: ga.ld,
                ldb: gb.ld,
                ldd: n as i32,
                tiles_n: n.div_ceil(64) as i32,
                tiles_m: m.div_ceil(64) as i32,
                batch_stride_a: first(&lhs.strides),
                batch_stride_b: first(&rhs.strides),
                batch_stride_d: (m * n) as i64,
                swizzle_log: 0,
                gemm_k_iterations_aligned: (k / 16) as i32,
                batch_ndim: batch_shape.len() as i32,
                _pad: 0,
            };
            let constants = [
                (10, has_batch),
                (200, m.is_multiple_of(64)),
                (201, n.is_multiple_of(64)),
                (202, k.is_multiple_of(16)),
            ];
            let pipeline = self.pipeline_with(&name("", &gb), &constants)?;
            let (a_shape, b_shape) = (&operands[0].0.shape, &operands[1].0.shape);
            let layout = [
                shape_bytes(batch_shape),
                strides_bytes(&lhs.strides),
                strides_bytes(&rhs.strides),
                ints(nd - 2).to_vec(),
                shape_bytes(&a_shape[..nd - 2]),
                strides_bytes(&ga.batch_strides),
                ints(b_shape.len() - 2).to_vec(),
                shape_bytes(&b_shape[..b_shape.len() - 2]),
                strides_bytes(&gb.batch_strides),
            ];
            let mut args = vec![
                ga.arg(),
                gb.arg(),
                lhs.arg(),
                rhs.arg(),
                Arg::write(buffer.metal_mut().expect("device storage")),
                Arg::bytes(bytemuck::bytes_of(&params)),
            ];
            args.extend(layout.iter().map(|v| Arg::bytes(v)));
            self.encode_groups(
                &pipeline,
                &args,
                [n.div_ceil(64), m.div_ceil(64), batch],
                [32, 2, 2],
            )?;
            self.counted()
        }

        /// `gather_mm` for one row per output batch: MLX's `gather_mv` (the matrix-vector
        /// kernels with gathered operands), each batch the one-row product.
        fn gather_mv(
            &mut self,
            operands: &[Operand<'_>],
            ga: &Gemmand<'_>,
            gb: &Gemmand<'_>,
            (n, k, batch): (usize, usize, usize),
            out: &Output,
            buffer: &mut Buffer,
        ) -> Result<()> {
            let lhs = self.view_if(operands[2], true)?;
            let rhs = self.view_if(operands[3], true)?;
            let transpose_mat = !gb.transposed;
            let GemvConfig {
                kind,
                bm,
                bn,
                sm,
                sn,
                tm,
                tn,
                per_group,
            } = gemv_config(transpose_mat, k, n);
            let name = format!(
                "nuvec_{kind}_gather_{}_bm{bm}_bn{bn}_sm{sm}_sn{sn}_tm{tm}_tn{tn}",
                out.dtype.name()
            );
            let ints = |v: usize| (v as i32).to_le_bytes();
            let (a_shape, b_shape) = (&operands[0].0.shape, &operands[1].0.shape);
            let batch_shape: Vec<usize> = match &out.shape[..out.shape.len() - 2] {
                [] => vec![1],
                s => s.to_vec(),
            };
            let nonempty = |s: &[usize]| if s.is_empty() { vec![1] } else { s.to_vec() };
            let nonempty_strides = |s: &[isize]| if s.is_empty() { vec![0] } else { s.to_vec() };
            let (va, vb) = (&a_shape[..a_shape.len() - 2], &b_shape[..b_shape.len() - 2]);
            let scalars = [ints(k), ints(n), gb.ld.to_le_bytes()];
            let layout = [
                ints(batch_shape.len()).to_vec(),
                shape_bytes(&batch_shape),
                strides_bytes(&nonempty_strides(&lhs.strides)),
                strides_bytes(&nonempty_strides(&rhs.strides)),
                ints(va.len().max(1)).to_vec(),
                shape_bytes(&nonempty(va)),
                strides_bytes(&nonempty_strides(&ga.batch_strides)),
                ints(vb.len().max(1)).to_vec(),
                shape_bytes(&nonempty(vb)),
                strides_bytes(&nonempty_strides(&gb.batch_strides)),
            ];
            let (alpha, beta) = (1.0f32.to_le_bytes(), 0.0f32.to_le_bytes());
            let mut args = vec![
                gb.arg(),
                ga.arg(),
                Arg::write(buffer.metal_mut().expect("device storage")),
                Arg::bytes(&scalars[0]),
                Arg::bytes(&scalars[1]),
                Arg::bytes(&scalars[2]),
            ];
            args.extend(layout.iter().map(|v| Arg::bytes(v)));
            args.extend([lhs.arg(), rhs.arg(), Arg::bytes(&alpha), Arg::bytes(&beta)]);
            let pipeline = self.pipeline_with(&name, &[])?;
            self.encode_groups(
                &pipeline,
                &args,
                [n.div_ceil(per_group), 1, batch],
                [32, bn, bm],
            )?;
            self.counted()
        }

        /// MLX's `qmm_splitk`: K split into partitions of whole groups, partial products in
        /// float32, summed by the GEMM's split-K accumulation. One partition runs `qmm_t`.
        /// The partitions are counted for `item` rows (MLX's rule for `m = item`), so the
        /// bits of a row do not depend on how many items share the product.
        #[allow(clippy::too_many_arguments)]
        fn qmm_splitk(
            &mut self,
            [w, s, b, x]: [&Packed<'_>; 4],
            (m, n, k, item): (usize, usize, usize, usize),
            base: &str,
            out: &Output,
            buffer: &mut Buffer,
            group_size: usize,
        ) -> Result<()> {
            let (n_tiles, m_tiles) = (n.div_ceil(32), m.div_ceil(32));
            let k_align = group_size.max(32);
            let item_tiles = item.div_ceil(32).max(1);
            let mut split = (512 / (n_tiles * item_tiles)).max(1).min(k / k_align);
            while split > 1 && k % (split * k_align) != 0 {
                split -= 1;
            }
            let ints = |v: usize| (v as i32).to_le_bytes();
            let (kb, nb, mb) = (ints(k), ints(n), ints(m));
            let aligned = u8::from(n % 32 == 0);
            if split <= 1 {
                let args = [
                    w.arg(),
                    s.arg(),
                    b.arg(),
                    x.arg(),
                    Arg::write(buffer.metal_mut().expect("device storage")),
                    Arg::bytes(&kb),
                    Arg::bytes(&nb),
                    Arg::bytes(&mb),
                ];
                // On the GPU's matrix units when active (MLX's `qmm` NAX case: K a multiple
                // of 64; split K stays on the SIMD kernels), for bits 2, 4 and 8 and both
                // sides of at least one 64 × 64 tile.
                let bits = base
                    .rsplit("_b")
                    .next()
                    .and_then(|b| b.parse::<usize>().ok());
                let nax_bits = matches!(bits, Some(2 | 4 | 8));
                if nax_bits
                    && k % 64 == 0
                    && m.min(n) >= 64
                    && matches!(group_size, 32 | 64 | 128)
                    && self.nax_gemm(out.dtype)
                {
                    // A NAX failure turns NAX off: the SIMD kernel below then.
                    let name = format!("nuvec_nax_qmm_t_{base}");
                    if let Ok(pipeline) = self.pipeline_with(&name, &[(10, false)]) {
                        let grid = [n.div_ceil(64), m.div_ceil(64), 1];
                        self.encode_groups(&pipeline, &args, grid, [128, 1, 1])?;
                        return self.counted();
                    }
                }
                // M4 prompts: whole tiles of 64 rows read each weight tile once for twice
                // the rows. A rest of up to 32 rows keeps the 32-row tile.
                let tall = m >= 64
                    && aligned == 1
                    && bits.is_some_and(|b| {
                        prompt_tiles(crate::Quant::affine(group_size as i32, b as i32), out.dtype)
                    })
                    && self
                        .device()
                        .is_some_and(|d| d.info().generation == Some(16));
                if tall {
                    let rest = if (1..=32).contains(&(m % 64)) {
                        m % 64
                    } else {
                        0
                    };
                    let (whole, rb) = (m - rest, ints(rest));
                    let wb = ints(whole);
                    let mut args = args;
                    args[7] = Arg::bytes(&wb);
                    let name = format!("nuvec_affine_qmm_t_{base}_al1_batch0_m64");
                    let grid = [n_tiles, whole.div_ceil(64), 1];
                    let pipeline = self.pipeline(&name)?;
                    self.encode_groups(&pipeline, &args, grid, [32, 2, 2])?;
                    if rest == 0 {
                        return self.counted();
                    }
                    let Arg::Read(xb, xo) = x.arg() else {
                        unreachable!("an operand is read")
                    };
                    let size = out.dtype.size();
                    let output = buffer.metal_mut().expect("device storage");
                    let args = [
                        w.arg(),
                        s.arg(),
                        b.arg(),
                        Arg::Read(xb, xo + whole * k * size),
                        Arg::Write(output, whole * n * size),
                        Arg::bytes(&kb),
                        Arg::bytes(&nb),
                        Arg::bytes(&rb),
                    ];
                    let name = format!("nuvec_affine_qmm_t_{base}_al1_batch0");
                    let pipeline = self.pipeline(&name)?;
                    self.encode_groups_beside(&pipeline, &args, [n_tiles, 1, 1], [32, 2, 2])?;
                    return self.counted();
                }
                let name = format!("nuvec_affine_qmm_t_{base}_al{aligned}_batch0");
                return self.dispatch_groups(&name, &args, [n_tiles, m_tiles, 1], [32, 2, 2]);
            }
            let mut partial = Buffer::try_alloc_gpu(split * m * n * 4)?;
            let (size, stride) = (ints(k / split), ints(m * n));
            let args = [
                w.arg(),
                s.arg(),
                b.arg(),
                x.arg(),
                Arg::write(partial.metal_mut().expect("device storage")),
                Arg::bytes(&kb),
                Arg::bytes(&nb),
                Arg::bytes(&mb),
                Arg::bytes(&size),
                Arg::bytes(&stride),
            ];
            let name = format!("nuvec_affine_qmm_t_splitk_{base}_al{aligned}");
            self.dispatch_groups(&name, &args, [n_tiles, m_tiles, split], [32, 2, 2])?;
            let parts = ints(split);
            let args = [
                Arg::read(partial.metal().expect("device storage")),
                Arg::write(buffer.metal_mut().expect("device storage")),
                Arg::bytes(&parts),
                Arg::bytes(&stride),
                Arg::bytes(&nb),
            ];
            let name = format!("nuvec_gemm_splitk_accum_{}", out.dtype.name());
            let pipeline = self.pipeline(&name)?;
            self.encode_threads(&pipeline, &args, [n, m, 1], [n.min(32), m.min(32), 1])?;
            self.counted()
        }

        /// A contiguous copy of an operand (encoded now), row-major.
        fn gemmand_copy<'a>(&mut self, operand: Operand<'_>) -> Result<Gemmand<'a>> {
            let (meta, _) = operand;
            let mut copy = Buffer::try_alloc_gpu(meta.size * meta.dtype.size())?;
            self.copy(operand, &mut copy)?;
            let strides = crate::shape::row_contiguous_strides(&meta.shape);
            let nd = strides.len();
            Ok(Gemmand {
                buffer: GemmBuffer::Copy(copy),
                offset: 0,
                transposed: false,
                ld: meta.shape[nd - 1] as i32,
                batch_strides: strides[..nd - 2].to_vec(),
            })
        }

        /// A GEMM operand: its own buffer if its last two dimensions are row- or
        /// column-major, else a contiguous copy (encoded now).
        fn gemmand<'a>(
            &mut self,
            operand: Operand<'a>,
            rows: usize,
            cols: usize,
        ) -> Result<Gemmand<'a>> {
            if let Some(g) = Gemmand::view(operand, rows, cols) {
                return Ok(g);
            }
            let (meta, _) = operand;
            let mut copy = Buffer::try_alloc_gpu(meta.size * meta.dtype.size())?;
            self.copy(operand, &mut copy)?;
            let strides = crate::shape::row_contiguous_strides(&meta.shape);
            let nd = strides.len();
            Ok(Gemmand {
                buffer: GemmBuffer::Copy(copy),
                offset: 0,
                transposed: false,
                ld: cols as i32,
                batch_strides: strides[..nd - 2].to_vec(),
            })
        }

        fn pipeline_with(
            &mut self,
            name: &str,
            constants: &[(usize, bool)],
        ) -> Result<nuvec_gpu::Pipeline> {
            let device = self
                .device()
                .ok_or(Error::UnsupportedDevice(Device::gpu(0)))?;
            device.pipeline_with(name, constants).map_err(backend)
        }

        fn command_buffer(&mut self) -> Result<&mut CommandBuffer> {
            if self.cmd.is_none() {
                let device = self
                    .device()
                    .ok_or(Error::UnsupportedDevice(Device::gpu(0)))?;
                self.cmd = Some(device.ordered_command_buffer().map_err(backend)?);
            }
            Ok(self.cmd.as_mut().expect("just created"))
        }

        // Every dispatch of core's kernels goes through the three helpers below: the only
        // `unsafe` dispatch calls in core.

        /// Encodes `pipeline` over `threads` threads (a 1-D grid).
        #[allow(unsafe_code)]
        fn encode_dispatch(
            &mut self,
            pipeline: &nuvec_gpu::Pipeline,
            args: &[Arg<'_>],
            threads: usize,
        ) -> Result<()> {
            let cmd = self.command_buffer()?;
            super::DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // SAFETY: core's 1-D kernels (elementwise, copies, gathers and scatters, fused
            // elementwise source) guard every access with the element count bound next to
            // the buffers (`if (i >= n) return`, or a grid of exactly that many threads),
            // and the buffers are allocated for, or are validated views of, the shapes
            // those counts and strides come from.
            unsafe { cmd.dispatch(pipeline, args, threads) }.map_err(backend)
        }

        /// Encodes `pipeline` over `groups` threadgroups of `threads` threads.
        #[allow(unsafe_code)]
        fn encode_groups(
            &mut self,
            pipeline: &nuvec_gpu::Pipeline,
            args: &[Arg<'_>],
            groups: [usize; 3],
            threads: [usize; 3],
        ) -> Result<()> {
            let cmd = self.command_buffer()?;
            super::DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // SAFETY: core's threadgroup kernels (reductions, matrix products, attention,
            // quantized products) index rows and tiles by threadgroup position within the
            // grid sized from the operands' shapes, and guard partial tiles and rows with
            // the sizes bound next to the buffers; the buffers hold those shapes.
            unsafe { cmd.dispatch_groups(pipeline, args, groups, threads) }.map_err(backend)
        }

        /// [`encode_groups`](Self::encode_groups) for another part of the last dispatch's rows
        /// (same buffers, other output rows), at the same time.
        #[allow(unsafe_code)]
        fn encode_groups_beside(
            &mut self,
            pipeline: &nuvec_gpu::Pipeline,
            args: &[Arg<'_>],
            groups: [usize; 3],
            threads: [usize; 3],
        ) -> Result<()> {
            let cmd = self.command_buffer()?;
            super::DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // SAFETY: as in `encode_groups`; the parts of a quantized product bind the same
            // operands, only read them, and store disjoint rows of the output.
            unsafe { cmd.dispatch_groups_beside(pipeline, args, groups, threads) }.map_err(backend)
        }

        /// [`encode_threads`](Self::encode_threads) in threadgroups the pipeline allows.
        fn encode_grid(
            &mut self,
            pipeline: &nuvec_gpu::Pipeline,
            args: &[Arg<'_>],
            grid: [usize; 3],
        ) -> Result<()> {
            let group = block_dims(grid, pipeline.max_threads_per_threadgroup());
            self.encode_threads(pipeline, args, grid, group)
        }

        /// Encodes `pipeline` over exactly `grid` threads in threadgroups of `group`.
        #[allow(unsafe_code)]
        fn encode_threads(
            &mut self,
            pipeline: &nuvec_gpu::Pipeline,
            args: &[Arg<'_>],
            grid: [usize; 3],
            group: [usize; 3],
        ) -> Result<()> {
            let cmd = self.command_buffer()?;
            super::DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // SAFETY: core's grid kernels (random bits, strided copies, reductions,
            // attention, user `MetalKernel`s, whose source is trusted code by contract)
            // launch exactly `grid` threads, sized from the operands' shapes, and index
            // the buffers by grid position within those shapes (checking partial rows
            // against the sizes bound next to the buffers).
            unsafe { cmd.dispatch_threads(pipeline, args, grid, group) }.map_err(backend)
        }

        fn pipeline(&mut self, name: &str) -> Result<nuvec_gpu::Pipeline> {
            let device = self
                .device()
                .ok_or(Error::UnsupportedDevice(Device::gpu(0)))?;
            device.pipeline(name).map_err(backend)
        }

        /// `bytes_per_key` random bytes per key (MLX's layout, as `kernels::random_bits`):
        /// one thread per threefry counter.
        fn random_bits(
            &mut self,
            keys: Operand<'_>,
            bytes_per_key: usize,
            buffer: &mut Buffer,
        ) -> Result<()> {
            let keys = self.packed(keys, true)?;
            let num_keys = keys.shape.iter().product::<usize>() / 2;
            let words = bytes_per_key.div_ceil(4);
            if num_keys == 0 || words == 0 {
                return Ok(());
            }
            let n = u32::try_from(bytes_per_key)
                .map_err(|_| Error::InvalidArgument("random bits: too many per key".into()))?
                .to_le_bytes();
            let args = [
                keys.arg(),
                Arg::write(buffer.metal_mut().expect("device storage")),
                Arg::bytes(&n),
            ];
            let grid = [words / 2 + words % 2, num_keys, 1];
            let pipeline = self.pipeline("nuvec_random_bits")?;
            self.encode_grid(&pipeline, &args, grid)?;
            self.counted()
        }

        fn dispatch(&mut self, name: &str, args: &[Arg<'_>], threads: usize) -> Result<()> {
            let pipeline = self.pipeline(name)?;
            self.encode_dispatch(&pipeline, args, threads)?;
            self.counted()
        }

        fn dispatch_groups(
            &mut self,
            name: &str,
            args: &[Arg<'_>],
            groups: [usize; 3],
            threads: [usize; 3],
        ) -> Result<()> {
            let pipeline = self.pipeline(name)?;
            self.encode_groups(&pipeline, args, groups, threads)?;
            self.counted()
        }

        /// Commits once a command buffer holds enough work. If the GPU is idle when an
        /// evaluation starts, its first command buffer holds a few dispatches, so the GPU
        /// starts while the rest is encoded, and each next one twice as many while the GPU
        /// is still busy (up to [`MAX_DISPATCHES`]), so it is ready before the GPU runs out
        /// of work; a few again whenever the GPU is idle. If earlier work keeps the GPU
        /// busy, buffers are full-size from the start, so they stay few. One that made new
        /// buffers commits at [`FRESH_DISPATCHES`].
        fn counted(&mut self) -> Result<()> {
            self.dispatches += 1;
            if self.large {
                // A large intermediate whose consumers are all encoded returns to the
                // allocator now (as MLX frees it), not when the command buffer is committed.
                self.chunk.retain(|(node, _)| Arc::strong_count(node) > 1);
                self.index.retain(|_, (node, _)| node.strong_count() > 0);
                self.large = self
                    .chunk
                    .iter()
                    .any(|(_, out)| out.iter().any(|d| d.buffer.len() >= LARGE));
            }
            let busy = self.device().is_some_and(|d| d.in_flight() > 0);
            // Profiling times each dispatch alone.
            let profiling = nuvec_gpu::profile::enabled();
            let limit = *self.limit.get_or_insert(if profiling {
                1
            } else if busy {
                MAX_DISPATCHES
            } else {
                IDLE_DISPATCHES
            });
            let fresh = self.dispatches >= FRESH_DISPATCHES
                && self
                    .device()
                    .is_some_and(|d| d.system_allocations() > self.made);
            if (self.dispatches >= limit || fresh) && !self.hold {
                self.commit();
                self.limit = Some(if profiling {
                    1
                } else if busy {
                    (limit * 2).min(MAX_DISPATCHES)
                } else {
                    IDLE_DISPATCHES
                });
            }
            Ok(())
        }

        /// Submits the open command buffer, if any, without waiting; its outputs are
        /// published when it completes. Blocks while too many command buffers are in flight.
        pub(crate) fn commit(&mut self) {
            self.dispatches = 0;
            self.made = self.device().map_or(0, |d| d.system_allocations());
            self.release_unreferenced();
            let Some(cmd) = self.cmd.take() else {
                // Outputs deferred without GPU work (views of pending data) still need a
                // chunk, published after the work they view.
                if self.chunk.is_empty() {
                    return;
                }
                // No GPU work orders these views after their producers: wait for them.
                let reads = std::mem::take(&mut self.reads);
                let collectives = std::mem::take(&mut self.collectives);
                let result = std::mem::take(&mut self.foreign)
                    .iter()
                    .try_for_each(|a| a.out().slot.wait().clone().map(|_| ()));
                let committed = std::mem::take(&mut self.chunk);
                let (k, status) = self.reserve(&committed);
                expose(&committed, &status);
                self.shared.exposed(k);
                self.shared
                    .complete(k, chunk_result(result, &collectives), reads);
                return;
            };
            // This command buffer runs after every foreign producer (device timeline).
            self.foreign.clear();
            let reads = std::mem::take(&mut self.reads);
            let collectives = std::mem::take(&mut self.collectives);
            let signal = self.signal.take();
            if let Some(device) = self.device {
                device.wait_for_capacity(MAX_IN_FLIGHT);
            }
            // Held until exposed: a completion handler that runs first publishes from it.
            let committed = std::mem::take(&mut self.chunk);
            let (k, status) = self.reserve(&committed);
            let shared = self.shared.clone();
            #[cfg(test)]
            let injected = fault::take();
            #[cfg(test)]
            let hold = fault::HOLD.take();
            #[cfg(test)]
            super::COMMITS.set(super::COMMITS.get() + 1);
            let gates = std::mem::take(&mut self.gates);
            let on_complete = move |result: nuvec_gpu::Result<()>| {
                #[cfg(test)]
                let result = match injected {
                    true => Err(nuvec_gpu::GpuError::CommandBuffer(
                        "injected failure".into(),
                    )),
                    false => result,
                };
                if let Some(signal) = signal {
                    signal
                        .done
                        .store(true, std::sync::atomic::Ordering::Release);
                }
                let finish = move || {
                    shared.complete(
                        k,
                        chunk_result(result.map_err(backend), &collectives),
                        reads,
                    )
                };
                #[cfg(test)]
                if let Some(tx) = hold {
                    if let Err(e) = tx.send(Box::new(finish)) {
                        (e.0)();
                    }
                    return;
                }
                finish();
            };
            let pending = if gates.is_empty() {
                cmd.commit_then(on_complete)
            } else {
                let (pending, deferred) = cmd.enqueue_then(on_complete);
                commit_after(gates, deferred);
                pending
            };
            // Profiling times each command buffer alone: nothing may overlap it.
            if nuvec_gpu::profile::enabled() {
                pending.wait();
            }
            self.submitted.push(pending);
            // Only now, after the commit, may other evaluations encode work that reads it.
            expose(&committed, &status);
            self.shared.exposed(k);
        }

        /// Registers `chunk` (the open chunk) as committed chunk `k`, with its completion status.
        fn reserve(&mut self, chunk: &Chunk) -> (usize, ChunkStatus) {
            let mut p = self
                .shared
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let status = ChunkStatus::default();
            p.chunks.push(Some(weak(chunk)));
            p.results.push(None);
            p.exposed.push(false);
            p.statuses.push(status.clone());
            (p.chunks.len() - 1, status)
        }

        /// Records that the open chunk reads other evaluations' in-flight `outputs`.
        pub(crate) fn depend_on(&mut self, outputs: &[&crate::Array]) {
            self.foreign.extend(outputs.iter().map(|&a| a.clone()));
        }

        /// Records that the open chunk reads `input`'s in-flight data, produced by another
        /// evaluation: it fails if that work fails.
        pub(crate) fn read_in_flight(&mut self, input: &crate::Array) {
            if let Some(status) = input.out().inflight().chunk()
                && !self.reads.iter().any(|s| Arc::ptr_eq(s, &status))
            {
                self.reads.push(status);
            }
        }

        /// Runs a collective without waiting for the GPU or the network (MLX's communication
        /// stream). In the open command buffer, its input is copied on the GPU
        /// (into the output for `Reduce` and `Send`, which then run in place; into a staging
        /// buffer for `Gather` and `SumScatter`), or, `donated` (a `Reduce` or `Send` input
        /// nothing else holds, as MLX's), becomes the output after a dispatch that orders it
        /// after its producers; either is ordered after every producer by the buffers'
        /// fences, and an event is signalled. That command buffer is committed; the group's
        /// worker waits for the signal, runs the collective, commits the command buffer
        /// encoded after it (queued in order meanwhile) and signals back. The output is
        /// deferred with that command buffer's chunk, so it is published (or failed with
        /// the collective's error) once that work completes.
        pub(crate) fn collective(
            &mut self,
            op: &crate::distributed::CollectiveOp,
            group: usize,
            inputs: &[crate::Array],
            data: Vec<Data>,
            output: &Output,
            donated: Option<Data>,
        ) -> Result<Vec<Data>> {
            use crate::distributed::{CollectiveOp, Input, Ready};
            crate::distributed::check_gpu_ranks(group)?;
            let device = self
                .device()
                .ok_or(Error::UnsupportedDevice(Device::gpu(0)))?;
            let (dtype, shape) = inputs.first().map_or((output.dtype, Vec::new()), |a| {
                (a.dtype(), a.out().shape.to_vec())
            });
            if let Some(mut out) = donated {
                self.hold = true;
                let ordered = self.order_write(&mut out);
                self.hold = false;
                ordered?;
                let ready = self.input_signal(device)?;
                return self.enqueue_collective(
                    op,
                    group,
                    device,
                    dtype,
                    shape,
                    ready,
                    Input::InOutput,
                    out,
                );
            }
            let mut out = Buffer::try_alloc(output.size * output.dtype.size())?;
            let operand = inputs.first().zip(data.first()).map(|(a, d)| (a.out(), d));
            let on_gpu =
                operand.is_none_or(|o| o.0.size > 0 && self.supports(&Primitive::Copy, &[o], &[]));
            let (ready, input) = if on_gpu {
                let input = match (op, operand) {
                    (_, None) => Input::InOutput,
                    (CollectiveOp::Reduce(_) | CollectiveOp::Send { .. }, Some(o)) => {
                        self.hold = true;
                        let copied = self.copy(o, &mut out);
                        self.hold = false;
                        copied?;
                        Input::InOutput
                    }
                    (_, Some(o)) => {
                        let mut staged = Buffer::try_alloc(o.0.size * o.0.dtype.size())?;
                        self.hold = true;
                        let copied = self.copy(o, &mut staged);
                        self.hold = false;
                        copied?;
                        Input::Staged(Data::new(staged))
                    }
                };
                let ready = match operand {
                    Some(_) => self.input_signal(device)?,
                    None => Ready::Now,
                };
                (ready, input)
            } else {
                // Not copyable on the GPU (host memory, very large): wait for the
                // committed work, then read the operand as it is.
                self.commit();
                let pending = self.submitted.last().cloned();
                let input = match operand {
                    Some((_, d)) => Input::Operand(inputs[0].clone(), d.clone()),
                    None => Input::InOutput,
                };
                (Ready::Pending(pending), input)
            };
            self.enqueue_collective(
                op,
                group,
                device,
                dtype,
                shape,
                ready,
                input,
                Data::new(out),
            )
        }

        /// Signals the open command buffer's input event after the work encoded so far.
        fn input_signal(&mut self, device: &MetalDevice) -> Result<crate::distributed::Ready> {
            if self.signal.is_none() {
                self.signal = Some(Arc::new(BufferSignal::new(device)?));
            }
            let signal = self.signal.clone().expect("just set");
            let value = signal.next();
            self.command_buffer()?.signal_event(&signal.event, value);
            Ok(crate::distributed::Ready::Signal(signal, value))
        }

        /// A dispatch writing `out`, which orders what follows after `out`'s producers and
        /// readers (the buffers' fences and barriers), as the input copy does.
        fn order_write(&mut self, out: &mut Data) -> Result<()> {
            let buffer = Arc::get_mut(&mut out.buffer)
                .and_then(Buffer::metal_mut)
                .expect("donated: the only handle, on the GPU");
            self.dispatch("nuvec_order", &[Arg::write(buffer)], 1)
        }

        /// Queues the collective on its group's worker, which waits for `ready`, and makes
        /// the work encoded after it wait for the worker's signal.
        #[allow(clippy::too_many_arguments)]
        fn enqueue_collective(
            &mut self,
            op: &crate::distributed::CollectiveOp,
            group: usize,
            device: &MetalDevice,
            dtype: DType,
            shape: Vec<usize>,
            ready: crate::distributed::Ready,
            input: crate::distributed::Input,
            out: Data,
        ) -> Result<Vec<Data>> {
            use crate::distributed::GpuJob;
            let status = CollectiveStatus::default();
            let job = GpuJob {
                op: op.clone(),
                dtype,
                shape,
                ready,
                input,
                out: out.clone(),
                status: status.clone(),
            };
            let (worker, value) = crate::distributed::submit_gpu(group, job, device)?;
            // The work so far (with the input signal) goes to the GPU now; the work after
            // the collective waits for it in a command buffer committed once the collective
            // is done, so the GPU never waits for the network (Metal fails a command buffer
            // that waits for seconds).
            self.commit();
            self.command_buffer()?
                .wait_event(crate::distributed::worker_event(&*worker), value);
            self.gates.push((worker, value));
            self.collectives.push(status);
            Ok(vec![out])
        }

        /// Whether the open command buffer holds collectives: it must be committed before
        /// this thread blocks on anything, since their worker waits for it.
        pub(crate) fn collectives_pending(&self) -> bool {
            !self.collectives.is_empty()
        }

        /// Holds `outputs` of `node` until the GPU work producing them has completed (or
        /// nothing refers to `node` any more).
        pub(crate) fn defer(&mut self, node: Arc<Node>, outputs: Vec<Data>) {
            // The weak reference also keeps the node's address from being reused while the
            // entry exists.
            self.index
                .insert(Arc::as_ptr(&node), (Arc::downgrade(&node), outputs.clone()));
            self.large |= outputs.iter().any(|d| d.buffer.len() >= LARGE);
            self.chunk.push((node, outputs));
        }

        /// Drops the pending outputs of nodes nothing else refers to (intermediates whose
        /// consumers are all encoded): nobody can read them, and their memory returns to the
        /// allocator at once, for later GPU work to reuse (ordered after its uses, as MLX
        /// reuses memory).
        pub(crate) fn release_unreferenced(&mut self) {
            self.chunk.retain(|(node, _)| Arc::strong_count(node) > 1);
            {
                let mut p = self
                    .shared
                    .state
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                let next = p.next;
                for chunk in p.chunks[next..].iter_mut().flatten() {
                    chunk.retain(|(node, _)| node.strong_count() > 0);
                }
            }
            self.index.retain(|_, (node, _)| node.strong_count() > 0);
        }

        /// Takes over output `output` of `node` when this evaluation produced it and
        /// nothing but the caller's input refers to it (donation within an evaluation).
        /// In the open command buffer, the node is held by that input and the open chunk,
        /// and its data by the chunk and the index: both entries are removed and the data
        /// returned (nothing else can read the output, so it is never published).
        /// In a committed command buffer, only the index holds the data besides the node:
        /// its entry is removed, and `None` leaves the caller's in-flight (or, once
        /// published, finished) path to take the data. `usable(data, handles)` checks the
        /// layout and that the buffer has exactly `handles` handles. Later dispatches that
        /// write the buffer are ordered after its producer and readers by the encoder's
        /// barriers and the buffer's fences.
        pub(crate) fn take_pending(
            &mut self,
            node: &Arc<Node>,
            output: usize,
            usable: impl Fn(&Data, usize) -> bool,
        ) -> Option<Data> {
            let key = Arc::as_ptr(node);
            let (_, outputs) = self.index.get(&key)?;
            let data = outputs.get(output)?;
            match self.chunk.iter().position(|(n, _)| Arc::ptr_eq(n, node)) {
                Some(at) => {
                    if Arc::strong_count(node) != 2 || !usable(data, 2) {
                        return None;
                    }
                    self.index.remove(&key);
                    // The node's other outputs go too: nothing else refers to the node.
                    Some(self.chunk.remove(at).1.swap_remove(output))
                }
                None => {
                    // Only the caller's input refers to the node (a later consumer in this
                    // evaluation would hold it too): the entry is of no further use, and its
                    // weak handle and data copy would keep the caller from owning the
                    // output, in flight or (once published) finished.
                    if Arc::strong_count(node) == 1 {
                        self.index.remove(&key);
                    }
                    None
                }
            }
        }

        /// The pending output `output` of `node`, if it was encoded in this evaluation.
        /// GPU consumers may use it at once (the timeline orders them after its producer);
        /// CPU consumers must [`flush`](Self::flush) first.
        pub(crate) fn lookup(&self, node: &Arc<Node>, output: u32) -> Option<Data> {
            self.index
                .get(&Arc::as_ptr(node))?
                .1
                .get(output as usize)
                .cloned()
        }

        /// Commits and waits until every chunk of this evaluation is complete and published,
        /// completing them on this thread (lower latency than waiting for Metal's handlers).
        /// Returns the evaluation's first GPU error.
        pub(crate) fn flush(&mut self) -> Result<()> {
            self.commit();
            for pending in self.submitted.drain(..) {
                pending.wait();
            }
            let mut p = self
                .shared
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            // The command can be done while its input status is still pending.
            if p.next < p.chunks.len() {
                p.flushing = true;
                p = self
                    .shared
                    .published
                    .wait_while(p, |p| p.next < p.chunks.len())
                    .unwrap_or_else(PoisonError::into_inner);
                p.flushing = false;
            }
            p.error.clone().map_or(Ok(()), Err)
        }
    }

    /// Whether `primitive`'s kernels address these operands of 2^32 elements or more (MLX
    /// runs them on the GPU with 64-bit indices; anything else falls back to the CPU):
    /// element-wise operations whose operands are flat or scalars (in chunks of 2^31
    /// elements) or strided on a 3-D grid (64-bit offsets), row softmax, and
    /// matrix products on the tiled kernels (64-bit tile offsets and batch strides).
    fn large_supported(
        primitive: &Primitive,
        operands: &[Operand<'_>],
        outputs: &[Output],
    ) -> bool {
        let int = |n: usize| n < i32::MAX as usize;
        match primitive {
            Primitive::Unary(_)
            | Primitive::Binary(_)
            | Primitive::Select
            | Primitive::AsType(_) => {
                let metas: Vec<&Output> = operands.iter().map(|(m, _)| *m).collect();
                large_elementwise(&metas, &outputs[0].shape)
            }
            Primitive::Fast(
                crate::fast::imp::FastOp::Softmax { .. }
                | crate::fast::imp::FastOp::LogSumExp
                | crate::fast::imp::FastOp::CausalSoftmax { .. },
            ) => {
                let x = operands[0].0;
                let axis = x.shape.last().copied().unwrap_or(1);
                // One threadgroup (at most 1,024 threads) per row on a 1-D grid.
                x.flags.row_contiguous
                    && int(axis)
                    && x.size / axis.max(1) * 1024 < u32::MAX as usize
            }
            Primitive::Matmul => {
                let ((a, _), (b, _)) = (operands[0], operands[1]);
                let out = &outputs[0];
                let nd = out.shape.len();
                let (m, n, k) = (out.shape[nd - 2], out.shape[nd - 1], a.shape[nd - 1]);
                let batch = out.size / (m * n).max(1);
                let nax = crate::NAX_ROUTE.with(std::cell::Cell::get)
                    && MetalDevice::shared().is_some_and(|d| d.nax().is_active());
                let class = MetalDevice::shared()
                    .and_then(|d| d.info().architecture.chars().last())
                    .unwrap_or('s');
                m > crate::ROW_INDEPENDENT_ROWS
                    && n > 1
                    && int(m)
                    && int(n)
                    && int(k)
                    && !nax
                    && !splits_k(class, batch, m, n, k)
                    && Gemmand::view(operands[0], m, k).is_some()
                    && Gemmand::view(operands[1], k, n).is_some()
                    && a.dtype == b.dtype
            }
            _ => false,
        }
    }

    /// Elements of a row per thread of the `_g` kernels (`NUVEC_ROW`).
    const ROW_ELEMENTS: usize = 4;

    /// Elements per dispatch of a flat element-wise kernel (32-bit thread positions).
    const FLAT_CHUNK: usize = 1 << 31;

    /// MLX's split-K rule (its case 1): few output tiles over a long K.
    fn splits_k(class: char, batch: usize, m: usize, n: usize, k: usize) -> bool {
        let threshold = if matches!(class, 's' | 'd') {
            2048
        } else {
            1024
        };
        batch == 1 && m.div_ceil(16) * n.div_ceil(16) <= threshold && k / 16 >= 8 && k >= m.max(n)
    }

    /// [`collapse`] for any number of operands: drops size-1 dimensions and merges
    /// neighbours that are contiguous for every operand.
    fn collapse_all(shape: &[usize], strides: &[&[isize]]) -> (Vec<usize>, Vec<Vec<isize>>) {
        let mut out_shape: Vec<usize> = Vec::with_capacity(shape.len());
        let mut out: Vec<Vec<isize>> = vec![Vec::with_capacity(shape.len()); strides.len()];
        for (d, &n) in shape.iter().enumerate() {
            if n == 1 {
                continue;
            }
            let merge = !out_shape.is_empty()
                && strides
                    .iter()
                    .zip(&out)
                    .all(|(s, o)| o.last() == Some(&(s[d] * n as isize)));
            if merge {
                *out_shape.last_mut().expect("not empty") *= n;
                for (s, o) in strides.iter().zip(&mut out) {
                    *o.last_mut().expect("not empty") = s[d];
                }
            } else {
                out_shape.push(n);
                for (s, o) in strides.iter().zip(&mut out) {
                    o.push(s[d]);
                }
            }
        }
        (out_shape, out)
    }

    impl Drop for GpuEval {
        /// Never leave encoded work unsubmitted (for example after a panic).
        fn drop(&mut self) {
            self.commit();
        }
    }

    /// Test-only fault injection: the next command buffer this thread commits completes
    /// with an error.
    #[cfg(test)]
    pub(crate) mod fault {
        use std::cell::Cell;

        thread_local!(static FAIL_NEXT: Cell<bool> = const { Cell::new(false) });

        type Finish = Box<dyn FnOnce() + Send>;
        thread_local!(pub(super) static HOLD: Cell<Option<std::sync::mpsc::Sender<Finish>>> = const { Cell::new(None) });

        // Return the completion to the test without blocking the Metal callback queue.
        pub(super) fn hold_next() -> std::sync::mpsc::Receiver<Finish> {
            let (tx, rx) = std::sync::mpsc::channel();
            HOLD.set(Some(tx));
            rx
        }

        /// Fails the next command buffer committed on this thread.
        pub(crate) fn fail_next_commit() {
            FAIL_NEXT.set(true);
        }

        pub(super) fn take() -> bool {
            FAIL_NEXT.replace(false)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::Array;

        #[test]
        fn blocks_stay_within_the_pipelines_threads() {
            assert_eq!(block_dims([64, 64, 64], 1024), [16, 8, 8]);
            assert_eq!(block_dims([64, 64, 64], 896), [8, 8, 8]);
            assert_eq!(block_dims([3, 1, 5], 1024), [2, 1, 4]);
            for max in [1, 32, 448, 896, 1023, 1024, 2048] {
                for grid in [[1, 1, 1], [4096, 1, 1], [7, 4096, 3], [1 << 20, 1 << 20, 2]] {
                    let block = block_dims(grid, max);
                    assert!(
                        block.iter().product::<usize>() <= max.min(1024),
                        "{block:?}"
                    );
                    assert!(block.iter().zip(grid).all(|(&b, g)| (1..=g).contains(&b)));
                }
            }
        }

        /// Every row plan covers its rows in order, in groups the kernels are built for.
        #[test]
        fn row_groups_cover_the_rows() {
            for bits in [1, 2, 3, 4, 5, 6, 8] {
                for m in 2..=32 {
                    let groups = row_groups(m, bits);
                    let total: usize = groups.iter().map(|g| g.0).sum();
                    assert_eq!(total, m, "{bits} bits, {m} rows: {groups:?}");
                    for &(rows, r, s) in &groups {
                        assert!(rows > 0 && rows.is_multiple_of(r), "{bits}/{m}: {groups:?}");
                        let built = match (r, s) {
                            (2 | 3, 4) => true,
                            (4, 4) => matches!(bits, 3 | 6),
                            (3, 2) => bits == 4,
                            _ => false,
                        };
                        assert!(built, "{bits} bits, {m} rows: ({r}, {s}) not built");
                    }
                }
            }
        }

        /// A GPU failure fails the evaluation that encoded into the failed command buffer,
        /// and nothing independent of it.
        #[test]
        fn a_failed_chunk_fails_only_its_evaluation() {
            if MetalDevice::shared().is_none() {
                return;
            }
            crate::set_default_stream(crate::Stream::default_for(crate::Device::gpu(0)));
            let x = Array::from_slice(&[1.0f32, 2.0, 3.0], [3]);
            let failing = crate::ops::imp::exp(&x).unwrap();
            fault::fail_next_commit();
            let err = failing.eval().unwrap_err();
            assert!(err.to_string().contains("injected"), "{err}");
            assert!(failing.to_vec::<f32>().is_err(), "sticky for that array");
            // An independent evaluation afterwards succeeds.
            let y = crate::ops::imp::exp(&(&x * 2.0f32)).unwrap();
            let expected: Vec<f32> = [2.0f32, 4.0, 6.0].iter().map(|v| v.exp()).collect();
            let got = y.to_vec::<f32>().unwrap();
            for (g, e) in got.iter().zip(&expected) {
                assert!((g - e).abs() <= 1e-5 * e, "{got:?}");
            }
            // As does reading the inputs of the failed evaluation.
            assert_eq!(x.to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0]);
        }

        /// A consumer reading a failed evaluation's in-flight result in another evaluation
        /// fails too.
        #[test]
        fn readers_of_a_failed_chunk_fail() {
            if MetalDevice::shared().is_none() {
                return;
            }
            crate::set_default_stream(crate::Stream::default_for(crate::Device::gpu(0)));
            let x = Array::from_slice(&[1.0f32; 1024], [1024]);
            let mut producer = x.clone();
            for _ in 0..64 {
                producer = crate::ops::imp::exp(&(&producer * 0.5f32)).unwrap();
            }
            fault::fail_next_commit();
            // The chain spans several command buffers: when the failed first one completes
            // before the last is committed, `async_eval` already reports it.
            if let Err(e) = crate::async_eval(std::slice::from_ref(&producer)) {
                assert!(e.to_string().contains("injected"), "{e}");
            }
            // Encoded while the producer is (usually) still in flight.
            let consumer = &producer + 1.0f32;
            assert!(consumer.eval().is_err());
            assert!(producer.eval().is_err());
        }

        #[test]
        fn in_flight_readers_wait_for_the_producer_status() {
            if MetalDevice::shared().is_none() {
                assert!(std::env::var_os("NUVEC_REQUIRE_GPU").is_none());
                return;
            }
            crate::set_default_stream(crate::Stream::default_for(crate::Device::gpu(0)));
            let x = Array::from_slice(&[1.0f32; 1024], [1024]);
            let timeout = std::time::Duration::from_secs(5);
            for fail in [true, false] {
                for alias in [false, true] {
                    for reader_first in [false, true] {
                        for _ in 0..100 {
                            let commits = super::super::COMMITS.get();
                            let hold = fault::hold_next();
                            if fail {
                                fault::fail_next_commit();
                            }
                            let producer = -&x;
                            crate::async_eval(std::slice::from_ref(&producer)).unwrap();
                            let finish = hold.recv_timeout(timeout).unwrap();
                            let cell = producer.out().inflight().clone();
                            let retained = alias.then(|| producer.clone());
                            let hold = fault::hold_next();
                            let y = -producer;
                            crate::async_eval(std::slice::from_ref(&y)).unwrap();
                            let read = hold.recv_timeout(timeout).unwrap();
                            assert_eq!(super::super::COMMITS.get() - commits, 2);
                            assert_eq!(
                                matches!(*cell.lock(), crate::array::InFlightState::Donated),
                                !alias
                            );
                            if reader_first {
                                read();
                                assert!(!y.out().slot.is_set());
                                finish();
                            } else {
                                finish();
                                read();
                            }
                            if let Some(a) = retained {
                                assert_eq!(a.eval().is_err(), fail);
                            }
                            for _ in 0..2 {
                                let result = y.to_vec::<f32>();
                                if fail {
                                    assert!(result.unwrap_err().to_string().contains("injected"));
                                } else {
                                    assert_eq!(result.unwrap(), [1.; 1024]);
                                }
                            }
                        }
                    }
                }
            }
            for _ in 0..100 {
                assert_eq!((-&x).to_vec::<f32>().unwrap(), [-1.; 1024]);
            }
        }

        #[test]
        fn both_waiters_observe_the_same_view_result() {
            if MetalDevice::shared().is_none() {
                assert!(std::env::var_os("NUVEC_REQUIRE_GPU").is_none());
                return;
            }
            crate::set_default_stream(crate::Stream::default_for(crate::Device::gpu(0)));
            let x = Array::from_slice(&[1.0f32; 1024], [1024]);
            let timeout = std::time::Duration::from_secs(5);
            for fail in [true, false] {
                for _ in 0..100 {
                    let hold = fault::hold_next();
                    if fail {
                        fault::fail_next_commit();
                    }
                    let producer = -&x;
                    crate::async_eval(&producer).unwrap();
                    let finish = hold.recv_timeout(timeout).unwrap();
                    let y = -producer.reshape([32, 32]);
                    let read = fault::hold_next();
                    crate::async_eval(&y).unwrap();
                    read.recv_timeout(timeout).unwrap()();
                    assert!(!y.out().slot.is_set());
                    let (tx, rx) = std::sync::mpsc::channel();
                    let start = std::sync::Barrier::new(3);
                    std::thread::scope(|scope| {
                        for _ in 0..2 {
                            scope.spawn(|| {
                                start.wait();
                                tx.send(y.to_vec::<f32>()).unwrap();
                            });
                        }
                        start.wait();
                        finish();
                        for _ in 0..2 {
                            let result = rx.recv_timeout(timeout).unwrap();
                            if fail {
                                assert!(result.unwrap_err().to_string().contains("injected"));
                            } else {
                                assert_eq!(result.unwrap(), [1.; 1024]);
                            }
                        }
                    });
                }
            }
        }

        #[test]
        fn delayed_status_resumes_a_chain_without_recursion() {
            let mut first = GpuEval::new();
            let (_, mut status) = first.reserve(&vec![]);
            first.shared.exposed(0);
            for _ in 0..4096 {
                let mut next = GpuEval::new();
                let (_, output) = next.reserve(&vec![]);
                next.shared.exposed(0);
                next.shared.complete(0, Ok(()), vec![status]);
                status = output;
            }
            assert!(status.lock().unwrap().result.is_none());
            first
                .shared
                .complete(0, Err(Error::Backend("injected".into())), vec![]);
            assert!(matches!(status.lock().unwrap().result, Some(Err(_))));
        }

        #[test]
        fn status_is_independent_of_exposure() {
            for fail in [false, true] {
                for reader_first in [false, true] {
                    for _ in 0..100 {
                        let mut producer = GpuEval::new();
                        let mut reader = GpuEval::new();
                        let (_, status) = producer.reserve(&vec![]);
                        let chunk = vec![pending()];
                        let (_, dependent) = reader.reserve(&chunk);
                        expose(&chunk, &dependent);
                        reader.shared.exposed(0);
                        let result = if fail {
                            Err(Error::Backend("injected".into()))
                        } else {
                            Ok(())
                        };
                        let read = || reader.shared.complete(0, Ok(()), vec![status]);
                        if reader_first {
                            read();
                            assert!(!chunk[0].0.outputs[0].slot.is_set());
                            producer.shared.complete(0, result, vec![]);
                        } else {
                            producer.shared.complete(0, result, vec![]);
                            read();
                        }
                        assert_eq!(chunk[0].0.outputs[0].slot.get().unwrap().is_err(), fail);
                        producer.shared.exposed(0);
                    }
                }
            }
        }

        fn pending() -> (Arc<Node>, Vec<Data>) {
            let x = Array::from(1.0f32);
            let y = crate::ops::imp::negative(&x).unwrap();
            let data = x.out().slot.get().unwrap().clone().unwrap();
            (y.node.clone(), vec![data])
        }

        #[test]
        fn chunks_publish_in_order_and_failures_poison_later_chunks() {
            let shared = Arc::new(Shared::default());
            let nodes: Vec<_> = (0..3).map(|_| pending()).collect();
            for (node, data) in &nodes {
                node.outputs[0].inflight().set(data[0].clone());
            }
            {
                let mut p = shared.state.lock().unwrap();
                for n in &nodes {
                    p.chunks.push(Some(weak(std::slice::from_ref(n))));
                    p.results.push(None);
                    p.exposed.push(true);
                    p.statuses.push(ChunkStatus::default());
                }
            }
            let slot = |i: usize| nodes[i].0.outputs[0].slot.get().map(|r| r.is_ok());
            // Completion handlers may run out of order: nothing is published before chunk 0.
            shared.complete(1, Ok(()), vec![]);
            assert_eq!((slot(0), slot(1)), (None, None));
            shared.complete(0, Err(Error::Backend("injected".into())), vec![]);
            assert_eq!(
                (slot(0), slot(1), slot(2)),
                (Some(false), Some(false), None)
            );
            // A later chunk that succeeded still derives from failed work.
            shared.complete(2, Ok(()), vec![]);
            assert_eq!(slot(2), Some(false));
            let Some(Err(err)) = nodes[2].0.outputs[0].slot.get() else {
                panic!("chunk 2 must fail");
            };
            assert!(err.to_string().contains("injected"), "{err}");
        }
    }
}
