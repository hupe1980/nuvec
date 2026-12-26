//! Kernels on their way to the stream. A launch costs the host about 2.4 µs, and 0.3 µs as a
//! node of a CUDA graph that ran before. So launches wait in a queue and start together: as a
//! graph if the same kernels ran in the same order before, with the arguments that changed, and
//! one by one otherwise. A model repeats its kernels with every token.
//!
//! In a graph a kernel waits only for those whose memory it needs: that wrote what it reads or
//! writes, or read what it writes. The rest of the graph may run beside it.
//!
//! Submissions are numbered. A block remembers the last that wrote it, and each evaluation ends
//! with a fence, so that a read waits for its producer and not for the work after it.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::ffi::c_void;
use std::hash::{BuildHasherDefault, Hasher};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use super::error::{CudaError, Result};
use super::sys::{self, Driver};
use crate::cuda_bounds::Use;

/// Launches that start the GPU after a wait, and the most in one graph: the bits of a [`Set`].
/// The queue doubles in between.
const FIRST: usize = 8;
const MOST: usize = 128;
/// Launches of the queue, one bit each.
type Set = u128;
/// Fewer launches than this are not worth a graph.
const FEWEST: usize = 3;
/// Orders of kernels that are remembered.
const KNOWN: usize = 256;
/// Evaluations whose end is remembered.
const FENCES: usize = 8;

/// A kernel, its threads per block, and the launches before it that it waits for.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Kernel {
    entry: usize,
    block: u32,
    after: Set,
}

/// A block of device memory.
#[derive(Default)]
struct Block {
    size: usize,
    /// The last submission that wrote it.
    written: u64,
    /// The turn of the queue that the next two are about.
    turn: u64,
    /// The last launch that writes it, and those that read it since.
    writer: Set,
    readers: Set,
}

/// Blocks start at multiples of 8 at least. A large kernel looks up a hundred of them.
#[derive(Default)]
struct AddressHasher(u64);

impl Hasher for AddressHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        bytes.iter().for_each(|&b| self.write_u64(b.into()));
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0 ^ n)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .rotate_left(26);
    }
}

/// Who used the memory of the launches that wait in the queue.
struct Order {
    /// Every block of device memory, by its start.
    blocks: HashMap<sys::CUdeviceptr, Block, BuildHasherDefault<AddressHasher>>,
    /// The starts in order, for addresses within a block.
    starts: BTreeSet<sys::CUdeviceptr>,
    /// Goes up whenever the queue starts its launches.
    turn: u64,
    /// Each launch with all that it waits for, directly or not.
    reach: Vec<Set>,
}

impl Default for Order {
    fn default() -> Self {
        Self {
            blocks: HashMap::default(),
            starts: BTreeSet::new(),
            turn: 1,
            reach: Vec::new(),
        }
    }
}

impl Order {
    fn insert(&mut self, start: sys::CUdeviceptr, size: usize) {
        let block = Block {
            size,
            ..Block::default()
        };
        self.blocks.insert(start, block);
        self.starts.insert(start);
    }

    fn remove(&mut self, start: sys::CUdeviceptr) {
        self.blocks.remove(&start);
        self.starts.remove(&start);
    }

    /// The start of the block that holds `address`.
    fn holder(&self, address: u64) -> Option<sys::CUdeviceptr> {
        if self.blocks.contains_key(&address) {
            return Some(address);
        }
        let start = *self.starts.range(..=address).next_back()?;
        (address - start < self.blocks[&start].size as u64).then_some(start)
    }

    /// The launches that submission `number` waits for, given the addresses it reads and writes.
    /// Those that another of them waits for are left out.
    fn next(&mut self, number: u64, addresses: impl Iterator<Item = (u64, Use)>) -> Set {
        let bit = 1 << self.reach.len();
        let mut waits = 0;
        let mut writes = Vec::new();
        // All reads before the writes: a kernel may do both to one block. Address 0 stands for
        // an operand that is not there.
        for (address, of) in addresses.filter(|&(address, _)| address != 0) {
            let Some(start) = self.holder(address) else {
                continue;
            };
            let block = self.blocks.get_mut(&start).expect("a holder is a block");
            if block.turn != self.turn {
                (block.turn, block.writer, block.readers) = (self.turn, 0, 0);
            }
            waits |= block.writer;
            if of == Use::Write {
                waits |= block.readers;
                writes.push(start);
            } else {
                block.readers |= bit;
            }
        }
        for start in writes {
            if let Some(block) = self.blocks.get_mut(&start) {
                (block.writer, block.readers, block.written) = (bit, 0, number);
            }
        }
        // It does not wait for itself where it reads and writes a block.
        waits &= !bit;
        let (mut direct, mut reach) = (0, 0);
        while waits & !reach != 0 {
            let last = (MOST - 1) - (waits & !reach).leading_zeros() as usize;
            direct |= 1 << last;
            reach |= self.reach[last];
        }
        self.reach.push(reach | bit);
        direct
    }

    /// Whether a launch of the queue uses the block at `start`.
    fn uses(&self, start: sys::CUdeviceptr) -> bool {
        let block = self.blocks.get(&start);
        block.is_some_and(|b| b.turn == self.turn)
    }

    fn clear(&mut self) {
        self.turn += 1;
        self.reach.clear();
    }
}

/// What may differ when the same kernels run again.
#[derive(Default)]
struct Work {
    grids: Vec<[u32; 3]>,
    /// The words of all arguments, where each argument starts, and where the arguments and
    /// words of each launch end.
    values: Vec<u64>,
    starts: Vec<usize>,
    ends: Vec<[usize; 2]>,
}

impl Work {
    fn clear(&mut self) {
        self.grids.clear();
        self.values.clear();
        self.starts.clear();
        self.ends.clear();
    }

    /// The arguments and the words of launch `i`.
    fn ranges(&self, i: usize) -> [Range<usize>; 2] {
        let first = i.checked_sub(1).map_or([0; 2], |i| self.ends[i]);
        [0, 1].map(|of| first[of]..self.ends[i][of])
    }

    /// The pointers to the arguments of launch `i`, as the driver takes them.
    fn pointers(&mut self, i: usize) -> Vec<*mut c_void> {
        let [arguments, _] = self.ranges(i);
        let words = self.values.as_mut_ptr();
        let starts = self.starts[arguments].iter();
        starts.map(|&at| words.wrapping_add(at).cast()).collect()
    }

    fn differs(&self, other: &Self, i: usize) -> bool {
        let [_, range] = self.ranges(i);
        self.grids[i] != other.grids[i] || self.values[range.clone()] != other.values[range]
    }
}

/// A sequence of kernels as the driver keeps it, and the arguments it holds.
struct Graph {
    driver: &'static Driver,
    graph: sys::CUgraph,
    exec: sys::CUgraphExec,
    nodes: Vec<sys::CUgraphNode>,
    work: Work,
}

impl Drop for Graph {
    fn drop(&mut self) {
        // A graph that still runs is freed when it completes. The driver refuses null handles,
        // which a failed build leaves.
        // SAFETY: a handle this value owns, or null.
        unsafe { (self.driver.cuGraphExecDestroy)(self.exec) };
        // SAFETY: as above.
        unsafe { (self.driver.cuGraphDestroy)(self.graph) };
    }
}

struct Known {
    /// None until the kernels run a second time.
    graph: Option<Graph>,
    used: u64,
}

#[derive(Default)]
struct State {
    kernels: Vec<Kernel>,
    work: Work,
    order: Order,
    /// Launches at which the queue starts.
    limit: usize,
    known: HashMap<Vec<Kernel>, Known>,
    clock: u64,
    /// Whether the driver refused a graph. Kernels start one by one from then on.
    refused: bool,
    /// Why the first launch failed. Whatever came after it may be missing, so every wait
    /// reports it.
    failed: Option<CudaError>,
    /// Ends of evaluations, oldest first: the submissions so far, and the event after them.
    fences: VecDeque<(u64, sys::CUevent)>,
}

// SAFETY: driver handles that any thread may use once the context is current; the queue's
// lock keeps two threads from using a graph at once.
unsafe impl Send for State {}

pub(crate) struct Queue {
    driver: &'static Driver,
    context: sys::CUcontext,
    stream: sys::CUstream,
    /// Submissions to the stream.
    submitted: AtomicU64,
    state: Mutex<State>,
}

// SAFETY: the context and stream are thread-safe driver objects.
unsafe impl Send for Queue {}
// SAFETY: as above; the rest is behind the lock.
unsafe impl Sync for Queue {}

impl Queue {
    pub(crate) fn new(
        driver: &'static Driver,
        context: sys::CUcontext,
        stream: sys::CUstream,
    ) -> Self {
        let state = Mutex::default();
        Self {
            driver,
            context,
            stream,
            submitted: AtomicU64::new(0),
            state,
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Takes note of a new block of device memory.
    pub(crate) fn owns(&self, block: sys::CUdeviceptr, size: usize) {
        self.lock().order.insert(block, size);
    }

    /// Forgets a block before the driver gets it back. Nothing in the queue may use it.
    pub(crate) fn disowns(&self, block: sys::CUdeviceptr) {
        self.lock().order.remove(block);
    }

    /// Submissions so far.
    pub(crate) fn submitted(&self) -> u64 {
        self.submitted.load(Ordering::Acquire)
    }

    /// [`Queue::flush`] if a launch that waits uses `block`. Other work on the block may go
    /// before the queue otherwise.
    pub(crate) fn flush_uses(&self, block: sys::CUdeviceptr) {
        let mut s = self.lock();
        if s.order.uses(block) {
            self.start(&mut s);
        }
    }

    /// Counts work other than a kernel that wrote `block`, after its submission. Returns its
    /// number.
    pub(crate) fn wrote(&self, block: sys::CUdeviceptr) -> u64 {
        let mut s = self.lock();
        let number = self.submitted.fetch_add(1, Ordering::AcqRel) + 1;
        if let Some(block) = s.order.blocks.get_mut(&block) {
            block.written = number;
        }
        number
    }

    /// The last submission that wrote `block`; 0 for none.
    pub(crate) fn written(&self, block: sys::CUdeviceptr) -> u64 {
        self.lock()
            .order
            .blocks
            .get(&block)
            .map_or(0, |b| b.written)
    }

    /// The first remembered end of an evaluation after submission `number`: the submissions it
    /// covers, and its event.
    pub(crate) fn fence(&self, number: u64) -> Option<(u64, sys::CUevent)> {
        let s = self.lock();
        s.fences.iter().find(|(end, _)| *end >= number).copied()
    }

    /// Adds a kernel with these arguments.
    pub(crate) fn push<'a>(
        &self,
        entry: sys::CUfunction,
        grid: [u32; 3],
        block: u32,
        arguments: impl Iterator<Item = (&'a [u8], Use)>,
    ) {
        let mut s = self.lock();
        let s = &mut *s;
        s.work.grids.push(grid);
        let work = &mut s.work;
        let mut addresses = Vec::new();
        for (argument, of) in arguments {
            let start = work.values.len();
            work.starts.push(start);
            work.values.extend(argument.chunks(8).map(|part| {
                let mut word = [0; 8];
                word[..part.len()].copy_from_slice(part);
                u64::from_ne_bytes(word)
            }));
            if of != Use::Value {
                // One address, or an array of them.
                addresses.extend(work.values[start..].iter().map(|&address| (address, of)));
            }
        }
        work.ends.push([work.starts.len(), work.values.len()]);
        let number = self.submitted.fetch_add(1, Ordering::AcqRel) + 1;
        s.kernels.push(Kernel {
            entry: entry.expose_provenance(),
            block,
            after: s.order.next(number, addresses.into_iter()),
        });
        if s.kernels.len() >= s.limit.max(FIRST) {
            s.limit = (2 * s.kernels.len()).min(MOST);
            self.start(s);
        }
    }

    /// Starts what waits, before other work of the stream. A wait reports failures.
    pub(crate) fn flush(&self) {
        self.start(&mut self.lock());
    }

    /// [`Queue::flush`] before a wait for everything.
    pub(crate) fn finish(&self) {
        let mut s = self.lock();
        self.start(&mut s);
        s.limit = FIRST;
    }

    /// [`Queue::flush`] at the end of an evaluation, with a fence after it.
    pub(crate) fn end(&self) {
        let mut s = self.lock();
        self.start(&mut s);
        s.limit = FIRST;
        let submitted = self.submitted();
        if s.fences.back().map_or(0, |(end, _)| *end) == submitted {
            return;
        }
        if let Err(e) = self.mark(&mut s, submitted) {
            s.failed.get_or_insert(e);
        }
    }

    fn mark(&self, s: &mut State, submitted: u64) -> Result<()> {
        // SAFETY: the context lives as long as the process.
        self.driver.check("cuCtxSetCurrent", unsafe {
            (self.driver.cuCtxSetCurrent)(self.context)
        })?;
        let event = if s.fences.len() < FENCES {
            let mut event = std::ptr::null_mut();
            // SAFETY: an out-parameter, with the context current.
            self.driver.check("cuEventCreate", unsafe {
                (self.driver.cuEventCreate)(&mut event, sys::CU_EVENT_DISABLE_TIMING)
            })?;
            Some(event)
        } else {
            // A thread that still waits for the oldest waits for the new one instead: later work
            // of the same stream.
            s.fences.pop_front().map(|(_, event)| event)
        };
        let Some(event) = event else { return Ok(()) };
        // SAFETY: a live event and the stream of the same context.
        self.driver.check("cuEventRecord", unsafe {
            (self.driver.cuEventRecord)(event, self.stream)
        })?;
        s.fences.push_back((submitted, event));
        Ok(())
    }

    /// The first failure of a launch.
    pub(crate) fn failure(&self) -> Result<()> {
        self.lock().failed.clone().map_or(Ok(()), Err)
    }

    fn start(&self, s: &mut State) {
        if s.kernels.is_empty() {
            return;
        }
        if let Err(e) = self.launch(s) {
            s.failed.get_or_insert(e);
        }
        s.kernels.clear();
        s.work.clear();
        s.order.clear();
    }

    fn launch(&self, s: &mut State) -> Result<()> {
        // SAFETY: the context lives as long as the process.
        self.driver.check("cuCtxSetCurrent", unsafe {
            (self.driver.cuCtxSetCurrent)(self.context)
        })?;
        if s.refused || s.kernels.len() < FEWEST {
            return self.one_by_one(s);
        }
        s.clock += 1;
        if let Some(known) = s.known.get_mut(&s.kernels) {
            known.used = s.clock;
            let ready = match &mut known.graph {
                Some(graph) => self.update(graph, &s.kernels, &mut s.work),
                None => self
                    .build(&s.kernels, &mut s.work)
                    .map(|graph| known.graph = Some(graph)),
            };
            let Some(graph) = known.graph.as_ref().filter(|_| ready.is_ok()) else {
                // Nothing has started, and the arguments are still in the queue.
                s.refused = true;
                s.known.clear();
                return self.one_by_one(s);
            };
            // SAFETY: a live graph, which the lock keeps from other threads. Its pointers are
            // managed allocations: a freed block returns to the pool, which the driver gets
            // back only after a wait.
            return self.driver.check("cuGraphLaunch", unsafe {
                (self.driver.cuGraphLaunch)(graph.exec, self.stream)
            });
        }
        if s.known.len() >= KNOWN
            && let Some(oldest) = s.known.iter().min_by_key(|(_, k)| k.used)
        {
            let oldest = oldest.0.clone();
            s.known.remove(&oldest);
        }
        let first = Known {
            graph: None,
            used: s.clock,
        };
        s.known.insert(s.kernels.clone(), first);
        self.one_by_one(s)
    }

    fn one_by_one(&self, s: &mut State) -> Result<()> {
        for (i, kernel) in s.kernels.iter().enumerate() {
            let [x, y, z] = s.work.grids[i];
            let mut arguments = s.work.pointers(i);
            // SAFETY: a function of a module that stays loaded, and pointers to values of its
            // parameters, which the driver copies. The device pointers among them are managed
            // allocations, as for a graph.
            let r = unsafe {
                (self.driver.cuLaunchKernel)(
                    std::ptr::with_exposed_provenance_mut(kernel.entry),
                    x,
                    y,
                    z,
                    kernel.block,
                    1,
                    1,
                    0,
                    self.stream,
                    arguments.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            self.driver.check("cuLaunchKernel", r)?;
        }
        Ok(())
    }

    /// A graph of these kernels. It takes over the arguments if it succeeds.
    fn build(&self, kernels: &[Kernel], work: &mut Work) -> Result<Graph> {
        let mut graph = Graph {
            driver: self.driver,
            graph: std::ptr::null_mut(),
            exec: std::ptr::null_mut(),
            nodes: Vec::with_capacity(kernels.len()),
            work: Work::default(),
        };
        // SAFETY: an out-parameter and the only flags there are.
        self.driver.check("cuGraphCreate", unsafe {
            (self.driver.cuGraphCreate)(&mut graph.graph, 0)
        })?;
        for (i, &kernel) in kernels.iter().enumerate() {
            let mut arguments = work.pointers(i);
            let node = parameters(kernel, work.grids[i], &mut arguments);
            let waits = (0..i).filter(|&j| kernel.after >> j & 1 == 1);
            let before: Vec<_> = waits.map(|j| graph.nodes[j]).collect();
            let mut added = std::ptr::null_mut();
            // SAFETY: a graph of this value, nodes of it as the dependencies, and parameters
            // that the driver copies.
            self.driver.check("cuGraphAddKernelNode", unsafe {
                (self.driver.cuGraphAddKernelNode_v2)(
                    &mut added,
                    graph.graph,
                    before.as_ptr(),
                    before.len(),
                    &node,
                )
            })?;
            graph.nodes.push(added);
        }
        // SAFETY: an out-parameter and the graph just built.
        self.driver.check("cuGraphInstantiate", unsafe {
            (self.driver.cuGraphInstantiateWithFlags)(&mut graph.exec, graph.graph, 0)
        })?;
        graph.work = std::mem::take(work);
        Ok(graph)
    }

    /// Gives `graph` the arguments in `work`. Runs of it that have started keep their own.
    fn update(&self, graph: &mut Graph, kernels: &[Kernel], work: &mut Work) -> Result<()> {
        for (i, &kernel) in kernels.iter().enumerate() {
            if !work.differs(&graph.work, i) {
                continue;
            }
            let mut arguments = work.pointers(i);
            let node = parameters(kernel, work.grids[i], &mut arguments);
            // SAFETY: a node of the graph this one was made from, with the same kernel, and
            // parameters that the driver copies.
            let r = unsafe {
                (self.driver.cuGraphExecKernelNodeSetParams_v2)(graph.exec, graph.nodes[i], &node)
            };
            self.driver.check("cuGraphExecKernelNodeSetParams", r)?;
        }
        std::mem::swap(&mut graph.work, work);
        Ok(())
    }
}

fn parameters(
    kernel: Kernel,
    [x, y, z]: [u32; 3],
    arguments: &mut [*mut c_void],
) -> sys::CUDA_KERNEL_NODE_PARAMS {
    sys::CUDA_KERNEL_NODE_PARAMS {
        func: std::ptr::with_exposed_provenance_mut(kernel.entry),
        gridDimX: x,
        gridDimY: y,
        gridDimZ: z,
        blockDimX: kernel.block,
        blockDimY: 1,
        blockDimZ: 1,
        sharedMemBytes: 0,
        kernelParams: arguments.as_mut_ptr(),
        extra: std::ptr::null_mut(),
        kern: std::ptr::null_mut(),
        ctx: std::ptr::null_mut(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launches_wait_for_the_memory_they_need() {
        use Use::{Read, Write};
        let mut order = Order::default();
        for start in [100, 200, 300, 400] {
            order.insert(start, 50);
        }
        let mut next = |uses: &[(u64, Use)]| order.next(1, uses.iter().copied());
        assert_eq!(next(&[(100, Write), (400, Read)]), 0);
        // Another part of a block counts as the block; an address outside of all is none.
        assert_eq!(next(&[(200, Write), (149, Read), (150, Read)]), 0b1);
        assert_eq!(next(&[(300, Write), (400, Read)]), 0);
        // The first launch is left out, as the second waits for it.
        assert_eq!(next(&[(320, Write), (100, Read), (249, Read)]), 0b110);
        // A block in new use waits for the readers of its old content, and for its writer.
        assert_eq!(next(&[(400, Write)]), 0b101);
        assert_eq!(next(&[(210, Write)]), 0b1000);
        // In place.
        assert_eq!(next(&[(200, Read), (200, Write)]), 0b10_0000);
        assert_eq!(next(&[(200, Read)]), 0b100_0000);
        order.clear();
        assert_eq!(order.next(2, [(200, Read)].into_iter()), 0);
        // A read leaves a block's last writer as it was.
        assert_eq!(order.blocks[&200].written, 1);
        assert!(order.uses(200) && !order.uses(100));
        // The last bit of a set.
        order.clear();
        for i in 0..MOST {
            let after = order.next(3, [(100, Write)].into_iter());
            assert_eq!(after, i.checked_sub(1).map_or(0, |i| 1 << i));
        }
    }
}
