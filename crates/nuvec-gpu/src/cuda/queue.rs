//! Kernels on their way to the stream. A launch costs the host about 2.4 µs, and 0.3 µs as a
//! node of a CUDA graph that ran before. So launches wait in a queue and start together: as a
//! graph if the same kernels ran in the same order before, with the arguments that changed, and
//! one by one otherwise. A model repeats its kernels with every token.
//!
//! In a graph a kernel waits only for those whose memory it needs: that wrote what it reads or
//! writes, or read what it writes. The rest of the graph may run beside it.

use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::ops::Range;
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

/// A kernel, its threads per block, and the launches before it that it waits for.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Kernel {
    entry: usize,
    block: u32,
    after: Set,
}

/// Who used the memory of the launches that wait in the queue.
#[derive(Default)]
struct Order {
    /// The start and size of every block of device memory.
    blocks: BTreeMap<sys::CUdeviceptr, usize>,
    /// The last writer of a block, and its readers since.
    used: HashMap<sys::CUdeviceptr, [Set; 2]>,
    /// Each launch with all that it waits for, directly or not.
    reach: Vec<Set>,
}

impl Order {
    /// The block that holds `address`.
    fn block(&self, address: u64) -> Option<sys::CUdeviceptr> {
        let (&start, &size) = self.blocks.range(..=address).next_back()?;
        (address - start < size as u64).then_some(start)
    }

    /// The launches that the next one waits for, given the addresses it reads and writes. Those
    /// that another of them waits for are left out.
    fn next(&mut self, addresses: impl Iterator<Item = (u64, Use)>) -> Set {
        let bit = 1 << self.reach.len();
        let mut waits = 0;
        // All reads before the writes: a kernel may do both to one block.
        let mut touched: Vec<_> = addresses
            .filter_map(|(address, of)| Some((self.block(address)?, of == Use::Write)))
            .collect();
        touched.sort_unstable_by_key(|&(_, writes)| writes);
        for &(block, writes) in &touched {
            let [writer, readers] = self.used.entry(block).or_default();
            waits |= *writer | if writes { *readers } else { 0 };
        }
        for (block, writes) in touched {
            let [writer, readers] = self.used.entry(block).or_default();
            if writes {
                (*writer, *readers) = (bit, 0);
            } else {
                *readers |= bit;
            }
        }
        let (mut direct, mut reach) = (0, 0);
        while waits & !reach != 0 {
            let last = (MOST - 1) - (waits & !reach).leading_zeros() as usize;
            direct |= 1 << last;
            reach |= self.reach[last];
        }
        self.reach.push(reach | bit);
        direct
    }

    fn clear(&mut self) {
        self.used.clear();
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
    /// Why a launch failed that no wait has reported yet.
    failed: Option<CudaError>,
}

// SAFETY: driver handles that any thread may use once the context is current; the queue's
// lock keeps two threads from using a graph at once.
unsafe impl Send for State {}

pub(crate) struct Queue {
    driver: &'static Driver,
    context: sys::CUcontext,
    stream: sys::CUstream,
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
            state,
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Takes note of a new block of device memory.
    pub(crate) fn owns(&self, block: sys::CUdeviceptr, size: usize) {
        self.lock().order.blocks.insert(block, size);
    }

    /// Forgets a block before the driver gets it back. Nothing in the queue may use it.
    pub(crate) fn disowns(&self, block: sys::CUdeviceptr) {
        self.lock().order.blocks.remove(&block);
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
            work.starts.push(work.values.len());
            work.values.extend(argument.chunks(8).map(|part| {
                let mut word = [0; 8];
                word[..part.len()].copy_from_slice(part);
                u64::from_ne_bytes(word)
            }));
            if of != Use::Value {
                addresses.extend(work.values.last().map(|&address| (address, of)));
            }
        }
        work.ends.push([work.starts.len(), work.values.len()]);
        s.kernels.push(Kernel {
            entry: entry.expose_provenance(),
            block,
            after: s.order.next(addresses.into_iter()),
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

    /// [`Queue::flush`] at the end of an evaluation, or before a wait.
    pub(crate) fn finish(&self) {
        let mut s = self.lock();
        self.start(&mut s);
        s.limit = FIRST;
    }

    /// The failure of a launch, once.
    pub(crate) fn failure(&self) -> Result<()> {
        self.lock().failed.take().map_or(Ok(()), Err)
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
        order
            .blocks
            .extend([(100, 50), (200, 50), (300, 50), (400, 50)]);
        let mut next = |uses: &[(u64, Use)]| order.next(uses.iter().copied());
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
        assert_eq!(order.next([(200, Read)].into_iter()), 0);
        // The last bit of a set.
        order.clear();
        for i in 0..MOST {
            let after = order.next([(100, Write)].into_iter());
            assert_eq!(after, i.checked_sub(1).map_or(0, |i| 1 << i));
        }
    }
}
