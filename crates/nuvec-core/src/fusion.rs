//! Fusion at evaluation: chains of pending element-wise operations run as one kernel, whether
//! or not the program compiles them.

use std::collections::{BinaryHeap, HashMap};
use std::sync::{Arc, Mutex, PoisonError};

use smallvec::SmallVec;

use crate::array::{Node, NodeMap, State};
use crate::device::StreamGuard;
use crate::fused::{Fused, FusedRef};
use crate::primitive::Primitive;
use crate::{Array, DType};

/// The most operations of a kernel.
const MAX_STEPS: usize = 32;
/// The most arrays a kernel reads.
const MAX_INPUTS: usize = 16;
/// How often a chain runs operation by operation before it gets a kernel of its own, whose
/// compilation takes longer than many launches.
const SEEN: u32 = 2;

/// Whether the chain `id` came up often enough for its own kernel.
pub(crate) fn recurs(id: u64) -> bool {
    static COUNTS: Mutex<Option<HashMap<u64, u32>>> = Mutex::new(None);
    let mut counts = COUNTS.lock().unwrap_or_else(PoisonError::into_inner);
    let count = counts.get_or_insert_default().entry(id).or_default();
    *count = count.saturating_add(1);
    *count > SEEN
}

/// What the pass needs of a node.
struct Info {
    /// The element-wise operations it computes, if a kernel can hold them.
    steps: usize,
    /// Repeats one element.
    repeats: bool,
    /// The positions of its pending inputs.
    inputs: SmallVec<[usize; 3]>,
    /// The operands that refer to it.
    uses: usize,
}

/// `order` (inputs before consumers) with chains of element-wise nodes fused: their last node
/// takes over the computation and the others drop out. A node joins its consumers if no other
/// handle to it exists, so nobody can ask for its value. `own` decides whether a chain, by its
/// identity, gets a kernel.
///
/// An operation on single elements also joins through a broadcast: then it runs once per
/// element of the result. A compiled kernel joins with its operations.
pub(crate) fn fuse(order: Vec<Arc<Node>>, own: impl Fn(u64) -> bool) -> Vec<Arc<Node>> {
    let mut at: NodeMap<*const Node, usize> = NodeMap::default();
    let mut infos: Vec<Info> = Vec::with_capacity(order.len());
    for (i, node) in order.iter().enumerate() {
        at.insert(Arc::as_ptr(node), i);
        let mut info = Info {
            steps: 0,
            repeats: false,
            inputs: SmallVec::new(),
            uses: 0,
        };
        if let State::Pending { primitive, inputs } = &*node.lock() {
            // A transform still needs the graph of its tracers.
            let plain = node.outputs.len() == 1 && node.trace.is_none() && !node.failed;
            let dtypes: SmallVec<[DType; 3]> = inputs.iter().map(Array::dtype).collect();
            let here = |x: &Array| x.node.stream.device == node.stream.device;
            if plain && inputs.iter().all(here) {
                info.steps = match primitive {
                    Primitive::Compiled(f) if f.parts().is_some() => f.len(),
                    _ => usize::from(Fused::supports(primitive, &dtypes)),
                };
            }
            info.repeats =
                plain && matches!(primitive, Primitive::Broadcast(_)) && inputs[0].size() == 1;
            for x in inputs {
                if let Some(&j) = at.get(&Arc::as_ptr(&x.node)) {
                    info.inputs.push(j);
                    infos[j].uses += 1;
                }
            }
        }
        infos.push(info);
    }
    // Only its consumers and `order` hold it.
    let private = |j: usize| Arc::strong_count(&order[j]) == infos[j].uses + 1;
    let mut taken = vec![false; order.len()];
    let mut replaced: NodeMap<usize, Vec<Arc<Node>>> = NodeMap::default();
    for root in (0..order.len()).rev() {
        if taken[root] || infos[root].steps == 0 {
            continue;
        }
        // The members by position, and how many operands of the group refer to a node.
        let mut members: Vec<usize> = vec![root];
        let mut steps = infos[root].steps;
        let mut views: Vec<usize> = Vec::new();
        let mut uses: NodeMap<usize, usize> = NodeMap::default();
        // Highest first: a node is decided after everything that could consume it.
        let mut candidates: BinaryHeap<usize> = BinaryHeap::new();
        let mut visit = |j: usize, candidates: &mut BinaryHeap<usize>| {
            for &i in &infos[j].inputs {
                *uses.entry(i).or_default() += 1;
                if uses[&i] == infos[i].uses {
                    candidates.push(i);
                }
            }
        };
        visit(root, &mut candidates);
        while let Some(j) = candidates.pop() {
            if taken[j] || !private(j) || steps + infos[j].steps > MAX_STEPS {
                continue;
            }
            if infos[j].steps > 0 {
                steps += infos[j].steps;
                members.push(j);
                visit(j, &mut candidates);
            } else if infos[j].repeats
                && let [i] = infos[j].inputs[..]
                && infos[i].steps > 0
                && private(i)
            {
                views.push(j);
                visit(j, &mut candidates);
            }
        }
        if members.len() < 2 {
            continue;
        }
        members.sort_unstable();
        views.retain(|&j| members.contains(&infos[j].inputs[0]));
        let Some((id, primitive, inputs)) = build(&order, &members, &views, &at) else {
            continue;
        };
        for &j in &members {
            taken[j] = true;
        }
        if !own(id) {
            continue;
        }
        let fused = State::Pending {
            primitive,
            inputs: inputs.iter().cloned().collect(),
        };
        let mut state = order[root].lock();
        if !matches!(*state, State::Pending { .. }) {
            taken[root] = false;
            continue; // another thread runs it
        }
        let old = std::mem::replace(&mut *state, fused);
        drop(state);
        drop(old);
        // Views of single elements, made here.
        let new = inputs.iter().map(|x| x.node.clone());
        let mut run: Vec<_> = new
            .filter(|n| {
                !at.contains_key(&Arc::as_ptr(n)) && matches!(*n.lock(), State::Pending { .. })
            })
            .collect();
        run.push(order[root].clone());
        replaced.insert(root, run);
        for &j in members.iter().filter(|&&j| j != root) {
            replaced.insert(j, Vec::new());
        }
        for j in views {
            replaced.insert(j, Vec::new());
        }
    }
    if replaced.is_empty() {
        return order;
    }
    let nodes = order.into_iter().enumerate();
    nodes
        .flat_map(|(i, node)| replaced.remove(&i).unwrap_or_else(|| vec![node]))
        .collect()
}

/// The fused operation of `members` with its identity and inputs, if a kernel can hold it.
fn build(
    order: &[Arc<Node>],
    members: &[usize],
    views: &[usize],
    at: &NodeMap<*const Node, usize>,
) -> Option<(u64, Primitive, Vec<Array>)> {
    let root = &order[*members.last()?];
    let shape = &root.outputs[0].shape;
    let _stream = StreamGuard::set(root.stream);
    let mut position: NodeMap<usize, usize> = NodeMap::default();
    let mut steps = Vec::with_capacity(members.len());
    let mut constants = Vec::new();
    let mut inputs: Vec<Array> = Vec::new();
    // Inputs by array, and whether each is repeated here.
    let mut known: Vec<((*const Node, u32), bool)> = Vec::new();
    for &j in members {
        // Single elements repeat to the shape of the result.
        let one = order[j].outputs[0].shape != *shape;
        let State::Pending {
            primitive,
            inputs: operands,
        } = &*order[j].lock()
        else {
            return None;
        };
        let mut args = Vec::with_capacity(operands.len());
        for x in operands {
            let mut from = at.get(&Arc::as_ptr(&x.node)).copied();
            // Through the broadcast to the member behind it.
            if let Some(view) = from.filter(|i| views.contains(i)) {
                let State::Pending { inputs, .. } = &*order[view].lock() else {
                    return None;
                };
                from = at.get(&Arc::as_ptr(&inputs[0].node)).copied();
            }
            if let Some(&p) = from.and_then(|i| position.get(&i)) {
                args.push(FusedRef::Step(p));
                continue;
            }
            let key = ((Arc::as_ptr(&x.node), x.output), one);
            let i = match known.iter().position(|k| *k == key) {
                Some(i) => i,
                None => {
                    known.push(key);
                    inputs.push(if one {
                        crate::ops::imp::broadcast_to(x, shape).ok()?
                    } else {
                        x.clone()
                    });
                    inputs.len() - 1
                }
            };
            args.push(FusedRef::Input(i));
        }
        let Primitive::Compiled(inner) = primitive else {
            position.insert(j, steps.len());
            steps.push((primitive.clone(), args));
            continue;
        };
        let (literals, inner, output) = inner.parts()?;
        let (before, first) = (constants.len(), steps.len());
        constants.extend_from_slice(literals);
        for (primitive, operands) in inner {
            let place = |r: &FusedRef| match *r {
                FusedRef::Input(i) => args[i],
                FusedRef::Step(s) => FusedRef::Step(first + s),
                FusedRef::Constant(c) => FusedRef::Constant(before + c),
            };
            steps.push((primitive.clone(), operands.iter().map(place).collect()));
        }
        position.insert(j, first + output);
    }
    if inputs.is_empty() || inputs.len() > MAX_INPUTS {
        return None;
    }
    let dtypes: Vec<DType> = inputs.iter().map(Array::dtype).collect();
    let result = position[members.last()?];
    let fused = Fused::with_constants(&dtypes, &constants, steps, &[result]).ok()?;
    Some((fused.id(), Primitive::Compiled(fused), inputs))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::{run, topological_order};
    use crate::primitive::BinaryOp;
    use crate::{Device, Stream, ops};

    /// The kernels that evaluating `outputs` runs, all chains fused.
    fn kernels(outputs: &[Array]) -> Vec<&'static str> {
        let order = fuse(topological_order(outputs), |_| true);
        let mut names = Vec::new();
        for node in &order {
            if let State::Pending { primitive, .. } = &*node.lock()
                && !matches!(
                    primitive,
                    Primitive::Broadcast(_) | Primitive::Reshape(_) | Primitive::Squeeze(_)
                )
            {
                names.push(primitive.name());
            }
        }
        let _ = run(order).flush();
        names
    }

    fn data(n: i32, from: f32) -> Array {
        let values: Vec<f32> = (0..n).map(|i| from + i as f32 / 8.0).collect();
        Array::from_slice(&values, [n]).check().unwrap()
    }

    #[test]
    fn chains_fuse_and_keep_their_bits() {
        let _stream = StreamGuard::set(Stream::default_for(Device::cpu()));
        let (x, y) = (data(24, 0.5), data(24, -1.0));
        // A diamond, a cast, one element that is computed and repeated, and a sum on top.
        let build = || {
            let a = &x * &y;
            let scale = (Array::from(3.0f32) + 0.25).exp();
            let b = (&a + &a.exp()) * &scale;
            let c = b.astype(DType::BF16).astype(DType::F32).maximum(0.0);
            [&c.sum(0) * 2.0, c.reshape([4, 6]).tanh()]
        };
        let plain = build().map(|a| a.to_vec::<f32>().unwrap());
        let fused = build();
        // The chain ends at the operand of both the sum and the reshape.
        assert_eq!(
            kernels(&fused),
            ["compiled", "sum", "tanh", "multiply"],
            "chains"
        );
        for (a, want) in fused.iter().zip(plain) {
            assert_eq!(a.to_vec::<f32>().unwrap(), want);
        }
    }

    #[test]
    fn compiled_kernels_join() {
        let _stream = StreamGuard::set(Stream::default_for(Device::cpu()));
        let (x, y) = (data(8, -0.5), data(8, 0.25));
        // `min(x, limit) · −limit + 0.5`, compiled for a limit that two operands share.
        let half = (DType::F32, u64::from(0.5f32.to_bits()));
        let steps = vec![
            (
                Primitive::Binary(BinaryOp::Minimum),
                vec![FusedRef::Input(0), FusedRef::Input(1)],
            ),
            (
                Primitive::Binary(BinaryOp::Multiply),
                vec![FusedRef::Step(0), FusedRef::Input(2)],
            ),
            (
                Primitive::Binary(BinaryOp::Add),
                vec![FusedRef::Step(1), FusedRef::Constant(0)],
            ),
        ];
        let inner = Fused::with_constants(&[DType::F32; 3], &[half], steps, &[2]).unwrap();
        let build = || {
            let limit = Array::from(0.25f32).sqrt();
            let repeat = |a: &Array| ops::broadcast_to(a, [8]);
            let operands = vec![&x + &y, repeat(&limit), repeat(&limit.negative())];
            drop(limit);
            let z = Array::from_op(Primitive::Compiled(inner.clone()), operands).unwrap();
            &z[0] * &y
        };
        let want: Vec<f32> = build().to_vec().unwrap();
        let fused = build();
        assert_eq!(kernels(std::slice::from_ref(&fused)), ["compiled"]);
        assert_eq!(fused.to_vec::<f32>().unwrap(), want);
        for (i, w) in want.iter().enumerate() {
            let (x, y) = (i as f32 / 8. - 0.5, i as f32 / 8. + 0.25);
            assert_eq!(*w, ((x + y).min(0.5) * -0.5 + 0.5) * y);
        }
    }

    #[test]
    fn values_that_someone_holds_are_computed() {
        let _stream = StreamGuard::set(Stream::default_for(Device::cpu()));
        let x = data(8, 1.0);
        let held = x.exp();
        let y = &held.sin() + 1.0;
        assert_eq!(kernels(std::slice::from_ref(&y)), ["exp", "compiled"]);
        assert!(held.is_evaluated());
        // Both outputs are asked for.
        let a = x.sin();
        let b = a.exp();
        assert_eq!(kernels(&[a.clone(), b.clone()]), ["sin", "exp"]);
        // Two consumers that do not meet.
        let c = x.cos();
        let outputs = [c.exp(), c.sum(0)];
        drop(c);
        assert_eq!(kernels(&outputs).len(), 3);
    }

    #[test]
    fn gradients_pass_through() {
        let _stream = StreamGuard::set(Stream::default_for(Device::cpu()));
        let g = crate::grad(|x: &Array| {
            let y = (x.exp() * 2.0).sin();
            assert!(!kernels(std::slice::from_ref(&y)).contains(&"compiled"));
            y.sum(0)
        });
        let x = data(4, 0.0);
        let want: Vec<f32> = (0..4)
            .map(|i| {
                let e = 2.0 * (i as f32 / 8.0).exp();
                e.cos() * e
            })
            .collect();
        for (a, b) in g(&x).unwrap().to_vec::<f32>().unwrap().iter().zip(want) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn a_kernel_comes_with_the_third_use() {
        let id = 0x5eed_u64;
        assert_eq!([0; 4].map(|_| recurs(id)), [false, false, true, true]);
    }

    #[test]
    fn long_chains_split() {
        let _stream = StreamGuard::set(Stream::default_for(Device::cpu()));
        let x = data(8, 0.0);
        let y = (0..70).fold(x.clone(), |a, _| ops::add(&a, &x));
        let names = kernels(std::slice::from_ref(&y));
        assert_eq!(names, ["compiled"; 3]);
        assert_eq!(y.to_vec::<f32>().unwrap()[1], 71.0 / 8.0);
    }
}
