//! `x[key]` and `x[key] = v` with MLX's semantics, parsed natively.

use nuvec::graph::{self, SliceArg};
use nuvec::{Array, Category, DType, ScalarOrArray, ScatterReduce, ops};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyEllipsis, PyInt, PyNone, PySlice, PySliceMethods, PyTuple};

use crate::array::PyArr;
use crate::{checked, convert, error};

enum Item<'py> {
    Int(i64),
    Slice(Bound<'py, PySlice>),
    New,
    Ellipsis,
    Array(Array),
}

/// Where an output dimension comes from: a new axis, a sliced input dimension, or an
/// advanced index on input dimension `d` (an integer `k`, or an index array).
#[derive(Clone)]
enum Slot {
    New,
    Dim(usize),
    Adv(usize, Option<Array>, i64),
}

struct Resolved {
    args: Vec<SliceArg>,
    slots: Vec<Slot>,
    arrays: bool,
}

fn parse_one<'py>(k: &Bound<'py, PyAny>, out: &mut Vec<Item<'py>>) -> PyResult<()> {
    if let Ok(s) = k.cast::<PySlice>() {
        out.push(Item::Slice(s.clone()));
    } else if k.is_instance_of::<PyInt>() && !k.is_instance_of::<PyBool>() {
        out.push(Item::Int(k.extract()?));
    } else if k.is_instance_of::<PyNone>() {
        out.push(Item::New);
    } else if k.is_instance_of::<PyEllipsis>() {
        out.push(Item::Ellipsis);
    } else if k.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err(
            "boolean indices are not yet supported",
        ));
    } else {
        let a = if let Ok(a) = k.cast::<PyArr>() {
            a.get().array()
        } else {
            convert::to_array(k, None).map_err(|_| {
                PyValueError::new_err(
                    "Cannot index an array with the given type. Use an int, slice, None, Ellipsis, an integer array or a tuple of these.",
                )
            })?
        };
        match a.dtype().category() {
            Category::Signed | Category::Unsigned => out.push(Item::Array(a)),
            Category::Bool => {
                return Err(PyValueError::new_err(
                    "boolean indices are not yet supported",
                ));
            }
            _ => {
                return Err(PyValueError::new_err(
                    "Arrays used as indices must be of integer type.",
                ));
            }
        }
    }
    Ok(())
}

fn parse<'py>(key: &Bound<'py, PyAny>) -> PyResult<Vec<Item<'py>>> {
    let mut items = Vec::with_capacity(4);
    if let Ok(t) = key.cast::<PyTuple>() {
        for k in t.iter() {
            parse_one(&k, &mut items)?;
        }
    } else {
        parse_one(key, &mut items)?;
    }
    Ok(items)
}

/// A Python slice of a dimension of size `n` as a view argument.
fn slice_arg(s: &Bound<'_, PySlice>, n: i32) -> PyResult<SliceArg> {
    let ix = s.indices(n as isize)?;
    if ix.step == 0 {
        return Err(PyValueError::new_err("slice step cannot be zero"));
    }
    Ok(if ix.slicelength == 0 {
        SliceArg::new(Some(0), Some(0), 1)
    } else {
        let stop = if ix.step < 0 && ix.stop < 0 {
            None
        } else {
            Some(ix.stop)
        };
        SliceArg::new(Some(ix.start), stop, ix.step)
    })
}

fn resolve(items: &[Item<'_>], shape: &[i32]) -> PyResult<Resolved> {
    let ndim = shape.len();
    let mut ellipses = 0;
    let mut consuming = 0;
    for item in items {
        match item {
            Item::Ellipsis => ellipses += 1,
            Item::New => {}
            _ => consuming += 1,
        }
    }
    if ellipses > 1 {
        return Err(PyIndexError::new_err(
            "An index can only have a single ellipsis (\"...\").",
        ));
    }
    if consuming > ndim {
        return Err(PyIndexError::new_err(format!(
            "Too many indices for array with {ndim} dimensions."
        )));
    }
    let mut r = Resolved {
        args: Vec::with_capacity(ndim),
        slots: Vec::with_capacity(items.len() + ndim),
        arrays: false,
    };
    let mut dim = 0usize;
    for item in items {
        match item {
            Item::Ellipsis => {
                for _ in 0..ndim - consuming {
                    r.args.push(SliceArg::full());
                    r.slots.push(Slot::Dim(dim));
                    dim += 1;
                }
            }
            Item::New => r.slots.push(Slot::New),
            Item::Slice(s) => {
                r.args.push(slice_arg(s, shape[dim])?);
                r.slots.push(Slot::Dim(dim));
                dim += 1;
            }
            Item::Int(i) => {
                let n = i64::from(shape[dim]);
                let k = if *i < 0 { i + n } else { *i };
                if !(0..n).contains(&k) {
                    return Err(PyIndexError::new_err(format!(
                        "index {i} is out of bounds for axis {dim} with size {n}"
                    )));
                }
                r.args
                    .push(SliceArg::new(Some(k as isize), Some(k as isize + 1), 1));
                r.slots.push(Slot::Adv(dim, None, k));
                dim += 1;
            }
            Item::Array(a) => {
                r.args.push(SliceArg::full());
                r.slots.push(Slot::Adv(dim, Some(a.clone()), 0));
                r.arrays = true;
                dim += 1;
            }
        }
    }
    while dim < ndim {
        r.args.push(SliceArg::full());
        r.slots.push(Slot::Dim(dim));
        dim += 1;
    }
    Ok(r)
}

fn is_full(arg: &SliceArg, n: i32) -> bool {
    arg.step == 1 && arg.start.is_none_or(|s| s == 0) && arg.stop.is_none_or(|e| e >= n as isize)
}

/// The basic index `r` of `a`: one view, reshaped to drop integer positions and insert new
/// axes.
fn basic(a: &Array, r: &Resolved) -> PyResult<Array> {
    let shape = a.shape();
    let whole = r.args.iter().zip(shape).all(|(arg, &n)| is_full(arg, n));
    let view = if whole {
        a.clone()
    } else {
        graph::slice(a, &r.args).map_err(error)?
    };
    let sliced = view.shape();
    let out: Vec<i32> = r
        .slots
        .iter()
        .filter_map(|s| match s {
            Slot::New => Some(1),
            Slot::Dim(d) => Some(sliced[*d]),
            Slot::Adv(..) => None,
        })
        .collect();
    Ok(if out.as_slice() == sliced {
        view
    } else {
        ops::reshape(&view, out)
    })
}

fn broadcast(op: &'static str, a: &[usize], b: &[usize]) -> PyResult<Vec<usize>> {
    graph::broadcast_shapes(op, a, b).map_err(error)
}

/// MLX's advanced indexing: the index arrays (and integers) broadcast together; their
/// dimensions replace the indexed axes where those are adjacent, else they come first.
/// Lowered to one `take` over the indexed axes flattened.
fn advanced(a: &Array, r: &Resolved) -> PyResult<Array> {
    let mut args = r.args.clone();
    for slot in &r.slots {
        if let Slot::Adv(d, None, _) = slot {
            args[*d] = SliceArg::full();
        }
    }
    let v = graph::slice(a, &args).map_err(error)?;
    let vdims: Vec<usize> = v.shape().iter().map(|&d| d as usize).collect();
    let mut adv: Vec<(usize, Array)> = Vec::new();
    for slot in &r.slots {
        if let Slot::Adv(d, idx, k) = slot {
            let n = vdims[*d] as i64;
            let idx = match idx {
                Some(idx) => {
                    let idx = idx.astype(DType::I64);
                    let wrapped = ops::where_(ops::less(&idx, 0), ops::add(&idx, n), &idx);
                    ops::minimum(ops::maximum(&wrapped, 0), (n - 1).max(0))
                }
                None => Array::from(*k),
            };
            adv.push((*d, idx));
        }
    }
    let mut bshape: Vec<usize> = Vec::new();
    for (_, idx) in &adv {
        let dims: Vec<usize> = idx.shape().iter().map(|&d| d as usize).collect();
        bshape = broadcast("index", &bshape, &dims)?;
    }
    let sizes: Vec<usize> = adv.iter().map(|&(d, _)| vdims[d]).collect();
    let total: usize = sizes.iter().product();
    let mut linear: Option<Array> = None;
    let mut stride = 1i64;
    for ((_, idx), &n) in adv.iter().zip(&sizes).rev() {
        let term = ops::multiply(idx, stride);
        linear = Some(match linear {
            None => term,
            Some(l) => ops::add(&l, &term),
        });
        stride *= n as i64;
    }
    let bshape_i: Vec<i32> = bshape.iter().map(|&d| d as i32).collect();
    let index_dtype = if total <= i32::MAX as usize {
        DType::I32
    } else {
        DType::I64
    };
    let linear =
        ops::broadcast_to(&linear.expect("an index array"), bshape_i.clone()).astype(index_dtype);
    let adv_dims: Vec<usize> = adv.iter().map(|(d, _)| *d).collect();
    let rest: Vec<usize> = (0..vdims.len()).filter(|d| !adv_dims.contains(d)).collect();
    let perm: Vec<i32> = adv_dims.iter().chain(&rest).map(|&d| d as i32).collect();
    let vt = ops::transpose(&v, perm);
    let mut flat: Vec<i32> = vec![total as i32];
    flat.extend(rest.iter().map(|&d| vdims[d] as i32));
    let vf = ops::reshape(&vt, flat);
    let out = checked(ops::take(&vf, &linear, 0))?;
    // `out` is [bshape..., rest...]; arrange it as MLX places the dimensions.
    let nb = bshape.len();
    let adv_positions: Vec<usize> = r
        .slots
        .iter()
        .enumerate()
        .filter(|(_, s)| matches!(s, Slot::Adv(..)))
        .map(|(i, _)| i)
        .collect();
    let adjacent = adv_positions.windows(2).all(|w| w[1] == w[0] + 1);
    let odims = out.shape().to_vec();
    let mut order: Vec<i32> = Vec::with_capacity(odims.len());
    let mut shape: Vec<i32> = Vec::new();
    let mut next_rest = nb;
    let mut placed = !adjacent;
    if !adjacent {
        order.extend(0..nb as i32);
        shape.extend_from_slice(&bshape_i);
    }
    for slot in &r.slots {
        match slot {
            Slot::New => shape.push(1),
            Slot::Dim(_) => {
                order.push(next_rest as i32);
                shape.push(odims[next_rest]);
                next_rest += 1;
            }
            Slot::Adv(..) => {
                if !placed {
                    order.extend(0..nb as i32);
                    shape.extend_from_slice(&bshape_i);
                    placed = true;
                }
            }
        }
    }
    let identity = order.iter().enumerate().all(|(i, &o)| i as i32 == o);
    let arranged = if identity {
        out
    } else {
        ops::transpose(&out, order)
    };
    Ok(if arranged.shape() == shape.as_slice() {
        arranged
    } else {
        ops::reshape(&arranged, shape)
    })
}

fn index_with(a: &Array, items: &[Item<'_>]) -> PyResult<Array> {
    let r = resolve(items, a.shape())?;
    if r.arrays {
        advanced(a, &r)
    } else {
        basic(a, &r)
    }
}

/// `a[key]`.
pub(crate) fn get(a: &Array, key: &Bound<'_, PyAny>) -> PyResult<Array> {
    // The common single slice, without building the item list.
    if let Ok(s) = key.cast::<PySlice>() {
        let Some(&n) = a.shape().first() else {
            return Err(PyIndexError::new_err(
                "Too many indices for array with 0 dimensions.",
            ));
        };
        let arg = slice_arg(s, n)?;
        if is_full(&arg, n) {
            return Ok(a.clone());
        }
        let mut args = vec![arg];
        args.resize(a.ndim(), SliceArg::full());
        return graph::slice(a, &args).map_err(error);
    }
    // A single integer array gathers along the first axis.
    if let Ok(i) = key.cast::<crate::array::PyArr>() {
        let idx = i.get().array();
        if a.ndim() > 0
            && matches!(
                idx.dtype().category(),
                Category::Signed | Category::Unsigned
            )
        {
            return Ok(ops::take(a, &idx, 0));
        }
    }
    index_with(a, &parse(key)?)
}

/// The update of `x.at[key]`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Update {
    Set,
    Add,
    Subtract,
    Multiply,
    Divide,
    Maximum,
    Minimum,
}

impl Update {
    /// The value to scatter (subtraction adds the negation and division multiplies by the
    /// reciprocal, in the value's dtype, as MLX) and how repeated positions combine.
    fn scatter(self, value: Array) -> (Array, ScatterReduce) {
        match self {
            Self::Set => (value, ScatterReduce::None),
            Self::Add => (value, ScatterReduce::Sum),
            Self::Subtract => (ops::negative(&value), ScatterReduce::Sum),
            Self::Multiply => (value, ScatterReduce::Prod),
            Self::Divide => (ops::reciprocal(&value), ScatterReduce::Prod),
            Self::Maximum => (value, ScatterReduce::Max),
            Self::Minimum => (value, ScatterReduce::Min),
        }
    }
}

fn combine(reduce: ScatterReduce, current: &Array, value: &Array) -> Array {
    match reduce {
        ScatterReduce::Sum => ops::add(current, value),
        ScatterReduce::Prod => ops::multiply(current, value),
        ScatterReduce::Max => ops::maximum(current, value),
        ScatterReduce::Min => ops::minimum(current, value),
        _ => value.clone(),
    }
}

/// `base` with the region at `key` combined with `value` by `mode`.
pub(crate) fn update(
    base: &Array,
    key: &Bound<'_, PyAny>,
    value: ScalarOrArray,
    mode: Update,
) -> PyResult<Array> {
    let items = parse(key)?;
    let r = resolve(&items, base.shape())?;
    let dtype = base.dtype();
    let value = match value {
        ScalarOrArray::Array(v) => v,
        s => ops::full(Vec::<i32>::new(), s).astype(dtype),
    };
    let (value, reduce) = mode.scatter(value);
    let value = value.astype(dtype);
    let shape = base.shape();
    // A region of unit-step slices and integers: one slice update.
    if !r.arrays && r.args.iter().all(|a| a.step == 1) {
        let ranges: Vec<std::ops::Range<i32>> = r
            .args
            .iter()
            .zip(shape)
            .map(|(a, &n)| {
                let start = a.start.map_or(0, |s| s as i32);
                let stop = a.stop.map_or(n, |e| (e as i32).min(n));
                start..stop.max(start)
            })
            .collect();
        let region = graph::slice(base, &r.args).map_err(error)?;
        let sliced = region.shape().to_vec();
        let indexed: Vec<i32> = r
            .slots
            .iter()
            .filter_map(|s| match s {
                Slot::New => Some(1),
                Slot::Dim(d) => Some(sliced[*d]),
                Slot::Adv(..) => None,
            })
            .collect();
        let update = ops::reshape(&ops::broadcast_to(&value, indexed), sliced);
        let update = combine(reduce, &region, &update);
        return Ok(base.clone().at(ranges).set(&update));
    }
    // Otherwise scatter into the flattened array at each element's position, found by
    // indexing the positions of `base` the same way.
    let size = base.size();
    let positions = if size <= i32::MAX as usize {
        ops::arange(0i32, size as i32, 1i32)
    } else {
        ops::arange(0i64, size as i64, 1i64)
    };
    let positions = ops::reshape(&positions, shape.to_vec());
    let selected = index_with(&positions, &items)?;
    let update = ops::broadcast_to(&value, selected.shape().to_vec());
    let flat = ops::reshape(base, vec![-1]);
    let pos = ops::reshape(&selected, vec![-1]);
    let upd = ops::reshape(&ops::contiguous(&update), vec![-1]);
    let out = ops::scatter_along_axis(&flat, &pos, &upd, 0, reduce);
    Ok(ops::reshape(&out, shape.to_vec()))
}

/// A boolean array key for `x[mask] = v`.
pub(crate) fn bool_mask(key: &Bound<'_, PyAny>) -> Option<Array> {
    let a = if let Ok(a) = key.cast::<PyArr>() {
        a.get().array()
    } else if key.is_instance_of::<pyo3::types::PyList>() {
        convert::to_array(key, None).ok()?
    } else {
        return None;
    };
    (a.dtype() == DType::Bool).then_some(a)
}

/// `x[mask] = v` as MLX's masked scatter: each true position of `mask` (a prefix of
/// `x.shape`) takes the next entry of `v` along its first axis, and a 0-d `v` fills.
pub(crate) fn masked_set(base: &Array, mask: &Array, value: ScalarOrArray) -> PyResult<Array> {
    let shape = base.shape();
    let m = mask.ndim();
    if m > shape.len() || mask.shape() != &shape[..m] {
        return Err(PyValueError::new_err(format!(
            "[masked_scatter] The boolean mask should have the same shape as the beginning of the indexed array but the mask has shape {} and the array has shape {}",
            dims(mask.shape()),
            dims(shape)
        )));
    }
    let value = match value {
        ScalarOrArray::Array(v) => v.astype(base.dtype()),
        s => ops::full(Vec::<i32>::new(), s).astype(base.dtype()),
    };
    let mut expand = mask.shape().to_vec();
    expand.resize(shape.len(), 1);
    if value.ndim() == 0 {
        return checked(ops::where_(ops::reshape(mask, expand), &value, base));
    }
    let trailing = &shape[m..];
    let rows = value.shape()[0];
    let rest = &value.shape()[1..];
    let fits = rest.len() <= trailing.len()
        && rest
            .iter()
            .rev()
            .zip(trailing.iter().rev())
            .all(|(&a, &b)| a == b || a == 1);
    if !fits {
        return Err(PyValueError::new_err(format!(
            "[masked_scatter] Value array shape must be broadcastable with the last {} dimensions of the input.",
            trailing.len()
        )));
    }
    if rows == 0 {
        return Ok(base.clone());
    }
    let mut target = vec![rows];
    target.extend_from_slice(trailing);
    let value = ops::broadcast_to(&value, target);
    let flat = ops::reshape(mask, [mask.size() as i32]).astype(DType::I32);
    let pos = ops::subtract(flat.cumsum(0), 1);
    let picked = ops::take(&value, &pos.minimum(rows - 1), 0);
    let mut picked_shape = mask.shape().to_vec();
    picked_shape.extend_from_slice(trailing);
    let keep = ops::logical_and(&flat, pos.less(rows));
    let keep = ops::reshape(&keep, expand);
    checked(ops::where_(
        &keep,
        ops::reshape(&picked, picked_shape),
        base,
    ))
}

fn dims(shape: &[i32]) -> String {
    let parts: Vec<String> = shape.iter().map(i32::to_string).collect();
    format!("({})", parts.join(","))
}
