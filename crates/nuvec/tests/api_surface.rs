//! Compile-time pins of the public surface of `nuvec` (and of `nuvec-nn` and `nuvec-lm`).
//!
//! One module per spec that defines or changes the surface (`mod spec_062` for the array API;
//! later specs add `mod spec_NNN`). A change that breaks this file is a semver event: record it
//! in the CHANGELOG under "Breaking" and update the pin in the same change. `nuvec::graph` is
//! deliberately not pinned (it is the graph-level API for compilers). Items that must *not* be
//! at the crate root are pinned by `compile_fail` doc tests in `src/lib.rs`.

#![allow(dead_code, clippy::type_complexity)]

mod spec_062 {
    /// `Error::Op`, `OpErrorKind`, and the record-time failure queries.
    mod errors {
        use std::panic::Location;

        use nuvec::{Array, Error, OpErrorKind, Result};

        const _: fn(Array) -> Result<Array> = Array::check;
        const _: fn(&Array) -> bool = Array::is_failed;
        const _: for<'a> fn(&'a Array) -> Option<&'a Error> = Array::error;
        const _: fn(&Error) -> Option<&OpErrorKind> = Error::kind;
        const _: fn(&Error) -> Option<&'static Location<'static>> = Error::location;
        const _: fn(&Error) -> Option<&'static str> = Error::op_name;
        const _: fn(&Error) -> bool = Error::is_oom;

        type Fields = (
            &'static str,
            Option<&'static Location<'static>>,
            OpErrorKind,
        );
        fn fields(e: Error) -> Option<Fields> {
            match e {
                Error::Op { op, at, kind } => Some((op, at, kind)),
                _ => None,
            }
        }

        fn kinds(k: &OpErrorKind) -> u8 {
            match k {
                OpErrorKind::ShapeMismatch { lhs, rhs } => (lhs.len() + rhs.len()) as u8,
                OpErrorKind::DTypeMismatch { lhs: _, rhs: _ } => 1,
                OpErrorKind::SizeMismatch {
                    expected: _,
                    actual: _,
                } => 2,
                OpErrorKind::UnsupportedDType(_) => 3,
                OpErrorKind::InvalidAxis { axis: _, ndim: _ } => 4,
                OpErrorKind::InvalidShape(_) => 5,
                OpErrorKind::InvalidIndex(_) => 6,
                OpErrorKind::OutOfMemory { .. } => 7,
                OpErrorKind::InvalidArgument(_) => 8,
                _ => 9,
            }
        }

        #[test]
        fn display_shape() {
            let e = nuvec::array![1.0, 2.0].reshape([3]).check().unwrap_err();
            let at = e.location().unwrap();
            let text = e.to_string();
            assert!(
                text.starts_with("[reshape] Cannot reshape array of size 2 into shape (3).")
                    && text.contains(&format!("(at {}:", at.file())),
                "{text}"
            );
        }
    }

    /// `array!`, `From`/`FromIterator`, `from_slice` and the constructors.
    mod construction {
        use nuvec::{Array, DType, Scalar, ScalarOrArray, array, ops};

        const _: fn(&[f32], [i32; 2]) -> Array = Array::from_slice;
        const _: fn([i32; 2], DType) -> Array = ops::zeros;
        const _: fn((), DType) -> Array = ops::ones;
        const _: fn([usize; 1], f64) -> Array = ops::full;
        const _: fn(i32, i32, i32) -> Array = ops::arange;
        const _: fn(&Array) -> Array = Array::zeros_like;
        const _: fn(&Array) -> Array = Array::ones_like;
        const _: fn(&Array, f32) -> Array = Array::full_like;
        const _: fn(&Array) -> Array = ops::zeros_like;
        const _: fn(&Array, ScalarOrArray) -> Array = ops::full_like;
        const _: fn(Scalar) -> ScalarOrArray = ScalarOrArray::from;

        fn conversions() -> [Array; 6] {
            [
                Array::from(1.0f32),
                Array::from([1u8, 2]),
                Array::from(vec![1i64]),
                Array::from(&[1.0f64][..]),
                (0..3).map(|i| i as f32).collect(),
                array![[1, 2], [3, 4]],
            ]
        }

        fn default_is_cheap() -> Array {
            Array::default()
        }
    }

    /// The methods, one closure per family (generic methods have no single fn type).
    mod methods {
        use nuvec::{Array, DType, ScanOptions, VarOptions};

        type M = fn(&Array, &Array) -> Array;

        const BINARY: [M; 13] = [
            |x, y| x.add(y),
            |x, y| x.subtract(y),
            |x, y| x.multiply(y),
            |x, y| x.divide(y),
            |x, y| x.maximum(y),
            |x, y| x.minimum(y),
            |x, y| x.logaddexp(y),
            |x, y| x.equal(y),
            |x, y| x.not_equal(y),
            |x, y| x.less(y),
            |x, y| x.less_equal(y),
            |x, y| x.greater(y),
            |x, y| x.greater_equal(y),
        ];
        const WEAK: [fn(&Array) -> Array; 2] = [|x| x.add(1.0), |x| x.multiply(2)];
        const UNARY: [fn(&Array) -> Array; 14] = [
            Array::negative,
            Array::abs,
            Array::exp,
            Array::log,
            Array::sqrt,
            Array::sin,
            Array::cos,
            Array::tanh,
            Array::sigmoid,
            Array::erfinv,
            Array::sign,
            Array::conjugate,
            Array::stop_gradient,
            Array::contiguous,
        ];
        const OTHER: [M; 4] = [
            |x, y| x.select(y, 0.0),
            |x, _| x.astype(DType::F16),
            |x, y| x.matmul(y),
            |x, y| x.addmm(y, y, 1.0, 1.0),
        ];
        const REDUCE: [fn(&Array) -> Array; 24] = [
            |x| x.sum(-1),
            |x| x.sum_keepdims([0, 1]),
            |x| x.prod(..),
            |x| x.prod_keepdims(1..),
            |x| x.max(0),
            |x| x.max_keepdims(-1),
            |x| x.min(..),
            |x| x.min_keepdims(0),
            |x| x.all(..),
            |x| x.all_keepdims(0),
            |x| x.any(..),
            |x| x.any_keepdims(0),
            |x| x.mean(..),
            |x| x.mean_keepdims(..),
            |x| x.logsumexp(-1),
            |x| x.logsumexp_keepdims(-1),
            |x| x.var(..),
            |x| x.var_keepdims(..),
            |x| {
                x.var_with(
                    -1,
                    VarOptions {
                        ddof: 1,
                        keepdims: false,
                    },
                )
            },
            |x| x.std(..),
            |x| x.std_keepdims(..),
            |x| x.std_with(.., VarOptions::default()),
            |x| x.softmax(-1),
            |x| x.argmax(-1),
        ];
        const SINGLE_AXIS: [fn(&Array) -> Array; 17] = [
            |x| x.argmax_keepdims(..),
            |x| x.argmin(0),
            |x| x.argmin_keepdims(0usize),
            |x| x.cumsum(-1),
            |x| {
                x.cumsum_with(
                    ..,
                    ScanOptions {
                        reverse: true,
                        exclusive: true,
                    },
                )
            },
            |x| x.cumprod(0),
            |x| x.cumprod_with(0, ScanOptions::default()),
            |x| x.cummax(0),
            |x| x.cummax_with(0, ScanOptions::default()),
            |x| x.cummin(0),
            |x| x.cummin_with(0, ScanOptions::default()),
            |x| x.logcumsumexp(0),
            |x| x.logcumsumexp_with(0, ScanOptions::default()),
            |x| x.sort(-1),
            |x| x.argsort(-1),
            |x| x.partition(1, -1),
            |x| x.argpartition(1, -1),
        ];
        const SHAPE: [fn(&Array) -> Array; 8] = [
            |x| x.topk(2, -1),
            |x| x.reshape([2, -1]),
            |x| x.transpose([1, 0]),
            |x| x.t(),
            |x| x.broadcast_to([2, 3]),
            |x| x.expand_dims([0, -1]),
            |x| x.squeeze(..),
            |x| x.repeat(2, ..),
        ];
        const SPLIT: [fn(&Array) -> Vec<Array>; 2] = [|x| x.split(2, -1), |x| x.split_at(&[1], 0)];
        const SPLIT_N: fn(&Array) -> [Array; 2] = |x| x.split_n::<2>(-1);
        const SHAPE_N: fn(&Array) -> nuvec::Result<[i32; 2]> = Array::shape_n;
        const SHAPE_OF: for<'a> fn(&'a Array) -> &'a [i32] = Array::shape;
        const GATHER: [M; 5] = [
            |x, i| x.take(i, ..),
            |x, i| x.take_along_axis(i, 0),
            |x, i| x.put_along_axis(i, 0.0, 0),
            |x, i| x.scatter_add_along_axis(i, 1.0, -1),
            |x, i| x.scatter_along_axis(i, 2.0, 0, nuvec::ScatterReduce::Prod),
        ];
        const QUANT: fn(&Array) -> nuvec::Quantized = |w| w.quantize(nuvec::Quant::affine(64, 4));
        const QUANT_OPS: [fn(&Array, &nuvec::Quantized) -> Array; 3] = [
            |_, q| q.dequantize(None),
            |x, q| x.quantized_matmul(q, true),
            |x, q| x.gather_qmm(q, None, None, nuvec::GatherQmm::default()),
        ];
        const MM: M = |a, b| a.gather_mm(b, None, None, false);
        const CONV: M = |x, w| x.conv1d(w, 1, 0, 1, 1);
        const LIKE: [fn(&Array) -> Array; 3] =
            [Array::zeros_like, Array::ones_like, |x| x.full_like(7)];
    }

    /// The free functions: MLX's names in `ops`, the same parameters as the methods.
    mod free_functions {
        use nuvec::{Array, ScalarOrArray, VarOptions, ops};

        const _: fn(ScalarOrArray, ScalarOrArray) -> Array = ops::add;
        const _: fn(&Array) -> Array = ops::exp;
        const _: fn(&Array, i32) -> Array = ops::sum;
        const _: fn(&Array, [i32; 2]) -> Array = ops::mean_keepdims;
        const _: fn(&Array, std::ops::RangeFull) -> Array = ops::std;
        const _: fn(&Array, i32, VarOptions) -> Array = ops::var_with;
        const _: fn(&Array, i32) -> Array = ops::argmax;
        const _: fn(&Array, &Array) -> Array = ops::matmul;
        const _: fn(&Array, &Array, &Array, f32, f32) -> Array = ops::addmm;
        const _: fn(&[Array], i32) -> Array = ops::concatenate;
        const _: fn(&[Array], i32) -> Array = ops::stack;
        const _: fn(&Array, i32, i32) -> Vec<Array> = ops::split;
        const _: fn(&Array, i32) -> [Array; 3] = ops::split_n;
        const _: fn(ScalarOrArray, ScalarOrArray, ScalarOrArray) -> Array = ops::where_;
        const _: fn(&Array, nuvec::Quant) -> nuvec::Quantized = ops::quantize;
        const _: fn(&nuvec::Quantized, Option<nuvec::DType>) -> Array = ops::dequantize;
        const _: fn(&Array, &nuvec::Quantized, bool) -> Array = ops::quantized_matmul;
        const _: fn() -> &'static [&'static str] = ops::__op_names;

        #[test]
        fn every_method_has_a_mirror() {
            assert!(ops::__op_names().len() >= 94, "{}", ops::__op_names().len());
        }
    }

    /// `Axes` (one, a list, `..`, `1..`; empty = none), `Axis`, `IntoShape`.
    mod axes_shapes {
        use std::ops::{RangeFrom, RangeFull};

        use nuvec::{Axes, Axis, IntoShape};

        fn axes<A: Axes>() {}
        fn axis<A: Axis>() {}
        fn shape<S: IntoShape>() {}

        fn pins() {
            axes::<i32>();
            axes::<usize>();
            axes::<[i32; 2]>();
            axes::<[i32; 0]>();
            axes::<&[i32]>();
            axes::<&[usize]>();
            axes::<Vec<i32>>();
            axes::<Vec<usize>>();
            axes::<&Vec<usize>>();
            axes::<RangeFull>();
            axes::<RangeFrom<i32>>();
            axes::<RangeFrom<usize>>();
            axis::<i32>();
            axis::<usize>();
            axis::<RangeFull>();
            shape::<[i32; 3]>();
            shape::<[usize; 2]>();
            shape::<&[i32]>();
            shape::<&[usize]>();
            shape::<Vec<i32>>();
            shape::<Vec<usize>>();
            shape::<&[usize; 2]>();
            shape::<()>();
        }
    }

    /// `x.i(..)` for every index form, every `at(..)` update, `Ellipsis`, `NewAxis`, `step`.
    mod indexing {
        use nuvec::{Array, ArrayIndex, At, Ellipsis, NewAxis, Step};

        fn index<I: ArrayIndex>() {}

        const AT: fn(Array) -> At = |x| x.at(0);
        const SET: fn(At, f32) -> Array = At::set;
        const ADD: fn(At, &Array) -> Array = |at, v| at.add(v);
        const COMBINE: [fn(At, &Array) -> Array; 5] = [
            |at, v| at.subtract(v),
            |at, v| at.multiply(v),
            |at, v| at.divide(v),
            |at, v| at.maximum(v),
            |at, v| at.minimum(v),
        ];

        fn forms(x: &Array, idx: &Array) -> [Array; 9] {
            [
                x.i(0),
                x.i(1usize),
                x.i((.., 1..3)),
                x.i((Ellipsis, -1)),
                x.i((.., NewAxis)),
                x.i((..).step(-1)),
                x.i((1.., ..=2, (0..6).step(2))),
                x.i(idx),
                x.i((idx, 1usize..=2usize, ..3, ..=4usize, 0..)),
            ]
        }

        fn types() {
            index::<(i32, i32, i32, i32, i32, i32, i32, i32)>();
            index::<Array>();
            index::<nuvec::Stepped<std::ops::Range<usize>>>();
            index::<&[std::ops::Range<i32>]>();
            index::<Vec<std::ops::RangeFull>>();
            index::<&Vec<std::ops::Range<usize>>>();
        }

        const SLICE_UPDATE: fn(&Array, &Array) -> Array = |a, u| a.slice_update(u, (.., 0..2));
    }

    /// Scoped default streams.
    mod streams {
        use nuvec::{Array, Device, Stream, with_stream};

        const _: fn(Device, fn() -> Array) -> Array = with_stream;
        const _: fn(Device) -> Stream = Stream::from;

        #[test]
        fn restores() {
            let before = nuvec::default_stream();
            let y = with_stream(Device::cpu(), || nuvec::array![1.0].exp());
            assert_eq!(y.device(), Device::cpu());
            assert_eq!(nuvec::default_stream(), before);
        }
    }

    /// The everyday names in one import.
    mod prelude {
        use nuvec::prelude::*;

        fn everyday() -> Result<Array> {
            let x: Array = array![[1.0, 2.0]];
            let _ = (DType::F32, Ellipsis, NewAxis, (..).step(1));
            let y = with_stream(nuvec::Device::cpu(), || x.i((Ellipsis, 0)));
            y.check().map_err(|e: Error| e)
        }
    }
}

/// Trees, modules and tree-generic transforms.
mod spec_063 {
    use std::collections::BTreeMap;

    use nuvec::{
        Array, CustomFunction, CustomFunctionFlat, GradOutput, InAxes, InAxis, IntoResult,
        LeafKind, Leaves, LoadMode, OutAxes, Param, Result, Static, Tree, TreeDef, Visit, VisitMut,
        Visitor, VisitorMut, Vmap,
    };

    /// The tree traits, `Param`, `Static`, `TreeDef` and the visitors.
    mod trees {
        use super::*;

        fn leaves<T: Leaves + ?Sized>(_: &T) {}
        fn tree<T: Tree>(_: &T) {}
        fn statik<T: Static>(_: &T) {}
        fn kinds(k: LeafKind) -> u8 {
            match k {
                LeafKind::Array => 0,
                LeafKind::Param => 1,
                LeafKind::Buffer => 2,
            }
        }

        const _: fn(Array) -> Param = Param::new;
        const _: fn(Array) -> Param = Param::frozen;
        const _: fn(&Param) -> bool = Param::is_frozen;
        const _: fn(&mut Param, bool) = Param::set_frozen;
        const _: for<'a> fn(&'a Param) -> &'a Array = Param::value;
        const _: for<'a> fn(&'a mut Param) -> &'a mut Array = Param::value_mut;
        const _: fn(Param) -> Array = Param::into_inner;
        const _: fn(&TreeDef) -> usize = TreeDef::len;
        const _: fn(&TreeDef) -> bool = TreeDef::is_empty;
        const _: fn(&TreeDef) -> &'static str = TreeDef::type_name;
        const _: fn(&TreeDef, &TreeDef) -> Option<String> = TreeDef::difference;
        const _: fn(&Array) -> TreeDef = TreeDef::of::<Array>;
        fn visit<'a>(v: &'a mut dyn Visitor) -> Visit<'a> {
            Visit::new(v)
        }
        fn visit_mut<'a>(v: &'a mut dyn VisitorMut) -> VisitMut<'a> {
            VisitMut::new(v)
        }
        const _: LoadMode = LoadMode::Strict;

        fn provided(t: &(Array, Vec<Param>), named: Vec<(String, Array)>) -> Result<()> {
            let _: Vec<Array> = t.leaves();
            let _: Vec<String> = t.paths();
            let _: Vec<(String, Array)> = t.flatten();
            let _: usize = t.len();
            let _: bool = t.is_empty();
            let _: TreeDef = t.def();
            t.for_each(|_: &str, _: &Array| {});
            let _: (Array, Vec<Param>) = t.map(|_: &str, a: &Array| a.clone());
            let _: (Array, Vec<Param>) = t.unflatten(t.leaves())?;
            let mut t = t.clone();
            t.load_flat(named, LoadMode::Partial)?;
            Ok(())
        }

        fn impls(a: Array, p: Param) {
            let map: BTreeMap<String, Array> = BTreeMap::new();
            let hash: std::collections::HashMap<String, Array> = Default::default();
            tree(&a);
            tree(&p);
            tree(&());
            tree(&Some(a.clone()));
            tree(&Box::new(a.clone()));
            tree(&vec![a.clone()]);
            tree(&[a.clone(), a.clone()]);
            tree(&(
                a.clone(),
                a.clone(),
                a.clone(),
                a.clone(),
                a.clone(),
                a.clone(),
                a.clone(),
                a.clone(),
            ));
            tree(&map);
            tree(&hash);
            leaves(&(&a, &p));
            leaves(&[a.clone()][..]);
            statik(&1.0f32);
            statik(&"name");
            statik(&(1u8, vec![2i64], Some(nuvec::DType::F16)));
            let _ = kinds(LeafKind::Buffer);
        }

        /// `&Param` works where `&Array` does.
        fn params(x: &Array, p: &Param) -> Array {
            let a = x * p;
            let b = p + 1.0;
            let c = x.matmul(p);
            a.add(p)
                .add(b)
                .add(c)
                .add(p.sum(..))
                .add(nuvec::ops::add(p, x))
        }
    }

    /// The derives, re-exported under the traits' names.
    mod derives {
        use super::*;

        #[derive(Clone, Tree)]
        struct Batch {
            x: Array,
            #[tree(skip)]
            len: usize,
        }

        #[derive(Clone, nuvec::Static)]
        struct Config {
            heads: i32,
        }

        #[derive(Clone, nuvec::nn::Module)]
        struct Model {
            w: Param,
            #[tree(skip)]
            config: Config,
        }

        fn used(b: &Batch, m: &Model) -> usize {
            b.len + m.config.heads as usize + b.x.ndim() + m.w.ndim()
        }
    }

    /// Evaluation of any tree; checkpoints of any tree.
    mod eval_io {
        use super::*;

        fn eval(loss: &Array, grads: &Vec<Array>) -> Result<()> {
            nuvec::eval(&(loss, grads))?;
            nuvec::async_eval(std::slice::from_ref(loss))?;
            nuvec::save("ckpt.safetensors", &(loss, grads))?;
            let mut fresh = (loss.clone(), grads.clone());
            nuvec::load_into("ckpt.safetensors", &mut fresh)
        }
        fn monomorphic(path: &std::path::Path, a: &mut Array) -> Result<()> {
            nuvec::save::<Array>(path, a)?;
            nuvec::load_into::<Array>(path, a)
        }
    }

    /// Tree-generic transforms and their flat forms.
    mod transforms {
        use super::*;

        fn tree_forms(x: &Array, p: &(Array, Array)) -> Result<()> {
            let _: Array = nuvec::grad(|x: &Array| x.multiply(x).sum(..))(x)?;
            let (_, _): (Array, (Array, Array)) =
                nuvec::value_and_grad(|p: &(Array, Array)| p.0.multiply(&p.1).sum(..))(p)?;
            let ((_, _), _): ((Array, Array), Array) =
                nuvec::value_and_grad(|x: &Array| (x.sum(..), x.exp()))(x)?;
            let (_, _): (Array, Array) = nuvec::vjp(|x: &Array| x.exp(), x, x)?;
            let (_, _): (Array, Array) = nuvec::jvp(|x: &Array| x.exp(), x, x)?;
            let v: Vmap<(Array, Array), Array, _> =
                nuvec::vmap(|(m, v): &(Array, Array)| m.matmul(v))
                    .in_axes((None, 0))
                    .out_axes(0);
            let _: Array = v.call(p)?;
            let f = v.into_fn();
            let _: Array = f(p)?;
            let c = nuvec::checkpoint(|x: &Array| x.sin());
            let _: Array = c(x)?;
            let cf: CustomFunction<Array, Array> = nuvec::custom_function(|x: &Array| x.sin())
                .with_vjp(|_: &Array, _: &Array, c: &Array| Ok(c.clone()))
                .with_jvp(|_: &Array, t: &Array| Ok(t.clone()))
                .with_vmap(|x: &Array, _: &[Option<i32>]| Ok((x.sin(), 0)));
            let _: Array = cf.call(x)?;
            Ok(())
        }

        fn flat_forms(xs: &[Array]) -> Result<()> {
            let _: Vec<Array> = nuvec::grad_flat(|xs: &[Array]| Ok(xs[0].sum(..)), &[0])(xs)?;
            let _: (Array, Vec<Array>) =
                nuvec::value_and_grad_flat(|xs: &[Array]| Ok(xs[0].sum(..)), &[0])(xs)?;
            let _ = nuvec::vjp_flat(|xs| Ok(xs.to_vec()), xs, xs)?;
            let _ = nuvec::jvp_flat(|xs| Ok(xs.to_vec()), xs, xs)?;
            let _ = nuvec::vmap_flat(|xs| Ok(xs.to_vec()), &[Some(0)], &[0])(xs)?;
            let _ = nuvec::checkpoint_flat(|xs| Ok(xs.to_vec()))(xs)?;
            let f: CustomFunctionFlat = nuvec::custom_function_flat(|xs| Ok(xs.to_vec()));
            let _ = f.call(xs)?;
            Ok(())
        }

        fn traits<R: IntoResult, G: GradOutput, A: InAxes, B: InAxis, O: OutAxes>() {}
        fn impls() {
            traits::<Result<Array>, (Array, Vec<Array>), (Option<i32>, i32), i32, (i32, i32)>();
            traits::<Array, Array, Option<i32>, Option<i32>, i32>();
        }
    }

    /// `compile` over trees, `compile_mut`, `compile_flat` and the options.
    mod compile {
        use super::*;

        fn forms(x: &Array, w: &Array) -> Result<()> {
            let f = nuvec::compile(|x: &Array| x.matmul(w));
            let _: Array = f(x)?;
            let step = nuvec::compile_mut(|s: &mut Array, x: &Array| {
                *s = s.add(x);
                s.sum(..)
            });
            let mut s = x.clone();
            let _: Array = step(&mut s, x)?;
            let opts = nuvec::compile::Options::default().cache_capacity(8);
            let _: usize = opts.cache_capacity;
            let g = opts.clone().compile(|x: &Array| x.exp());
            let _: Array = g(x)?;
            let h = opts.compile_mut(|s: &mut Array, x: &Array| s.add(x));
            let _: Array = h(&mut s, x)?;
            let flat = nuvec::compile_flat(|xs: &[Array]| Ok(xs.to_vec()));
            let _: Vec<Array> = flat(std::slice::from_ref(x))?;
            let shapeless = nuvec::compile::Options::default().shapeless(true);
            let _: bool = shapeless.shapeless;
            let flat = nuvec::compile::compile_flat_with(shapeless, |xs: &[Array]| Ok(xs.to_vec()));
            let _: Vec<Array> = flat(std::slice::from_ref(x))?;
            Ok(())
        }
    }

    /// Speculation: on-device acceptance, capture-all Gated DeltaNet with
    /// storage rounding, and nuvec-lm's drafters, policy and MTP head.
    mod speculation {
        use nuvec::fast::{self, StepOptions};
        use nuvec::lm::{
            Auto, Draft, DraftPolicy, Drafter, Model, MtpDrafter, PromptLookup, SpeculativeStats,
            SuffixDecoding,
        };
        use nuvec::{Array, DType, Result, speculative};

        #[test]
        fn pinned() -> Result<()> {
            const _: fn(&Array, &Array, &Array) -> Array = speculative::accept_greedy;
            const _: fn(&Array, &Array, Option<&Array>, &Array, &Array) -> Array =
                speculative::accept_sampled;
            const _: fn(&Array) -> Result<(usize, u32, bool)> = speculative::read;
            let _: StepOptions = StepOptions::default().storage(DType::BF16);
            const _: fn(
                &Array,
                &Array,
                &Array,
                &Array,
                &Array,
                &Array,
                &StepOptions,
            ) -> (Array, Array) = fast::gated_delta_steps_with;
            let _: Draft = Draft::from_tokens(&[1, 2]);
            let _: Draft = Draft::empty();
            let _: DraftPolicy = DraftPolicy::default();
            let _ = [DraftPolicy::Auto, DraftPolicy::Fixed(2)];
            let _: Auto = Auto {
                len: 1,
                break_even: 0.5,
            };
            let _: PromptLookup = PromptLookup::default();
            let mut s = SuffixDecoding::default();
            s.remember(&[1, 2, 3]);
            let _: Vec<u32> = s.suggest(&[1, 2], 1);
            const _: fn(&Model) -> Result<MtpDrafter> = MtpDrafter::new;
            const _: fn(&Model, bool) -> usize = nuvec::lm::verify_rows;
            const _: fn(&Model) -> bool = Model::has_mtp;
            const _: fn(&Model, &Array, &Array, &mut [nuvec::lm::KvCache]) -> Array =
                Model::mtp_forward;
            const _: fn(&Model, &Array) -> Array = Model::mtp_logits;
            const _: fn(&Model, &Array) -> Array = Model::logits;
            let _: fn(&mut Model, &str) -> Result<()> = |m, p| m.attach_mtp(p);
            let s = SpeculativeStats::default();
            let _: [usize; 5] = [s.steps, s.verifies, s.drafted, s.accepted, s.pauses];
            fn takes_drafter<D: Drafter>(_: D) {}
            takes_drafter(PromptLookup::default());
            takes_drafter(&mut SuffixDecoding::default());
            Ok(())
        }
    }

    /// The Neural Accelerator status.
    #[test]
    fn nax_status_is_pinned() {
        use nuvec::metal::{NaxReason, NaxStatus};
        let _: fn() -> NaxStatus = nuvec::metal::nax;
        let s = NaxStatus::Off(NaxReason::Generation);
        assert!(!s.is_active());
        assert!(NaxStatus::Active { forced: true }.is_active());
        let _ = [
            NaxReason::Override,
            NaxReason::Os,
            NaxReason::Generation,
            NaxReason::NoLibrary,
            NaxReason::PipelineError,
            NaxReason::NoDevice,
        ];
    }

    /// `distributed`: the group, the collectives and the backends' entry points.
    mod distributed {
        use nuvec::distributed::{self, Backend, Group, Options};
        use nuvec::{Array, DType, Result};

        #[test]
        fn pinned() -> Result<()> {
            let g: Group = Group::single();
            let _: (usize, usize) = (g.rank(), g.size());
            let _: Result<Group> = g.split(0, 0);
            let _: Result<()> = g.health();
            g.close();
            let _: Group = distributed::default_group();
            let x = Array::from(1.0f32);
            let _: Array = distributed::all_sum(&x, None);
            let _: Array = distributed::all_max(&x, Some(&g));
            let _: Array = distributed::all_min(&x, None);
            let _: Array = distributed::all_gather(&x, None);
            let _: Array = distributed::sum_gradients(&x, None);
            let _: Array = distributed::sum_scatter(&x, None);
            const _: fn(&Array, usize, Option<&Group>) -> Array = distributed::send;
            const _: fn(&Array, usize, Option<&Group>) -> Array = distributed::recv_like;
            let _: Array = distributed::recv([2], DType::F32, 1, None);
            const _: fn(bool) -> Result<Group> = distributed::init;
            const _: fn(&[Vec<String>], usize, &Options) -> Result<Group> = distributed::init_with;
            let _: Options = Options::default()
                .timeout(std::time::Duration::from_secs(1))
                .connect_timeout(std::time::Duration::from_secs(1))
                .key("a secret of sixteen bytes");
            const _: fn(bool, Backend) -> Result<Group> = distributed::init_backend;
            const _: fn(Backend) -> bool = distributed::is_available;
            let _: Backend = "ring".parse::<Backend>()?;
            let _ = [Backend::Any, Backend::Ring, Backend::Jaccl];
            Ok(())
        }

        /// The experimental JACCL backend (feature `jaccl`).
        #[cfg(feature = "jaccl")]
        #[test]
        fn jaccl_pinned() -> Result<()> {
            use nuvec::distributed::jaccl::{
                self, Config, Options, PortState, RdmaDevice, Topology, parse_devices,
            };
            let devices = parse_devices(r#"[[null, "rdma_en2"], ["rdma_en2", null]]"#)?;
            let c: Config = Config::new(0, devices)?
                .coordinator("127.0.0.1:5000")
                .prefer_ring(false);
            let _: (usize, usize) = (c.rank(), c.size());
            let _: Topology = c.topology()?;
            const _: fn() -> Result<Option<Config>> = Config::from_env;
            let _: Options = Options::default()
                .timeout(std::time::Duration::from_secs(1))
                .connect_timeout(std::time::Duration::from_secs(1))
                .side_channel(|d: &[u8]| Ok(d.to_vec()))
                .key("a secret of sixteen bytes");
            const _: fn(&Config, &Options) -> Result<Group> = jaccl::init_with;
            const _: fn() -> bool = jaccl::is_available;
            const _: fn() -> Result<Vec<RdmaDevice>> = jaccl::devices;
            let _ = |d: RdmaDevice| -> (String, PortState, Option<std::net::Ipv4Addr>) {
                (d.name, d.port_state, d.ipv4)
            };
            Ok(())
        }
    }

    /// nuvec-nn: `Module`, introspection, weights, optimizers (reached with the facade).
    mod nn {
        use nuvec::nn::{
            Dropout, LayerNorm, Linear, LoraBase, LoraLinear, Module, ModuleDisplay,
            QuantizedEmbedding, QuantizedLinear, RmsNorm, Rope, Summary, SummaryRow, WeightSource,
        };
        use nuvec::optimizers::{
            Adam, AdamSlot, AdamW, LearningRate, Lion, MomentumSlot, MultiOptimizer, Muon,
            Optimizer, OptimizerState, Sgd, SgdSlot, clip_grad_norm, schedules,
        };

        use super::*;

        fn module<M: Module>(m: &mut M) -> Result<()> {
            let _: Vec<(String, Array)> = m.parameters();
            let _: Vec<(String, Array)> = m.trainable_parameters();
            let _: usize = m.num_params() + m.num_trainable();
            let s: Summary = m.summary();
            let _: &Vec<SummaryRow> = &s.rows;
            let d: ModuleDisplay<'_, M> = m.display();
            let _ = d.to_string();
            let _: usize = m.freeze(|p: &str| p.contains("weight"))?;
            let _: usize = m.unfreeze(|_: &str| true)?;
            m.train(false);
            let _: bool = m.training();
            m.load_weights(Vec::<(String, Array)>::new())?;
            m.load_weights_partial("weights.safetensors")?;
            m.save_weights("weights.safetensors")?;
            m.save_trainable("adapter.safetensors")?;
            let _: usize = m.map_modules(|_: &str| true, |_: &str, _: &mut Linear| Ok(()))?;
            Ok(())
        }

        fn sources<S: WeightSource>() {}
        fn layers() {
            sources::<&str>();
            sources::<std::path::PathBuf>();
            sources::<Vec<(String, Array)>>();
            sources::<BTreeMap<String, Array>>();
            let l: Linear = Linear::new(4, 2).without_bias();
            let q: QuantizedLinear = QuantizedLinear::from_linear(&l);
            let _: QuantizedLinear =
                QuantizedLinear::from_linear_with(&l, nuvec::Quant::affine(32, 4));
            let _: QuantizedLinear = QuantizedLinear::from_linear_with(&l, nuvec::QuantMode::Mxfp4);
            let e = nuvec::nn::Embedding::new(10, 64);
            let _: QuantizedEmbedding = QuantizedEmbedding::from_embedding(&e);
            let _: RmsNorm = RmsNorm::new(4).eps(1e-6);
            let _: LayerNorm = LayerNorm::new(4).eps(1e-6).affine(false).without_bias();
            let _: Rope = Rope::new(8).traditional().base(1e4).scale(1.0);
            let _: Dropout = Dropout::new(0.1);
            let lora: LoraLinear = LoraLinear::from_base(q, 4)
                .scale(10.0)
                .dropout(0.1)
                .rslora();
            let _: &LoraBase = &lora.base;
            let _: Linear = lora.fuse();
        }

        fn optimizers(m: &mut (Linear, Param), g: &(Linear, Param)) -> Result<()> {
            let mut opt: Box<dyn Optimizer> = Box::new(AdamW::new(1e-3).betas(0.9, 0.99).eps(1e-6));
            opt.init(m);
            opt.update(m, g)?;
            let _: Array = opt.learning_rate();
            opt.set_learning_rate(1e-4);
            let _ = opt.clone().paths();
            let mut multi = MultiOptimizer::new(Sgd::new(1e-2).momentum(0.9).nesterov()).group(
                |p: &str| p.contains("lora_a"),
                Adam::new(1e-3).bias_correction(),
            );
            multi.update(m, g)?;
            let _ = (
                Lion::new(1e-3),
                Muon::new(1e-3).without_nesterov().ns_steps(3),
            );
            let _: (Vec<Array>, Array) = clip_grad_norm(&vec![m.1.value().clone()], 1.0);
            let _: LearningRate = schedules::join_schedules(
                vec![
                    schedules::linear_schedule(0.0, 0.1, 5),
                    schedules::cosine_decay(0.1, 10, 0.0),
                ],
                vec![5],
            )?;
            let _: Array = LearningRate::from(0.1f32).at(&Array::from(0u64));
            Ok(())
        }

        fn states(s: &OptimizerState<AdamSlot>, a: &SgdSlot, b: &MomentumSlot) -> usize {
            s.slots.len() + s.step.ndim() + s.learning_rate.ndim() + a.v.ndim() + b.m.ndim()
        }
    }

    /// nuvec-lm: LoRA by path and mlx-lm adapter directories.
    mod lm {
        use nuvec::lm::lora::{
            AdapterConfig, LoraParams, linear_to_lora_layers, load_adapters, save_adapters,
        };
        use nuvec::lm::model::Projection;
        use nuvec::lm::{
            Batcher, BatcherStats, Model, Split, Stage, TextGeneration, load_model_pipelined,
        };

        use super::*;

        const _: fn(&mut Model, usize, Option<&[&str]>, LoraParams) -> Result<usize> =
            linear_to_lora_layers;

        /// Pipeline parallelism.
        fn pipeline(m: &mut Model, g: &nuvec::distributed::Group) -> Result<()> {
            m.pipeline(g, Split::Even)?;
            let _ = load_model_pipelined("dir", g, Split::memory());
            let _ = [
                Split::Layers(vec![1]),
                Split::Memory { reserve: 0.1 },
                Split::Budgets(vec![1], 0.1),
            ];
            if let Some(s) = m.stage() {
                let s: &Stage = s;
                let _: (std::ops::Range<usize>, bool, bool) =
                    (s.layers(), s.is_first(), s.is_last());
                let _: &nuvec::distributed::Group = s.group();
            }
            let _: Array = m.share_tokens(&Array::from(1u32));
            // Tensor parallelism.
            m.shard(g)?;
            let _: Option<&nuvec::distributed::Group> = m.sharding();
            let _ = nuvec::lm::load_model_sharded("dir", g);
            let options = nuvec::lm::BatcherOptions {
                micro_batches: Some(2),
                ..Default::default()
            };
            let _: Result<Batcher<'_>> = Batcher::new(m, options);
            Ok(())
        }

        /// One batch for every thread, with the methods of its model.
        fn batches(model: std::sync::Arc<nuvec::lm::LocalModel>) -> Result<()> {
            use nuvec::lm::{Batch, BatcherOptions, ChatGeneration, GenerateOptions};
            use std::task::{Context, Poll};
            let batch: Batch = Batch::new(model, BatcherOptions::default())?;
            let options = GenerateOptions::default;
            let mut text: TextGeneration<'static> = batch.stream_text("a", options())?;
            let _: fn(&mut TextGeneration<'_>, &mut Context<'_>) -> Poll<Option<Result<String>>> =
                |t, cx| t.poll_next(cx);
            let _ = text.next();
            let chat: Result<ChatGeneration<'static>> =
                batch.stream_chat(&[], Default::default(), options());
            let _ = chat.is_err_and(|e| matches!(e, nuvec::Error::Busy(_)));
            let _ = batch.chat(&[], Default::default(), options())?.output;
            let _ = batch.generate_text("a", options())?.text;
            let _ = batch.stream_ids(&[1], options())?;
            let _: (&nuvec::lm::LocalModel, BatcherStats) = (batch.model(), batch.clone().stats());
            Ok(())
        }

        /// One vector per text.
        fn embeddings(m: &nuvec::lm::LocalModel) -> Result<(Array, usize)> {
            use nuvec::lm::{EmbedOptions, Embeddings};
            let options = EmbedOptions {
                prompt: Some("query".into()),
                dimensions: Some(256),
            };
            let Embeddings { vectors, tokens } = m.embed(&["a"], &options)?;
            m.embed(&[String::new()], &options)?;
            Ok((vectors, tokens))
        }

        /// Generation controls and batcher options.
        fn controls(m: &Model, t: &nuvec::lm::Tokenizer) -> Result<()> {
            use nuvec::lm::{
                BatcherOptions, FinishReason, GenerateOptions, Stop, Stopped, TextStream,
            };
            let stop: Stop = Stop::strings(t, ["\n\n"])?.with_tokens([7]);
            let _: (&[u32], bool) = (stop.stop_tokens(), stop.is_empty());
            let _ = Stop::tokens([1, 2]);
            let options = GenerateOptions {
                stop,
                ignore_eos: true,
                min_tokens: 4,
                ..Default::default()
            };
            options.validate()?;
            let mut stream = TextStream::new(t, &options);
            let _: String = stream.push(1) + &stream.finish();
            let mut g = nuvec::lm::generate(m, &[1], options.clone())?;
            let _ = g.next();
            let reason: Option<&FinishReason> = g.finish_reason();
            let _ = match reason {
                Some(FinishReason::Stop(Stopped::String { index, cut })) => index + cut,
                Some(FinishReason::Stop(Stopped::Token(t))) => *t as usize,
                Some(FinishReason::Error(e)) => usize::from(e.is_oom()),
                Some(
                    FinishReason::EndOfSequence
                    | FinishReason::Length
                    | FinishReason::CacheFull
                    | FinishReason::Cancelled,
                ) => 0,
                Some(_) | None => 0,
            };
            let b = BatcherOptions {
                memory: Some(1 << 30),
                max_batch: 8,
                max_waiting: 64,
                shared_prefixes: 0,
                micro_batches: None,
                memory_fraction: 0.9,
            };
            b.validate()?;
            let mut b: Batcher<'_> = Batcher::new(m, b)?;
            let id = b.submit(vec![1], GenerateOptions::default())?;
            let _: bool = b.cancel(id);
            let _: BatcherStats = b.stats();
            let _: usize = m.kv_bytes_per_position();
            let _ = (
                nuvec::lm::stop::MAX_STOP_STRINGS,
                nuvec::lm::stop::MAX_STOP_BYTES,
            );
            Ok(())
        }
        fn adapters(dir: &str, m: &mut Model, c: &AdapterConfig) -> Result<AdapterConfig> {
            save_adapters(dir, m, c)?;
            load_adapters(dir, m)
        }

        fn config() -> AdapterConfig {
            let p = LoraParams {
                rank: 8,
                scale: 20.0,
                dropout: 0.0,
            };
            let c = AdapterConfig::new(2, p)
                .keys(["self_attn.q_proj"])
                .fine_tune_type(nuvec::lm::lora::FineTuneType::Dora);
            let _: (usize, &Option<Vec<String>>, LoraParams) = (c.num_layers, &c.keys, c.params);
            let _: nuvec::lm::lora::FineTuneType = c.fine_tune_type;
            c
        }

        /// Fine-tuning: the chunked loss, mlx-lm's tuner and its options.
        fn training(
            m: &mut Model,
            data: &nuvec::lm::tuner::Dataset,
            c: &AdapterConfig,
        ) -> Result<()> {
            use nuvec::lm::lora::{FineTuneType, apply, load_weights, save_weights};
            use nuvec::lm::tuner::{
                AnyOptimizer, Event, TrainingArgs, build_optimizer, build_schedule, default_loss,
                evaluate, read_config, train,
            };
            let _: Result<FineTuneType> = FineTuneType::from_name("full");
            let _: &str = FineTuneType::Lora.name();
            let _: usize = apply(m, c)?;
            save_weights("w.safetensors", m)?;
            load_weights("w.safetensors", m)?;
            let config: nuvec::io::json::Json = read_config("c.yaml")?;
            let lr = build_schedule(&config)?;
            let mut opt: AnyOptimizer = build_optimizer("adafactor", &config, lr)?;
            let args = TrainingArgs {
                grad_checkpoint: true,
                ..TrainingArgs::default()
            };
            train(m, &mut opt, data, Some(data), &args, c, |e: &Event| {
                drop(e.clone())
            })?;
            let mut adam = nuvec::optimizers::Adam::new(1e-5);
            train(m, &mut adam, data, None, &args, c, |_| {})?;
            let _: f32 = evaluate(m, data, 4, Some(2), 2048)?;
            m.set_grad_checkpoint(true);
            let h: Array = m.forward_hidden_uncached(&Array::from(1u32));
            let t = Array::from(1u32);
            let (_loss, _n): (Array, Array) = default_loss(m, &h, &t);
            let _: Array = m.token_losses(&h, &t);
            let _: Array = nuvec::fast::linear_cross_entropy(
                &h,
                &t,
                std::slice::from_ref(&h),
                |x, w| x.matmul(&w[0].t()),
                Some(128),
            );
            let _: Array = nuvec::nn::losses::linear_cross_entropy(
                &h,
                &t,
                std::slice::from_ref(&h),
                |x, w| x.matmul(&w[0].t()),
                nuvec::nn::losses::Reduction::Mean,
            );
            let _ = nuvec::optimizers::Adafactor::new(1e-3)
                .eps(1e-30, 1e-3)
                .clip_threshold(1.0)
                .decay_rate(-0.8)
                .beta_1(0.9)
                .weight_decay(0.0)
                .scale_parameter(true)
                .relative_step(true)
                .warmup_init(false);
            let l = nuvec::nn::LoraLinear::from_base(nuvec::nn::Linear::new(4, 4), 2).dora();
            let _: &Option<nuvec::Param> = &l.m;
            Ok(())
        }

        /// `linalg`.
        fn linear_algebra(a: &Array, b: &Array) {
            use nuvec::{linalg, ops};
            let [_q, _r]: [Array; 2] = linalg::qr(a);
            let [_u, _s, _vt]: [Array; 3] = linalg::svd(a);
            let _: Array = linalg::svd_values(a);
            let [_w, _v]: [Array; 2] = linalg::eigh(a, false);
            let _: Array = linalg::eigvalsh(a, true);
            let [_w, _v]: [Array; 2] = linalg::eig(a);
            let _: Array = linalg::eigvals(a);
            let [_p, _l, _u]: [Array; 3] = linalg::lu(a);
            let [_lu, _piv]: [Array; 2] = linalg::lu_factor(a);
            let _ = (
                linalg::cholesky(a, false),
                linalg::inv(a),
                linalg::tri_inv(a, true),
            );
            let _ = (
                linalg::cholesky_inv(a, false),
                linalg::pinv(a),
                linalg::det(a),
            );
            let [_sign, _logabs]: [Array; 2] = linalg::slogdet(a);
            let _ = (
                linalg::solve(a, b),
                linalg::solve_triangular(a, b, false),
                linalg::cross(a, b, -1),
            );
            let _ = linalg::norm(a, ops::Norm::Nuc, Some(&[0, 1]), false);
        }

        /// Convolutions and their layers.
        fn convolutions(x: &Array, w: &Array) {
            use nuvec::nn::{
                AvgPool1d, AvgPool2d, AvgPool3d, Conv1d, Conv2d, Conv3d, ConvTranspose1d,
                ConvTranspose2d, ConvTranspose3d, MaxPool1d, MaxPool2d, MaxPool3d,
            };
            use nuvec::ops::{self, ConvArg, ConvOptions, ConvolveMode};
            let _: ConvArg<2> = 3.into();
            let _: ConvArg<2> = [3, 2].into();
            let _ = (
                ops::conv2d(x, w, 1, [1, 0], 1, 1),
                ops::conv3d(x, w, 1, 0, 1, 1),
                ops::conv_transpose1d(x, w, 2, 1, 1, 1, 1),
                ops::conv_transpose2d(x, w, 2, 1, 1, 0, 1),
                ops::conv_transpose3d(x, w, 2, 1, 1, 0, 1),
                ops::convolve(x, w, ConvolveMode::Same),
            );
            let o: ConvOptions = ConvOptions::new()
                .stride(&[1, 2])
                .padding(&[1])
                .padding_lo_hi(&[1, 0], &[0, 1])
                .kernel_dilation(&[1])
                .input_dilation(&[2])
                .groups(1)
                .flip(true);
            let _ = ops::conv_general(x, w, &o);
            let c1: Conv1d = Conv1d::grouped(4, 8, 3, 2).stride(2).padding(1).dilation(1);
            let c2: Conv2d = Conv2d::new(3, 8, [3, 3]).without_bias();
            let c3: Conv3d = Conv3d::new(3, 8, 2);
            let t1: ConvTranspose1d = ConvTranspose1d::new(4, 2, 3).output_padding(1);
            let t2: ConvTranspose2d = ConvTranspose2d::grouped(4, 2, 3, 2).stride(2);
            let t3: ConvTranspose3d = ConvTranspose3d::new(4, 2, 2);
            let _ = (
                c1.forward(x),
                c2.forward(x),
                c3.forward(x),
                t1.forward(x),
                t2.forward(x),
                t3.forward(x),
            );
            let _ = (
                MaxPool1d::new(2).forward(x),
                MaxPool2d::new(3).stride(2).padding(1).forward(x),
                MaxPool3d::new(2).forward(x),
                AvgPool1d::new(2).forward(x),
                AvgPool2d::new([2, 1]).forward(x),
                AvgPool3d::new(2).forward(x),
            );
        }

        /// MLX's special products and transforms.
        fn special_products(a: &Array, b: &Array, q: &nuvec::Quantized) {
            use nuvec::{QqmmWeight, Quant, QuantMode, ops};
            let _: Array = ops::hadamard_transform(a, Some(0.5));
            let _: Array = ops::segmented_mm(a, b, a);
            let _: Array = ops::block_masked_mm(a, b, 32, Some(a), None, None);
            let _: Array = ops::qqmm(a, b, None);
            let _: Array = ops::qqmm(a, (b, QuantMode::Mxfp8), None);
            let _: Array = ops::qqmm(a, (b, Quant::new(QuantMode::Nvfp4)), None);
            let _: Array = ops::qqmm(a, q, None);
            let _: Array = ops::qqmm(a, QqmmWeight::Scaled(b, a), Some(a));
            let _: QqmmWeight<'_> = q.into();
            let _: Array = ops::gather_qqmm(a, q, None, Some(b), true, None);
            let _: nuvec::Quantized = ops::quantize_scaled(a, b).with_global_scale(a.clone());
            let _: Option<Array> = ops::quantize(a, QuantMode::Nvfp4).global_scale;
            let _: nuvec::Result<(Vec<Vec<usize>>, String)> =
                ops::einsum_path("ij,jk->ik", &[a.clone(), b.clone()]);
        }

        /// MLX's element-wise, shape and creation functions.
        fn op_breadth(a: &Array, b: &Array) {
            use nuvec::{DType, ops};
            let unary: [fn(&Array) -> Array; 39] = [
                ops::erf,
                ops::expm1,
                ops::log1p,
                ops::log2,
                ops::log10,
                ops::tan,
                ops::sinh,
                ops::cosh,
                ops::arccos,
                ops::arccosh,
                ops::arcsin,
                ops::arcsinh,
                ops::arctan,
                ops::arctanh,
                ops::rsqrt,
                ops::floor,
                ops::ceil,
                ops::bitwise_invert,
                ops::square,
                ops::reciprocal,
                ops::degrees,
                ops::radians,
                ops::positive,
                ops::trunc,
                ops::real,
                ops::imag,
                ops::conj,
                ops::logical_not,
                ops::isnan,
                ops::isinf,
                ops::isfinite,
                ops::isposinf,
                ops::isneginf,
                ops::acos,
                ops::atan,
                ops::atleast_1d,
                ops::atleast_2d,
                ops::atleast_3d,
                ops::matrix_transpose,
            ];
            let _ = unary.map(|f| f(a));
            let _: [Array; 9] = [
                ops::arctan2(a, b),
                ops::remainder(a, 2),
                ops::bitwise_and(a, b),
                ops::bitwise_or(a, b),
                ops::bitwise_xor(a, b),
                ops::left_shift(a, 1),
                ops::right_shift(a, 1),
                ops::logical_and(a, b),
                ops::logical_xor(a, true),
            ];
            let _: [Array; 2] = ops::divmod(a, b);
            let _: Array = ops::round(a, 2);
            let _: Array = a.round(0);
            let _ = (
                a.erf(),
                a.square(),
                a.reciprocal(),
                a.moveaxis(0, 1),
                a.swapaxes(0, 1),
            );
            let _ = ops::nan_to_num(a, ops::NanToNum::new().nan(0.0).posinf(1.0).neginf(-1.0));
            let c = ops::CloseOptions::new()
                .rtol(1e-3)
                .atol(0.0)
                .equal_nan(true);
            let _ = (
                ops::isclose(a, b, c),
                ops::allclose(a, b, c),
                ops::array_equal(a, b, true),
            );
            let _ = (ops::clip(a, 0.0, 1.0), ops::count_nonzero(a, .., false));
            let _: [Array; 2] = ops::minmax(a, -1, true);
            let _ = (
                ops::flip(a, None),
                ops::roll(a, &[1], Some(&[0])),
                ops::tile(a, &[2]),
            );
            let _: Vec<Array> = ops::unstack(a, 0);
            let _: Vec<Array> = ops::broadcast_arrays(&[a.clone(), b.clone()]);
            let _ = ops::unflatten(a, 0, &[2, -1]);
            let _ = ops::pad(a, &[(1, 1)], ops::PadMode::Reflect, 0.0);
            let _ = (
                ops::tri(3, None, 0, DType::F32),
                ops::tril(a, 0),
                ops::triu(a, -1),
            );
            let _ = (
                ops::eye(3, Some(4), 1, DType::I32),
                ops::identity(3, DType::F16),
            );
            let _ = (
                ops::diag(a, 0),
                ops::diagonal(a, 0, 0, 1),
                ops::trace(a, 0, 0, 1),
            );
            let _ = ops::linspace(0.0, 1.0, 5, DType::F32);
            let _: Vec<Array> = ops::meshgrid(&[a.clone(), b.clone()], false, "xy");
            let _ = (
                ops::hanning(5),
                ops::hamming(5),
                ops::blackman(5),
                ops::bartlett(5),
            );
            let _ = (ops::tensordot(a, b, &[1], &[0]), ops::tensordot_n(a, b, 1));
            let _ = (
                ops::inner(a, b),
                ops::outer(a, b),
                ops::kron(a, b),
                ops::vecdot(a, b, -1),
            );
            let _ = ops::einsum("ij,jk->ik", &[a.clone(), b.clone()]);
            let _ = (
                ops::diff(a, 1, -1),
                ops::median(a, None, false),
                ops::searchsorted(a, b, true),
            );
            let u: ops::Unique = ops::unique(a, 4, None);
            let _ = (u.values, u.index, u.inverse, u.counts);
            let _ = (
                ops::as_strided(a, &[2], &[1], 0),
                ops::empty(&[2], DType::F32),
                ops::empty_like(a),
            );
            let _ = (
                ops::flatten(a, 0, -1),
                ops::matrix_norm(a, ops::Norm::Fro, None, false),
            );
            let _: bool = ops::issubdtype(DType::F16, ops::DTypeCategory::Floating);
            let _: bool =
                ops::isdtype(DType::I8, "signed integer") && ops::can_cast(DType::I8, DType::I32);
            let _: Option<DType> = ops::result_type(&[DType::I8, DType::F16]);
            let _ = (
                nuvec::nn::gelu(a),
                nuvec::nn::softplus(a),
                nuvec::nn::mish(a),
                nuvec::nn::glu(a, -1),
            );
            let _ = (
                nuvec::nn::elu(a, 1.0),
                nuvec::nn::celu(a, 1.0),
                nuvec::nn::selu(a),
                nuvec::nn::log_sigmoid(a),
            );
            let _ = (
                nuvec::nn::relu2(a),
                nuvec::nn::relu6(a),
                nuvec::nn::leaky_relu(a, 0.01),
                nuvec::nn::softsign(a),
            );
            let _ = (
                nuvec::nn::softshrink(a, 0.5),
                nuvec::nn::hard_shrink(a, 0.5),
                nuvec::nn::hard_tanh(a, -1.0, 1.0),
            );
            let _ = (
                nuvec::nn::hardswish(a),
                nuvec::nn::prelu(a, b),
                nuvec::nn::step(a, 0.0),
            );
            let _ = (nuvec::nn::log_softmax(a, -1), nuvec::nn::softmin(a, -1));
        }

        /// Chat templates and mlx-lm's chat and completion data.
        fn chat(tokenizer: &nuvec::lm::Tokenizer, model: &nuvec::lm::Config) -> Result<()> {
            use nuvec::io::json::Json;
            use nuvec::lm::TokenizerConfig;
            use nuvec::lm::chat::{self, ChatTemplate, RenderOptions};
            use nuvec::lm::tuner::{self, DataOptions, Dataset};
            let config: TokenizerConfig = TokenizerConfig::from_dir("m")?;
            let _: Option<&str> = config.special_token("eos_token");
            let _: &Vec<(String, String)> = &config.templates;
            let t: ChatTemplate = ChatTemplate::from_dir("m")?;
            let t2 = ChatTemplate::from_config(&config)?;
            let _ = ChatTemplate::new("{{ messages }}")?;
            let _: Vec<&str> = t.names().collect();
            let options = RenderOptions::new()
                .generation_prompt(true)
                .continue_final_message(false)
                .tools(Json::Array(vec![]))
                .documents(Json::Array(vec![]))
                .template("default")
                .now(std::time::SystemTime::now())
                .arg("enable_thinking", Json::Bool(false));
            let _: bool = options.has_arg("enable_thinking");
            let _: Result<&str> = t.select(&options);
            let messages = [Json::Null];
            let _: String = t.render(&messages, &options)?;
            let _: Vec<u32> = t2.encode(tokenizer, &messages, &options)?;
            let _: bool = chat::has_thinking(tokenizer);
            let _: RenderOptions = chat::mlx_lm_options(tokenizer, RenderOptions::default());
            let _: Vec<u32> = chat::prompt_ids(
                Some(&t),
                tokenizer,
                "hi",
                Some("s"),
                None,
                RenderOptions::new(),
            )?;
            let eos: Option<u32> = tuner::eos_token_id(tokenizer, &config, model);
            let o = DataOptions {
                mask_prompt: true,
                ..DataOptions::default()
            };
            let (_, _, _, _, _): (
                &String,
                &String,
                &String,
                &String,
                &Option<std::time::SystemTime>,
            ) = (
                &o.text_feature,
                &o.chat_feature,
                &o.prompt_feature,
                &o.completion_feature,
                &o.now,
            );
            let d: Dataset =
                Dataset::from_rows(&messages, tokenizer, Some(&t), eos.unwrap_or(0), &o)?;
            let _ = Dataset::load_with("train.jsonl", tokenizer, None, 0, &o)?;
            let _: Vec<(&[u32], usize)> = d.rows().collect();
            Ok(())
        }

        /// `Projection` is non-exhaustive: matches need a wildcard.
        fn projection(p: &Projection) -> u8 {
            match p {
                Projection::Dense(_) => 0,
                Projection::Quantized(_) => 1,
                Projection::Lora(_) => 2,
                _ => 3,
            }
        }
    }
}

/// Floating-point quantization modes (MXFP4, MXFP8, NVFP4), bit views and E4M3
/// conversions, and the checkpoint side in nuvec-nn and nuvec-lm.
mod spec_055 {
    use std::str::FromStr;

    use nuvec::{Array, DType, GatherQmm, Quant, QuantMode, Quantized, ops};

    const MODES: [QuantMode; 4] = [
        QuantMode::Affine,
        QuantMode::Mxfp4,
        QuantMode::Mxfp8,
        QuantMode::Nvfp4,
    ];
    const NAME: fn(QuantMode) -> &'static str = QuantMode::name;
    const QUANT: [Quant; 3] = [
        Quant::new(QuantMode::Nvfp4),
        Quant::affine(64, 4).group_size(32).bits(8),
        Quant {
            mode: QuantMode::Mxfp8,
            group_size: 32,
            bits: 8,
        },
    ];

    fn quant() {
        let _: Quant = Quant::default();
        let _: Quant = QuantMode::Mxfp4.into();
        let _: Result<QuantMode, _> = QuantMode::from_str("mxfp4");
        let _: String = QuantMode::Nvfp4.to_string();
    }

    fn quantized(w: Array, s: Array) -> nuvec::Result<()> {
        let q = Quantized::new(w, s, None, QuantMode::Mxfp4);
        let _: (&Array, &Array, &Option<Array>, Quant) = (&q.weight, &q.scales, &q.biases, q.quant);
        let _: Array = q.dequantize(DType::BF16);
        const _: fn(Array, Array, Array, i32, i32) -> Quantized = Quantized::affine;
        const _: fn(Array, Array, QuantMode) -> Quantized = Quantized::fp;
        q.check()
    }

    const OPS: [fn(&Array) -> Array; 3] = [
        |x| x.view(DType::U32),
        |x| x.to_fp8(),
        |x| x.from_fp8(DType::F16),
    ];
    const _: fn(&Array, DType) -> Array = ops::view;
    const _: fn(&Array) -> Array = ops::to_fp8;
    const _: fn(&Array, DType) -> Array = ops::from_fp8;
    const _: fn(&Array, &Quantized, Option<&Array>, Option<&Array>, GatherQmm) -> Array =
        ops::gather_qmm;

    fn gather(x: &Array, q: &Quantized, rhs: &Array, scale: &Array) -> Array {
        let o = GatherQmm::default().transpose(true).sorted_indices(true);
        let _: (bool, bool) = (o.transpose, o.sorted_indices);
        x.gather_qmm(
            &q.clone().with_global_scale(scale.clone()),
            None,
            Some(rhs),
            o,
        )
    }

    #[test]
    fn op_names() {
        for name in [
            "view",
            "to_fp8",
            "from_fp8",
            "quantize",
            "quantized_matmul",
            "gather_qmm",
        ] {
            assert!(ops::__op_names().contains(&name), "{name}");
        }
    }

    fn nn(l: &nuvec::nn::Linear, e: &nuvec::nn::Embedding) {
        use nuvec::nn::{QuantizedEmbedding, QuantizedLinear};
        let q = QuantizedLinear::from_linear_with(l, Quant::new(QuantMode::Nvfp4));
        let _: (&Option<Array>, Quant) = (&q.biases, q.quant);
        let _: Quantized = q.quantized();
        let _: Array = q.dequantized_weight(DType::BF16);
        let qe = QuantizedEmbedding::from_embedding_with(e, QuantMode::Mxfp8);
        let _: (&Option<Array>, Quant, Quantized) = (&qe.biases, qe.quant, qe.quantized());
    }

    fn lm(q: &nuvec::lm::Quantization) {
        let _: Quant = q.default;
        let _: &Vec<nuvec::lm::LayerQuant> = &q.layers;
        let l: Option<&nuvec::lm::LayerQuant> = q.for_layer("model.layers.0.mlp.gate");
        let _ = l.map(|l| (&l.path, l.quant, l.global_scale));
    }
    const _: fn(&nuvec::lm::Config) -> Option<&nuvec::lm::Quantization> =
        |c| c.quantization.as_ref();
    const _: fn(&Array) -> Array = nuvec::lm::quant::mxfp4_from_hf_blocks;
    type Weights = std::collections::BTreeMap<String, Array>;
    const _: fn(Weights, nuvec::lm::PackedFormat, Quant) -> nuvec::Result<Weights> =
        nuvec::lm::quant::convert_packed;
    fn packed(q: &nuvec::lm::Quantization) -> u8 {
        match q.packed {
            Some(nuvec::lm::PackedFormat::Awq) => 1,
            Some(nuvec::lm::PackedFormat::Gptq { v1 }) => 2 + u8::from(v1),
            Some(_) => 4,
            None => 0,
        }
    }
}

/// Gpt-oss and Gemma 4: windows and sinks in the attention options,
/// the blocked head-512 plan, `norm_rope_kv`, `power`, RoPE scalings, the activations and
/// the model settings.
mod spec_056 {
    use nuvec::fast::{self, AttentionKernel, AttentionOptions, Rotation};
    use nuvec::nn::{Llama3, LongRope, Rope, RopeScaling, Yarn};
    use nuvec::{Array, ops};

    fn attention(q: &Array, k: &Array, sinks: &Array) {
        let o = AttentionOptions::causal().window(128).sinks(Some(sinks));
        let _: Option<i32> = o.window;
        let _: Array = fast::scaled_dot_product_attention(q, k, k, 0.125, &o);
    }

    fn kernel(k: AttentionKernel) -> i32 {
        match k {
            AttentionKernel::BlockedD512 { rows } => rows,
            _ => 0,
        }
    }

    fn norm_rope_kv(x: &Array, w: &Array, r: Rotation<'_>) -> (Array, Array) {
        fast::norm_rope_kv(x, Some((w, 1e-6)), 1e-6, r, 0, None)
    }

    const _: fn(&Array, &Array) -> Array = |a, b| a.power(b);
    const _: fn(&Array, &Array) -> Array = |a, b| ops::power(a, b);
    const _: fn(&Array, &Array, f32, f32) -> Array = nuvec::nn::swiglu_oai;
    const _: fn(&Array, &Array) -> Array = nuvec::nn::geglu;
    const _: fn(&Array) -> Array = nuvec::nn::gelu_approx;
    const _: fn(&Array, f32) -> Array = nuvec::nn::logit_softcap;

    fn rope() {
        let scalings = [
            RopeScaling::None,
            RopeScaling::Linear { factor: 2.0 },
            RopeScaling::Llama3(Llama3::default()),
            RopeScaling::Yarn(Yarn::default()),
            RopeScaling::LongRope(LongRope::default()),
            RopeScaling::Proportional {
                rotated_dims: 128,
                factor: 1.0,
            },
        ];
        for s in &scalings {
            let _: Option<Array> = s.frequencies(512, 1e6);
            let _: f32 = s.mscale();
            let r = Rope::scaled(512, 1e6, s);
            let _: (f32, Rotation<'_>) = (r.mscale(), r.rotation());
        }
    }

    fn lm(c: &nuvec::lm::Config) {
        let _: &Vec<Option<usize>> = &c.layer_windows;
        let _: bool = c.attention_sinks;
        if let Some(g) = &c.gemma {
            let _: &nuvec::lm::Gemma = g;
            let _ = (
                g.global_head_dim,
                g.global_kv_heads,
                g.k_eq_v,
                g.kv_shared_layers,
            );
            let _ = (g.double_wide_mlp, g.per_layer_input, g.per_layer_vocab);
            let _: (Option<f32>, &(f32, RopeScaling), &(f32, RopeScaling)) =
                (g.final_logit_softcap, &g.sliding_rope, &g.full_rope);
            let _: usize = g.first_shared(c.num_hidden_layers);
            let _ = g.moe.as_ref().map(|m| m.experts_per_token);
        }
        let _ = nuvec::lm::Activation::GeGlu;
        let _ = nuvec::lm::Activation::SwiGluOai {
            alpha: 1.702,
            limit: 7.0,
        };
    }

    #[test]
    fn op_names() {
        assert!(ops::__op_names().contains(&"power"));
    }
}

/// The engine surface: every `nuvec::` item a runtime built on nuvec (such as an inference
/// server's tensor adapter) uses, and the engine items (attention plan, memory statistics, checkpoint footprint, snapshots, the
/// row-independence constant). Changing any of these is a semver event for runtimes.
mod engine_surface {
    use nuvec::fast::{
        AttentionKernel, AttentionMask, AttentionOptions, AttentionPlan, KernelConfig, MetalKernel,
        TemplateArg,
    };
    use nuvec::io::{Footprint, SafeTensors, SaveHandle};
    use nuvec::{
        Array, DType, Device, Element, Error, Result, Stream, async_eval, default_device, eval,
        fast, io, ops, promote_types, random, set_default_stream,
    };

    type M = fn(&Array, &Array) -> Array;

    // Arrays, conversion and creation.
    const _: fn(&[f32], [i32; 2]) -> Array = Array::from_slice;
    const _: fn(f32) -> Array = Array::from;
    const _: fn([i32; 2], DType) -> Array = ops::zeros;
    const _: fn(&Array, DType) -> Array = Array::astype;
    const _: fn(DType, DType) -> DType = promote_types;
    const _: fn(&Array) -> Array = Array::contiguous;
    const _: fn(&Array) -> Array = Array::copy;
    const _: fn(&Array) -> Array = ops::copy;
    const _: fn(&Array) -> Result<Vec<f32>> = Array::to_vec::<f32>;
    fn element<T: Element>() {}
    // Operations, in the forms the adapter calls.
    const OPS: [fn(&Array) -> Array; 12] = [
        |x| x.reshape([2, -1]),
        |x| x.transpose([1, 0]),
        |x| x.squeeze(0),
        |x| x.sum(-1),
        |x| x.max(-1),
        |x| x.logsumexp(-1),
        |x| x.softmax(-1),
        |x| x.argmax(-1),
        |x| x.argsort(-1),
        |x| x.sort(-1),
        |x| x.argpartition(3, -1),
        |x| x.cumsum(-1),
    ];
    const BINARY: [M; 6] = [
        |a, b| a.subtract(b),
        |a, b| a.divide(b),
        |a, b| a.greater(b),
        |a, b| a.take(b, 0),
        |a, b| a.take_along_axis(b, -1),
        |a, b| a.put_along_axis(b, 0.0, -1),
    ];
    const SELECT: fn(&Array, &Array, &Array) -> Array = |m, a, b| m.select(a, b);
    const WHERE: fn(&Array, &Array, &Array) -> Array = |m, a, b| ops::where_(m, a, b);
    const SLICE: fn(&Array) -> Array = |x| x.i((.., 1..3));
    const UPDATE: fn(Array, &Array) -> Array = |x, u| x.at((.., 1..2)).set(u);
    const REPEAT: fn(&Array) -> Array = |x| x.repeat(2, 0);
    const SPLIT: [fn(&Array) -> Vec<Array>; 2] = [|x| x.split(2, -1), |x| x.split_at(&[1], 0)];
    const JOIN: [fn(&[Array]) -> Array; 2] = [|xs| ops::concatenate(xs, 0), |xs| ops::stack(xs, 0)];
    const CONV: M = |x, w| x.conv1d(w, 1, 0, 1, 4);
    // Quantized and gathered (mixture-of-experts) products.
    const QUANT: fn(&Array) -> nuvec::Quantized = |w| w.quantize(nuvec::Quant::affine(64, 4));
    const DEQUANT: fn(&nuvec::Quantized) -> Array = |q| q.dequantize(None);
    const QMM: fn(&Array, &nuvec::Quantized) -> Array = |x, q| x.quantized_matmul(q, true);
    const GQMM: fn(&Array, &nuvec::Quantized, &Array) -> Array = |x, q, i| {
        ops::gather_qmm(
            x,
            q,
            None,
            Some(i),
            nuvec::GatherQmm::default().sorted_indices(true),
        )
    };
    const GMM: fn(&Array, &Array, &Array) -> Array =
        |x, w, i| ops::gather_mm(x, w, None, Some(i), true);
    const ROWS: usize = nuvec::ROW_INDEPENDENT_ROWS;
    // Row-exact products and the grouped-gather rule.
    const ROW_EXACT: fn(fn() -> Array) -> Array = |f| nuvec::with_row_exact(f);
    const IS_ROW_EXACT: fn() -> bool = nuvec::row_exact;
    const GROUPS: fn(usize, usize, nuvec::Quant, nuvec::DType) -> bool = nuvec::GatherQmm::groups;
    // Fused kernels and attention.
    const _: fn(&Array, &Array, &Array, f32, &AttentionOptions<'_>) -> Array =
        fast::scaled_dot_product_attention;
    const _: fn(&[i32], &[i32], &[i32], DType, &AttentionOptions<'_>) -> Result<AttentionPlan> =
        fast::plan_attention;
    const NORMS: [fn(&Array, &Array) -> Array; 1] = [|x, w| fast::rms_norm(x, w, 1e-6)];
    const ADD_NORM: fn(&Array, &Array, &Array) -> (Array, Array) =
        |x, r, w| fast::add_rms_norm(x, r, w, 1e-6);
    const ROPE: fn(&Array, &Array) -> Array =
        |x, o| fast::rope(x, 64, false, Some(1e4), 1.0, o, None);

    fn options(m: &Array, s: &Array) -> [AttentionOptions<'static>; 0] {
        let _ = AttentionOptions::causal()
            .mask(m)
            .sinks(s)
            .window(128)
            .max_score_bytes(512 << 20);
        let _: AttentionOptions<'_> = AttentionMask::None.into();
        let o = AttentionOptions::default();
        let _: (
            AttentionMask<'_>,
            Option<&Array>,
            Option<i32>,
            Option<usize>,
        ) = (o.mask, o.sinks, o.window, o.max_score_bytes);
        []
    }

    fn plan_fields(p: AttentionPlan) -> (AttentionKernel, usize, usize, bool) {
        (
            p.kernel,
            p.scratch_bytes,
            p.max_intermediate_bytes,
            p.capped,
        )
    }

    fn kernels(k: AttentionKernel) -> i32 {
        match k {
            AttentionKernel::Vector {
                passes,
                blocks,
                dispatches,
            } => i32::from(passes) + blocks + dispatches,
            AttentionKernel::Tiled => 1,
            AttentionKernel::Composed => 2,
            AttentionKernel::ComposedBlocks { rows } => rows,
            _ => 0,
        }
    }

    // Custom kernels.
    const _: fn(&str, &[&str], &[&str], &str) -> MetalKernel = MetalKernel::new;
    const _: fn(&MetalKernel, &[Array], &[(&[i32], DType)], &KernelConfig) -> Vec<Array> =
        MetalKernel::call;
    fn template_args() -> [TemplateArg; 2] {
        [TemplateArg::Int(4), TemplateArg::DType(DType::F16)]
    }

    // Compilation, evaluation, streams and random numbers.
    fn compiled() -> impl Fn(&Array) -> Result<Array> {
        nuvec::compile(|x: &Array| x.exp())
    }
    const _: fn(&[Array]) -> Result<()> = |xs| eval(xs);
    const _: fn(&[Array]) -> Result<()> = |xs| async_eval(xs);
    const _: fn(Stream) = set_default_stream;
    const _: fn() -> Device = default_device;
    const _: fn(Device) -> Stream = Stream::default_for;
    const _: fn() -> Device = Device::cpu;
    const _: fn(u64) -> Array = random::key;
    const _: fn(&Array, &Array) -> Array = |l, k| random::categorical(l, -1, k);

    // Memory controls and statistics, device facts, captures, the kernel profile.
    #[allow(dead_code)]
    fn memory_and_metal() -> Result<()> {
        use nuvec::memory::{self, MemoryStats};
        use nuvec::metal::{self, DeviceInfo};
        let m: MemoryStats = memory::stats();
        let _: [usize; 12] = [
            m.active,
            m.peak,
            m.active_with_mapped,
            m.peak_with_mapped,
            m.cache,
            m.memory_limit,
            m.cache_limit,
            m.wired_limit,
            m.wired,
            m.mapped,
            m.wired_mapped,
            m.system_allocations as usize,
        ];
        let _: [usize; 3] = [
            memory::active_memory(),
            memory::peak_memory(),
            memory::cache_memory(),
        ];
        let _: usize = memory::set_memory_limit(1);
        let _: usize = memory::set_cache_limit(1);
        let _: usize = memory::set_wired_limit(0)?;
        let _: bool = memory::can_wire();
        let _: u64 = memory::physical_memory();
        let _: Option<usize> = memory::available_memory();
        memory::clear_cache();
        memory::reset_peak_memory();
        let _: metal::MetallibMode = metal::METALLIB_MODE;
        let _: bool = metal::is_available();
        let info: Option<&'static DeviceInfo> = metal::device_info();
        if let Some(info) = info {
            let _: (&str, &str, Option<u32>, Option<char>, u64, u64, usize) = (
                &info.name,
                &info.architecture,
                info.generation,
                info.class,
                info.recommended_working_set,
                info.physical_memory,
                info.max_threads_per_threadgroup,
            );
        }
        metal::start_capture("run.gputrace")?;
        metal::stop_capture();
        let _: bool = metal::profile::enabled();
        let _: Vec<(String, u64, f64)> = metal::profile::report();
        metal::profile::reset();
        Ok(())
    }

    // Checkpoints: loading, saving, footprints and asynchronous saves.
    const _: fn(&str) -> Result<SafeTensors> = |p| io::load_safetensors(p);
    const _: fn(&str, fn(&str) -> bool) -> Result<SafeTensors> =
        |p, keep| io::load_safetensors_filtered(p, keep);
    const _: fn(&str, &str) -> Result<()> = |s, d| io::align_safetensors(s, d);
    const _: fn(&str, &str, fn(&str) -> bool) -> Result<SafeTensors> =
        |p, c, keep| io::load_safetensors_cached(p, c, keep);
    const _: fn(&str, &[(&str, &Array)], &[(&str, &str)]) -> Result<()> =
        |p, t, m| io::save_safetensors(p, t, m);
    const _: fn(&str) -> Result<Footprint> = |p| io::safetensors_footprint(p);
    const _: fn(&str, fn(&str) -> bool) -> Result<Footprint> =
        |p, keep| io::safetensors_footprint_filtered(p, keep);
    const _: fn(&str) -> Result<Vec<io::TensorInfo>> = |p| io::safetensors_tensors(p);
    const _: fn(io::TensorInfo) -> (String, DType, Vec<usize>, usize) =
        |t| (t.name, t.dtype, t.shape, t.bytes);
    // MLX's `depends`.
    const _: fn(&Array, &[Array]) -> Array = |x, d| nuvec::ops::depends(x, d);
    // Storage identity (aliasing checks) and floor division (Python's `//`).
    const _: fn(&Array) -> Option<usize> = Array::buffer_id;
    const _: fn(&Array, &Array) -> Array = |a, b| a.floor_divide(b);
    const _: fn(&Array, &Array) -> Array = |a, b| nuvec::ops::floor_divide(a, b);
    const _: fn(&Array, &Array) -> Array = |a, b| a.power(b);
    const _: fn(&Array, &Array) -> Array = |a, b| nuvec::ops::power(a, b);
    const _: fn(&str, &[(&str, &Array)], &[(&str, &str)]) -> SaveHandle =
        |p, t, m| io::save_safetensors_async(p, t, m);
    const _: fn(SaveHandle) -> Result<()> = SaveHandle::wait;
    fn footprint(f: Footprint) -> (u64, u64, u64) {
        (f.mapped, f.copied, f.transient)
    }

    // Errors the adapter maps.
    fn error(e: Error) -> bool {
        matches!(e, Error::InvalidArgument(_) | Error::OutOfMemory { .. })
    }

    #[test]
    fn the_engine_items_work_together() {
        let x = nuvec::array![[1.0, 2.0], [3.0, 4.0]];
        let plan = fast::plan_attention(
            &[1, 2, 4, 64],
            &[1, 1, 9, 64],
            &[1, 1, 9, 64],
            DType::F32,
            &AttentionOptions::causal(),
        )
        .unwrap();
        assert!(plan_fields(plan).1 < usize::MAX);
        assert_eq!(x.copy().to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0, 4.0]);
        const { assert!(ROWS >= 8) };
        let _ = (
            OPS, BINARY, SELECT, WHERE, SLICE, UPDATE, REPEAT, SPLIT, JOIN, CONV,
        );
        let _ = (
            QUANT, DEQUANT, QMM, GQMM, GMM, NORMS, ADD_NORM, ROPE, kernels, footprint,
        );
        let _ = (options, template_args, compiled, error, element::<f32>);
    }
}

/// Rotation at each sequence's own positions.
mod spec_076 {
    use nuvec::Array;
    use nuvec::fast::{self, Rotation};

    fn norm_rope_at(x: &Array, w: &Array, r: Rotation<'_>, at: &Array) -> Array {
        fast::norm_rope_at(x, Some((w, 1e-6)), r, at)
    }

    #[test]
    fn the_items_exist() {
        let _ = norm_rope_at;
    }
}

mod spec_077 {
    use nuvec::{Array, fast};

    const _: fn(&Array, i32, bool) -> (Array, Array) = fast::moe_route;
    const _: fn(&Array, &Array) -> Array = fast::weighted_sum;

    #[test]
    fn the_items_exist() {}
}

mod spec_078 {
    use nuvec::{Array, fast};

    const _: fn(&Array, &Array, &Array, bool) -> (Array, Array) = fast::causal_conv1d;

    #[test]
    fn the_items_exist() {}
}

mod spec_079 {
    use nuvec::{Array, fast};

    fn residual(h: &Array, x: &Array, w: &Array, scale: &Array) -> (Array, Option<Array>) {
        let _: (Array, Option<Array>) = fast::residual_rms_norm(h, x, (w, 1e-6), None, None);
        fast::residual_rms_norm(h, x, (w, 1e-6), scale, Some((w, 1e-6)))
    }

    #[test]
    fn the_items_exist() {
        let _ = residual;
    }
}

mod spec_099_100 {
    use std::collections::BTreeMap;
    use std::path::Path;

    use nuvec::lm::{KvCache, Model};
    use nuvec::{Array, Result, fast};

    #[test]
    fn the_items_exist() {
        const _: fn(&Array, &Array, &Array, &Array, &Array, &Array, &Array) -> (Array, Array) =
            fast::ssm_update;
        const _: fn(
            &Array,
            &Array,
            &Array,
            &Array,
            &Array,
            &Array,
            Option<&Array>,
        ) -> (Array, Array) = fast::ssm_scan;
        let _ =
            |p: &Path, m: &Model, c: &[KvCache], meta: &BTreeMap<String, String>| -> Result<()> {
                nuvec::lm::save_prompt_cache(p, m, c, meta)
            };
        let _ = |p: &Path, m: &Model| -> Result<(Vec<KvCache>, BTreeMap<String, String>)> {
            nuvec::lm::load_prompt_cache(p, m)
        };
    }
}

mod spec_210 {
    use nuvec::metal::{NAX_MODE, NaxMode};

    const _: NaxMode = NAX_MODE;
    const _: bool = matches!(NAX_MODE, NaxMode::Precompiled | NaxMode::RuntimeSource);
}

mod spec_231 {
    use nuvec::data::{Batches, Shuffle};
    use nuvec::{Array, Result};

    const _: fn(usize) -> Batches = Batches::new;
    const _: fn(Batches, u32) -> Batches = Batches::shuffle;
    const _: fn(Batches) -> Batches = Batches::drop_last;
    const _: fn(u32) -> Shuffle = Shuffle::new;
    const _: fn(&mut Shuffle, &mut [usize]) = Shuffle::shuffle::<usize>;

    fn epoch<'a>(
        x: &'a Array,
        y: &'a Array,
    ) -> Result<impl ExactSizeIterator<Item = [Array; 2]> + 'a> {
        Batches::new(32).iter([x, y])
    }
}

mod spec_233 {
    use nuvec::{Array, Result, data::Batches, io::NpyRows};
    const _: fn(&NpyRows, std::ops::Range<usize>) -> Result<Array> = NpyRows::read;
    const _: fn(&NpyRows) -> usize = NpyRows::row_bytes;
    fn epoch<'a>(
        x: &'a NpyRows,
        y: &'a NpyRows,
    ) -> Result<impl ExactSizeIterator<Item = Result<[Array; 2]>> + 'a> {
        Batches::new(32).read_npy([x, y], 1 << 20)
    }
}

mod spec_234 {
    use nuvec::{Array, Result, data::Batches, io::NpyRows};
    fn epoch<'a>(
        x: &'a NpyRows,
        y: &'a NpyRows,
    ) -> Result<impl ExactSizeIterator<Item = Result<[Array; 2]>> + 'a> {
        Batches::read_npy_by_bytes([x, y], 1 << 20)
    }
}

mod spec_238 {
    use nuvec::{Array, Result, data::Batches, io::NpyRows};
    fn epoch<'a>(
        x: &'a NpyRows,
        y: &'a NpyRows,
    ) -> Result<impl ExactSizeIterator<Item = Result<[Array; 2]>> + 'a> {
        Batches::new(4096).read_npy_up_to([x, y], 16 << 20)
    }
}

mod spec_425 {
    use nuvec::fft::{self, Norm, Stft};
    use nuvec::{Array, DType};
    type One = fn(&Array, Option<i32>, i32, Norm) -> Array;
    const _: [One; 6] = [
        fft::fft,
        fft::ifft,
        fft::rfft,
        fft::irfft,
        fft::hfft,
        fft::ihfft,
    ];
    type Several = fn(&Array, Option<&[i32]>, [i32; 2], Norm) -> Array;
    const _: [Several; 4] = [fft::fftn, fft::ifftn, fft::rfftn, fft::irfftn];
    const _: [fn(&Array, [i32; 1]) -> Array; 2] = [fft::fftshift, fft::ifftshift];
    const _: [fn(i32, f64, DType) -> Array; 2] = [fft::fftfreq, fft::rfftfreq];
    const _: fn(&Array, &Stft) -> Array = fft::stft;
    const _: fn(&Array, &Stft, Option<i32>) -> Array = fft::istft;
    const _: fn(&Array, &Stft) -> Array = fft::spectrogram;
}

#[cfg(feature = "lm")]
mod owned_text {
    use nuvec::lm::{GenerateOptions, Model, SpeculativeStats, TextGeneration, TokenGeneration};
    const _: for<'a> fn(&'a Model, &[u32], GenerateOptions) -> nuvec::Result<TokenGeneration<'a>> =
        |m, ids, o| m.generate(ids, o);
    const _: fn(TokenGeneration<'_>) -> TokenGeneration<'static> = |t| t.into_owned();
    const _: fn(&TextGeneration<'_>) -> Option<SpeculativeStats> = |t| t.draft_stats();
    const _: fn(TextGeneration<'_>) -> TextGeneration<'static> = |t| t.into_owned();
    const _: for<'a> fn(&'a TextGeneration<'static>) -> &'a [u32] = |t| t.token_ids();
}

#[cfg(feature = "lm")]
mod speech_features {
    use nuvec::Array;
    use nuvec::speech::{self, LogMel};
    const _: fn(i32) -> LogMel = LogMel::whisper;
    const _: fn(i32, i32, i32, i32) -> LogMel = LogMel::nemo;
    const _: fn(&LogMel, &Array) -> Array = LogMel::features;
    const _: fn(LogMel, f32) -> LogMel = LogMel::guard;
    const _: fn(i32, i32, i32) -> Array = speech::mel_filters;
    const _: i32 = speech::SAMPLE_RATE;
    const _: fn(nuvec::DType) -> nuvec::DType = speech::weight_dtype;
    const _: fn(&[f32], u32) -> nuvec::Result<Vec<f32>> = speech::resample;
    const _: fn(&'static str) -> nuvec::Result<Array> = |p| speech::read_wav(p);

    use nuvec::speech::parakeet::{self, Parakeet};
    use nuvec::speech::whisper::Whisper;
    use nuvec::speech::{Segment, Token, Transcriber, Transcript, Word};
    const _: fn(&str) -> nuvec::Result<Parakeet> = Parakeet::from_hub;
    const _: fn(&'static str, nuvec::DType) -> nuvec::Result<Parakeet> =
        |p, d| Parakeet::open(p, d);
    const _: fn(&Parakeet, &Array) -> nuvec::Result<Transcript> = Parakeet::transcribe;
    const _: fn(&Parakeet, &Array) -> Array = Parakeet::encode;
    const _: fn(&Parakeet, &Array) -> nuvec::Result<Transcript> = Parakeet::decode;
    const _: fn(&Parakeet) -> &LogMel = Parakeet::front_end;
    const _: fn(&Parakeet) -> f32 = Parakeet::frame_seconds;
    const _: (i32, i32) = (parakeet::WINDOW_SECONDS, parakeet::OVERLAP_SECONDS);
    const _: fn(Transcript) -> (String, Vec<Segment>, Vec<Word>, Vec<Token>, Option<String>) =
        |t| (t.text, t.segments, t.words, t.tokens, t.language);
    const _: fn(&str) -> nuvec::Result<Whisper> = Whisper::from_hub;
    const _: fn(&'static str, nuvec::DType) -> nuvec::Result<Whisper> = |p, d| Whisper::open(p, d);
    const _: fn(Whisper, &str) -> nuvec::Result<Whisper> = Whisper::language;
    const _: fn(&Whisper, &Array) -> nuvec::Result<Transcript> = Whisper::transcribe;
    const _: fn(&Whisper, &Array) -> Array = Whisper::encode;
    const _: fn(&Whisper, &Array, &[u32]) -> nuvec::Result<Array> = Whisper::logits;
    const _: fn(&Whisper) -> &LogMel = Whisper::front_end;
    const _: fn(&str) -> nuvec::Result<Transcriber> = Transcriber::from_hub;
    const _: fn(&'static str) -> nuvec::Result<Transcriber> = |p| Transcriber::open(p);
    const _: fn(&Transcriber, &Array) -> nuvec::Result<Transcript> = Transcriber::transcribe;
    const _: fn(Transcriber, &str) -> nuvec::Result<Transcriber> = Transcriber::language;
}

/// Sessions, contexts, constraints and what reads the output.
#[cfg(feature = "lm")]
mod spec_416 {
    use std::ops::Range;

    use nuvec::io::json::Json;
    use nuvec::io::{FileRows, LazyFile, LazySafetensors, TensorInfo};
    use nuvec::lm::chat::{ChatTemplate, RenderOptions};
    use nuvec::lm::constrain::{GrammarCompiler, TokenMask};
    use nuvec::lm::generate::{FinishReason, Generation};
    use nuvec::lm::{
        Constraint, Context, GenerateOptions, Grammar, LocalModel, Model, OutputEvent,
        OutputFormat, OutputParser, Segment, Session, TokenGeneration, Tokenizer, ToolChoice,
    };
    use nuvec::{Array, DType, Result};

    const _: fn(&Model) -> Context = Context::new;
    const _: fn(&Context) -> &[u32] = Context::tokens;
    const _: fn(&Context) -> usize = Context::nbytes;
    const _: fn(&mut Context, &Model, &[u32], usize) -> Result<()> = Context::read;
    const _: fn(&mut Context, &Model, &[u32], usize) -> Result<Array> = Context::logits;
    const _: fn(&mut Context) = Context::checkpoint;
    const _: fn(&Context, usize) -> usize = Context::reach;
    const _: fn(&mut Context, usize) -> Result<usize> = Context::rewind;
    const _: fn(&mut Context, usize) -> Result<Segment> = Context::detach;
    const _: fn(&mut Context, &Segment) -> Result<()> = Context::attach;
    const _: fn(&mut Context) -> Result<()> = Context::shrink;
    const _: fn(&Context, &'static str, &Model) -> Result<()> = |c, p, m| c.save(p, m);
    const _: fn(&'static str, &Model) -> Result<Context> = |p, m| Context::load(p, m);
    const _: fn(&Segment) -> (usize, &[u32], usize) = |s| (s.start(), s.tokens(), s.nbytes());
    const _: fn(&Model) -> bool = Model::rewinds_freely;

    const _: fn() -> Session = Session::new;
    const _: fn(Context) -> Session = Session::from_context;
    const _: fn(&Session) -> Result<Option<Context>> = Session::context;
    const _: fn(&Session, &'static str, &Model) -> Result<()> = |s, p, m| s.save(p, m);
    const _: fn(&'static str, &Model) -> Result<Session> = |p, m| Session::load(p, m);
    const _: for<'a> fn(&'a Model, Context, &[u32], GenerateOptions) -> Result<Generation<'a>> =
        |m, c, ids, o| nuvec::lm::generate::generate_from(m, c, ids, o);
    const _: fn(Generation<'_>) -> Context = |g| g.into_context();
    const _: fn(&TokenGeneration<'_>) -> usize = |g| g.cached_tokens();

    const _: fn(&str) -> Result<Grammar> = Grammar::json_schema;
    const _: fn(&LocalModel, &[Json], ToolChoice<'_>) -> Result<Constraint> =
        LocalModel::tool_calls;
    const _: fn(&Tokenizer, &[u32]) -> Result<GrammarCompiler> = GrammarCompiler::new;
    const _: fn(&GrammarCompiler, &Grammar) -> Result<Constraint> = GrammarCompiler::compile;
    const _: fn(&mut Constraint) -> Result<TokenMask> = Constraint::mask;
    const _: fn(&mut Constraint, u32) -> Result<()> = Constraint::accept;
    const _: fn(&Constraint) -> bool = Constraint::is_done;
    const _: fn(&TokenMask, u32) -> bool = TokenMask::allows;
    const _: fn(&TokenMask) -> &[u32] = TokenMask::words;

    const _: fn(Option<&str>, &Tokenizer) -> OutputFormat = OutputFormat::detect;
    const _: fn(&mut OutputParser, u32, &str, usize) -> Vec<OutputEvent> = OutputParser::push;
    const _: fn(&mut OutputParser, &FinishReason) -> Vec<OutputEvent> = OutputParser::finish;

    const _: fn(&Tokenizer, &str, &[Range<usize>]) -> (Vec<u32>, Vec<Range<usize>>) =
        Tokenizer::encode_spans;
    const _: fn(RenderOptions, bool) -> RenderOptions = RenderOptions::control_tokens;
    fn literal(t: &ChatTemplate, tokenizer: &Tokenizer, o: &RenderOptions) -> Result<String> {
        Ok(t.render_literal(tokenizer, &[], o)?.0)
    }

    const _: fn(&FileRows, &Array) -> Array = FileRows::take;
    const _: fn(&'static str) -> Result<LazyFile> = |p| LazyFile::open(p);
    const _: fn(&LazyFile, u64, DType, &[usize]) -> Result<Array> = LazyFile::array;
    const _: fn(&LazyFile, u64, DType, &[usize], (usize, usize)) -> Result<Array> =
        LazyFile::array_with_room;
    const _: fn(&'static str) -> Result<LazySafetensors> = |p| LazySafetensors::open(p);
    const _: for<'a> fn(&'a LazySafetensors, &str) -> Option<&'a TensorInfo> =
        LazySafetensors::info;
    const _: fn(&LazySafetensors, &str) -> Result<Array> = LazySafetensors::tensor;
    const _: fn(&LazySafetensors, &str, (usize, usize)) -> Result<Array> =
        LazySafetensors::tensor_with_room;
}

/// What a scheduler does with contexts.
#[cfg(feature = "lm")]
mod spec_426 {
    use nuvec::lm::{Checkpoint, Context, Hidden, Model, Reading, Step};
    use nuvec::{Array, Result};

    const _: fn(&mut Context, &Model, &[u32], Hidden<'_>) -> Result<Reading> = Context::begin;
    const _: fn(&mut Reading, usize) -> Result<bool> = Reading::advance;
    const _: fn(Reading) -> Result<(Context, Option<Array>)> = Reading::finish;
    const _: fn(Reading) -> Context = Reading::cancel;
    const _: fn(&Model, &mut [&mut Context], &Array, Hidden<'_>) -> Result<Step> = Context::decode;
    const _: fn(&mut Context, &Model, &[u32], Hidden<'_>) -> Result<Step> = Context::verify;
    const _: fn(Step) -> (Array, Option<Array>) = |s| (s.logits, s.hidden);
    const _: [Hidden<'static>; 3] = [Hidden::None, Hidden::Last, Hidden::Layers(&[0])];
    const _: fn(&Context) -> Checkpoint = Context::snapshot;
    const _: fn(&mut Context, &Checkpoint) -> Result<()> = Context::restore;
    const _: fn(&Checkpoint) -> (usize, usize) = |c| (c.position(), c.nbytes());
    const _: fn(&Context, &Model, usize, usize) -> usize = Context::read_bytes;
    const _: fn(&Context, &Model, usize) -> usize = Context::verify_bytes;
    const _: fn(&mut Context, &Model, usize) -> Result<()> = Context::reserve;
}

/// Encoders that classify pairs of texts.
#[cfg(feature = "lm")]
mod classifier {
    use nuvec::lm::SequenceClassifier;
    use nuvec::{Array, Result};

    const _: fn(&'static str) -> Result<SequenceClassifier> = |p| SequenceClassifier::load(p);
    const _: fn(&SequenceClassifier) -> (&[String], usize) = |c| (c.labels(), c.max_tokens());
    const _: fn(&SequenceClassifier, &Array, &Array, Option<&Array>) -> Result<Array> =
        SequenceClassifier::logits;
}

/// A decoding step's attention over caches of their own.
mod attention_step {
    use nuvec::{Array, fast};
    use std::ops::RangeInclusive;

    type Caches = Vec<[Array; 2]>;
    type Spans<'a> = &'a [RangeInclusive<usize>];
    type New<'a> = Option<[&'a Array; 2]>;
    type Sinks<'a> = Option<&'a Array>;
    const _: fn(&Array, New<'_>, Caches, Spans<'_>, f32, Sinks<'_>) -> (Array, Caches) =
        fast::attention_step;
}
