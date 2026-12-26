//! GPU dispatches of operations that promise few. The counter is the process's, so the tests
//! take turns; skipped without a Metal device.

mod common;

use std::sync::{Mutex, PoisonError};

use nuvec_core::{Array, DType, Device, Stream, fast, ops, set_default_stream};

static TURN: Mutex<()> = Mutex::new(());

/// The dispatches evaluating `f`'s result encodes (its inputs evaluated first).
fn dispatches(inputs: &[&Array], f: impl FnOnce() -> Array) -> u64 {
    for a in inputs {
        a.eval().unwrap();
    }
    let before = nuvec_core::__gpu_dispatches();
    f().eval().unwrap();
    nuvec_core::__gpu_dispatches() - before
}

#[test]
fn fused_decode_operations_are_one_dispatch() {
    let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    if common::require_gpu().is_none() {
        return;
    }
    set_default_stream(Stream::default_for(Device::gpu(0)));
    let rotation = fast::Rotation {
        dims: 64,
        traditional: false,
        base: Some(10000.0),
        scale: 1.0,
        freqs: None,
    };
    let (b, h, d) = (4, 2, 64);
    // The projection's layout `[B, 1, H, D]` as `[B, H, 1, D]`.
    let x = ops::ones([b, 1, h, d], DType::BF16).transpose([0, 2, 1, 3]);
    let w = ops::ones([d], DType::BF16);
    let positions = Array::from([3i32, 9, 0, 17]);
    let ins = [&x, &w, &positions];
    let n = dispatches(&ins, || {
        fast::norm_rope_at(&x, Some((&w, 1e-6)), rotation, &positions)
    });
    assert_eq!(n, 1, "norm_rope_at");
    // A Qwen 3 MoE layer's glue at one token (128 experts, 8 per token, bfloat16): the
    // routing and the weighting are one kernel each, where the composition takes 6.
    let probs = ops::ones([1, 1, 128], DType::BF16).softmax(-1);
    let experts = ops::ones([1, 1, 8, 2048], DType::BF16);
    let w = ops::ones([1, 1, 8], DType::BF16);
    let n = dispatches(&[&probs], || fast::moe_route(&probs, 8, true).1);
    assert_eq!(n, 1, "moe_route");
    let n = dispatches(&[&probs], || {
        let top = probs.argpartition(-8, -1).i((.., .., -8..));
        let scores = probs.take_along_axis(&top, -1);
        scores.divide(scores.sum_keepdims(-1))
    });
    assert_eq!(n, 4, "routing composed: argsort, take, sum, divide");
    let n = dispatches(&[&experts, &w], || fast::weighted_sum(&experts, &w));
    assert_eq!(n, 1, "weighted_sum");
    let n = dispatches(&[&experts, &w], || {
        experts.multiply(w.expand_dims(-1)).sum(-2)
    });
    assert_eq!(n, 2, "weighting composed: multiply, sum");
    // Gemma 4's post-MLP chain (norm, residual add, layer scalar, next norm): one kernel,
    // where the composition takes 4.
    let h = ops::ones([1, 1, 2816], DType::BF16);
    let f = ops::ones([1, 1, 2816], DType::BF16);
    let w = ops::ones([2816], DType::BF16);
    let scale = ops::ones([1], DType::BF16);
    let ins = [&h, &f, &w, &scale];
    let n = dispatches(&ins, || {
        let (s, n) = fast::residual_rms_norm(&h, &f, (&w, 1e-6), &scale, Some((&w, 1e-6)));
        s.add(n.unwrap())
    });
    assert_eq!(n, 2, "residual_rms_norm and the add of its outputs");
    let n = dispatches(&ins, || {
        let s = h.add(fast::rms_norm(&f, &w, 1e-6)).multiply(&scale);
        s.add(fast::rms_norm(&s, &w, 1e-6))
    });
    assert_eq!(
        n, 5,
        "composed: rms_norm, add, multiply, rms_norm, and the add"
    );
    // Gated DeltaNet's convolution at one token: one kernel for the outputs and the state.
    let x = ops::ones([4, 1, 64], DType::BF16);
    let w = ops::ones([64, 4, 1], DType::BF16);
    let state = ops::zeros([4, 3, 64], DType::BF16);
    let n = dispatches(&[&x, &w, &state], || {
        let (y, state) = fast::causal_conv1d(&x, &w, &state, true);
        nuvec_core::eval(&[y.clone(), state]).unwrap();
        y
    });
    assert_eq!(n, 1, "causal_conv1d");
}

#[test]
fn transforms_are_whole_dispatches() {
    let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    use nuvec_core::fft::{self, Norm, Stft};
    if common::require_gpu().is_none() {
        return;
    }
    let along = |n: i32, axis: i32| {
        let shape = if axis == 0 { [n, 6] } else { [6, n] };
        let x = ops::ones(shape, DType::F32);
        dispatches(&[&x], || fft::rfft(&x, None, axis, Norm::Ortho))
    };
    // One pass, on any axis and with any scale; two past the threadgroup's memory. A
    // convolution for a length with a large prime factor: one pass, or two transforms.
    for (n, count) in [(400, 1), (8192, 1), (16_384, 2), (1009, 1), (10_007, 4)] {
        assert_eq!(along(n, 1), count, "{n}");
        assert_eq!(along(n, 0), count, "{n} along the first axis");
    }
    // Overlapping windows are read where they lie.
    let (x, w) = (
        ops::ones([16_000], DType::F32),
        ops::ones([400], DType::F32),
    );
    let options = Stft::new(400).hop(160).window(&w).center(false);
    assert_eq!(dispatches(&[&x, &w], || fft::stft(&x, &options)), 1);
}

/// However many sequences a step has, their caches are written in one dispatch and attended
/// to in another (two for long ones), also when some leave: none is copied.
#[test]
fn an_attention_step_is_one_write_and_one_attention() {
    let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    if common::require_gpu().is_none() {
        return;
    }
    set_default_stream(Stream::default_for(Device::gpu(0)));
    let cache = |n: i32| [(); 2].map(|()| ops::zeros([1, 2, n, 64], DType::BF16));
    let mut caches: Vec<[Array; 2]> = (0..5).map(|_| cache(256)).collect();
    for c in caches.iter().flatten() {
        c.eval().unwrap();
    }
    let mut left = Vec::new();
    for step in 0..6usize {
        if step == 3 {
            left.push(caches.remove(1)); // held, and no longer part of the steps
        }
        let new = ops::ones([caches.len() as i32, 2, 1, 64], DType::BF16);
        let spans = vec![0..=step; caches.len()];
        let mut written = Vec::new();
        let n = dispatches(&[&new], || {
            let taken = std::mem::take(&mut caches);
            let (out, next) =
                fast::attention_step(&new, Some([&new; 2]), taken, &spans, 0.125, None);
            written = next;
            nuvec_core::async_eval(&written).unwrap();
            out
        });
        assert_eq!(n, 2, "step {step}");
        caches = written;
    }
    let steps_in = |cache: &Array| {
        let sum = cache.i((0, 0, .., 0)).sum(..).astype(DType::F32);
        sum.item::<f32>().unwrap()
    };
    assert_eq!(steps_in(&left[0][0]), 3.0, "the one that left");
    // A cache that someone still holds, as an array or a view, keeps its content; the others
    // of the step are its siblings and do not matter.
    let (held, view) = (caches[0][0].clone(), caches[1][1].i((.., 1..)));
    let new = ops::ones([4, 2, 1, 64], DType::BF16);
    let spans = vec![0..=6; 4];
    let (out, next) = fast::attention_step(&new, Some([&new; 2]), caches, &spans, 0.125, None);
    nuvec_core::eval(&(out, next.clone())).unwrap();
    assert_eq!((steps_in(&held), steps_in(&next[0][0])), (6.0, 7.0));
    assert_eq!((steps_in(&view), steps_in(&next[1][1])), (6.0, 7.0));
}
