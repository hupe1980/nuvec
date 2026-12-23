//! `nuvec-nn`'s layers against `mlx.nn` 0.33.0: seeded initialisation, forward values and
//! gradients (parameters and inputs), in training and evaluation mode, recorded by
//! `scripts/fixtures/nn_layer_fixtures.py` (`just nn-layer-fixtures`) on MLX's CPU device.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use nuvec::{Array, DType, Device, random, value_and_grad, with_stream};
use nuvec_nn::{
    Alibi, AvgPool1d, AvgPool2d, AvgPool3d, BatchNorm, Bilinear, Dropout2d, Dropout3d, GroupNorm,
    Gru, Identity, InstanceNorm, Lstm, MaxPool2d, MaxPool3d, Module, MultiHeadAttention,
    MultiHeadAttentionOptions, Rnn, SinusoidalPositionalEncoding, Transformer,
    TransformerDecoderLayer, TransformerEncoder, TransformerEncoderLayer, TransformerOptions,
    Upsample, UpsampleMode, gelu, relu,
};

fn fixtures() -> &'static BTreeMap<String, Array> {
    static F: OnceLock<BTreeMap<String, Array>> = OnceLock::new();
    F.get_or_init(|| {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/mlx_nn_layers.safetensors"
        );
        nuvec_io::load_safetensors(path).unwrap().tensors
    })
}

fn get(name: &str) -> Array {
    fixtures()
        .get(name)
        .unwrap_or_else(|| panic!("no fixture {name}"))
        .clone()
}

/// The tensors `<case>.<kind>.*`, by the rest of their names.
fn group(case: &str, kind: &str) -> BTreeMap<String, Array> {
    let prefix = format!("{case}.{kind}.");
    fixtures()
        .iter()
        .filter_map(|(k, v)| k.strip_prefix(&prefix).map(|r| (r.to_owned(), v.clone())))
        .collect()
}

/// The tensors `<case>.<kind>.0`, `.1`, … in order.
fn list(case: &str, kind: &str) -> Vec<Array> {
    let g = group(case, kind);
    (0..g.len()).map(|i| g[&i.to_string()].clone()).collect()
}

fn f32s(a: &Array) -> Vec<f32> {
    a.astype(DType::F32).to_vec::<f32>().unwrap()
}

/// Equal to MLX within `rel`, relative to the largest expected magnitude (at least 1):
/// float32 rounding differs between implementations by a fraction of the tensor's scale.
fn close(got: &Array, expected: &Array, rel: f32, what: &str) {
    assert_eq!(got.shape(), expected.shape(), "{what}: shape");
    let e = f32s(expected);
    let scale = e.iter().fold(1.0f32, |m, y| m.max(y.abs()));
    for (i, (x, y)) in f32s(got).iter().zip(&e).enumerate() {
        assert!(
            (x - y).abs() <= rel * scale,
            "{what}[{i}]: {x} vs MLX {y} (scale {scale})"
        );
    }
}

type Call<M> = fn(&M, &[Array]) -> Vec<Array>;

/// Replays case `name` on the CPU and, when it is another device, on the default device:
/// the seeded initialisation of `make()` bit for bit (names and values), then, with MLX's
/// leaves loaded, the outputs and the gradients of `Σ sum(out · ct)` with respect to the
/// trainable parameters and the float inputs.
fn replay<M: Module + Clone>(name: &str, train: bool, make: impl Fn() -> M, call: Call<M>) {
    with_stream(Device::cpu(), || {
        replay_on(name, train, &make, call, 3e-5, 2e-4)
    });
    if nuvec::default_device() != Device::cpu() {
        replay_on(name, train, &make, call, 1e-4, 1e-3);
    }
}

fn replay_on<M: Module + Clone>(
    name: &str,
    train: bool,
    make: &impl Fn() -> M,
    call: Call<M>,
    rel: f32,
    grad_rel: f32,
) {
    let seed = get(&format!("{name}.seed")).item::<i32>().unwrap() as u64;
    random::seed(seed);
    let mut m = make();
    m.train(train);
    let init = group(name, "init");
    let got: BTreeMap<String, Array> = m.parameters().into_iter().collect();
    assert_eq!(
        got.keys().collect::<Vec<_>>(),
        init.keys().collect::<Vec<_>>(),
        "{name}: parameter names"
    );
    for (k, v) in &init {
        assert_eq!(f32s(&got[k]), f32s(v), "{name}: init {k} bit for bit");
    }
    m.load_weights(group(name, "param")).unwrap();

    let inputs = list(name, "in");
    random::seed(seed + 1000);
    let outs = call(&m, &inputs);
    let expected = list(name, "out");
    assert_eq!(outs.len(), expected.len(), "{name}: outputs");
    for (i, (o, e)) in outs.iter().zip(&expected).enumerate() {
        close(o, e, rel, &format!("{name} (tolerance {rel}): out {i}"));
    }

    let dx = group(name, "dx");
    let diff: Vec<usize> = dx.keys().map(|k| k.parse().unwrap()).collect();
    let cts = list(name, "ct");
    let xs: Vec<Array> = diff.iter().map(|&i| inputs[i].clone()).collect();
    let loss = |(m, xs): &(M, Vec<Array>)| {
        let mut full = inputs.clone();
        for (&i, x) in diff.iter().zip(xs) {
            full[i] = x.clone();
        }
        random::seed(seed + 1000);
        let outs = call(m, &full);
        outs.iter()
            .zip(&cts)
            .map(|(o, c)| o.multiply(c).sum(..))
            .reduce(|a, b| a.add(b))
            .unwrap()
    };
    let (_, (gm, gx)) = value_and_grad(loss)(&(m.clone(), xs)).unwrap();
    let grads: BTreeMap<String, Array> = gm.parameters().into_iter().collect();
    for (k, e) in group(name, "grad") {
        let g = grads
            .get(&k)
            .unwrap_or_else(|| panic!("{name}: no gradient for {k}"));
        close(g, &e, grad_rel, &format!("{name}: grad {k}"));
    }
    for (&i, g) in diff.iter().zip(&gx) {
        close(g, &dx[&i.to_string()], grad_rel, &format!("{name}: dx {i}"));
    }
}

fn one(y: Array) -> Vec<Array> {
    vec![y]
}

#[test]
fn normalization_layers_equal_mlx() {
    replay(
        "group_norm",
        true,
        || GroupNorm::new(4, 8),
        |m, x| one(m.forward(&x[0])),
    );
    replay(
        "group_norm_pt",
        true,
        || GroupNorm::new(4, 8).pytorch_compatible(),
        |m, x| one(m.forward(&x[0])),
    );
    replay(
        "group_norm_plain",
        true,
        || GroupNorm::new(2, 6).affine(false),
        |m, x| one(m.forward(&x[0])),
    );
    replay(
        "instance_norm",
        true,
        || InstanceNorm::new(6).affine(true),
        |m, x| one(m.forward(&x[0])),
    );
    replay(
        "instance_norm_plain",
        true,
        || InstanceNorm::new(6),
        |m, x| one(m.forward(&x[0])),
    );
}

#[test]
fn batch_norm_equals_mlx_in_both_modes() {
    for d in 2..=4 {
        // Training: batch statistics, and the running ones updated (momentum 0.2).
        replay(
            &format!("batch_norm{d}d_train"),
            true,
            || BatchNorm::new(6).momentum(0.2),
            |m, x| {
                let mut m = m.clone();
                let y = m.forward(&x[0]);
                vec![y, m.running_mean.unwrap(), m.running_var.unwrap()]
            },
        );
        replay(
            &format!("batch_norm{d}d_eval"),
            false,
            || BatchNorm::new(6),
            |m, x| one(m.normalize(&x[0])),
        );
    }
    replay(
        "batch_norm_untracked",
        false,
        || BatchNorm::new(6).without_running_stats().affine(false),
        |m, x| one(m.normalize(&x[0])),
    );

    // `normalize` leaves the running statistics alone; evaluation mode never updates them.
    let mut bn = BatchNorm::new(3);
    let x = random::normal([4, 3], DType::F32, 0.0, 1.0, None);
    let _ = bn.normalize(&x);
    assert_eq!(f32s(bn.running_mean.as_ref().unwrap()), [0.0; 3]);
    bn.train(false);
    let _ = bn.forward(&x);
    assert_eq!(f32s(bn.running_var.as_ref().unwrap()), [1.0; 3]);
    // Training needs more than one value per feature.
    bn.train(true);
    assert!(
        bn.forward(&Array::from_slice(&[1.0f32, 2.0, 3.0], [1, 3]))
            .check()
            .is_err()
    );
}

#[test]
fn attention_equals_mlx() {
    let mask = MultiHeadAttention::create_additive_causal_mask(5, DType::F32);
    close(&mask, &get("causal_mask.f32"), 0.0, "causal mask");
    let mask16 = MultiHeadAttention::create_additive_causal_mask(5, DType::F16);
    assert_eq!(mask16.dtype(), DType::F16);
    close(&mask16, &get("causal_mask.f16"), 0.0, "causal mask f16");

    replay(
        "mha",
        true,
        || MultiHeadAttention::new(16, 4),
        |m, x| one(m.forward(&x[0], &x[1], &x[2], Some(&x[3]))),
    );
    replay(
        "mha_dims",
        true,
        || {
            let o = MultiHeadAttentionOptions {
                query_input_dims: Some(12),
                key_input_dims: Some(10),
                value_input_dims: Some(6),
                value_dims: Some(8),
                value_output_dims: Some(14),
                bias: true,
            };
            MultiHeadAttention::with_options(16, 2, o)
        },
        |m, x| one(m.forward(&x[0], &x[1], &x[2], None)),
    );
    replay(
        "mha_causal",
        true,
        || MultiHeadAttention::new(8, 2),
        |m, x| one(m.forward(&x[0], &x[0], &x[0], Some(&x[1]))),
    );
}

fn options(norm_first: bool) -> TransformerOptions {
    TransformerOptions {
        mlp_dims: Some(24),
        norm_first,
        ..TransformerOptions::default()
    }
}

#[test]
fn transformer_layers_equal_mlx() {
    for (tag, nf) in [("pre", true), ("post", false)] {
        let make = move || TransformerEncoderLayer::with_options(16, 4, options(nf));
        replay(&format!("encoder_layer_{tag}"), true, make, |m, x| {
            one(m.forward(&x[0], Some(&x[1])))
        });
        let make = move || TransformerDecoderLayer::with_options(16, 4, options(nf));
        replay(&format!("decoder_layer_{tag}"), true, make, |m, x| {
            one(m.forward(&x[0], &x[1], Some(&x[2]), None))
        });
    }
    let dropout = || {
        TransformerEncoderLayer::with_options(
            16,
            4,
            TransformerOptions {
                dropout: 0.25,
                ..TransformerOptions::default()
            },
        )
    };
    replay("encoder_dropout", true, dropout, |m, x| {
        one(m.forward(&x[0], None))
    });
    replay("encoder_dropout_eval", false, dropout, |m, x| {
        one(m.forward(&x[0], None))
    });
    replay(
        "encoder_gelu",
        true,
        || {
            let o = TransformerOptions {
                activation: gelu,
                ..options(true)
            };
            TransformerEncoder::with_options(2, 16, 4, o)
        },
        |m, x| one(m.forward(&x[0], Some(&x[1]))),
    );
    replay(
        "transformer",
        true,
        || Transformer::with_options(16, 4, 2, 1, options(false)),
        |m, x| one(m.forward(&x[0], &x[1], None, Some(&x[2]), None)),
    );
}

/// Checkpointed encoders give the same values and gradients.
#[test]
fn checkpointed_encoder_matches() {
    random::seed(3);
    let plain = TransformerEncoder::with_options(2, 8, 2, options(true));
    let mut ckpt = plain.clone();
    ckpt.checkpoint = true;
    let x = random::normal([2, 4, 8], DType::F32, 0.0, 1.0, None);
    let loss = |m: &TransformerEncoder| m.forward(&x, None).square().sum(..);
    let (a, ga) = value_and_grad(loss)(&plain).unwrap();
    let (b, gb) = value_and_grad(loss)(&ckpt).unwrap();
    close(&b, &a, 1e-6, "checkpointed loss");
    for ((k, g), (_, h)) in gb.parameters().iter().zip(ga.parameters()) {
        close(g, &h, 1e-5, k);
    }
}

#[test]
fn pooling_gradients_equal_mlx() {
    replay(
        "max_pool2d",
        true,
        || MaxPool2d::new(3).stride(2).padding(1),
        |m, x| one(m.forward(&x[0])),
    );
    replay(
        "avg_pool1d",
        true,
        || AvgPool1d::new(3).stride(1),
        |m, x| one(m.forward(&x[0])),
    );
    replay(
        "avg_pool2d",
        true,
        || AvgPool2d::new(2),
        |m, x| one(m.forward(&x[0])),
    );
    replay(
        "max_pool3d",
        true,
        || MaxPool3d::new(2).stride(1),
        |m, x| one(m.forward(&x[0])),
    );
    replay(
        "avg_pool3d",
        true,
        || {
            AvgPool3d::new([2, 1, 2])
                .stride([1, 1, 2])
                .padding([1, 0, 0])
        },
        |m, x| one(m.forward(&x[0])),
    );
}

#[test]
fn upsampling_equals_mlx() {
    use UpsampleMode::{Cubic, Linear, Nearest};
    let cases: [(&str, Upsample); 12] = [
        ("nearest2", Upsample::new(2.0, Nearest)),
        ("nearest_frac", Upsample::per_axis(&[1.5, 2.5], Nearest)),
        ("nearest_down", Upsample::new(0.6, Nearest)),
        ("linear2", Upsample::new(2.0, Linear)),
        ("linear_frac", Upsample::per_axis(&[2.0, 1.5], Linear)),
        ("linear_aligned", Upsample::new(2.0, Linear).align_corners()),
        ("linear1d", Upsample::new(3.0, Linear)),
        ("linear3d", Upsample::new(2.0, Linear).align_corners()),
        ("cubic2", Upsample::new(2.0, Cubic)),
        (
            "cubic_aligned",
            Upsample::per_axis(&[2.0, 1.5], Cubic).align_corners(),
        ),
        ("linear_aa", Upsample::new(0.5, Linear).antialias()),
        (
            "cubic_aa",
            Upsample::per_axis(&[0.5, 0.75], Cubic).antialias(),
        ),
    ];
    for (tag, layer) in cases {
        replay(
            &format!("upsample_{tag}"),
            true,
            || layer.clone(),
            |m, x| one(m.forward(&x[0])),
        );
    }
    let x = Array::from_slice(&[1.0f32; 8], [1, 2, 2, 2]);
    assert!(
        Upsample::new(2.0, Nearest)
            .antialias()
            .forward(&x)
            .check()
            .is_err()
    );
    assert!(
        Upsample::new(2.0, Linear)
            .align_corners()
            .antialias()
            .forward(&x)
            .check()
            .is_err()
    );
    assert!(
        Upsample::per_axis(&[2.0, 2.0, 2.0], Linear)
            .forward(&x)
            .check()
            .is_err()
    );
}

#[test]
fn bilinear_identity_and_dropout_equal_mlx() {
    replay(
        "bilinear",
        true,
        || Bilinear::new(5, 4, 3),
        |m, x| one(m.forward(&x[0], &x[1])),
    );
    replay(
        "bilinear_nobias",
        true,
        || Bilinear::new(5, 4, 3).without_bias(),
        |m, x| one(m.forward(&x[0], &x[1])),
    );
    replay("identity", true, || Identity, |m, x| one(m.forward(&x[0])));
    replay(
        "dropout2d",
        true,
        || Dropout2d::new(0.5),
        |m, x| one(m.forward(&x[0])),
    );
    replay(
        "dropout2d_unbatched",
        true,
        || Dropout2d::new(0.25),
        |m, x| one(m.forward(&x[0])),
    );
    replay(
        "dropout3d",
        true,
        || Dropout3d::new(0.5),
        |m, x| one(m.forward(&x[0])),
    );
    replay(
        "dropout3d_eval",
        false,
        || Dropout3d::new(0.5),
        |m, x| one(m.forward(&x[0])),
    );
    let x = Array::from_slice(&[1.0f32; 4], [2, 2]);
    assert!(Dropout2d::new(0.5).forward(&x).check().is_err());
    assert!(
        Dropout3d::new(1.0)
            .forward(&x.reshape([1, 1, 2, 2]))
            .check()
            .is_err()
    );
}

#[test]
fn positional_encodings_equal_mlx() {
    replay(
        "sinusoidal",
        true,
        || SinusoidalPositionalEncoding::new(8),
        |m, x| one(m.forward(&x[0])),
    );
    replay(
        "sinusoidal_custom",
        true,
        || {
            SinusoidalPositionalEncoding::with_frequencies(10, 0.01, 2.0)
                .full_turns()
                .scale(1.0)
                .cos_first()
        },
        |m, x| one(m.forward(&x[0])),
    );
    replay(
        "sinusoidal_two",
        true,
        || SinusoidalPositionalEncoding::new(2),
        |m, x| one(m.forward(&x[0])),
    );

    close(
        &Alibi::slopes(8, DType::F32),
        &get("alibi.slopes8"),
        0.0,
        "slopes 8",
    );
    close(
        &Alibi::slopes(6, DType::F32),
        &get("alibi.slopes6"),
        0.0,
        "slopes 6",
    );
    close(
        &Alibi::slopes(12, DType::F16),
        &get("alibi.slopes12_f16"),
        0.0,
        "slopes 12",
    );
    close(
        &Alibi::matrix(7, 6, 6, 3, DType::F32),
        &get("alibi.matrix"),
        0.0,
        "alibi matrix",
    );
    replay(
        "alibi_layer",
        true,
        || Alibi,
        |m, x| one(m.forward(&x[0], 2, Some(&x[1]))),
    );
}

#[test]
fn recurrent_layers_equal_mlx() {
    replay(
        "rnn",
        true,
        || Rnn::new(5, 6),
        |m, x| one(m.forward(&x[0], None)),
    );
    replay(
        "rnn_hidden",
        true,
        || Rnn::new(5, 6).nonlinearity(relu),
        |m, x| one(m.forward(&x[0], Some(&x[1]))),
    );
    replay(
        "rnn_nobias",
        true,
        || Rnn::new(5, 6).without_bias(),
        |m, x| one(m.forward(&x[0], None)),
    );
    replay(
        "gru",
        true,
        || Gru::new(5, 6),
        |m, x| one(m.forward(&x[0], None)),
    );
    replay(
        "gru_hidden",
        true,
        || Gru::new(5, 6),
        |m, x| one(m.forward(&x[0], Some(&x[1]))),
    );
    replay(
        "gru_nobias",
        true,
        || Gru::new(5, 6).without_bias(),
        |m, x| one(m.forward(&x[0], None)),
    );
    let lstm = |m: &Lstm, x: &[Array]| {
        let (h, c) = m.forward(&x[0], x.get(1), x.get(2));
        vec![h, c]
    };
    replay("lstm", true, || Lstm::new(5, 6), lstm);
    replay("lstm_state", true, || Lstm::new(5, 6), lstm);
    replay("lstm_nobias", true, || Lstm::new(5, 6).without_bias(), lstm);
}
