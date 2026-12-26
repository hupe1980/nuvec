//! The text models of Gemma 2, 3 and 4, as mlx-lm's `gemma2`, `gemma3_text` and
//! `gemma4_text`: sandwich norms around a GeGLU MLP and a scaled embedding. Gemma 2 caps its
//! attention scores and logits. Gemma 3 has q/k norms and sliding layers. Gemma 4 has
//! sliding and full layers with their own head sizes and RoPE, q/k norms and an unweighted
//! v norm, attention scale 1, per-layer inputs (E2B/E4B), KV-shared last layers, a
//! mixture-of-experts branch beside the MLP (26B-A4B), a per-layer scalar and the logits'
//! tanh soft cap.

use super::*;
use crate::config::Gemma;

/// A decoder layer's Gemma-only parts (named as mlx-lm's `DecoderLayer`).
#[derive(Debug, Clone, Module)]
pub(super) struct Parts {
    pre_feedforward_layernorm: RmsNorm,
    post_feedforward_layernorm: RmsNorm,
    per_layer_input_gate: Option<Projection>,
    per_layer_projection: Option<Projection>,
    post_per_layer_input_norm: Option<RmsNorm>,
    layer_scalar: Option<Param>,
    router: Option<Router>,
    experts: Option<Experts>,
    post_feedforward_layernorm_1: Option<RmsNorm>,
    post_feedforward_layernorm_2: Option<RmsNorm>,
    pre_feedforward_layernorm_2: Option<RmsNorm>,
    /// The earlier layer whose keys and values a KV-shared layer reads.
    #[tree(skip)]
    kv_source: Option<usize>,
}

/// The experts' router: normalised (its weight times `hidden^-½`), projected, the top-k
/// softmax scaled per expert.
#[derive(Debug, Clone, Module)]
pub(super) struct Router {
    proj: Projection,
    scale: Param,
    per_expert_scale: Param,
    #[tree(skip)]
    eps: f32,
    #[tree(skip)]
    root: f32,
    #[tree(skip)]
    k: i32,
}

impl Router {
    /// Each token's experts (`[B, L, k]`) and their weights.
    #[track_caller]
    fn forward(&self, h: &Array) -> (Array, Array) {
        let weight = self.scale.value().multiply(self.root);
        let x = fast::rms_norm(h, Some(&weight), self.eps);
        let scores = self.proj.forward(&x);
        let k = self.k;
        let (top, best) = fast::moe_route(&scores, k, false);
        let weights = best.softmax(-1);
        let weights = weights.multiply(self.per_expert_scale.value().take(&top, 0));
        (top, weights)
    }
}

/// The GeGLU experts (`experts.switch_glu`).
#[derive(Debug, Clone, Module)]
pub(super) struct Experts {
    switch_glu: SwitchGlu,
}

/// The per-layer inputs (E2B/E4B): a token embedding per layer and a projection of the
/// scaled embedding, normalised, summed and scaled by `2^-½`.
#[derive(Debug, Clone, Module)]
pub(super) struct PerLayer {
    embed_tokens_per_layer: TokenEmbedding,
    per_layer_model_projection: Projection,
    per_layer_projection_norm: RmsNorm,
    #[tree(skip)]
    layers: i32,
    #[tree(skip)]
    width: i32,
}

impl PerLayer {
    /// `[B, L, layers, width]` for `tokens` and the scaled embedding `h`.
    #[track_caller]
    fn inputs(&self, tokens: &Array, h: &Array) -> Array {
        let [b, l, d] = h.shape_n::<3>().unwrap_or_default();
        let shape = [b, l, self.layers, self.width];
        let embedded = self
            .embed_tokens_per_layer
            .forward(tokens)
            .multiply((self.width as f32).sqrt())
            .reshape(shape);
        let projected = self
            .per_layer_model_projection
            .forward(h)
            .multiply((d as f32).powf(-0.5))
            .reshape(shape);
        let projected = self.per_layer_projection_norm.forward(&projected);
        projected.add(&embedded).multiply(0.5f32.sqrt())
    }
}

/// The model's structure with placeholder parameters.
pub(super) fn model(b: &Builder<'_>, c: &Config, g: &Gemma) -> Result<Model> {
    let (d, eps, layers) = (c.hidden_size, c.rms_norm_eps, c.num_hidden_layers);
    let first_shared = g.first_shared(layers);
    let sliding = |i: usize| c.layer_windows.get(i).copied().flatten().is_some();
    let norm = |dims| Builder::norm(dims, eps);
    let blocks = (0..layers)
        .map(|i| {
            let path = |s: &str| format!("model.layers.{i}.{s}");
            let a = |s: &str| path(&format!("self_attn.{s}"));
            let shared = i >= first_shared && first_shared > 0;
            // The last earlier layer of the same kind (mlx-lm's `previous_kvs`).
            let kv_source = match shared {
                true => Some(
                    (0..first_shared)
                        .rev()
                        .find(|&j| sliding(j) == sliding(i))
                        .ok_or_else(|| {
                            nuvec::Error::InvalidArgument(format!(
                                "config.json: KV-shared layer {i} has no earlier layer of its kind"
                            ))
                        })?,
                ),
                false => None,
            };
            let full = !sliding(i);
            let hd = if full { g.global_head_dim } else { c.head_dim };
            let k_eq_v = full && g.k_eq_v;
            let kv_heads = if k_eq_v {
                g.global_kv_heads
            } else {
                c.num_key_value_heads
            };
            let (q, kv) = (c.num_attention_heads * hd, kv_heads * hd);
            let rope = match full {
                true => (g.full_rope.0, &g.full_rope.1),
                false => (g.sliding_rope.0, &g.sliding_rope.1),
            };
            let attention = Attention {
                q_proj: b.projection(&a("q_proj"), d, q, false)?,
                k_proj: (!shared)
                    .then(|| b.projection(&a("k_proj"), d, kv, false))
                    .transpose()?,
                v_proj: (!shared && !k_eq_v)
                    .then(|| b.projection(&a("v_proj"), d, kv, false))
                    .transpose()?,
                o_proj: OutProj::O(b.projection(&a("o_proj"), q, d, false)?),
                q_norm: c.qk_norm.then(|| norm(hd)),
                k_norm: (c.qk_norm && !shared).then(|| norm(hd)),
                q_layernorm: None,
                k_layernorm: None,
                heads: int(&a(""), c.num_attention_heads)?,
                kv_heads: int(&a(""), kv_heads)?,
                scale: g.attention_scale,
                rope: Rope::with(hd, rope, c.rope_traditional)?,
                gate: false,
                sinks: None,
                window: c.layer_windows[i].map(|w| int(&a(""), w)).transpose()?,
                mscale: 1.0,
                v_norm: g.value_norm.then_some(eps),
                softcap: g.attention_softcap,
                position_scale: None,
                indexer: None,
            };
            let wide = if g.double_wide_mlp && shared { 2 } else { 1 };
            let mut mlp = Mlp::new(b, &path("mlp"), d, c.intermediate_size * wide, false)?;
            mlp.geglu = true;
            let ple = g.per_layer_input;
            let per_layer = |name: &str, input, output| {
                (ple > 0)
                    .then(|| b.projection(&path(name), input, output, false))
                    .transpose()
            };
            let moe = g.moe.as_ref();
            let moe_norm = || moe.map(|_| norm(d));
            let parts = Parts {
                pre_feedforward_layernorm: norm(d),
                post_feedforward_layernorm: norm(d),
                per_layer_input_gate: per_layer("per_layer_input_gate", d, ple)?,
                per_layer_projection: per_layer("per_layer_projection", ple, d)?,
                post_per_layer_input_norm: (ple > 0).then(|| norm(d)),
                layer_scalar: g.layer_scalar.then(|| param(&[1], DType::F32)),
                router: moe
                    .map(|m| -> Result<Router> {
                        Ok(Router {
                            proj: b.projection(&path("router.proj"), d, m.experts, false)?,
                            scale: param(&[d], DType::F32),
                            per_expert_scale: param(&[m.experts], DType::F32),
                            eps,
                            root: (d as f32).powf(-0.5),
                            k: int(&path("router"), m.experts_per_token)?,
                        })
                    })
                    .transpose()?,
                experts: moe
                    .map(|m| -> Result<Experts> {
                        Ok(Experts {
                            switch_glu: SwitchGlu::new(b, &path("experts.switch_glu"), d, m)?,
                        })
                    })
                    .transpose()?,
                post_feedforward_layernorm_1: moe_norm(),
                post_feedforward_layernorm_2: moe_norm(),
                pre_feedforward_layernorm_2: moe_norm(),
                kv_source,
            };
            Ok(Block {
                mixer: Mixer::Attention(attention),
                mlp: BlockMlp::Dense(Box::new(mlp)),
                norms: Norms::standard(norm(d), norm(d)),
                residual_multiplier: None,
                group: None,
                gemma: Some(Box::new(parts)),
                ngrams: None,
            })
        })
        .collect::<Result<_>>()?;
    let ple = g.per_layer_input;
    let per_layer = match ple {
        0 => None,
        _ => Some(Box::new(PerLayer {
            embed_tokens_per_layer: b.embedding(
                "model.embed_tokens_per_layer",
                g.per_layer_vocab,
                layers * ple,
            )?,
            per_layer_model_projection: b.projection(
                "model.per_layer_model_projection",
                d,
                layers * ple,
                false,
            )?,
            per_layer_projection_norm: norm(ple),
            layers: int("model.embed_tokens_per_layer", layers)?,
            width: int("model.embed_tokens_per_layer", ple)?,
        })),
    };
    Ok(Model {
        training: true,
        config: c.clone(),
        model: Body {
            embed_tokens: b.embedding("model.embed_tokens", c.vocab_size, d)?,
            layers: blocks,
            norm: FinalNorm::Norm(norm(d)),
            per_layer,
        },
        lm_head: (!c.tie_word_embeddings)
            .then(|| b.projection("lm_head", d, c.vocab_size, false))
            .transpose()?,
        mtp: None,
        stage: None,
        sharding: None,
        vocab_sharded: false,
        grad_checkpoint: false,
    })
}

/// [`residual`] in float16, whose range Gemma's residual stream leaves: the sum in float32,
/// clipped to float16's range (mlx-lm's `clip_residual`).
#[track_caller]
fn clipped_residual(
    h: &Array,
    x: &Array,
    norm: &RmsNorm,
    scale: Option<&Array>,
    next: Option<&RmsNorm>,
) -> (Array, Option<Array>) {
    let sum = h.astype(DType::F32) + norm.forward(x).astype(DType::F32);
    let sum = match scale {
        Some(s) => sum * s.astype(DType::F32),
        None => sum,
    };
    let y = ops::clip(&sum, -65504.0, 65504.0).astype(DType::F16);
    let n = next.map(|n| n.forward(&y));
    (y, n)
}

/// `(h + norm(x)) · scale` and, with `next`, its normalisation, in one kernel
/// ([`fast::residual_rms_norm`]).
#[track_caller]
fn residual(
    h: &Array,
    x: &Array,
    norm: &RmsNorm,
    scale: Option<&Array>,
    next: Option<&RmsNorm>,
) -> (Array, Option<Array>) {
    if h.dtype() == DType::F16 {
        return clipped_residual(h, x, norm, scale, next);
    }
    let next = next.map(|n| (&*n.weight, n.eps));
    fast::residual_rms_norm(h, x, (&norm.weight, norm.eps), scale, next)
}

/// A layer's work after its attention output `o`: the sandwich norms around the MLP (and
/// the experts), the per-layer input and the layer scalar. Returns the residual stream and
/// its normalisation by `next` (the next layer's input norm, or the final norm), each
/// chain of norms, additions and the scalar one kernel.
#[track_caller]
fn after_attention(
    layer: &Block,
    p: &Parts,
    (h, o): (&Array, &Array),
    per_layer: Option<&Array>,
    i: usize,
    next: &RmsNorm,
) -> (Array, Array) {
    let post = layer.norms.post();
    let (h1, n) = residual(h, o, post, None, Some(&p.pre_feedforward_layernorm));
    let mut f = layer.mlp.forward(&n.expect("a next norm"));
    if let (Some(router), Some(experts), Some(post1), Some(post2), Some(pre2)) = (
        &p.router,
        &p.experts,
        &p.post_feedforward_layernorm_1,
        &p.post_feedforward_layernorm_2,
        &p.pre_feedforward_layernorm_2,
    ) {
        let (top, weights) = router.forward(&h1);
        let y = experts.switch_glu.forward(&pre2.forward(&h1), &top);
        let y = fast::weighted_sum(&y, &weights);
        f = residual(&post1.forward(&f), &y, post2, None, None).0;
    }
    let scalar = p.layer_scalar.as_ref().map(Param::value);
    let post = &p.post_feedforward_layernorm;
    let (h, n) = match (
        per_layer,
        &p.per_layer_input_gate,
        &p.per_layer_projection,
        &p.post_per_layer_input_norm,
    ) {
        (Some(inputs), Some(gate), Some(proj), Some(norm)) => {
            let h = residual(&h1, &f, post, None, None).0;
            let input = inputs.i((.., .., i as i32));
            let g = nuvec_nn::geglu(&gate.forward(&h), &input);
            residual(&h, &proj.forward(&g), norm, scalar, Some(next))
        }
        _ => residual(&h1, &f, post, scalar, Some(next)),
    };
    (h, n.expect("a next norm"))
}

/// The scaled embedding and the per-layer inputs of `tokens`.
#[track_caller]
fn embed(m: &Model, tokens: &Array) -> (Array, Option<Array>) {
    let body = &m.model;
    let h = m.draft_embed(tokens);
    let per_layer = body.per_layer.as_ref().map(|p| p.inputs(tokens, &h));
    (h, per_layer)
}

/// The head and soft cap on the final norm's output.
#[track_caller]
pub(super) fn logits(m: &Model, normed: &Array) -> Array {
    let logits = m.head(normed);
    match m.config.gemma.as_ref().and_then(|g| g.final_logit_softcap) {
        Some(cap) => nuvec_nn::logit_softcap(&logits, cap),
        None => logits,
    }
}

/// The attention layer and Gemma parts of a block.
fn parts(layer: &Block) -> (&Attention, &Parts) {
    match (&layer.mixer, &layer.gemma) {
        (Mixer::Attention(a), Some(p)) => (a, p),
        _ => unreachable!("Gemma layers are attention layers with Gemma parts"),
    }
}

/// [`Model::forward`] of a Gemma model.
#[track_caller]
pub(super) fn forward(m: &Model, tokens: &Array, cache: &mut [KvCache]) -> Array {
    logits(m, &hidden(m, tokens, cache))
}

/// The final norm's output of a Gemma model ([`Model::forward_hidden`]).
#[track_caller]
pub(super) fn hidden(m: &Model, tokens: &Array, cache: &mut [KvCache]) -> Array {
    hidden_with(m, tokens, cache, &[]).0
}

/// [`hidden`], also giving the outputs of layers `ids` concatenated along the features
/// ([`Model::forward_layers`]).
#[track_caller]
pub(super) fn hidden_with(
    m: &Model,
    tokens: &Array,
    cache: &mut [KvCache],
    ids: &[usize],
) -> (Array, Array) {
    let mut outputs = vec![None; ids.len()];
    let (mut h, per_layer) = embed(m, tokens);
    let mask = match tokens.shape().get(1) {
        Some(&l) if l > 1 => AttentionMask::Causal,
        _ => AttentionMask::None,
    };
    // Each layer's keys and values and its first query's position, for KV-shared layers.
    let mut kvs: Vec<Option<(super::Kv, i32)>> = vec![None; m.model.layers.len()];
    // The previous layer's output under this layer's input norm.
    let mut normed = None;
    for (i, (layer, c)) in m.model.layers.iter().zip(cache).enumerate() {
        let (attention, p) = parts(layer);
        let at = c.offset;
        let shared = p
            .kv_source
            .and_then(|s| kvs[s].as_ref())
            .map(|(kv, at)| (kv, *at));
        let input = (h, normed.take(), per_layer.clone());
        let (next, n) = if m.grad_checkpoint && c.uncached {
            let read_later = m
                .model
                .layers
                .iter()
                .any(|l| parts(l).1.kv_source == Some(i));
            let shared = shared.and_then(|(kv, _)| kv.floats());
            let (next, n, kv) = recomputed(i, layer, next_norm(m, i), (input, shared), (mask, c));
            kvs[i] = kv.filter(|_| read_later).map(|kv| (kv.into(), at));
            (next, n)
        } else {
            let n = input
                .1
                .unwrap_or_else(|| layer.norms.input().forward(&input.0));
            let (o, kv) = attention.forward_kv(&n, mask, c, shared);
            kvs[i] = Some((kv, shared.map_or(at, |(_, at)| at)));
            let per_layer = input.2.as_ref();
            after_attention(layer, p, (&input.0, &o), per_layer, i, next_norm(m, i))
        };
        for (slot, _) in ids.iter().enumerate().filter(|&(_, &id)| id == i) {
            outputs[slot] = Some(next.clone());
        }
        (h, normed) = (next, Some(n));
    }
    let normed = normed.unwrap_or_else(|| m.model.norm.get().forward(&h));
    let features = match ids.is_empty() {
        true => normed.clone(),
        false => ops::concatenate(&outputs.into_iter().flatten().collect::<Vec<_>>(), -1),
    };
    (normed, features)
}

/// A layer's residual stream, its input norm where the layer before computed it, and the
/// per-layer inputs.
type LayerInput = (Array, Option<Array>, Option<Array>);

/// Layer `i` through a gradient checkpoint: the residual stream, its normalisation by `next`
/// and the layer's own keys and values. `shared` are the keys and values it reads instead.
#[track_caller]
fn recomputed(
    i: usize,
    layer: &Block,
    next: &RmsNorm,
    (input, shared): (LayerInput, Option<(Array, Array)>),
    (mask, cache): (AttentionMask<'static>, &KvCache),
) -> (Array, Array, Option<(Array, Array)>) {
    let fresh = cache.clone();
    type Input = (Block, RmsNorm, LayerInput, Option<(Array, Array)>);
    super::recomputed(
        &(layer.clone(), next.clone(), input, shared),
        |e| (e.clone(), e, None),
        move |(layer, next, (h, normed, per_layer), shared): &Input| {
            let (attention, p) = parts(layer);
            let own = normed.is_none().then(|| layer.norms.input().forward(h));
            let n = normed.as_ref().or(own.as_ref()).unwrap_or(h);
            let shared = shared.clone().map(super::Kv::from);
            let cache = &mut fresh.clone();
            let (o, kv) = attention.forward_kv(n, mask, cache, shared.as_ref().map(|kv| (kv, 0)));
            let (h, n) = after_attention(layer, p, (h, &o), per_layer.as_ref(), i, next);
            (h, n, kv.floats())
        },
    )
}

/// The layers with `attend` for the attention of layer `i`: the final norm's output and the
/// outputs of layers `ids`.
#[track_caller]
fn run(
    m: &Model,
    tokens: &Array,
    ids: &[usize],
    mut attend: impl FnMut(usize, &Attention, &Parts, &Array) -> Array,
) -> (Array, Vec<Array>) {
    let mut outputs = vec![None; ids.len()];
    let (mut h, per_layer) = embed(m, tokens);
    let mut normed = None;
    for (i, layer) in m.model.layers.iter().enumerate() {
        let (attention, p) = parts(layer);
        let n = normed
            .take()
            .unwrap_or_else(|| layer.norms.input().forward(&h));
        let o = attend(i, attention, p, &n);
        let (next, n) = after_attention(layer, p, (&h, &o), per_layer.as_ref(), i, next_norm(m, i));
        for (slot, _) in ids.iter().enumerate().filter(|&(_, &id)| id == i) {
            outputs[slot] = Some(next.clone());
        }
        (h, normed) = (next, Some(n));
    }
    let normed = normed.unwrap_or_else(|| m.model.norm.get().forward(&h));
    (normed, outputs.into_iter().flatten().collect())
}

/// [`hidden_with`] for one token of each of several sequences, each with its own caches.
#[track_caller]
pub(super) fn hidden_together(
    m: &Model,
    tokens: &Array,
    caches: &mut [&mut [KvCache]],
    ids: &[usize],
) -> (Array, Vec<Array>) {
    let mut positions = Positions::default();
    run(m, tokens, ids, |i, attention, p, n| {
        let from = p.kv_source.unwrap_or(i);
        let mut held: Vec<&mut KvCache> = caches.iter_mut().map(|c| &mut c[from]).collect();
        let o = attention.forward_together(n, &mut held, &mut positions, from != i);
        if from != i {
            caches.iter_mut().for_each(|c| c[i].offset += 1);
        }
        o
    })
}

/// The norm after layer `i`: the next layer's input norm, or the final norm.
fn next_norm(m: &Model, i: usize) -> &RmsNorm {
    m.model
        .layers
        .get(i + 1)
        .map_or(m.model.norm.get(), |l| l.norms.input())
}
