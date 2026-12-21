// Lower the same dependency-ordered instruction stream without materializing
// any CPU tensors. Offsets refer to caller-owned inputs, never Wasm addresses.
// Header: stage count and input offset. Stages: weight and bias offsets, flags, m, k, n, epsilon bits.
// Nonzero epsilon selects normalization. Bit 0 then means center the input,
// and the optional scale offset is one-based like the bias.
// Attention appends batch, query heads, KV heads, keys, scale bits and mode.
// Mode bits select causal, shared QKV, token-major input, token-major output and packed QKV.
// Bits 3..8 name a one-based residual input. Activation pairs encode
// post-skip and pre-skip positions for ReLU (1,2) and GELU (10,11).
pub(crate) const SWIGLU: usize = 1 << 13;
pub(crate) const SOFTMAX: usize = 1 << 12;
pub(crate) const SKIP: usize = 0x1f8;
pub(crate) const GELU: usize = 1 << 10;
pub(crate) type DensePlan = [[usize; 13]; 33];
pub(crate) fn dense_plan(steps: &[[usize; 4]], plan: &mut DensePlan) -> Option<()> {
    // A skip refers to a product input, never to a partial fused result.
    let mut sources = [0usize; 32];
    let mut count = 0;
    let mut last = 0;
    let [0, x, m, width] = *steps.first()? else {
        return None;
    };
    if m == 0 {
        return None;
    }
    let (mut m, mut width) = if width == 0 { (1, m) } else { (m, width) };
    plan[0] = [0, x, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    for (i, &[op, a, b, c]) in steps.iter().enumerate().skip(1) {
        if i <= last {
            continue;
        }
        // The two records before an attention node are its operands and dimensions.
        if op == 20 && steps.get(i + 1)?[0] == 21 && steps.get(i + 2)?[0] == 22 {
            continue;
        }
        if op == 21 && i > 0 && steps[i - 1][0] == 20 && steps.get(i + 1)?[0] == 22 {
            continue;
        }
        if op == 0 {
            continue;
        }
        if op == 19 {
            if a >= i || b != 0 || c != 0 || !matches!(steps[a], [0, _, r, col] if r > 0 && col > 0)
            {
                return None;
            }
            continue;
        }
        let (a, b) = if op == 1 && b == last { (b, a) } else { (a, b) };
        if a != last {
            return None;
        }
        let input = |idx: usize| match steps.get(idx) {
            Some(&[0, offset, r, col]) if idx < i => Some((offset, r, col)),
            _ => None,
        };
        let bias = |idx, n| {
            let (offset, r, col) = input(idx)?;
            (r == n && col == 0)
                .then(|| offset.checked_add(1))
                .flatten()
        };
        // A gated product consumes both halves before another operation can see it.
        if plan[count][2] == SWIGLU && matches!(op, 1 | 5 | 6) {
            return None;
        }
        match op {
            7 if i + 1 == steps.len() && count < 32 && width <= 1024 && b == 0 && c == 0 => {
                count += 1;
                plan[count] = [0, 0, SOFTMAX, m, width, width, 0, 0, 0, 0, 0, 0, 0];
            }
            23 if steps[last][0] == 22 => {
                let attn = &mut plan[count];
                if b != attn[8] || c != m / attn[7] / b {
                    return None;
                }
                attn[12] |= 8;
            }
            23 if matches!(steps.get(i+1),Some([20,k,v,_]) if *k==i && *v==i) => {}
            22 if count < 32 && i >= 2 && b <= 1 && c == 0 => {
                let [20, key, value, scale] = steps[i - 2] else {
                    return None;
                };
                let [21, batch, heads, kv] = steps[i - 1] else {
                    return None;
                };
                if batch == 0
                    || heads == 0
                    || kv == 0
                    || !heads.is_multiple_of(kv)
                    || !m.is_multiple_of(batch.checked_mul(heads)?)
                    || !f32::from_bits(u32::try_from(scale).ok()?).is_finite()
                {
                    return None;
                }
                let length = m / batch / heads;
                let shared = key == a && value == a;
                let mut mode = b;
                let (ko, vo, keys, n) = if shared {
                    if kv != heads {
                        return None;
                    }
                    mode |= 2;
                    if let [23, src, l, h] = steps[a]
                        && steps[src][0] != 22
                    {
                        if l != length || h != heads {
                            return None;
                        }
                        mode |= 4;
                    }
                    (0, 0, length, width)
                } else {
                    let (ko, kr, k) = input(key)?;
                    let (vo, vr, n) = input(value)?;
                    if kr == 0 || kr != vr || width != k || n == 0 || !kr.is_multiple_of(batch * kv)
                    {
                        return None;
                    }
                    (ko.checked_add(1)?, vo.checked_add(1)?, kr / batch / kv, n)
                };
                let scores = m.checked_mul(keys)?;
                if scores > 1 << 24 || scores.checked_mul(width.checked_add(n)?)? > 1 << 30 {
                    return None;
                }
                // A folded head swap changes indexing only. A residual can
                // reuse the physical token-major input, never its logical view.
                sources[count] = if mode & 4 != 0 { steps[last][1] } else { last };
                count += 1;
                plan[count] = [
                    ko, vo, 0, m, width, n, 0, batch, heads, kv, keys, scale, mode,
                ];
                width = n;
            }
            // A reshape changes the next dispatch dimensions, never the buffer.
            18 if b > 0 && c > 0 => {
                if m.checked_mul(width)? != b.checked_mul(c)? {
                    return None;
                }
                (m, width) = (b, c);
            }
            14 | 15 if count < 32 => {
                let eps = f32::from_bits(u32::try_from(c).ok()?);
                if !eps.is_normal() || eps < 0. || (op == 14 && b >> 16 != 0) {
                    return None;
                }
                let vector = |id: usize| {
                    if id == 0 {
                        Some(0)
                    } else {
                        bias(id - 1, width)
                    }
                };
                let scale = vector(b & 0xffff)?;
                let shift = vector(b >> 16)?;
                sources[count] = last;
                count += 1;
                plan[count] = [
                    scale,
                    shift,
                    usize::from(op == 15),
                    m,
                    width,
                    width,
                    c,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ];
            }
            4 | 8 if count < 32 => {
                if count < 31
                    && let Some((end, projection, attention)) = packed_qkv(steps, i, m, width)
                {
                    sources[count] = last;
                    // The packed intermediate has no user-visible tensor identity.
                    sources[count + 1] = usize::MAX;
                    plan[count + 1] = projection;
                    plan[count + 2] = attention;
                    count += 2;
                    last = end;
                    m = attention[3];
                    width = attention[5];
                    continue;
                }
                if let Some((end, stage)) = gated_product(steps, i, m, width) {
                    sources[count] = last;
                    count += 1;
                    plan[count] = stage;
                    last = end;
                    width = stage[5] / 2;
                    continue;
                }
                let [offset, bias, transpose, n] = product(steps, i, width)?;
                let k = width;
                sources[count] = last;
                count += 1;
                plan[count] = [offset, bias, transpose, m, k, n, 0, 0, 0, 0, 0, 0, 0];
                width = n;
            }
            1 if count > 0 => {
                if let Some(index) = sources[..count].iter().position(|&id| id == b) {
                    let source = plan[index + 1];
                    let stage = &mut plan[count];
                    if stage[2] & SKIP != 0
                        || source[3].checked_mul(source[4])? != m.checked_mul(width)?
                    {
                        return None;
                    }
                    // Move the existing activation before the new addition.
                    let flags = stage[2];
                    stage[2] = (flags & 1) | ((flags & (2 | GELU)) << 1) | ((index + 1) << 3);
                } else {
                    let stage = &mut plan[count];
                    if stage[7] != 0
                        || stage[6] != 0
                        || stage[5] != width
                        || stage[1] != 0
                        || stage[2] > 1
                    {
                        return None;
                    }
                    stage[1] = bias(b, width)?;
                }
            }
            5 if count > 0 && plan[count][2] & GELU == 0 => plan[count][2] |= 2,
            6 if count > 0
                && plan[count][6] == 0
                && plan[count][7] == 0
                && plan[count][2] & (2 | GELU) == 0 =>
            {
                plan[count][2] |= GELU
            }
            _ => return None,
        }
        last = i;
    }
    plan[0][0] = count;
    (count > 0 && last + 1 == steps.len()).then_some(())
}

// Linear reads [out, in], matmul reads [in, out].
fn product(steps: &[[usize; 4]], i: usize, width: usize) -> Option<[usize; 4]> {
    let [op @ (4 | 8), _, weight, bias] = *steps.get(i)? else {
        return None;
    };
    if weight >= i {
        return None;
    }
    let (source, transpose) = match steps[weight] {
        [19, source, 0, 0] if source < weight => (source, op != 8),
        _ => (weight, op == 8),
    };
    let [0, offset, r, col] = steps[source] else {
        return None;
    };
    let (k, n) = if transpose { (col, r) } else { (r, col) };
    if width != k || n == 0 {
        return None;
    }
    let shift = if op == 8 && bias > 0 {
        let [0, offset, len, 0] = *steps.get(bias - 1)? else {
            return None;
        };
        if bias > i || len != n {
            return None;
        }
        offset.checked_add(1)?
    } else {
        0
    };
    Some([offset, shift, usize::from(transpose), n])
}

// Only adjacent branches with a common input can share one product.
fn gated_product(
    steps: &[[usize; 4]],
    start: usize,
    rows: usize,
    width: usize,
) -> Option<(usize, [usize; 13])> {
    let mut second = start + 1;
    while matches!(steps.get(second), Some([0 | 19, ..])) {
        second += 1;
    }
    if *steps.get(second + 1)? != [24, start, second, 0] || steps[second][1] != steps[start][1] {
        return None;
    }
    let [g, gb, gt, n] = product(steps, start, width)?;
    let [u, ub, ut, up] = product(steps, second, width)?;
    if n != up {
        return None;
    }
    Some((
        second + 1,
        [
            g,
            gb,
            SWIGLU,
            rows,
            width,
            n.checked_mul(2)?,
            u,
            ub,
            0,
            0,
            gt | (ut << 1),
            0,
            0,
        ],
    ))
}

// Match three independent products of one tensor, each split into token-major
// heads. Only consume the branches if the attention operands match in order.
fn packed_qkv(
    steps: &[[usize; 4]],
    start: usize,
    rows: usize,
    width: usize,
) -> Option<(usize, [usize; 13], [usize; 13])> {
    let mut i = start;
    let mut heads = [0; 3];
    let mut matrices = [[0; 4]; 3];
    let [18, _, m, d] = *steps.get(i + 1)? else {
        return None;
    };
    let [23, _, length, h] = *steps.get(i + 2)? else {
        return None;
    };
    if d == 0 || length == 0 || h == 0 || m != rows.checked_mul(h)? || !rows.is_multiple_of(length)
    {
        return None;
    }
    let batch = rows / length;
    let mut kv = h;
    let mut rotation = [0; 2];
    for j in 0..3 {
        while matches!(steps.get(i), Some([0 | 19, ..])) {
            i += 1;
        }
        let mat = product(steps, i, width)?;
        if j == 1 {
            kv = mat[3] / d;
            if kv == 0 || !h.is_multiple_of(kv) {
                return None;
            }
        }
        let count = if j == 0 { h } else { kv };
        if steps[i][1] != steps[start][1]
            || mat[3] != count.checked_mul(d)?
            || *steps.get(i + 1)? != [18, i, rows.checked_mul(count)?, d]
            || *steps.get(i + 2)? != [23, i + 1, length, count]
        {
            return None;
        }
        heads[j] = i + 2;
        matrices[j] = mat;
        i += 3;
        if j < 2 {
            let mut params = [0; 2];
            if let Some(&[25, slot, position, bits]) = steps.get(i) {
                let base = f32::from_bits(u32::try_from(bits).ok()?);
                if slot & 0xffff != heads[j]
                    || slot >> 16 != length - 1
                    || position > u32::MAX as usize
                    || (position & 0x7fff_ffff) + length > 1 << 24
                    || !d.is_multiple_of(2)
                    || !base.is_finite()
                    || base < 1.
                {
                    return None;
                }
                params = [position, bits];
                heads[j] = i;
                i += 1;
            }
            if j == 1 && params != rotation {
                return None;
            }
            rotation = params;
        }
    }
    let [20, key, value, scale] = *steps.get(i)? else {
        return None;
    };
    let [22, query, causal, 0] = *steps.get(i + 2)? else {
        return None;
    };
    let scores = m.checked_mul(length)?;
    if [query, key, value] != heads
        || steps[i + 1] != [21, batch, h, kv]
        || causal > 1
        || !f32::from_bits(u32::try_from(scale).ok()?).is_finite()
        || scores > 1 << 24
        || scores.checked_mul(d)?.checked_mul(2)? > 1 << 30
    {
        return None;
    }
    let [q, k, v] = matrices;
    // Tag 512 carries three weight/bias pairs and their orientation mask.
    let projection = [
        q[0],
        q[1],
        512,
        rows,
        width,
        q[3].checked_add(k[3].checked_mul(2)?)?,
        k[0],
        k[1],
        v[0],
        v[1],
        q[2] | (k[2] << 1) | (v[2] << 2),
        0,
        0,
    ];
    let attention = [
        rotation[0],
        rotation[1],
        0,
        m,
        d,
        d,
        0,
        batch,
        h,
        kv,
        length,
        scale,
        16 | causal,
    ];
    Some((i + 2, projection, attention))
}

#[test]
fn dense_layout_and_connectivity() {
    let mut out = [[0; 13]; 33];
    let mut steps = [
        [0, 0, 2, 3],
        [0, 6, 4, 3],
        [0, 18, 4, 0],
        [8, 0, 1, 3],
        [5, 3, 0, 0],
        [0, 22, 4, 1],
        [4, 4, 5, 0],
    ];
    assert!(dense_plan(&steps, &mut out).is_some());
    assert_eq!(
        out[..3],
        [
            [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [6, 19, 3, 2, 3, 4, 0, 0, 0, 0, 0, 0, 0],
            [22, 0, 0, 2, 4, 1, 0, 0, 0, 0, 0, 0, 0]
        ]
    );
    for invalid in [[4, 0, 5, 0], [4, 4, 6, 0], [4, 4, 0, 0], [6, 4, 0, 0]] {
        steps[6] = invalid;
        assert!(dense_plan(&steps, &mut out).is_none());
    }
}

#[test]
fn dense_stages_are_bounded_and_bias_precedes_activation() {
    let mut out = [[0; 13]; 33];
    let mut steps = vec![
        [0, 0, 1, 1],
        [0, 1, 1, 1],
        [0, 2, 1, 0],
        [4, 0, 1, 0],
        [1, 3, 2, 0],
        [5, 4, 0, 0],
    ];
    assert!(dense_plan(&steps, &mut out).is_some());
    assert_eq!(out[1], [1, 3, 2, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]);
    steps.push([1, 5, 2, 0]);
    assert!(dense_plan(&steps, &mut out).is_none());
    steps.pop();
    for _ in 1..32 {
        steps.push([4, steps.len() - 1, 1, 0]);
    }
    assert!(dense_plan(&steps, &mut out).is_some());
    assert_eq!(out[0][0], 32);
    steps.push([4, steps.len() - 1, 1, 0]);
    assert!(dense_plan(&steps, &mut out).is_none());
}

#[test]
fn regroup_rows_and_fold_weight_orientation() {
    let mut plan = [[0; 13]; 33];
    let mut steps = [
        [0, 0, 6, 0],
        [18, 0, 2, 3],
        [0, 6, 4, 3],
        [19, 2, 0, 0],
        [4, 1, 3, 0],
        [18, 4, 4, 2],
        [0, 18, 2, 3],
        [19, 6, 0, 0],
        [8, 5, 7, 0],
        [18, 8, 1, 12],
    ];
    assert!(dense_plan(&steps, &mut plan).is_some());
    assert_eq!(plan[1], [6, 0, 1, 2, 3, 4, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(plan[2], [18, 0, 0, 4, 2, 3, 0, 0, 0, 0, 0, 0, 0]);
    for (index, bad) in [
        (1, [18, 0, 3, 3]),
        (5, [18, 4, 3, 2]),
        (3, [19, 3, 0, 0]),
        (3, [19, 1, 0, 0]),
        (9, [19, 8, 0, 0]),
        (9, [18, 8, usize::MAX, 2]),
        (9, [18, 8, 0, 0]),
    ] {
        let saved = steps[index];
        steps[index] = bad;
        assert!(dense_plan(&steps, &mut plan).is_none());
        steps[index] = saved;
    }
    // A bias of width two cannot be fused into a width-four output.
    steps[6] = [0, 18, 2, 0];
    steps[7] = [1, 5, 6, 0];
    assert!(dense_plan(&steps[..8], &mut plan).is_none());
}

#[test]
fn residuals_refer_to_layer_inputs_and_preserve_activation_order() {
    let mut plan = [[0; 13]; 33];
    let mut steps = [
        [0, 0, 2, 3],
        [0, 6, 3, 3],
        [4, 0, 1, 0],
        [4, 2, 1, 0],
        [5, 3, 0, 0],
        [1, 2, 4, 0],
        [5, 5, 0, 0],
    ];
    assert!(dense_plan(&steps, &mut plan).is_some());
    assert_eq!(plan[2][2], 16 | 4 | 2);
    steps[5] = [1, 4, 0, 0];
    assert!(dense_plan(&steps, &mut plan).is_some());
    assert_eq!(plan[2][2], 8 | 4 | 2);
    steps[6] = [1, 5, 0, 0];
    assert!(dense_plan(&steps, &mut plan).is_none());
    steps[5] = [1, 4, 3, 0];
    assert!(dense_plan(&steps[..6], &mut plan).is_none());
    let mismatch = [[0, 0, 2, 3], [0, 6, 3, 2], [4, 0, 1, 0], [1, 2, 0, 0]];
    assert!(dense_plan(&mismatch, &mut plan).is_none());
}

#[test]
fn normalization_validates_vectors_and_preserves_residuals() {
    let eps = 1e-5f32.to_bits() as usize;
    let mut plan = [[0; 13]; 33];
    let mut steps = [
        [0, 0, 2, 3],
        [0, 6, 3, 0],
        [0, 9, 3, 0],
        [15, 0, 2 + (3 << 16), eps],
        [1, 0, 3, 0],
    ];
    assert!(dense_plan(&steps, &mut plan).is_some());
    assert_eq!(plan[1], [7, 10, 9, 2, 3, 3, eps, 0, 0, 0, 0, 0, 0]);
    for bad in [
        [14, 0, 3 << 16, eps],
        [15, 0, 1, eps],
        [15, 0, 4, eps],
        [14, 0, 0, 0],
        [15, 0, 0, 1],
        [15, 0, 0, f32::NAN.to_bits() as usize],
    ] {
        steps[3] = bad;
        assert!(dense_plan(&steps, &mut plan).is_none());
    }
    steps[3] = [14, 0, 0, eps];
    assert!(dense_plan(&steps, &mut plan).is_some());
    assert_eq!(plan[1], [0, 0, 8, 2, 3, 3, eps, 0, 0, 0, 0, 0, 0]);
}

#[test]
fn attention_checks_groups_operands_and_head_layout() {
    let scale = 0.5f32.to_bits() as usize;
    let mut plan = [[0; 13]; 33];
    let steps = [
        [0, 0, 6, 2],
        [0, 12, 4, 2],
        [0, 20, 4, 3],
        [20, 1, 2, scale],
        [21, 1, 2, 1],
        [22, 0, 1, 0],
    ];
    assert!(dense_plan(&steps, &mut plan).is_some());
    assert_eq!(plan[1], [13, 21, 0, 6, 2, 3, 0, 1, 2, 1, 4, scale, 1]);
    for (i, bad) in [
        (1, [0, 12, 4, 3]),
        (2, [0, 20, 3, 3]),
        (3, [20, 1, 6, scale]),
        (3, [20, 1, 2, f32::NAN.to_bits() as usize]),
        (4, [21, 1, 2, 3]),
        (5, [22, 0, 2, 0]),
    ] {
        let mut invalid = steps;
        invalid[i] = bad;
        assert!(dense_plan(&invalid, &mut plan).is_none());
    }
    let mut tied = [
        [0, 0, 3, 4],
        [18, 0, 6, 2],
        [23, 1, 3, 2],
        [20, 2, 2, scale],
        [21, 1, 2, 2],
        [22, 2, 1, 0],
        [23, 5, 2, 3],
        [18, 6, 3, 4],
    ];
    assert!(dense_plan(&tied, &mut plan).is_some());
    assert_eq!(plan[1][12], 15);
    let mut residual = tied[..6].to_vec();
    residual.push([1, 5, 2, 0]);
    assert!(dense_plan(&residual, &mut plan).is_none());
    residual[6] = tied[6];
    residual.push([1, 6, 1, 0]);
    assert!(dense_plan(&residual, &mut plan).is_some());
    assert_eq!(plan[1][2], 8);
    tied[6][2] = 3;
    assert!(dense_plan(&tied, &mut plan).is_none());
}

#[test]
fn independent_projections_require_matching_sources_shapes_and_head_order() {
    let scale = 0.5f32.to_bits() as usize;
    let mut plan = [[0; 13]; 33];
    let steps = [
        [0, 0, 3, 4],
        [0, 12, 4, 6],
        [4, 0, 1, 0],
        [18, 2, 6, 3],
        [23, 3, 3, 2],
        [0, 36, 6, 4],
        [0, 60, 6, 0],
        [8, 0, 5, 7],
        [18, 7, 6, 3],
        [23, 8, 3, 2],
        [0, 66, 4, 6],
        [4, 0, 10, 0],
        [18, 11, 6, 3],
        [23, 12, 3, 2],
        [20, 9, 13, scale],
        [21, 1, 2, 2],
        [22, 4, 1, 0],
        [23, 16, 2, 3],
    ];
    assert!(dense_plan(&steps, &mut plan).is_some());
    assert_eq!(plan[0][0], 2);
    assert_eq!(plan[1], [12, 0, 512, 3, 4, 18, 36, 61, 66, 0, 2, 0, 0]);
    assert_eq!(plan[2], [0, 0, 0, 6, 3, 3, 0, 1, 2, 2, 3, scale, 25]);
    let mut grouped = steps;
    grouped[5][2] = 3;
    grouped[6][2] = 3;
    grouped[8][2] = 3;
    grouped[9][3] = 1;
    grouped[10][3] = 3;
    grouped[12][2] = 3;
    grouped[13][3] = 1;
    grouped[15][3] = 1;
    assert!(dense_plan(&grouped, &mut plan).is_some());
    assert_eq!(plan[1][5], 12);
    assert_eq!(plan[2][9], 1);
    grouped[13][3] = 2;
    assert!(dense_plan(&grouped, &mut plan).is_none());
    for (i, bad) in [
        (7, [8, 1, 5, 7]),
        (6, [0, 60, 5, 0]),
        (11, [4, 0, 13, 0]),
        (9, [23, 8, 2, 3]),
        (14, [20, 13, 9, scale]),
        (15, [21, 1, 2, 1]),
        (16, [22, 9, 1, 0]),
    ] {
        let mut invalid = steps;
        invalid[i] = bad;
        assert!(dense_plan(&invalid, &mut plan).is_none());
    }
}

#[test]
fn gelu_preserves_residual_order_and_rejects_stacked_activations() {
    let mut plan = [[0; 13]; 33];
    let mut steps = [
        [0, 0, 2, 2],
        [0, 4, 2, 2],
        [4, 0, 1, 0],
        [6, 2, 0, 0],
        [1, 3, 0, 0],
        [6, 4, 0, 0],
    ];
    assert!(dense_plan(&steps, &mut plan).is_some());
    assert_eq!(plan[1][2], 8 | GELU | (GELU << 1));
    steps[5][0] = 5;
    assert!(dense_plan(&steps, &mut plan).is_some());
    assert_eq!(plan[1][2], 8 | 2 | (GELU << 1));
    for op in [5, 6] {
        steps[3][0] = op;
        steps[4] = [6, 3, 0, 0];
        assert!(dense_plan(&steps[..5], &mut plan).is_none());
    }
}

#[test]
fn softmax_is_a_bounded_terminal_stage() {
    let mut plan: DensePlan = [[0; 13]; 33];
    let mut steps = [[0, 0, 4, 64], [0, 256, 64, 10], [4, 0, 1, 0], [7, 2, 0, 0]];
    assert!(dense_plan(&steps, &mut plan).is_some());
    assert_eq!(&plan[2][2..6], &[SOFTMAX, 4, 10, 10]);
    steps[3][1] = 0;
    assert!(dense_plan(&steps, &mut plan).is_none());
    for width in [1, 1024, 1025] {
        let row = [[0, 0, 1, width], [7, 0, 0, 0], [5, 1, 0, 0]];
        assert_eq!(dense_plan(&row[..2], &mut plan).is_some(), width <= 1024);
        assert!(dense_plan(&row, &mut plan).is_none());
    }
}

#[test]
fn gate_requires_matching_projections_and_preserves_output_width() {
    let mut plan = [[0; 13]; 33];
    let steps = [
        [0, 0, 3, 4],
        [0, 12, 4, 5],
        [4, 0, 1, 0],
        [0, 32, 5, 4],
        [0, 52, 5, 0],
        [8, 0, 3, 5],
        [24, 2, 5, 0],
        [0, 57, 5, 4],
        [4, 6, 7, 0],
        [1, 8, 0, 0],
    ];
    assert!(dense_plan(&steps, &mut plan).is_some());
    assert_eq!(plan[1], [12, 0, SWIGLU, 3, 4, 10, 32, 53, 0, 0, 2, 0, 0]);
    assert_eq!(plan[2][4], 5);
    for (i, bad) in [
        (5, [8, 1, 3, 5]),
        (6, [24, 5, 2, 0]),
        (1, [0, 12, 4, 6]),
        (7, [5, 6, 0, 0]),
    ] {
        let mut invalid = steps;
        invalid[i] = bad;
        assert!(dense_plan(&invalid, &mut plan).is_none());
    }
}

#[test]
fn rotary_projections_must_agree_on_position_pairing_and_tokens() {
    let mut plan = [[0; 13]; 33];
    let base = 10000f32.to_bits() as usize;
    let steps = [
        [0, 0, 3, 4],
        [0, 12, 4, 8],
        [4, 0, 1, 0],
        [18, 2, 6, 4],
        [23, 3, 3, 2],
        [25, 4 | (2 << 16), 17, base],
        [0, 44, 4, 4],
        [4, 0, 6, 0],
        [18, 7, 3, 4],
        [23, 8, 3, 1],
        [25, 9 | (2 << 16), 17, base],
        [0, 60, 4, 4],
        [4, 0, 11, 0],
        [18, 12, 3, 4],
        [23, 13, 3, 1],
        [20, 10, 14, 0],
        [21, 1, 2, 1],
        [22, 5, 1, 0],
    ];
    dense_plan(&steps, &mut plan).unwrap();
    assert_eq!(&plan[2][..2], &[17, base]);

    // Merge the heads, project back to four channels and add the original input.
    let mut block = steps.to_vec();
    block.extend([
        [23, 17, 2, 3],
        [18, 18, 3, 8],
        [0, 76, 4, 8],
        [8, 19, 20, 0],
        [1, 21, 0, 0],
    ]);
    dense_plan(&block, &mut plan).unwrap();
    assert_eq!(plan[2][12], 25);
    assert_eq!(&plan[3][2..6], &[9, 3, 8, 4]);
    block[22][2] = 6;
    assert!(dense_plan(&block, &mut plan).is_none());

    for (field, bad) in [
        (1, 4 | (2 << 16)),
        (1, 9),
        (2, 18),
        (2, 17 | 1 << 31),
        (3, base + 1),
    ] {
        let mut invalid = steps;
        invalid[10][field] = bad;
        assert!(dense_plan(&invalid, &mut plan).is_none());
    }
    for (field, bad) in [(2, 1 << 24), (3, 0), (3, f32::NAN.to_bits() as usize)] {
        let mut invalid = steps;
        invalid[5][field] = bad;
        invalid[10][field] = bad;
        assert!(dense_plan(&invalid, &mut plan).is_none());
    }
}
