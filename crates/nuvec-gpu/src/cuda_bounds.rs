//! Host checks for CUDA's signed 32-bit element addressing. Testable without a driver.

use std::collections::HashMap;

/// Check an entire nonempty view, including negative strides, before computing a pointer.
pub(crate) fn fits(
    capacity: usize,
    offset: usize,
    count: usize,
    layout: Option<(&[usize], &[i32])>,
) -> bool {
    if count == 0 {
        return true;
    }
    if offset >= capacity || count - 1 > i32::MAX as usize {
        return false;
    }
    let Some((shape, strides)) = layout else {
        return count <= capacity - offset;
    };
    // PTX multiplies and accumulates signed deltas relative to the offset pointer.
    let (mut low, mut high) = (0_i64, 0_i64);
    for (&dim, &stride) in shape.iter().zip(strides) {
        // Every dimension of a nonempty, checked product is at most count.
        let delta = (dim as i64 - 1) * i64::from(stride);
        low += delta.min(0);
        high += delta.max(0);
        if low < i64::from(i32::MIN) || high > i64::from(i32::MAX) {
            return false;
        }
    }
    (-low) as usize <= offset && (high as usize) < capacity - offset
}

pub(crate) fn elements(shape: &[usize]) -> Option<usize> {
    if shape.contains(&0) {
        return Some(0);
    }
    shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d))
}

/// Convert element units to a checked byte range within the logical buffer.
pub(crate) fn readback(
    len: usize,
    offset: usize,
    count: usize,
    width: usize,
) -> Option<(usize, usize)> {
    let capacity = len.checked_div(width)?;
    if count > capacity.checked_sub(offset)? {
        return None;
    }
    Some((offset * width, count * width))
}

/// The elements of the output, the input, the code words and the scales of an `m × n` product of
/// depth `k` with weights of `bits` in groups of `group`.
pub(crate) fn packed_counts(
    [m, n, k]: [usize; 3],
    bits: usize,
    group: usize,
) -> Option<[usize; 4]> {
    let formed = (1..=8).contains(&bits) && matches!(group, 32 | 64 | 128);
    if !formed || m == 0 || n == 0 || k == 0 || !k.is_multiple_of(group) {
        return None;
    }
    let counts = [
        m.checked_mul(n)?,
        m.checked_mul(k)?,
        n.checked_mul(k / 32 * bits)?,
        n.checked_mul(k / group)?,
    ];
    counts
        .iter()
        .all(|&v| v <= i32::MAX as usize)
        .then_some(counts)
}

#[test]
fn packed_extents() {
    assert_eq!(packed_counts([3, 5, 320], 4, 64), Some([15, 960, 200, 25]));
    assert_eq!(packed_counts([3, 5, 320], 8, 64), Some([15, 960, 400, 25]));
    assert_eq!(packed_counts([3, 5, 320], 3, 32), Some([15, 960, 150, 50]));
    assert_eq!(packed_counts([3, 5, 320], 4, 128), None);
    assert_eq!(packed_counts([3, 5, 320], 9, 64), None);
    for bad in [
        [0, 1, 64],
        [1, 0, 64],
        [1, 1, 0],
        [1, 1, 63],
        [1, 1, 96],
        [usize::MAX, 2, 64],
        [1, usize::MAX, 64],
        [1, 1, 1 << 31],
        [1, 1 << 28, 64],
    ] {
        assert_eq!(packed_counts(bad, 4, 64), None);
    }
    assert!(fits(201, 1, 200, None));
    assert!(!fits(200, 1, 200, None));
    assert!(!fits(200, usize::MAX, 1, None));
}

/// What a kernel does with a parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Use {
    /// Its value.
    Value,
    /// Reads the memory it points to.
    Read,
    /// Writes there, and may read.
    Write,
}

/// The bytes of each parameter of kernel `name` in `ptx`, and what it is for.
pub(crate) fn parameters(ptx: &str, name: &str) -> Option<Vec<(usize, Use)>> {
    let entry = ptx.split(".entry ").skip(1);
    let entry = entry
        .map(str::trim_start)
        .find_map(|e| e.strip_prefix(name)?.trim_start().strip_prefix('('))?;
    let (list, body) = entry.split_once(')')?;
    let mut names = Vec::new();
    let sizes = list.split(',').map(str::trim).filter(|p| !p.is_empty());
    let sizes = sizes.map(|p| {
        let mut words = p.strip_prefix(".param")?.split_whitespace();
        let mut kind = words.next()?;
        if kind == ".align" {
            kind = words.nth(1)?;
        }
        let bits: usize = kind.get(2..)?.parse().ok()?;
        let name = words.next()?;
        let (name, count) = match name.split_once('[') {
            Some((name, count)) => (name, count.strip_suffix(']')?.parse().ok()?),
            None => (name, 1),
        };
        names.push(name);
        matches!(bits, 8 | 16 | 32 | 64).then_some(bits / 8 * count)
    });
    let sizes = sizes.collect::<Option<Vec<usize>>>()?;
    let [read, written] = accesses(body, &names)?;
    let uses = (0..sizes.len()).map(|i| match (read >> i & 1, written >> i & 1) {
        (_, 1) => Use::Write,
        (1, _) => Use::Read,
        _ => Use::Value,
    });
    Some(sizes.into_iter().zip(uses).collect())
}

/// The parameters whose addresses the loads of `body` read, and its stores write, as bits. An
/// address counts for every parameter that any value it is computed from comes from. Tables of
/// the module may be read. None if an address comes from elsewhere.
fn accesses(body: &str, names: &[&str]) -> Option<[u64; 2]> {
    const TABLE: u64 = 1 << 63;
    if names.len() > 63 {
        return None;
    }
    // Addresses are in 64-bit registers: declared by name, or by prefix as `%rd<9>`.
    let mut wide = Vec::new();
    for (_, declared) in body
        .match_indices(".reg ")
        .map(|(i, m)| body.split_at(i + m.len()))
    {
        let (kind, list) = declared
            .split(';')
            .next()?
            .trim()
            .split_once(char::is_whitespace)?;
        if matches!(kind, ".u64" | ".s64" | ".b64") {
            wide.extend(list.split(',').map(|r| match r.trim().split_once('<') {
                Some((prefix, _)) => (prefix, true),
                None => (r.trim(), false),
            }));
        }
    }
    let registers = |text: &str| -> Vec<String> {
        let parts = text.split(|c: char| !(c.is_ascii_alphanumeric() || "%_$".contains(c)));
        let is_wide = |r: &&str| {
            wide.iter()
                .any(|&(name, prefix)| match r.strip_prefix(name) {
                    Some(rest) if prefix => rest.parse::<u32>().is_ok(),
                    rest => rest == Some(""),
                })
        };
        parts.filter(is_wide).map(str::to_owned).collect()
    };
    let mut from: HashMap<String, u64> = HashMap::new();
    let mut moves: Vec<(String, Vec<String>)> = Vec::new();
    let mut uses: Vec<(usize, Vec<String>)> = Vec::new();
    for statement in body.split(';').map(str::trim) {
        // Labels, comments and the opening brace may precede it.
        let statement = statement.lines().last().unwrap_or_default().trim();
        let statement = match statement.strip_prefix('@') {
            Some(rest) => rest.split_once(char::is_whitespace)?.1.trim(),
            None => statement,
        };
        let Some((op, operands)) = statement.split_once(char::is_whitespace) else {
            continue;
        };
        if op.starts_with("call") {
            return None;
        }
        let address = operands.split_once('[').map(|(_, a)| a);
        if op.starts_with("ld.param") {
            let (to, address) = (registers(operands.split('[').next()?), address?);
            let name = address.split([']', '+']).next()?.trim();
            match names.iter().position(|&n| n == name) {
                Some(bit) => {
                    for r in to {
                        *from.entry(r).or_default() |= 1 << bit;
                    }
                }
                // An entry of an array of parameters, by its address.
                None => {
                    let table = registers(address);
                    if table.is_empty() {
                        return None;
                    }
                    moves.extend(to.into_iter().map(|r| (r, table.clone())));
                }
            }
        } else if op.contains(".global") && !op.starts_with("cvta") {
            // A copy into shared memory names the global address second.
            let writes = op.starts_with("st.") || op.starts_with("atom.");
            uses.push((usize::from(writes), registers(address?)));
        } else if !op.starts_with("ld.") {
            // `mov.u64 %rd1, table`: the address of a table, or of a parameter, by its name.
            let named = operands.split_once(',').map(|(_, from)| from.trim());
            let named = named.filter(|n| n.starts_with(|c: char| c.is_ascii_alphabetic()));
            let table = named.is_some() && registers(operands).len() == 1;
            let bit = named.and_then(|n| names.iter().position(|&p| p == n));
            let bit = bit.map_or(TABLE, |bit| 1 << bit);
            let mut wide = registers(operands).into_iter();
            if let Some(to) = wide.next() {
                if table && op.starts_with("mov.") {
                    *from.entry(to.clone()).or_default() |= bit;
                }
                moves.push((to, wide.collect()));
            }
        }
    }
    loop {
        let mut changed = false;
        for (to, sources) in &moves {
            let bits = sources.iter().filter_map(|r| from.get(r));
            let bits = bits.fold(0, |all, b| all | b);
            let held = from.entry(to.clone()).or_default();
            changed |= *held | bits != *held;
            *held |= bits;
        }
        if !changed {
            break;
        }
    }
    let mut out = [0; 2];
    for (kind, registers) in uses {
        let bits = registers.iter().filter_map(|r| from.get(r));
        let bits = bits.fold(0, |all, b| all | b);
        // Memory nobody passed: the order of this kernel is unknown.
        if bits == 0 {
            return None;
        }
        out[kind] |= bits;
    }
    let [read, written] = out;
    (written & TABLE == 0).then_some([read & !TABLE, written])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offsets_and_signed_strides() {
        let layout = Some((&[2, 3][..], &[3, -1][..]));
        assert!(fits(6, 2, 6, layout));
        assert!(!fits(6, 1, 6, layout));
        assert!(!fits(5, 2, 6, layout));
        assert!(fits(1, 0, 6, Some((&[2, 3], &[0, 0]))));
        assert!(!fits(1, usize::MAX, 1, None));
        assert!(!fits(3, 1, 3, None));
    }

    #[test]
    fn parameters_of_an_entry() {
        let sizes = |ptx, name| {
            let all = parameters(ptx, name)?;
            Some(all.iter().map(|p| p.0).collect::<Vec<_>>())
        };
        let ptx = ".visible .entry first(.param .u64 a) { }\n\
                   .visible .entry second(\n\t.param .u64 a, .param .u32 n,\n.param .f32 s\n)\n{";
        assert_eq!(sizes(ptx, "first"), Some(vec![8]));
        assert_eq!(sizes(ptx, "second"), Some(vec![8, 4, 4]));
        assert_eq!(sizes(ptx, "sec"), None);
        let array = ".entry f(.param .align 8 .b8 x[24], .param .u32 n) {";
        assert_eq!(sizes(array, "f"), Some(vec![24, 4]));
        assert_eq!(sizes(".entry f() {", "f"), Some(vec![]));
    }

    /// Of a cache's kernels, only the output is written.
    #[cfg(feature = "cuda")]
    #[test]
    fn cache_kernels_write_their_output_alone() {
        use nuvec_kernels::cuda::ptx::{self, DType, Kernel};
        let check = |k: Kernel, reads: &[usize]| {
            let uses =
                parameters(&k.ptx, &k.name).unwrap_or_else(|| panic!("{} is unclear", k.name));
            for (i, &(_, r#use)) in uses.iter().enumerate() {
                let want = match i {
                    0 => Use::Write,
                    i if reads.contains(&i) => Use::Read,
                    _ => Use::Value,
                };
                assert_eq!(r#use, want, "{} parameter {i}", k.name);
            }
        };
        check(ptx::step_write(), &[1]);
        check(ptx::constant(4096), &[]);
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            for width in [64, 128, 256] {
                check(ptx::norm_rope(dtype, width, true), &[1, 2, 14, 15]);
                for parts in [false, true] {
                    check(ptx::step_attention(dtype, width, parts), &[1, 2, 3, 9]);
                    check(ptx::decode_attention(dtype, width, parts), &[1, 2, 3, 13]);
                }
                check(ptx::merge_attention(dtype, width), &[1]);
                if dtype != DType::F32 || width <= ptx::PREFILL_FEATURES {
                    for parts in [false, true] {
                        let split = dtype == DType::F32;
                        let kernel = ptx::prefill_attention(dtype, width, split, parts);
                        check(kernel, &[1, 2, 3, 13]);
                    }
                }
            }
        }
    }

    #[test]
    fn uses_follow_addresses() {
        let list = "out .u64 x .u64 list .u64 both .u64 n".replace(" .", ", .param .");
        let kernel =
            |body: &str| parameters(&format!(".entry f(.param .u64 {list}) {{{body}}}"), "f");
        let uses = |body: &str| Some(kernel(body)?.iter().map(|p| p.1).collect::<Vec<_>>());
        let load = "
            .reg .b32 %r<9>; .reg .pred %p<2>; .reg .u64 %rd<10>, to;
            ld.param.u64 %rd1, [out]; ld.param.u64 %rd2, [x]; ld.param.u64 %rd3, [list];
            ld.param.u64 %rd4, [both]; ld.param.u64 %rd9, [n];";
        // The address of a later lap comes from a register that is written further down.
        let body = format!(
            "{load}
            top:
            ld.global.v2.u32 {{%r1, %r2}}, [%rd3+8];
            mul.wide.u32 %rd5, %r1, 4;
            add.s64 %rd6, %rd2, %rd5;
            cp.async.cg.shared.global [%r7], [%rd6], 16;
            atom.global.cas.b32 %r8, [%rd4], %r1, %r2;
            @%p1 st.global.b16 [to+2], %rs1;
            mov.b64 to, %rd1;
            setp.lt.u64 %p1, %rd9, %rd9;
            @%p1 bra top;
            ret;"
        );
        let expected = [Use::Write, Use::Read, Use::Read, Use::Write, Use::Value];
        assert_eq!(uses(&body), Some(expected.to_vec()));
        // An index read from memory does not make its list a target.
        let body = format!(
            "{load} ld.global.u64 %rd5, [%rd3]; add.s64 %rd6, %rd1, %rd5; st.global.u8 [%rd6], %r1;"
        );
        assert_eq!(
            uses(&body).unwrap()[..3],
            [Use::Write, Use::Value, Use::Read]
        );
        // A table of the module is nobody's memory, and not to be written.
        let table = format!("{load} mov.u64 %rd5, lut; add.s64 %rd5, %rd5, %rd9;");
        assert_eq!(
            uses(&format!("{table} ld.global.u32 %r1, [%rd5];")).unwrap()[..4],
            [Use::Value; 4]
        );
        assert_eq!(uses(&format!("{table} st.global.u32 [%rd5], %r1;")), None);
        // An entry of an array of parameters is its address.
        let list = ".param .u64 out, .param .align 8 .b8 xs[64], .param .align 4 .b8 ns[32]";
        let body = "
            .reg .b32 %r<9>; .reg .b64 %rd<9>;
            ld.param.u64 %rd1, [out]; mov.b64 %rd2, xs; mul.wide.u32 %rd3, %r1, 8;
            add.s64 %rd4, %rd2, %rd3; ld.param.u64 %rd5, [%rd4]; mov.b64 %rd6, ns;
            ld.param.u32 %r2, [%rd6+4]; ld.global.u32 %r3, [%rd5+8]; st.global.u32 [%rd1], %r3;";
        assert_eq!(
            parameters(&format!(".entry f({list}) {{{body}}}"), "f"),
            Some(vec![(8, Use::Write), (64, Use::Read), (32, Use::Value)])
        );
        // What cannot be followed has no answer.
        assert_eq!(uses("st.global.u8 [%rd6], %r1;"), None);
        assert_eq!(uses(&format!("{load} call helper;")), None);
    }

    #[test]
    fn readback_extent() {
        assert_eq!(readback(12, 1, 2, 4), Some((4, 8)));
        assert_eq!(readback(12, 3, 0, 4), Some((12, 0)));
        assert_eq!(readback(11, 1, 2, 4), None);
        assert_eq!(readback(12, 4, 0, 4), None);
        assert_eq!(readback(12, usize::MAX, 1, 4), None);
        assert_eq!(readback(12, 1, usize::MAX, 4), None);
        assert_eq!(readback(12, 0, 1, 0), None);
    }

    #[test]
    fn indexing_limits() {
        assert_eq!(elements(&[usize::MAX, 2]), None);
        assert_eq!(elements(&[usize::MAX, 2, 0]), Some(0));
        assert_eq!(elements(&[]), Some(1));
        assert!(!fits(usize::MAX, 0, 3, Some((&[3], &[i32::MAX]))));
        assert!(!fits(usize::MAX, 0, usize::MAX, None));
        assert!(fits(0, 0, 0, None));
    }
}
