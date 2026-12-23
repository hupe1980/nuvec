//! GGUF: round trips, MLX's bytes, ggml's quantized blocks and malformed files.

use std::path::PathBuf;

use nuvec_core::{Array, DType, f16};
use nuvec_io::{GgufValue, decode_gguf, encode_gguf, load_gguf, save_gguf};

fn temp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("nuvec-gguf-{}-{name}", std::process::id()))
}

fn string(s: &str) -> Vec<u8> {
    [(s.len() as u64).to_le_bytes().as_slice(), s.as_bytes()].concat()
}

/// A GGUF v3 file: `kvs` are encoded key-value records, `tensors` are `(name, ggml dims,
/// type, bytes)` laid out at 32-byte aligned offsets.
fn gguf(kvs: &[Vec<u8>], tensors: &[(&str, &[u64], u32, &[u8])]) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    out.extend((kvs.len() as u64).to_le_bytes());
    for kv in kvs {
        out.extend(kv);
    }
    let mut offset = 0u64;
    for (name, dims, t, data) in tensors {
        out.extend(string(name));
        out.extend((dims.len() as u32).to_le_bytes());
        for d in *dims {
            out.extend(d.to_le_bytes());
        }
        out.extend(t.to_le_bytes());
        out.extend(offset.to_le_bytes());
        offset = (offset + data.len() as u64).next_multiple_of(32);
    }
    for (_, _, _, data) in tensors {
        out.resize(out.len().next_multiple_of(32), 0);
        out.extend(*data);
    }
    out
}

fn kv(key: &str, t: u32, value: &[u8]) -> Vec<u8> {
    [string(key), t.to_le_bytes().to_vec(), value.to_vec()].concat()
}

fn err(bytes: &[u8]) -> String {
    decode_gguf(bytes).expect_err("malformed").to_string()
}

#[test]
fn round_trip() {
    let path = temp("rt.gguf");
    let tensors = [
        (
            "f32",
            Array::from_slice(&[1.5f32, -2.0, 3.25, 4.0, 5.0, 6.0], [2, 3]),
        ),
        (
            "f16",
            Array::from_slice(&[f16::from_f32(0.5); 4], [1, 2, 2]),
        ),
        ("i8", Array::from_slice(&[-1i8, 2, 3], [3])),
        ("i16", Array::from_slice(&[-300i16], ())),
        ("i32", Array::from_slice(&[7i32; 6], [3, 2])),
        ("i64", Array::from_slice(&[-7i64, 1 << 40], [2])),
        ("f64", Array::from_slice(&[0.1f64], [1])),
        ("empty", Array::from_slice::<f32>(&[], [0, 3])),
        ("t", Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], [2, 2]).t()),
    ];
    let meta = [
        ("s", GgufValue::from("héllo")),
        ("l", GgufValue::Strings(vec!["a".into(), String::new()])),
        ("none", GgufValue::Strings(vec![])),
        ("u8", Array::from_slice(&[200u8], ()).into()),
        ("u64", Array::from_slice(&[u64::MAX, 1], [2]).into()),
        ("b", Array::from_slice(&[true], ()).into()),
        ("f", Array::from_slice(&[1.5f32, 2.5], [2]).into()),
    ];
    let t: Vec<(&str, &Array)> = tensors.iter().map(|(n, a)| (*n, a)).collect();
    let m: Vec<(&str, &GgufValue)> = meta.iter().map(|(k, v)| (*k, v)).collect();
    save_gguf(&path, &t, &m).unwrap();
    let back = load_gguf(&path).unwrap();
    assert_eq!(back.tensors.len(), tensors.len());
    for (name, a) in &tensors {
        let b = &back.tensors[*name];
        assert_eq!((b.shape(), b.dtype()), (a.shape(), a.dtype()), "{name}");
        assert!(
            nuvec_core::ops::array_equal(a, b, false)
                .item::<bool>()
                .unwrap(),
            "{name}"
        );
    }
    assert!(matches!(&back.metadata["s"], GgufValue::String(s) if s == "héllo"));
    assert!(matches!(&back.metadata["l"], GgufValue::Strings(v) if v == &["a", ""]));
    assert!(matches!(&back.metadata["none"], GgufValue::Strings(v) if v.is_empty()));
    let array = |k: &str| match &back.metadata[k] {
        GgufValue::Array(a) => a.clone(),
        v => panic!("{k}: {v:?}"),
    };
    assert_eq!(array("u8").item::<u8>().unwrap(), 200);
    assert_eq!(array("u64").to_vec::<u64>().unwrap(), [u64::MAX, 1]);
    assert!(array("b").item::<bool>().unwrap());
    assert_eq!(array("f").to_vec::<f32>().unwrap(), [1.5, 2.5]);
    // Plain tensors are views of the mapping: same bytes as decoding.
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(decode_gguf(&bytes).unwrap().tensors.len(), tensors.len());
    std::fs::remove_file(&path).ok();
}

#[test]
fn matches_mlx_bytes() {
    // `mx.save_gguf(path, {"w": mx.arange(6, dtype=mx.float32).reshape(2, 3)}, {"s": "hi"})`.
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mlx = std::fs::read(dir.join("mlx.gguf")).unwrap();
    let w = Array::from_slice(&[0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0], [2, 3]);
    let s = GgufValue::from("hi");
    assert_eq!(encode_gguf(&[("w", &w)], &[("s", &s)]).unwrap(), mlx);
    let file = load_gguf(dir.join("mlx.gguf")).unwrap();
    assert_eq!(file.tensors["w"].shape(), [2, 3]);
    assert_eq!(
        file.tensors["w"].to_vec::<f32>().unwrap(),
        [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    );
    // No tensors: the 24-byte header alone; tensors are padded before, not after.
    assert_eq!(encode_gguf(&[], &[]).unwrap().len(), 24);
    let a = Array::from_slice(&[1.0f32], [1]);
    let b = Array::from_slice(&[f16::from_f32(1.0); 2], [2]);
    let bytes = encode_gguf(&[("a", &a), ("b", &b)], &[]).unwrap();
    assert_eq!(bytes.len() % 32, 4);
}

#[test]
fn rejects_what_mlx_cannot_write() {
    let u8s = Array::from_slice(&[1u8], [1]);
    assert!(encode_gguf(&[("x", &u8s)], &[]).is_err());
    let m = |a: Array| encode_gguf(&[], &[("k", &GgufValue::Array(a))]);
    assert!(m(Array::from_slice(&[f16::from_f32(1.0)], ())).is_err());
    assert!(m(Array::from_slice(&[1.0f32; 4], [2, 2])).is_err());
    assert!(m(Array::from_slice::<i32>(&[], [0])).is_err());
    let s = GgufValue::from("x");
    assert!(encode_gguf(&[], &[("k", &s), ("k", &s)]).is_err());
    assert!(encode_gguf(&[("x", &u8s), ("x", &u8s)], &[]).is_err());
}

fn block_q4_0(d: f32, q: [u8; 32]) -> Vec<u8> {
    let mut b = f16::from_f32(d).to_le_bytes().to_vec();
    b.extend((0..16).map(|j| q[j] | (q[j + 16] << 4)));
    b
}

/// The 4- or 8-bit codes packed in MLX's `uint32` words.
fn codes(w: &Array, bits: u32) -> Vec<u32> {
    w.to_vec::<u32>()
        .unwrap()
        .iter()
        .flat_map(|&word| (0..32 / bits).map(move |j| (word >> (bits * j)) & ((1 << bits) - 1)))
        .collect()
}

fn halfs(a: &Array) -> Vec<f32> {
    a.to_vec::<f16>()
        .unwrap()
        .iter()
        .map(|h| h.to_f32())
        .collect()
}

#[test]
fn q4_0_q4_1_q8_0_as_mlx_affine_triples() {
    // ggml: Q4_0 x = d * (q - 8); Q4_1 x = d * q + m; Q8_0 x = d * q (q signed).
    let q: [u8; 32] = std::array::from_fn(|i| (i * 7 % 16) as u8);
    let q4_0 = [block_q4_0(0.5, q), block_q4_0(-0.25, q)].concat();
    let mut q4_1 = f16::from_f32(0.125).to_le_bytes().to_vec();
    q4_1.extend(f16::from_f32(-1.0).to_le_bytes());
    q4_1.extend(&block_q4_0(0.0, q)[2..]);
    let mut q8_0 = f16::from_f32(0.5).to_le_bytes().to_vec();
    q8_0.extend((0..32).map(|i: i32| (i * 7 - 100) as i8 as u8));
    let bytes = gguf(
        &[],
        &[
            ("a.weight", &[32, 2], 2, &q4_0),
            ("b", &[32], 3, &q4_1),
            ("c.weight", &[32, 1], 8, &q8_0),
        ],
    );
    let file = decode_gguf(&bytes).unwrap();
    let keys: Vec<&str> = file.tensors.keys().map(String::as_str).collect();
    assert_eq!(
        keys,
        [
            "a.biases", "a.scales", "a.weight", "b", "b.biases", "b.scales", "c.biases",
            "c.scales", "c.weight"
        ]
    );
    let t = &file.tensors;
    assert_eq!(
        (t["a.weight"].shape(), t["a.weight"].dtype()),
        (&[2, 4][..], DType::U32)
    );
    assert_eq!(
        (t["a.scales"].shape(), t["a.scales"].dtype()),
        (&[2, 1][..], DType::F16)
    );
    assert_eq!(t["c.weight"].shape(), [1, 8]);
    let check = |w: &str, s: &str, b: &str, bits: u32, expected: &dyn Fn(usize) -> f32| {
        let (codes, scales, biases) = (codes(&t[w], bits), halfs(&t[s]), halfs(&t[b]));
        for (i, &c) in codes.iter().enumerate() {
            let x = scales[i / 32] * c as f32 + biases[i / 32];
            assert_eq!(x, expected(i), "{w}[{i}]");
        }
    };
    check("a.weight", "a.scales", "a.biases", 4, &|i| {
        [0.5, -0.25][i / 32] * (f32::from(q[i % 32]) - 8.0)
    });
    check("b", "b.scales", "b.biases", 4, &|i| {
        0.125 * f32::from(q[i]) - 1.0
    });
    check("c.weight", "c.scales", "c.biases", 8, &|i| {
        0.5 * f32::from((i as i32 * 7 - 100) as i8)
    });
}

#[test]
fn k_quants_and_bf16_dequantize_to_f16() {
    // Q4_K, d = 1, dmin = 1: sub-block j has scale j + 1 and min j; nibbles 1 (low) and
    // 2 (high). ggml: x = d * scale * q - dmin * min.
    let mut q4k = vec![0u8; 144];
    q4k[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
    q4k[2..4].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
    for j in 0..4u8 {
        q4k[4 + j as usize] = j + 1;
        q4k[8 + j as usize] = j;
        q4k[12 + j as usize] = (j + 5) | ((j + 4) << 4);
    }
    q4k[16..].fill(0x21);
    // Q6_K, d = 0.5: scales 1..=16, ql = 0x21, qh = 0: x = d * scale * (q - 32).
    let mut q6k = vec![0u8; 210];
    q6k[..128].fill(0x21);
    for i in 0..16 {
        q6k[192 + i] = i as u8 + 1;
    }
    q6k[208..].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
    // Q2_K, d = 2, dmin = 1: scale nibble 3, min nibble 1, codes 0b11_10_01_00.
    let mut q2k = vec![0x13u8; 16];
    q2k.extend([0b1110_0100u8; 64]);
    q2k.extend(f16::from_f32(2.0).to_le_bytes());
    q2k.extend(f16::from_f32(1.0).to_le_bytes());
    let bf16s: Vec<u8> = [1e5f32, 1.2345, -2.5e-8]
        .iter()
        .flat_map(|x| nuvec_core::bf16::from_f32(*x).to_le_bytes())
        .collect();
    let bytes = gguf(
        &[],
        &[
            ("k4", &[256], 12, &q4k),
            ("k6", &[256], 14, &q6k),
            ("k2", &[256], 10, &q2k),
            ("bf", &[3], 30, &bf16s),
        ],
    );
    let t = decode_gguf(&bytes).unwrap().tensors;
    assert!(t.values().all(|a| a.dtype() == DType::F16));
    let k4 = halfs(&t["k4"]);
    for j in 0..8 {
        let q = if j % 2 == 0 { 1.0 } else { 2.0 };
        assert_eq!(k4[32 * j], (j + 1) as f32 * q - j as f32, "sub-block {j}");
    }
    let k6 = halfs(&t["k6"]);
    // Element l of each 128 half: low nibble 1 for l < 64, high nibble 2 after.
    for (i, &x) in k6.iter().enumerate() {
        let (n, l) = (i / 128, i % 128);
        let scale = (8 * n + l / 16 % 2 + 2 * (l / 32)) as f32 + 1.0;
        let q = if l < 64 { 1.0 } else { 2.0 };
        assert_eq!(x, 0.5 * scale * (q - 32.0), "{i}");
    }
    let k2 = halfs(&t["k2"]);
    for (i, &x) in k2.iter().enumerate() {
        let code = (i % 128 / 32) as f32;
        assert_eq!(x, 2.0 * 3.0 * code - 1.0, "{i}");
    }
    assert_eq!(halfs(&t["bf"])[0], f32::INFINITY);
    assert_eq!(halfs(&t["bf"])[1], 1.234375);
}

#[test]
fn metadata_as_mlx_reads_it() {
    let arr =
        |et: u32, n: u64, raw: &[u8]| [et.to_le_bytes().as_slice(), &n.to_le_bytes(), raw].concat();
    let bytes = gguf(
        &[
            kv("f64", 12, &2.25f64.to_le_bytes()),
            kv(
                "af64",
                9,
                &arr(
                    12,
                    2,
                    &[1.0f64.to_le_bytes(), 2.0f64.to_le_bytes()].concat(),
                ),
            ),
            kv("empty", 9, &arr(0, 0, &[])),
            kv("dup", 8, &string("x")),
            kv("dup", 8, &string("y")),
            kv("bad", 8, &[1u64.to_le_bytes().as_slice(), &[0xC3]].concat()),
        ],
        &[],
    );
    let file = decode_gguf(&bytes).unwrap();
    let GgufValue::Array(f) = &file.metadata["f64"] else {
        panic!()
    };
    assert_eq!((f.dtype(), f.item::<f32>().unwrap()), (DType::F32, 2.25));
    let GgufValue::Array(a) = &file.metadata["af64"] else {
        panic!()
    };
    assert_eq!(a.to_vec::<f32>().unwrap(), [1.0, 2.0]);
    let GgufValue::Array(e) = &file.metadata["empty"] else {
        panic!()
    };
    assert_eq!((e.shape(), e.dtype()), (&[0][..], DType::U8));
    assert!(matches!(&file.metadata["dup"], GgufValue::String(s) if s == "y"));
    // Invalid UTF-8 is replaced, not rejected.
    assert!(matches!(&file.metadata["bad"], GgufValue::String(s) if s == "\u{fffd}"));
}

#[test]
fn malformed_files_fail_clearly() {
    let f32s = 1.0f32.to_le_bytes();
    let valid = gguf(&[kv("k", 8, &string("hello"))], &[("a", &[1], 0, &f32s)]);
    assert!(decode_gguf(&valid).is_ok());
    for n in 0..valid.len() {
        assert!(decode_gguf(&valid[..n]).is_err(), "prefix of {n} bytes");
    }
    assert!(err(b"GGUX\x03\0\0\0").contains("not a GGUF file"));
    let mut v4 = valid.clone();
    v4[4] = 4;
    assert!(err(&v4).contains("unsupported version 4"));
    let header = |tensors: u64, kvs: u64| {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(tensors.to_le_bytes());
        b.extend(kvs.to_le_bytes());
        b
    };
    // Huge counts and lengths: rejected at the end of the file, nothing reserved for them.
    assert!(err(&header(u64::MAX, 0)).contains("extends past the end"));
    assert!(err(&header(0, u64::MAX)).contains("extends past the end"));
    let mut huge_key = header(0, 1);
    huge_key.extend(u64::MAX.to_le_bytes());
    assert!(err(&huge_key).contains("metadata key"));
    let mut huge_array = header(0, 1);
    huge_array.extend(kv(
        "k",
        9,
        &[8u32.to_le_bytes().as_slice(), &u64::MAX.to_le_bytes()].concat(),
    ));
    assert!(err(&huge_array).contains("extends past the end"));
    let mut huge_numbers = header(0, 1);
    huge_numbers.extend(kv(
        "k",
        9,
        &[10u32.to_le_bytes().as_slice(), &(1u64 << 61).to_le_bytes()].concat(),
    ));
    assert!(decode_gguf(&huge_numbers).is_err());
    assert!(
        err(&gguf(
            &[kv("k", 9, &[9u32.to_le_bytes(), [0; 4]].concat())],
            &[]
        ))
        .contains("nested")
    );
    assert!(err(&gguf(&[kv("k", 13, &[])], &[])).contains("unknown metadata value type"));
    assert!(
        err(&gguf(
            &[kv("general.alignment", 4, &0u32.to_le_bytes())],
            &[]
        ))
        .contains("alignment")
    );
    // Tensors: offsets past the end or overflowing, oversized shapes, bad types.
    let tensor = |dims: &[u64], t: u32, offset: u64| {
        let mut b = header(1, 0);
        b.extend(string("x"));
        b.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
            b.extend(d.to_le_bytes());
        }
        b.extend(t.to_le_bytes());
        b.extend(offset.to_le_bytes());
        b.resize(b.len().next_multiple_of(32) + 4, 0);
        b
    };
    assert!(decode_gguf(&tensor(&[1], 0, 0)).is_ok());
    assert!(err(&tensor(&[1], 0, 4)).contains("past the end"));
    assert!(err(&tensor(&[1], 0, u64::MAX)).contains("past the end"));
    assert!(err(&tensor(&[1 << 31], 0, 0)).contains("too large"));
    assert!(err(&tensor(&[1 << 30, 1 << 30, 1 << 30], 0, 0)).contains("overflows"));
    assert!(err(&tensor(&[1 << 30, 1 << 30], 0, 0)).contains("past the end"));
    assert!(err(&tensor(&[1; 9], 0, 0)).contains("dimensions"));
    assert!(err(&tensor(&[1], 6, 0)).contains("unsupported type Q5_0 (6)"));
    assert!(err(&tensor(&[1], 1000, 0)).contains("unsupported type 1000"));
    assert!(err(&tensor(&[16, 2], 2, 0)).contains("incompatible last dimension"));
    assert!(err(&tensor(&[], 2, 0)).contains("incompatible last dimension"));
    let twice = gguf(&[], &[("a", &[1], 0, &f32s), ("a", &[1], 0, &f32s)]);
    assert!(err(&twice).contains("duplicate tensor name"));
    let q = block_q4_0(1.0, [0; 32]);
    let clash = gguf(
        &[],
        &[("x.weight", &[32], 2, &q), ("x.scales", &[1], 0, &f32s)],
    );
    assert!(err(&clash).contains("duplicate tensor name `x.scales`"));
    // Loading names the file.
    let path = temp("bad.gguf");
    std::fs::write(&path, &valid[..valid.len() - 1]).unwrap();
    let e = load_gguf(&path).unwrap_err().to_string();
    assert!(e.contains("bad.gguf") && e.contains("past the end"), "{e}");
    std::fs::remove_file(&path).ok();
}
