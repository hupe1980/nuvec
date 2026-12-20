//! Checkpoint headers and GPU graph planning need no CPU executor.
use std::cell::RefCell;

// Only the size prefix and JSON cross the Wasm boundary. Payload stays in JS.
thread_local! { static HEADER: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) }; }

#[unsafe(no_mangle)]
pub extern "C" fn reserve_header(len: usize) -> usize {
    if !(9..=(1 << 20) + 8).contains(&len) {
        return 0;
    }
    HEADER.with_borrow_mut(|bytes| {
        bytes.resize(len, 0);
        bytes.as_mut_ptr() as usize
    })
}

// Zero is never a valid file size. Follow it with a bounded field name
// so the caller can diagnose a malformed checkpoint without logging data.
fn invalid_field(bytes: &mut Vec<u8>, name: &str, field: &str) -> usize {
    bytes.clear();
    bytes.extend_from_slice(&0u32.to_le_bytes());
    let name = &name[..name.floor_char_boundary(128)];
    let field = &field[..field.floor_char_boundary(32)];
    let len = name.len() + usize::from(!name.is_empty()) + field.len();
    bytes.extend_from_slice(&(len as u32).to_le_bytes());
    if !name.is_empty() {
        bytes.extend_from_slice(name.as_bytes());
        bytes.push(b'.');
    }
    bytes.extend_from_slice(field.as_bytes());
    bytes.as_ptr() as usize
}

#[unsafe(no_mangle)]
pub extern "C" fn inspect_header(mode: u32) -> usize {
    HEADER.with_borrow_mut(|bytes| {
        let Ok(layout) = nuvec::io::safetensors_prefix(bytes) else {
            return 0;
        };
        if layout.file_len > 1 << 26 {
            return 0;
        }
        let tensors = layout.tensors;
        let metadata = layout.metadata;
        // The stream reader checks EOF against the declared file size.
        bytes.clear();
        bytes.extend_from_slice(&(layout.file_len as u32).to_le_bytes());
        if mode != 0 {
            use nuvec::DType::{F32, U32};
            if metadata.iter().any(|(key, value)| match key.as_str() {
                "format" => value != "mlx",
                "bits" => value != "4",
                "group_size" => value != "64",
                "mode" => value != "affine",
                _ => true,
            }) {
                return 0;
            }
            // Mode 1 is the root layer. Mode 2 indexes up to 32 named layers.
            if !matches!(mode, 1 | 2) || tensors.is_empty() || tensors.len() > 128 {
                return 0;
            }
            let mut groups = Vec::new();
            for t in &tensors {
                let (name, field) = if mode == 2 {
                    let Some((name, field)) = t.name.rsplit_once('.') else {
                        return 0;
                    };
                    if name.split('.').any(str::is_empty) {
                        return 0;
                    }
                    (name, field)
                } else {
                    ("", t.name.as_str())
                };
                let idx = match field {
                    "weight" => 0,
                    "scales" => 1,
                    "biases" => 2,
                    "bias" => 3,
                    _ => return invalid_field(bytes, name, field),
                };
                let i = groups
                    .iter()
                    .position(|(key, _)| *key == name)
                    .unwrap_or(groups.len());
                if i == 32 {
                    return 0;
                }
                if i == groups.len() {
                    groups.push((name, [None; 4]));
                }
                if groups[i].1[idx].replace(t).is_some() {
                    return 0;
                }
            }
            if mode == 2 {
                bytes.extend_from_slice(&(groups.len() as u32).to_le_bytes());
            }
            for (name, fields) in groups {
                let [weight, scales, offsets, bias] = fields;
                let Some(w) = weight else {
                    return invalid_field(bytes, name, "weight");
                };
                let [n, words] = w.shape[..] else {
                    return invalid_field(bytes, name, "weight");
                };
                if n == 0 || words == 0 || !words.is_multiple_of(8) || w.dtype != U32 {
                    return invalid_field(bytes, name, "weight");
                }
                let valid =
                    |t: &&nuvec::io::TensorInfo| t.dtype == F32 && t.shape == [n, words / 8];
                let Some(s) = scales.filter(valid) else {
                    return invalid_field(bytes, name, "scales");
                };
                let Some(b) = offsets.filter(valid) else {
                    return invalid_field(bytes, name, "biases");
                };
                if bias.is_some_and(|t| t.dtype != F32 || t.shape != [n]) {
                    return invalid_field(bytes, name, "bias");
                }
                if mode == 2 {
                    bytes.extend_from_slice(&(name.len() as u32).to_le_bytes());
                    bytes.extend_from_slice(name.as_bytes());
                }
                // File limit bounds every absolute byte offset and derived width.
                for v in [
                    n,
                    words * 8,
                    w.offset,
                    s.offset,
                    b.offset,
                    bias.map_or(0, |t| t.offset),
                ] {
                    bytes.extend_from_slice(&(v as u32).to_le_bytes());
                }
            }
            return bytes.as_ptr() as usize;
        }
        if tensors.len() > 4096 {
            return 1;
        }
        if tensors
            .iter()
            .any(|t| t.dtype != nuvec::DType::F32 || t.shape.len() > 8 || t.shape.contains(&0))
        {
            return 2;
        }
        // Count, then absolute offset, rank, dimensions, name length and UTF-8.
        bytes.extend_from_slice(&(tensors.len() as u32).to_le_bytes());
        for t in tensors {
            bytes.extend_from_slice(&(t.offset as u32).to_le_bytes());
            bytes.extend_from_slice(&(t.shape.len() as u32).to_le_bytes());
            for dim in t.shape {
                bytes.extend_from_slice(&(dim as u32).to_le_bytes());
            }
            bytes.extend_from_slice(&(t.name.len() as u32).to_le_bytes());
            bytes.extend_from_slice(t.name.as_bytes());
        }
        bytes.as_ptr() as usize
    })
}

#[path = "../../dense.rs"]
mod dense;
use dense::{DensePlan, dense_plan};

thread_local! { static PLAN: RefCell<DensePlan> = const { RefCell::new([[0;13];33]) }; }

thread_local! { static STEPS: RefCell<Vec<[usize;4]>> = const { RefCell::new(Vec::new()) }; }

#[unsafe(no_mangle)]
pub extern "C" fn reserve_steps(count: usize) -> usize {
    STEPS.with_borrow_mut(|steps| {
        steps.clear();
        if !(1..=65536).contains(&count) || steps.try_reserve_exact(count).is_err() {
            return 0;
        }
        steps.resize(count, [0; 4]);
        steps.as_mut_ptr() as usize
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn lower_dense() -> usize {
    STEPS.with_borrow(|steps| {
        PLAN.with_borrow_mut(|plan| dense_plan(steps, plan).map_or(0, |()| plan.as_ptr() as usize))
    })
}

#[test]
fn planner_rejects_oversized_and_incomplete_instructions() {
    assert_eq!(reserve_steps(65537), 0);
    assert_eq!(lower_dense(), 0);
    assert_ne!(reserve_steps(1), 0);
    assert_eq!(lower_dense(), 0);
    assert_eq!(reserve_steps(0), 0);
}

#[test]
fn accepts_rust_quantized_linear_export() {
    use nuvec::{Array, Device, with_stream};
    use nuvec_nn::{Linear, Module, QuantizedLinear};

    with_stream(Device::cpu(), || {
        let dir = std::env::temp_dir().join(format!("nuvec-affine-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("linear.safetensors");
        let layer = Linear::from_weights(
            Array::from_slice(&[1_f32; 192], [3, 64]),
            Some(Array::from_slice(&[1_f32; 3], [3])),
        )
        .unwrap();
        QuantizedLinear::from_linear(&layer)
            .save_weights(&path)
            .unwrap();
        let file = std::fs::read(&path).unwrap();
        #[derive(Clone, Module)]
        struct Pair {
            up: QuantizedLinear,
            down: QuantizedLinear,
        }
        let pair = Pair {
            up: QuantizedLinear::from_linear(&Linear::new(64, 128)),
            down: QuantizedLinear::from_linear(&Linear::new(128, 32)),
        };
        pair.save_weights(&path).unwrap();
        let named = std::fs::read(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(dir).unwrap();

        let len = u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
        HEADER.with_borrow_mut(|bytes| *bytes = file[..8 + len].to_vec());
        assert_ne!(inspect_header(1), 0);
        HEADER.with_borrow(|bytes| {
            assert_eq!(&bytes[..4], &(file.len() as u32).to_le_bytes());
            let bytes = &bytes[4..];
            assert_eq!(bytes.len(), 24);
            assert_eq!(&bytes[..4], &3_u32.to_le_bytes());
            assert_eq!(&bytes[4..8], &64_u32.to_le_bytes());
            assert_ne!(&bytes[20..], &[0; 4]);
        });
        let len = u64::from_le_bytes(named[..8].try_into().unwrap()) as usize;
        HEADER.with_borrow_mut(|bytes| *bytes = named[..8 + len].to_vec());
        assert_ne!(inspect_header(2), 0);
        HEADER.with_borrow(|bytes| {
            assert_eq!(&bytes[..4], &(named.len() as u32).to_le_bytes());
            assert_eq!(&bytes[4..8], &2u32.to_le_bytes());
            assert_eq!(bytes.len(), 8 + 2 * (4 + 24) + "updown".len());
        });
    });
}

// Internal grouped-attention block. Each record is [opcode, input slot, parameter or
// second input, output slot, input width, output width]. Slots 0, 1 and 2
// are the input, cached keys and cached values. Only the last row leaves GPU.
const LINEAR: u32 = 1;
const RMS: u32 = 2;
const RMS_ROPE: u32 = 3;
const ATTEND: u32 = 4;
const ADD: u32 = 5;
const SWIGLU: u32 = 6;
// The header describes one block. The checkpoint loader determines depth
// and vocabulary separately. Both plans use 128-wide rotary heads.
const fn plan(heads: u32, keys: u32) -> [[u32; 6]; 15] {
    let hidden = keys * 128;
    let ff = hidden * 3;
    let q = heads * 128;
    let kv = keys * 128;
    [
        [heads, keys, hidden, ff, 65, 512],
        [RMS, 0, 0, 3, hidden, hidden],
        [LINEAR, 3, 1, 4, hidden, q],
        [LINEAR, 3, 2, 5, hidden, kv],
        [LINEAR, 3, 3, 6, hidden, kv],
        // Scale one 128-wide head and rotate it directly into Q or cached K.
        [RMS_ROPE, 4, 4, 9, 128, q],
        [RMS_ROPE, 5, 5, 1, 128, kv],
        [ATTEND, 9, 6, 10, q, q],
        [LINEAR, 10, 6, 11, q, hidden],
        [ADD, 11, 0, 12, hidden, hidden],
        [RMS, 12, 7, 13, hidden, hidden],
        // SwiGLU consumes adjacent gate and up parameters, in file order.
        [SWIGLU, 13, 8, 16, hidden, ff],
        [LINEAR, 16, 10, 17, ff, hidden],
        [ADD, 17, 12, 18, hidden, hidden],
        [0; 6],
    ]
}
static WIDE: [[u32; 6]; 15] = plan(16, 8);
static SMALL: [[u32; 6]; 15] = plan(4, 2);

#[unsafe(no_mangle)]
pub extern "C" fn decoder_block(heads: u32, kv: u32, width: u32, start: u32, rows: u32) -> usize {
    let block = match (heads, kv, width) {
        (16, 8, 128) => &WIDE,
        (4, 2, 128) => &SMALL,
        _ => return 0,
    };
    if !(1..=block[0][4]).contains(&rows)
        || start.checked_add(rows).is_none_or(|end| end > block[0][5])
    {
        return 0;
    }
    block.as_ptr() as usize
}

#[test]
fn decoder_geometry_and_context_are_bounded() {
    // Bind groups are indexed by output slot. Only key rotation and
    // attention may reference request-local key and value buffers.
    for block in [&WIDE, &SMALL] {
        let mut seen = [false; 19];
        for &[op, a, b, out, k, n] in block[1..].iter().take_while(|s| s[0] != 0) {
            assert!(!seen[out as usize]);
            seen[out as usize] = true;
            assert!(!matches!(a, 1 | 2));
            if matches!(op, LINEAR | SWIGLU) {
                assert_eq!(k % 64, 0);
                assert_eq!(n % 16, 0);
            }
            if op == RMS_ROPE {
                let heads = if out == 1 { block[0][1] } else { block[0][0] };
                assert_eq!(k, 128);
                assert_eq!(n, heads * k);
                assert!(block[1..].iter().any(|s| s[3] == a && s[5] == n));
            }
            if op == SWIGLU {
                assert_eq!((b, k, n), (8, block[0][2], block[0][3]));
            }
            if matches!(op, ATTEND | ADD) {
                assert!(!matches!(b, 1 | 2));
            }
            assert_ne!(out, 2);
            if out == 1 {
                assert_eq!(op, RMS_ROPE);
            }
        }
    }
    for (at, rows) in [
        (0, 1),
        (0, 65),
        (32, 1),
        (64, 1),
        (65, 65),
        (447, 65),
        (511, 1),
    ] {
        assert_ne!(decoder_block(16, 8, 128, at, rows), 0);
    }
    for (at, rows) in [(0, 0), (0, 66), (448, 65), (512, 1), (u32::MAX, 1)] {
        assert_eq!(decoder_block(16, 8, 128, at, rows), 0);
    }
    assert_ne!(decoder_block(4, 2, 128, 0, 3), 0);
    assert_eq!(decoder_block(16, 7, 128, 0, 1), 0);
    assert_eq!(decoder_block(8, 8, 128, 0, 1), 0);
    assert_eq!(decoder_block(16, 8, 64, 0, 1), 0);
}
