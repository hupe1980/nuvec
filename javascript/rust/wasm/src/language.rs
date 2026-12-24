//! Optional browser language runtime. The worker authenticates both files
//! before parsing. Only the header, tokenizer and prompts enter Wasm.
use nuvec::{DType, io};
use nuvec_lm::{StreamDecoder, Tokenizer};
use std::cell::RefCell;

/// Positions a request can use, and the largest prompt in bytes.
const CONTEXT: u32 = 4096;
const PROMPT_BYTES: usize = 32_768;

thread_local! {
    static DATA: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static STREAM: RefCell<StreamDecoder> = RefCell::new(StreamDecoder::default());
    static TOKENIZER: RefCell<Option<Tokenizer>> = const { RefCell::new(None) };
}

#[unsafe(no_mangle)]
pub extern "C" fn reserve_data(n: usize) -> usize {
    if !(1..=16_777_216).contains(&n) {
        return 0;
    }
    DATA.with_borrow_mut(|data| {
        data.resize(n, 0);
        data.as_mut_ptr() as usize
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn load_tokenizer() -> bool {
    DATA.with_borrow_mut(|data| {
        let t = io::json::parse(data).and_then(|v| Tokenizer::from_json(&v));
        *data = Vec::new();
        TOKENIZER.set(t.ok());
        TOKENIZER.with_borrow(Option::is_some)
    })
}

fn result(data: &mut Vec<u8>, bytes: &[u8]) -> usize {
    data.clear();
    data.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    data.extend_from_slice(bytes);
    data.as_ptr() as usize
}

#[unsafe(no_mangle)]
pub extern "C" fn tokenize(max_tokens: usize) -> usize {
    STREAM.set(StreamDecoder::default());
    TOKENIZER.with_borrow(|t| {
        DATA.with_borrow_mut(|data| {
            let Some(t) = t else { return 0 };
            let context = CONTEXT as usize;
            if !(1..=context).contains(&max_tokens) || data.len() > PROMPT_BYTES {
                return 0;
            }
            let Ok(text) = std::str::from_utf8(data) else {
                return 0;
            };
            let ids = t.encode(text);
            // The final output token is returned without another cache append.
            if ids.is_empty() {
                return 0;
            }
            if ids.len() > context - (max_tokens - 1) {
                // A negative length reports the token count without exporting IDs.
                data.clear();
                data.extend_from_slice(&(-(ids.len() as i32)).to_le_bytes());
                return data.as_ptr() as usize;
            }
            result(data, bytemuck::cast_slice(&ids))
        })
    })
}

// A token can end partway through a UTF-8 character. Flush pending bytes
// once on EOS or the token limit, never at a prefill boundary.
#[unsafe(no_mangle)]
pub extern "C" fn decode_token(id: u32) -> usize {
    TOKENIZER.with_borrow(|t| {
        let Some(t) = t else { return 0 };
        let text = STREAM.with_borrow_mut(|stream| match id {
            u32::MAX => stream.finish(),
            _ => stream.push(t, id),
        });
        DATA.with_borrow_mut(|data| result(data, text.as_bytes()))
    })
}

// First record: layers, vocabulary, query heads, KV heads, head width, reserved.
// Remaining records: [parameter index, allocation words, file offset, byte count, GPU word
// offset, source word size]. Assemble codes, scales and biases in one binding.
fn layout(header: &[u8], file_len: usize) -> Option<Vec<[u32; 6]>> {
    let file = io::safetensors_prefix(header).ok()?;
    // Four global tensors and 25 per layer. Limit geometry before computing
    // element counts or narrowing byte offsets for the Wasm ABI.
    let layers = file.tensors.len().checked_sub(4)? / 25;
    if !(1..=32).contains(&layers)
        || file.tensors.len() != 4 + 25 * layers
        || file.file_len != file_len
        || file_len > (384 << 20)
    {
        return None;
    }
    let mut tensors: std::collections::BTreeMap<_, _> = file
        .tensors
        .into_iter()
        .map(|t| (t.name.clone(), t))
        .collect();
    let [hidden] = tensors.get("model.norm.weight")?.shape[..] else {
        return None;
    };
    let [vocab, _] = tensors.get("model.embed_tokens.weight")?.shape[..] else {
        return None;
    };
    if !matches!(hidden, 256 | 1024) || !(64..=163840).contains(&vocab) || vocab % 4 != 0 {
        return None;
    }
    let mut ranges = vec![[
        layers as u32,
        vocab as u32,
        (hidden / 64) as u32,
        (hidden / 128) as u32,
        128,
        0,
    ]];
    let mut index = 0;
    let mut param = |name: &str, k: usize, n: usize| -> Option<()> {
        let words = if k == 0 { n } else { n * (k / 64) * 10 };
        let mut dest = 0;
        for suffix in ["weight", "scales", "biases"] {
            let t = tensors.remove(&format!("{name}.{suffix}"))?;
            let codes = k != 0 && suffix == "weight";
            let unit = if codes { 4 } else { 2 };
            let shape = if k == 0 {
                vec![n]
            } else {
                vec![n, k / if codes { 8 } else { 64 }]
            };
            if t.shape != shape || t.dtype != if codes { DType::U32 } else { DType::BF16 } {
                return None;
            }
            ranges.push([
                index,
                words as u32,
                t.offset as u32,
                t.bytes as u32,
                dest as u32,
                unit,
            ]);
            dest += t.bytes / unit as usize;
            if k == 0 {
                break;
            }
        }
        if dest != words {
            return None;
        }
        index += 1;
        Some(())
    };
    for layer in 0..layers {
        for (name, k, n) in [
            ("input_layernorm", 0, hidden),
            ("self_attn.q_proj", hidden, hidden * 2),
            ("self_attn.k_proj", hidden, hidden),
            ("self_attn.v_proj", hidden, hidden),
            ("self_attn.q_norm", 0, 128),
            ("self_attn.k_norm", 0, 128),
            ("self_attn.o_proj", hidden * 2, hidden),
            ("post_attention_layernorm", 0, hidden),
            ("mlp.gate_proj", hidden, hidden * 3),
            ("mlp.up_proj", hidden, hidden * 3),
            ("mlp.down_proj", hidden * 3, hidden),
        ] {
            param(&format!("model.layers.{layer}.{name}"), k, n)?;
        }
    }
    param("model.norm", 0, hidden)?;
    param("model.embed_tokens", hidden, vocab)?;
    ranges[1..].sort_unstable_by_key(|r| r[2]);
    tensors.is_empty().then_some(ranges)
}

#[unsafe(no_mangle)]
pub extern "C" fn decoder_layout(file_len: usize) -> usize {
    DATA.with_borrow_mut(|data| {
        let Some(ranges) = layout(data, file_len) else {
            return 0;
        };
        result(data, bytemuck::cast_slice(&ranges))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_missing_tokenizer_and_malformed_headers() {
        assert_eq!(reserve_data(0), 0);
        assert_eq!(reserve_data(16_777_217), 0);
        DATA.set(b"{}".to_vec());
        assert!(!load_tokenizer());
        assert_eq!(tokenize(1), 0);
        assert_eq!(decode_token(12095), 0);
        DATA.set(b"truncated".to_vec());
        assert_eq!(decoder_layout(9), 0);
    }

    #[test]
    #[ignore = "requires NUVEC_QWEN_DIR with the pinned Qwen3-0.6B-4bit files"]
    fn pinned_ranges_and_tokenizer() {
        check_snapshot("NUVEC_QWEN_DIR", 78_296, 335_450_584);
    }

    #[test]
    #[ignore = "requires NUVEC_QWEN_BASE_DIR with the pinned Qwen3-0.6B-Base-4bit files"]
    fn pinned_base_ranges_and_tokenizer() {
        check_snapshot("NUVEC_QWEN_BASE_DIR", 78_260, 335_450_548);
    }

    fn check_snapshot(variable: &str, header_len: usize, file_len: usize) {
        use std::{io::Read, path::PathBuf};
        let dir = PathBuf::from(std::env::var_os(variable).unwrap());
        let mut header = vec![0; header_len];
        std::fs::File::open(dir.join("model.safetensors"))
            .unwrap()
            .read_exact(&mut header)
            .unwrap();
        assert!(layout(&header, file_len - 1).is_none());
        let mut ranges = layout(&header, file_len).unwrap();
        assert_eq!(ranges.remove(0), [28, 151936, 16, 8, 128, 0]);
        assert_eq!(ranges.len(), 704);
        let mut cursor = header.len() as u32;
        for [index, words, offset, bytes, dst, unit] in ranges {
            assert!(index < 310);
            assert_eq!(offset, cursor);
            assert!(dst + bytes / unit <= words);
            cursor += bytes;
        }
        assert_eq!(cursor as usize, file_len);
        DATA.set(std::fs::read(dir.join("tokenizer.json")).unwrap());
        assert!(load_tokenizer());
        DATA.set(b"The capital of France is".to_vec());
        assert_ne!(tokenize(1), 0);
        DATA.with_borrow(|buf| assert_eq!(buf.len(), 4 + 5 * 4));
        assert_ne!(decode_token(12095), 0);
        DATA.with_borrow(|buf| assert_eq!(&buf[4..], b" Paris"));
        let ids = TOKENIZER.with_borrow(|t| t.as_ref().unwrap().encode("🦦"));
        assert!(ids.len() > 1);
        // An interrupted stream must never complete a character in the next request.
        assert_ne!(decode_token(ids[0]), 0);
        DATA.with_borrow(|buf| assert_eq!(buf.len(), 4));
        DATA.set(b"Hello".to_vec());
        assert_ne!(tokenize(16), 0);
        assert_ne!(decode_token(12095), 0);
        DATA.with_borrow(|buf| assert_eq!(&buf[4..], b" Paris"));
        let mut text = String::new();
        for id in ids.into_iter().chain([u32::MAX]) {
            assert_ne!(decode_token(id), 0);
            DATA.with_borrow(|buf| text.push_str(std::str::from_utf8(&buf[4..]).unwrap()));
        }
        assert_eq!(text, "🦦");
        for max_tokens in [0, 4097, usize::MAX] {
            DATA.set(b"Hello".to_vec());
            assert_eq!(tokenize(max_tokens), 0);
        }
        DATA.set(vec![b'1'; 4065]);
        assert_ne!(tokenize(32), 0);
        for (n, requested) in [(4066, 32), (4097, 1), (2, 4096), (32_768, 32)] {
            DATA.set(vec![b'1'; n]);
            assert_ne!(tokenize(requested), 0);
            DATA.with_borrow(|buf| assert_eq!(buf.as_slice(), &(-(n as i32)).to_le_bytes()));
        }
        DATA.set(vec![b'1'; 4096]);
        assert_ne!(tokenize(1), 0);
        DATA.set(vec![b'1'; 32_769]);
        assert_eq!(tokenize(1), 0);
    }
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
        [heads, keys, hidden, ff, 256, CONTEXT],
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
fn intermediate_prefix_can_stop_at_the_last_value_copy() {
    for block in [&WIDE, &SMALL] {
        let steps = &block[1..];
        let mut attention = steps.iter().enumerate().filter(|(_, s)| s[0] == ATTEND);
        let (i, step) = attention.next().unwrap();
        assert!(attention.next().is_none());
        let prefix = &steps[..i];
        assert!(prefix.iter().any(|s| s[0] == RMS_ROPE && s[3] == 1));
        assert!(prefix.iter().any(|s| s[0] == LINEAR && s[3] == step[2]));
        assert!(steps[i..].iter().all(|s| !matches!(s[3], 1 | 2)));
    }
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
        (0, 256),
        (32, 1),
        (256, 1),
        (257, 256),
        (3840, 256),
        (4095, 1),
    ] {
        assert_ne!(decoder_block(16, 8, 128, at, rows), 0);
    }
    for (at, rows) in [(0, 0), (0, 257), (3841, 256), (4096, 1), (u32::MAX, 1)] {
        assert_eq!(decoder_block(16, 8, 128, at, rows), 0);
    }
    assert_ne!(decoder_block(4, 2, 128, 0, 3), 0);
    assert_eq!(decoder_block(16, 7, 128, 0, 1), 0);
    assert_eq!(decoder_block(8, 8, 128, 0, 1), 0);
    assert_eq!(decoder_block(16, 8, 64, 0, 1), 0);
}
