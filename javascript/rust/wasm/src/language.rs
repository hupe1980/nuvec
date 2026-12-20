//! Optional browser language runtime. The worker authenticates both files
//! before parsing. Only the header, tokenizer and prompts enter Wasm.
use nuvec::{DType, io};
use nuvec_lm::{StreamDecoder, Tokenizer};
use std::cell::RefCell;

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
pub extern "C" fn tokenize() -> usize {
    STREAM.set(StreamDecoder::default());
    TOKENIZER.with_borrow(|t| {
        DATA.with_borrow_mut(|data| {
            let Some(t) = t else { return 0 };
            if data.len() > 4096 {
                return 0;
            }
            let Ok(text) = std::str::from_utf8(data) else {
                return 0;
            };
            let ids = t.encode(text);
            if !(1..=512).contains(&ids.len()) {
                return 0;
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
        assert_eq!(tokenize(), 0);
        assert_eq!(decode_token(12095), 0);
        DATA.set(b"truncated".to_vec());
        assert_eq!(decoder_layout(9), 0);
    }

    #[test]
    #[ignore = "requires NUVEC_QWEN_DIR with the pinned Qwen3-0.6B-4bit files"]
    fn pinned_ranges_and_tokenizer() {
        use std::{io::Read, path::PathBuf};
        let dir = PathBuf::from(std::env::var_os("NUVEC_QWEN_DIR").unwrap());
        let mut header = vec![0; 78_296];
        std::fs::File::open(dir.join("model.safetensors"))
            .unwrap()
            .read_exact(&mut header)
            .unwrap();
        assert!(layout(&header, 335_450_583).is_none());
        let mut ranges = layout(&header, 335_450_584).unwrap();
        assert_eq!(ranges.remove(0), [28, 151936, 16, 8, 128, 0]);
        assert_eq!(ranges.len(), 704);
        let mut cursor = header.len() as u32;
        for [index, words, offset, bytes, dst, unit] in ranges {
            assert!(index < 310);
            assert_eq!(offset, cursor);
            assert!(dst + bytes / unit <= words);
            cursor += bytes;
        }
        assert_eq!(cursor, 335_450_584);
        DATA.set(std::fs::read(dir.join("tokenizer.json")).unwrap());
        assert!(load_tokenizer());
        DATA.set(b"The capital of France is".to_vec());
        assert_ne!(tokenize(), 0);
        DATA.with_borrow(|buf| assert_eq!(buf.len(), 4 + 5 * 4));
        assert_ne!(decode_token(12095), 0);
        DATA.with_borrow(|buf| assert_eq!(&buf[4..], b" Paris"));
        let ids = TOKENIZER.with_borrow(|t| t.as_ref().unwrap().encode("🦦"));
        assert!(ids.len() > 1);
        let mut text = String::new();
        for id in ids.into_iter().chain([u32::MAX]) {
            assert_ne!(decode_token(id), 0);
            DATA.with_borrow(|buf| text.push_str(std::str::from_utf8(&buf[4..]).unwrap()));
        }
        assert_eq!(text, "🦦");
        DATA.set(vec![b'1'; 512]);
        assert_ne!(tokenize(), 0);
        DATA.set(vec![b'1'; 513]);
        assert_eq!(tokenize(), 0);
    }
}
