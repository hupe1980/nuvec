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

#[unsafe(no_mangle)]
pub extern "C" fn inspect_header(packed: bool) -> usize {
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
        if packed {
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
            let find = |name: &str| tensors.iter().find(|t| t.name == name);
            let (Some(w), Some(s), Some(b)) = (find("weight"), find("scales"), find("biases"))
            else {
                return 0;
            };
            let bias = find("bias");
            let [n, words] = w.shape[..] else {
                return 0;
            };
            if tensors.len() != 3 + usize::from(bias.is_some())
                || n == 0
                || words == 0
                || !words.is_multiple_of(8)
                || w.dtype != U32
                || s.dtype != F32
                || b.dtype != F32
                || s.shape != [n, words / 8]
                || b.shape != s.shape
                || bias.is_some_and(|t| t.dtype != F32 || t.shape != [n])
            {
                return 0;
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
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(dir).unwrap();

        let len = u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
        HEADER.with_borrow_mut(|bytes| *bytes = file[..8 + len].to_vec());
        assert_ne!(inspect_header(true), 0);
        HEADER.with_borrow(|bytes| {
            assert_eq!(&bytes[..4], &(file.len() as u32).to_le_bytes());
            let bytes = &bytes[4..];
            assert_eq!(bytes.len(), 24);
            assert_eq!(&bytes[..4], &3_u32.to_le_bytes());
            assert_eq!(&bytes[4..8], &64_u32.to_le_bytes());
            assert_ne!(&bytes[20..], &[0; 4]);
        });
    });
}
