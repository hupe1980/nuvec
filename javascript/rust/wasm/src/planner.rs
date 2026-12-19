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
pub extern "C" fn inspect_header(file_len: usize) -> usize {
    HEADER.with_borrow_mut(|bytes| {
        if file_len > 1 << 26 || bytes.len() > file_len {
            return 0;
        }
        let Ok(tensors) = nuvec::io::safetensors_header(bytes, file_len) else {
            return 0;
        };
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
        bytes.clear();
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
