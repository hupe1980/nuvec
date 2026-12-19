//! Separate Wasm entry points let GPU inference skip the CPU evaluator.
#[cfg(any(test, not(feature = "planner")))]
mod cpu;
#[cfg(any(test, feature = "planner"))]
mod planner;
