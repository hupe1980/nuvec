//! Separate Wasm entry points let GPU inference skip the CPU evaluator.
#[cfg(any(test, not(any(feature = "planner", feature = "language"))))]
mod cpu;
#[cfg(feature = "language")]
mod language;
#[cfg(any(test, feature = "planner"))]
mod planner;
