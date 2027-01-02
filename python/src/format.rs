//! MLX's print options for `repr`.

static PRECISION: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(-1);

/// The digits `repr` prints (MLX's print options; -1 is the default, 6).
pub(crate) fn precision() -> usize {
    match PRECISION.load(std::sync::atomic::Ordering::Relaxed) {
        p if p < 0 => 6,
        p => p as usize,
    }
}

/// The options `repr` uses.
#[pyo3::pyclass(frozen, name = "PrintOptions", module = "nuvec")]
pub(crate) struct PrintOptions {
    /// Significant digits of floating-point elements (-1: the default, 6).
    #[pyo3(get)]
    precision: i32,
}

/// Set the options `repr` uses.
#[pyo3::pyfunction]
#[pyo3(signature = (precision = -1), text_signature = "(precision=-1)")]
pub(crate) fn set_printoptions(precision: i32) {
    PRECISION.store(precision, std::sync::atomic::Ordering::Relaxed);
}

/// The options `repr` uses.
#[pyo3::pyfunction]
pub(crate) fn get_printoptions() -> PrintOptions {
    PrintOptions {
        precision: PRECISION.load(std::sync::atomic::Ordering::Relaxed),
    }
}
