//! `repr` of arrays as MLX prints them: C++ stream formatting, six significant digits.

/// `x` as C's `%g` with `precision` significant digits (`0.333333`, `1e+10`, `100000`).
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

pub(crate) fn general(x: f64, precision: usize) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf" } else { "-inf" }.into();
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0" } else { "0" }.into();
    }
    let p = precision.max(1);
    // The exponent after rounding to `p` significant digits.
    let sci = format!("{:.*e}", p - 1, x);
    let (mantissa, exp) = sci.split_once('e').unwrap_or((&sci, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    if exp < -4 || exp >= p as i32 {
        let mantissa = trim(mantissa);
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{mantissa}e{sign}{:02}", exp.abs())
    } else {
        let decimals = (p as i32 - 1 - exp).max(0) as usize;
        trim(&format!("{x:.decimals$}")).to_string()
    }
}

fn trim(s: &str) -> &str {
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.')
    } else {
        s
    }
}

/// Elements shown before and after `...` in a summarized dimension.
const EDGE: usize = 3;
/// Arrays with more elements are summarized.
const THRESHOLD: usize = 1000;

/// The body of `array(...)`: nested brackets over the row-major elements `item(i)`.
pub(crate) fn nested(item: &dyn Fn(usize) -> String, shape: &[usize], indent: usize) -> String {
    let summarize = shape.iter().product::<usize>() > THRESHOLD;
    let mut out = String::new();
    write(&mut out, item, 0, shape, 0, indent, summarize);
    out
}

#[allow(clippy::too_many_arguments)]
fn write(
    out: &mut String,
    item: &dyn Fn(usize) -> String,
    base: usize,
    shape: &[usize],
    depth: usize,
    indent: usize,
    summarize: bool,
) {
    if shape.is_empty() {
        out.push_str(&item(base));
        return;
    }
    let n = shape[0];
    let stride: usize = shape[1..].iter().product();
    out.push('[');
    let shown: Vec<Option<usize>> = if summarize && n > 2 * EDGE {
        (0..EDGE)
            .map(Some)
            .chain(std::iter::once(None))
            .chain((n - EDGE..n).map(Some))
            .collect()
    } else {
        (0..n).map(Some).collect()
    };
    for (k, i) in shown.iter().enumerate() {
        if k > 0 {
            out.push(',');
            if shape.len() > 1 {
                out.push('\n');
                out.push_str(&" ".repeat(indent + depth + 1));
            } else {
                out.push(' ');
            }
        }
        match i {
            Some(i) => write(
                out,
                item,
                base + i * stride,
                &shape[1..],
                depth + 1,
                indent,
                summarize,
            ),
            None => out.push_str("..."),
        }
    }
    out.push(']');
}

#[cfg(test)]
mod tests {
    use super::general;

    #[test]
    fn matches_printf_g() {
        assert_eq!(general(1.0 / 3.0, 6), "0.333333");
        assert_eq!(general(2.0, 6), "2");
        assert_eq!(general(1e10, 6), "1e+10");
        assert_eq!(general(1e-5, 6), "1e-05");
        assert_eq!(general(100000.5, 6), "100000");
        assert_eq!(general(1.14286, 6), "1.14286");
        assert_eq!(general(-3.4028234663852886e38, 6), "-3.40282e+38");
        assert_eq!(general(0.1, 6), "0.1");
    }
}
