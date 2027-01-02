//! Printing values as MLX does: nested brackets, floats with six significant digits, and the
//! first and last three entries of every axis longer than six.

use crate::{Array, Complex64, DType, Element, Result, bf16, f16};

/// Entries kept at each end of a long axis.
const EDGE: usize = 3;

/// `x` as C's `%g` with `digits` significant digits: `0.333333`, `1e+10`, `100000`.
fn general(x: f64, digits: usize) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf" } else { "-inf" }.into();
    }
    let trim = |s: &str| match s.contains('.') {
        true => s.trim_end_matches('0').trim_end_matches('.').to_string(),
        false => s.to_string(),
    };
    let digits = digits.max(1);
    // The exponent after rounding to `digits`.
    let scientific = format!("{x:.*e}", digits - 1);
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    if exponent < -4 || exponent >= digits as i32 {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", trim(mantissa), exponent.abs())
    } else {
        let decimals = (digits as i32 - 1 - exponent).max(0) as usize;
        trim(&format!("{x:.decimals$}"))
    }
}

/// The printed entries of an axis; `None` is the `...` between them.
fn shown(n: usize) -> Vec<Option<usize>> {
    if n <= 2 * EDGE {
        return (0..n).map(Some).collect();
    }
    let ends = (0..EDGE).chain(n - EDGE..n).map(Some);
    let mut all: Vec<_> = ends.collect();
    all.insert(EDGE, None);
    all
}

/// The values of `a` as nested brackets (`[[1, 2],\n       [3, 4]]`), indented for an
/// `array(` prefix; a 0-D array is its element. Reads only what it prints.
pub(crate) fn values(a: &Array, digits: usize) -> Result<String> {
    let mut places = Vec::new();
    place(a, 0, 0, &mut places);
    let texts = texts(a, &places, digits)?;
    let mut out = String::new();
    write(&mut out, a.dims(), 0, &mut texts.into_iter());
    Ok(out)
}

/// The printed elements' places in memory, in row-major order.
fn place(a: &Array, axis: usize, at: isize, places: &mut Vec<isize>) {
    if axis == a.ndim() {
        return places.push(at);
    }
    for i in shown(a.dims()[axis]).into_iter().flatten() {
        place(a, axis + 1, at + i as isize * a.strides()[axis], places);
    }
}

fn texts(a: &Array, places: &[isize], digits: usize) -> Result<Vec<String>> {
    fn map<T: Element>(a: &Array, at: &[isize], f: impl Fn(T) -> String) -> Result<Vec<String>> {
        Ok(a.elements_at::<T>(at)?.into_iter().map(f).collect())
    }
    let float = |x: f64| general(x, digits);
    match a.dtype() {
        DType::Bool => map(a, places, |x: bool| if x { "True" } else { "False" }.into()),
        DType::U8 => map(a, places, |x: u8| x.to_string()),
        DType::U16 => map(a, places, |x: u16| x.to_string()),
        DType::U32 => map(a, places, |x: u32| x.to_string()),
        DType::U64 => map(a, places, |x: u64| x.to_string()),
        DType::I8 => map(a, places, |x: i8| x.to_string()),
        DType::I16 => map(a, places, |x: i16| x.to_string()),
        DType::I32 => map(a, places, |x: i32| x.to_string()),
        DType::I64 => map(a, places, |x: i64| x.to_string()),
        DType::F16 => map(a, places, |x: f16| float(x.to_f64())),
        DType::BF16 => map(a, places, |x: bf16| float(x.to_f64())),
        DType::F32 => map(a, places, |x: f32| float(f64::from(x))),
        DType::F64 => map(a, places, float),
        DType::Complex64 => map(a, places, |z: Complex64| {
            let sign = if z.im.is_sign_negative() && !z.im.is_nan() {
                '-'
            } else {
                '+'
            };
            let (re, im) = (f64::from(z.re), f64::from(z.im.abs()));
            format!("{}{sign}{}j", float(re), float(im))
        }),
    }
}

fn write(out: &mut String, dims: &[usize], depth: usize, texts: &mut impl Iterator<Item = String>) {
    let Some((&n, rest)) = dims.split_first() else {
        return out.extend(texts.next());
    };
    out.push('[');
    for (k, i) in shown(n).into_iter().enumerate() {
        if k > 0 && rest.is_empty() {
            out.push_str(", ");
        } else if k > 0 {
            // Rows on their own lines, aligned under `array([`.
            out.push_str(",\n");
            out.push_str(&" ".repeat("array(".len() + depth + 1));
        }
        match i {
            None => out.push_str("..."),
            Some(_) => write(out, rest, depth + 1, texts),
        }
    }
    out.push(']');
}

#[cfg(test)]
mod tests {
    use super::general;
    use crate::Array;

    #[test]
    fn floats_print_as_printf_g() {
        for (x, text) in [
            (1.0 / 3.0, "0.333333"),
            (2.0, "2"),
            (0.0, "0"),
            (-0.0, "-0"),
            (1e10, "1e+10"),
            (1e-5, "1e-05"),
            (100_000.5, "100000"),
            (-3.402_823_466_385_288_6e38, "-3.40282e+38"),
            (f64::from(0.1f32), "0.1"),
        ] {
            assert_eq!(general(x, 6), text);
        }
        let third = Array::from(1.0f32 / 3.0);
        assert_eq!(format!("{third:.2}"), "array(0.33, dtype=float32)");
    }

    #[test]
    fn mlx_style() {
        let a = crate::array![[1, 2], [3, 4]];
        assert_eq!(
            a.to_string(),
            "array([[1, 2],\n       [3, 4]], dtype=int32)"
        );
        assert_eq!(Array::from(true).to_string(), "array(True, dtype=bool)");
        let cube = crate::ops::arange(0, 8, 1).reshape([2, 2, 2]);
        assert_eq!(
            cube.to_string(),
            "array([[[0, 1],\n        [2, 3]],\n       [[4, 5],\n        [6, 7]]], dtype=int32)"
        );
        // Entries come from their places, also in a transposed view.
        let long = crate::ops::arange(0, 2000, 1).reshape([1000, 2]);
        assert_eq!(
            long.t().to_string(),
            "array([[0, 2, 4, ..., 1994, 1996, 1998],\n       \
             [1, 3, 5, ..., 1995, 1997, 1999]], dtype=int32)"
        );
        let empty = crate::ops::zeros([2, 0], crate::DType::F32);
        assert_eq!(empty.to_string(), "array([[],\n       []], dtype=float32)");
        let bad = long.reshape([7, -1]);
        assert!(bad.to_string().starts_with("<failed: [reshape] "), "{bad}");
        let debug = format!("{bad:?}");
        assert!(
            debug.contains("failed") && debug.contains("reshape"),
            "{debug}"
        );
        let lazy = &long + 1;
        assert!(format!("{lazy:?}").contains("unevaluated"));
        assert!(!lazy.is_evaluated(), "Debug never evaluates");
    }
}
