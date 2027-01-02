//! Functions of complex numbers, computed in f64 and rounded once. Branch cuts are C99's, as
//! MLX's; the inverse functions are Kahan's ("Branch cuts for complex elementary functions").

use crate::Complex64;
use crate::primitive::UnaryOp;

#[derive(Clone, Copy)]
struct Z {
    re: f64,
    im: f64,
}

const fn z(re: f64, im: f64) -> Z {
    Z { re, im }
}

impl From<Complex64> for Z {
    fn from(c: Complex64) -> Self {
        z(f64::from(c.re), f64::from(c.im))
    }
}

impl From<Z> for Complex64 {
    fn from(c: Z) -> Self {
        Self::new(c.re as f32, c.im as f32)
    }
}

impl Z {
    fn plus(self, o: Self) -> Self {
        z(self.re + o.re, self.im + o.im)
    }

    fn times(self, o: Self) -> Self {
        z(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }

    fn scale(self, by: f64) -> Self {
        z(self.re * by, self.im * by)
    }

    fn inverse(self) -> Self {
        let d = self.re * self.re + self.im * self.im;
        z(self.re / d, -self.im / d)
    }

    /// `i · z`, which turns hyperbolic functions into circular ones; [`Self::turn_back`]
    /// is `−i · z`.
    fn turn(self) -> Self {
        z(-self.im, self.re)
    }

    fn turn_back(self) -> Self {
        z(self.im, -self.re)
    }

    fn exp(self) -> Self {
        let size = self.re.exp();
        if self.im == 0.0 || size == 0.0 {
            return z(size, if size == 0.0 { 0.0 } else { self.im });
        }
        z(size * self.im.cos(), size * self.im.sin())
    }

    fn ln(self) -> Self {
        z(self.re.hypot(self.im).ln(), self.im.atan2(self.re))
    }

    fn ln_1p(self) -> Self {
        let (x, y) = (self.re, self.im);
        z(0.5 * (x * (2.0 + x) + y * y).ln_1p(), y.atan2(1.0 + x))
    }

    fn sqrt(self) -> Self {
        let size = self.re.hypot(self.im);
        if size == 0.0 {
            return z(0.0, self.im);
        }
        let t = (0.5 * (size + self.re.abs())).sqrt();
        match self.re >= 0.0 {
            true => z(t, self.im / (2.0 * t)),
            false => z(self.im.abs() / (2.0 * t), t.copysign(self.im)),
        }
    }

    fn sinh(self) -> Self {
        z(
            self.re.sinh() * self.im.cos(),
            self.re.cosh() * self.im.sin(),
        )
    }

    fn cosh(self) -> Self {
        z(
            self.re.cosh() * self.im.cos(),
            self.re.sinh() * self.im.sin(),
        )
    }

    fn tanh(self) -> Self {
        // Beyond this the real part rounds to one.
        if self.re.abs() > 40.0 {
            return z(1f64.copysign(self.re), 0.0);
        }
        let (sinh, cosh) = (self.re.sinh(), self.re.cosh());
        let (sin, cos) = self.im.sin_cos();
        let d = sinh * sinh + cos * cos;
        z(sinh * cosh / d, sin * cos / d)
    }

    /// `√(1 − z)` and `√(1 + z)`.
    fn roots(self) -> (Self, Self) {
        (
            z(1.0 - self.re, -self.im).sqrt(),
            z(1.0 + self.re, self.im).sqrt(),
        )
    }

    fn asin(self) -> Self {
        let (minus, plus) = self.roots();
        z(
            self.re.atan2(minus.times(plus).re),
            (minus.re * plus.im - minus.im * plus.re).asinh(),
        )
    }

    fn acos(self) -> Self {
        let (minus, plus) = self.roots();
        z(
            2.0 * minus.re.atan2(plus.re),
            (plus.re * minus.im - plus.im * minus.re).asinh(),
        )
    }

    fn acosh(self) -> Self {
        let minus = z(self.re - 1.0, self.im).sqrt();
        let plus = z(self.re + 1.0, self.im).sqrt();
        z(
            (minus.re * plus.re + minus.im * plus.im).asinh(),
            2.0 * minus.im.atan2(plus.re),
        )
    }

    fn atanh(self) -> Self {
        let (x, y) = (self.re.abs(), self.im);
        let re = 0.25 * (4.0 * x / ((1.0 - x) * (1.0 - x) + y * y)).ln_1p();
        let im = 0.5 * (2.0 * y).atan2((1.0 - x) * (1.0 + x) - y * y);
        z(re.copysign(self.re), im)
    }
}

pub(super) fn unary(op: UnaryOp, x: Complex64) -> Complex64 {
    use std::f64::consts::{LN_2, LN_10};
    let x = Z::from(x);
    match op {
        UnaryOp::Exp => x.exp(),
        UnaryOp::Log => x.ln(),
        UnaryOp::Log2 => x.ln().scale(1.0 / LN_2),
        UnaryOp::Log10 => x.ln().scale(1.0 / LN_10),
        UnaryOp::Log1p => x.ln_1p(),
        UnaryOp::Sqrt => x.sqrt(),
        UnaryOp::Rsqrt => x.sqrt().inverse(),
        UnaryOp::Sinh => x.sinh(),
        UnaryOp::Cosh => x.cosh(),
        UnaryOp::Tanh => x.tanh(),
        UnaryOp::Sin => x.turn().sinh().turn_back(),
        UnaryOp::Cos => x.turn().cosh(),
        UnaryOp::Tan => x.turn().tanh().turn_back(),
        UnaryOp::ArcSin => x.asin(),
        UnaryOp::ArcCos => x.acos(),
        UnaryOp::ArcCosh => x.acosh(),
        UnaryOp::ArcTanh => x.atanh(),
        UnaryOp::ArcSinh => x.turn().asin().turn_back(),
        UnaryOp::ArcTan => x.turn().atanh().turn_back(),
        UnaryOp::Round => z(x.re.round_ties_even(), x.im.round_ties_even()),
        _ => unreachable!("{} of a complex number: {}", op.name(), super::REJECTED),
    }
    .into()
}

/// `a^b` by the principal logarithm; `0^b` is 0, or 1 for `b = 0`, where it is defined.
pub(super) fn power(a: Complex64, b: Complex64) -> Complex64 {
    let (a, b) = (Z::from(a), Z::from(b));
    if (b.re, b.im) == (0.0, 0.0) {
        return Complex64::new(1.0, 0.0);
    }
    if (a.re, a.im) == (0.0, 0.0) {
        let out = if b.re > 0.0 { 0.0 } else { f32::NAN };
        return Complex64::new(out, out);
    }
    b.times(a.ln()).exp().into()
}

/// `ln(e^a + e^b)`, taken from the larger operand in the order of [`less`].
pub(super) fn logaddexp(a: Complex64, b: Complex64) -> Complex64 {
    let (low, high) = if less(a, b) { (a, b) } else { (b, a) };
    if high.re == f32::NEG_INFINITY {
        return high;
    }
    let (low, high) = (Z::from(low), Z::from(high));
    high.plus(low.plus(high.scale(-1.0)).exp().ln_1p()).into()
}

/// NumPy's and MLX's order: by the real part, then by the imaginary part.
pub(super) fn less(a: Complex64, b: Complex64) -> bool {
    a.re < b.re || (a.re == b.re && a.im < b.im)
}

pub(super) fn is_nan(a: Complex64) -> bool {
    a.re.is_nan() || a.im.is_nan()
}
