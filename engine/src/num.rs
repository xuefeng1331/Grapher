//! The number types the engine evaluates with: f64, DD ("double-double": an unevaluated sum of two f64s, ~32
//! significant digits) for deep zoom, where f64 rounding noise (~1e-16) becomes visible on screen, and Big
//! (big.rs) past that.
use crate::big::{Big, MAXL};
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::sync::{Arc, OnceLock};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum F1 {
    Sin, Cos, Tan, Sec, Csc, Cot, Asin, Acos, Atan, Sinh, Cosh, Tanh, Asinh, Acosh, Atanh,
    Sqrt, Cbrt, Exp, Ln, Log10, Log2, Abs, Floor, Ceil, Round, Sign,
}

pub trait Num:
    Copy + Send + Sync + PartialOrd
    + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self> + Neg<Output = Self>
{
    fn from_dd(v: DD) -> Self;
    fn from_f64(v: f64) -> Self;
    /// a number written in a formula, to this type's precision
    fn lit(k: &Lit) -> Self {
        Self::from_dd(k.dd)
    }
    /// decimal text such as the view centre the page sends
    fn parse(s: &str) -> Self {
        Self::from_dd(parse_dd(s))
    }
    fn f64(self) -> f64;
    fn f1(self, f: F1) -> Self;
    fn pow(self, e: Self) -> Self;
    fn powi(self, k: i32) -> Self;
    fn atan2(self, x: Self) -> Self;
    fn nan() -> Self {
        Self::from_f64(f64::NAN)
    }
    fn is_nan(self) -> bool {
        self.f64().is_nan()
    }
}

impl Num for f64 {
    fn from_dd(v: DD) -> f64 {
        v.hi
    }
    fn parse(s: &str) -> f64 {
        s.parse().unwrap_or(f64::NAN)
    }
    fn from_f64(v: f64) -> f64 {
        v
    }
    fn f64(self) -> f64 {
        self
    }
    fn f1(self, f: F1) -> f64 {
        use F1::*;
        match f {
            Sin => self.sin(),
            Cos => self.cos(),
            Tan => self.tan(),
            Sec => 1.0 / self.cos(),
            Csc => 1.0 / self.sin(),
            Cot => 1.0 / self.tan(),
            Asin => self.asin(),
            Acos => self.acos(),
            Atan => self.atan(),
            Sinh => self.sinh(),
            Cosh => self.cosh(),
            Tanh => self.tanh(),
            Asinh => self.asinh(),
            Acosh => self.acosh(),
            Atanh => self.atanh(),
            Sqrt => self.sqrt(),
            Cbrt => self.cbrt(),
            Exp => self.exp(),
            Ln => self.ln(),
            Log10 => self.log10(),
            Log2 => self.log2(),
            Abs => self.abs(),
            Floor => self.floor(),
            Ceil => self.ceil(),
            Round => (self + 0.5).floor(), // like JavaScript's Math.round
            Sign => if self > 0.0 { 1.0 } else if self < 0.0 { -1.0 } else { self },
        }
    }
    fn pow(self, e: f64) -> f64 {
        self.powf(e)
    }
    fn powi(self, k: i32) -> f64 {
        f64::powi(self, k)
    }
    fn atan2(self, x: f64) -> f64 {
        f64::atan2(self, x)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct DD {
    pub hi: f64,
    pub lo: f64,
}

pub const PI: DD = DD { hi: 3.141592653589793116e+00, lo: 1.224646799147353207e-16 };
pub const E: DD = DD { hi: 2.718281828459045091e+00, lo: 1.445646891729250158e-16 };
const PI_2: DD = DD { hi: 1.570796326794896558e+00, lo: 6.123233995736766036e-17 };
const LN2: DD = DD { hi: 6.931471805599452862e-01, lo: 2.319046813846299558e-17 };
const LN10: DD = DD { hi: 2.302585092994045901e+00, lo: -2.170756223382249351e-16 };

#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

#[inline]
fn fast_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    (s, b - (s - a))
}

#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    #[cfg(target_feature = "fma")]
    return (p, a.mul_add(b, -p));
    // a build for any PC has no FMA instruction: Dekker's exact product, far quicker than a software fma
    #[cfg(not(target_feature = "fma"))]
    {
        let split = |v: f64| {
            let t = v * 134217729.0; // 2^27 + 1
            let hi = t - (t - v);
            (hi, v - hi)
        };
        let ((ah, al), (bh, bl)) = (split(a), split(b));
        (p, ((ah * bh - p) + ah * bl + al * bh) + al * bl)
    }
}

impl DD {
    pub const ZERO: DD = DD { hi: 0.0, lo: 0.0 };
    pub const ONE: DD = DD { hi: 1.0, lo: 0.0 };

    pub fn new(hi: f64) -> DD {
        DD { hi, lo: 0.0 }
    }

    fn sum(s: f64, e: f64) -> DD {
        let (hi, lo) = fast_two_sum(s, e);
        DD { hi, lo }
    }

    pub fn sqrt(self) -> DD {
        if !(self.hi > 0.0) || self.hi.is_infinite() {
            return DD::new(self.hi.sqrt());
        }
        let q = DD::new(self.hi.sqrt());
        q + DD::new((self - q * q).hi / (2.0 * q.hi)) // one Newton step doubles the digits
    }

    pub fn exp(self) -> DD {
        if self.hi > 709.8 {
            return DD::new(f64::INFINITY);
        }
        if self.hi < -745.2 {
            return DD::ZERO;
        }
        if self.hi.is_nan() {
            return self;
        }
        // e^x = 2^k * (e^(r/1024))^1024 with r = x - k ln2; the series converges fast for tiny r/1024
        let k = (self.hi / LN2.hi).round();
        let s = (self - LN2 * k) * (1.0 / 1024.0);
        let (mut t, mut m) = (s, s); // m = e^s - 1
        for i in 2..11 {
            t = t * s / DD::new(i as f64);
            m = m + t;
        }
        for _ in 0..10 {
            m = m * 2.0 + m * m; // (1+m)^2 - 1
        }
        let p = 2f64.powi(k as i32);
        let r = m + DD::ONE;
        DD { hi: r.hi * p, lo: r.lo * p }
    }

    pub fn ln(self) -> DD {
        if !(self.hi > 0.0) || self.hi.is_infinite() {
            return DD::new(self.hi.ln());
        }
        let x = DD::new(self.hi.ln());
        x + self * (-x).exp() - DD::ONE // Newton step on e^x = self
    }

    fn sin_cos(self) -> (DD, DD) {
        if !(self.hi.abs() < 1e15) {
            let (s, c) = self.hi.sin_cos();
            return (DD::new(s), DD::new(c));
        }
        let k = (self.hi / PI_2.hi).round();
        let r = self - PI_2 * k; // |r| <= pi/4
        let r2 = r * r;
        let (mut s, mut c, mut ts, mut tc) = (r, DD::ONE, r, DD::ONE);
        for i in 1..15 {
            let i = i as f64;
            ts = -ts * r2 / DD::new(2.0 * i * (2.0 * i + 1.0));
            tc = -tc * r2 / DD::new((2.0 * i - 1.0) * 2.0 * i);
            s = s + ts;
            c = c + tc;
        }
        match (k as i64).rem_euclid(4) {
            0 => (s, c),
            1 => (c, -s),
            2 => (-s, -c),
            _ => (-c, s),
        }
    }

    fn atan2_dd(self, x: DD) -> DD {
        let t = self.hi.atan2(x.hi);
        if !(self.hi.is_finite() && x.hi.is_finite()) || (self.hi == 0.0 && x.hi == 0.0) || t.is_nan() {
            return DD::new(t);
        }
        let t = DD::new(t);
        let (s, c) = t.sin_cos();
        t - (x * s - self * c) / (x * c + self * s) // Newton step on x sin t = y cos t
    }

    fn floor_dd(self) -> DD {
        let f = self.hi.floor();
        if f == self.hi { DD::sum(f, self.lo.floor()) } else { DD::new(f) }
    }

    fn pow_int(self, k: i32) -> DD {
        let (mut n, mut b, mut r) = (k.unsigned_abs(), self, DD::ONE);
        while n > 0 {
            if n & 1 == 1 {
                r = r * b;
            }
            n >>= 1;
            if n > 0 {
                b = b * b;
            }
        }
        if k < 0 { DD::ONE / r } else { r }
    }
}

/// pi, e, tau, phi
pub fn named(n: &str) -> Option<DD> {
    Some(match n {
        "pi" => PI,
        "e" => E,
        "tau" => PI * 2.0,
        "phi" => (DD::ONE + DD::new(5.0).sqrt()) * 0.5,
        _ => return None,
    })
}

/// a number as written in a formula: `dd` serves f64 and DD math, Big re-reads the text ("0.1", "pi") at its
/// own precision, once per request
#[derive(Clone, Debug)]
pub struct Lit {
    pub dd: DD,
    text: Option<Arc<(String, OnceLock<Big<MAXL>>)>>, // None: dd is exact
}

impl Lit {
    pub fn exact(v: f64) -> Lit {
        Lit { dd: DD::new(v), text: None }
    }
    pub fn text(s: &str) -> Lit {
        let dd = named(s).unwrap_or_else(|| parse_dd(s));
        if named(s).is_none() && dd.lo == 0.0 && dd.hi.fract() == 0.0 && dd.hi.abs() < 9e15 {
            return Lit { dd, text: None };
        }
        Lit { dd, text: Some(Arc::new((s.into(), OnceLock::new()))) }
    }
    pub fn neg(&self) -> Lit {
        Lit { dd: -self.dd, text: self.text.as_ref().map(|t| Arc::new((format!("-{}", t.0), OnceLock::new()))) }
    }
    /// the number as typed ("0.1", "-2.5e3"); None when `dd` holds it exactly
    pub fn source(&self) -> Option<&str> {
        self.text.as_ref().map(|t| t.0.as_str())
    }
    pub fn big(&self) -> Option<&Big<MAXL>> {
        self.text.as_ref().map(|t| t.1.get_or_init(|| Big::parse_text(&t.0)))
    }
}

/// decimal text to DD, so slider values like 0.1 are exact to ~32 digits
pub fn parse_dd(s: &str) -> DD {
    if let Some(r) = s.strip_prefix('-') {
        return -parse_dd(r);
    }
    let (mant, exp) = match s.find(|c| c == 'e' || c == 'E') {
        Some(i) => (&s[..i], s[i + 1..].parse::<i32>().unwrap_or(0)),
        None => (s, 0),
    };
    let (mut v, mut scale, mut frac) = (DD::ZERO, 0i32, false);
    for ch in mant.chars() {
        if ch == '.' {
            frac = true;
            continue;
        }
        v = v * 10.0 + DD::new(ch.to_digit(10).unwrap_or(0) as f64);
        if frac {
            scale -= 1;
        }
    }
    if v.hi == 0.0 {
        return DD::ZERO;
    }
    let e = exp.saturating_add(scale).clamp(-400, 400);
    let ten = DD::new(10.0).pow_int(e.abs());
    if e >= 0 { v * ten } else { v / ten }
}

impl Add for DD {
    type Output = DD;
    fn add(self, b: DD) -> DD {
        let (s, e) = two_sum(self.hi, b.hi);
        if !s.is_finite() {
            return DD::new(s);
        }
        let (t, f) = two_sum(self.lo, b.lo);
        let (s, e) = fast_two_sum(s, e + t);
        DD::sum(s, e + f)
    }
}

impl Neg for DD {
    type Output = DD;
    fn neg(self) -> DD {
        DD { hi: -self.hi, lo: -self.lo }
    }
}

impl Sub for DD {
    type Output = DD;
    fn sub(self, b: DD) -> DD {
        self + -b
    }
}

impl Mul for DD {
    type Output = DD;
    fn mul(self, b: DD) -> DD {
        let (p, e) = two_prod(self.hi, b.hi);
        if !p.is_finite() {
            return DD::new(p);
        }
        DD::sum(p, e + (self.hi * b.lo + self.lo * b.hi))
    }
}

impl Mul<f64> for DD {
    type Output = DD;
    fn mul(self, b: f64) -> DD {
        let (p, e) = two_prod(self.hi, b);
        if !p.is_finite() {
            return DD::new(p);
        }
        DD::sum(p, e + self.lo * b)
    }
}

impl Div for DD {
    type Output = DD;
    fn div(self, b: DD) -> DD {
        let q1 = self.hi / b.hi;
        if !q1.is_finite() {
            return DD::new(q1);
        }
        let r = self - b * q1;
        let q2 = r.hi / b.hi;
        let q3 = (r - b * q2).hi / b.hi;
        DD::sum(q1, q2) + DD::new(q3)
    }
}

impl Num for DD {
    fn from_dd(v: DD) -> DD {
        v
    }
    fn from_f64(v: f64) -> DD {
        DD::new(v)
    }
    fn f64(self) -> f64 {
        self.hi
    }
    fn f1(self, f: F1) -> DD {
        use F1::*;
        let one = DD::ONE;
        match f {
            Sin => self.sin_cos().0,
            Cos => self.sin_cos().1,
            Tan => {
                let (s, c) = self.sin_cos();
                s / c
            }
            Sec => one / self.sin_cos().1,
            Csc => one / self.sin_cos().0,
            Cot => {
                let (s, c) = self.sin_cos();
                c / s
            }
            Asin => self.atan2_dd(((one - self) * (one + self)).sqrt()),
            Acos => ((one - self) * (one + self)).sqrt().atan2_dd(self),
            Atan => self.atan2_dd(one),
            Sinh => {
                let e = self.exp();
                (e - one / e) * 0.5
            }
            Cosh => {
                let e = self.exp();
                (e + one / e) * 0.5
            }
            Tanh if self.hi.abs() > 40.0 => DD::new(self.hi.signum()),
            Tanh => {
                let e = (self * 2.0).exp();
                (e - one) / (e + one)
            }
            Asinh => {
                let a = self.f1(Abs);
                let r = (a + (a * a + one).sqrt()).ln();
                if self.hi < 0.0 { -r } else { r }
            }
            Acosh => (self + (self * self - one).sqrt()).ln(),
            Atanh => ((one + self) / (one - self)).ln() * 0.5,
            Sqrt => self.sqrt(),
            Cbrt if self.hi == 0.0 || !self.hi.is_finite() => DD::new(self.hi.cbrt()),
            Cbrt => {
                let y = DD::new(self.hi.cbrt());
                y - (y * y * y - self) / (y * y * 3.0)
            }
            Exp => self.exp(),
            Ln => self.ln(),
            Log10 => self.ln() / LN10,
            Log2 => self.ln() / LN2,
            Abs => if self.hi < 0.0 { -self } else { self },
            Floor => self.floor_dd(),
            Ceil => -(-self).floor_dd(),
            Round => (self + DD::new(0.5)).floor_dd(),
            Sign => DD::new(Num::f1(self.hi, Sign)),
        }
    }
    fn pow(self, e: DD) -> DD {
        if e.lo == 0.0 && e.hi.fract() == 0.0 && e.hi.abs() < 1e9 {
            return self.pow_int(e.hi as i32);
        }
        if self.hi > 0.0 {
            (e * self.ln()).exp()
        } else if self.hi == 0.0 && e.hi > 0.0 {
            DD::ZERO
        } else if self.hi == 0.0 && e.hi < 0.0 {
            DD::new(f64::INFINITY)
        } else {
            DD::new(f64::NAN)
        }
    }
    fn powi(self, k: i32) -> DD {
        self.pow_int(k)
    }
    fn atan2(self, x: DD) -> DD {
        self.atan2_dd(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: DD, b: DD, tol: f64) {
        assert!((a - b).hi.abs() <= tol, "{a:?} vs {b:?}");
    }

    #[test]
    fn double_double_is_accurate_to_about_30_digits() {
        let two = DD::new(2.0);
        close(PI.f1(F1::Sin), DD::ZERO, 1e-30);
        close(two.ln().exp(), two, 1e-29);
        close(E.ln(), DD::ONE, 1e-30);
        close(two.sqrt() * two.sqrt(), two, 1e-30);
        close(DD::ONE.f1(F1::Atan) * 4.0, PI, 1e-30);
        close(DD::new(0.5).f1(F1::Asin) * 6.0, PI, 1e-29);
        close(parse_dd("0.1") * 10.0, DD::ONE, 1e-31);
        close(DD::new(3.0).pow(DD::new(0.5)), DD::new(3.0).sqrt(), 1e-29);
        close(DD::new(10.0).f1(F1::Log10), DD::ONE, 1e-30);
        close(DD::new(-8.0).f1(F1::Cbrt), DD::new(-2.0), 1e-30);
        let x = DD::new(0.7);
        let (s, c) = (x.f1(F1::Sin), x.f1(F1::Cos));
        close(s * s + c * c, DD::ONE, 1e-30);
        close(DD::new(100.0).f1(F1::Sin), DD::new(100f64.sin()), 1e-15);
        assert_eq!(parse_dd("2.5").hi, 2.5);
        assert_eq!(parse_dd("1e3").hi, 1000.0);
    }
}
