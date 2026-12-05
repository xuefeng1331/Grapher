//! Big<L>: binary floating point with L 64-bit limbs of mantissa (~19 digits per limb) for zooms deeper than
//! double-double's 32 digits resolve. It is Copy like f64, so the VM and the drawing code use it unchanged;
//! render picks L from the zoom. Results are truncated, not rounded: the limb count keeps a margin of spare
//! bits over what the zoom needs, so the last-bit error never reaches the screen.
use crate::num::{Lit, Num, DD, F1};
use std::cmp::Ordering;
use std::f64::consts::{FRAC_PI_2, LN_2};
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::sync::LazyLock;

/// limbs of the shared constants (π, ln 2, the numbers written in formulas); every Big<L> in use has L < MAXL
pub const MAXL: usize = 18;

#[derive(Clone, Copy, Debug)]
pub struct Big<const L: usize> {
    m: [u64; L], // little-endian limbs; the top bit of m[L-1] is set, or every limb is 0 for zero
    e: i64,      // value = ±(m / 2^(64L)) · 2^e, so the mantissa part is in [0.5, 1)
    neg: bool,
    nan: bool,
}

/// shift left by n bits in place (bits pushed past the top are lost)
fn shl(m: &mut [u64], n: usize) {
    let (w, b) = (n / 64, n % 64);
    for i in (0..m.len()).rev() {
        let hi = if i >= w { m[i - w] << b } else { 0 };
        let lo = if b > 0 && i > w { m[i - w - 1] >> (64 - b) } else { 0 };
        m[i] = hi | lo;
    }
}

fn shr(m: &mut [u64], n: usize) {
    let (w, b, len) = (n / 64, n % 64, m.len());
    for i in 0..len {
        let lo = if i + w < len { m[i + w] >> b } else { 0 };
        let hi = if b > 0 && i + w + 1 < len { m[i + w + 1] << (64 - b) } else { 0 };
        m[i] = lo | hi;
    }
}

fn leading_zeros(m: &[u64]) -> usize {
    match (0..m.len()).rev().find(|&i| m[i] != 0) {
        Some(i) => (m.len() - 1 - i) * 64 + m[i].leading_zeros() as usize,
        None => m.len() * 64,
    }
}

/// Newton steps that take a 50-bit f64 start to L limbs (each step doubles the good bits)
fn newton_steps<const L: usize>() -> usize {
    let (mut bits, mut n) = (50, 0);
    while bits < 64 * L {
        bits *= 2;
        n += 1;
    }
    n
}

struct Consts {
    pi: Big<MAXL>,
    ln2: Big<MAXL>,
}

static CONSTS: LazyLock<Consts> = LazyLock::new(|| {
    // atan(1/q) (alternating) or atanh(1/q) = Σ 1/((2k+1) q^(2k+1))
    let series = |q: u64, alternate: bool| {
        let mut p = Big::<MAXL>::ONE.div_u64(q);
        let mut sum = p;
        for k in 1u64.. {
            p = p.div_u64(q * q);
            let t = p.div_u64(2 * k + 1);
            if t.negligible(&sum) {
                break;
            }
            sum = if alternate && k % 2 == 1 { sum - t } else { sum + t };
        }
        sum
    };
    // Machin: π = 16 atan(1/5) − 4 atan(1/239); ln 2 = 2 atanh(1/3)
    Consts { pi: series(5, true).ldexp(4) - series(239, true).ldexp(2), ln2: series(3, false).ldexp(1) }
});

impl<const L: usize> Big<L> {
    pub const ZERO: Self = Big { m: [0; L], e: 0, neg: false, nan: false };
    const NAN: Self = Big { m: [0; L], e: 0, neg: false, nan: true };
    pub const ONE: Self = {
        let mut m = [0; L];
        m[L - 1] = 1 << 63;
        Big { m, e: 1, neg: false, nan: false }
    };

    fn is_zero(&self) -> bool {
        !self.nan && self.m[L - 1] == 0
    }

    /// t is below the last bit of sum, so adding it changes nothing
    fn negligible(&self, sum: &Self) -> bool {
        self.is_zero() || (!sum.is_zero() && self.e < sum.e - 64 * L as i64)
    }

    fn from_u64(v: u64) -> Self {
        if v == 0 {
            return Self::ZERO;
        }
        let lz = v.leading_zeros();
        let mut m = [0; L];
        m[L - 1] = v << lz;
        Big { m, e: 64 - lz as i64, neg: false, nan: false }
    }

    fn from_float(v: f64) -> Self {
        if !v.is_finite() {
            return Self::NAN; // no infinities: whatever would overflow is not drawn
        }
        if v == 0.0 {
            return Self::ZERO;
        }
        let bits = v.to_bits();
        let (ex, frac) = (((bits >> 52) & 0x7ff) as i64, bits & ((1 << 52) - 1));
        let (raw, ex) = if ex == 0 { (frac, -1074) } else { (frac | 1 << 52, ex - 1075) }; // v = raw · 2^ex
        let mut b = Self::from_u64(raw).ldexp(ex);
        b.neg = v < 0.0;
        b
    }

    fn to_float(&self) -> f64 {
        if self.nan {
            return f64::NAN;
        }
        if self.is_zero() {
            return 0.0;
        }
        // normal range: the f64's bits straight from the top limb (value = 1.m · 2^(e-1)), truncated
        let biased = self.e + 1022;
        if (1..2047).contains(&biased) {
            return f64::from_bits((self.neg as u64) << 63 | (biased as u64) << 52 | (self.m[L - 1] << 1) >> 12);
        }
        let (f, e) = self.split();
        match e {
            e if e > 1100 => f * f64::INFINITY,
            e if e < -1200 => f * 0.0,
            e => f * 2f64.powi((e / 2) as i32) * 2f64.powi((e - e / 2) as i32), // two halves: neither overflows alone
        }
    }

    /// (mantissa as an f64 with the sign, in ±[0.5, 1], exponent)
    fn split(&self) -> (f64, i64) {
        let f = self.m[L - 1] as f64 / 18446744073709551616.0;
        (if self.neg { -f } else { f }, self.e)
    }

    /// times 2^k
    fn ldexp(mut self, k: i64) -> Self {
        if !self.is_zero() && !self.nan {
            self.e += k;
        }
        self
    }

    pub fn resize<const M: usize>(self) -> Big<M> {
        let mut m = [0; M];
        for k in 0..L.min(M) {
            m[M - 1 - k] = self.m[L - 1 - k];
        }
        Big { m, e: self.e, neg: self.neg, nan: self.nan }
    }

    fn pi() -> Self {
        CONSTS.pi.resize()
    }

    fn ln2() -> Self {
        CONSTS.ln2.resize()
    }

    fn cmp_mag(&self, o: &Self) -> Ordering {
        self.e.cmp(&o.e).then_with(|| (0..L).rev().map(|i| self.m[i].cmp(&o.m[i])).find(|c| c.is_ne()).unwrap_or(Ordering::Equal))
    }

    /// long division by a small integer, two limbs past the end so normalising keeps every bit
    fn div_u64(self, d: u64) -> Self {
        if self.nan || d == 0 {
            return Self::NAN;
        }
        if self.is_zero() {
            return self;
        }
        let mut q = [0u64; MAXL + 2];
        let (q, mut r) = (&mut q[..L + 2], 0u128);
        for i in (0..L + 2).rev() {
            let cur = (r << 64) | if i >= 2 { self.m[i - 2] as u128 } else { 0 };
            q[i] = (cur / d as u128) as u64;
            r = cur % d as u128;
        }
        let lz = leading_zeros(q);
        shl(q, lz);
        let mut m = [0; L];
        m.copy_from_slice(&q[2..]);
        Big { m, e: self.e - lz as i64, neg: self.neg, nan: false }
    }

    fn recip(self) -> Self {
        if self.nan || self.is_zero() {
            return Self::NAN;
        }
        let (f, e) = self.split();
        let (two, mut r) = (Self::from_u64(2), Self::from_float(1.0 / f).ldexp(-e));
        for _ in 0..newton_steps::<L>() {
            r = r * (two - self * r);
        }
        r
    }

    pub fn sqrt(self) -> Self {
        if self.nan || self.neg {
            return if self.is_zero() { self } else { Self::NAN };
        }
        if self.is_zero() {
            return self;
        }
        let (f, e) = self.split();
        let (f, e) = if e % 2 != 0 { (f * 2.0, e - 1) } else { (f, e) };
        let mut q = Self::from_float(f.sqrt()).ldexp(e / 2);
        for _ in 0..newton_steps::<L>() {
            q = (q + self / q).ldexp(-1);
        }
        q
    }

    fn cbrt(self) -> Self {
        if self.nan || self.is_zero() {
            return self;
        }
        let (f, e) = self.split();
        let r = e.rem_euclid(3);
        let mut y = Self::from_float((f * 2f64.powi(r as i32)).cbrt()).ldexp((e - r) / 3);
        for _ in 0..newton_steps::<L>() {
            y = y - (y * y * y - self) / (y * y * Self::from_u64(3));
        }
        y
    }

    pub fn exp(self) -> Self {
        if self.nan {
            return self;
        }
        let xf = self.to_float();
        if xf > 1e15 {
            return Self::NAN;
        }
        if xf < -1e15 {
            return Self::ZERO;
        }
        // e^x = 2^k · (e^(r/2^s))^(2^s) with r = x − k ln 2; the series converges fast for tiny r/2^s
        let k = (xf / LN_2).round();
        let s = (64.0 * L as f64).sqrt() as i64 / 2;
        let t = (self - Self::ln2() * Self::from_float(k)).ldexp(-s);
        let (mut term, mut m) = (t, t); // m = e^t − 1
        for n in 2.. {
            term = (term * t).div_u64(n);
            if term.negligible(&m) {
                break;
            }
            m = m + term;
        }
        for _ in 0..s {
            m = m.ldexp(1) + m * m; // (1 + m)² − 1, which keeps a small m exact
        }
        (m + Self::ONE).ldexp(k as i64)
    }

    pub fn ln(self) -> Self {
        if self.nan || self.neg || self.is_zero() {
            return Self::NAN;
        }
        let (f, e) = self.split();
        let mut y = Self::from_float(f.ln() + e as f64 * LN_2);
        for _ in 0..newton_steps::<L>() {
            y = y + self * (-y).exp() - Self::ONE; // Newton on e^y = x
        }
        y
    }

    fn sin_cos(self) -> (Self, Self) {
        let xf = self.to_float();
        if !(xf.abs() < 1e15) {
            let (s, c) = xf.sin_cos();
            return (Self::from_float(s), Self::from_float(c));
        }
        let k = (xf / FRAC_PI_2).round();
        let r = self - Self::pi().ldexp(-1) * Self::from_float(k); // |r| <= π/4
        let r2 = r * r;
        let (mut s, mut c, mut ts, mut tc) = (r, Self::ONE, r, Self::ONE);
        for i in 1u64.. {
            ts = -(ts * r2).div_u64(2 * i * (2 * i + 1));
            tc = -(tc * r2).div_u64((2 * i - 1) * 2 * i);
            if ts.negligible(&s) && tc.negligible(&c) {
                break;
            }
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

    fn atan2_big(self, x: Self) -> Self {
        if self.nan || x.nan {
            return Self::NAN;
        }
        // f64 start from the two values brought to a shared exponent (alone they could overflow f64)
        let sh = [self, x].iter().filter(|v| !v.is_zero()).map(|v| v.e).max().unwrap_or(0);
        let t = self.ldexp(-sh).to_float().atan2(x.ldexp(-sh).to_float());
        if (self.is_zero() && x.is_zero()) || !t.is_finite() {
            return Self::from_float(t);
        }
        let mut t = Self::from_float(t);
        for _ in 0..newton_steps::<L>() {
            let (s, c) = t.sin_cos();
            t = t - (x * s - self * c) / (x * c + self * s); // Newton on x sin t = y cos t
        }
        t
    }

    fn floor_big(self) -> Self {
        if self.nan || self.is_zero() || self.e >= 64 * L as i64 {
            return self;
        }
        if self.e <= 0 {
            return if self.neg { -Self::ONE } else { Self::ZERO };
        }
        let mut m = self.m;
        let frac = 64 * L - self.e as usize;
        shr(&mut m, frac);
        shl(&mut m, frac);
        let t = Big { m, ..self };
        if self.neg && m != self.m { t - Self::ONE } else { t }
    }

    fn powi_big(self, k: i64) -> Self {
        let (mut n, mut b, mut r) = (k.unsigned_abs(), self, Self::ONE);
        while n > 0 {
            if n & 1 == 1 {
                r = r * b;
            }
            n >>= 1;
            if n > 0 {
                b = b * b;
            }
        }
        if k < 0 { r.recip() } else { r }
    }

    /// decimal text ("-0.1", "2.5e-3") or a named constant, to L limbs
    pub fn parse_text(s: &str) -> Self {
        let (neg, s) = match s.strip_prefix('-') {
            Some(r) => (true, r),
            None => (false, s.strip_prefix('+').unwrap_or(s)),
        };
        let v = match s {
            "pi" => Self::pi(),
            "tau" => Self::pi().ldexp(1),
            "e" => Self::ONE.exp(),
            "phi" => (Self::ONE + Self::from_u64(5).sqrt()).ldexp(-1),
            _ => {
                let (mant, exp) = match s.find(['e', 'E']) {
                    Some(i) => (&s[..i], s[i + 1..].parse::<i64>().unwrap_or(0)),
                    None => (s, 0),
                };
                let (mut v, mut scale, mut frac, mut chunk, mut nd) = (Self::ZERO, 0i64, false, 0u64, 0u32);
                for ch in mant.chars() {
                    if ch == '.' {
                        frac = true;
                        continue;
                    }
                    let Some(d) = ch.to_digit(10) else { return Self::NAN };
                    (chunk, nd) = (chunk * 10 + d as u64, nd + 1);
                    scale -= frac as i64;
                    if nd == 19 {
                        v = v * Self::from_u64(10u64.pow(19)) + Self::from_u64(chunk);
                        (chunk, nd) = (0, 0);
                    }
                }
                if nd > 0 {
                    v = v * Self::from_u64(10u64.pow(nd)) + Self::from_u64(chunk);
                }
                let k = exp.saturating_add(scale).clamp(-1_000_000, 1_000_000);
                let p = Self::from_u64(10).powi_big(k.abs());
                if k >= 0 { v * p } else { v / p }
            }
        };
        if neg { -v } else { v }
    }
}

impl<const L: usize> PartialEq for Big<L> {
    fn eq(&self, o: &Self) -> bool {
        self.partial_cmp(o) == Some(Ordering::Equal)
    }
}

impl<const L: usize> PartialOrd for Big<L> {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        if self.nan || o.nan {
            return None;
        }
        let sign = |v: &Self| if v.is_zero() { 0 } else if v.neg { -1 } else { 1 };
        let (a, b) = (sign(self), sign(o));
        if a != b || a == 0 {
            return Some(a.cmp(&b));
        }
        let c = self.cmp_mag(o);
        Some(if a < 0 { c.reverse() } else { c })
    }
}

impl<const L: usize> Neg for Big<L> {
    type Output = Self;
    fn neg(mut self) -> Self {
        if !self.is_zero() {
            self.neg = !self.neg;
        }
        self
    }
}

impl<const L: usize> Add for Big<L> {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        if self.nan || b.nan {
            return Self::NAN;
        }
        if b.is_zero() {
            return self;
        }
        if self.is_zero() {
            return b;
        }
        let (x, y) = if self.cmp_mag(&b).is_lt() { (b, self) } else { (self, b) };
        let d = (x.e - y.e) as u64;
        if d >= 64 * L as u64 {
            return x;
        }
        let (mut m, mut ym) = (x.m, y.m);
        shr(&mut ym, d as usize); // y lined up with x; its bits below x's last one are dropped
        if x.neg == y.neg {
            let mut carry = false;
            for i in 0..L {
                let (s, c1) = m[i].overflowing_add(ym[i]);
                let (s, c2) = s.overflowing_add(carry as u64);
                (m[i], carry) = (s, c1 | c2);
            }
            if !carry {
                return Big { m, ..x };
            }
            shr(&mut m, 1);
            m[L - 1] |= 1 << 63;
            Big { m, e: x.e + 1, ..x }
        } else {
            let mut borrow = false;
            for i in 0..L {
                let (s, b1) = m[i].overflowing_sub(ym[i]);
                let (s, b2) = s.overflowing_sub(borrow as u64);
                (m[i], borrow) = (s, b1 | b2);
            }
            let lz = leading_zeros(&m);
            if lz == 64 * L {
                return Self::ZERO;
            }
            shl(&mut m, lz);
            Big { m, e: x.e - lz as i64, ..x }
        }
    }
}

impl<const L: usize> Sub for Big<L> {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        self + -b
    }
}

impl<const L: usize> Mul for Big<L> {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        if self.nan || b.nan {
            return Self::NAN;
        }
        if self.is_zero() || b.is_zero() {
            return Self::ZERO;
        }
        // schoolbook product column by column (192-bit running sum), keeping the top L limbs and the one below
        let (mut top, mut below, mut acc, mut acc_hi) = ([0u64; L], 0u64, 0u128, 0u64);
        for c in 0..2 * L - 1 {
            for i in (c + 1).saturating_sub(L)..=c.min(L - 1) {
                let (s, o) = acc.overflowing_add(self.m[i] as u128 * b.m[c - i] as u128);
                (acc, acc_hi) = (s, acc_hi + o as u64);
            }
            if c >= L {
                top[c - L] = acc as u64;
            } else if c + 1 == L {
                below = acc as u64;
            }
            acc = (acc >> 64) | ((acc_hi as u128) << 64);
            acc_hi = 0;
        }
        top[L - 1] = acc as u64;
        let mut e = self.e + b.e;
        if top[L - 1] >> 63 == 0 {
            shl(&mut top, 1); // mantissas in [0.5, 1) multiply to [0.25, 1): at most one bit to fix
            top[0] |= below >> 63;
            e -= 1;
        }
        Big { m: top, e, neg: self.neg != b.neg, nan: false }
    }
}

impl<const L: usize> Div for Big<L> {
    type Output = Self;
    fn div(self, b: Self) -> Self {
        let r = b.recip();
        let q = self * r;
        q + r * (self - b * q) // one correction step for the last bits
    }
}

impl<const L: usize> Num for Big<L> {
    fn from_dd(v: DD) -> Self {
        Self::from_float(v.hi) + Self::from_float(v.lo)
    }
    fn from_f64(v: f64) -> Self {
        Self::from_float(v)
    }
    fn f64(self) -> f64 {
        self.to_float()
    }
    fn lit(k: &Lit) -> Self {
        k.big().map_or_else(|| Self::from_dd(k.dd), |b| b.resize())
    }
    fn parse(s: &str) -> Self {
        Self::parse_text(s)
    }
    fn nan() -> Self {
        Self::NAN
    }
    fn is_nan(self) -> bool {
        self.nan
    }
    fn f1(self, f: F1) -> Self {
        use F1::*;
        let one = Self::ONE;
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
            Asin => self.atan2_big(((one - self) * (one + self)).sqrt()),
            Acos => ((one - self) * (one + self)).sqrt().atan2_big(self),
            Atan => self.atan2_big(one),
            Sinh => {
                let e = self.exp();
                (e - one / e).ldexp(-1)
            }
            Cosh => {
                let e = self.exp();
                (e + one / e).ldexp(-1)
            }
            Tanh if self.to_float().abs() > 23.0 * L as f64 => Self::from_float(self.to_float().signum()),
            Tanh => {
                let e = self.ldexp(1).exp();
                (e - one) / (e + one)
            }
            Asinh => {
                let a = self.f1(Abs);
                let r = (a + (a * a + one).sqrt()).ln();
                if self.neg { -r } else { r }
            }
            Acosh => (self + (self * self - one).sqrt()).ln(),
            Atanh => ((one + self) / (one - self)).ln().ldexp(-1),
            Sqrt => self.sqrt(),
            Cbrt => self.cbrt(),
            Exp => self.exp(),
            Ln => self.ln(),
            Log10 => self.ln() / Self::from_u64(10).ln(),
            Log2 => self.ln() / Self::ln2(),
            Abs => if self.neg { -self } else { self },
            Floor => self.floor_big(),
            Ceil => -(-self).floor_big(),
            Round => (self + one.ldexp(-1)).floor_big(),
            Sign => if self.nan || self.is_zero() { self } else if self.neg { -one } else { one },
        }
    }
    fn pow(self, e: Self) -> Self {
        let ef = e.to_float();
        if e.floor_big() == e && ef.abs() < 1e9 {
            return self.powi_big(ef as i64);
        }
        if self > Self::ZERO {
            (e * self.ln()).exp()
        } else if self.is_zero() && ef > 0.0 {
            Self::ZERO
        } else {
            Self::NAN
        }
    }
    fn powi(self, k: i32) -> Self {
        self.powi_big(k as i64)
    }
    fn atan2(self, x: Self) -> Self {
        self.atan2_big(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::num::parse_dd;

    type B8 = Big<8>; // 512 bits, ~154 digits

    /// |a − b| <= 2^-bits · max(1, |b|)
    fn close<const L: usize>(a: Big<L>, b: Big<L>, bits: i64) {
        let d = a - b;
        let scale = if b.is_zero() { 1 } else { b.e.max(1) };
        assert!(d.is_zero() || d.e <= scale - bits, "{} vs {} (off by 2^{})", a.to_float(), b.to_float(), d.e);
    }

    const PI_TEXT: &str = "3.14159265358979323846264338327950288419716939937510582097494459230781640628620899862803482534211706798214808651328230664709384460955058223172535940812848111745";

    #[test]
    fn constants_and_parsing_match_known_digits() {
        close(B8::pi(), B8::parse_text(PI_TEXT), 500);
        close(B8::parse_text("0.1") * B8::from_u64(10), B8::ONE, 505);
        close(B8::ln2().exp(), B8::from_u64(2), 500);
        assert_eq!(B8::parse_text("-2.5e3").to_float(), -2500.0);
        assert_eq!(B8::parse_text("pi").to_float(), std::f64::consts::PI);
        assert!(B8::parse_text("1x").is_nan());
    }

    #[test]
    fn arithmetic_and_functions_hold_to_about_500_bits() {
        let (two, three) = (B8::from_u64(2), B8::from_u64(3));
        close(two.sqrt() * two.sqrt(), two, 505);
        close(B8::ONE / three * three, B8::ONE, 505);
        close(three.ln().exp(), three, 500);
        close(B8::pi().f1(F1::Sin), B8::ZERO, 500);
        close(B8::ONE.f1(F1::Atan).ldexp(2), B8::pi(), 500);
        close(B8::ONE.ldexp(-1).f1(F1::Asin) * B8::from_u64(6), B8::pi(), 500);
        close(three.pow(B8::ONE.ldexp(-1)), three.sqrt(), 500);
        close((-B8::from_u64(8)).f1(F1::Cbrt), -two, 500);
        let x = B8::parse_text("0.7");
        let (s, c) = (x.f1(F1::Sin), x.f1(F1::Cos));
        close(s * s + c * c, B8::ONE, 500);
        assert_eq!(B8::parse_text("-2.5").f1(F1::Floor).to_float(), -3.0);
        assert_eq!(B8::parse_text("2.5").f1(F1::Round).to_float(), 3.0);
        assert!(B8::from_u64(2) > B8::ONE && -B8::ONE < B8::ZERO && B8::NAN.partial_cmp(&B8::ONE).is_none());
        // the difference of two nearby numbers keeps every digit (where f64 and DD would print 0)
        let (a, b) = (B8::parse_text("1.0000000000000000000000000000000000000000001"), B8::ONE);
        assert_eq!(((a - b) * B8::parse_text("1e43")).to_float(), 1.0);
    }

    #[test]
    fn two_limbs_agree_with_double_double() {
        for s in ["0.1", "-1.7", "3.25", "1e-20", "12345.678"] {
            let (b, d) = (Big::<2>::parse_text(s), parse_dd(s));
            for f in [F1::Sin, F1::Exp, F1::Atan, F1::Sqrt, F1::Cbrt, F1::Tanh] {
                let (x, y) = (b.f1(f), d.f1(f));
                if !y.hi.is_finite() {
                    continue;
                }
                let err = (x - Big::from_dd(y)).to_float().abs();
                assert!(err <= 1e-27 * y.hi.abs().max(1.0), "{f:?}({s}): {} vs {:?}, off {err:e}", x.to_float(), y);
            }
        }
    }
}
