//! Stack machine that evaluates one compiled expression over a whole batch of points at once (a pixel row,
//! all curve samples), so each instruction is a tight loop instead of a dispatch per point.
use crate::num::{Lit, Num, F1};

#[derive(Clone, Debug)]
pub enum Op {
    K(Lit),
    X,
    Y,
    T,
    Arg(u8),
    Var(u8), // the counting letter of the j-th Σ / Π / ∫ around this point of the formula
    Def(u32),
    Call(u32, u8),
    F1(F1),
    Atan2,
    Hypot,
    Mod,
    Min(u8),
    Max(u8),
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    PowI(i32),
    Neg,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    // complex numbers take two stack slots, real part below the imaginary part
    CAdd,
    CSub,
    CMul,
    CDiv,
    CPowI(i32),
    C1(CF),
    /// pops the two bounds and runs `body` for each k (or each node of the integral) with Var(j) set
    Loop(Lp, Prog),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Lp {
    Sum,
    Prod,
    Integral,
}

/// complex functions of one complex value (Re, Im, Abs, Arg give a real result with im = 0)
#[derive(Clone, Copy, Debug)]
pub enum CF {
    Neg,
    Conj,
    Re,
    Im,
    Abs,
    Arg,
    Exp,
    Ln,
    Sqrt,
    Sin,
    Cos,
}

pub type Prog = Vec<Op>;

pub struct Func {
    pub prog: Prog,
}

/// user functions and the current values of sliders / constants
pub struct World<'a, N> {
    pub funcs: &'a [Option<Func>],
    pub defs: &'a [N],
}

#[derive(Clone, Copy)]
pub enum Lane<'a, N> {
    One(N),
    Many(&'a [N]),
}

pub struct Env<'a, N> {
    pub x: Lane<'a, N>,
    pub y: Lane<'a, N>,
    pub t: Lane<'a, N>,
}

impl<'a, N: Num> Env<'a, N> {
    pub fn new(x: Lane<'a, N>, y: Lane<'a, N>, t: Lane<'a, N>) -> Self {
        Env { x, y, t }
    }
    pub fn none() -> Self {
        Env { x: Lane::One(N::nan()), y: Lane::One(N::nan()), t: Lane::One(N::nan()) }
    }
}

pub fn run<N: Num>(prog: &[Op], w: &World<N>, env: &Env<N>, len: usize) -> Vec<N> {
    exec(prog, w, env, &[], len, 0, &[]).pop().unwrap_or_else(|| vec![N::nan(); len])
}

/// one fractal step: Arg(0), Arg(1) hold (u, v) and the program leaves the next (u, v) on the stack
pub fn run_pair<N: Num>(prog: &[Op], w: &World<N>, env: &Env<N>, args: &[Vec<N>], len: usize) -> (Vec<N>, Vec<N>) {
    let mut st = exec(prog, w, env, args, len, 0, &[]);
    match (st.pop(), st.pop()) {
        (Some(v), Some(u)) => (u, v),
        _ => (vec![N::nan(); len], vec![N::nan(); len]),
    }
}

fn lane<N: Num>(l: Lane<N>, len: usize) -> Vec<N> {
    match l {
        Lane::One(v) => vec![v; len],
        Lane::Many(s) => s[..len].to_vec(),
    }
}

/// `vars`: the counting letters of the loops this program runs inside (a function call starts afresh)
fn exec<N: Num>(prog: &[Op], w: &World<N>, env: &Env<N>, args: &[Vec<N>], len: usize, depth: u32, vars: &[Vec<N>]) -> Vec<Vec<N>> {
    let mut st: Vec<Vec<N>> = Vec::with_capacity(8);
    let bool = |c: bool| N::from_f64(if c { 1.0 } else { 0.0 });
    for op in prog {
        match op {
            Op::K(v) => st.push(vec![N::lit(v); len]),
            Op::X => st.push(lane(env.x, len)),
            Op::Y => st.push(lane(env.y, len)),
            Op::T => st.push(lane(env.t, len)),
            Op::Arg(i) => st.push(args[*i as usize].clone()),
            Op::Var(j) => st.push(vars[*j as usize].clone()),
            Op::Def(i) => st.push(vec![w.defs[*i as usize]; len]),
            Op::Call(f, n) => {
                let a = st.split_off(st.len() - *n as usize);
                st.push(match w.funcs.get(*f as usize) {
                    // depth limit: a function that calls itself would never finish
                    Some(Some(func)) if depth < 10 => exec(&func.prog, w, env, &a, len, depth + 1, &[]).pop().unwrap_or_else(|| vec![N::nan(); len]),
                    _ => vec![N::nan(); len],
                });
            }
            Op::F1(f) => map1(&mut st, |a| a.f1(*f)),
            Op::Neg => map1(&mut st, |a| -a),
            Op::PowI(k) => map1(&mut st, |a| a.powi(*k)),
            Op::Add => map2(&mut st, |a, b| a + b),
            Op::Sub => map2(&mut st, |a, b| a - b),
            Op::Mul => map2(&mut st, |a, b| a * b),
            Op::Div => map2(&mut st, |a, b| a / b),
            Op::Pow => map2(&mut st, |a, b| a.pow(b)),
            Op::Atan2 => map2(&mut st, |a, b| a.atan2(b)),
            Op::Hypot => map2(&mut st, |a, b| (a * a + b * b).f1(F1::Sqrt)),
            Op::Mod => map2(&mut st, |a, b| a - b * (a / b).f1(F1::Floor)),
            Op::Min(n) | Op::Max(n) => {
                let max = matches!(op, Op::Max(_));
                for _ in 1..*n {
                    map2(&mut st, |a, b| {
                        if a.is_nan() || b.is_nan() { N::nan() } else if (b > a) == max { b } else { a }
                    });
                }
            }
            Op::Lt => map2(&mut st, |a, b| bool(a < b)),
            Op::Le => map2(&mut st, |a, b| bool(a <= b)),
            Op::Gt => map2(&mut st, |a, b| bool(a > b)),
            Op::Ge => map2(&mut st, |a, b| bool(a >= b)),
            Op::And => map2(&mut st, |a, b| bool(a.f64() > 0.5 && b.f64() > 0.5)),
            Op::CAdd => mapc2(&mut st, |a, b| (a.0 + b.0, a.1 + b.1)),
            Op::CSub => mapc2(&mut st, |a, b| (a.0 - b.0, a.1 - b.1)),
            Op::CMul => mapc2(&mut st, cmul),
            Op::CDiv => mapc2(&mut st, cdiv),
            Op::CPowI(k) => mapc1(&mut st, |z| cpowi(z, *k)),
            Op::C1(f) => mapc1(&mut st, |z| cf(*f, z)),
            Op::Loop(kind, body) => {
                let (hi, lo) = (st.pop().unwrap(), st.pop().unwrap());
                let mut vars = vars.to_vec();
                vars.push(vec![]);
                let term = |v: Vec<N>, vars: &mut Vec<Vec<N>>| {
                    *vars.last_mut().unwrap() = v;
                    exec(body, w, env, args, len, depth, vars).pop().unwrap_or_else(|| vec![N::nan(); len])
                };
                st.push(match kind {
                    Lp::Integral => integral(&lo, &hi, |t| term(t, &mut vars)),
                    _ => series(*kind == Lp::Prod, &lo, &hi, len, |k| term(k, &mut vars)),
                });
            }
        }
    }
    st
}

/// the most terms one point's Σ or Π adds up; a longer range is undefined there
const MAX_TERMS: f64 = 10_000.0;

/// Σ (or Π) over the whole numbers k with lo ≤ k ≤ hi, each point with its own bounds
fn series<N: Num>(prod: bool, lo: &[N], hi: &[N], len: usize, mut term: impl FnMut(Vec<N>) -> Vec<N>) -> Vec<N> {
    // a hair of slack, so a bound computed as 2.9999999 still counts 3
    let range: Vec<Option<(f64, f64)>> = (lo.iter().zip(hi))
        .map(|(a, b)| {
            let (a, b) = ((a.f64() - 1e-9).ceil(), (b.f64() + 1e-9).floor());
            (a.is_finite() && b.is_finite() && b - a < MAX_TERMS).then_some((a, b))
        })
        .collect();
    let empty = N::from_f64(if prod { 1.0 } else { 0.0 });
    let mut acc: Vec<N> = range.iter().map(|r| if r.is_some() { empty } else { N::nan() }).collect();
    let first = range.iter().flatten().map(|r| r.0).fold(f64::INFINITY, f64::min);
    let last = range.iter().flatten().map(|r| r.1).fold(f64::NEG_INFINITY, f64::max).min(first + MAX_TERMS);
    let mut k = first;
    while k <= last {
        let v = term(vec![N::from_f64(k); len]);
        for ((a, r), v) in acc.iter_mut().zip(&range).zip(v) {
            if matches!(r, Some((l, h)) if *l <= k && k <= *h) {
                *a = if prod { *a * v } else { *a + v };
            }
        }
        k += 1.0;
    }
    for (a, r) in acc.iter_mut().zip(&range) {
        if matches!(r, Some((_, h)) if *h > last) {
            *a = N::nan(); // its range went past what the points together could afford
        }
    }
    acc
}

/// 8-point Gauss–Legendre (nodes ±x, weight w) on each of 16 panels: smooth integrands come out to ~15 digits
const GAUSS8: [(f64, f64); 4] = [(0.1834346424956498, 0.3626837833783620), (0.5255324099163290, 0.3137066458778873), (0.7966664774136267, 0.2223810344533745), (0.9602898564975363, 0.1012285362903763)];
const PANELS: usize = 16;

fn integral<N: Num>(lo: &[N], hi: &[N], mut f: impl FnMut(Vec<N>) -> Vec<N>) -> Vec<N> {
    let h: Vec<N> = lo.iter().zip(hi).map(|(&a, &b)| (b - a) / N::from_f64(PANELS as f64)).collect();
    let mut acc = vec![N::from_f64(0.0); lo.len()];
    for p in 0..PANELS {
        for (x, w) in GAUSS8 {
            for s in [-x, x] {
                let u = N::from_f64(p as f64 + 0.5 + 0.5 * s); // where in the range, in panel widths
                let v = f(lo.iter().zip(&h).map(|(&a, &h)| a + h * u).collect());
                let w = N::from_f64(0.5 * w);
                for ((a, v), h) in acc.iter_mut().zip(v).zip(&h) {
                    *a = *a + v * w * *h;
                }
            }
        }
    }
    acc
}

fn cmul<N: Num>(a: (N, N), b: (N, N)) -> (N, N) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

fn cdiv<N: Num>(a: (N, N), b: (N, N)) -> (N, N) {
    let d = b.0 * b.0 + b.1 * b.1;
    ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
}

fn cpowi<N: Num>(z: (N, N), k: i32) -> (N, N) {
    let one = (N::from_f64(1.0), N::from_f64(0.0));
    let (mut acc, mut base, mut e) = (one, z, k.unsigned_abs());
    while e > 0 {
        if e & 1 == 1 {
            acc = cmul(acc, base);
        }
        e >>= 1;
        if e > 0 {
            base = cmul(base, base);
        }
    }
    if k < 0 { cdiv(one, acc) } else { acc }
}

fn cf<N: Num>(f: CF, (a, b): (N, N)) -> (N, N) {
    let (zero, half) = (N::from_f64(0.0), N::from_f64(0.5));
    let r = || (a * a + b * b).f1(F1::Sqrt);
    match f {
        CF::Neg => (-a, -b),
        CF::Conj => (a, -b),
        CF::Re => (a, zero),
        CF::Im => (b, zero),
        CF::Abs => (r(), zero),
        CF::Arg => (b.atan2(a), zero),
        CF::Exp => (a.f1(F1::Exp) * b.f1(F1::Cos), a.f1(F1::Exp) * b.f1(F1::Sin)),
        CF::Ln => (r().f1(F1::Ln), b.atan2(a)),
        CF::Sqrt => {
            // principal root, im takes the sign of b: sqrt(-4) = 2i
            let (re, im) = (((r() + a) * half).f1(F1::Sqrt), ((r() - a) * half).f1(F1::Sqrt));
            (re, if b < zero { -im } else { im })
        }
        CF::Sin => (a.f1(F1::Sin) * b.f1(F1::Cosh), a.f1(F1::Cos) * b.f1(F1::Sinh)),
        CF::Cos => (a.f1(F1::Cos) * b.f1(F1::Cosh), -(a.f1(F1::Sin) * b.f1(F1::Sinh))),
    }
}

fn mapc1<N: Num>(st: &mut [Vec<N>], f: impl Fn((N, N)) -> (N, N)) {
    let [.., re, im] = st else { return };
    for (r, i) in re.iter_mut().zip(im.iter_mut()) {
        (*r, *i) = f((*r, *i));
    }
}

fn mapc2<N: Num>(st: &mut Vec<Vec<N>>, f: impl Fn((N, N), (N, N)) -> (N, N)) {
    let (bi, br) = (st.pop().unwrap(), st.pop().unwrap());
    let [.., re, im] = &mut st[..] else { return };
    for ((r, i), (br, bi)) in re.iter_mut().zip(im.iter_mut()).zip(br.into_iter().zip(bi)) {
        (*r, *i) = f((*r, *i), (br, bi));
    }
}

fn map1<N: Num>(st: &mut [Vec<N>], f: impl Fn(N) -> N) {
    if let Some(top) = st.last_mut() {
        for v in top {
            *v = f(*v);
        }
    }
}

fn map2<N: Num>(st: &mut Vec<Vec<N>>, f: impl Fn(N, N) -> N) {
    let b = st.pop().unwrap();
    for (a, b) in st.last_mut().unwrap().iter_mut().zip(b) {
        *a = f(*a, b);
    }
}
