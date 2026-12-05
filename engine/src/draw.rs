//! Turns compiled rows into things the page can draw: polylines (y = f(x), polar, parametric, f′), line
//! segments (x-y equations), alpha images (very busy curves, shaded regions, fractals) and the key points of
//! y = f(x) curves (roots, turning points, crossings). Heavy grids run on all cores.
use crate::big::Big;
use crate::gpu;
use crate::lang::{compile_all, Compiled, Def, Kind};
use crate::num::{Num, DD, F1};
use crate::vm::{run, run_pair, Env, Lane, Prog, World};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Instant;

/// more segments than this get drawn per pixel: stroking 100k tiny segments is what made dense curves slow
const MAX_SEGMENTS: usize = 6000;

/// the view centre stays decimal text: deep zoom needs more digits than any one number type has
pub struct View {
    pub cx: String,
    pub cy: String,
    pub scale: f64,  // pixels per unit across
    pub yscale: f64, // and up; the same unless the page unlocked equal axes
    pub w: f64,
    pub h: f64,
    pub t: Option<(f64, f64)>, // the t / θ range typed on the page; None: each kind's own
}

pub enum Part {
    Poly(Vec<f32>),
    Deriv(Vec<f32>), // f′, drawn dotted
    Seg(Vec<f32>),
    Img { w: usize, h: usize, p: usize, a: Vec<u8>, fill: bool },
}

struct Ctx<'a, N> {
    w: World<'a, N>,
    v: &'a View,
    cx: N,
    cy: N,
    res: usize, // 1 = full quality, 2-8 = coarser preview while the view is moving
    stale: &'a (dyn Fn() -> bool + Sync), // a newer view was asked for: stop, nobody will look at this one
}

impl<'a, N: Num> Ctx<'a, N> {
    /// math to screen, subtracting in N so deep zoom keeps its digits
    fn sx(&self, x: N) -> f64 {
        self.v.w / 2.0 + (x - self.cx).f64() * self.v.scale
    }
    fn sy(&self, y: N) -> f64 {
        self.v.h / 2.0 - (y - self.cy).f64() * self.v.yscale
    }
    /// the same view in pixel blocks of `res`
    fn at(&self, res: usize) -> Ctx<'a, N> {
        Ctx { w: World { funcs: self.w.funcs, defs: self.w.defs }, v: self.v, cx: self.cx, cy: self.cy, res, stale: self.stale }
    }
    /// screen to math, adding the small offset to the centre in N
    fn ix(&self, px: f64) -> N {
        self.cx + N::from_f64((px - self.v.w / 2.0) / self.v.scale)
    }
    fn iy(&self, py: f64) -> N {
        self.cy - N::from_f64((py - self.v.h / 2.0) / self.v.yscale)
    }
    fn run(&self, p: &Prog, x: Lane<N>, y: Lane<N>, t: Lane<N>, len: usize) -> Vec<N> {
        run(p, &self.w, &Env::new(x, y, t), len)
    }
    fn scalar(&self, p: &Prog) -> N {
        run(p, &self.w, &Env::none(), 1)[0]
    }
}

/// run `f(row index, row)` over the rows of `out` on every core
fn par_rows<T: Send>(out: &mut [T], width: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let rows = Mutex::new(out.chunks_mut(width.max(1)).enumerate());
    let n = std::thread::available_parallelism().map_or(4, |n| n.get());
    std::thread::scope(|s| {
        for _ in 0..n {
            s.spawn(|| loop {
                let next = rows.lock().unwrap().next();
                let Some((j, row)) = next else { break };
                f(j, row);
            });
        }
    });
}

/// f at screen points (off + i·s, off + j·s), row-major
fn grid<N: Num>(c: &Ctx<N>, p: &Prog, nx: usize, ny: usize, s: f64, off: f64) -> Vec<f64> {
    let xs: Vec<N> = (0..nx).map(|i| c.ix(i as f64 * s + off)).collect();
    let mut out = vec![0.0; nx * ny];
    par_rows(&mut out, nx, |j, row| {
        let y = c.iy(j as f64 * s + off);
        for (o, v) in row.iter_mut().zip(c.run(p, Lane::Many(&xs), Lane::One(y), Lane::One(N::nan()), nx)) {
            *o = v.f64();
        }
    });
    out
}

/// polyline through samples 0..=n, lifting the pen at gaps and asymptotes (a big jump whose midpoint is
/// not in between); `at` maps sample positions to screen points
fn trace(n: usize, h: f64, at: impl Fn(&[f64]) -> Vec<[f64; 2]>) -> Part {
    let ks: Vec<f64> = (0..=n).map(|k| k as f64).collect();
    let (mut out, mut prev) = (Vec::with_capacity(2 * n + 16), None::<[f64; 2]>);
    for (k, p) in at(&ks).into_iter().enumerate() {
        if !(p[0].is_finite() && p[1].is_finite()) {
            if prev.take().is_some() {
                out.extend([f32::NAN; 2]);
            }
            continue;
        }
        if let Some(q) = prev {
            if (p[0] - q[0]).abs() > h || (p[1] - q[1]).abs() > h {
                let m = at(&[k as f64 - 0.5])[0];
                if !(0..2).all(|j| (p[j] - q[j]).abs() <= h || (m[j] >= p[j].min(q[j]) && m[j] <= p[j].max(q[j]))) {
                    out.extend([f32::NAN; 2]);
                }
            }
        }
        out.extend([p[0].clamp(-1e5, 1e5) as f32, p[1].clamp(-1e5, 1e5) as f32]);
        prev = Some(p);
    }
    Part::Poly(out)
}

fn fx<N: Num>(c: &Ctx<N>, p: &Prog) -> Part {
    let d = if c.res > 1 { 1.0 } else { 2.0 }; // samples per pixel
    trace((c.v.w * d) as usize, c.v.h, |ks| {
        let xs: Vec<N> = ks.iter().map(|k| c.ix(k / d)).collect();
        let ys = c.run(p, Lane::Many(&xs), Lane::One(N::nan()), Lane::One(N::nan()), xs.len());
        ks.iter().zip(ys).map(|(k, y)| [k / d, c.sy(y)]).collect()
    })
}

fn fy<N: Num>(c: &Ctx<N>, p: &Prog) -> Part {
    let d = if c.res > 1 { 1.0 } else { 2.0 };
    trace((c.v.h * d) as usize, c.v.h, |ks| {
        let ys: Vec<N> = ks.iter().map(|k| c.iy(k / d)).collect();
        let xs = c.run(p, Lane::One(N::nan()), Lane::Many(&ys), Lane::One(N::nan()), ys.len());
        ks.iter().zip(xs).map(|(k, x)| [c.sx(x), k / d]).collect()
    })
}

/// polar r(θ) for θ in [0, 12π], parametric (x(t), y(t)) for t in [-10, 10]
fn curve<N: Num>(c: &Ctx<N>, n: usize, t0: f64, t1: f64, xy: impl Fn(&[N]) -> (Vec<N>, Vec<N>)) -> Part {
    let n = if c.res > 1 { n / 2 } else { n };
    trace(n, c.v.h, |ks| {
        let ts: Vec<N> = ks.iter().map(|k| N::from_f64(t0 + (t1 - t0) * k / n as f64)).collect();
        let (xs, ys) = xy(&ts);
        xs.into_iter().zip(ys).map(|(x, y)| [c.sx(x), c.sy(y)]).collect()
    })
}

/// f(x, y) = 0 by marching squares on a 3 px grid; busy curves switch to per-pixel drawing
fn contour<N: Num>(c: &Ctx<N>, p: &Prog, faint: bool) -> Part {
    let s = 3.0 * c.res as f64;
    let (nx, ny) = ((c.v.w / s).ceil() as usize + 1, (c.v.h / s).ceil() as usize + 1);
    let v = grid(c, p, nx, ny, s, 0.0);
    // crossing points on grid edges: horizontal edge (i,j)-(i+1,j) has id j·nx+i, vertical (i,j)-(i,j+1) nx·ny+j·nx+i
    let mut cand = vec![]; // (edge id, px, py, larger |f| of its ends)
    let cross = |a: f64, b: f64| a.is_finite() && b.is_finite() && (a > 0.0) != (b > 0.0);
    for j in 0..ny {
        for i in 0..nx {
            let (k, a) = (j * nx + i, v[j * nx + i]);
            if i + 1 < nx && cross(a, v[k + 1]) {
                cand.push((k, (i as f64 + a / (a - v[k + 1])) * s, j as f64 * s, a.abs().max(v[k + 1].abs())));
            }
            if j + 1 < ny && cross(a, v[k + nx]) {
                cand.push((nx * ny + k, i as f64 * s, (j as f64 + a / (a - v[k + nx])) * s, a.abs().max(v[k + nx].abs())));
            }
        }
    }
    if cand.len() > 4 * MAX_SEGMENTS {
        return pixel_curve(c, p, faint);
    }
    // a sign flip across a pole (like 1/x) is not a root: there |f| is not small between the two ends
    let mut fv = vec![0.0; cand.len()];
    par_rows(&mut fv, 1024, |j, row| {
        let pts = &cand[j * 1024..j * 1024 + row.len()];
        let xs: Vec<N> = pts.iter().map(|q| c.ix(q.1)).collect();
        let ys: Vec<N> = pts.iter().map(|q| c.iy(q.2)).collect();
        for (o, f) in row.iter_mut().zip(c.run(p, Lane::Many(&xs), Lane::Many(&ys), Lane::One(N::nan()), xs.len())) {
            *o = f.f64();
        }
    });
    let mut hit = vec![[f32::NAN; 2]; 2 * nx * ny];
    for (q, f) in cand.iter().zip(fv) {
        if f.abs() <= q.3 {
            hit[q.0] = [q.1 as f32, q.2 as f32];
        }
    }
    let mut seg = vec![];
    for j in 0..ny - 1 {
        for i in 0..nx - 1 {
            let k = j * nx + i;
            let edges = [hit[k], hit[nx * ny + k + 1], hit[k + nx], hit[nx * ny + k]]; // top, right, bottom, left
            let pts: Vec<[f32; 2]> = edges.into_iter().filter(|e| !e[0].is_nan()).collect();
            for pair in pts.chunks_exact(2) {
                seg.extend([pair[0][0], pair[0][1], pair[1][0], pair[1][1]]);
            }
        }
        if seg.len() > 4 * MAX_SEGMENTS {
            return pixel_curve(c, p, faint);
        }
    }
    Part::Seg(seg)
}

/// anti-aliased curve from per-pixel values: coverage from the distance |f| / |grad f|, drawn only next to
/// sign changes that are real roots; costs the same however busy the curve is
fn pixel_curve<N: Num>(c: &Ctx<N>, p: &Prog, faint: bool) -> Part {
    let px = c.res as f64;
    let (nx, ny) = ((c.v.w / px).ceil() as usize, (c.v.h / px).ceil() as usize);
    let n = nx * ny;
    let v = grid(c, p, nx, ny, px, px / 2.0);
    let mut near = vec![0u8; n];
    for j in 0..ny {
        for i in 0..nx {
            let k = j * nx + i;
            // a sign change between k and l = k + step is a root when f keeps sloping the same way on one
            // side; across a pole (like 1/x) the jump goes against the slope on both sides
            let mut root = |l: usize, step: usize, has_before: bool, has_after: bool| {
                let d = v[l] - v[k];
                let before = if has_before { v[k] - v[k - step] } else { f64::NAN };
                let after = if has_after { v[l + step] - v[l] } else { f64::NAN };
                if d * before > 0.0 || d * after > 0.0 {
                    near[k] = 1;
                    near[l] = 1;
                }
            };
            let pos = v[k] > 0.0; // NaN fails the slope test
            if i + 1 < nx && pos != (v[k + 1] > 0.0) {
                root(k + 1, 1, i > 0, i + 2 < nx);
            }
            if j + 1 < ny && pos != (v[k + nx] > 0.0) {
                root(k + nx, nx, j > 0, j + 2 < ny);
            }
        }
    }
    let mut wide = vec![0u8; n]; // grow the marks to 3x3
    for k in 1..n.saturating_sub(1) {
        wide[k] = near[k - 1] | near[k] | near[k + 1];
    }
    for k in nx..n.saturating_sub(nx) {
        near[k] = wide[k - nx] | wide[k] | wide[k + nx];
    }
    let (half, peak) = (if faint { 0.8 } else { 1.25 } / px, if faint { 0.55 } else { 1.0 });
    let mut a = vec![0u8; n];
    for j in 1..ny.saturating_sub(1) {
        for i in 1..nx - 1 {
            let k = j * nx + i;
            if near[k] == 0 {
                continue;
            }
            let (gx, gy) = (v[k + 1] - v[k - 1], v[k + nx] - v[k - nx]);
            let cover = (half + 0.5 - 2.0 * v[k].abs() / (gx * gx + gy * gy).sqrt()).clamp(0.0, 1.0);
            a[k] = (cover * peak * 255.0).round() as u8; // NaN becomes 0
        }
    }
    Part::Img { w: nx, h: ny, p: c.res, a, fill: false }
}

/// regions are shaded per 3 px cell (the boundary line on top hides the soft edge)
fn shade<N: Num>(c: &Ctx<N>, cond: &Prog) -> Part {
    let px = 3.0 * c.res as f64;
    let (nx, ny) = ((c.v.w / px).ceil() as usize, (c.v.h / px).ceil() as usize);
    let a = grid(c, cond, nx, ny, px, px / 2.0).into_iter().map(|v| if v > 0.5 { 51 } else { 0 }).collect();
    Part::Img { w: nx, h: ny, p: 3 * c.res, a, fill: true }
}

// ---------- key points of y = f(x) curves ----------

/// at most this many marked points per curve, and crossings in all
const MAX_POINTS: usize = 60;

/// f at one point per pixel across the screen; also what crossings between curves are found from
struct Samples<N> {
    xs: Vec<N>,
    ys: Vec<N>,
    off: Vec<f64>, // y - centre as f64: differences survive deep zoom, where y itself has too few digits
}

fn samples<N: Num>(c: &Ctx<N>, p: &Prog) -> Samples<N> {
    let xs: Vec<N> = (0..=c.v.w.ceil() as usize).map(|k| c.ix(k as f64)).collect();
    let ys = eval(c, p, &xs);
    let off = ys.iter().map(|&y| (y - c.cy).f64()).map(|v| if v.is_finite() { v } else { f64::NAN }).collect();
    Samples { xs, ys, off }
}

fn eval<N: Num>(c: &Ctx<N>, p: &Prog, xs: &[N]) -> Vec<N> {
    let nan = Lane::One(N::nan());
    c.run(p, Lane::Many(xs), nan, nan, xs.len())
}

/// segments that leap across an asymptote (tan, 1/x): they go against both neighbours and are bigger than
/// either. A smooth curve never does that.
fn jumps(y: &[f64]) -> Vec<bool> {
    let d: Vec<f64> = y.windows(2).map(|w| w[1] - w[0]).collect();
    (0..d.len())
        .map(|k| {
            let (before, after) = (d[k.saturating_sub(1)], d[(k + 1).min(d.len() - 1)]);
            d[k] * before < 0.0 && d[k] * after < 0.0 && d[k].abs() > before.abs() && d[k].abs() > after.abs()
        })
        .collect()
}

/// narrow each [lo, hi] (where `side` differs at the two ends) to far below a pixel, all brackets at once
fn bisect<N: Num>(c: &Ctx<N>, lo: &mut [N], hi: &mut [N], side: impl Fn(&[N]) -> Vec<bool>) {
    let half = N::from_f64(0.5);
    let start = side(lo);
    for _ in 0..200 {
        if lo.iter().zip(hi.iter()).all(|(&a, &b)| ((b - a).f64() * c.v.scale).abs() < 1e-12) {
            break;
        }
        let mid: Vec<N> = lo.iter().zip(hi.iter()).map(|(&a, &b)| a + (b - a) * half).collect();
        let s = side(&mid);
        let mut moved = false;
        for i in 0..mid.len() {
            let slot = if s[i] == start[i] { &mut lo[i] } else { &mut hi[i] };
            moved |= *slot != mid[i];
            *slot = mid[i];
        }
        if !moved {
            break; // out of digits
        }
    }
}

/// golden-section search for each turn inside [lo, hi]: far more exact than a parabola through the samples
fn golden<N: Num>(c: &Ctx<N>, p: &Prog, lo: &mut [N], hi: &mut [N], is_max: &[bool]) -> Vec<N> {
    let g = N::from_f64(0.618_033_988_749_895);
    for _ in 0..120 {
        if lo.iter().zip(hi.iter()).all(|(&a, &b)| ((b - a).f64() * c.v.scale).abs() < 1e-7) {
            break;
        }
        let a: Vec<N> = lo.iter().zip(hi.iter()).map(|(&l, &h)| h - (h - l) * g).collect();
        let b: Vec<N> = lo.iter().zip(hi.iter()).map(|(&l, &h)| l + (h - l) * g).collect();
        let (fa, fb) = (eval(c, p, &a), eval(c, p, &b));
        for i in 0..a.len() {
            if (fa[i] > fb[i]) == is_max[i] {
                hi[i] = b[i];
            } else {
                lo[i] = a[i];
            }
        }
    }
    let half = N::from_f64(0.5);
    lo.iter().zip(hi.iter()).map(|(&a, &b)| a + (b - a) * half).collect()
}

/// where v is 0: sign changes between neighbouring finite samples that are not asymptote jumps (k, k + 1), and
/// samples that are exactly 0 (k, k), unless there are lots (a curve lying on the axis)
fn brackets<N: Num>(v: &[N], off: &[f64]) -> Vec<(usize, usize)> {
    let zero = N::from_f64(0.0);
    let j = jumps(off);
    let ok = |k: usize| off[k].is_finite();
    let mut out: Vec<(usize, usize)> =
        (0..v.len() - 1).filter(|&k| ok(k) && ok(k + 1) && ((v[k] < zero && v[k + 1] > zero) || (v[k] > zero && v[k + 1] < zero)) && !j[k]).map(|k| (k, k + 1)).collect();
    let exact: Vec<usize> = (0..v.len()).filter(|&k| v[k] == zero).collect();
    if exact.len() <= 20 {
        out.extend(exact.into_iter().map(|k| (k, k)));
    }
    out
}

/// roots, highs and lows (and whether they touch the x-axis), the y-intercept, and roots where the curve ends
/// on the axis (√(4 − x²) at ±2): (x, y, kind). With f′ the highs and lows are exact too.
fn key_points<N: Num>(c: &Ctx<N>, p: &Prog, dp: Option<&Prog>, s: &Samples<N>) -> Vec<(N, N, &'static str)> {
    let zero = N::from_f64(0.0);
    let mut out = vec![];
    if s.xs.len() < 4 {
        return out;
    }
    let ks = brackets(&s.ys, &s.off);
    let (mut lo, mut hi): (Vec<N>, Vec<N>) = ks.iter().map(|&(a, b)| (s.xs[a], s.xs[b])).unzip();
    bisect(c, &mut lo, &mut hi, |x| eval(c, p, x).iter().map(|&y| y > zero).collect());
    let mut roots: Vec<(N, N, &str)> = lo.into_iter().map(|x| (x, zero, "root")).collect();
    // a domain edge: bisect to where f stops being defined, then see if it ends on the axis
    let fin: Vec<bool> = s.off.iter().map(|v| v.is_finite()).collect();
    let edges: Vec<usize> = (0..fin.len() - 1).filter(|&k| fin[k] != fin[k + 1]).take(20).collect();
    let (mut a, mut b): (Vec<N>, Vec<N>) = edges.iter().map(|&k| if fin[k] { (s.xs[k], s.xs[k + 1]) } else { (s.xs[k + 1], s.xs[k]) }).unzip();
    bisect(c, &mut a, &mut b, |x| eval(c, p, x).iter().map(|y| y.f64().is_finite()).collect());
    for (x, y) in a.iter().zip(eval(c, p, &a)) {
        if (y.f64() * c.v.yscale).abs() < 1e-3 {
            roots.push((*x, zero, "root"));
        }
    }
    // turning points: the slope between samples changes sign (or two equal samples straddle the turn)
    let d: Vec<f64> = s.off.windows(2).map(|w| w[1] - w[0]).collect();
    let j = jumps(&s.off);
    let (mut lo, mut hi, mut is_max) = (vec![], vec![], vec![]);
    for k in 1..d.len() {
        if d[k - 1] * d[k] < 0.0 && !j[k - 1] && !j[k] {
            (lo.push(s.xs[k - 1]), hi.push(s.xs[k + 1]), is_max.push(d[k - 1] > 0.0));
        } else if d[k] == 0.0 && k + 1 < d.len() && d[k - 1] * d[k + 1] < 0.0 {
            (lo.push(s.xs[k]), hi.push(s.xs[k + 1]), is_max.push(d[k - 1] > 0.0)); // x⁴ − 2x² at 0
        }
    }
    // f′ changes sign across the bracket: bisect on it (exact); otherwise (no f′, kinks) golden section on f
    let mut xe = golden(c, p, &mut lo.clone(), &mut hi.clone(), &is_max);
    if let Some(d) = dp {
        let (dl, dh) = (eval(c, d, &lo), eval(c, d, &hi));
        let ks: Vec<usize> = (0..lo.len()).filter(|&k| dl[k].f64().is_finite() && dh[k].f64().is_finite() && (dl[k] > zero) != (dh[k] > zero)).collect();
        let (mut a, mut b): (Vec<N>, Vec<N>) = ks.iter().map(|&k| (lo[k], hi[k])).unzip();
        bisect(c, &mut a, &mut b, |x| eval(c, d, x).iter().map(|&v| v > zero).collect());
        for (k, x) in ks.into_iter().zip(a) {
            xe[k] = x;
        }
    }
    for ((x, y), m) in xe.iter().zip(eval(c, p, &xe)).zip(&is_max) {
        let touch = (y.f64() * c.v.yscale).abs() < 1e-3; // a double root: the curve only touches the axis
        if touch {
            roots.retain(|r| ((r.0 - *x).f64() * c.v.scale).abs() > 0.5); // the label says it already
        }
        out.push((*x, y, match (m, touch) {
            (true, false) => "max",
            (false, false) => "min",
            (true, true) => "max0",
            (false, true) => "min0",
        }));
    }
    out.splice(0..0, roots);
    if c.ix(0.0) <= zero && zero <= c.ix(c.v.w) {
        out.push((zero, eval(c, p, &[zero])[0], "yint"));
    }
    out.retain(|(_, y, _)| y.f64().is_finite());
    out.truncate(MAX_POINTS);
    out
}

/// where two y = f(x) curves cross, from their samples on the same x grid, then exact by bisection
fn crossings<N: Num>(c: &Ctx<N>, (pa, a): (&Prog, &Samples<N>), (pb, b): (&Prog, &Samples<N>)) -> Vec<(N, N)> {
    let zero = N::from_f64(0.0);
    let g: Vec<N> = a.ys.iter().zip(&b.ys).map(|(&p, &q)| p - q).collect();
    let off: Vec<f64> = g.iter().map(|v| v.f64()).collect();
    let ja = jumps(&a.off);
    let jb = jumps(&b.off);
    let ok = |k: usize| a.off[k].is_finite() && b.off[k].is_finite();
    let ks: Vec<(usize, usize)> = brackets(&g, &off).into_iter().filter(|&(p, q)| ok(p) && ok(q) && (p == q || (!ja[p] && !jb[p]))).collect();
    let (mut lo, mut hi): (Vec<N>, Vec<N>) = ks.iter().map(|&(p, q)| (a.xs[p], a.xs[q])).unzip();
    let diff = |x: &[N]| eval(c, pa, x).into_iter().zip(eval(c, pb, x)).map(|(p, q)| p - q > zero).collect();
    bisect(c, &mut lo, &mut hi, diff);
    let ys = eval(c, pa, &lo);
    lo.into_iter().zip(ys).filter(|(_, y)| y.f64().is_finite()).collect()
}

/// a point for the page: its offset from the view centre (exact enough at any zoom), and its kind
fn point_json<N: Num>(c: &Ctx<N>, x: N, y: N, kind: &str) -> String {
    format!("[{},{},\"{kind}\"]", num((x - c.cx).f64()), num((y - c.cy).f64()))
}

/// one over the cycle-check distance: 1e-3 px, at most 1e-10 (scaled up, so it never underflows deep down)
pub fn cycle_inv(scale: f64) -> f64 {
    (1e3 * scale).max(1e10)
}

/// deep down, points near the set can take tens of thousands of steps to escape, and with too few steps
/// the whole view reads as "inside" (blank). From a coarse 8x6 sample run with 50000 steps: enough steps for
/// 90% of the sampled points that escape, plus half again.
fn probe_steps(sample: &Part) -> usize {
    let Part::Img { a, .. } = sample else { return 0 };
    // pixel value v = round(t² · 254) with t = ln(1 + s) / ln(1 + 50000): back to the step count s
    let mut s: Vec<f64> = a.iter().filter(|&&v| v < 255).map(|&v| 50001f64.powf((v as f64 / 254.0).sqrt()) - 1.0).collect();
    if s.is_empty() {
        return 0;
    }
    s.sort_by(f64::total_cmp);
    (1.5 * s[(s.len() - 1) * 9 / 10]).min(50000.0) as usize
}

/// zoomed in, the detail hugs the set, so telling inside from outside takes more steps
fn auto_steps(scale: f64) -> usize {
    (100.0 * (1.0 + (scale / 60.0).log10().max(0.0))).min(3000.0) as usize
}

/// escape-time fractal: each pixel starts at (u, v) = (x, y) and repeats the step until |(u, v)| > 16.
/// Sends t² (t = smoothed, log-scaled escape time, 0..1) as 0..254 per pixel and 255 for "never escapes";
/// the page turns that into colours.
fn fractal<N: Num>(c: &Ctx<N>, step: &Prog, n: usize) -> Part {
    let px = c.res as f64;
    let (nx, ny) = ((c.v.w / px).ceil() as usize, (c.v.h / px).ceil() as usize);
    // an orbit that comes back closer than 1/inv to where it was has settled into a cycle: it never escapes, so
    // stop early (points inside the set used to run every step, which was most of the time spent)
    let inv = cycle_inv(c.v.scale);
    let mut a = vec![0u8; nx * ny];
    par_rows(&mut a, nx, |j, row| {
        if (c.stale)() {
            return;
        }
        let y = c.iy(j as f64 * px + px / 2.0);
        let mut xs: Vec<N> = (0..nx).map(|i| c.ix(i as f64 * px + px / 2.0)).collect();
        let mut z = [xs.clone(), vec![y; nx]];
        let [mut su, mut sv] = z.clone(); // orbit point saved at steps 1, 2, 4, 8, … (Brent's cycle check)
        let mut live: Vec<usize> = (0..nx).collect(); // pixels still iterating; the rest are dropped each step
        for k in 0..n {
            if live.is_empty() || (k % 64 == 0 && (c.stale)()) {
                break;
            }
            let env = Env::new(Lane::Many(&xs), Lane::One(y), Lane::One(N::nan()));
            let (mut u, mut v) = run_pair(step, &c.w, &env, &z, live.len());
            let mut keep = 0;
            for m in 0..live.len() {
                let r2 = u[m].f64().powi(2) + v[m].f64().powi(2);
                if !(r2 <= 256.0) {
                    // smooth step count, so the bands blend; NaN/inf (escaped badly) count as escaping now
                    let s = (k as f64 + 2.0 - (0.25 * r2.ln()).ln().max(0.0) / std::f64::consts::LN_2).max(0.0);
                    let t = (1.0 + s).ln() / (1.0 + n as f64).ln();
                    row[live[m]] = (t * t * 254.0).round().clamp(0.0, 254.0) as u8;
                } else if ((u[m] - su[m]).f64() * inv).powi(2) + ((v[m] - sv[m]).f64() * inv).powi(2) < 1.0 {
                    row[live[m]] = 255;
                } else {
                    (live[keep], xs[keep], u[keep], v[keep], su[keep], sv[keep]) = (live[m], xs[m], u[m], v[m], su[m], sv[m]);
                    keep += 1;
                }
            }
            for w in [&mut xs, &mut u, &mut v, &mut su, &mut sv] {
                w.truncate(keep);
            }
            live.truncate(keep);
            if (k + 1).is_power_of_two() {
                (su, sv) = (u.clone(), v.clone());
            }
            z = [u, v];
        }
        for &i in &live {
            row[i] = 255;
        }
    });
    Part::Img { w: nx, h: ny, p: c.res, a, fill: true }
}

/// slider and constant values; constants may use each other, so repeat until chains settle (a cycle stays NaN)
pub fn def_values<N: Num>(c: &Compiled) -> Vec<N> {
    let mut vals: Vec<N> = c.defs.iter().map(|d| if let Def::Slider(v) = d { N::lit(v) } else { N::nan() }).collect();
    for _ in 0..c.defs.len().min(50) {
        for (i, d) in c.defs.iter().enumerate() {
            if let Def::Expr(p) = d {
                let v = run(p, &World { funcs: &c.funcs, defs: &vals }, &Env::none(), 1)[0];
                vals[i] = v;
            }
        }
    }
    vals
}

pub fn num(v: f64) -> String {
    if v.is_finite() { format!("{v:?}") } else { "null".into() }
}

pub fn text(s: &str) -> String {
    let mut o = String::from("\"");
    for ch in s.chars() {
        match ch {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o + "\""
}

/// how many bits the numbers need: f64, double-double, or Big with this many limbs
#[derive(Clone, Copy, PartialEq, PartialOrd, Debug)]
enum Prec {
    F64,
    DD,
    Big(usize),
}

const LIMBS: [usize; 7] = [2, 3, 4, 6, 8, 12, 17];

impl Prec {
    /// enough bits to keep `margin` spare ones below a pixel at this magnification (scale · |centre|)
    fn new(mag: f64, margin: f64) -> Prec {
        let bits = mag.max(1.0).log2() + margin;
        if bits <= 53.0 {
            Prec::F64
        } else if bits <= 106.0 {
            Prec::DD
        } else {
            Prec::Big(LIMBS.into_iter().find(|&l| (64 * l - 4) as f64 >= bits).unwrap_or(17))
        }
    }
    fn digits(self) -> u32 {
        match self {
            Prec::F64 => 16,
            Prec::DD => 32,
            Prec::Big(l) => ((64 * l - 4) as f64 * std::f64::consts::LOG10_2) as u32,
        }
    }
}

/// what the page asked for besides the view
#[derive(Default)]
pub struct Opts {
    pub pts: bool, // roots, turning points, crossings
    pub der: bool, // f′ of y = f(x) curves
}

/// a part into the binary blob, and the JSON that points at it
fn emit(blob: &mut Vec<u8>, part: Part) -> String {
    while blob.len() % 4 != 0 {
        blob.push(0); // the page reads floats straight out of the buffer, which needs 4-byte alignment
    }
    let o = blob.len();
    let floats = |blob: &mut Vec<u8>, f: &[f32]| blob.extend(f.iter().flat_map(|v| v.to_le_bytes()));
    match part {
        Part::Poly(f) => {
            floats(blob, &f);
            format!("{{\"t\":\"poly\",\"o\":{o},\"n\":{}}}", f.len())
        }
        Part::Deriv(f) => {
            floats(blob, &f);
            format!("{{\"t\":\"poly\",\"d\":true,\"o\":{o},\"n\":{}}}", f.len())
        }
        Part::Seg(f) => {
            floats(blob, &f);
            format!("{{\"t\":\"seg\",\"o\":{o},\"n\":{}}}", f.len())
        }
        Part::Img { w, h, p, a, fill } => {
            blob.extend(&a);
            format!("{{\"t\":\"img\",\"o\":{o},\"w\":{w},\"h\":{h},\"p\":{p},\"fill\":{fill}}}")
        }
    }
}

/// u32 JSON length, the JSON, padding to 4 bytes, then the binary parts the JSON points into
fn pack(json: String, blob: Vec<u8>) -> Vec<u8> {
    let mut out = (json.len() as u32).to_le_bytes().to_vec();
    out.extend(json.as_bytes());
    while out.len() % 4 != 0 {
        out.push(b' ');
    }
    out.extend(blob);
    out
}

/// rows: (hidden, steps override); N is the precision curves need, `frac` the one fractals need (often less)
#[allow(clippy::too_many_arguments)]
fn draw<N: Num>(comp: &Compiled, rows: &[(bool, Option<usize>)], view: &View, res: usize, digits: u32, frac: Prec, o: &Opts, stale: &(dyn Fn() -> bool + Sync), t0: Instant) -> Vec<u8> {
    let defs = def_values::<N>(comp);
    let c = Ctx { w: World { funcs: &comp.funcs, defs: &defs }, v: view, cx: N::parse(&view.cx), cy: N::parse(&view.cy), res, stale };
    let defs64 = def_values::<f64>(comp);
    let c64 = Ctx { w: World { funcs: &comp.funcs, defs: &defs64 }, v: view, cx: f64::parse(&view.cx), cy: f64::parse(&view.cy), res, stale };
    let (mut json, mut blob) = (String::from("{\"items\":["), Vec::<u8>::new());
    let mut curves: Vec<(&Prog, Samples<N>)> = vec![]; // visible y = f(x) curves, for crossings
    for (i, kind) in comp.items.iter().enumerate() {
        let show = !rows[i].0;
        let mut parts = vec![];
        // a y = f(x) curve: the formula to plot, f′ and key points on request
        let plot = match kind {
            Kind::Fx(p) => Some(p),
            Kind::Func(_, 1, _, p) => p.as_ref(),
            _ => None,
        };
        let mut pts = String::new();
        if let (true, Some(p)) = (show, plot) {
            if let (true, Some(d)) = (o.der, &comp.derivs[i]) {
                if let Part::Poly(v) = fx(&c, d) {
                    parts.push(Part::Deriv(v));
                }
            }
            if o.pts {
                let s = samples(&c, p);
                let list: Vec<String> = key_points(&c, p, comp.derivs[i].as_ref(), &s).into_iter().map(|(x, y, k)| point_json(&c, x, y, k)).collect();
                pts = format!(",\"pts\":[{}]", list.join(","));
                curves.push((p, s));
            }
        }
        let meta = match kind {
            Kind::Empty => "\"kind\":\"empty\"".into(),
            Kind::Err(e, missing) => {
                format!("\"err\":{},\"missing\":[{}]", text(e), missing.iter().map(|m| text(m)).collect::<Vec<_>>().join(","))
            }
            Kind::Fx(p) => {
                if show {
                    parts.push(fx(&c, p));
                }
                format!("\"kind\":\"fx\",\"hover\":true{pts}")
            }
            Kind::Func(name, n, _, plot) => {
                if let (true, Some(p)) = (show, plot) {
                    parts.push(fx(&c, p));
                }
                format!("\"kind\":\"func\",\"name\":{},\"hover\":{}{pts}", text(name), *n == 1)
            }
            Kind::Fy(p) => {
                if show {
                    parts.push(fy(&c, p));
                }
                "\"kind\":\"fy\"".into()
            }
            Kind::Polar(p) => {
                if show {
                    let (t0, t1) = view.t.unwrap_or((0.0, 12.0 * std::f64::consts::PI));
                    parts.push(curve(&c, 6000, t0, t1, |th| {
                        let r = c.run(p, Lane::One(N::nan()), Lane::One(N::nan()), Lane::Many(th), th.len());
                        let x = r.iter().zip(th).map(|(r, t)| *r * t.f1(F1::Cos)).collect();
                        (x, r.iter().zip(th).map(|(r, t)| *r * t.f1(F1::Sin)).collect())
                    }));
                }
                "\"kind\":\"polar\"".into()
            }
            Kind::Param(px, py) => {
                if show {
                    let (t0, t1) = view.t.unwrap_or((-10.0, 10.0));
                    parts.push(curve(&c, 4000, t0, t1, |t| {
                        let nan = Lane::One(N::nan());
                        (c.run(px, nan, nan, Lane::Many(t), t.len()), c.run(py, nan, nan, Lane::Many(t), t.len()))
                    }));
                }
                "\"kind\":\"param\"".into()
            }
            Kind::Point(px, py) => {
                // sx, sy: where it lands on screen, worked out with all the digits (the page's f64 can't, deep down)
                let (x, y) = (c.scalar(px), c.scalar(py));
                format!("\"kind\":\"point\",\"x\":{},\"y\":{},\"sx\":{},\"sy\":{}", num(x.f64()), num(y.f64()), num(c.sx(x)), num(c.sy(y)))
            }
            Kind::Implicit(p) => {
                if show {
                    parts.push(contour(&c, p, false));
                }
                "\"kind\":\"implicit\"".into()
            }
            Kind::Region { cond, bounds, strict } => {
                if show {
                    parts.push(shade(&c, cond));
                    parts.extend(bounds.iter().map(|b| contour(&c, b, *strict)));
                }
                format!("\"kind\":\"region\",\"strict\":{strict}")
            }
            Kind::Slider(name, v) => format!("\"kind\":\"slider\",\"name\":{},\"value\":{}", text(name), num(v.dd.hi)),
            Kind::Const(name, _) => format!("\"kind\":\"const\",\"name\":{}", text(name)),
            Kind::Value(p) => format!("\"kind\":\"value\",\"value\":{}", num(c.scalar(p).f64())),
            Kind::Fractal(step) => {
                let defs_dd = def_values::<DD>(comp);
                // the card does f64 and double-double; Big, and steps it has no instructions for, stay here
                let pic = |res: usize, n: usize| {
                    let card = if frac <= Prec::DD { gpu::fractal(step, &comp.funcs, &defs_dd, view, res, n, frac == Prec::DD, stale) } else { None };
                    let gpu = card.is_some();
                    (card.unwrap_or_else(|| if frac == Prec::F64 { fractal(&c64.at(res), step, n) } else { fractal(&c.at(res), step, n) }), gpu)
                };
                let mut n = rows[i].1.map_or_else(|| auto_steps(view.scale), |n| n.clamp(10, 50000));
                if show && rows[i].1.is_none() && view.scale > 1e6 {
                    n = n.max(probe_steps(&pic((view.w / 8.0).ceil() as usize, 50000).0));
                }
                let mut on_gpu = false;
                if show {
                    let (part, gpu) = pic(res, n);
                    on_gpu = gpu;
                    parts.push(part);
                }
                format!("\"kind\":\"fractal\",\"steps\":{n},\"gpu\":{on_gpu}")
            }
        };
        let parts: Vec<String> = parts.into_iter().map(|part| emit(&mut blob, part)).collect();
        if i > 0 {
            json.push(',');
        }
        json += &format!("{{{meta},\"parts\":[{}]}}", parts.join(","));
    }
    let mut cross = vec![];
    for (k, a) in curves.iter().enumerate() {
        for b in &curves[k + 1..] {
            cross.extend(crossings(&c, (a.0, &a.1), (b.0, &b.1)).into_iter().map(|(x, y)| point_json(&c, x, y, "cross")));
        }
    }
    cross.truncate(MAX_POINTS);
    json += &format!("],\"cross\":[{}],\"digits\":{digits},\"ms\":{:.1}}}", cross.join(","), t0.elapsed().as_secs_f64() * 1e3);
    pack(json, blob)
}

/// request: "cx cy xscale yscale width height res page [options]" (cx, cy: decimal text, as many digits as the
/// zoom needs) then one line per row, 'h' (hidden) or 'v' + the text. Options: t=lo,hi (t / θ range), pts (key
/// points), der (f′).
/// response: u32 JSON length, the JSON, padding to 4 bytes, then the binary parts the JSON points into.
pub fn render(body: &str) -> Result<Vec<u8>, String> {
    let t0 = Instant::now();
    let mut lines = body.split('\n');
    let head: Vec<&str> = lines.next().unwrap_or("").split_whitespace().collect();
    let nums: Vec<f64> = head.iter().take(7).filter_map(|s| s.parse().ok()).collect();
    let [cx, cy, scale, yscale, w, h, res] = nums[..] else { return Err("bad header".into()) };
    let ok = |s: f64| s.is_finite() && s > 0.0;
    if !(cx.is_finite() && cy.is_finite() && ok(scale) && ok(yscale) && (1.0..=4096.0).contains(&w) && (1.0..=4096.0).contains(&h)) {
        return Err("bad view".into());
    }
    let mut o = Opts::default();
    let mut t = None;
    for opt in head.iter().skip(8) {
        match opt.split_once('=') {
            Some(("t", v)) => {
                t = v.split_once(',').and_then(|(a, b)| Some((a.parse::<f64>().ok()?, b.parse::<f64>().ok()?)));
                t = t.filter(|(a, b)| a.is_finite() && b.is_finite() && a < b && (b - a) < 1e6);
            }
            _ => match *opt {
                "pts" => o.pts = true,
                "der" => o.der = true,
                _ => {}
            },
        }
    }
    // a row line is 'h' (hidden) or 'v', the text, and optionally a tab and a fractal step count
    let (mut texts, mut rows) = (vec![], vec![]);
    for l in lines.take(500) {
        let (text, steps) = l.get(1..).unwrap_or("").split_once('\t').map_or((l.get(1..).unwrap_or(""), None), |(t, n)| (t, n.trim().parse().ok()));
        texts.push(text);
        rows.push((l.starts_with('h'), steps));
    }
    let comp = compile_all(&texts);
    let view = View { cx: head[0].into(), cy: head[1].into(), scale, yscale, w, h, t };
    let res = (res as usize).clamp(1, 8);
    // each page sends an id; its newest request makes the older ones it still has running give up early
    // shortcut: one map entry per page load, never removed; fine for a local app
    static LATEST: LazyLock<Mutex<HashMap<String, Arc<AtomicU64>>>> = LazyLock::new(Default::default);
    let latest = LATEST.lock().unwrap().entry(head.get(7).unwrap_or(&"").to_string()).or_default().clone();
    let me = latest.fetch_add(1, Ordering::Relaxed) + 1;
    let stale = move || latest.load(Ordering::Relaxed) != me;
    let shown = |f: fn(&Kind) -> bool| comp.items.iter().zip(&rows).any(|(k, r)| !r.0 && f(k));
    // curves keep 33 spare bits below a pixel: f64 (53 bits) until 1e6 px per unit, where its rounding noise
    // started to show on screen. Fractals only compare orbits and need 13: f64 until pixels are ~1e-12 apart.
    let mag = scale.max(yscale) * cx.abs().max(cy.abs()).max(1.0);
    let curves = shown(|k| matches!(k, Kind::Fx(_) | Kind::Fy(_) | Kind::Polar(_) | Kind::Param(..) | Kind::Implicit(_) | Kind::Region { .. } | Kind::Func(..) | Kind::Point(..)));
    let pc = if curves { Prec::new(mag, 33.0) } else { Prec::F64 };
    let pf = if shown(|k| matches!(k, Kind::Fractal(_))) { Prec::new(mag, 13.0) } else { Prec::F64 };
    let p = if pc > pf { pc } else { pf };
    let digits = if p > Prec::F64 { p.digits() } else { 0 };
    type Draw = fn(&Compiled, &[(bool, Option<usize>)], &View, usize, u32, Prec, &Opts, &(dyn Fn() -> bool + Sync), Instant) -> Vec<u8>;
    let go = |f: Draw| f(&comp, &rows, &view, res, digits, pf, &o, &stale, t0);
    let out = match p {
        Prec::F64 => go(draw::<f64>),
        Prec::DD => go(draw::<DD>),
        Prec::Big(2) => go(draw::<Big<2>>),
        Prec::Big(3) => go(draw::<Big<3>>),
        Prec::Big(4) => go(draw::<Big<4>>),
        Prec::Big(6) => go(draw::<Big<6>>),
        Prec::Big(8) => go(draw::<Big<8>>),
        Prec::Big(12) => go(draw::<Big<12>>),
        Prec::Big(_) => go(draw::<Big<17>>),
    };
    if stale() {
        return Err("superseded by a newer view".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(cx: f64, cy: f64, scale: f64, w: f64, h: f64) -> View {
        View { cx: format!("{cx:?}"), cy: format!("{cy:?}"), scale, yscale: scale, w, h, t: None }
    }

    fn parts<N: Num>(rows: &[&str], view: &View) -> Vec<Part> {
        let comp = compile_all(rows);
        let defs = def_values::<N>(&comp);
        let c = Ctx { w: World { funcs: &comp.funcs, defs: &defs }, v: view, cx: N::parse(&view.cx), cy: N::parse(&view.cy), res: 1, stale: &|| false };
        match comp.items.last().unwrap() {
            Kind::Implicit(p) => vec![contour(&c, p, false)],
            Kind::Fx(p) => vec![fx(&c, p)],
            Kind::Region { cond, .. } => vec![shade(&c, cond)],
            Kind::Fractal(step) => vec![fractal(&c, step, 100)],
            _ => panic!("unexpected row"),
        }
    }

    fn points(p: &Part) -> Vec<[f32; 2]> {
        match p {
            Part::Poly(f) | Part::Seg(f) => f.chunks(2).map(|c| [c[0], c[1]]).filter(|c| !c[0].is_nan()).collect(),
            _ => panic!("expected vector lines"),
        }
    }

    #[test]
    fn functions_sliders_and_constants_evaluate() {
        let view = view(0.0, 0.0, 1.0, 10.0, 10.0);
        let got = parts::<f64>(&["a = 2", "c = a + 1", "f(u) = u^2 + c", "y = f(x)"], &view);
        // y = x² + 3 at the pixel column for x = 3 (px 8), drawn at py = 5 - 12
        let p = points(&got[0]).into_iter().find(|p| p[0] == 8.0).unwrap();
        assert_eq!(p[1], -7.0);
    }

    #[test]
    fn circle_lies_on_its_radius() {
        let view = view(0.0, 0.0, 60.0, 600.0, 400.0);
        let pts = points(&parts::<f64>(&["x^2 + y^2 = 9"], &view)[0]);
        assert!(pts.len() > 200);
        for p in pts {
            let r = ((p[0] as f64 - 300.0).powi(2) + (p[1] as f64 - 200.0).powi(2)).sqrt();
            assert!((r - 180.0).abs() < 0.3, "{r}");
        }
    }

    #[test]
    fn deep_zoom_keeps_the_crossing_with_32_digit_math() {
        // sin(x²+y²) = cos(xy) crosses itself at (-sqrt(pi/2), 0); at 1e9 px per unit f64 noise splits the X
        let view = view(-(std::f64::consts::PI / 2.0).sqrt(), 0.0, 1e9, 200.0, 200.0);
        let gap = |pts: Vec<[f32; 2]>| pts.iter().map(|p| ((p[0] - 100.0).powi(2) + (p[1] - 100.0).powi(2)).sqrt()).fold(f32::MAX, f32::min);
        let dd = gap(points(&parts::<DD>(&["sin(x^2 + y^2) = cos(xy)"], &view)[0]));
        let f = gap(points(&parts::<f64>(&["sin(x^2 + y^2) = cos(xy)"], &view)[0]));
        assert!(dd < 3.0, "double-double gap {dd}");
        eprintln!("gap at the crossing: f64 {f:.1} px, double-double {dd:.2} px");
    }

    /// key points of the last row (a y = f(x) curve) in the view: (x, y, kind) rounded to 1e-9
    fn keys(rows: &[&str], v: &View) -> Vec<(f64, f64, &'static str)> {
        let comp = compile_all(rows);
        let defs = def_values::<f64>(&comp);
        let c = Ctx { w: World { funcs: &comp.funcs, defs: &defs }, v, cx: f64::parse(&v.cx), cy: f64::parse(&v.cy), res: 1, stale: &|| false };
        let Kind::Fx(p) = comp.items.last().unwrap() else { panic!() };
        let r = |v: f64| (v * 1e9).round() / 1e9 + 0.0;
        let d = comp.derivs.last().unwrap().as_ref();
        key_points(&c, p, d, &samples(&c, p)).into_iter().map(|(x, y, k)| (r(x), r(y), k)).collect()
    }

    #[test]
    fn key_points_are_exact_and_named() {
        let home = view(0.0, 0.0, 45.0, 900.0, 630.0); // x from -10 to 10
        let k = keys(&["y = (x-2)^2/(x+1)"], &home);
        assert!(k.contains(&(2.0, 0.0, "min0")) && k.contains(&(-4.0, -12.0, "max")), "{k:?}");
        assert!(!k.iter().any(|p| p.0 == -1.0), "the asymptote is no root: {k:?}");
        let k = keys(&["y = x^4 - 2x^2"], &home);
        for want in [(-1.0, -1.0, "min"), (0.0, 0.0, "max0"), (1.0, -1.0, "min"), (0.0, 0.0, "yint")] {
            assert!(k.contains(&want), "{want:?} in {k:?}");
        }
        let k = keys(&["y = √(4 - x^2)"], &home);
        assert!(k.contains(&(-2.0, 0.0, "root")) && k.contains(&(2.0, 0.0, "root")), "edge roots: {k:?}");
        let mut roots: Vec<f64> = keys(&["y = tan(x)"], &view(0.0, 0.0, 90.0, 900.0, 600.0)).into_iter().filter(|p| p.2 == "root").map(|p| p.0).collect();
        roots.sort_by(f64::total_cmp);
        assert_eq!(roots, [-std::f64::consts::PI, 0.0, std::f64::consts::PI].map(|v| (v * 1e9).round() / 1e9), "not the asymptotes");
        let k = keys(&["y = x^2 - 2"], &home);
        assert!(k.iter().any(|p| p.2 == "root" && (p.0 - 2f64.sqrt()).abs() < 1e-9), "{k:?}");
    }

    #[test]
    fn key_points_and_derivative_come_back_in_the_answer() {
        let out = render("0 0 45 45 900 630 1 keys pts der\nvy = x^2\nvy = 2 - x^2\nvx^2 + y^2 = 1").unwrap();
        let n = u32::from_le_bytes(out[..4].try_into().unwrap()) as usize;
        let json = std::str::from_utf8(&out[4..4 + n]).unwrap();
        assert!(json.contains("\"pts\":[[0.0,0.0,\"min0\"]"), "{json}");
        assert!(json.contains("\"cross\":[[-1.0,1.0,\"cross\"],[1.0,1.0,\"cross\"]]"), "{json}");
        assert_eq!(json.matches("\"d\":true").count(), 2, "f′ for both curves: {json}");
    }

    #[test]
    fn render_answers_with_aligned_parts() {
        let out = render("0 0 60 60 300 200 1 parts\nvy = x^2\nhx^2 + y^2 = 4\nva = 2\nvy < x\nv(1, 2)\nvy = c x").unwrap();
        let n = u32::from_le_bytes(out[..4].try_into().unwrap()) as usize;
        let json = std::str::from_utf8(&out[4..4 + n]).unwrap();
        assert!(json.contains("\"kind\":\"slider\",\"name\":\"a\",\"value\":2.0"), "{json}");
        assert!(json.contains("\"kind\":\"point\",\"x\":1.0,\"y\":2.0"), "{json}");
        assert!(json.contains("\"missing\":[\"c\"]"), "{json}");
        assert!(json.contains("\"kind\":\"implicit\",\"parts\":[]"), "hidden rows draw nothing: {json}");
        let out = render("0 0 60 60 30 20 1 parts\nvz -> z^2 + c\t50\nvz -> z^2 + c\t-3").unwrap();
        let json = String::from_utf8_lossy(&out[4..4 + u32::from_le_bytes(out[..4].try_into().unwrap()) as usize]).into_owned();
        assert!(json.contains("\"steps\":50") && json.contains("\"steps\":100"), "{json}");
    }

    #[test]
    fn a_newer_request_cancels_the_older_one() {
        let slow = std::thread::spawn(|| render("-1 0.3 1e9 1e9 1040 900 1 pageA\nv(u, v) -> (u^2 - v^2 + x, 2|uv| - y)"));
        std::thread::sleep(std::time::Duration::from_millis(100));
        let t = Instant::now();
        assert!(render("0 0 60 60 10 10 1 pageA\nvy = x").is_ok());
        assert!(render("0 0 60 60 10 10 1 pageB\nvy = x").is_ok(), "other pages are not affected");
        assert_eq!(slow.join().unwrap().unwrap_err(), "superseded by a newer view");
        assert!(t.elapsed().as_millis() < 300, "gave up quickly: {:?}", t.elapsed());
    }

    #[test]
    fn complex_and_pair_forms_draw_the_same_fractal() {
        let view = view(-0.5, 0.1, 20.0, 80.0, 60.0);
        let img = |s| match &parts::<f64>(&[s], &view)[0] {
            Part::Img { a, .. } => a.clone(),
            _ => panic!(),
        };
        let m = img("z -> z^2 + c");
        assert!(m.contains(&255) && m.iter().any(|&a| a < 255), "both inside and outside in view");
        assert_eq!(m, img("(u, v) -> (u^2 - v^2 + x, 2uv + y)"));
        assert_eq!(img("z -> (|re(z)| + i|im(z)|)^2 + conj(c)"), img("(u, v) -> (u^2 - v^2 + x, 2|uv| - y)"));
    }

    #[test]
    fn burning_ship_fills_inside_and_fades_outside() {
        // one pixel at the view centre: (0, 0) never escapes, (2, 2) escapes after two steps
        let alpha = |cx| match &parts::<f64>(&["(u, v) -> (u^2 - v^2 + x, 2|uv| - y)"], &view(cx, cx, 1.0, 1.0, 1.0))[0] {
            Part::Img { a, .. } => a[0],
            _ => panic!(),
        };
        assert_eq!(alpha(0.0), 255);
        assert!(alpha(2.0) < 40, "{}", alpha(2.0));
    }

    fn img(p: &Part) -> &[u8] {
        match p {
            Part::Img { a, .. } => a,
            _ => panic!("expected an image"),
        }
    }

    /// share of pixels within 2 of each other (orbits near the edge are chaotic: one rounding apart can differ)
    fn agree(a: &[u8], b: &[u8]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).filter(|(a, b)| a.abs_diff(**b) <= 2).count() as f64 / a.len() as f64
    }

    #[test]
    fn past_32_digits_curves_still_land_on_the_right_pixel() {
        // y = x + 1e-40 around (0.1, 0.1) at 1e42 px per unit: 100 px above the centre. DD adds 1e-40 to 0.1
        // and keeps nothing of it, so it draws the line through the centre
        let v = View { cx: "0.1".into(), cy: "0.1".into(), scale: 1e42, yscale: 1e42, w: 200.0, h: 200.0, t: None };
        let at = |pts: Vec<[f32; 2]>| pts.into_iter().find(|p| p[0] == 100.0).unwrap()[1];
        assert_eq!(at(points(&parts::<Big<3>>(&["y = x + 1e-40"], &v)[0])), 0.0);
        assert_eq!(at(points(&parts::<DD>(&["y = x + 1e-40"], &v)[0])), 100.0);
        let out = render("0.1 0.1 1e42 1e42 200 200 1 deep\nvy = x + 1e-40").unwrap();
        let json = String::from_utf8_lossy(&out[4..4 + u32::from_le_bytes(out[..4].try_into().unwrap()) as usize]).into_owned();
        assert!(json.contains("\"digits\":56"), "{json}");
    }

    #[test]
    fn deep_auto_steps_come_from_the_sample() {
        // sampled points that escaped after 1000 steps (pixel value as fractal() sends it) and two inside ones
        let t = 1001f64.ln() / 50001f64.ln();
        let a = [vec![(t * t * 254.0).round() as u8; 20], vec![255; 2]].concat();
        let n = probe_steps(&Part::Img { w: 22, h: 1, p: 1, a, fill: true });
        assert!((1400..1600).contains(&n), "{n}");
        assert_eq!(probe_steps(&Part::Img { w: 2, h: 1, p: 1, a: vec![255; 2], fill: true }), 0);
    }

    #[test]
    fn big_numbers_draw_the_same_fractal() {
        let v = view(-0.5, 0.1, 20.0, 80.0, 60.0);
        let (a, b) = (parts::<f64>(&["z -> z^2 + c"], &v), parts::<Big<2>>(&["z -> z^2 + c"], &v));
        assert!(agree(img(&a[0]), img(&b[0])) > 0.99);
    }

    #[test]
    fn the_graphics_card_draws_what_the_cpu_draws() {
        let texts = ["z -> z^2 + c", "(u, v) -> (u^2 - v^2 + x, 2|uv| - y)", "z -> z^3 - 0.4 + 0.6i"];
        let comp = compile_all(&texts);
        if !gpu::available() {
            eprintln!("no usable graphics card: skipped");
            return;
        }
        for (cx, cy, scale, dd) in [(-0.5, 0.0, 300.0, false), (-0.743643887037151, 0.13182590420533, 1e16, true)] {
            let v = view(cx, cy, scale, 320.0, 200.0);
            for (row, item) in comp.items.iter().enumerate() {
                let Kind::Fractal(step) = item else { panic!() };
                let t = Instant::now();
                let card = gpu::fractal(step, &comp.funcs, &[], &v, 1, 100, dd, &|| false).expect("the card refused the shader");
                let card_ms = t.elapsed().as_secs_f64() * 1e3;
                let t = Instant::now();
                let cpu = if dd { parts::<DD>(&[texts[row]], &v) } else { parts::<f64>(&[texts[row]], &v) };
                let share = agree(img(&card), img(&cpu[0]));
                eprintln!("{} at {scale:e}: {:.2}% agree, card {card_ms:.1} ms, cpu {:.1} ms", texts[row], share * 100.0, t.elapsed().as_secs_f64() * 1e3);
                assert!(share > 0.98, "{} at {scale:e}: only {share}", texts[row]);
            }
        }
        // a reported view: 9e17 px per unit at x = -1.48 is ~200 px per f64 step, so double-double that lost
        // its low halves (the card's compiler cancelled them) drew 200 px wide stripes; most pixels escape here
        let comp = compile_all(&["z -> z^2 + c"]);
        let Kind::Fractal(step) = &comp.items[0] else { panic!() };
        let v = View { cx: "-1.4845846366503090135".into(), cy: "0.0000000000000000006074".into(), scale: 9e17, yscale: 9e17, w: 320.0, h: 200.0, t: None };
        let card = gpu::fractal(step, &comp.funcs, &[], &v, 1, 5031, true, &|| false).expect("the card refused the shader");
        let c = Ctx { w: World { funcs: &comp.funcs, defs: &[] }, v: &v, cx: DD::parse(&v.cx), cy: DD::parse(&v.cy), res: 1, stale: &|| false };
        let cpu = fractal(&c, step, 5031);
        let (a, b) = (img(&card), img(&cpu));
        assert!(b.iter().filter(|&&p| p != b[0]).count() > b.len() / 4, "a flat picture proves nothing");
        assert!(agree(a, b) > 0.98, "deep view: only {}", agree(a, b));
        // steps the card can't do (no 64-bit sin) stay on the CPU
        let comp = compile_all(&["z -> sin(z) + c"]);
        let Kind::Fractal(step) = &comp.items[0] else { panic!() };
        assert!(gpu::fractal(step, &comp.funcs, &[], &view(0.0, 0.0, 60.0, 10.0, 10.0), 1, 100, false, &|| false).is_none());
    }
}
