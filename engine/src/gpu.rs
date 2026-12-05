//! Fractal images on the graphics card (Vulkan, DX12 or Metal through wgpu): the step program is turned into
//! a WGSL compute shader that runs one pixel per GPU thread, in f64 or in double-double built from f64 pairs
//! (good to ~1e28 px per unit). Cards have no 64-bit sin/exp/ln, so steps that need those, and everything
//! when there is no card with 64-bit floats and integers, stay on the CPU (`fractal` answers None).
use crate::draw::{cycle_inv, Part, View};
use crate::num::{parse_dd, DD, F1};
use crate::vm::{Func, Op, CF};
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};
use wgpu::util::DeviceExt;

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout, // prm, kv, img (explicit: a shader that never reads kv still binds it)
    pipe_layout: wgpu::PipelineLayout,
    pipes: Mutex<HashMap<String, Option<wgpu::ComputePipeline>>>, // by shader text; None: the card refused it
}

static GPU: LazyLock<Option<Gpu>> = LazyLock::new(|| {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::PRIMARY, ..wgpu::InstanceDescriptor::new_without_display_handle() });
    let opts = wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() };
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&opts)) else {
        eprintln!("no graphics card found: fractals use the CPU");
        return None;
    };
    let name = adapter.get_info().name;
    if adapter.get_info().device_type == wgpu::DeviceType::Cpu {
        eprintln!("{name} is a software renderer: fractals use the CPU, which is quicker");
        return None;
    }
    if !adapter.features().contains(wgpu::Features::SHADER_F64 | wgpu::Features::SHADER_INT64) {
        eprintln!("{name} has no 64-bit numbers: fractals use the CPU");
        return None;
    }
    let desc = wgpu::DeviceDescriptor { required_features: wgpu::Features::SHADER_F64 | wgpu::Features::SHADER_INT64, ..Default::default() };
    let (device, queue) = pollster::block_on(adapter.request_device(&desc)).map_err(|e| eprintln!("{name}: {e}; fractals use the CPU")).ok()?;
    device.on_uncaptured_error(Arc::new(|e| eprintln!("graphics card error: {e}")));
    let entry = |binding, read_only| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    };
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &[entry(0, true), entry(1, true), entry(2, false)] });
    let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
    eprintln!("fractals run on {name}");
    Some(Gpu { device, queue, layout, pipe_layout, pipes: Default::default() })
});

#[cfg(test)]
pub fn available() -> bool {
    GPU.is_some()
}

/// open the card ahead of the first fractal (takes a moment)
pub fn warm() {
    LazyLock::force(&GPU);
}

const F64_OPS: &str = "
alias R = f64;
fn k(i: u32) -> R { return kv[i]; }
fn ofs(a: R, d: f64) -> R { return a + d; }
fn hi(a: R) -> f64 { return a; }
fn dif(a: R, b: R) -> f64 { return a - b; }
fn add(a: R, b: R) -> R { return a + b; }
fn sub(a: R, b: R) -> R { return a - b; }
fn mul(a: R, b: R) -> R { return a * b; }
fn dvd(a: R, b: R) -> R { return a / b; }
fn neg(a: R) -> R { return -a; }
fn absr(a: R) -> R { return abs(a); }
fn sq(a: R) -> R { return sqrt(a); }
fn lt0(a: R) -> bool { return a < f64(0); }
";

// the same steps as DD in num.rs, so the card and the CPU round alike. The card's compiler rewrites float
// sums as if they were exact ((a + b) - a → b), which turns every error term into 0; `bar` ORs the bits with
// a 0 it can only learn at run time (an integer step, cheap next to 64-bit float math), keeping each step as written.
const DD_OPS: &str = "
alias R = vec2<f64>;
fn bar(x: f64) -> f64 { return bitcast<f64>(bitcast<u64>(x) | zero); }
fn k(i: u32) -> R { return vec2<f64>(kv[2u * i], kv[2u * i + 1u]); }
fn two_sum(a: f64, b: f64) -> R { let s = bar(a + b); let bb = bar(s - a); let av = bar(s - bb); return vec2<f64>(s, (a - av) + (b - bb)); }
fn quick(a: f64, b: f64) -> R { let s = bar(a + b); return vec2<f64>(s, b - bar(s - a)); }
fn add(a: R, b: R) -> R { let s = two_sum(a.x, b.x); let t = two_sum(a.y, b.y); let u = quick(s.x, s.y + t.x); return quick(u.x, u.y + t.y); }
fn neg(a: R) -> R { return -a; }
fn sub(a: R, b: R) -> R { return add(a, -b); }
fn mul(a: R, b: R) -> R { let p = bar(a.x * b.x); return quick(p, fma(a.x, b.x, -p) + (a.x * b.y + a.y * b.x)); }
fn mul1(a: R, b: f64) -> R { let p = bar(a.x * b); return quick(p, fma(a.x, b, -p) + a.y * b); }
fn dvd(a: R, b: R) -> R {
  let q1 = a.x / b.x; let r = sub(a, mul1(b, q1)); let q2 = r.x / b.x; let q3 = sub(r, mul1(b, q2)).x / b.x;
  return add(quick(q1, q2), vec2<f64>(q3, f64(0)));
}
fn ofs(a: R, d: f64) -> R { return add(a, vec2<f64>(d, f64(0))); }
fn hi(a: R) -> f64 { return a.x; }
fn dif(a: R, b: R) -> f64 { return bar(a.x - b.x) + bar(a.y - b.y); } // a - b to ~f64, enough for the cycle check
fn absr(a: R) -> R { return select(a, -a, a.x < f64(0)); }
fn sq(a: R) -> R {
  if (!(a.x > f64(0))) { return vec2<f64>(sqrt(a.x), f64(0)); }
  let q = vec2<f64>(sqrt(a.x), f64(0));
  return add(q, vec2<f64>(sub(a, mul(q, q)).x / (f64(2) * q.x), f64(0)));
}
fn lt0(a: R) -> bool { return a.x < f64(0) || (a.x == f64(0) && a.y < f64(0)); }
";

// prm: centre x (hi, lo), centre y (hi, lo), width, height, pixel size, scale, cycle 1/distance, pixels per
// row, first row, pixels in this pass, steps. Escape, cycle check and colour follow `fractal` in draw.rs.
const MAIN: &str = "
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  zero = u64(kv[1]);
  let nx = u32(prm[9]);
  if (gid.x >= u32(prm[11])) { return; }
  let i = gid.x % nx; let j = u32(prm[10]) + gid.x / nx;
  let p = prm[6]; let scale = prm[7]; let inv = prm[8]; let n = u32(prm[12]);
  let x = ofs(vec_at(0u), (f64(i) * p + p / f64(2) - prm[4] / f64(2)) / scale);
  let y = ofs(vec_at(2u), -((f64(j) * p + p / f64(2) - prm[5] / f64(2)) / scale));
  var u = x; var v = y; var su = x; var sv = y; var res = 255u;
  for (var s = 0u; s < n; s++) {
    let z = fstep(u, v, x, y);
    u = z[0]; v = z[1];
    let r2 = hi(u) * hi(u) + hi(v) * hi(v);
    if (!(r2 <= f64(256))) {
      var lr = 0.0; // NaN (escaped badly) counts as escaping now, like on the CPU
      if (r2 > f64(256)) { lr = max(log(0.25 * log(f32(min(r2, f64(1e30))))), 0.0); }
      let sm = max(f32(s) + 2.0 - lr / 0.6931472, 0.0);
      let t = log(1.0 + sm) / log(1.0 + f32(n));
      res = u32(floor(clamp(t * t * 254.0, 0.0, 254.0) + 0.5));
      break;
    }
    let du = dif(u, su) * inv; let dv = dif(v, sv) * inv;
    if (du * du + dv * dv < f64(1)) { break; }
    if (((s + 1u) & s) == 0u) { su = u; sv = v; }
  }
  img[j * nx + i] = res;
}
";

/// straight-line WGSL from the stack program: every value becomes a `let`
struct Gen<'a> {
    funcs: &'a [Option<Func>],
    defs: &'a [DD],
    consts: Vec<DD>, // read through k(i); 0: one, 1: zero, 2: one half
    src: String,
    n: usize,
}

impl Gen<'_> {
    fn emit(&mut self, e: String) -> String {
        self.n += 1;
        self.src += &format!("  let t{} = {e};\n", self.n);
        format!("t{}", self.n)
    }

    fn konst(&mut self, v: DD) -> String {
        self.consts.push(v);
        format!("k({}u)", self.consts.len() - 1)
    }

    fn cmul(&mut self, (ar, ai): (String, String), (br, bi): (String, String)) -> (String, String) {
        (self.emit(format!("sub(mul({ar}, {br}), mul({ai}, {bi}))")), self.emit(format!("add(mul({ar}, {bi}), mul({ai}, {br}))")))
    }

    fn cdiv(&mut self, (ar, ai): (String, String), (br, bi): (String, String)) -> (String, String) {
        let d = self.emit(format!("add(mul({br}, {br}), mul({bi}, {bi}))"));
        (self.emit(format!("dvd(add(mul({ar}, {br}), mul({ai}, {bi})), {d})")), self.emit(format!("dvd(sub(mul({ai}, {br}), mul({ar}, {bi})), {d})")))
    }

    /// the stack after running `prog` with these arguments, or None when the card can't do one of its steps
    fn prog(&mut self, prog: &[Op], args: &[String], depth: u32) -> Option<Vec<String>> {
        let mut st: Vec<String> = vec![];
        for op in prog {
            let e = match op {
                Op::K(v) => self.konst(v.dd),
                Op::X => "x".into(),
                Op::Y => "y".into(),
                Op::Arg(i) => args.get(*i as usize)?.clone(),
                Op::Def(i) => self.konst(*self.defs.get(*i as usize)?),
                Op::Call(f, n) if depth < 10 => {
                    let a = st.split_off(st.len().checked_sub(*n as usize)?);
                    let func = self.funcs.get(*f as usize)?.as_ref()?;
                    self.prog(&func.prog, &a, depth + 1)?.pop()?
                }
                Op::F1(F1::Abs) => format!("absr({})", st.pop()?),
                Op::F1(F1::Sqrt) => format!("sq({})", st.pop()?),
                Op::Neg => format!("neg({})", st.pop()?),
                Op::PowI(k) => {
                    let a = st.pop()?;
                    let (mut acc, mut base, mut e) = (None::<String>, a, k.unsigned_abs());
                    while e > 0 {
                        if e & 1 == 1 {
                            acc = Some(match acc {
                                Some(r) => self.emit(format!("mul({r}, {base})")),
                                None => base.clone(),
                            });
                        }
                        e >>= 1;
                        if e > 0 {
                            base = self.emit(format!("mul({base}, {base})"));
                        }
                    }
                    let r = acc.unwrap_or_else(|| "k(0u)".into());
                    if *k < 0 { format!("dvd(k(0u), {r})") } else { r }
                }
                Op::Add | Op::Sub | Op::Mul | Op::Div | Op::Hypot => {
                    let (b, a) = (st.pop()?, st.pop()?);
                    match op {
                        Op::Add => format!("add({a}, {b})"),
                        Op::Sub => format!("sub({a}, {b})"),
                        Op::Mul => format!("mul({a}, {b})"),
                        Op::Div => format!("dvd({a}, {b})"),
                        _ => format!("sq(add(mul({a}, {a}), mul({b}, {b})))"),
                    }
                }
                Op::CAdd | Op::CSub | Op::CMul | Op::CDiv => {
                    let (bi, br, ai, ar) = (st.pop()?, st.pop()?, st.pop()?, st.pop()?);
                    let (r, i) = match op {
                        Op::CAdd => (format!("add({ar}, {br})"), format!("add({ai}, {bi})")),
                        Op::CSub => (format!("sub({ar}, {br})"), format!("sub({ai}, {bi})")),
                        Op::CMul => self.cmul((ar, ai), (br, bi)),
                        _ => self.cdiv((ar, ai), (br, bi)),
                    };
                    st.push(self.emit(r));
                    self.emit(i)
                }
                Op::CPowI(k) => {
                    let (i, r) = (st.pop()?, st.pop()?);
                    let (mut acc, mut base, mut e) = (None, (r, i), k.unsigned_abs());
                    while e > 0 {
                        if e & 1 == 1 {
                            acc = Some(match acc {
                                Some(a) => self.cmul(a, base.clone()),
                                None => base.clone(),
                            });
                        }
                        e >>= 1;
                        if e > 0 {
                            base = self.cmul(base.clone(), base);
                        }
                    }
                    let one = ("k(0u)".to_string(), "k(1u)".to_string());
                    let (r, i) = acc.unwrap_or(one.clone());
                    let (r, i) = if *k < 0 { self.cdiv(one, (r, i)) } else { (r, i) };
                    st.push(r);
                    i
                }
                Op::C1(f) => {
                    let (b, a) = (st.pop()?, st.pop()?);
                    let (r, i) = match f {
                        CF::Neg => (format!("neg({a})"), format!("neg({b})")),
                        CF::Conj => (a, format!("neg({b})")),
                        CF::Re => (a, "k(1u)".into()),
                        CF::Im => (b, "k(1u)".into()),
                        CF::Abs => (format!("sq(add(mul({a}, {a}), mul({b}, {b})))"), "k(1u)".into()),
                        CF::Sqrt => {
                            // principal root, im takes the sign of b (as in vm.rs)
                            let r = self.emit(format!("sq(add(mul({a}, {a}), mul({b}, {b})))"));
                            let im = self.emit(format!("sq(mul(sub({r}, {a}), k(2u)))"));
                            (format!("sq(mul(add({r}, {a}), k(2u)))"), format!("select({im}, neg({im}), lt0({b}))"))
                        }
                        _ => return None,
                    };
                    st.push(self.emit(r));
                    self.emit(i)
                }
                _ => return None,
            };
            st.push(self.emit(e));
        }
        Some(st)
    }
}

impl Gpu {
    fn pipeline(&self, src: &str) -> Option<wgpu::ComputePipeline> {
        if let Some(p) = self.pipes.lock().unwrap().get(src) {
            return p.clone();
        }
        let scopes = [wgpu::ErrorFilter::Validation, wgpu::ErrorFilter::Internal].map(|f| self.device.push_error_scope(f));
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(src.into()) });
        let desc = wgpu::ComputePipelineDescriptor { label: None, layout: Some(&self.pipe_layout), module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None };
        let pipe = self.device.create_compute_pipeline(&desc);
        let mut ok = true;
        for s in scopes.into_iter().rev() {
            if let Some(e) = pollster::block_on(s.pop()) {
                eprintln!("the graphics card refused a fractal shader, using the CPU: {e}");
                ok = false;
            }
        }
        let pipe = ok.then_some(pipe);
        let mut pipes = self.pipes.lock().unwrap();
        if pipes.len() > 64 {
            pipes.clear();
        }
        pipes.insert(src.into(), pipe.clone());
        pipe
    }

    fn wait(&self) -> Option<()> {
        self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) }).map_err(|e| eprintln!("graphics card: {e}")).ok().map(|_| ())
    }
}

/// the same picture as `fractal` in draw.rs; `dd` picks double-double over f64
#[allow(clippy::too_many_arguments)]
pub fn fractal(step: &[Op], funcs: &[Option<Func>], defs: &[DD], view: &View, res: usize, n: usize, dd: bool, stale: &(dyn Fn() -> bool + Sync)) -> Option<Part> {
    let gpu = GPU.as_ref()?;
    let mut g = Gen { funcs, defs, consts: vec![DD::ONE, DD::ZERO, DD::new(0.5)], src: String::new(), n: 0 };
    let st = g.prog(step, &["u".into(), "v".into()], 0)?;
    let [.., u, v] = &st[..] else { return None };
    let src = format!(
        "@group(0) @binding(0) var<storage, read> prm: array<f64>;\n@group(0) @binding(1) var<storage, read> kv: array<f64>;\n\
         @group(0) @binding(2) var<storage, read_write> img: array<u32>;\nvar<private> zero: u64;\n{}\nfn vec_at(i: u32) -> R {{ {} }}\n\
         fn fstep(u: R, v: R, x: R, y: R) -> array<R, 2> {{\n{}  return array<R, 2>({u}, {v});\n}}\n{MAIN}",
        if dd { DD_OPS } else { F64_OPS },
        if dd { "return vec2<f64>(prm[i], prm[i + 1u]);" } else { "return prm[i];" },
        g.src
    );
    let pipe = gpu.pipeline(&src)?;
    let (dev, px) = (&gpu.device, res as f64);
    // any mistake the card reports below sends the picture back to the CPU instead of showing garbage
    let scope = dev.push_error_scope(wgpu::ErrorFilter::Validation);
    let (nx, ny) = ((view.w / px).ceil() as usize, (view.h / px).ceil() as usize);
    let bytes = |v: &[f64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let kv: Vec<f64> = g.consts.iter().flat_map(|d| if dd { vec![d.hi, d.lo] } else { vec![d.hi] }).collect();
    let kv = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: &bytes(&kv), usage: wgpu::BufferUsages::STORAGE });
    let buffer = |size: usize, usage| dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: size as u64, usage, mapped_at_creation: false });
    let prm = buffer(13 * 8, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
    let out = buffer(nx * ny * 4, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let read = buffer(nx * ny * 4, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let entries = [&prm, &kv, &out].map(|b| b.as_entire_binding());
    let entries: Vec<_> = entries.into_iter().enumerate().map(|(i, resource)| wgpu::BindGroupEntry { binding: i as u32, resource }).collect();
    let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &gpu.layout, entries: &entries });
    let (cx, cy) = (parse_dd(&view.cx), parse_dd(&view.cy));
    // a band of rows per pass, sized to take ~40 ms: long enough to keep the card busy, short enough to give
    // up soon on a stale view and not to stall the desktop, which shares the card
    let max_rows = (65535 * 64 / nx).max(1);
    let (mut j0, mut rows) = (0, (4096 / nx).clamp(1, max_rows)); // small first: a slow pass must not freeze the screen
    while j0 < ny && !stale() {
        let rows_now = rows.min(ny - j0);
        let p = [cx.hi, cx.lo, cy.hi, cy.lo, view.w, view.h, px, view.scale, cycle_inv(view.scale), nx as f64, j0 as f64, (rows_now * nx) as f64, n as f64];
        gpu.queue.write_buffer(&prm, 0, &bytes(&p));
        let t = Instant::now();
        let mut enc = dev.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups((rows_now * nx).div_ceil(64) as u32, 1, 1);
        }
        gpu.queue.submit([enc.finish()]);
        gpu.wait()?;
        j0 += rows_now;
        let ms = t.elapsed().as_secs_f64() * 1e3;
        rows = ((rows as f64 * (40.0 / ms.max(0.5)).clamp(0.25, 4.0)) as usize).clamp(1, max_rows);
    }
    let mut enc = dev.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(&out, 0, &read, 0, (nx * ny * 4) as u64);
    gpu.queue.submit([enc.finish()]);
    read.map_async(wgpu::MapMode::Read, .., |_| {});
    gpu.wait()?;
    if let Some(e) = pollster::block_on(scope.pop()) {
        eprintln!("graphics card: {e}; using the CPU");
        return None;
    }
    let a = read.get_mapped_range(..).ok()?.chunks_exact(4).map(|c| c[0]).collect();
    Some(Part::Img { w: nx, h: ny, p: res, a, fill: true })
}
