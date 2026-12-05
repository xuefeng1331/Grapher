//! Text to bytecode. Reads math-style input (2x, a sin(bx), x², √x, |x|, π, θ), decides what each row is
//! (y = …, x = …, r = …, (…, …), region, slider, constant, function, fractal) and
//! reports unknown names so the page can offer sliders for them. Also differentiates y = f(x) rows exactly
//! (the f′ overlay) and writes them out for sympy (the variation table).
use crate::num::{named, Lit, F1};
use crate::vm::{Func, Lp, Op, Prog, CF};
use std::collections::HashMap;

/// keeps every tree walk (parse, compile, f′) shallow enough for the request thread's stack
const MAX_TOKENS: usize = 1000;
/// formula nodes that f′ and the sympy text may visit: inlined functions that use each other twice per
/// level grow exponentially
const BUDGET: usize = 200_000;

/// plot variables; "t" is only special inside ( , )
const RESERVED: [&str; 4] = ["x", "y", "r", "theta"];
const BUILTIN_NAMES: [&str; 37] = [
    "sin", "cos", "tan", "sec", "csc", "cot", "asin", "acos", "atan", "arcsin", "arccos", "arctan", "sinh",
    "cosh", "tanh", "asinh", "acosh", "atanh", "sqrt", "cbrt", "exp", "ln", "log", "log10", "log2", "abs",
    "floor", "ceil", "round", "sign", "atan2", "hypot", "mod", "min", "max", "arcsinh", "arccosh",
];

/// written by the page's math editor: sum(k², k, 1, n), prod(…), integral(f, t, a, b), deriv(f, x), nroot(x, n)
const SPECIAL: [&str; 5] = ["sum", "prod", "integral", "deriv", "nroot"];

fn loop_kind(f: &str) -> Option<Lp> {
    Some(match f {
        "sum" => Lp::Sum,
        "prod" => Lp::Prod,
        "integral" => Lp::Integral,
        _ => return None,
    })
}

fn constant(n: &str) -> Option<Lit> {
    named(n).map(|_| Lit::text(n))
}

enum Builtin {
    One(F1),
    Two(Op),
    Many(bool),
}

fn builtin(n: &str) -> Option<Builtin> {
    use F1::*;
    Some(Builtin::One(match n {
        "sin" => Sin,
        "cos" => Cos,
        "tan" => Tan,
        "sec" => Sec,
        "csc" => Csc,
        "cot" => Cot,
        "asin" | "arcsin" => Asin,
        "acos" | "arccos" => Acos,
        "atan" | "arctan" => Atan,
        "sinh" => Sinh,
        "cosh" => Cosh,
        "tanh" => Tanh,
        "asinh" | "arcsinh" => Asinh,
        "acosh" | "arccosh" => Acosh,
        "atanh" => Atanh,
        "sqrt" => Sqrt,
        "cbrt" => Cbrt,
        "exp" => Exp,
        "ln" => Ln,
        "log" | "log10" => Log10,
        "log2" => Log2,
        "abs" => Abs,
        "floor" => Floor,
        "ceil" => Ceil,
        "round" => Round,
        "sign" => Sign,
        "atan2" => return Some(Builtin::Two(Op::Atan2)),
        "hypot" => return Some(Builtin::Two(Op::Hypot)),
        "mod" => return Some(Builtin::Two(Op::Mod)),
        "min" => return Some(Builtin::Many(false)),
        "max" => return Some(Builtin::Many(true)),
        _ => return None,
    }))
}

// ---------- syntax ----------

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cmp {
    Eq,
    Lt,
    Le,
    Gt,
    Ge,
    To, // -> : one step of an escape-time fractal
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(String),
    Id(String),
    Sym(char),
    Cmp(Cmp),
    Sup(i32),
}

#[derive(Clone, Debug)]
pub enum Node {
    Num(Lit),
    Name(String),
    Call(String, Vec<Node>),
    Neg(Box<Node>),
    Bin(char, Box<Node>, Box<Node>),
    Tuple(Vec<Node>),
}

pub struct Top {
    sides: Vec<Node>,
    ops: Vec<Cmp>,
}

fn sup_digit(c: char) -> Option<i32> {
    "⁰¹²³⁴⁵⁶⁷⁸⁹".chars().position(|d| d == c).map(|k| k as i32)
}

fn lex(s: &str) -> Result<Vec<Tok>, String> {
    let cs: Vec<char> = s.chars().collect();
    let digit = |i: usize| cs.get(i).is_some_and(|c| c.is_ascii_digit());
    let greek = |c: char| match c {
        'π' => Some("pi"),
        'θ' => Some("theta"),
        'τ' => Some("tau"),
        'φ' => Some("phi"),
        _ => None,
    };
    let (mut out, mut i) = (vec![], 0);
    while i < cs.len() {
        let c = cs[i];
        if c.is_whitespace() {
            i += 1;
        } else if c.is_ascii_digit() || (c == '.' && digit(i + 1)) {
            let st = i;
            while digit(i) {
                i += 1;
            }
            if cs.get(i) == Some(&'.') {
                i += 1;
                while digit(i) {
                    i += 1;
                }
            }
            // an exponent only when digits follow: 2e3 and 1e-5, but 2e is 2·e
            if matches!(cs.get(i), Some('e' | 'E')) {
                let j = if matches!(cs.get(i + 1), Some('+' | '-')) { i + 2 } else { i + 1 };
                if digit(j) {
                    i = j;
                    while digit(i) {
                        i += 1;
                    }
                }
            }
            out.push(Tok::Num(cs[st..i].iter().collect()));
        } else if c == '⁻' || sup_digit(c).is_some() {
            // x², x¹⁰, x⁻¹
            i += (c == '⁻') as usize;
            let st = i;
            let mut k = 0i32;
            while let Some(d) = cs.get(i).copied().and_then(sup_digit) {
                k = k.saturating_mul(10).saturating_add(d);
                i += 1;
            }
            if i == st {
                return Err("⁻ needs a superscript number after it, like x⁻¹".into());
            }
            out.push(Tok::Sup(if c == '⁻' { -k } else { k }));
        } else if let Some(g) = greek(c) {
            out.push(Tok::Id(g.into()));
            i += 1;
        } else if c.is_alphabetic() || c == '_' {
            let st = i;
            while i < cs.len() && (cs[i].is_alphabetic() || cs[i].is_ascii_digit() || cs[i] == '_') && greek(cs[i]).is_none() {
                i += 1;
            }
            let mut name: String = cs[st..i].iter().collect();
            // f′(x), f″(x): a function's derivatives
            while let Some(p @ ('\'' | '′' | '″')) = cs.get(i) {
                name.push_str(if *p == '″' { "''" } else { "'" });
                i += 1;
            }
            out.push(Tok::Id(name));
        } else {
            i += 1;
            let next = cs.get(i).copied();
            let eq = next == Some('=');
            out.push(match c {
                '<' | '>' | '=' => {
                    if eq {
                        i += 1;
                    }
                    Tok::Cmp(match (c, eq) {
                        ('<', false) => Cmp::Lt,
                        ('<', true) => Cmp::Le,
                        ('>', false) => Cmp::Gt,
                        ('>', true) => Cmp::Ge,
                        _ => Cmp::Eq,
                    })
                }
                '≤' => Tok::Cmp(Cmp::Le),
                '-' if next == Some('>') => {
                    i += 1;
                    Tok::Cmp(Cmp::To)
                }
                '→' => Tok::Cmp(Cmp::To),
                '≥' => Tok::Cmp(Cmp::Ge),
                '*' if next == Some('*') => {
                    i += 1;
                    Tok::Sym('^')
                }
                '+' | '-' | '*' | '/' | '^' | '%' | '(' | ')' | ',' | '|' | '√' | '∛' => Tok::Sym(c),
                '−' => Tok::Sym('-'),
                '·' | '×' => Tok::Sym('*'),
                '÷' => Tok::Sym('/'),
                '!' if eq => return Err("≠ isn’t supported".into()),
                '⬚' => return Err("fill in the empty boxes".into()),
                _ => return Err(format!("can’t read “{c}”")),
            });
        }
    }
    Ok(out)
}

struct Parser {
    t: Vec<Tok>,
    i: usize,
    abs: u32, // inside |…|, a bar closes instead of opening
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.t.get(self.i)
    }

    fn eat(&mut self, c: char) -> bool {
        let hit = self.peek() == Some(&Tok::Sym(c));
        self.i += hit as usize;
        hit
    }

    fn top(&mut self) -> Option<Top> {
        let (mut sides, mut ops) = (vec![self.expr()?], vec![]);
        while let Some(Tok::Cmp(c)) = self.peek() {
            ops.push(*c);
            self.i += 1;
            sides.push(self.expr()?);
        }
        (self.i == self.t.len()).then_some(Top { sides, ops })
    }

    fn expr(&mut self) -> Option<Node> {
        let mut l = self.term()?;
        loop {
            let op = if self.eat('+') { '+' } else if self.eat('-') { '-' } else { return Some(l) };
            l = Node::Bin(op, l.into(), self.term()?.into());
        }
    }

    fn term(&mut self) -> Option<Node> {
        let mut l = self.unary()?;
        loop {
            l = match self.peek() {
                Some(Tok::Sym(c @ ('*' | '/' | '%'))) => {
                    let c = *c;
                    self.i += 1;
                    Node::Bin(c, l.into(), self.unary()?.into())
                }
                // implicit multiplication: 2x, a sin(x), (x+1)(x-1), 2|x|
                Some(Tok::Num(_) | Tok::Id(_) | Tok::Sym('(' | '√' | '∛')) => Node::Bin('*', l.into(), self.power()?.into()),
                Some(Tok::Sym('|')) if self.abs == 0 => Node::Bin('*', l.into(), self.power()?.into()),
                _ => return Some(l),
            };
        }
    }

    fn unary(&mut self) -> Option<Node> {
        if self.eat('-') {
            Some(Node::Neg(self.unary()?.into()))
        } else if self.eat('+') {
            self.unary()
        } else {
            self.power()
        }
    }

    fn power(&mut self) -> Option<Node> {
        let mut b = self.primary()?;
        while let Some(Tok::Sup(k)) = self.peek() {
            b = Node::Bin('^', b.into(), Node::Num(Lit::exact(*k as f64)).into());
            self.i += 1;
        }
        if self.eat('^') {
            return Some(Node::Bin('^', b.into(), self.unary()?.into()));
        }
        Some(b)
    }

    fn primary(&mut self) -> Option<Node> {
        let tok = self.peek()?.clone();
        self.i += 1;
        match tok {
            Tok::Num(s) => Some(Node::Num(Lit::text(&s))),
            Tok::Id(n) if self.eat('(') => Some(Node::Call(n, self.list()?)),
            Tok::Id(n) => Some(Node::Name(n)),
            Tok::Sym('(') => {
                let mut a = self.list()?;
                Some(if a.len() == 1 { a.pop()? } else { Node::Tuple(a) })
            }
            // √2, √x, √(x + 1): the root takes the next number, name or bracket; √x² is (√x)²
            Tok::Sym(r @ ('√' | '∛')) => Some(Node::Call((if r == '√' { "sqrt" } else { "cbrt" }).into(), vec![self.primary()?])),
            Tok::Sym('|') => {
                self.abs += 1;
                let e = self.expr()?;
                self.abs -= 1;
                self.eat('|').then(|| Node::Call("abs".into(), vec![e]))
            }
            _ => None,
        }
    }

    /// `a, b, …)` after an opening bracket
    fn list(&mut self) -> Option<Vec<Node>> {
        let outer = std::mem::replace(&mut self.abs, 0);
        let mut v = vec![self.expr()?];
        while self.eat(',') {
            v.push(self.expr()?);
        }
        self.abs = outer;
        self.eat(')').then_some(v)
    }
}

fn parse(s: &str) -> Result<Option<Top>, String> {
    let t = lex(s)?;
    if t.is_empty() {
        return Ok(None);
    }
    if t.len() > MAX_TOKENS {
        return Err("this formula is too long".into());
    }
    Parser { t, i: 0, abs: 0 }.top().map(Some).ok_or_else(|| "can’t read this yet".into())
}

// ---------- meaning ----------

pub enum Kind {
    Empty,
    Err(String, Vec<String>),
    Fx(Prog),
    Fy(Prog),
    Polar(Prog),
    Param(Prog, Prog),
    Point(Prog, Prog),
    Implicit(Prog),
    Region { cond: Prog, bounds: Vec<Prog>, strict: bool },
    Slider(String, Lit),
    Const(String, Prog),
    Func(String, usize, Prog, Option<Prog>),
    Value(Prog),
    Fractal(Prog), // one step: leaves the next (u, v) on the stack
}

pub enum Def {
    Slider(Lit),
    Expr(Prog),
    Bad,
}

pub struct Compiled {
    pub items: Vec<Kind>,
    pub derivs: Vec<Option<Prog>>, // f′ of each y = f(x) row
    pub funcs: Vec<Option<Func>>,
    pub defs: Vec<Def>,
}

fn definable(n: &str) -> bool {
    !RESERVED.contains(&n) && builtin(n).is_none() && constant(n).is_none() && !SPECIAL.contains(&n) && !n.contains('\'')
}

fn is_def(f: &str, args: &[Node]) -> bool {
    definable(f) && args.iter().all(|a| matches!(a, Node::Name(_)))
}

/// the letters of an undefined multi-letter name: "pix" is pi·x (not p·i·x), "sinx" is a missing bracket
fn pieces(n: &str) -> Result<Vec<&str>, String> {
    if let Some(f) = BUILTIN_NAMES.iter().filter(|f| n.starts_with(**f)).max_by_key(|f| f.len()) {
        return Err(format!("{f} needs brackets, like {f}(x)"));
    }
    let (mut out, mut rest) = (vec![], n);
    while let Some(ch) = rest.chars().next() {
        let len = ["theta", "tau", "phi", "pi"].iter().find(|p| rest.starts_with(**p)).map_or(ch.len_utf8(), |p| p.len());
        out.push(&rest[..len]);
        rest = &rest[len..];
    }
    Ok(out)
}

fn is_reserved(n: &Node) -> bool {
    matches!(n, Node::Name(v) if RESERVED.contains(&v.as_str()))
}

type Local<'a> = [(&'a str, Op)];

/// what the "a = …" and "f(x) = …" rows define: table slots for the bytecode, and their syntax trees for
/// f′ and sympy, which work on formulas rather than on bytecode
#[derive(Default)]
struct Tables {
    defs: HashMap<String, u32>,
    funcs: HashMap<String, (u32, usize)>,
    dnodes: HashMap<String, Node>,
    fnodes: HashMap<String, (Vec<String>, Node)>,
}

struct Ctx<'a> {
    defs: &'a HashMap<String, u32>,
    funcs: &'a HashMap<String, (u32, usize)>,
    dnodes: &'a HashMap<String, Node>,
    fnodes: &'a HashMap<String, (Vec<String>, Node)>,
    missing: Vec<String>,
    budget: std::cell::Cell<usize>,
}

impl Ctx<'_> {
    fn spend(&self) -> Result<(), String> {
        let b = self.budget.get();
        self.budget.set(b.saturating_sub(1));
        if b == 0 { Err("too big to work out exactly (do the definitions use each other?)".into()) } else { Ok(()) }
    }

    /// a multi-letter name nobody defined is a product of letters: "xy" is x·y
    fn splits(&self, n: &str) -> bool {
        n.chars().count() > 1 && n.chars().all(char::is_alphabetic) && !self.defs.contains_key(n) && constant(n).is_none()
    }

    fn uses(&self, e: &Node, v: &str) -> bool {
        match e {
            Node::Name(n) => n == v || (self.splits(n) && n.contains(v)),
            // Σ, Π, ∫ bind their counting letter: in sum(k², k, 1, n), k isn't used from outside
            Node::Call(f, a) if loop_kind(f).is_some() && a.len() == 4 => {
                self.uses(&a[2], v) || self.uses(&a[3], v) || (!matches!(&a[1], Node::Name(b) if b == v) && self.uses(&a[0], v))
            }
            Node::Call(f, a) => f == v || a.iter().any(|a| self.uses(a, v)),
            Node::Tuple(a) => a.iter().any(|a| self.uses(a, v)),
            Node::Neg(a) => self.uses(a, v),
            Node::Bin(_, a, b) => self.uses(a, v) || self.uses(b, v),
            Node::Num(_) => false,
        }
    }

    fn ex(&mut self, e: &Node, local: &Local) -> Result<Prog, String> {
        let mut out = vec![];
        self.node(e, local, &mut out)?;
        Ok(out)
    }

    fn node(&mut self, e: &Node, local: &Local, out: &mut Prog) -> Result<(), String> {
        match e {
            Node::Num(v) => out.push(Op::K(v.clone())),
            Node::Name(n) => self.name(n, local, out)?,
            Node::Neg(a) => {
                self.node(a, local, out)?;
                out.push(Op::Neg);
            }
            Node::Bin('^', a, b) => {
                self.node(a, local, out)?;
                match **b {
                    Node::Num(ref k) if k.dd.lo == 0.0 && k.dd.hi.fract() == 0.0 && k.dd.hi.abs() <= 64.0 => out.push(Op::PowI(k.dd.hi as i32)),
                    _ => {
                        self.node(b, local, out)?;
                        out.push(Op::Pow);
                    }
                }
            }
            Node::Bin(op, a, b) => {
                self.node(a, local, out)?;
                self.node(b, local, out)?;
                out.push(match op {
                    '+' => Op::Add,
                    '-' => Op::Sub,
                    '*' => Op::Mul,
                    '/' => Op::Div,
                    _ => Op::Mod,
                });
            }
            Node::Call(f, args) => {
                let arity = |n: usize, want: &str| format!("{f} takes {want} argument{}", if n == 1 { "" } else { "s" });
                if let Some(plain) = self.sugar(f, args) {
                    return self.node(&plain?, local, out);
                }
                if let Some(kind) = loop_kind(f) {
                    let [body, Node::Name(v), lo, hi] = &args[..] else { return Err(arity(4, "4")) };
                    if builtin(v).is_some() || constant(v).is_some() {
                        return Err(format!("{v} can’t be the counting letter"));
                    }
                    self.node(lo, local, out)?;
                    self.node(hi, local, out)?;
                    let j = local.iter().filter(|(_, op)| matches!(op, Op::Var(_))).count();
                    if j >= 8 {
                        return Err("too many Σ, Π or ∫ inside each other".into());
                    }
                    let mut inner = vec![(v.as_str(), Op::Var(j as u8))];
                    inner.extend(local.iter().cloned());
                    let body = self.ex(body, &inner)?;
                    out.push(Op::Loop(kind, body));
                    return Ok(());
                }
                if let Some(&(i, n)) = self.funcs.get(f) {
                    if args.len() != n {
                        return Err(arity(n, &n.to_string()));
                    }
                    for a in args {
                        self.node(a, local, out)?;
                    }
                    out.push(Op::Call(i, n as u8));
                } else if let Some(b) = builtin(f) {
                    let n = args.len();
                    match &b {
                        Builtin::One(_) if n != 1 => return Err(arity(1, "1")),
                        Builtin::Two(_) if n != 2 => return Err(arity(2, "2")),
                        Builtin::Many(_) if n > 255 => return Err(format!("{f} takes at most 255 arguments")),
                        _ => {}
                    }
                    for a in args {
                        self.node(a, local, out)?;
                    }
                    out.push(match b {
                        Builtin::One(f) => Op::F1(f),
                        Builtin::Two(op) => op,
                        Builtin::Many(true) => Op::Max(n as u8),
                        Builtin::Many(false) => Op::Min(n as u8),
                    });
                } else if args.len() == 1 {
                    // a(x+1) means a·(x+1)
                    self.name(f, local, out)?;
                    self.node(&args[0], local, out)?;
                    out.push(Op::Mul);
                } else {
                    return Err(format!("unknown function {f}"));
                }
            }
            Node::Tuple(_) => return Err("can’t use (…, …) here".into()),
        }
        Ok(())
    }

    fn name(&mut self, n: &str, local: &Local, out: &mut Prog) -> Result<(), String> {
        if let Some((_, op)) = local.iter().find(|(k, _)| *k == n) {
            out.push(op.clone());
        } else if let Some(v) = constant(n) {
            out.push(Op::K(v));
        } else if let Some(&i) = self.defs.get(n) {
            out.push(Op::Def(i));
        } else if builtin(n).is_some() || self.funcs.contains_key(n) {
            return Err(format!("{n} needs brackets, like {n}(x)"));
        } else if RESERVED.contains(&n) {
            return Err(format!("{n} can’t be used here"));
        } else if self.splits(n) {
            for (k, p) in pieces(n)?.into_iter().enumerate() {
                self.name(p, local, out)?;
                if k > 0 {
                    out.push(Op::Mul);
                }
            }
        } else {
            if !self.missing.iter().any(|m| m == n) {
                self.missing.push(n.to_string());
            }
            out.push(Op::K(Lit::exact(0.0)));
        }
        Ok(())
    }

    /// complex expression for `z -> …` rows, leaving (re, im) on the stack: z is the moving point, c = x + iy
    /// the pixel, i the imaginary unit; parts that use none of them compile as plain real numbers
    fn cx(&mut self, e: &Node, z: &str, out: &mut Prog) -> Result<(), String> {
        if !(self.uses(e, z) || self.uses(e, "i") || self.uses(e, "c")) {
            self.node(e, &[("x", Op::X), ("y", Op::Y)], out)?;
            out.push(Op::K(Lit::exact(0.0)));
            return Ok(());
        }
        match e {
            Node::Name(n) if n == z => out.extend([Op::Arg(0), Op::Arg(1)]),
            Node::Name(n) if n == "i" => out.extend([Op::K(Lit::exact(0.0)), Op::K(Lit::exact(1.0))]),
            Node::Name(n) if n == "c" => out.extend([Op::X, Op::Y]),
            Node::Name(n) => {
                for (k, p) in pieces(n)?.into_iter().enumerate() {
                    self.cx(&Node::Name(p.into()), z, out)?; // "ci" is c·i
                    if k > 0 {
                        out.push(Op::CMul);
                    }
                }
            }
            Node::Neg(a) => {
                self.cx(a, z, out)?;
                out.push(Op::C1(CF::Neg));
            }
            Node::Bin('^', a, b) => {
                self.cx(a, z, out)?;
                match **b {
                    Node::Num(ref k) if k.dd.lo == 0.0 && k.dd.hi.fract() == 0.0 && k.dd.hi.abs() <= 64.0 => out.push(Op::CPowI(k.dd.hi as i32)),
                    _ => {
                        // a^b = exp(b ln a)
                        out.push(Op::C1(CF::Ln));
                        self.cx(b, z, out)?;
                        out.extend([Op::CMul, Op::C1(CF::Exp)]);
                    }
                }
            }
            Node::Bin(op @ ('+' | '-' | '*' | '/'), a, b) => {
                self.cx(a, z, out)?;
                self.cx(b, z, out)?;
                out.push(match op {
                    '+' => Op::CAdd,
                    '-' => Op::CSub,
                    '*' => Op::CMul,
                    _ => Op::CDiv,
                });
            }
            Node::Bin(..) => return Err("% doesn’t work on complex numbers".into()),
            Node::Call(f, args) => {
                let func = match f.as_str() {
                    "re" => CF::Re,
                    "im" => CF::Im,
                    "conj" => CF::Conj,
                    "abs" => CF::Abs,
                    "arg" => CF::Arg,
                    "exp" => CF::Exp,
                    "ln" => CF::Ln,
                    "sqrt" => CF::Sqrt,
                    "sin" => CF::Sin,
                    "cos" => CF::Cos,
                    _ if builtin(f).is_some() || self.funcs.contains_key(f) => {
                        return Err(format!("{f} only works on real numbers; complex ones: re im conj abs arg exp ln sqrt sin cos"));
                    }
                    _ if args.len() == 1 => {
                        // a(z + 1) means a·(z + 1)
                        self.cx(&Node::Name(f.clone()), z, out)?;
                        self.cx(&args[0], z, out)?;
                        out.push(Op::CMul);
                        return Ok(());
                    }
                    _ => return Err(format!("unknown function {f}")),
                };
                let [a] = &args[..] else { return Err(format!("{f} takes 1 argument")) };
                self.cx(a, z, out)?;
                out.push(Op::C1(func));
            }
            Node::Num(_) | Node::Tuple(_) => return Err("can’t use (…, …) here".into()),
        }
        Ok(())
    }

    fn item(&mut self, t: &Top) -> Result<Kind, String> {
        let xy = [("x", Op::X), ("y", Op::Y)];
        if t.ops.is_empty() {
            let e = &t.sides[0];
            if let Node::Tuple(el) = e {
                let [a, b] = &el[..] else { return Err("a point needs 2 coordinates".into()) };
                return Ok(if self.uses(e, "t") && !self.defs.contains_key("t") {
                    let tl = [("t", Op::T)];
                    Kind::Param(self.ex(a, &tl)?, self.ex(b, &tl)?)
                } else {
                    Kind::Point(self.ex(a, &[])?, self.ex(b, &[])?)
                });
            }
            if self.uses(e, "y") {
                return Err("add “= …” to make it an equation".into());
            }
            return Ok(if self.uses(e, "x") { Kind::Fx(self.ex(e, &xy[..1])?) } else { Kind::Value(self.ex(e, &[])?) });
        }
        if t.ops == [Cmp::Eq] {
            let (mut l, mut r) = (&t.sides[0], &t.sides[1]);
            if is_reserved(r) && !is_reserved(l) {
                std::mem::swap(&mut l, &mut r); // sin(x) = y  ->  y = sin(x)
            }
            if let Node::Name(v) = l {
                match v.as_str() {
                    "y" if !self.uses(r, "y") => return Ok(Kind::Fx(self.ex(r, &xy[..1])?)),
                    "x" if !self.uses(r, "x") => return Ok(Kind::Fy(self.ex(r, &xy[1..])?)),
                    "r" => return Ok(Kind::Polar(self.ex(r, &[("theta", Op::T)])?)),
                    v if !RESERVED.contains(&v) => {
                        if !definable(v) {
                            return Err(format!("{v} is built in, pick another name"));
                        }
                        return Ok(match r {
                            Node::Num(n) => Kind::Slider(v.into(), n.clone()),
                            Node::Neg(n) if matches!(**n, Node::Num(_)) => {
                                let Node::Num(n) = &**n else { unreachable!() };
                                Kind::Slider(v.into(), n.neg())
                            }
                            _ => Kind::Const(v.into(), self.ex(r, &[])?),
                        });
                    }
                    _ => {}
                }
            }
            if let Node::Call(f, a) = l {
                if is_def(f, a) {
                    let params: Vec<(&str, Op)> = a
                        .iter()
                        .enumerate()
                        .map(|(k, p)| (if let Node::Name(n) = p { n.as_str() } else { "" }, Op::Arg(k as u8)))
                        .collect();
                    let body = self.ex(r, &params)?;
                    let plot = (a.len() == 1).then(|| vec![Op::X, Op::Call(self.funcs[f].0, 1)]);
                    return Ok(Kind::Func(f.clone(), a.len(), body, plot));
                }
            }
            let mut p = self.ex(l, &xy)?;
            p.extend(self.ex(r, &xy)?);
            p.push(Op::Sub);
            return Ok(Kind::Implicit(p));
        }
        if t.ops == [Cmp::To] {
            // z -> z^2 + c, or with real pairs (u, v) -> (u^2 - v^2 + x, 2uv + y): every pixel starts at
            // z = (u, v) = (x, y) and repeats the step
            if let Node::Name(z) = &t.sides[0] {
                if !definable(z) || z == "i" || z == "c" {
                    return Err(format!("{z} can’t be the moving point, try z"));
                }
                let mut p = vec![];
                self.cx(&t.sides[1], z, &mut p)?;
                return Ok(Kind::Fractal(p));
            }
            let shape = || "write it like z -> z^2 + c or (u, v) -> (u^2 - v^2 + x, 2uv + y)".to_string();
            let (Node::Tuple(l), Node::Tuple(r)) = (&t.sides[0], &t.sides[1]) else { return Err(shape()) };
            let ([Node::Name(u), Node::Name(v)], [fu, fv]) = (&l[..], &r[..]) else { return Err(shape()) };
            if !definable(u) || !definable(v) || u == v {
                return Err(format!("{u} and {v} must be two new names (not x, y or built-ins)"));
            }
            let local = [(u.as_str(), Op::Arg(0)), (v.as_str(), Op::Arg(1)), ("x", Op::X), ("y", Op::Y)];
            let mut p = self.ex(fu, &local)?;
            p.extend(self.ex(fv, &local)?);
            return Ok(Kind::Fractal(p));
        }
        if t.ops.iter().any(|o| matches!(o, Cmp::Eq | Cmp::To)) {
            return Err("can’t mix = or -> with other signs".into());
        }
        let s = t.sides.iter().map(|e| self.ex(e, &xy)).collect::<Result<Vec<_>, _>>()?;
        let (mut cond, mut bounds) = (vec![], vec![]);
        for (k, op) in t.ops.iter().enumerate() {
            let pair: Prog = s[k].iter().chain(&s[k + 1]).cloned().collect();
            cond.extend(pair.iter().cloned());
            cond.push(match op {
                Cmp::Lt => Op::Lt,
                Cmp::Le => Op::Le,
                Cmp::Gt => Op::Gt,
                _ => Op::Ge,
            });
            if k > 0 {
                cond.push(Op::And);
            }
            bounds.push(pair.into_iter().chain([Op::Sub]).collect());
        }
        Ok(Kind::Region { cond, bounds, strict: t.ops.iter().all(|o| matches!(o, Cmp::Lt | Cmp::Gt)) })
    }
}


// ---------- f′ and sympy ----------

fn k(v: f64) -> Node {
    Node::Num(Lit::exact(v))
}

fn is_k(e: &Node, v: f64) -> bool {
    matches!(e, Node::Num(l) if l.dd.hi == v && l.dd.lo == 0.0)
}

fn small_int(e: &Node) -> Option<f64> {
    match e {
        Node::Num(l) if l.dd.lo == 0.0 && l.dd.hi.fract() == 0.0 && l.dd.hi.abs() < 1e15 => Some(l.dd.hi),
        _ => None,
    }
}

fn call(f: &str, a: Vec<Node>) -> Node {
    Node::Call(f.into(), a)
}

// the product and chain rules spawn lots of 0·… and 1·…: folding them as they are built keeps f′ short
fn add(a: Node, b: Node) -> Node {
    match (small_int(&a), small_int(&b)) {
        (Some(x), Some(y)) => k(x + y),
        _ if is_k(&a, 0.0) => b,
        _ if is_k(&b, 0.0) => a,
        _ => Node::Bin('+', a.into(), b.into()),
    }
}

fn sub(a: Node, b: Node) -> Node {
    match (small_int(&a), small_int(&b)) {
        (Some(x), Some(y)) => k(x - y),
        _ if is_k(&b, 0.0) => a,
        _ if is_k(&a, 0.0) => neg(b),
        _ => Node::Bin('-', a.into(), b.into()),
    }
}

fn mul(a: Node, b: Node) -> Node {
    match (small_int(&a), small_int(&b)) {
        (Some(x), Some(y)) => k(x * y),
        _ if is_k(&a, 0.0) || is_k(&b, 0.0) => k(0.0),
        _ if is_k(&a, 1.0) => b,
        _ if is_k(&b, 1.0) => a,
        _ if is_k(&a, -1.0) => neg(b),
        _ if is_k(&b, -1.0) => neg(a),
        _ => Node::Bin('*', a.into(), b.into()),
    }
}

fn div(a: Node, b: Node) -> Node {
    if is_k(&a, 0.0) {
        k(0.0)
    } else if is_k(&b, 1.0) {
        a
    } else {
        Node::Bin('/', a.into(), b.into())
    }
}

fn pow(a: Node, b: Node) -> Node {
    if is_k(&b, 1.0) {
        a
    } else if is_k(&b, 0.0) {
        k(1.0)
    } else {
        Node::Bin('^', a.into(), b.into())
    }
}

fn neg(a: Node) -> Node {
    match a {
        Node::Num(l) => Node::Num(l.neg()),
        Node::Neg(x) => *x,
        _ => Node::Neg(a.into()),
    }
}

/// a number for sympy: as typed, so 0.1 stays exactly 1/10
fn lit_sym(l: &Lit) -> String {
    match l.source() {
        Some(t) => format!("R('{t}')"),
        None if l.dd.hi.fract() == 0.0 && l.dd.hi.abs() < 1e15 => format!("({})", l.dd.hi as i64),
        None => format!("R('{:?}')", l.dd.hi),
    }
}

impl Ctx<'_> {
    /// an undefined multi-letter name as the product of its letters (call only when `splits` says so)
    fn product(&self, n: &str) -> Result<Node, String> {
        let ps = pieces(n)?;
        Ok(ps.into_iter().map(|p| Node::Name(p.into())).reduce(|a, b| Node::Bin('*', a.into(), b.into())).unwrap_or_else(|| k(1.0)))
    }

    /// `e` with the names in `map` replaced: a function's arguments put into its body
    fn subst(&self, e: &Node, map: &[(String, Node)]) -> Result<Node, String> {
        Ok(match e {
            Node::Name(n) => match map.iter().find(|(p, _)| p == n) {
                Some((_, v)) => v.clone(),
                None if self.splits(n) && map.iter().any(|(p, _)| n.contains(p.as_str())) => self.subst(&self.product(n)?, map)?,
                None => e.clone(),
            },
            // the counting letter of Σ, Π, ∫ is the loop's own inside it
            Node::Call(f, a) if loop_kind(f).is_some() && a.len() == 4 => {
                let inner: Vec<(String, Node)> = map.iter().filter(|(p, _)| !matches!(&a[1], Node::Name(b) if b == p)).cloned().collect();
                Node::Call(f.clone(), vec![self.subst(&a[0], &inner)?, a[1].clone(), self.subst(&a[2], map)?, self.subst(&a[3], map)?])
            }
            Node::Call(f, a) => Node::Call(f.clone(), a.iter().map(|x| self.subst(x, map)).collect::<Result<_, _>>()?),
            Node::Tuple(a) => Node::Tuple(a.iter().map(|x| self.subst(x, map)).collect::<Result<_, _>>()?),
            Node::Neg(a) => Node::Neg(self.subst(a, map)?.into()),
            Node::Bin(o, a, b) => Node::Bin(*o, self.subst(a, map)?.into(), self.subst(b, map)?.into()),
            Node::Num(_) => e.clone(),
        })
    }

    /// the editor's derivatives, nth roots and logs to a base, as ordinary formulas
    fn sugar(&self, f: &str, args: &[Node]) -> Option<Result<Node, String>> {
        Some(match (f, args) {
            ("deriv", [e]) => self.d(e, "x", 0),
            ("deriv", [e, Node::Name(v)]) => self.d(e, v, 0),
            ("deriv", _) => Err("deriv takes a formula and a letter".into()),
            ("nroot", [a, n]) => Ok(match small_int(n) {
                // an odd root of a negative number is real: ∛−8 = −2
                Some(m) if m % 2.0 != 0.0 => mul(call("sign", vec![a.clone()]), pow(call("abs", vec![a.clone()]), div(k(1.0), n.clone()))),
                _ => pow(a.clone(), div(k(1.0), n.clone())),
            }),
            ("nroot", _) => Err("nroot takes 2 arguments".into()),
            ("log", [b, a]) => Ok(div(call("ln", vec![a.clone()]), call("ln", vec![b.clone()]))),
            _ if f.ends_with('\'') => {
                let base = f.trim_end_matches('\'');
                let one = self.fnodes.get(base).is_some_and(|(ps, _)| ps.len() == 1) || matches!(builtin(base), Some(Builtin::One(_)));
                let [a] = args else { return Some(Err(format!("{base}′ takes 1 argument"))) };
                if !one {
                    return Some(Err(format!("{base}′ needs a function of one letter, like {base}(x) = …")));
                }
                let mut g = call(base, vec![Node::Name("@".into())]); // @: a letter no formula can contain
                for _ in 0..f.len() - base.len() {
                    g = match self.d(&g, "@", 0) {
                        Ok(g) => g,
                        Err(e) => return Some(Err(e)),
                    };
                }
                self.subst(&g, &[("@".into(), a.clone())])
            }
            _ => return None,
        })
    }

    fn inline(&self, f: &str, args: &[Node]) -> Option<Result<Node, String>> {
        let (ps, body) = self.fnodes.get(f).filter(|(ps, _)| ps.len() == args.len())?;
        let map: Vec<(String, Node)> = ps.iter().cloned().zip(args.iter().cloned()).collect();
        Some(self.subst(body, &map))
    }

    /// d e / d v, as a formula
    fn d(&self, e: &Node, v: &str, depth: u32) -> Result<Node, String> {
        self.spend()?;
        if depth > 400 {
            return Err("too deep to differentiate".into());
        }
        if !self.uses(e, v) {
            return Ok(k(0.0));
        }
        let d = |x: &Node| self.d(x, v, depth + 1);
        Ok(match e {
            Node::Name(n) if n == v => k(1.0),
            Node::Name(n) => d(&self.product(n)?)?, // "ax" with x inside
            Node::Neg(a) => neg(d(a)?),
            Node::Bin('+', a, b) => add(d(a)?, d(b)?),
            Node::Bin('-', a, b) => sub(d(a)?, d(b)?),
            Node::Bin('*', a, b) => add(mul(d(a)?, (**b).clone()), mul((**a).clone(), d(b)?)),
            Node::Bin('/', a, b) => div(sub(mul(d(a)?, (**b).clone()), mul((**a).clone(), d(b)?)), pow((**b).clone(), k(2.0))),
            Node::Bin('%', a, b) => sub(d(a)?, mul(d(b)?, call("floor", vec![div((**a).clone(), (**b).clone())]))),
            Node::Bin(_, a, b) => {
                let (a, b) = ((**a).clone(), (**b).clone());
                if !self.uses(&b, v) {
                    mul(mul(b.clone(), pow(a.clone(), sub(b, k(1.0)))), d(&a)?)
                } else if !self.uses(&a, v) {
                    mul(mul(e.clone(), call("ln", vec![a])), d(&b)?)
                } else {
                    let db = d(&b)?;
                    let da = d(&a)?;
                    mul(e.clone(), add(mul(db, call("ln", vec![a.clone()])), div(mul(b, da), a)))
                }
            }
            Node::Call(f, args) => {
                if let Some(plain) = self.sugar(f, args) {
                    return d(&plain?);
                }
                if let Some(kind) = loop_kind(f) {
                    let [body, Node::Name(b), lo, hi] = &args[..] else { return Err(format!("{f} takes 4 arguments")) };
                    let fixed = !self.uses(lo, v) && !self.uses(hi, v);
                    return Ok(match kind {
                        Lp::Sum if fixed => call("sum", vec![d(body)?, Node::Name(b.clone()), lo.clone(), hi.clone()]),
                        // ∫ from a(v) to b(v) of f: f(b)·b′ − f(a)·a′, plus ∫ ∂f/∂v when f itself moves with v
                        Lp::Integral => {
                            let at = |p: &Node| self.subst(body, &[(b.clone(), p.clone())]);
                            let ends = sub(mul(at(hi)?, d(hi)?), mul(at(lo)?, d(lo)?));
                            if b != v && self.uses(body, v) { add(ends, call("integral", vec![d(body)?, Node::Name(b.clone()), lo.clone(), hi.clone()])) } else { ends }
                        }
                        _ => return Err(format!("{f} can’t be differentiated exactly here")),
                    });
                }
                if let Some(body) = self.inline(f, args) {
                    return d(&body?);
                }
                if builtin(f).is_none() {
                    let [a] = &args[..] else { return Err(format!("unknown function {f}")) };
                    return d(&Node::Bin('*', Node::Name(f.clone()).into(), a.clone().into())); // a(x + 1)
                }
                self.dcall(f, args, v, depth)?
            }
            Node::Num(_) => k(0.0),
            Node::Tuple(_) => return Err("can’t use (…, …) here".into()),
        })
    }

    fn dcall(&self, f: &str, args: &[Node], v: &str, depth: u32) -> Result<Node, String> {
        let d = |x: &Node| self.d(x, v, depth + 1);
        let c1 = |g: &str, a: &Node| call(g, vec![a.clone()]);
        let sq = |a: &Node| pow(a.clone(), k(2.0));
        if let [a] = args {
            let outer = match f {
                "sin" => c1("cos", a),
                "cos" => neg(c1("sin", a)),
                "tan" => sq(&c1("sec", a)),
                "sec" => mul(c1("sec", a), c1("tan", a)),
                "csc" => neg(mul(c1("csc", a), c1("cot", a))),
                "cot" => neg(sq(&c1("csc", a))),
                "asin" | "arcsin" => div(k(1.0), c1("sqrt", &sub(k(1.0), sq(a)))),
                "acos" | "arccos" => neg(div(k(1.0), c1("sqrt", &sub(k(1.0), sq(a))))),
                "atan" | "arctan" => div(k(1.0), add(k(1.0), sq(a))),
                "sinh" => c1("cosh", a),
                "cosh" => c1("sinh", a),
                "tanh" => div(k(1.0), sq(&c1("cosh", a))),
                "asinh" | "arcsinh" => div(k(1.0), c1("sqrt", &add(sq(a), k(1.0)))),
                "acosh" | "arccosh" => div(k(1.0), c1("sqrt", &sub(sq(a), k(1.0)))),
                "atanh" => div(k(1.0), sub(k(1.0), sq(a))),
                "sqrt" => div(k(1.0), mul(k(2.0), c1("sqrt", a))),
                "cbrt" => div(k(1.0), mul(k(3.0), sq(&c1("cbrt", a)))),
                "exp" => c1("exp", a),
                "ln" => div(k(1.0), a.clone()),
                "log" | "log10" => div(k(1.0), mul(a.clone(), c1("ln", &k(10.0)))),
                "log2" => div(k(1.0), mul(a.clone(), c1("ln", &k(2.0)))),
                "abs" => c1("sign", a),
                "floor" | "ceil" | "round" | "sign" => k(0.0),
                "min" | "max" => k(1.0),
                _ => return Err(format!("{f} takes 2 arguments")),
            };
            return Ok(mul(outer, d(a)?));
        }
        Ok(match (f, args) {
            ("atan2", [y, x]) => div(sub(mul(x.clone(), d(y)?), mul(y.clone(), d(x)?)), add(sq(x), sq(y))),
            ("hypot", [a, b]) => div(add(mul(a.clone(), d(a)?), mul(b.clone(), d(b)?)), call("hypot", vec![a.clone(), b.clone()])),
            ("mod", [a, b]) => sub(d(a)?, mul(d(b)?, call("floor", vec![div(a.clone(), b.clone())]))),
            ("min" | "max", [first, rest @ ..]) => {
                // max(m, b) = (m + b + |m − b|) / 2, so its slope is (m′ + b′ + sign(m − b)(m′ − b′)) / 2
                let (mut m, mut dm) = (first.clone(), d(first)?);
                for b in rest {
                    let (db, s) = (d(b)?, call("sign", vec![sub(m.clone(), b.clone())]));
                    let turn = mul(s, sub(dm.clone(), db.clone()));
                    dm = div(if f == "max" { add(add(dm, db), turn) } else { sub(add(dm, db), turn) }, k(2.0));
                    m = call(f, vec![m, b.clone()]);
                }
                dm
            }
            _ => return Err(format!("{f}: wrong number of arguments")),
        })
    }

    /// `e` written for sympy (python syntax, exact numbers), with user functions and named values put in
    fn sym(&self, e: &Node, local: &[(&str, String)], depth: u32) -> Result<String, String> {
        self.spend()?;
        if depth > 400 {
            return Err("these definitions go round in a circle".into());
        }
        let s = |x: &Node| self.sym(x, local, depth + 1);
        Ok(match e {
            Node::Num(l) => lit_sym(l),
            Node::Name(n) => match (local.iter().find(|(p, _)| p == n), n.as_str()) {
                (Some((_, v)), _) => v.clone(),
                (_, "pi") => "pi".into(),
                (_, "e") => "E".into(),
                (_, "tau") => "(2*pi)".into(),
                (_, "phi") => "GoldenRatio".into(),
                _ => match self.dnodes.get(n) {
                    Some(def) if self.defs.contains_key(n) => format!("({})", self.sym(def, &[], depth + 1)?),
                    _ if self.splits(n) => s(&self.product(n)?)?,
                    _ => return Err(format!("unknown: {n}")),
                },
            },
            Node::Neg(a) => format!("(-{})", s(a)?),
            Node::Bin('^', a, b) => format!("({}**{})", s(a)?, s(b)?),
            Node::Bin('%', a, b) => format!("Mod({}, {})", s(a)?, s(b)?),
            Node::Bin(o, a, b) => format!("({} {o} {})", s(a)?, s(b)?),
            Node::Call(f, args) => {
                if let Some(plain) = self.sugar(f, args) {
                    return s(&plain?);
                }
                if loop_kind(f).is_some() {
                    return Err("Σ, Π and ∫ can’t go into a variation table".into());
                }
                let a = args.iter().map(s).collect::<Result<Vec<_>, _>>()?;
                if let Some((ps, body)) = self.fnodes.get(f) {
                    if ps.len() != a.len() {
                        return Err(format!("{f} takes {} arguments", ps.len()));
                    }
                    let loc: Vec<(&str, String)> = ps.iter().map(|p| p.as_str()).zip(a).collect();
                    format!("({})", self.sym(body, &loc, depth + 1)?)
                } else if builtin(f).is_some() {
                    let name = match f.as_str() {
                        "arcsin" => "asin",
                        "arccos" => "acos",
                        "arctan" => "atan",
                        "arcsinh" => "asinh",
                        "arccosh" => "acosh",
                        "ln" => "log",
                        "log" => "log10",
                        "abs" => "Abs",
                        "ceil" => "ceiling",
                        "mod" => "Mod",
                        "min" => "Min",
                        "max" => "Max",
                        "round" => return Err("round can’t be worked out exactly".into()),
                        "hypot" => return Ok(format!("sqrt(({})**2 + ({})**2)", a[0], a[1])),
                        other => other,
                    };
                    format!("{name}({})", a.join(", "))
                } else if let [one] = &a[..] {
                    format!("({} * {one})", s(&Node::Name(f.clone()))?) // a(x + 1)
                } else {
                    return Err(format!("unknown function {f}"));
                }
            }
            Node::Tuple(_) => return Err("can’t use (…, …) here".into()),
        })
    }
}

/// row `row` (y = f(x)) as a sympy expression in x, everything it uses written out exactly
pub fn sympy_text(texts: &[&str], row: usize) -> Result<String, String> {
    let tops = parse_all(texts);
    let (tb, ..) = tables(&tops);
    let not_fx = || "only for y = f(x)".to_string();
    let t = match tops.get(row) {
        Some(Ok(Some(t))) => t,
        Some(Err(e)) => return Err(e.clone()),
        _ => return Err(not_fx()),
    };
    let mut cx = tb.ctx();
    if !matches!(cx.item(t)?, Kind::Fx(_) | Kind::Func(_, 1, ..)) {
        return Err(not_fx());
    }
    if !cx.missing.is_empty() {
        return Err(format!("unknown: {}", cx.missing.join(", ")));
    }
    let (e, var) = fx_node(t).ok_or_else(not_fx)?;
    cx.sym(e, &[(var, "x".to_string())], 0)
}

/// which names "a = …" and "f(x) = …" rows define (rows may use names defined below them); each defining
/// row gets its own table slot, (slots, number of defs, number of functions)
fn tables(tops: &[Result<Option<Top>, String>]) -> (Tables, Vec<u32>, usize, usize) {
    let mut tb = Tables::default();
    let (mut slot, mut nd, mut nf) = (vec![0u32; tops.len()], 0, 0);
    for (row, t) in tops.iter().enumerate() {
        let Ok(Some(t)) = t else { continue };
        if t.ops != [Cmp::Eq] {
            continue;
        }
        match &t.sides[0] {
            Node::Name(n) if definable(n) => {
                (slot[row], nd) = (nd as u32, nd + 1);
                tb.defs.insert(n.clone(), slot[row]); // a name defined twice: the last row wins
                tb.dnodes.insert(n.clone(), t.sides[1].clone());
            }
            Node::Call(f, a) if is_def(f, a) => {
                (slot[row], nf) = (nf as u32, nf + 1);
                tb.funcs.insert(f.clone(), (slot[row], a.len()));
                let params = a.iter().map(|p| if let Node::Name(n) = p { n.clone() } else { String::new() }).collect();
                tb.fnodes.insert(f.clone(), (params, t.sides[1].clone()));
            }
            _ => {}
        }
    }
    (tb, slot, nd, nf)
}

impl Tables {
    fn ctx(&self) -> Ctx<'_> {
        Ctx { defs: &self.defs, funcs: &self.funcs, dnodes: &self.dnodes, fnodes: &self.fnodes, missing: vec![], budget: BUDGET.into() }
    }
}

/// "ax^2" is a·x², not (ax)²: a power on a name that splits into letters goes to the last letter only
fn pow_last(e: &Node, cx: &Ctx, keep: &[&str]) -> Node {
    let r = |x: &Node| Box::new(pow_last(x, cx, keep));
    match e {
        Node::Bin('^', a, b) => match &**a {
            Node::Name(n) if cx.splits(n) && !keep.contains(&n.as_str()) => match pieces(n) {
                Ok(mut ps) if ps.len() > 1 => {
                    let last = Node::Bin('^', Node::Name(ps.pop().unwrap().into()).into(), r(b));
                    let rest = ps.into_iter().map(|p| Node::Name(p.into())).reduce(|x, y| Node::Bin('*', x.into(), y.into())).unwrap();
                    Node::Bin('*', rest.into(), last.into())
                }
                _ => Node::Bin('^', r(a), r(b)),
            },
            _ => Node::Bin('^', r(a), r(b)),
        },
        Node::Bin(o, a, b) => Node::Bin(*o, r(a), r(b)),
        Node::Neg(a) => Node::Neg(r(a)),
        Node::Call(f, a) => Node::Call(f.clone(), a.iter().map(|x| pow_last(x, cx, keep)).collect()),
        Node::Tuple(a) => Node::Tuple(a.iter().map(|x| pow_last(x, cx, keep)).collect()),
        Node::Num(_) | Node::Name(_) => e.clone(),
    }
}

/// parse every row, with powers on split names fixed (which needs to know the defined names first)
fn parse_all(texts: &[&str]) -> Vec<Result<Option<Top>, String>> {
    let raw: Vec<Result<Option<Top>, String>> = texts.iter().map(|s| parse(s)).collect();
    let (tb, ..) = tables(&raw);
    let cx = tb.ctx();
    raw.into_iter()
        .map(|t| {
            t.map(|t| {
                t.map(|t| {
                    // a function's own parameters and a fractal's pair names stay whole
                    let keep: Vec<&str> = match &t.sides[0] {
                        Node::Call(_, a) | Node::Tuple(a) => a.iter().filter_map(|p| if let Node::Name(n) = p { Some(n.as_str()) } else { None }).collect(),
                        _ => vec![],
                    };
                    Top { sides: t.sides.iter().map(|e| pow_last(e, &cx, &keep)).collect(), ops: t.ops.clone() }
                })
            })
        })
        .collect()
}

/// the formula of a y = f(x) row (or of f in "f(t) = …") and the name its variable goes by
fn fx_node(t: &Top) -> Option<(&Node, &str)> {
    match &t.ops[..] {
        [] if !matches!(t.sides[0], Node::Tuple(_)) => Some((&t.sides[0], "x")),
        [Cmp::Eq] => match (&t.sides[0], &t.sides[1]) {
            (Node::Name(y), e) | (e, Node::Name(y)) if y == "y" => Some((e, "x")),
            (Node::Call(_, a), body) => match &a[..] {
                [Node::Name(p)] => Some((body, p.as_str())),
                _ => None,
            },
            _ => None,
        },
        _ => None,
    }
}

pub fn compile_all(texts: &[&str]) -> Compiled {
    let tops = parse_all(texts);
    let (tb, slot, nd, nf) = tables(&tops);
    let mut out = Compiled {
        items: vec![],
        derivs: vec![],
        funcs: (0..nf).map(|_| None).collect(),
        defs: (0..nd).map(|_| Def::Bad).collect(),
    };
    for (row, t) in tops.iter().enumerate() {
        let kind = match t {
            Ok(None) => Kind::Empty,
            Err(e) => Kind::Err(e.clone(), vec![]),
            Ok(Some(t)) => {
                let mut cx = tb.ctx();
                match cx.item(t) {
                    Ok(_) if !cx.missing.is_empty() => Kind::Err(format!("unknown: {}", cx.missing.join(", ")), cx.missing),
                    Ok(k) => k,
                    Err(e) => Kind::Err(e, vec![]),
                }
            }
        };
        // f′ for y = f(x) rows, worked out on the formula so it is exact at any zoom
        let deriv = match (&kind, t) {
            (Kind::Fx(_) | Kind::Func(_, 1, ..), Ok(Some(t))) => fx_node(t).and_then(|(e, var)| {
                let mut cx = tb.ctx();
                let d = cx.d(e, var, 0).ok()?;
                let p = cx.ex(&d, &[(var, Op::X)]).ok()?;
                cx.missing.is_empty().then_some(p)
            }),
            _ => None,
        };
        out.derivs.push(deriv);
        let i = slot[row] as usize;
        match &kind {
            Kind::Slider(_, v) => out.defs[i] = Def::Slider(v.clone()),
            Kind::Const(_, p) => out.defs[i] = Def::Expr(p.clone()),
            Kind::Func(_, _, p, _) => out.funcs[i] = Some(Func { prog: p.clone() }),
            _ => {}
        }
        out.items.push(kind);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn name(k: &Kind) -> String {
        match k {
            Kind::Empty => "empty",
            Kind::Err(e, _) => return format!("err: {e}"),
            Kind::Fx(_) => "fx",
            Kind::Fy(_) => "fy",
            Kind::Polar(_) => "polar",
            Kind::Param(..) => "param",
            Kind::Point(..) => "point",
            Kind::Implicit(_) => "implicit",
            Kind::Region { .. } => "region",
            Kind::Slider(..) => "slider",
            Kind::Const(..) => "const",
            Kind::Func(..) => "func",
            Kind::Value(_) => "value",
            Kind::Fractal(..) => "fractal",
        }
        .into()
    }

    #[test]
    fn rows_are_classified() {
        let cases = [
            ("y = x^2", "fx"), ("x = sin(3y)", "fy"), ("x^2 + y^2 = 9", "implicit"), ("sin(x) = y", "fx"),
            ("r = 2cos(4θ)", "polar"), ("(cos(t), sin(t))", "param"), ("(a, 1)", "point"), ("y < x^2", "region"),
            ("1 < x < 3", "region"), ("a = 2", "slider"), ("c = a + 1", "const"), ("f(x) = x^3", "func"),
            ("y = f(x) + c", "fx"), ("2 + a", "value"), ("x^3 - x", "fx"), ("sin(xy) = cos(x)", "implicit"),
            ("y = pix", "fx"), ("y = 2e3x", "fx"), ("|x| + |y| = 1", "implicit"), ("y = x**2", "fx"),
            ("y = 2x²", "fx"), ("||x| - 1| = y", "fx"), ("y = xy", "implicit"), ("", "empty"),
            ("y = a sin(bx)", "fx"), ("b = 1", "slider"), ("(u, v) -> (u^2 - v^2 + x, 2|uv| - y)", "fractal"),
            ("(p, q) → (p^2 - q^2 + a, 2pq + b)", "fractal"), ("y > -x", "region"), ("z -> z^2 + c", "fractal"),
            ("z -> (|re(z)| + i|im(z)|)^2 + c", "fractal"), ("w → w^3 + ci - a", "fractal"), ("z -> exp(z) + 0.3", "fractal"),
            ("y = √2 x + √(x + 1) - 2√x", "fx"), ("y = x¹⁰ - x⁻¹", "fx"), ("y = ∛x", "fx"),
        ];
        let texts: Vec<&str> = cases.iter().map(|c| c.0).collect();
        for ((text, want), got) in cases.iter().zip(&compile_all(&texts).items) {
            assert_eq!(name(got), *want, "{text}");
        }
    }

    #[test]
    fn mistakes_are_reported() {
        for bad in ["y = ", "y = sin x", "x = y = 2", "__import__('os')", "y = x.real", "e = 3", "(1, 2, 3)", "2 < x = 3", "y = sinx", "x^2 + y", "y = x⁻", "(x, v) -> (x, v)", "(u, v) -> u", "(u, v) -> (u, v) = 1", "z -> sinh(z)", "z -> z % 2", "x -> x^2", "i -> i^2", "z -> (z, 1)", "z -> sinz"] {
            assert!(name(&compile_all(&[bad]).items[0]).starts_with("err"), "{bad}");
        }
        let Kind::Err(msg, missing) = &compile_all(&["y = a x + b"]).items[0] else { panic!() };
        assert_eq!((msg.as_str(), missing.clone()), ("unknown: a, b", vec!["a".to_string(), "b".to_string()]));
        let Kind::Slider(n, v) = &compile_all(&["a = -2.5"]).items[0] else { panic!() };
        assert_eq!((n.as_str(), v.dd.hi), ("a", -2.5));
    }

    fn at(text: &str, x: f64) -> f64 {
        use crate::vm::{run, Env, Lane, World};
        let comp = compile_all(&[text]);
        let p = match &comp.items[0] {
            Kind::Fx(p) => p,
            k => panic!("{text}: {}", name(k)),
        };
        run(p, &World { funcs: &comp.funcs, defs: &[] }, &Env::new(Lane::One(x), Lane::One(0.0), Lane::One(0.0)), 1)[0]
    }

    #[test]
    fn roots_and_superscripts_read_like_paper() {
        assert!((at("y = √2 x + √(x + 1) - 2√x", 3.0) - (2f64.sqrt() * 3.0 + 2.0 - 2.0 * 3f64.sqrt())).abs() < 1e-12);
        assert_eq!(at("y = √x²", 9.0), 9.0); // (√x)²
        assert_eq!(at("y = x¹⁰", 2.0), 1024.0);
        assert_eq!(at("y = x⁻²", 2.0), 0.25);
        assert_eq!(at("y = ∛x", -8.0), -2.0);
        assert_eq!(at("y = 3x^2", 2.0), 12.0);
        let comp = compile_all(&["a = 3", "y = ax^2 + pix^2", "f(ab) = ab^2"]);
        let defs = crate::draw::def_values::<f64>(&comp);
        let Kind::Fx(p) = &comp.items[1] else { panic!() };
        let env = crate::vm::Env::new(crate::vm::Lane::One(2.0), crate::vm::Lane::One(0.0), crate::vm::Lane::One(0.0));
        let v = crate::vm::run(p, &crate::vm::World { funcs: &comp.funcs, defs: &defs }, &env, 1)[0];
        assert!((v - (12.0 + std::f64::consts::PI * 4.0)).abs() < 1e-12, "ax^2 is a·x²: {v}");
        assert!(matches!(comp.items[2], Kind::Func(..)), "a parameter named ab stays whole");
    }

    /// f′ of the last row at x, as compiled by compile_all
    /// the last row (y = …) at several x at once, so each point's own Σ bounds get tried together
    fn last_at(rows: &[&str], xs: &[f64]) -> Vec<f64> {
        use crate::vm::{run, Env, Lane, World};
        let comp = compile_all(rows);
        let defs = crate::draw::def_values::<f64>(&comp);
        let p = match comp.items.last().unwrap() {
            Kind::Fx(p) => p,
            k => panic!("{rows:?}: {}", name(k)),
        };
        run(p, &World { funcs: &comp.funcs, defs: &defs }, &Env::new(Lane::Many(xs), Lane::One(0.0), Lane::One(0.0)), xs.len())
    }

    #[test]
    fn sums_integrals_and_derivatives_from_the_editor() {
        let near = |rows: &[&str], x: f64, want: f64| {
            let got = last_at(rows, &[x])[0];
            assert!((got - want).abs() < 1e-9 * want.abs().max(1.0), "{rows:?} at {x}: {got}, want {want}");
        };
        near(&["y = sum(k^2, k, 1, 4)"], 0.0, 30.0);
        near(&["y = sum(x^k, k, 0, 3)"], 2.0, 15.0);
        near(&["y = prod(k, k, 1, 5)"], 0.0, 120.0);
        near(&["y = sum(k, k, 3, 1)"], 0.0, 0.0); // empty
        near(&["y = sum(sum(j, j, 1, k), k, 1, 3)"], 0.0, 10.0); // 1 + 3 + 6
        near(&["n = 4", "y = sum(1/k, k, 1, n)"], 0.0, 25.0 / 12.0);
        near(&["f(m) = sum(k, k, 1, m)", "y = f(x)"], 4.0, 10.0); // inside a function, with its argument as bound
        // every point its own bounds: partial sums 1 + 2 + … up to x
        assert_eq!(last_at(&["y = sum(k, k, 1, x)"], &[0.5, 1.0, 3.5, 4.0, -2.0]), vec![0.0, 1.0, 6.0, 10.0, 0.0]);
        assert!(last_at(&["y = sum(k, k, 1, x)"], &[1e9])[0].is_nan()); // too many terms
        near(&["y = integral(t^2, t, 0, x)"], 3.0, 9.0);
        near(&["y = integral(sin(t), t, 0, pi)"], 0.0, 2.0);
        near(&["y = integral(x^2, x, 0, 1)"], 5.0, 1.0 / 3.0); // its own x, not the plot's
        near(&["y = integral(exp(-t^2), t, 0, 10)"], 0.0, std::f64::consts::PI.sqrt() / 2.0);
        near(&["y = deriv(x^3, x)"], 2.0, 12.0);
        near(&["y = deriv(deriv(x^3, x), x)"], 2.0, 12.0);
        near(&["f(x) = x^3", "y = f'(x)"], 2.0, 12.0);
        near(&["f(x) = x^3", "y = f''(x)"], 2.0, 12.0);
        near(&["f(t) = sin(t)", "y = f'(2x)"], 0.5, 1f64.cos()); // f′ at 2x, not (f(2x))′
        near(&["y = sin'(x)"], 0.0, 1.0);
        near(&["y = nroot(x, 3)"], -8.0, -2.0);
        near(&["y = nroot(x, 4)"], 16.0, 2.0);
        near(&["y = log(2, x)"], 8.0, 3.0);
        // f′ of the plotted curve (key points use it): the fundamental theorem of calculus
        assert!((slope(&["y = integral(t^2, t, 0, x)"], 2.0) - 4.0).abs() < 1e-12);
        assert!((slope(&["y = integral(t x, t, 0, 1)"], 7.0) - 0.5).abs() < 1e-12);
        assert!((slope(&["y = sum(x^k, k, 0, 3)"], 1.0) - 6.0).abs() < 1e-12);
        let err = |rows: &[&str]| match compile_all(rows).items.last().unwrap() {
            Kind::Err(m, _) => m.clone(),
            k => panic!("{rows:?} should fail, got {}", name(k)),
        };
        assert_eq!(err(&["y = ⬚ + 1"]), "fill in the empty boxes");
        assert_eq!(err(&["y = sum(k, k, 1)"]), "sum takes 4 arguments");
        assert_eq!(err(&["y = g'(x)"]), "g′ needs a function of one letter, like g(x) = …");
        assert_eq!(err(&["y = sum(k, pi, 1, 3)"]), "pi can’t be the counting letter");
        assert!(name(&compile_all(&["sum(a, b) = a + b"]).items[0]).starts_with("err"));
        // the variation table gets derivatives written out, and a clear no for the rest
        assert_eq!(sympy_text(&["y = deriv(x^3, x)"], 0).unwrap(), "((3) * (x**(2)))");
        assert!(sympy_text(&["y = sum(k, k, 1, x)"], 0).is_err());
    }

    #[test]
    fn the_editors_text_means_what_it_shows() {
        // the page turns the editor's LaTeX into text of this shape: spaces between letters, brackets around powers
        let near = |rows: &[&str], x: f64, want: f64| {
            let got = last_at(rows, &[x])[0];
            assert!((got - want).abs() < 1e-9 * want.abs().max(1.0), "{rows:?} at {x}: {got}, want {want}");
        };
        let e = std::f64::consts::E;
        near(&["y = 2 xe^(x)"], 1.0, 2.0 * e); // x·eˣ, not (xe)ˣ
        near(&["y = x (x + 1)"], 2.0, 6.0);
        near(&["y = sin(x)^(2)"], 1.0, 1f64.sin().powi(2));
        near(&["f(x) = x^(2)", "y = f (x)^(2)"], 2.0, 16.0);
        near(&["y = ((x^(2))/4) - 3"], 2.0, -2.0);
        near(&["y = abs((x - 1))"], -1.0, 2.0);
        near(&["y = sum (k^(2), k, 1, 4)"], 0.0, 30.0);
        near(&["y = asin(x)"], 1.0, std::f64::consts::FRAC_PI_2);
        near(&["y = x^(-1)"], 4.0, 0.25);
        near(&["a = -2.5", "y = a x"], 2.0, -5.0);
    }

    fn slope(rows: &[&str], x: f64) -> f64 {
        use crate::vm::{run, Env, Lane, World};
        let comp = compile_all(rows);
        let defs = crate::draw::def_values::<f64>(&comp);
        let d = comp.derivs.last().unwrap().as_ref().expect("no f′");
        run(d, &World { funcs: &comp.funcs, defs: &defs }, &Env::new(Lane::One(x), Lane::One(0.0), Lane::One(0.0)), 1)[0]
    }

    #[test]
    fn derivatives_match_the_textbook() {
        let close = |rows: &[&str], x: f64, want: f64| {
            let got = slope(rows, x);
            assert!((got - want).abs() < 1e-12 * want.abs().max(1.0), "{rows:?} at {x}: {got} vs {want}");
        };
        close(&["y = x^3 - 3x"], 2.0, 9.0);
        close(&["y = sin(x^2)"], 1.5, 3.0 * (2.25f64).cos());
        close(&["y = x^x"], 2.0, 4.0 * (1.0 + 2f64.ln()));
        close(&["y = (x + 1)/(x - 1)"], 3.0, -0.5);
        close(&["a = 3", "y = ax^2"], 2.0, 12.0); // a slider: "ax" is a·x
        close(&["f(t) = t ln(t)", "y = f(2x)"], 1.0, 2.0 * (2f64.ln() + 1.0));
        close(&["g(x) = √x"], 4.0, 0.25);
        close(&["y = |x - 1|"], 0.0, -1.0);
        close(&["y = max(x, x^2)"], 3.0, 6.0);
        close(&["y = 2e3x"], 1.0, 2000.0);
        assert!(compile_all(&["x^2 + y^2 = 1"]).derivs[0].is_none());
        // definitions that call themselves, or double up at every level, stop instead of hanging
        let t = std::time::Instant::now();
        assert!(compile_all(&["f(x) = f(x) + f(x)", "y = f(x)"]).derivs[1].is_none());
        let chain: Vec<String> = (1..40).map(|k| format!("f{k}(x) = f{}(x)·f{}(x)", k - 1, k - 1)).collect();
        let mut rows: Vec<&str> = vec!["f0(x) = sin(x)"];
        rows.extend(chain.iter().map(|s| s.as_str()));
        rows.push("y = f39(x)");
        assert!(compile_all(&rows).derivs.last().unwrap().is_none());
        assert!(sympy_text(&rows, rows.len() - 1).is_err());
        assert!(t.elapsed().as_secs_f64() < 2.0, "{:?}", t.elapsed());
        let long = format!("y = {}x{}", "(".repeat(5000), ")".repeat(5000));
        assert!(matches!(&compile_all(&[&long]).items[0], Kind::Err(e, _) if e.contains("too long")));
    }

    #[test]
    fn sympy_gets_exact_numbers_and_every_definition() {
        assert_eq!(sympy_text(&["y = 0.1x^2"], 0).unwrap(), "(R('0.1') * (x**(2)))");
        let s = sympy_text(&["f(t) = t + m", "m = 2", "y = f(x)/3 + √x"], 2).unwrap();
        assert_eq!(s, "((((x + ((2)))) / (3)) + sqrt(x))");
        assert_eq!(sympy_text(&["y = ln(x) + log(x) + |x| + π + e"], 0).unwrap(), "((((log(x) + log10(x)) + Abs(x)) + pi) + E)");
        assert!(sympy_text(&["x^2 + y^2 = 1"], 0).is_err());
        assert!(sympy_text(&["y = round(x)"], 0).is_err());
        assert!(sympy_text(&["y = a x"], 0).unwrap_err().contains("unknown"));
    }

    #[test]
    fn complex_steps_compute_the_right_numbers() {
        use crate::vm::{run_pair, Env, Lane, World};
        // z = 1 + 2i, pixel c = 0.5 - i
        let check = |s: &str, want: (f64, f64)| {
            let comp = compile_all(&[s]);
            let Kind::Fractal(p) = &comp.items[0] else { panic!("{s}") };
            let env = Env::new(Lane::One(0.5), Lane::One(-1.0), Lane::One(f64::NAN));
            let (u, v) = run_pair(p, &World { funcs: &comp.funcs, defs: &[] }, &env, &[vec![1.0], vec![2.0]], 1);
            assert!((u[0] - want.0).abs() < 1e-12 && (v[0] - want.1).abs() < 1e-12, "{s}: got {} {}", u[0], v[0]);
        };
        check("z -> z^2 + c", (-2.5, 3.0));
        check("z -> z / (3 - 4i)", (-0.2, 0.4));
        check("z -> z^-1", (0.2, -0.4));
        check("z -> sin(z)", (3.165778513216168, 1.959601041421606));
        check("z -> cos(z)", (2.0327230070196656, -3.0518977991518));
        check("z -> exp(z)", (-1.1312043837568135, 2.4717266720048188));
        check("z -> ln(z)", (0.8047189562170502, 1.1071487177940904));
        check("z -> sqrt(z)", (1.272019649514069, 0.7861513777574233));
        check("z -> z^0.5", (1.272019649514069, 0.7861513777574233));
        check("z -> sqrt(z - 5 - 2i)", (0.0, 2.0));
        check("z -> |z| + arg(z)i", (5f64.sqrt(), 1.1071487177940904));
        check("z -> (|re(z)| + i|im(z)|)^2 + conj(c)", (-2.5, 5.0));
        check("(u, v) -> (u^2 - v^2 + x, 2uv + y)", (-2.5, 3.0));
    }
}
