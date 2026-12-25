//! Aljabar simbolik AXIRO: urai, sederhanakan, turunkan, integralkan, dan evaluasi ekspresi teks.
//!
//! Ekspresi ditulis sebagai string, misalnya `"x^2 * sin(a*x)"`. Nama yang tidak dikenal adalah
//! variabel atau parameter; `pi` dan `e` adalah konstanta kecuali diberi nilai sendiri.

use crate::special as sp;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq)]
pub enum E {
    N(f64),
    V(String),
    Add(Vec<E>),
    Mul(Vec<E>),
    Pow(Box<E>, Box<E>),
    F(Fun, Box<E>),
}
use E::*;

macro_rules! funs { ($($v:ident $n:literal),*) => {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Fun { $($v),* }
    impl Fun {
        pub fn name(self) -> &'static str { match self { $(Fun::$v => $n),* } }
        fn parse(s: &str) -> Option<Fun> { match s { $($n => Some(Fun::$v),)* "ln" => Some(Fun::Log), "arcsin" => Some(Fun::Asin), "arccos" => Some(Fun::Acos), "arctan" => Some(Fun::Atan), _ => None } }
    }
} }
funs!(Sin "sin", Cos "cos", Tan "tan", Asin "asin", Acos "acos", Atan "atan", Sinh "sinh", Cosh "cosh", Tanh "tanh",
    Exp "exp", Log "log", Abs "abs", Sign "sign", Step "step", Erf "erf", Gamma "gamma", LGamma "lgamma", Digamma "digamma",
    Trigamma "trigamma", Sigmoid "sigmoid", Relu "relu", Softplus "softplus");

impl Fun {
    pub fn eval(self, x: f64) -> f64 {
        match self {
            Fun::Sin => x.sin(), Fun::Cos => x.cos(), Fun::Tan => x.tan(),
            Fun::Asin => x.asin(), Fun::Acos => x.acos(), Fun::Atan => x.atan(),
            Fun::Sinh => x.sinh(), Fun::Cosh => x.cosh(), Fun::Tanh => x.tanh(),
            Fun::Exp => x.exp(), Fun::Log => x.ln(), Fun::Abs => x.abs(),
            Fun::Sign => if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { x },
            Fun::Step => if x.is_nan() { x } else if x > 0.0 { 1.0 } else { 0.0 },
            Fun::Erf => sp::erf(x), Fun::Gamma => sp::gamma(x), Fun::LGamma => sp::lgamma(x),
            Fun::Digamma => sp::digamma(x), Fun::Trigamma => sp::trigamma(x),
            Fun::Sigmoid => sp::sigmoid(x), Fun::Relu => if x.is_nan() { x } else { x.max(0.0) }, Fun::Softplus => sp::softplus(x),
        }
    }
}

// ---- pembangun ringkas
pub fn n(x: f64) -> E { N(x) }
pub fn v(s: &str) -> E { V(s.into()) }
fn add(a: E, b: E) -> E { Add(vec![a, b]) }
fn mul(a: E, b: E) -> E { Mul(vec![a, b]) }
fn neg(a: E) -> E { mul(N(-1.0), a) }
fn pow(a: E, b: E) -> E { Pow(Box::new(a), Box::new(b)) }
fn powi(a: E, k: f64) -> E { pow(a, N(k)) }
fn div(a: E, b: E) -> E { mul(a, powi(b, -1.0)) }
fn f(g: Fun, a: E) -> E { F(g, Box::new(a)) }

// ------------------------------------------------------------------ pengurai
struct Parser<'a> { s: &'a [u8], i: usize, depth: usize }

pub fn parse(src: &str) -> Result<E, String> {
    let mut p = Parser { s: src.as_bytes(), i: 0, depth: 0 };
    let r = p.sum().and_then(|e| { p.ws(); if p.i < p.s.len() { Err(p.err("tanda tidak dikenal")) } else { Ok(e) } });
    r.map_err(|e| format!("ekspresi \"{}\": {}", src, e))
}

impl<'a> Parser<'a> {
    fn err(&self, m: &str) -> String { format!("{} di posisi {}", m, self.i + 1) }
    fn ws(&mut self) { while self.i < self.s.len() && self.s[self.i].is_ascii_whitespace() { self.i += 1; } }
    fn peek(&mut self) -> u8 { self.ws(); *self.s.get(self.i).unwrap_or(&0) }
    fn sum(&mut self) -> Result<E, String> {
        self.depth += 1;
        if self.depth > 150 { return Err("kurung bersarang terlalu dalam".into()); }
        let mut t = vec![self.prod()?];
        loop {
            match self.peek() {
                b'+' => { self.i += 1; t.push(self.prod()?); }
                b'-' => { self.i += 1; t.push(neg(self.prod()?)); }
                _ => break,
            }
        }
        self.depth -= 1;
        Ok(if t.len() == 1 { t.pop().unwrap() } else { Add(t) })
    }
    fn prod(&mut self) -> Result<E, String> {
        let mut t = vec![self.unary()?];
        loop {
            match self.peek() {
                b'*' => { self.i += 1; t.push(self.unary()?); }
                b'/' => { self.i += 1; let d = self.unary()?; t.push(powi(d, -1.0)); }
                // perkalian tersirat hanya setelah angka: 2x, 3(x + 1)
                c if (c.is_ascii_alphabetic() || c == b'(' || c == b'_') && matches!(t.last(), Some(N(_))) && self.s[..self.i].iter().rev().find(|c| !c.is_ascii_whitespace()).map_or(false, |c| c.is_ascii_digit() || *c == b'.') => t.push(self.power()?),
                _ => break,
            }
        }
        Ok(if t.len() == 1 { t.pop().unwrap() } else { Mul(t) })
    }
    fn unary(&mut self) -> Result<E, String> {
        let mut minus = false;
        loop {
            match self.peek() { b'-' => { minus = !minus; self.i += 1; } b'+' => self.i += 1, _ => break }
        }
        let e = self.power()?;
        Ok(if minus { if let N(x) = e { N(-x) } else { neg(e) } } else { e })
    }
    fn power(&mut self) -> Result<E, String> {
        let b = self.atom()?;
        let c = self.peek();
        let two = c == b'*' && self.s.get(self.i + 1) == Some(&b'*');
        if c == b'^' || two {
            self.i += if two { 2 } else { 1 };
            self.depth += 1;
            if self.depth > 150 { return Err("pangkat bersarang terlalu dalam".into()); }
            let x = self.unary()?;
            self.depth -= 1;
            return Ok(pow(b, x));
        }
        Ok(b)
    }
    fn atom(&mut self) -> Result<E, String> {
        let c = self.peek();
        let st = self.i;
        if c == b'(' {
            self.i += 1;
            let e = self.sum()?;
            if self.peek() != b')' { return Err(self.err("kurung tutup ')' hilang")); }
            self.i += 1;
            return Ok(e);
        }
        if c.is_ascii_digit() || c == b'.' {
            let dig = |p: &mut Self| while p.i < p.s.len() && p.s[p.i].is_ascii_digit() { p.i += 1 };
            dig(self);
            if self.s.get(self.i) == Some(&b'.') { self.i += 1; dig(self); }
            if matches!(self.s.get(self.i), Some(b'e' | b'E')) {
                let mut j = self.i + 1;
                if matches!(self.s.get(j), Some(b'+' | b'-')) { j += 1; }
                if self.s.get(j).map_or(false, |c| c.is_ascii_digit()) { self.i = j; dig(self); }
            }
            let t = std::str::from_utf8(&self.s[st..self.i]).unwrap();
            return t.parse().map(N).map_err(|_| self.err("angka tidak sah"));
        }
        if c.is_ascii_alphabetic() || c == b'_' {
            while self.i < self.s.len() && (self.s[self.i].is_ascii_alphanumeric() || self.s[self.i] == b'_') { self.i += 1; }
            let name = std::str::from_utf8(&self.s[st..self.i]).unwrap().to_string();
            if self.peek() != b'(' { return Ok(V(name)); }
            self.i += 1;
            let mut a = vec![self.sum()?];
            while self.peek() == b',' { self.i += 1; a.push(self.sum()?); }
            if self.peek() != b')' { return Err(self.err("kurung tutup ')' hilang")); }
            self.i += 1;
            let k = a.len();
            let need = |m: usize| if k == m { Ok(()) } else { Err(format!("{}() butuh {} argumen, diberi {}", name, m, k)) };
            if let "sec" | "csc" | "cot" | "asinh" | "acosh" | "atanh" = name.as_str() {
                need(1)?;
                let x = a.pop().unwrap();
                let root = |d: f64| f(Fun::Log, add(x.clone(), pow(add(powi(x.clone(), 2.0), N(d)), N(0.5))));
                return Ok(match name.as_str() { "sec" => powi(f(Fun::Cos, x), -1.0), "csc" => powi(f(Fun::Sin, x), -1.0), "cot" => mul(f(Fun::Cos, x.clone()), powi(f(Fun::Sin, x), -1.0)), "asinh" => root(1.0), "acosh" => root(-1.0), _ => mul(N(0.5), add(f(Fun::Log, add(N(1.0), x.clone())), neg(f(Fun::Log, add(N(1.0), neg(x)))))) });
            }
            if let Some(g) = Fun::parse(&name) { need(1)?; return Ok(f(g, a.pop().unwrap())); }
            return match name.as_str() {
                "sqrt" => { need(1)?; Ok(powi(a.pop().unwrap(), 0.5)) }
                "log10" | "log2" => { need(1)?; Ok(div(f(Fun::Log, a.pop().unwrap()), f(Fun::Log, N(if name == "log2" { 2.0 } else { 10.0 })))) }
                "pow" => { need(2)?; let b = a.pop().unwrap(); Ok(pow(a.pop().unwrap(), b)) }
                "max" | "min" => {
                    need(2)?;
                    let (b, a) = (a.pop().unwrap(), a.pop().unwrap());
                    let d = f(Fun::Abs, add(a.clone(), neg(b.clone())));
                    Ok(mul(N(0.5), Add(vec![a, b, if name == "max" { d } else { neg(d) }])))
                }
                _ => Err(format!("fungsi '{}' tidak dikenal (perkalian harus ditulis dengan *)", name)),
            };
        }
        Err(if c == 0 { self.err("ekspresi terputus") } else { self.err(&format!("tanda '{}' tidak diduga", self.s[self.i..].iter().take(1).map(|c| *c as char).collect::<String>())) })
    }
}

// ------------------------------------------------------------------ cetak
fn frac(x: f64) -> Option<(f64, f64)> {
    if x.fract() == 0.0 { return Some((x, 1.0)); }
    (2..=1000).map(|q| q as f64).find_map(|q| { let p = (x * q).round(); (p / q == x && p.abs() < 1e9).then_some((p, q)) })
}
fn num(x: f64) -> String {
    match frac(x) {
        Some((p, q)) if q == 1.0 && p.abs() < 1e15 => format!("{}", p),
        Some((p, q)) if q > 1.0 => { let d = format!("{}", x); if d.len() <= 6 { d } else { format!("{}/{}", p, q) } }
        _ => format!("{:?}", x),
    }
}
/// (pembilang, penyebut) faktor sebuah perkalian untuk pencetakan.
fn split_frac(t: &[E]) -> (f64, Vec<E>, Vec<E>) {
    let (mut c, mut a, mut b) = (1.0, vec![], vec![]);
    for x in t {
        match x {
            N(k) => c *= k,
            Pow(u, k) => match &**k { N(k) if *k < 0.0 => b.push(if *k == -1.0 { (**u).clone() } else { powi((**u).clone(), -k) }), _ => a.push(x.clone()) },
            _ => a.push(x.clone()),
        }
    }
    (c, a, b)
}
impl E {
    fn prec(&self) -> u8 {
        match self { Add(_) => 1, Mul(_) => 2, N(x) if *x < 0.0 => 1, N(x) => if num(*x).contains(['/', 'e']) { 2 } else { 5 }, Pow(_, k) => match &**k { N(k) if *k == 0.5 => 5, N(k) if *k < 0.0 => 2, _ => 4 }, _ => 5 }
    }
    fn wrap(&self, p: u8) -> String { let s = self.to_string(); if self.prec() < p { format!("({})", s) } else { s } }
}
impl std::fmt::Display for E {
    fn fmt(&self, o: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            N(x) => num(*x),
            V(s) => s.clone(),
            F(g, a) => format!("{}({})", g.name(), a),
            Add(t) => {
                let mut s = String::new();
                for (i, x) in t.iter().enumerate() {
                    let y = x.to_string();
                    if i == 0 { s = y } else if let Some(r) = y.strip_prefix('-') { s += &format!(" - {}", r) } else { s += &format!(" + {}", y) }
                }
                s
            }
            Pow(b, k) => match &**k {
                N(k) if *k == 0.5 => format!("sqrt({})", b),
                N(k) if *k < 0.0 => Mul(vec![self.clone()]).to_string(),
                _ => format!("{}^{}", b.wrap(5), k.wrap(5)),
            },
            Mul(t) => {
                let (c, a, b) = split_frac(t);
                let (p, q) = frac(c).filter(|f| f.1 > 1.0).unwrap_or((c, 1.0));
                let mut top: Vec<String> = a.iter().map(|x| x.wrap(if a.len() > 1 || p.abs() != 1.0 { 3 } else if b.is_empty() && q == 1.0 { if p < 0.0 { 2 } else { 0 } } else { 2 })).collect();
                if p.abs() != 1.0 || top.is_empty() { top.insert(0, num(p.abs())); }
                let mut bot: Vec<String> = b.iter().map(|x| x.wrap(4)).collect();
                if q != 1.0 { bot.insert(0, num(q)); }
                let s = top.join("*");
                let s = match bot.len() { 0 => s, 1 => format!("{}/{}", s, bot[0]), _ => format!("{}/({})", s, bot.join("*")) };
                if c < 0.0 { format!("-{}", s) } else { s }
            }
        };
        o.write_str(&s)
    }
}
pub fn latex(e: &E) -> String {
    let name = |s: &str| {
        const G: &[&str] = &["alpha", "beta", "gamma", "delta", "epsilon", "theta", "lambda", "mu", "nu", "pi", "rho", "sigma", "tau", "phi", "omega", "eta", "zeta", "kappa", "xi", "psi", "chi"];
        let (a, b) = s.split_once('_').map(|(a, b)| (a, Some(b))).unwrap_or((s, None));
        let a = if G.contains(&a) { format!("\\{}", a) } else if a.len() > 1 { format!("\\mathrm{{{}}}", a) } else { a.into() };
        b.map(|b| format!("{}_{{{}}}", a, b.replace('_', ","))).unwrap_or(a)
    };
    let par = |x: &E, p: u8| if x.prec() < p { format!("\\left({}\\right)", latex(x)) } else { latex(x) };
    match e {
        N(x) => match frac(*x) { Some((p, q)) if q > 1.0 => format!("{}\\frac{{{}}}{{{}}}", if p < 0.0 { "-" } else { "" }, p.abs(), q), _ => num(*x) },
        V(s) => name(s),
        F(Fun::Exp, a) => format!("e^{{{}}}", latex(a)),
        F(Fun::Abs, a) => format!("\\left|{}\\right|", latex(a)),
        F(g, a) => {
            let h = match g { Fun::Asin => "\\arcsin".into(), Fun::Acos => "\\arccos".into(), Fun::Atan => "\\arctan".into(), Fun::Log => "\\ln".into(), Fun::Gamma => "\\Gamma".into(), Fun::Digamma => "\\psi".into(),
                Fun::Sin | Fun::Cos | Fun::Tan | Fun::Sinh | Fun::Cosh | Fun::Tanh => format!("\\{}", g.name()), _ => format!("\\operatorname{{{}}}", g.name()) };
            format!("{}\\left({}\\right)", h, latex(a))
        }
        Add(t) => t.iter().enumerate().map(|(i, x)| { let y = latex(x); if i == 0 { y } else if let Some(r) = y.strip_prefix('-') { format!(" - {}", r) } else { format!(" + {}", y) } }).collect(),
        Pow(b, k) => match &**k {
            N(k) if *k == 0.5 => format!("\\sqrt{{{}}}", latex(b)),
            N(k) if *k < 0.0 => latex(&Mul(vec![e.clone()])),
            _ => format!("{}^{{{}}}", par(b, 5), latex(k)),
        },
        Mul(t) => {
            let (c, a, b) = split_frac(t);
            let (p, q) = frac(c).filter(|f| f.1 > 1.0).unwrap_or((c, 1.0));
            let one = a.len() == 1 && p.abs() == 1.0 && (!b.is_empty() || q != 1.0);
            let mut top: Vec<String> = a.iter().map(|x| if one { latex(x) } else { par(x, 2) }).collect();
            if p.abs() != 1.0 || top.is_empty() { top.insert(0, num(p.abs())); }
            let mut bot: Vec<String> = b.iter().map(|x| if b.len() == 1 && q == 1.0 { latex(x) } else { par(x, 2) }).collect();
            if q != 1.0 { bot.insert(0, num(q)); }
            let s = top.join(" \\, ");
            let s = if bot.is_empty() { s } else { format!("\\frac{{{}}}{{{}}}", s, bot.join(" \\, ")) };
            if c < 0.0 { format!("-{}", s) } else { s }
        }
    }
}

// ------------------------------------------------------------------ penyederhanaan
fn coef(e: E) -> (f64, E) {
    match e {
        N(x) => (x, N(1.0)),
        Mul(mut t) => {
            if let Some(N(c)) = t.first().cloned() { t.remove(0); (c, if t.len() == 1 { t.pop().unwrap() } else { Mul(t) }) } else { (1.0, Mul(t)) }
        }
        e => (1.0, e),
    }
}
fn base_exp(e: E) -> (E, E) { match e { Pow(b, k) => (*b, *k), F(Fun::Exp, a) => (F(Fun::Exp, Box::new(N(1.0))), *a), e => (e, N(1.0)) } }
fn is_int(e: &E) -> bool { matches!(e, N(k) if k.fract() == 0.0) }

pub fn simp(e: &E) -> E {
    match e {
        N(_) | V(_) => e.clone(),
        F(g, a) => simp_fun(*g, simp(a)),
        Pow(b, k) => simp_pow(simp(b), simp(k)),
        Add(t) => simp_add(t.iter().map(simp).collect()),
        Mul(t) => simp_mul(t.iter().map(simp).collect()),
    }
}
fn simp_add(t: Vec<E>) -> E {
    let mut flat = vec![];
    for x in t { if let Add(y) = x { flat.extend(y) } else { flat.push(x) } }
    let mut m: BTreeMap<String, (f64, E)> = BTreeMap::new();
    let mut order: Vec<String> = vec![];
    let mut c0 = 0.0;
    for x in flat {
        let (c, r) = coef(x);
        if r == N(1.0) { c0 += c; continue; }
        let k = r.to_string();
        if !m.contains_key(&k) { order.push(k.clone()); }
        m.entry(k).or_insert((0.0, r)).0 += c;
    }
    // sin(u)^2 + cos(u)^2 = 1
    let keys: Vec<String> = order.clone();
    for k in keys {
        let Some((c, r)) = m.get(&k).cloned() else { continue };
        if c == 0.0 { continue; }
        let parts = match &r { Mul(p) => p.clone(), r => vec![r.clone()] };
        for (i, p) in parts.iter().enumerate() {
            let Pow(b, two) = p else { continue };
            let (F(Fun::Sin, u), N(q)) = (&**b, &**two) else { continue };
            if *q != 2.0 { continue; }
            let mut rest = parts.clone();
            rest.remove(i);
            let mut other = rest.clone();
            other.push(powi(F(Fun::Cos, u.clone()), 2.0));
            let (_, o) = coef(simp_mul(other));
            if m.get(&o.to_string()).map_or(false, |x| x.0 == c) {
                m.remove(&o.to_string());
                m.remove(&k);
                let mut rest = rest;
                rest.insert(0, N(c));
                let mut left: Vec<E> = order.iter().filter_map(|k| m.get(k)).map(|(c, r)| simp_mul(vec![N(*c), r.clone()])).collect();
                left.push(simp_mul(rest));
                left.push(N(c0));
                return simp_add(left);
            }
        }
    }
    let mut out: Vec<E> = order.iter().filter_map(|k| m.get(k)).filter(|x| x.0 != 0.0).map(|(c, r)| simp_mul(vec![N(*c), r.clone()])).collect();
    // urut: derajat pangkat lebih tinggi dahulu, lalu kunci teks
    out.sort_by(|a, b| degree_key(b).partial_cmp(&degree_key(a)).unwrap().then_with(|| a.to_string().trim_start_matches('-').cmp(b.to_string().trim_start_matches('-'))));
    if c0 != 0.0 { out.push(N(c0)); }
    match out.len() { 0 => N(0.0), 1 => out.pop().unwrap(), _ => Add(out) }
}
fn degree_key(e: &E) -> f64 {
    match e { V(_) => 1.0, Pow(b, k) => match (&**b, &**k) { (V(_), N(k)) => *k, _ => 0.0 }, Mul(t) => t.iter().map(degree_key).sum(), _ => 0.0 }
}
fn simp_mul(t: Vec<E>) -> E {
    let mut flat = vec![];
    for x in t { if let Mul(y) = x { flat.extend(y) } else { flat.push(x) } }
    let mut c = 1.0;
    let mut m: Vec<(String, E, Vec<E>)> = vec![];
    for x in flat {
        if let N(k) = x { c *= k; continue; }
        let (b, k) = base_exp(x);
        let key = b.to_string();
        if let Some(q) = m.iter_mut().find(|q| q.0 == key) { q.2.push(k) } else { m.push((key, b, vec![k])) }
    }
    if c == 0.0 { return N(0.0); }
    let mut out = vec![];
    for (_, b, ks) in m {
        let k = simp_add(ks);
        let r = if b == F(Fun::Exp, Box::new(N(1.0))) { simp_fun(Fun::Exp, k) } else { simp_pow(b, k) };
        match r { N(x) => c *= x, Mul(y) => for z in y { if let N(x) = z { c *= x } else { out.push(z) } }, r => out.push(r) }
    }
    if c == 0.0 { return N(0.0); }
    out.sort_by_key(|x| { let s = x.to_string(); (match x { V(_) => 0, Pow(b, _) if matches!(**b, V(_)) => 0, F(..) => 2, _ => 1 }, s) });
    if out.is_empty() { return N(c); }
    // c*(a + b) dengan c = -1 atau penjumlahan tunggal: sebar koefisien agar suku sejenis bisa bergabung
    if out.len() == 1 && c != 1.0 { if let Add(t) = &out[0] { return Add(t.iter().map(|x| simp_mul(vec![N(c), x.clone()])).collect()); } }
    if c != 1.0 { out.insert(0, N(c)); }
    if out.len() == 1 { out.pop().unwrap() } else { Mul(out) }
}
fn simp_pow(b: E, k: E) -> E {
    if let N(q) = k {
        if q == 0.0 { return N(1.0); }
        if q == 1.0 { return b; }
        match &b {
            N(x) => {
                let r = x.powf(q);
                if r.is_finite() && (q.fract() == 0.0 || (r.fract() == 0.0 && (r.powf(1.0 / q) - x).abs() < 1e-12 * x.abs().max(1.0))) { return N(r); }
            }
            Pow(a, j) if q.fract() == 0.0 => return simp_pow((**a).clone(), simp_mul(vec![(**j).clone(), N(q)])),
            // (x^2)^(1/2) = |x|
            Pow(a, j) if q == 0.5 && matches!(**j, N(z) if z == 2.0) => return simp_fun(Fun::Abs, (**a).clone()),
            Mul(t) if q.fract() == 0.0 => return simp_mul(t.iter().map(|x| simp_pow(x.clone(), N(q))).collect()),
            Mul(t) if matches!(t[0], N(x) if x > 0.0) => {
                let r = if t.len() == 2 { t[1].clone() } else { Mul(t[1..].to_vec()) };
                let c = simp_pow(t[0].clone(), N(q));
                if matches!(c, N(_)) { return simp_mul(vec![c, simp_pow(r, N(q))]); }
            }
            F(Fun::Exp, a) => return simp_fun(Fun::Exp, simp_mul(vec![(**a).clone(), N(q)])),
            _ => {}
        }
    }
    if b == N(1.0) { return b; }
    if let V(s) = &b { if s == "e" { return simp_fun(Fun::Exp, k); } }
    pow(b, k)
}
fn simp_fun(g: Fun, a: E) -> E {
    use Fun::*;
    if let N(x) = a {
        let r = g.eval(x);
        let exact = matches!(g, Abs | Sign | Step | Relu) || (r.fract() == 0.0 && (x == 0.0 || (g == Log && x == 1.0) || g == Gamma)) || (g == Sigmoid && x == 0.0);
        if exact && r.is_finite() { return N(r); }
    }
    let (c, r) = coef(a.clone());
    if r == V("pi".into()) && matches!(g, Sin | Cos | Tan) {
        let y = g.eval(c * std::f64::consts::PI);
        let z = (y * 2.0).round() / 2.0;
        if (y - z).abs() < 1e-12 * (1.0 + c.abs()) { return N(z + 0.0); }
    }
    if a == V("e".into()) && g == Log { return N(1.0); }
    if c < 0.0 {
        let p = || simp_mul(vec![N(-c), r.clone()]);
        match g {
            Sin | Tan | Asin | Atan | Sinh | Tanh | Erf | Sign => return simp_mul(vec![N(-1.0), simp_fun(g, p())]),
            Cos | Cosh | Abs => return simp_fun(g, p()),
            _ => {}
        }
    }
    match (g, &a) {
        (Exp, F(Log, u)) => return (**u).clone(),
        (Exp, Mul(t)) if t.len() == 2 => if let (N(k), F(Log, u)) = (&t[0], &t[1]) { return simp_pow((**u).clone(), N(*k)); },
        (Log, F(Exp, u)) => return (**u).clone(),
        (Abs, F(Exp | Cosh | Abs, _)) => return a,
        (Abs, Pow(_, k)) if matches!(**k, N(k) if k % 2.0 == 0.0) => return a,
        _ => {}
    }
    f(g, a)
}

/// Jabarkan perkalian dan pangkat bulat positif.
pub fn expand(e: &E) -> E {
    fn terms(e: E) -> Vec<E> { if let Add(t) = e { t } else { vec![e] } }
    fn cross(a: Vec<E>, b: &[E]) -> Vec<E> {
        let t: Vec<E> = a.iter().flat_map(|x| b.iter().map(move |y| simp_mul(vec![x.clone(), y.clone()]))).collect();
        terms(simp_add(t))
    }
    match simp(e) {
        Add(t) => simp_add(t.iter().map(expand).collect()),
        Mul(t) => { let mut a = vec![N(1.0)]; for x in &t { a = cross(a, &terms(expand(x))); if a.len() > 5000 { return simp(e); } } simp_add(a) }
        Pow(b, k) => match (&*k, expand(&b)) {
            (N(q), Add(t)) if q.fract() == 0.0 && *q > 1.0 && *q <= 40.0 && (t.len() as f64).powf(*q) < 1e9 => {
                let mut a = vec![N(1.0)];
                for _ in 0..*q as usize { a = cross(a, &t); if a.len() > 5000 { return Pow(b, k); } }
                simp_add(a)
            }
            (_, b) => simp_pow(b, *k),
        },
        F(g, a) => simp_fun(g, expand(&a)),
        x => x,
    }
}
pub fn subs(e: &E, x: &str, r: &E) -> E {
    match e {
        V(s) if s == x => r.clone(),
        N(_) | V(_) => e.clone(),
        Add(t) => Add(t.iter().map(|y| subs(y, x, r)).collect()),
        Mul(t) => Mul(t.iter().map(|y| subs(y, x, r)).collect()),
        Pow(a, b) => pow(subs(a, x, r), subs(b, x, r)),
        F(g, a) => f(*g, subs(a, x, r)),
    }
}
fn replace(e: &E, u: &E, r: &E) -> E {
    if e == u { return r.clone(); }
    match e {
        N(_) | V(_) => e.clone(),
        Add(t) => Add(t.iter().map(|y| replace(y, u, r)).collect()),
        Mul(t) => Mul(t.iter().map(|y| replace(y, u, r)).collect()),
        Pow(a, b) => pow(replace(a, u, r), replace(b, u, r)),
        F(g, a) => f(*g, replace(a, u, r)),
    }
}
pub fn vars(e: &E, out: &mut BTreeSet<String>) {
    match e { N(_) => {} V(s) => { out.insert(s.clone()); } Add(t) | Mul(t) => t.iter().for_each(|x| vars(x, out)), Pow(a, b) => { vars(a, out); vars(b, out) } F(_, a) => vars(a, out) }
}
pub fn has(e: &E, x: &str) -> bool { let mut s = BTreeSet::new(); vars(e, &mut s); s.contains(x) }

// ------------------------------------------------------------------ turunan
pub fn diff(e: &E, x: &str) -> E { simp(&d(&simp(e), x)) }
fn d(e: &E, x: &str) -> E {
    use Fun::*;
    if !has(e, x) { return N(0.0); }
    match e {
        N(_) => N(0.0),
        V(_) => N(1.0),
        Add(t) => Add(t.iter().map(|y| d(y, x)).collect()),
        Mul(t) => Add((0..t.len()).filter(|&i| has(&t[i], x)).map(|i| { let mut u = t.clone(); u[i] = d(&t[i], x); Mul(u) }).collect()),
        Pow(b, k) => match (has(b, x), has(k, x)) {
            (true, false) => Mul(vec![(**k).clone(), pow((**b).clone(), add((**k).clone(), N(-1.0))), d(b, x)]),
            (false, _) => Mul(vec![e.clone(), f(Log, (**b).clone()), d(k, x)]),
            _ => mul(e.clone(), add(mul(d(k, x), f(Log, (**b).clone())), Mul(vec![(**k).clone(), d(b, x), powi((**b).clone(), -1.0)]))),
        },
        F(g, a) => {
            let u = || (**a).clone();
            let sq = |s: f64| add(N(1.0), mul(N(s), powi(u(), 2.0)));
            let o = match g {
                Sin => f(Cos, u()), Cos => neg(f(Sin, u())), Tan => powi(f(Cos, u()), -2.0),
                Asin => powi(sq(-1.0), -0.5), Acos => neg(powi(sq(-1.0), -0.5)), Atan => powi(sq(1.0), -1.0),
                Sinh => f(Cosh, u()), Cosh => f(Sinh, u()), Tanh => add(N(1.0), neg(powi(f(Tanh, u()), 2.0))),
                Exp => e.clone(), Log => powi(u(), -1.0), Abs => f(Sign, u()), Sign | Step => N(0.0),
                Erf => Mul(vec![N(2.0), powi(v("pi"), -0.5), f(Exp, neg(powi(u(), 2.0)))]),
                Gamma => mul(e.clone(), f(Digamma, u())), LGamma => f(Digamma, u()), Digamma => f(Trigamma, u()),
                Trigamma => V("__turunan_trigamma".into()),
                Sigmoid => mul(e.clone(), add(N(1.0), neg(e.clone()))), Relu => f(Step, u()), Softplus => f(Sigmoid, u()),
            };
            mul(o, d(a, x))
        }
    }
}

// ------------------------------------------------------------------ evaluasi cepat
#[derive(Clone, Copy, Debug)]
enum Op { K(f64), X(usize), Add(usize), Mul(usize), Pow, PowI(i32), F(Fun) }
/// Ekspresi terkompilasi; variabel dibaca menurut urutan nama saat dibuat.
#[derive(Clone, Debug)]
pub struct Code { ops: Vec<Op> }
impl Code {
    pub fn new(e: &E, names: &[String], params: &[(String, f64)]) -> Result<Code, String> {
        fn go(e: &E, names: &[String], ps: &[(String, f64)], o: &mut Vec<Op>) -> Result<(), String> {
            match e {
                N(x) => o.push(Op::K(*x)),
                V(s) => {
                    if let Some(i) = names.iter().position(|n| n == s) { o.push(Op::X(i)) }
                    else if let Some(p) = ps.iter().find(|p| p.0 == *s) { o.push(Op::K(p.1)) }
                    else { match s.as_str() {
                        "pi" => o.push(Op::K(std::f64::consts::PI)), "e" => o.push(Op::K(std::f64::consts::E)), "inf" => o.push(Op::K(f64::INFINITY)),
                        "__turunan_trigamma" => return Err("turunan trigamma tidak tersedia".into()),
                        _ => return Err(format!("nilai '{}' belum diberikan; tambahkan di akhir: [\"{}\", nilai]", s, s)) } }
                }
                Add(t) => { for x in t { go(x, names, ps, o)?; } o.push(Op::Add(t.len())) }
                Mul(t) => { for x in t { go(x, names, ps, o)?; } o.push(Op::Mul(t.len())) }
                Pow(b, k) => { go(b, names, ps, o)?; if let N(q) = **k { if q.fract() == 0.0 && q.abs() < 64.0 { o.push(Op::PowI(q as i32)); return Ok(()); } } go(k, names, ps, o)?; o.push(Op::Pow) }
                F(g, a) => { go(a, names, ps, o)?; o.push(Op::F(*g)) }
            }
            Ok(())
        }
        let mut ops = vec![];
        go(e, names, params, &mut ops)?;
        Ok(Code { ops })
    }
    pub fn eval(&self, x: &[f64]) -> f64 {
        let mut st = [0.0f64; 64];
        let mut big: Vec<f64> = vec![];
        let s: &mut [f64] = if self.ops.len() > 64 { big.resize(self.ops.len(), 0.0); &mut big } else { &mut st };
        let mut p = 0;
        for o in &self.ops {
            match *o {
                Op::K(k) => { s[p] = k; p += 1 }
                Op::X(i) => { s[p] = x[i]; p += 1 }
                Op::Add(n) => { p -= n; let r = s[p..p + n].iter().sum(); s[p] = r; p += 1 }
                Op::Mul(n) => { p -= n; let r = s[p..p + n].iter().product(); s[p] = r; p += 1 }
                Op::Pow => { p -= 1; s[p - 1] = s[p - 1].powf(s[p]) }
                Op::PowI(k) => s[p - 1] = s[p - 1].powi(k),
                Op::F(g) => s[p - 1] = g.eval(s[p - 1]),
            }
        }
        s[0]
    }
}

// ------------------------------------------------------------------ antiturunan
/// a, b bila e = a*x + b dengan a, b bebas x.
fn linear(e: &E, x: &str) -> Option<(E, E)> {
    let a = diff(e, x);
    if has(&a, x) || a == N(0.0) { return None; }
    Some((a, simp(&subs(e, x, &N(0.0)))))
}
/// Koefisien polinom dalam x, dari derajat 0.
pub fn poly(e: &E, x: &str) -> Option<Vec<E>> {
    let mut c: Vec<Vec<E>> = vec![];
    let e = expand(e);
    let t = if let Add(t) = &e { t.clone() } else { vec![e.clone()] };
    for q in t {
        let fs = if let Mul(m) = &q { m.clone() } else { vec![q.clone()] };
        let (mut deg, mut rest) = (0usize, vec![]);
        for y in fs {
            match &y {
                V(s) if s == x => deg += 1,
                Pow(b, k) if **b == v(x) => match **k { N(q) if q > 0.0 && q.fract() == 0.0 && q < 200.0 => deg += q as usize, _ => return None },
                _ if has(&y, x) => return None,
                _ => rest.push(y),
            }
        }
        if c.len() <= deg { c.resize(deg + 1, vec![]); }
        c[deg].push(simp_mul(rest));
    }
    let mut c: Vec<E> = c.into_iter().map(simp_add).collect();
    while c.len() > 1 && *c.last().unwrap() == N(0.0) { c.pop(); }
    Some(c)
}
fn nums(c: &[E]) -> Option<Vec<f64>> { c.iter().map(|e| if let N(x) = e { Some(*x) } else { None }).collect() }

pub fn integral(e: &E, x: &str) -> Result<E, String> {
    let e = simp(e);
    let msg = || format!("antiturunan bentuk tertutup dari \"{}\" terhadap {} tidak ditemukan; pakai integrate(f, \"{}\", a, b) untuk nilai numeriknya", e, x, x);
    let r = simp(&anti(&e, x, 0).ok_or_else(msg)?);
    // Verifikasi: turunan hasil harus sama dengan integran.
    let mut names = BTreeSet::new();
    vars(&e, &mut names); vars(&r, &mut names); names.insert(x.into());
    let names: Vec<String> = names.into_iter().filter(|s| s != "pi" && s != "e").collect();
    let (a, b) = (Code::new(&diff(&r, x), &names, &[]).map_err(|_| msg())?, Code::new(&e, &names, &[]).map_err(|_| msg())?);
    let mut good = 0;
    for k in 0..24 {
        let p: Vec<f64> = names.iter().enumerate().map(|(i, s)| { let u = ((k * 37 + i * 61 + 11) as f64 * 0.618034).fract(); if s == x { [2.0 * u - 1.0, 6.0 * u, 0.9 * u, 40.0 * u - 20.0][k % 4] } else { 0.3 + 1.7 * u } }).collect();
        let (y, z) = (a.eval(&p), b.eval(&p));
        if !y.is_finite() || !z.is_finite() { continue; }
        if (y - z).abs() > 1e-6 * (1.0 + z.abs()) { return Err(msg()); }
        good += 1;
    }
    if good < 3 { return Err(msg()); }
    Ok(r)
}
fn anti(e: &E, x: &str, dep: usize) -> Option<E> {
    use Fun::*;
    if dep > 8 { return None; }
    let e = &simp(e);
    let xv = v(x);
    if !has(e, x) { return Some(mul(e.clone(), xv)); }
    if let Add(t) = e { return t.iter().map(|y| anti(y, x, dep)).collect::<Option<Vec<_>>>().map(Add); }
    if let Mul(t) = e {
        let (c, r): (Vec<E>, Vec<E>) = t.iter().cloned().partition(|y| !has(y, x));
        if !c.is_empty() { let mut c = c; c.push(anti(&simp_mul(r), x, dep)?); return Some(Mul(c)); }
    }
    if let Some(c) = poly(e, x) {
        return Some(Add(c.into_iter().enumerate().map(|(k, a)| Mul(vec![a, powi(xv.clone(), k as f64 + 1.0), N(1.0 / (k as f64 + 1.0))])).collect()));
    }
    match e {
        Pow(b, k) if !has(k, x) => if let Some((a, _)) = linear(b, x) {
            if **k == N(-1.0) { return Some(div(f(Log, f(Abs, (**b).clone())), a)); }
            let k1 = simp(&add((**k).clone(), N(1.0)));
            return Some(div(pow((**b).clone(), k1.clone()), mul(a, k1)));
        },
        Pow(b, k) if !has(b, x) => if let Some((a, _)) = linear(k, x) { return Some(div(e.clone(), mul(a, f(Log, (**b).clone())))); },
        F(g, u) => if let Some((a, _)) = linear(u, x) {
            let w = || (**u).clone();
            let r = match g {
                Sin => neg(f(Cos, w())), Cos => f(Sin, w()), Tan => neg(f(Log, f(Abs, f(Cos, w())))),
                Exp => e.clone(), Log => add(mul(w(), e.clone()), neg(w())), Sinh => f(Cosh, w()), Cosh => f(Sinh, w()), Tanh => f(Log, f(Cosh, w())),
                Atan => add(mul(w(), e.clone()), mul(N(-0.5), f(Log, add(N(1.0), powi(w(), 2.0))))),
                Asin => add(mul(w(), e.clone()), powi(add(N(1.0), neg(powi(w(), 2.0))), 0.5)),
                Acos => add(mul(w(), e.clone()), neg(powi(add(N(1.0), neg(powi(w(), 2.0))), 0.5))),
                Sigmoid => f(Softplus, w()), Relu => mul(N(0.5), powi(f(Relu, w()), 2.0)), Step => f(Relu, w()), Sign => f(Abs, w()), Abs => Mul(vec![N(0.5), w(), e.clone()]),
                Erf => add(mul(w(), e.clone()), mul(powi(v("pi"), -0.5), f(Exp, neg(powi(w(), 2.0))))),
                _ => return None,
            };
            return Some(div(r, a));
        } else if *g == Exp {
            // exp(a x^2 + b x + c), a < 0: fungsi galat
            if let Some(c) = poly(u, x) { if c.len() == 3 { if let N(a) = c[2] { if a < 0.0 {
                let s = N((-a).sqrt());
                let sh = Mul(vec![c[1].clone(), N(0.5 / a)]);
                let k = f(Exp, add(c[0].clone(), mul(powi(c[1].clone(), 2.0), N(-0.25 / a))));
                return Some(Mul(vec![powi(v("pi"), 0.5), N(0.5), powi(s.clone(), -1.0), k, f(Erf, mul(s, add(xv, sh)))]));
            } } } }
        },
        _ => {}
    }
    let fs = if let Mul(t) = e { t.clone() } else { vec![e.clone()] };
    // identitas trigonometri kuadrat
    if let Pow(b, k) = e { if let (F(g @ (Sin | Cos | Tan | Tanh), u), N(q)) = (&**b, &**k) { if linear(u, x).is_some() {
        let w = || (**u).clone();
        let two = f(Cos, mul(N(2.0), w()));
        match (g, *q as i32) {
            (Sin, 2) => return anti(&mul(N(0.5), add(N(1.0), neg(two))), x, dep + 1),
            (Cos, 2) => return anti(&mul(N(0.5), add(N(1.0), two)), x, dep + 1),
            (Cos, -2) => return Some(div(f(Tan, w()), linear(u, x)?.0)),
            (Tan, 2) => return Some(add(div(f(Tan, w()), linear(u, x)?.0), neg(xv))),
            (Tanh, 2) => return Some(add(xv, neg(div(f(Tanh, w()), linear(u, x)?.0)))),
            _ => {}
        }
    } } }
    // rasional: P(x) / (a x^2 + b x + c) atau P(x) / (a x + b), koefisien angka
    let (den, top): (Vec<E>, Vec<E>) = fs.iter().cloned().partition(|y| matches!(y, Pow(b, k) if **k == N(-1.0) && poly(b, x).map_or(false, |c| c.len() > 1)));
    if den.len() == 1 || den.len() == 2 {
        let dn = simp_mul(den.iter().map(|q| if let Pow(b, _) = q { (**b).clone() } else { N(1.0) }).collect());
        if let (Some(p), Some(q)) = (poly(&simp_mul(top), x).and_then(|c| nums(&c)), poly(&dn, x).and_then(|c| nums(&c))) { if q.len() == 2 || q.len() == 3 { return Some(rational(p, &q, x)); } }
    }
    // 1/sqrt(a - b x^2)
    if let Pow(b, k) = e { if **k == N(-0.5) { if let Some(c) = poly(b, x).and_then(|c| nums(&c)) { if c.len() == 3 && c[1] == 0.0 && c[0] > 0.0 && c[2] < 0.0 {
        let s = (-c[2]).sqrt();
        return Some(mul(N(1.0 / s), f(Asin, mul(N(s / c[0].sqrt()), xv))));
    } } } }
    // exp(ax + b) * sin/cos(cx + d)
    if let [F(Exp, p), F(g @ (Sin | Cos), q)] | [F(g @ (Sin | Cos), q), F(Exp, p)] = &fs[..] {
        if let (Some((a, _)), Some((c, _))) = (linear(p, x), linear(q, x)) {
            let (s, co) = (f(Sin, (**q).clone()), f(Cos, (**q).clone()));
            let r = if *g == Sin { add(mul(a.clone(), s), neg(mul(c.clone(), co))) } else { add(mul(a.clone(), co), mul(c.clone(), s)) };
            return Some(div(mul(f(Exp, (**p).clone()), r), add(powi(a, 2.0), powi(c, 2.0))));
        }
    }
    // substitusi u = g(x)
    let mut cand = vec![];
    fn inner(e: &E, x: &str, c: &mut Vec<E>) {
        match e {
            Add(t) | Mul(t) => t.iter().for_each(|y| inner(y, x, c)),
            Pow(a, b) => { for y in [&**a, &**b] { if has(y, x) && *y != v(x) { c.push(y.clone()); } inner(y, x, c); } }
            F(_, a) => { if has(a, x) && **a != v(x) { c.push((**a).clone()); } c.push(e.clone()); inner(a, x, c); }
            _ => {}
        }
    }
    inner(e, x, &mut cand);
    for u in cand {
        let du = diff(&u, x);
        if du == N(0.0) || linear(&u, x).is_some() || u == *e { continue; }
        let q = simp(&div(e.clone(), du));
        let r = simp(&replace(&q, &u, &v("__u")));
        if !has(&r, x) && has(&r, "__u") || !has(&r, x) { if let Some(z) = anti(&r, "__u", dep + 1) { return Some(subs(&z, "__u", &u)); } }
    }
    // integrasi parsial: polinom * g
    let (pf, gf): (Vec<E>, Vec<E>) = fs.iter().cloned().partition(|y| poly(y, x).is_some());
    let p = simp_mul(pf.clone());
    if gf.len() == 1 {
        let g = &gf[0];
        if matches!(g, F(Log | Atan | Asin | Acos | Erf, _)) || matches!(g, Pow(b, k) if matches!(**b, F(Log, _)) && is_int(k) && !matches!(**k, N(q) if q < 0.0)) {
            let q = simp(&anti(&p, x, dep + 1)?);
            return Some(add(mul(q.clone(), g.clone()), neg(anti(&expand(&mul(q, diff(g, x))), x, dep + 1)?)));
        }
        if !pf.is_empty() {
            let gi = simp(&anti(g, x, dep + 1)?);
            let dp = diff(&p, x);
            return Some(add(mul(p, gi.clone()), neg(anti(&expand(&mul(dp, gi)), x, dep + 1)?)));
        }
    }
    let ex = expand(e);
    if ex != *e { return anti(&ex, x, dep + 1); }
    None
}
fn rational(mut p: Vec<f64>, q: &[f64], x: &str) -> E {
    let xv = v(x);
    let (m, mut out) = (q.len() - 1, vec![]);
    while p.len() > m {
        let k = p.len() - 1 - m;
        let c = p.last().unwrap() / q[m];
        for i in 0..=m { p[k + i] -= c * q[i]; }
        p.pop();
        out.push(mul(N(c / (k as f64 + 1.0)), powi(xv.clone(), k as f64 + 1.0)));
    }
    p.resize(m, 0.0);
    let qe = Add(q.iter().enumerate().map(|(i, c)| mul(N(*c), powi(xv.clone(), i as f64))).collect());
    let la = |a: E| f(Fun::Log, f(Fun::Abs, a));
    if m == 1 { out.push(mul(N(p[0] / q[1]), la(qe))); return Add(out); }
    let (a, b, c) = (q[2], q[1], q[0]);
    let dis = b * b - 4.0 * a * c;
    if dis > 1e-12 * b * b.max(1.0) {
        let s = dis.sqrt();
        let (r1, r2) = ((-b + s) / (2.0 * a), (-b - s) / (2.0 * a));
        for (r, o) in [(r1, r2), (r2, r1)] { out.push(mul(N((p[0] + p[1] * r) / (a * (r - o))), la(add(xv.clone(), N(-r))))); }
    } else {
        let h = p[1] / (2.0 * a);
        let k = p[0] - h * b;
        out.push(mul(N(h), la(qe)));
        let w = add(mul(N(2.0 * a), xv), N(b));
        if dis < -1e-12 { let s = (-dis).sqrt(); out.push(mul(N(2.0 * k / s), f(Fun::Atan, mul(N(1.0 / s), w)))); } else { out.push(mul(N(-2.0 * k), powi(w, -1.0))); }
    }
    Add(out)
}
/// Polinom Taylor derajat k di sekitar a.
pub fn taylor(e: &E, x: &str, a: f64, k: usize) -> Result<E, String> {
    let (mut g, mut t, mut fac) = (simp(e), vec![], 1.0);
    let h = simp(&add(v(x), N(-a)));
    for i in 0..=k {
        if i > 0 { g = diff(&g, x); fac *= i as f64; }
        let c = simp(&subs(&g, x, &N(a)));
        // koefisien angka bila mungkin, tetap simbolik bila memuat parameter
        let mut s = BTreeSet::new();
        vars(&c, &mut s);
        s.remove("pi"); s.remove("e");
        let c = if s.is_empty() { let y = Code::new(&c, &[], &[])?.eval(&[]); if !y.is_finite() { return Err(format!("taylor: turunan ke-{} tidak terdefinisi di {} = {}", i, x, a)); } N(y / fac) } else { mul(c, N(1.0 / fac)) };
        t.push(mul(c, powi(h.clone(), i as f64)));
    }
    Ok(simp(&Add(t)))
}
