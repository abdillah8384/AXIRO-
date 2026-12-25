//! Blok `system ... end`: persamaan keadaan ditulis seperti di buku, linear maupun nonlinear.
//!
//! ```text
//! system Bandul
//!     state th, w
//!     input u
//!     param g = 9.81, l = 1, b = 0.1
//!     th' = w
//!     w'  = -g/l*sin(th) - b*w + u
//!     y = th
//! end
//! ```
//! Bentuk matriks `x' = A*x + B*u`, sistem diskret `x+ = ...`, sistem statik (tanpa state), turunan kedua
//! `q'' = ...`, dan huruf Yunani juga diterima.

use std::collections::{BTreeMap, BTreeSet};

use super::lti::{Ss, R};
use crate::bytecode::Value;
use crate::aml::dsl::{lex, parse_expr, Ast};
use crate::symbolic::{self as sy, Code, Fun, E};
use crate::tensor::Tensor as M;

/// Sistem dengan f(x, u, t) dan h(x, u, t) simbolik.
#[derive(Clone, Debug, Default)]
pub struct Sys { pub f: Vec<E>, pub h: Vec<E>, pub x: Vec<String>, pub u: Vec<String>, pub y: Vec<String>, pub ps: Vec<(String, f64)>, pub ts: f64 }

/// Isi blok apa adanya; nama yang bukan milik blok diambil dari program.
#[derive(Clone, Debug, Default)]
pub struct Tpl { pub name: String, lines: Vec<(usize, String)>, pub captures: Vec<String> }

const GREEK: &[(&str, &str)] = &[("α", "alpha"), ("β", "beta"), ("γ", "gamma"), ("δ", "delta"), ("ε", "eps"), ("ζ", "zeta"), ("η", "eta"), ("θ", "theta"), ("κ", "kappa"), ("λ", "lambda"), ("μ", "mu"), ("ν", "nu"), ("ξ", "xi"), ("ρ", "rho"), ("σ", "sigma"), ("τ", "tau"), ("φ", "phi"), ("ϕ", "phi"), ("ψ", "psi"), ("ω", "omega"), ("Ω", "Omega"), ("Δ", "Delta"), ("Σ", "Sigma"), ("Γ", "Gamma"), ("π", "pi"),
    ("ẋ", "x'"), ("ẍ", "x''"), ("ẏ", "y'"), ("ż", "z'"), ("ṡ", "s'"), ("ṗ", "p'"), ("ṙ", "r'"), ("ẇ", "w'"), ("ṁ", "m'"), ("ḣ", "h'"), ("ṫ", "t'"), ("\u{0307}", "'"), ("\u{0308}", "''"),
    ("·", "*"), ("×", "*"), ("−", "-"), ("²", "^2"), ("³", "^3"), ("⁻¹", "^-1"), ("ᵀ", "'"), ("√", "sqrt"), ("∞", "inf"), ("₀", "0"), ("₁", "1"), ("₂", "2"), ("₃", "3"), ("₄", "4"), ("₅", "5"), ("₆", "6"), ("₇", "7"), ("₈", "8"), ("₉", "9")];
pub fn plain(s: &str) -> String { let mut s = s.to_string(); for (a, b) in GREEK { if s.contains(a) { s = s.replace(a, b); } } s }

fn words(s: &str) -> Vec<String> { s.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).filter(|w| w.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')).map(String::from).collect() }
const KNOWN: &[&str] = &["sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "exp", "log", "ln", "abs", "sign", "step", "sqrt", "sat", "sigmoid", "relu", "min", "max", "pi", "inf", "t", "T", "eye", "zeros", "diag"];

/// Pecah pada koma di luar kurung.
pub fn split(s: &str) -> Vec<String> { let (mut o, mut d, mut c) = (vec![], 0, String::new()); for ch in s.chars() { match ch { '(' | '[' | '{' => d += 1, ')' | ']' | '}' => d -= 1, ',' if d == 0 => { o.push(c.trim().to_string()); c.clear(); continue; } _ => {} } c.push(ch); } if !c.trim().is_empty() { o.push(c.trim().to_string()); } o }

/// Sisi kiri persamaan: (nama, jenis) dengan jenis 0 = biasa, 1 = turunan / langkah berikutnya, 2 = turunan kedua.
fn left(l: &str) -> Option<(String, u8, bool)> {
    let l = l.trim();
    let (n, k, d) = if let Some(n) = l.strip_suffix("''") { (n, 2, false) } else if let Some(n) = l.strip_suffix('\'') { (n, 1, false) } else if let Some(n) = l.strip_suffix('+') { (n, 1, true) } else { (l, 0, false) };
    let n = n.trim().replace(['[', ']'], "");
    (!n.is_empty() && n.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') && !n.starts_with(|c: char| c.is_ascii_digit())).then(|| (n, k, d))
}
fn eq_split(s: &str) -> Option<(&str, &str)> { let i = s.find('=')?; (!s[i + 1..].starts_with('=')).then(|| (&s[..i], &s[i + 1..])) }

pub fn parse(name: &str, body: &[(usize, String)]) -> R<Tpl> {
    let mut lines: Vec<(usize, String)> = vec![];
    for (n, l) in body { lines.push((*n, plain(l))); }
    let (mut own, mut used) = (BTreeSet::new(), BTreeSet::new());
    for (n, l) in &lines {
        let at = |e: &str| format!("system {}, baris {}: {}", name, n, e);
        let (w, rest) = l.split_once(' ').unwrap_or((l, ""));
        match w {
            "state" | "input" | "output" | "disturbance" => for v in split(rest) { let (n, k) = v.split_once('[').map(|(a, b)| (a, Some(b))).unwrap_or((&v, None)); own.insert(n.trim().to_string()); if let Some(k) = k { used.extend(words(k)); } }
            "param" => for v in split(rest) { let Some((n, e)) = eq_split(&v) else { return Err(at("format: param g = 9.81, l = 1")) }; own.insert(n.trim().to_string()); used.extend(words(e)); },
            "sample" => used.extend(words(rest)),
            _ => { let Some((a, b)) = eq_split(l) else { return Err(at("baris harus berupa state, input, output, param, sample, atau persamaan (x1' = ..., y = ...)")) }; let Some((n, ..)) = left(a) else { return Err(at(&format!("sisi kiri '{}' tidak dikenal; tulis x' (kontinu), x+ (diskret), atau nama keluaran", a.trim()))) }; own.insert(n); used.extend(words(b)); }
        }
    }
    // x1, x2, ... milik state x[n]
    let base = |w: &String| own.contains(w) || own.contains(w.trim_end_matches(|c: char| c.is_ascii_digit())) || own.contains(&format!("{}1", w)) || (w.starts_with('d') && own.contains(&w[1..]));
    let captures = used.into_iter().filter(|w| !base(w) && !KNOWN.contains(&w.as_str())).collect();
    Ok(Tpl { name: name.into(), lines, captures })
}

/// Matriks ekspresi simbolik.
#[derive(Clone, Debug)]
struct X { r: usize, c: usize, d: Vec<E> }
impl X {
    fn one(e: E) -> X { X { r: 1, c: 1, d: vec![e] } }
    fn k(m: &M) -> X { X { r: m.rows, c: m.cols, d: m.data.iter().map(|v| E::N(*v)).collect() } }
    fn map(&self, f: impl Fn(&E) -> E) -> X { X { r: self.r, c: self.c, d: self.d.iter().map(f).collect() } }
    fn zip(&self, o: &X, f: impl Fn(E, E) -> E) -> R<X> {
        let (a, b) = (self.d.len() == 1, o.d.len() == 1);
        if !a && !b && (self.r, self.c) != (o.r, o.c) { return Err(format!("ukuran tidak cocok: {}x{} dengan {}x{}", self.r, self.c, o.r, o.c)); }
        let (r, c) = if a { (o.r, o.c) } else { (self.r, self.c) };
        Ok(X { r, c, d: (0..r * c).map(|i| f(self.d[if a { 0 } else { i }].clone(), o.d[if b { 0 } else { i }].clone())).collect() })
    }
}
fn neg(e: E) -> E { E::Mul(vec![E::N(-1.0), e]) }
fn mul(a: &X, b: &X) -> R<X> {
    if a.d.len() == 1 || b.d.len() == 1 { return a.zip(b, |p, q| E::Mul(vec![p, q])); }
    if a.c != b.r { return Err(format!("ukuran perkalian tidak cocok: {}x{} * {}x{}", a.r, a.c, b.r, b.c)); }
    let mut d = vec![];
    for i in 0..a.r { for j in 0..b.c { d.push(E::Add((0..a.c).filter(|k| a.d[i * a.c + k] != E::N(0.0) && b.d[k * b.c + j] != E::N(0.0)).map(|k| E::Mul(vec![a.d[i * a.c + k].clone(), b.d[k * b.c + j].clone()])).collect())); } }
    for e in &mut d { if matches!(e, E::Add(v) if v.is_empty()) { *e = E::N(0.0); } }
    Ok(X { r: a.r, c: b.c, d })
}
fn walk(a: &Ast, env: &BTreeMap<String, X>) -> R<X> {
    let go = |a: &Ast| walk(a, env);
    Ok(match a {
        Ast::Num(v) => X::one(E::N(*v)),
        Ast::Id(n) => env.get(n).cloned().or_else(|| match n.as_str() { "pi" => Some(X::one(E::N(std::f64::consts::PI))), "t" => Some(X::one(E::V("t".into()))), "inf" => Some(X::one(E::N(f64::INFINITY))), _ => None }).ok_or_else(|| format!("'{}' tidak dikenal", n))?,
        Ast::Neg(x) => go(x)?.map(|e| neg(e.clone())),
        Ast::Bin(o, x, y) => {
            let (p, q) = (go(x)?, go(y)?);
            match *o {
                "+" => p.zip(&q, |a, b| E::Add(vec![a, b]))?, "-" => p.zip(&q, |a, b| E::Add(vec![a, neg(b)]))?,
                "*" | "@" => mul(&p, &q)?,
                "/" => { if q.d.len() != 1 { return Err("pembagi harus skalar".into()); } p.zip(&q, |a, b| E::Mul(vec![a, E::Pow(Box::new(b), Box::new(E::N(-1.0)))]))? }
                _ => { if q.d.len() != 1 { return Err("pangkat harus skalar".into()); } p.zip(&q, |a, b| E::Pow(Box::new(a), Box::new(b)))? }
            }
        }
        Ast::Index(x, ix) => {
            let v = go(x)?;
            let mut k = vec![];
            for i in ix { match go(i)?.d[..] { [E::N(n)] if n >= 1.0 && n.fract() == 0.0 => k.push(n as usize - 1), _ => return Err("indeks x[1], x[2], ... harus bilangan bulat mulai dari 1".into()) } }
            let p = match k[..] { [i] if v.r == 1 || v.c == 1 => i, [i, j] if j < v.c => i * v.c + j, _ => return Err("jumlah indeks tidak cocok".into()) };
            X::one(v.d.get(p).cloned().ok_or("indeks di luar ukuran")?)
        }
        Ast::Block(rows) => {
            let mut o: Vec<Vec<E>> = vec![];
            for row in rows { let p = row.iter().map(&go).collect::<R<Vec<_>>>()?; let h = p[0].r; if p.iter().any(|x| x.r != h) { return Err("tinggi blok matriks berbeda".into()); } for i in 0..h { o.push(p.iter().flat_map(|x| x.d[i * x.c..(i + 1) * x.c].to_vec()).collect()); } }
            let c = o[0].len();
            if o.iter().any(|l| l.len() != c) { return Err("lebar baris matriks berbeda".into()); }
            X { r: o.len(), c, d: o.into_iter().flatten().collect() }
        }
        Ast::Call(f, v) => {
            let x = go(&v[0])?;
            let g = |f: Fun| move |e: &E| E::F(f, Box::new(e.clone()));
            match f.as_str() {
                "T" => X { r: x.c, c: x.r, d: (0..x.c).flat_map(|j| (0..x.r).map(move |i| (i, j))).map(|(i, j)| x.d[i * x.c + j].clone()).collect() },
                "sqrt" => x.map(|e| E::Pow(Box::new(e.clone()), Box::new(E::N(0.5)))),
                "sum" => X::one(E::Add(x.d.clone())),
                "min" | "max" => { let s = if f == "max" { 1.0 } else { -1.0 }; let mut a = x; for y in &v[1..] { let b = go(y)?; a = a.zip(&b, |a, b| E::Mul(vec![E::N(0.5), E::Add(vec![a.clone(), b.clone(), E::Mul(vec![E::N(s), E::F(Fun::Abs, Box::new(E::Add(vec![a, neg(b)])))])])]))?; } a }
                "eye" => { let n = match x.d[..] { [E::N(n)] => n as usize, _ => return Err("eye(n)".into()) }; X { r: n, c: n, d: (0..n * n).map(|k| E::N((k / n == k % n) as u8 as f64)).collect() } }
                n => match n { "sin" => x.map(g(Fun::Sin)), "cos" => x.map(g(Fun::Cos)), "tan" => x.map(g(Fun::Tan)), "atan" => x.map(g(Fun::Atan)), "sinh" => x.map(g(Fun::Sinh)), "cosh" => x.map(g(Fun::Cosh)), "tanh" => x.map(g(Fun::Tanh)), "exp" => x.map(g(Fun::Exp)), "log" => x.map(g(Fun::Log)), "abs" => x.map(g(Fun::Abs)), "relu" => x.map(g(Fun::Relu)), "sigmoid" => x.map(g(Fun::Sigmoid)), "sign" => x.map(g(Fun::Sign)), "asin" => x.map(g(Fun::Asin)), "acos" => x.map(g(Fun::Acos)),
                    // sat(x): batas -1..1
                    "sat" => x.map(|e| { let a = |k: f64| E::F(Fun::Abs, Box::new(E::Add(vec![e.clone(), E::N(k)]))); E::Mul(vec![E::N(0.5), E::Add(vec![a(1.0), neg(a(-1.0))])]) }), _ => return Err(format!("fungsi '{}' tidak tersedia di blok system", n)) },
            }
        }
        _ => return Err("bentuk ini tidak dikenal di blok system".into()),
    })
}

fn expr(s: &str, env: &BTreeMap<String, X>) -> R<X> { walk(&parse_expr(&lex(s)?, &[])?, env) }

pub fn bind(t: &Tpl, vals: Vec<Value>) -> R<Sys> {
    let mut env: BTreeMap<String, X> = BTreeMap::new();
    let mut ps: Vec<(String, f64)> = vec![];
    for (n, v) in t.captures.iter().zip(vals) {
        match v {
            Value::Scalar(x) => { env.insert(n.clone(), X::one(E::V(n.clone()))); ps.push((n.clone(), x)); }
            Value::Tensor(m) => { env.insert(n.clone(), X::k(&m)); }
            Value::List(l) => { let d: Option<Vec<f64>> = l.iter().map(|v| if let Value::Scalar(x) = v { Some(*x) } else { None }).collect(); env.insert(n.clone(), X::k(&M::from_vec(l.len(), 1, d.ok_or_else(|| format!("system {}: '{}' harus berisi angka", t.name, n))?))); }
            _ => return Err(format!("system {}: '{}' harus angka atau matriks", t.name, n)),
        }
    }
    let mut s = Sys::default();
    let num = |e: &str, env: &BTreeMap<String, X>, ps: &[(String, f64)]| -> R<X> { let x = expr(e, env)?; Ok(X { r: x.r, c: x.c, d: x.d.iter().map(|e| Code::new(e, &[], ps).map(|c| E::N(c.eval(&[])))).collect::<R<_>>()? }) };
    let mut eqs: Vec<(usize, String, u8, String)> = vec![];
    let mut discrete = None;
    let mut size: Vec<(String, usize, u8)> = vec![];
    for (ln, l) in &t.lines {
        let at = |e: String| format!("system {}, baris {}: {}", t.name, ln, e);
        let (w, rest) = l.split_once(' ').unwrap_or((l, ""));
        match w {
            "state" | "input" | "output" | "disturbance" => for v in split(rest) {
                let (n, k) = match v.split_once('[') { Some((n, k)) => { let x = num(k.trim_end_matches(']'), &env, &ps).map_err(at)?; (n.trim().to_string(), Some(match x.d[..] { [E::N(k)] if k >= 1.0 && k.fract() == 0.0 => k as usize, _ => return Err(at("ukuran harus bilangan bulat positif".into())) })) } None => (v.clone(), None) };
                size.push((n, k.unwrap_or(0), match w { "state" => 0, "output" => 2, _ => 1 }));
            },
            "param" => for v in split(rest) { let (n, e) = eq_split(&v).unwrap(); let n = n.trim().to_string(); let x = num(e, &env, &ps).map_err(at)?; if let [E::N(k)] = x.d[..] { env.insert(n.clone(), X::one(E::V(n.clone()))); ps.push((n, k)); } else { env.insert(n, x); } },
            "sample" => { let x = num(rest, &env, &ps).map_err(at)?; if let [E::N(k)] = x.d[..] { s.ts = k; } }
            _ => { let (a, b) = eq_split(l).unwrap(); let (n, k, d) = left(a).unwrap(); if k == 1 { if discrete.is_some_and(|q| q != d) { return Err(at("jangan mencampur x' dan x+ dalam satu sistem".into())); } discrete = Some(d); } eqs.push((*ln, n, k, b.to_string())); }
        }
    }
    if discrete == Some(true) && s.ts == 0.0 { s.ts = 1.0; }
    if discrete != Some(true) && s.ts > 0.0 { return Err(format!("system {}: 'sample' hanya untuk sistem diskret (x+ = ...)", t.name)); }
    // q'' = ... memperkenalkan keadaan dq
    let second: Vec<String> = eqs.iter().filter(|e| e.2 == 2).map(|e| e.1.clone()).collect();
    for q in &second { if !size.iter().any(|z| z.2 == 0 && z.0 == *q) { size.push((q.clone(), 0, 0)); } size.push((format!("d{}", q), size.iter().find(|z| z.0 == *q).unwrap().1, 0)); }
    let mut names: Vec<(String, Vec<String>)> = vec![];
    for (n, k, kind) in &size {
        let v: Vec<String> = if *k == 0 { vec![n.clone()] } else { (1..=*k).map(|i| format!("{}{}", n, i)).collect() };
        if *kind < 2 { env.insert(n.clone(), X { r: v.len(), c: 1, d: v.iter().map(|s| E::V(s.clone())).collect() }); for s in &v { env.insert(s.clone(), X::one(E::V(s.clone()))); } }
        match kind { 0 => s.x.extend(v.clone()), 1 => s.u.extend(v.clone()), _ => {} }
        names.push((n.clone(), v));
    }
    let fix = |e: &str| { let mut e = e.to_string(); for q in &second { e = e.replace(&format!("{}'", q), &format!("d{}", q)); } e };
    let mut f: BTreeMap<String, E> = BTreeMap::new();
    let mut outs: Vec<(String, E)> = vec![];
    for (ln, n, k, e) in &eqs {
        let at = |e: String| format!("system {}, baris {}: {}", t.name, ln, e);
        let x = expr(&fix(e), &env).map_err(at)?;
        if *k == 0 {
            let known = names.iter().find(|q| q.0 == *n);
            if let Some((_, v)) = known { if x.d.len() != v.len() && x.d.len() != 1 { return Err(at(format!("'{}' punya {} unsur, sisi kanan {}", n, v.len(), x.d.len()))); } }
            let is_out = size.iter().any(|z| z.2 == 2 && z.0 == *n) || (!size.iter().any(|z| z.2 == 2) && (n.starts_with('y') || n.starts_with('z')));
            // Persamaan biasa yang bukan keluaran adalah singkatan
            if is_out { let v = if x.d.len() == 1 { vec![n.clone()] } else { (1..=x.d.len()).map(|i| format!("{}{}", n, i)).collect() }; for (a, b) in v.into_iter().zip(&x.d) { outs.push((a, b.clone())); } }
            env.insert(n.clone(), x);
            continue;
        }
        let key = if *k == 2 { format!("d{}", n) } else { n.clone() };
        let v = names.iter().find(|q| q.0 == key).map(|q| q.1.clone()).or_else(|| s.x.contains(&key).then(|| vec![key.clone()])).ok_or_else(|| at(format!("'{}' belum dideklarasikan sebagai state", key)))?;
        if x.d.len() != v.len() { return Err(at(format!("{}' punya {} unsur, tetapi sisi kanan {}", key, v.len(), x.d.len()))); }
        for (a, b) in v.iter().zip(x.d) { if f.insert(a.clone(), b).is_some() { return Err(at(format!("persamaan untuk {} ditulis dua kali", a))); } }
        if *k == 2 { for (a, b) in names.iter().find(|q| q.0 == *n).unwrap().1.iter().zip(&v) { f.insert(a.clone(), E::V(b.clone())); } }
    }
    for x in &s.x { s.f.push(sy::simp(f.get(x).ok_or_else(|| format!("system {}: persamaan {}{} belum ada", t.name, x, if s.ts > 0.0 { "+" } else { "'" }))?)); }
    if outs.is_empty() { for x in &s.x { outs.push((x.clone(), E::V(x.clone()))); } }
    for (n, e) in outs { s.y.push(n); s.h.push(sy::simp(&e)); }
    s.ps = ps;
    Ok(s)
}

impl Sys {
    pub fn vars(&self) -> Vec<String> { self.x.iter().chain(&self.u).cloned().chain(["t".into()]).collect() }
    pub fn code(&self, e: &[E]) -> R<Vec<Code>> { let v = self.vars(); e.iter().map(|e| Code::new(e, &v, &self.ps)).collect() }
    pub fn jac(&self, e: &[E], by: &[String]) -> Vec<E> { e.iter().flat_map(|e| by.iter().map(move |x| sy::diff(e, x))).collect() }
    /// Matriks A, B, C, D di titik (x, u).
    pub fn linearize(&self, x: &[f64], u: &[f64]) -> R<Ss> {
        if x.len() != self.x.len() || u.len() != self.u.len() { return Err(format!("titik kerja: butuh {} keadaan dan {} masukan", self.x.len(), self.u.len())); }
        let mut p: Vec<f64> = x.iter().chain(u).copied().collect();
        p.push(0.0);
        let at = |e: Vec<E>, r: usize, c: usize| -> R<M> { let d: Vec<f64> = self.code(&e)?.iter().map(|k| k.eval(&p)).collect(); if d.iter().any(|v| !v.is_finite()) { return Err("turunan tidak terdefinisi di titik kerja".into()); } Ok(M::from_vec(r, c, d)) };
        let (n, m, q) = (self.x.len(), self.u.len(), self.h.len());
        Ok(Ss { a: at(self.jac(&self.f, &self.x), n, n)?, b: at(self.jac(&self.f, &self.u), n, m)?, c: at(self.jac(&self.h, &self.x), q, n)?, d: at(self.jac(&self.h, &self.u), q, m)?, ts: self.ts })
    }
    /// Matriks tetap bila sistemnya memang linear (tanpa suku konstan dan tanpa t).
    pub fn linear(&self) -> Option<Ss> {
        let mut names: Vec<&String> = self.x.iter().chain(&self.u).collect();
        let tt = "t".to_string();
        names.push(&tt);
        for e in self.jac(&self.f, &self.vars()).iter().chain(&self.jac(&self.h, &self.vars())) { if names.iter().any(|n| sy::has(e, n)) { return None; } }
        let zero = vec![0.0; self.x.len() + self.u.len() + 1];
        let c = self.code(&self.f.iter().chain(&self.h).cloned().collect::<Vec<_>>()).ok()?;
        if c.iter().any(|k| !(k.eval(&zero).abs() < 1e-14)) || self.f.iter().chain(&self.h).any(|e| sy::has(e, "t")) { return None; }
        self.linearize(&zero[..self.x.len()], &zero[..self.u.len()]).ok()
    }
    pub fn latex(&self) -> String {
        let name = |s: &str| { let k = s.trim_end_matches(|c: char| c.is_ascii_digit()); let (b, i) = (k, &s[k.len()..]); let g = if ["alpha", "beta", "gamma", "delta", "zeta", "eta", "theta", "kappa", "lambda", "mu", "nu", "xi", "rho", "sigma", "tau", "phi", "psi", "omega", "Omega", "Delta"].contains(&b) { format!("\\{}", b) } else { b.to_string() }; if i.is_empty() { g } else { format!("{}_{{{}}}", g, i) } };
        let mut o = String::from("\\begin{aligned}\n");
        for (x, f) in self.x.iter().zip(&self.f) { o += &if self.ts > 0.0 { format!("{}[k+1] &= {} \\\\\n", name(x), sy::latex(f)) } else { format!("\\dot{{{}}} &= {} \\\\\n", name(x), sy::latex(f)) }; }
        for (y, h) in self.y.iter().zip(&self.h) { o += &format!("{} &= {} \\\\\n", name(y), sy::latex(h)); }
        o + "\\end{aligned}"
    }
    /// Turunan Lie L_f h.
    pub fn lie(&self, h: &E, f: &[E]) -> E { sy::simp(&E::Add(self.x.iter().zip(f).map(|(x, f)| E::Mul(vec![sy::diff(h, x), f.clone()])).collect())) }
}
