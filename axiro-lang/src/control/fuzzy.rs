//! Logika fuzzy: blok `fuzzy ... end` dengan aturan seperti kalimat, dan ANFIS yang dilatih dari data.
//!
//! ```text
//! fuzzy Suhu
//!     input e in -10..10: neg = tri(-10, -10, 0), nol = tri(-5, 0, 5), pos = tri(0, 10, 10)
//!     output u in -1..1: turun = tri(-1, -1, 0), tetap = tri(-0.5, 0, 0.5), naik = tri(0, 1, 1)
//!     rule if e is neg then u is turun
//!     rule if e is pos and de is not neg then u is naik weight 0.8
//! end
//! ```
//! Keluaran Sugeno ditulis sebagai rumus: `output u: kecil = 0.1, besar = 2*e + 1`.
//!
//! Rujukan: Mamdani & Assilian (1975); Takagi & Sugeno (1985); Jang, IEEE Trans. SMC 23 (1993).
use super::lti::R;
use super::sys::{plain, split};
use crate::linalg as la;
use crate::symbolic::{parse as sym, Code};
use crate::tensor::Tensor as M;

#[derive(Clone, Debug)]
pub enum Mf { Tri(f64, f64, f64), Trap(f64, f64, f64, f64), Gauss(f64, f64), Bell(f64, f64, f64), Sig(f64, f64) }
impl Mf {
    pub fn eval(&self, x: f64) -> f64 {
        match *self {
            Mf::Tri(a, b, c) => Mf::Trap(a, b, b, c).eval(x),
            // Bahu: sisi yang tegak berarti penuh sampai ke luar rentang
            Mf::Trap(a, b, c, d) => { let l = if a == b { 1.0 } else { ((x - a) / (b - a)).clamp(0.0, 1.0) }; let r = if c == d { 1.0 } else { ((d - x) / (d - c)).clamp(0.0, 1.0) }; l.min(r) }
            Mf::Gauss(c, s) => (-0.5 * ((x - c) / s).powi(2)).exp(),
            Mf::Bell(a, b, c) => 1.0 / (1.0 + ((x - c) / a).abs().powf(2.0 * b)),
            Mf::Sig(a, c) => 1.0 / (1.0 + (-a * (x - c)).exp()),
        }
    }
    fn parse(s: &str, num: &dyn Fn(&str) -> R<f64>) -> R<Mf> {
        let (f, a) = s.trim().split_once('(').ok_or_else(|| format!("'{}': tulis tri(a, b, c), trap(a, b, c, d), gauss(pusat, lebar), bell(a, b, c), atau sig(a, c)", s))?;
        let v: Vec<f64> = split(a.trim_end().trim_end_matches(')')).iter().map(|x| num(x)).collect::<R<_>>()?;
        Ok(match (f.trim(), &v[..]) {
            ("tri", [a, b, c]) if a <= b && b <= c => Mf::Tri(*a, *b, *c), ("trap", [a, b, c, d]) if a <= b && b <= c && c <= d => Mf::Trap(*a, *b, *c, *d),
            ("gauss", [c, s]) if *s > 0.0 => Mf::Gauss(*c, *s), ("bell", [a, b, c]) if *a > 0.0 => Mf::Bell(*a, *b, *c), ("sig", [a, c]) => Mf::Sig(*a, *c),
            _ => return Err(format!("fungsi keanggotaan '{}' tidak sah (titik harus menaik)", s.trim())),
        })
    }
}
#[derive(Clone, Debug)]
pub struct Var { pub name: String, pub lo: f64, pub hi: f64, pub sets: Vec<(String, Mf)> }
#[derive(Clone, Debug)]
pub struct Rule { /** (masukan, himpunan, dibalik) */ when: Vec<(usize, usize, bool)>, or: bool, /** (keluaran, himpunan) */ then: Vec<(usize, usize)>, w: f64 }
#[derive(Clone, Debug)]
pub enum Outs { Mamdani(Vec<Var>), Sugeno(Vec<(String, Vec<(String, Code)>)>) }
#[derive(Clone, Debug)]
pub struct Fuzzy { pub inputs: Vec<Var>, pub outs: Outs, pub rules: Vec<Rule> }

pub fn parse(name: &str, body: &[(usize, String)]) -> R<Fuzzy> {
    let num = |s: &str| -> R<f64> { Ok(Code::new(&sym(s)?, &[], &[])?.eval(&[])) };
    let (mut inputs, mut mam, mut sug): (Vec<Var>, Vec<Var>, Vec<(String, Vec<(String, Code)>)>) = (vec![], vec![], vec![]);
    let mut raw = vec![];
    // masukan dulu: rumus Sugeno memakai namanya
    for pass in 0..2 { for (ln, l) in body {
        let l = plain(l);
        let at = |e: String| format!("fuzzy {}, baris {}: {}", name, ln, e);
        let (w, rest) = l.split_once(' ').unwrap_or((&l, ""));
        match (w, pass) {
            ("input", 0) | ("output", 1) => {
                let (head, sets) = rest.split_once(':').ok_or_else(|| at("format: input e in -10..10: neg = tri(-10, -10, 0), ...".into()))?;
                let (n, range) = match head.split_once(" in ") { Some((n, r)) => { let (a, b) = r.split_once("..").ok_or_else(|| at("rentang ditulis lo..hi".into()))?; (n.trim(), Some((num(a).map_err(at)?, num(b).map_err(at)?))) } None => (head.trim(), None) };
                let mut parts = vec![];
                for s in split(sets) { let (a, b) = s.split_once('=').ok_or_else(|| at(format!("'{}': tulis nama = tri(...)", s)))?; parts.push((a.trim().to_string(), b.trim().to_string())); }
                let shape = |b: &str| ["tri(", "trap(", "gauss(", "bell(", "sig("].iter().any(|f| b.starts_with(f));
                if w == "input" || parts.iter().all(|p| shape(&p.1)) {
                    let (lo, hi) = range.ok_or_else(|| at(format!("rentang '{}' belum ada: {} in lo..hi", n, n)))?;
                    let v = Var { name: n.into(), lo, hi, sets: parts.iter().map(|(a, b)| Ok((a.clone(), Mf::parse(b, &num)?))).collect::<R<_>>().map_err(at)? };
                    if w == "input" { inputs.push(v); } else { mam.push(v); }
                } else {
                    let names: Vec<String> = inputs.iter().map(|v| v.name.clone()).collect();
                    sug.push((n.into(), parts.iter().map(|(a, b)| Ok((a.clone(), Code::new(&sym(b)?, &names, &[])?))).collect::<R<_>>().map_err(at)?));
                }
            }
            ("rule", 1) => raw.push((*ln, rest.trim().to_string())),
            ("input" | "output" | "rule", _) => {}
            _ => return Err(at("baris harus diawali input, output, atau rule".into())),
        }
    } }
    if !mam.is_empty() && !sug.is_empty() { return Err(format!("fuzzy {}: semua keluaran harus sejenis (himpunan fuzzy, atau rumus)", name)); }
    let outs = if sug.is_empty() { Outs::Mamdani(mam) } else { Outs::Sugeno(sug) };
    let oname = |n: &str, s: &str| -> R<(usize, usize)> {
        let look = |i: Option<usize>, sets: Vec<&String>| { let i = i.ok_or_else(|| format!("keluaran '{}' tidak ada", n))?; Ok((i, sets.iter().position(|x| *x == s).ok_or_else(|| format!("'{}' bukan himpunan milik {}", s, n))?)) };
        match &outs { Outs::Mamdani(v) => { let i = v.iter().position(|v| v.name == n); look(i, i.map(|i| v[i].sets.iter().map(|s| &s.0).collect()).unwrap_or_default()) } Outs::Sugeno(v) => { let i = v.iter().position(|v| v.0 == n); look(i, i.map(|i| v[i].1.iter().map(|s| &s.0).collect()).unwrap_or_default()) } }
    };
    let mut rules = vec![];
    for (ln, r) in raw {
        let at = |e: String| format!("fuzzy {}, baris {}: {}", name, ln, e);
        let bad = || at("format: rule if e is neg and de is nol then u is turun [weight 0.5]".into());
        let (r, w) = match r.split_once(" weight ") { Some((a, b)) => (a.to_string(), num(b).map_err(at)?), None => (r.clone(), 1.0) };
        let (a, b) = r.strip_prefix("if ").and_then(|s| s.split_once(" then ")).ok_or_else(bad)?;
        let or = a.contains(" or ");
        if or && a.contains(" and ") { return Err(at("jangan mencampur 'and' dan 'or' dalam satu aturan; pecah menjadi dua aturan".into())); }
        let mut when = vec![];
        for p in a.split(if or { " or " } else { " and " }) {
            let (n, s) = p.split_once(" is ").ok_or_else(bad)?;
            let (s, no) = match s.trim().strip_prefix("not ") { Some(s) => (s, true), None => (s.trim(), false) };
            let i = inputs.iter().position(|v| v.name == n.trim()).ok_or_else(|| at(format!("masukan '{}' tidak ada", n.trim())))?;
            let k = inputs[i].sets.iter().position(|x| x.0 == s.trim()).ok_or_else(|| at(format!("'{}' bukan himpunan milik {}", s.trim(), n.trim())))?;
            when.push((i, k, no));
        }
        let mut then = vec![];
        for p in b.split(" and ") { let (n, s) = p.split_once(" is ").ok_or_else(bad)?; then.push(oname(n.trim(), s.trim()).map_err(at)?); }
        rules.push(Rule { when, or, then, w });
    }
    if inputs.is_empty() || rules.is_empty() { return Err(format!("fuzzy {}: butuh minimal satu input, satu output, dan satu rule", name)); }
    Ok(Fuzzy { inputs, outs, rules })
}

impl Fuzzy {
    pub fn eval(&self, x: &[f64]) -> R<Vec<f64>> {
        if x.len() != self.inputs.len() { return Err(format!("fuzzy: butuh {} masukan ({}), diberikan {}", self.inputs.len(), self.inputs.iter().map(|v| v.name.as_str()).collect::<Vec<_>>().join(", "), x.len())); }
        let x: Vec<f64> = x.iter().zip(&self.inputs).map(|(x, v)| x.clamp(v.lo, v.hi)).collect();
        let fire: Vec<f64> = self.rules.iter().map(|r| { let m = r.when.iter().map(|(i, k, no)| { let v = self.inputs[*i].sets[*k].1.eval(x[*i]); if *no { 1.0 - v } else { v } }); r.w * if r.or { m.fold(0.0, f64::max) } else { m.fold(1.0, f64::min) } }).collect();
        Ok(match &self.outs {
            Outs::Mamdani(o) => o.iter().enumerate().map(|(j, v)| {
                let mut top = vec![0.0f64; v.sets.len()];
                for (r, f) in self.rules.iter().zip(&fire) { for (a, k) in &r.then { if *a == j { top[*k] = top[*k].max(*f); } } }
                let (mut a, mut b) = (0.0, 0.0);
                for i in 0..=400 { let z = v.lo + (v.hi - v.lo) * i as f64 / 400.0; let m = v.sets.iter().zip(&top).map(|(s, t)| s.1.eval(z).min(*t)).fold(0.0, f64::max); let w = if i == 0 || i == 400 { 0.5 } else { 1.0 }; a += w * m * z; b += w * m; }
                if b > 0.0 { a / b } else { 0.5 * (v.lo + v.hi) }
            }).collect(),
            Outs::Sugeno(o) => o.iter().enumerate().map(|(j, v)| { let (mut a, mut b) = (0.0, 0.0); for (r, f) in self.rules.iter().zip(&fire) { for (q, k) in &r.then { if *q == j { a += f * v.1[*k].1.eval(&x); b += f; } } } if b > 0.0 { a / b } else { 0.0 } }).collect(),
        })
    }
}

/// ANFIS: himpunan Gauss per masukan, akibat Sugeno orde satu, aturan = semua kombinasi.
#[derive(Clone, Debug)]
pub struct Anfis { pub n: usize, pub k: usize, pub c: Vec<f64>, pub s: Vec<f64>, pub p: M }
impl Anfis {
    fn weights(&self, x: &[f64]) -> Vec<f64> { let nr = self.k.pow(self.n as u32); let g: Vec<f64> = (0..self.n * self.k).map(|q| (-0.5 * ((x[q / self.k] - self.c[q]) / self.s[q]).powi(2)).exp()).collect(); let mut w: Vec<f64> = (0..nr).map(|r| { let mut r = r; let mut v = 1.0; for i in 0..self.n { v *= g[i * self.k + r % self.k]; r /= self.k; } v }).collect(); let s: f64 = w.iter().sum::<f64>().max(1e-300); w.iter_mut().for_each(|v| *v /= s); w }
    fn row(&self, x: &[f64]) -> Vec<f64> { self.weights(x).iter().flat_map(|w| x.iter().map(move |v| w * v).chain([*w])).collect() }
    pub fn eval(&self, x: &[f64]) -> f64 { self.row(x).iter().zip(&self.p.data).map(|(a, b)| a * b).sum() }
    fn fit_p(&mut self, x: &M, y: &[f64]) -> R<f64> {
        let q = self.k.pow(self.n as u32) * (self.n + 1);
        let (mut h, mut g) = (M::zeros(q, q), M::zeros(q, 1));
        let mut rows = vec![];
        for i in 0..x.rows { let r = self.row(&x.data[i * self.n..(i + 1) * self.n]); for a in 0..q { if r[a] == 0.0 { continue; } g.data[a] += r[a] * y[i]; for b in 0..q { h.data[a * q + b] += r[a] * r[b]; } } rows.push(r); }
        let tr: f64 = (0..q).map(|a| h.data[a * q + a]).sum();
        for a in 0..q { h.data[a * q + a] += 1e-10 * (1.0 + tr); }
        self.p = la::solve(&h, &g)?;
        Ok((rows.iter().zip(y).map(|(r, y)| (r.iter().zip(&self.p.data).map(|(a, b)| a * b).sum::<f64>() - y).powi(2)).sum::<f64>() / y.len() as f64).sqrt())
    }
    /// Kuadrat terkecil untuk akibat, turunan gradien untuk premis.
    pub fn train(x: &M, y: &[f64], k: usize, epochs: usize) -> R<(Anfis, Vec<f64>)> {
        let n = x.cols;
        if x.rows != y.len() { return Err("anfis: jumlah baris x dan y harus sama".into()); }
        if k < 2 || k.checked_pow(n as u32).is_none_or(|r| r * (n + 1) > 1500) { return Err("anfis: terlalu banyak aturan; kurangi masukan atau himpunan".into()); }
        let (mut c, mut s) = (vec![], vec![]);
        for i in 0..n { let v = (0..x.rows).map(|r| x.data[r * n + i]); let (a, b) = (v.clone().fold(f64::INFINITY, f64::min), v.fold(f64::NEG_INFINITY, f64::max)); let w = (b - a).max(1e-9) / (k - 1) as f64; for j in 0..k { c.push(a + w * j as f64); s.push(w / 2.355); } }
        let mut a = Anfis { n, k, c, s, p: M::zeros(0, 0) };
        let mut e = a.fit_p(x, y)?;
        let mut hist = vec![e];
        let mut lr = 0.05;
        for _ in 0..epochs {
            // gradien premis lewat selisih analitik per bobot
            let mut g = vec![0.0; 2 * n * k];
            for i in 0..x.rows {
                let xi = &x.data[i * n..(i + 1) * n];
                let w = a.weights(xi);
                let f: Vec<f64> = (0..w.len()).map(|r| (0..=n).map(|q| a.p.data[r * (n + 1) + q] * if q < n { xi[q] } else { 1.0 }).sum()).collect();
                let out: f64 = w.iter().zip(&f).map(|(a, b)| a * b).sum();
                let er = 2.0 * (out - y[i]) / y.len() as f64;
                for r in 0..w.len() { let d = er * w[r] * (f[r] - out); let mut q = r; for v in 0..n { let j = v * k + q % k; q /= k; let u = (xi[v] - a.c[j]) / a.s[j]; g[j] += d * u / a.s[j]; g[n * k + j] += d * u * u / a.s[j]; } }
            }
            let nrm = g.iter().map(|v| v * v).sum::<f64>().sqrt();
            if nrm < 1e-14 { break; }
            let mut b = a.clone();
            for j in 0..n * k { let sc = a.s[j]; b.c[j] -= lr * sc * g[j] / nrm; b.s[j] = (a.s[j] - lr * sc * g[n * k + j] / nrm).max(0.05 * sc); }
            match b.fit_p(x, y) { Ok(q) if q < e => { a = b; e = q; lr *= 1.2; } _ => lr *= 0.5 }
            hist.push(e);
            if lr < 1e-10 { break; }
        }
        Ok((a, hist))
    }
}
