//! Diagram blok linear di ranah Laplace: blok `diagram Nama ... end`.
//!
//! Tiap baris adalah persamaan sinyal, misalnya `u = K*(1 + 1/(Ti*s))*e`. Dari persamaan itu dibangun
//! graf blok dan penjumlah, ruang keadaan loop tertutup, fungsi alih simbolik (aturan Mason), dan gambarnya.
//! Rujukan: Mason, Proc. IRE 44 (1956); Ogata, *Modern Control Engineering* (2010), bab 2.
use std::collections::{BTreeMap, BTreeSet};

use super::lti::{self, blk, z, Ss, R};
use crate::aml::dsl::{lex, parse_expr, Ast};
use crate::linalg::{self as la, eye, mm};
use crate::symbolic::{self as sy, E};
use crate::tensor::Tensor as M;

/// Polinom numerik, pangkat tertinggi lebih dulu.
type P = Vec<f64>;
fn trim(p: P) -> P { let k = p.iter().take_while(|v| **v == 0.0).count().min(p.len().saturating_sub(1)); p[k..].to_vec() }
fn pmul(a: &P, b: &P) -> P { let mut o = vec![0.0; a.len() + b.len() - 1]; for (i, x) in a.iter().enumerate() { for (j, y) in b.iter().enumerate() { o[i + j] += x * y; } } trim(o) }
fn padd(a: &P, b: &P, k: f64) -> P { let n = a.len().max(b.len()); let g = |p: &P, i: usize| if i + p.len() >= n { p[i + p.len() - n] } else { 0.0 }; trim((0..n).map(|i| g(a, i) + k * g(b, i)).collect()) }

/// Fungsi alih satu blok: nilai numerik, bentuk simbolik, dan waktu tunda.
#[derive(Clone, Debug)]
pub struct Tf { pub n: P, pub d: P, sn: E, sd: E, pub delay: f64, /** nama fungsi alih bila dipakai apa adanya */ pub name: String }
impl Tf {
    fn k(x: f64) -> Tf { Tf { n: vec![x], d: vec![1.0], sn: E::N(x), sd: E::N(1.0), delay: 0.0, name: String::new() } }
    fn mul(&self, o: &Tf) -> Tf { Tf { n: pmul(&self.n, &o.n), d: pmul(&self.d, &o.d), sn: emul(&self.sn, &o.sn), sd: emul(&self.sd, &o.sd), delay: self.delay + o.delay, name: String::new() }.slim() }
    fn inv(&self) -> R<Tf> { if self.n.iter().all(|v| *v == 0.0) { return Err("pembagian dengan nol".into()); } if self.delay > 0.0 { return Err("waktu tunda tidak boleh berada di penyebut".into()); } Ok(Tf { n: self.d.clone(), d: self.n.clone(), sn: self.sd.clone(), sd: self.sn.clone(), delay: 0.0, name: String::new() }) }
    fn add(&self, o: &Tf, k: f64) -> R<Tf> {
        if self.delay != o.delay { return Err("tulis suku yang waktu tundanya berbeda sebagai penjumlahan sinyal, mis. y = G*u + G*exp(-2*s)*u".into()); }
        if self.d == o.d && self.sd == o.sd { return Ok(Tf { n: padd(&self.n, &o.n, k), d: self.d.clone(), sn: eadd(&self.sn, &o.sn, k), sd: self.sd.clone(), delay: self.delay, name: String::new() }); }
        Ok(Tf { n: padd(&pmul(&self.n, &o.d), &pmul(&o.n, &self.d), k), d: pmul(&self.d, &o.d), sn: eadd(&emul(&self.sn, &o.sd), &emul(&o.sn, &self.sd), k), sd: emul(&self.sd, &o.sd), delay: self.delay, name: String::new() }.slim())
    }
    /// Hapus faktor s yang sama di pembilang dan penyebut.
    fn slim(mut self) -> Tf {
        while self.n.len() > 1 && self.d.len() > 1 && *self.n.last().unwrap() == 0.0 && *self.d.last().unwrap() == 0.0 {
            let half = |e: &E| sy::poly(e, "s").filter(|c| c.len() > 1 && c[0] == E::N(0.0)).map(|c| from_poly(&c[1..]));
            let (Some(a), Some(b)) = (half(&self.sn), half(&self.sd)) else { break };
            self.n.pop(); self.d.pop(); self.sn = a; self.sd = b;
        }
        self
    }
    fn real(&self) -> bool { self.n.len() <= self.d.len() }
    /// Tunda diganti pendekatan Pade.
    fn ss(&self, pade: usize) -> R<Ss> {
        let (mut n, mut d) = (self.n.clone(), self.d.clone());
        let g = lti::tf2ss(&n, &d, 0.0)?;
        if self.delay == 0.0 { return Ok(g); }
        let (mut c, k) = (1.0, pade as f64);
        n = vec![]; d = vec![];
        for i in 0..=pade { let i = i as f64; if i > 0.0 { c *= (k - i + 1.0) / ((2.0 * k - i + 1.0) * i); } let v: f64 = c * self.delay.powf(i); d.insert(0, v); n.insert(0, if i as usize % 2 == 1 { -v } else { v }); }
        g.then(&lti::tf2ss(&n, &d, 0.0)?)
    }
}
fn from_poly(c: &[E]) -> E { sy::simp(&E::Add(c.iter().enumerate().map(|(i, c)| E::Mul(vec![c.clone(), E::Pow(Box::new(E::V("s".into())), Box::new(E::N(i as f64)))])).collect())) }
fn emul(a: &E, b: &E) -> E { sy::expand(&E::Mul(vec![a.clone(), b.clone()])) }
fn eadd(a: &E, b: &E, k: f64) -> E { sy::expand(&E::Add(vec![a.clone(), E::Mul(vec![E::N(k), b.clone()])])) }

#[derive(Clone, Debug)]
enum Node { In, Sum(Vec<(f64, usize)>), Block(Tf, usize) }
#[derive(Clone, Debug, Default)]
pub struct Tpl { pub name: String, pub lines: Vec<(usize, String)>, pub captures: Vec<String> }
/// Nilai yang diambil dari program.
#[derive(Clone, Debug)]
pub enum Given { Num(f64), Sys(Ss) }
#[derive(Clone, Debug)]
pub struct Graph { pub name: String, node: Vec<Node>, /** nama sinyal -> simpul */ pub sig: BTreeMap<String, usize>, pub inputs: Vec<String>, pub outputs: Vec<String>, pade: usize, ps: Vec<(String, f64)> }

fn words(s: &str) -> Vec<String> { s.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).filter(|w| w.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')).map(String::from).collect() }
fn is_name(s: &str) -> bool { s.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_') && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') }
const FREE: &[&str] = &["s", "exp", "sqrt", "pi"];

pub fn parse(name: &str, body: &[(usize, String)]) -> R<Tpl> {
    let (mut own, mut used, mut lines, mut inp) = (BTreeSet::new(), BTreeSet::new(), vec![], false);
    for (ln, l) in body {
        let l = super::sys::plain(l);
        let at = |e: String| format!("diagram {}, baris {}: {}", name, ln, e);
        let (w, rest) = l.split_once(' ').unwrap_or((&l, ""));
        let word = !rest.trim_start().starts_with('=');
        match w {
            "input" | "output" if word => for v in super::sys::split(rest) { if !is_name(&v) || FREE.contains(&v.as_str()) { return Err(at(format!("nama sinyal '{}' tidak sah", v))); } if w == "input" { inp = true; if !own.insert(v.clone()) { return Err(at(format!("'{}' ditulis dua kali", v))); } } else { used.insert(v); } },
            "param" if word => for v in super::sys::split(rest) { let Some((n, e)) = v.split_once('=') else { return Err(at("format: param K = 2, Ti = 0.5".into())) }; let n = n.trim().to_string(); if !is_name(&n) || FREE.contains(&n.as_str()) { return Err(at(format!("nama '{}' tidak sah", n))); } if !own.insert(n) { return Err(at("parameter ditulis dua kali".into())); } used.extend(words(e)); },
            "pade" if word => used.extend(words(rest)),
            _ => {
                let Some((a, b)) = l.split_once('=') else { return Err(at("baris berupa input, output, param, pade, atau persamaan sinyal: y = G*(r - y)".into())) };
                let a = a.trim().to_string();
                if !is_name(&a) { return Err(at(format!("sisi kiri '{}' harus satu nama sinyal atau fungsi alih", a))); }
                if FREE.contains(&a.as_str()) { return Err(at(format!("'{}' adalah nama khusus (s = variabel Laplace)", a))); }
                if !own.insert(a.clone()) { return Err(at(format!("'{}' ditulis dua kali", a))); }
                used.extend(words(b));
            }
        }
        lines.push((*ln, l));
    }
    if !inp { return Err(format!("diagram {}: belum ada baris input", name)); }
    let captures = used.into_iter().filter(|w| !own.contains(w) && !FREE.contains(&w.as_str())).collect();
    Ok(Tpl { name: name.into(), lines, captures })
}

enum Val { Tf(Tf), Sig(usize, /** simpul tanpa nama, boleh digabung */ bool) }
struct Mk { node: Vec<Node>, tf: BTreeMap<String, Tf>, sig: BTreeMap<String, usize>, ps: Vec<(String, f64)> }
impl Mk {
    fn add(&mut self, n: Node) -> usize { self.node.push(n); self.node.len() - 1 }
    fn terms(&self, v: Val, k: f64) -> R<Vec<(f64, usize)>> {
        match v {
            Val::Sig(i, true) => if let Node::Sum(t) = &self.node[i] { return Ok(t.iter().map(|(a, j)| (a * k, *j)).collect()); } else { Ok(vec![(k, i)]) },
            Val::Sig(i, false) => Ok(vec![(k, i)]),
            Val::Tf(t) if t.n == [0.0] => Ok(vec![]),
            Val::Tf(_) => Err("konstanta atau fungsi alih dijumlahkan dengan sinyal; kalikan dulu dengan sinyal, atau jadikan input".into()),
        }
    }
    fn walk(&mut self, a: &Ast) -> R<Val> {
        Ok(match a {
            Ast::Num(x) => Val::Tf(Tf::k(*x)),
            Ast::Id(n) => if n == "s" { Val::Tf(Tf { n: vec![1.0, 0.0], sn: E::V("s".into()), ..Tf::k(1.0) }) }
                else if n == "pi" { Val::Tf(Tf::k(std::f64::consts::PI)) }
                else if let Some(i) = self.sig.get(n) { Val::Sig(*i, false) }
                else if let Some(t) = self.tf.get(n) { Val::Tf(t.clone()) }
                else { return Err(format!("'{}' tidak dikenal", n)) },
            Ast::Neg(x) => match self.walk(x)? { Val::Tf(t) => Val::Tf(t.mul(&Tf::k(-1.0))), v => { let t = self.terms(v, -1.0)?; Val::Sig(self.add(Node::Sum(t)), true) } },
            Ast::Bin(o @ ("+" | "-"), x, y) => {
                let k = if *o == "+" { 1.0 } else { -1.0 };
                match (self.walk(x)?, self.walk(y)?) {
                    (Val::Tf(a), Val::Tf(b)) => Val::Tf(a.add(&b, k)?),
                    (a, b) => { let mut t = self.terms(a, 1.0)?; t.extend(self.terms(b, k)?); Val::Sig(self.add(Node::Sum(t)), true) }
                }
            }
            Ast::Bin(o @ ("*" | "/"), x, y) => {
                let (a, b) = (self.walk(x)?, self.walk(y)?);
                match (a, b) {
                    (Val::Tf(a), Val::Tf(b)) => Val::Tf(if *o == "*" { a.mul(&b) } else { a.mul(&b.inv()?) }),
                    (Val::Sig(i, free), Val::Tf(t)) => {
                        let t = if *o == "*" { t } else { t.inv()? };
                        // K*u/(s + 1) adalah satu blok
                        if let (true, "/", Node::Block(g, j)) = (free, *o, &self.node[i]) { let (g, j) = (g.mul(&t), *j); Val::Sig(self.add(Node::Block(g, j)), true) }
                        else { Val::Sig(self.add(Node::Block(t, i)), true) }
                    }
                    (Val::Tf(t), Val::Sig(i, _)) if *o == "*" => Val::Sig(self.add(Node::Block(t, i)), true),
                    (Val::Tf(_), Val::Sig(..)) => return Err("sinyal berada di penyebut; diagram ini hanya untuk sistem linear".into()),
                    _ => return Err("dua sinyal dikalikan; diagram ini hanya untuk sistem linear (pakai blok system untuk yang nonlinear)".into()),
                }
            }
            Ast::Bin("^", x, y) => {
                let (Val::Tf(a), Val::Tf(b)) = (self.walk(x)?, self.walk(y)?) else { return Err("sinyal dipangkatkan; diagram ini hanya untuk sistem linear".into()) };
                if b.n.len() != 1 || b.d.len() != 1 { return Err("pangkat harus angka".into()); }
                let k = b.n[0] / b.d[0];
                if k.fract() == 0.0 && k.abs() <= 30.0 { let a = if k < 0.0 { a.inv()? } else { a }; let mut o = Tf::k(1.0); for _ in 0..k.abs() as usize { o = o.mul(&a); } Val::Tf(o) }
                else if a.n.len() == 1 && a.d.len() == 1 { let v = (a.n[0] / a.d[0]).powf(k); Val::Tf(Tf { sn: sy::simp(&E::Pow(Box::new(E::Mul(vec![a.sn.clone(), E::Pow(Box::new(a.sd.clone()), Box::new(E::N(-1.0)))])), Box::new(E::N(k)))), ..Tf::k(v) }) }
                else { return Err("pangkat dari s harus bilangan bulat".into()); }
            }
            Ast::Call(f, v) if v.len() == 1 => {
                let Val::Tf(a) = self.walk(&v[0])? else { return Err(format!("{}() dari sinyal; diagram ini hanya untuk sistem linear", f)) };
                let one = a.d.len() == 1;
                match f.as_str() {
                    "exp" if one && a.n.len() == 2 && a.n[1] == 0.0 && a.n[0] / a.d[0] < 0.0 => Val::Tf(Tf { delay: -a.n[0] / a.d[0], ..Tf::k(1.0) }),
                    "exp" | "sqrt" if one && a.n.len() == 1 => { let x = a.n[0] / a.d[0]; Val::Tf(Tf::k(if f == "exp" { x.exp() } else { x.sqrt() })) }
                    "exp" => return Err("exp hanya untuk waktu tunda: exp(-T*s) dengan T positif".into()),
                    _ => return Err(format!("fungsi '{}' tidak tersedia di blok diagram", f)),
                }
            }
            _ => return Err("bentuk ini tidak dikenal di blok diagram".into()),
        })
    }
}

pub fn bind(t: &Tpl, vals: &[Given]) -> R<Graph> {
    let mut m = Mk { node: vec![], tf: BTreeMap::new(), sig: BTreeMap::new(), ps: vec![] };
    for (n, v) in t.captures.iter().zip(vals) {
        let g = match v {
            Given::Num(x) => { m.ps.push((n.clone(), *x)); Tf { sn: E::V(n.clone()), ..Tf::k(*x) } }
            Given::Sys(g) => {
                if g.ts > 0.0 { return Err(format!("diagram {}: '{}' diskret; diagram memakai s (kontinu)", t.name, n)); }
                if (g.m(), g.p()) != (1, 1) { return Err(format!("diagram {}: '{}' harus satu masukan dan satu keluaran", t.name, n)); }
                let (a, b) = lti::ss2tf(g, 0, 0)?;
                let e = |p: &P| { let mut c: Vec<E> = p.iter().map(|v| E::N(*v)).collect(); c.reverse(); from_poly(&c) };
                Tf { sn: e(&a), sd: e(&b), n: a, d: b, delay: 0.0, name: n.clone() }
            }
        };
        m.tf.insert(n.clone(), g);
    }
    let (mut inputs, mut outputs, mut pade) = (vec![], vec![], 4usize);
    let mut eq: Vec<(usize, String, String)> = vec![];
    for (ln, l) in &t.lines {
        let at = |e: String| format!("diagram {}, baris {}: {}", t.name, ln, e);
        let (w, rest) = l.split_once(' ').unwrap_or((l, ""));
        let word = !rest.trim_start().starts_with('=');
        match w {
            "input" if word => for v in super::sys::split(rest) { let i = m.add(Node::In); m.sig.insert(v.clone(), i); inputs.push(v); },
            "output" if word => outputs.extend(super::sys::split(rest)),
            "param" if word => for v in super::sys::split(rest) {
                let (n, e) = v.split_once('=').unwrap();
                let Val::Tf(x) = m.walk(&parse_expr(&lex(e).map_err(at)?, &[]).map_err(at)?).map_err(at)? else { return Err(at("param harus angka".into())) };
                if x.n.len() != 1 || x.d.len() != 1 { return Err(at("param harus angka; fungsi alih ditulis di baris sendiri, mis. G = 1/(s + 1)".into())); }
                let (n, x) = (n.trim().to_string(), x.n[0] / x.d[0]);
                m.ps.push((n.clone(), x)); m.tf.insert(n.clone(), Tf { sn: E::V(n), ..Tf::k(x) });
            },
            "pade" if word => { let Ok(Val::Tf(x)) = m.walk(&parse_expr(&lex(rest).map_err(at)?, &[]).map_err(at)?) else { return Err(at("pade diikuti angka 1 sampai 10".into())) }; if !(1.0..=10.0).contains(&x.n[0]) || x.n.len() != 1 { return Err(at("pade diikuti angka 1 sampai 10".into())); } pade = x.n[0] as usize; }
            _ => { let (a, b) = l.split_once('=').unwrap(); eq.push((*ln, a.trim().into(), b.into())); }
        }
    }
    // Persamaan yang memuat sinyal menghasilkan sinyal; sisanya fungsi alih bernama
    let names: BTreeSet<String> = eq.iter().map(|e| e.1.clone()).collect();
    let mut is: BTreeSet<String> = inputs.iter().cloned().collect();
    loop { let k = is.len(); for (_, a, b) in &eq { if words(b).iter().any(|w| is.contains(w)) { is.insert(a.clone()); } } if is.len() == k { break; } }
    let mut wait: Vec<&(usize, String, String)> = eq.iter().filter(|e| !is.contains(&e.1)).collect();
    while !wait.is_empty() {
        let k = wait.len();
        let mut left = vec![];
        for e in wait {
            let at = |x: String| format!("diagram {}, baris {}: {}", t.name, e.0, x);
            if words(&e.2).iter().any(|w| names.contains(w) && !m.tf.contains_key(w)) { left.push(e); continue; }
            let Val::Tf(mut g) = m.walk(&parse_expr(&lex(&e.2).map_err(at)?, &[]).map_err(at)?).map_err(at)? else { unreachable!() };
            g.name = e.1.clone();
            m.tf.insert(e.1.clone(), g);
        }
        if left.len() == k { return Err(format!("diagram {}, baris {}: '{}' tidak bergantung pada input mana pun", t.name, left[0].0, left[0].1)); }
        wait = left;
    }
    // Tempat untuk tiap sinyal lebih dulu agar umpan balik dapat dirujuk
    let own: Vec<&(usize, String, String)> = eq.iter().filter(|e| is.contains(&e.1)).collect();
    for e in &own { let i = m.add(Node::In); m.sig.insert(e.1.clone(), i); }
    let mut same: BTreeMap<usize, usize> = BTreeMap::new();
    for e in &own {
        let at = |x: String| format!("diagram {}, baris {}: {}", t.name, e.0, x);
        let v = m.walk(&parse_expr(&lex(&e.2).map_err(at)?, &[]).map_err(at)?).map_err(at)?;
        let slot = m.sig[&e.1];
        match v {
            Val::Sig(i, true) => { m.node[slot] = m.node[i].clone(); }
            Val::Sig(i, false) => { if i == slot { return Err(at(format!("'{}' sama dengan dirinya sendiri", e.1))); } same.insert(slot, i); }
            Val::Tf(_) => return Err(at("sisi kanan tidak menghasilkan sinyal".into())),
        }
    }
    let root = |mut i: usize| { let mut k = 0; while let Some(j) = same.get(&i) { i = *j; k += 1; if k > same.len() { return Err(format!("diagram {}: persamaan y = x melingkar", t.name)); } } Ok(i) };
    for i in 0..m.node.len() { let mut n = m.node[i].clone(); match &mut n { Node::Sum(v) => for q in v { q.1 = root(q.1)?; }, Node::Block(_, j) => *j = root(*j)?, _ => {} } m.node[i] = n; }
    let mut sig = BTreeMap::new();
    for (n, i) in &m.sig { sig.insert(n.clone(), root(*i)?); }
    if outputs.is_empty() { let used: BTreeSet<String> = eq.iter().flat_map(|e| words(&e.2)).collect(); outputs = own.iter().filter(|e| !used.contains(&e.1)).map(|e| e.1.clone()).collect(); if outputs.is_empty() { outputs = own.last().map(|e| vec![e.1.clone()]).unwrap_or_default(); } }
    if let Some(o) = outputs.iter().find(|o| !sig.contains_key(*o)) { return Err(format!("diagram {}: output '{}' belum didefinisikan sebagai sinyal", t.name, o)); }
    if outputs.is_empty() { return Err(format!("diagram {}: belum ada persamaan sinyal", t.name)); }
    let g = Graph { name: t.name.clone(), node: m.node, sig, inputs, outputs, pade, ps: m.ps }.prune();
    for n in &g.node { if let Node::Block(b, _) = n { if !b.real() { return Err(format!("diagram {}: blok ({})/({}) tidak dapat direalisasikan (derajat pembilang lebih besar); tambahkan filter, mis. Kd*s/(0.01*s + 1)", t.name, ptext(&b.n), ptext(&b.d))); } } }
    g.ss()?;
    Ok(g)
}

impl Graph {
    /// Buang simpul yang tidak dipakai sinyal mana pun.
    fn prune(self) -> Graph {
        let mut keep = BTreeSet::new();
        let mut q: Vec<usize> = self.sig.values().copied().collect();
        while let Some(i) = q.pop() { if keep.insert(i) { q.extend(self.from(i)); } }
        let at: BTreeMap<usize, usize> = keep.iter().enumerate().map(|(k, i)| (*i, k)).collect();
        let node = keep.iter().map(|i| match &self.node[*i] { Node::In => Node::In, Node::Sum(v) => Node::Sum(v.iter().map(|(a, j)| (*a, at[j])).collect()), Node::Block(t, j) => Node::Block(t.clone(), at[j]) }).collect();
        Graph { node, sig: self.sig.iter().map(|(n, i)| (n.clone(), at[i])).collect(), ..self }
    }
    fn from(&self, i: usize) -> Vec<usize> { match &self.node[i] { Node::In => vec![], Node::Sum(v) => v.iter().map(|q| q.1).collect(), Node::Block(_, j) => vec![*j] } }
    fn at(&self, n: &str) -> R<usize> { self.sig.get(n).copied().ok_or_else(|| format!("sinyal '{}' tidak ada di diagram {}; yang ada: {}", n, self.name, self.sig.keys().cloned().collect::<Vec<_>>().join(", "))) }
    pub fn signals(&self) -> Vec<String> { self.sig.keys().cloned().collect() }

    /// Ruang keadaan dari (input, sisipan di tiap simpul) ke nilai semua simpul.
    fn full(&self) -> R<Ss> {
        let n = self.node.len();
        let mut a: Vec<Ss> = vec![];
        let mut who = vec![];
        for (i, q) in self.node.iter().enumerate() { if let Node::Block(t, j) = q { a.push(t.ss(self.pade)?); who.push((i, *j)); } }
        let nx: usize = a.iter().map(|g| g.n()).sum();
        let mi = self.inputs.len();
        // z = Dd (z + v) + N x + E u
        let (mut dd, mut nn, mut e, mut ax, mut bx) = (z(n, n), z(n, nx), z(n, mi), z(nx, nx), z(nx, n));
        for (k, i) in self.inputs.iter().enumerate() { e.data[self.sig[i] * mi + k] = 1.0; }
        for (i, q) in self.node.iter().enumerate() { if let Node::Sum(v) = q { for (s, j) in v { dd.data[i * n + j] += s; } } }
        let mut o = 0;
        for (g, (i, j)) in a.iter().zip(&who) {
            dd.data[i * n + j] += g.d.data[0];
            for p in 0..g.n() { nn.data[i * nx + o + p] = g.c.data[p]; bx.data[(o + p) * n + j] = g.b.data[p]; for q in 0..g.n() { ax.data[(o + p) * nx + o + q] = g.a.data[p * g.n() + q]; } }
            o += g.n();
        }
        let w = la::solve(&lti::sub(&eye(n), &dd), &eye(n)).map_err(|_| "loop aljabar singular".to_string()).and_then(|w| if w.data.iter().all(|v| v.is_finite() && v.abs() < 1e12) { Ok(w) } else { Err("loop aljabar singular".into()) }).map_err(|e: String| format!("diagram {}: {} (penguatan loop tanpa dinamika tepat 1)", self.name, e))?;
        // in = z + v; x' = Ax x + Bx in
        let (zx, zu, zv) = (mm(&w, &nn), mm(&w, &e), mm(&w, &dd));
        let iv = lti::add(&zv, &eye(n));
        Ok(Ss { a: lti::add(&ax, &mm(&bx, &zx)), b: blk(&[&[&mm(&bx, &zu), &mm(&bx, &iv)]]), c: zx, d: blk(&[&[&zu, &zv]]), ts: 0.0 })
    }
    fn pick(&self, g: &Ss, out: &[usize], inp: &[usize]) -> Ss {
        let (n, m) = (g.n(), g.m());
        let col = |a: &M, r: usize| M::from_vec(r, inp.len(), (0..r).flat_map(|i| inp.iter().map(move |j| (i, *j))).map(|(i, j)| a.data[i * m + j]).collect());
        let rows = |a: &M, c: usize| M::from_vec(out.len(), c, out.iter().flat_map(|i| a.data[i * c..(i + 1) * c].to_vec()).collect());
        Ss { a: g.a.clone(), b: col(&g.b, n), c: rows(&g.c, n), d: rows(&col(&g.d, g.p()), inp.len()), ts: 0.0 }
    }
    pub fn ss(&self) -> R<Ss> { let g = self.full()?; Ok(self.pick(&g, &self.outputs.iter().map(|o| self.sig[o]).collect::<Vec<_>>(), &(0..self.inputs.len()).collect::<Vec<_>>())) }
    /// Fungsi alih dari sinyal `u` ke `y`. `u` yang bukan input dianggap disisipkan di sinyal itu.
    pub fn transfer(&self, y: &str, u: &str) -> R<Ss> {
        let g = self.full()?;
        let j = match self.inputs.iter().position(|i| i == u) { Some(k) => k, None => self.inputs.len() + self.at(u)? };
        self.pick(&g, &[self.at(y)?], &[j]).minreal()
    }
    /// Fungsi alih loop terbuka L bila loop dipotong di sinyal `e`; loop tertutupnya 1/(1 + L).
    pub fn cut(&self, e: &str) -> R<Ss> {
        let k = self.at(e)?;
        if !self.loops().iter().any(|l| l.0.contains(&k)) { return Err(format!("sinyal '{}' tidak berada di dalam loop", e)); }
        // t = L'(1 - L')^-1 dari sisipan v ke e; v = w - e  =>  L' = e/w
        let g = self.pick(&self.full()?, &[k], &[self.inputs.len() + k]);
        let d = 1.0 + g.d.data[0];
        if d.abs() < 1e-12 { return Err("loop aljabar singular di titik potong".into()); }
        let (cl, dl) = (lti::sc(&g.c, 1.0 / d), g.d.data[0] / d);
        Ss { a: lti::sub(&g.a, &mm(&g.b, &cl)), b: lti::sc(&g.b, 1.0 / d), c: lti::sc(&cl, -1.0), d: M::from_vec(1, 1, vec![-dl]), ts: 0.0 }.minreal()
    }

    // ---- aturan Mason
    fn edges(&self) -> Vec<Vec<(usize, Option<usize>, f64)>> {
        let mut o = vec![vec![]; self.node.len()];
        for (i, q) in self.node.iter().enumerate() { match q { Node::Sum(v) => for (s, j) in v { o[*j].push((i, None, *s)); }, Node::Block(_, j) => o[*j].push((i, Some(i), 1.0)), _ => {} } }
        o
    }
    /// Lintasan sederhana dari a ke b: (simpul, blok, tanda).
    fn paths(&self, a: usize, b: usize, lo: usize) -> Vec<(BTreeSet<usize>, Vec<usize>, f64)> {
        struct S<'a> { e: &'a [Vec<(usize, Option<usize>, f64)>], b: usize, lo: usize, o: Vec<(BTreeSet<usize>, Vec<usize>, f64)> }
        fn go(s: &mut S, i: usize, seen: &mut Vec<usize>, bl: &mut Vec<usize>, k: f64) {
            for (j, t, g) in &s.e[i] {
                if s.o.len() > 20000 { return; }
                if *j < s.lo { continue; }
                if let Some(t) = t { bl.push(*t); }
                if *j == s.b { s.o.push((seen.iter().copied().chain([*j]).collect(), bl.clone(), k * g)); }
                else if !seen.contains(j) { seen.push(*j); go(s, *j, seen, bl, k * g); seen.pop(); }
                if t.is_some() { bl.pop(); }
            }
        }
        let e = self.edges();
        let mut s = S { e: &e, b, lo, o: vec![] };
        go(&mut s, a, &mut vec![a], &mut vec![], 1.0);
        s.o
    }
    fn loops(&self) -> Vec<(BTreeSet<usize>, Vec<usize>, f64)> { (0..self.node.len()).flat_map(|i| self.paths(i, i, i)).collect() }
    /// Fungsi alih simbolik (pembilang, penyebut) dalam s dan nama parameter; tunda sebagai faktor e^{-Ts} per blok.
    pub fn formula(&self, y: &str, u: &str) -> R<(E, E)> {
        let a = self.inputs.iter().find(|i| *i == u).map(|i| self.sig[i]).ok_or_else(|| format!("'{}' bukan input; input: {}", u, self.inputs.join(", ")))?;
        let b = self.at(y)?;
        let blocks: Vec<usize> = (0..self.node.len()).filter(|i| matches!(self.node[*i], Node::Block(..))).collect();
        let part = |i: usize| match &self.node[i] { Node::Block(t, _) => t, _ => unreachable!() };
        if blocks.iter().any(|i| part(*i).delay > 0.0) { return Err("bentuk simbolik belum mendukung waktu tunda; pakai transfer(D, ...) yang memakai pendekatan Pade".into()); }
        let l = self.loops();
        let p = if a == b { vec![(BTreeSet::from([a]), vec![], 1.0)] } else { self.paths(a, b, 0) };
        // Hanya blok yang ikut dalam loop atau lintasan yang muncul
        let live: BTreeSet<usize> = l.iter().chain(&p).flat_map(|q| q.1.iter().copied()).collect();
        // Tiap suku dikali semua penyebut, jadi hasilnya polinom tanpa pembatalan semu
        let term = |used: &[usize], k: f64| E::Mul([E::N(k)].into_iter().chain(live.iter().map(|i| if used.contains(i) { part(*i).sn.clone() } else { part(*i).sd.clone() })).collect());
        // 1 - jumlah loop + jumlah hasil kali loop yang tak bersentuhan - ...
        fn delta(l: &[(BTreeSet<usize>, Vec<usize>, f64)], from: usize, seen: &BTreeSet<usize>, used: &mut Vec<usize>, k: f64, out: &mut Vec<(Vec<usize>, f64)>) -> R<()> {
            out.push((used.clone(), k));
            if out.len() > 20000 { return Err("diagram terlalu besar untuk bentuk simbolik".into()); }
            for i in from..l.len() { if l[i].0.is_disjoint(seen) { let s: BTreeSet<usize> = seen.union(&l[i].0).copied().collect(); let n = used.len(); used.extend(&l[i].1); delta(l, i + 1, &s, used, -k * l[i].2, out)?; used.truncate(n); } }
            Ok(())
        }
        let sum = |v: Vec<(Vec<usize>, f64)>| sy::expand(&E::Add(v.iter().map(|(u, k)| sy::expand(&term(u, *k))).chain([E::N(0.0)]).collect()));
        let mut d = vec![];
        delta(&l, 0, &BTreeSet::new(), &mut vec![], 1.0, &mut d)?;
        let mut n = vec![];
        for (s, bl, k) in &p { delta(&l, 0, s, &mut bl.clone(), *k, &mut n)?; }
        let (mut n, mut d) = (sum(n), sum(d));
        // Faktor s bersama dibuang
        loop { let (Some(a), Some(b)) = (sy::poly(&n, "s"), sy::poly(&d, "s")) else { break }; if a.len() > 1 && b.len() > 1 && a[0] == E::N(0.0) && b[0] == E::N(0.0) { n = from_poly(&a[1..]); d = from_poly(&b[1..]); } else { break; } }
        Ok((n, d))
    }
    pub fn params(&self) -> &[(String, f64)] { &self.ps }
}

fn sig4(x: f64) -> String { sig(x, 4) }
fn sig6(x: f64) -> String { sig(x, 7) }
fn sig(x: f64, d: i32) -> String { if x == 0.0 { return "0".into(); } let a = x.abs(); if !(1e-3..1e5).contains(&a) { let e = a.log10().floor(); let m = format!("{:.*}", d as usize - 1, x / 10f64.powf(e)); let m = m.trim_end_matches('0').trim_end_matches('.'); return format!("{}e{}", m, e as i32); } let k = (d - 1 - a.log10().floor() as i32).max(0) as usize; let s = format!("{:.*}", k, x); if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').into() } else { s } }
/// Teks polinom numerik: `2 s^2 + 3 s + 1`; `mul` menyisipkan tanda kali.
fn join(c: &[(String, bool)], mul: &str, up: bool) -> String {
    // c: koefisien pangkat tertinggi dulu; (teks, perlu kurung)
    let n = c.len();
    let mut o = String::new();
    for (i, (t, paren)) in c.iter().enumerate() {
        if t == "0" { continue; }
        let k = n - 1 - i;
        let (neg, t) = match t.strip_prefix('-') { Some(r) if !paren => (true, r), _ => (false, t.as_str()) };
        let t = if *paren && k > 0 { format!("({})", t) } else { t.to_string() };
        let p = match k { 0 => String::new(), 1 => "s".into(), k if up => format!("s^{{{}}}", k), k => format!("s^{}", k) };
        let b = if k == 0 { t } else if t == "1" { p } else { format!("{}{}{}", t, mul, p) };
        if o.is_empty() { if neg { o.push('-'); } } else { o += if neg { " - " } else { " + " }; }
        o += &b;
    }
    if o.is_empty() { "0".into() } else { o }
}
pub fn ptext(p: &[f64]) -> String { join(&p.iter().map(|v| (sig6(*v), false)).collect::<Vec<_>>(), "*", false) }
fn elist(e: &E) -> Option<Vec<(String, bool)>> { let mut c = sy::poly(e, "s")?; c.reverse(); Some(c.iter().map(|e| (match e { E::N(x) => sig4(*x), e => e.to_string().replace('*', " ") }, matches!(e, E::Add(_)))).collect()) }
/// Bentuk teks dan LaTeX dari pembilang/penyebut simbolik.
pub fn etext(e: &E) -> String { let Some(mut c) = sy::poly(e, "s") else { return e.to_string() }; c.reverse(); join(&c.iter().map(|e| (match e { E::N(x) => sig6(*x), e => e.to_string() }, matches!(e, E::Add(_)))).collect::<Vec<_>>(), "*", false) }
pub fn elatex(e: &E) -> String { let Some(mut c) = sy::poly(e, "s") else { return sy::latex(e) }; c.reverse(); join(&c.iter().map(|e| (match e { E::N(x) => sig6(*x), e => sy::latex(e) }, matches!(e, E::Add(_)))).collect::<Vec<_>>(), " ", true) }
pub fn platex(p: &[f64]) -> String { join(&p.iter().map(|v| (sig6(*v), false)).collect::<Vec<_>>(), " ", true) }
pub fn wrap(n: &str, d: &str) -> String { let q = |s: &str| if s.contains(' ') || s.contains('*') || s.contains('/') { format!("({})", s) } else { s.to_string() }; if d == "1" { n.into() } else { format!("{}/{}", if n.contains(' ') { q(n) } else { n.into() }, q(d)) } }

// ------------------------------------------------------------------ gambar
/// Lebar teks kira-kira, satuan tinggi huruf.
fn wide(s: &str) -> f64 { let mut w = 0.0; let mut up = false; for c in s.chars() { match c { '{' => {} '}' => up = false, '^' | '_' => up = true, _ => { let k = match c { ' ' | '.' | ',' | 'i' | 'l' | 'j' | '(' | ')' | '/' | 't' | 'f' => 0.3, 'm' | 'w' | 'M' | 'W' => 0.8, 'A'..='Z' => 0.68, '+' | '-' | '=' => 0.58, _ => 0.56 }; w += if up { 0.65 * k } else { k }; } } } w }
struct Pic { o: Vec<String>, lo: (f64, f64), hi: (f64, f64) }
impl Pic {
    fn see(&mut self, x: f64, y: f64) { self.lo = (self.lo.0.min(x), self.lo.1.min(y)); self.hi = (self.hi.0.max(x), self.hi.1.max(y)); }
    fn path(&mut self, k: &str, p: &[(f64, f64)]) { let mut q: Vec<(f64, f64)> = vec![]; for v in p { if q.last().is_none_or(|l| (l.0 - v.0).hypot(l.1 - v.1) > 1e-9) { q.push(*v); } } if q.len() < 2 { return; } for v in &q { self.see(v.0, v.1); } self.o.push(format!("{} {}", k, q.iter().map(|v| format!("{:.4} {:.4}", v.0, v.1)).collect::<Vec<_>>().join(" "))); }
    fn text(&mut self, x: f64, y: f64, size: f64, anchor: &str, s: &str) { let w = wide(s) * size; let (a, b) = match anchor { "start" => (0.0, w), "end" => (-w, 0.0), _ => (-w / 2.0, w / 2.0) }; self.see(x + a, y - size); self.see(x + b, y + 0.3 * size); self.o.push(format!("T {:.4} {:.4} {} {} {}", x, y, size, anchor, s)); }
}
const RAD: f64 = 0.75;
const LANE: f64 = 5.2;

impl Graph {
    fn label(&self, t: &Tf, sym: bool) -> (String, String) {
        let (a, b) = match (sym, elist(&t.sn), elist(&t.sd)) { (true, Some(a), Some(b)) => (join(&a, " ", true), join(&b, " ", true)), _ => { let k = t.d[0]; let lead = if t.d.len() == 1 { k } else { 1.0 }; let f = |p: &P| join(&p.iter().map(|v| (sig4(v / lead), false)).collect::<Vec<_>>(), " ", true); (f(&t.n), f(&t.d)) } };
        let e = if t.delay > 0.0 { format!("e^{{-{}s}}", if t.delay == 1.0 { String::new() } else { sig4(t.delay) }) } else { String::new() };
        let a = if e.is_empty() { a } else if a == "1" { e } else if a.contains(' ') { format!("({}) {}", a, e) } else { format!("{} {}", a, e) };
        (a, b)
    }
    fn half(&self, i: usize, sym: bool) -> f64 { match &self.node[i] { Node::Block(t, _) => { let (a, b) = self.label(t, sym); (wide(&a).max(wide(&b)).max(wide(&t.name)) / 2.0 + 0.6).max(1.3) } Node::Sum(_) => RAD, Node::In => 0.0 } }

    /// Daftar bentuk gambar: R kotak, C lingkaran, L garis, A panah, D titik cabang, T teks.
    pub fn draw(&self, sym: bool) -> Vec<String> {
        let mut gap = 2.6;
        loop { let (p, ok) = self.place(sym, gap); if ok || gap > 30.0 { return p; } gap *= 1.15; }
    }
    fn place(&self, sym: bool, gap: f64) -> (Vec<String>, bool) {
        let n = self.node.len();
        let e = self.edges();
        let names = |i: usize| self.sig.iter().filter(|q| *q.1 == i).map(|q| q.0.clone()).collect::<Vec<_>>().join(" = ");
        let outs: BTreeSet<usize> = self.outputs.iter().map(|o| self.sig[o]).collect();
        let mut pic = Pic { o: vec![], lo: (f64::INFINITY, f64::INFINITY), hi: (f64::NEG_INFINITY, f64::NEG_INFINITY) };
        let mut pos: Vec<Option<(f64, f64)>> = vec![None; n];
        let mut done: BTreeSet<(usize, usize, usize)> = BTreeSet::new(); // (dari, ke, urutan masukan)
        // sisi yang sudah dipakai tiap penjumlah: (kiri, atas, bawah)
        let mut port = vec![[0usize; 3]; n];
        let mut tap = vec![0usize; n];
        let mut lanes: Vec<(f64, f64, f64)> = vec![]; // (y, x0, x1)
        let mut boxes: Vec<[f64; 4]> = vec![]; // kotak dan tulisan yang tidak boleh dilintasi kabel tegak
        let mut posts: Vec<(f64, f64, f64)> = vec![]; // kabel tegak: (x, y0, y1)
        let mut stem = vec![0.0f64; n]; // arah kabel masukan yang langsung turun atau naik ke penjumlah
        let mut fits = true;
        // Semua hubungan: (dari, ke, urutan)
        let mut wires: Vec<(usize, usize, usize)> = vec![];
        for (i, q) in self.node.iter().enumerate() { match q { Node::Sum(v) => for (k, (_, j)) in v.iter().enumerate() { wires.push((*j, i, k)); }, Node::Block(_, j) => wires.push((*j, i, 0)), _ => {} } }
        let sign = |i: usize, k: usize| if let Node::Sum(v) = &self.node[i] { v[k].0 } else { 1.0 };
        let gain = |s: f64| if s == 1.0 { "+".to_string() } else if s == -1.0 { "−".into() } else { sig4(s) };
        let mut base = 0.0;
        let mut tails: BTreeMap<usize, f64> = BTreeMap::new();
        let mut xend = 0.0f64;
        loop {
            // Jalur utama: lintasan sederhana terpanjang dari input ke output yang belum tergambar
            let free = |i: usize| pos[i].is_none();
            let mut best: Vec<usize> = vec![];
            for (a, inp) in self.inputs.iter().map(|i| self.sig[i]).enumerate().filter(|q| free(q.1)) {
                if a > 0 && !best.is_empty() { break; }
                for (b, out) in self.outputs.iter().map(|o| self.sig[o]).chain((0..n).filter(|i| e[*i].is_empty())).enumerate().filter(|q| free(q.1)) {
                    if b > 0 && !best.is_empty() { break; }
                    let mut st = vec![(vec![inp], 0usize)];
                    let mut count = 0;
                    while let Some((p, k)) = st.pop() {
                        count += 1; if count > 200000 { break; }
                        let i = *p.last().unwrap();
                        if i == out { if p.len() > best.len() { best = p; } continue; }
                        if k + 1 < e[i].len() { st.push((p.clone(), k + 1)); }
                        if let Some((j, ..)) = e[i].get(k) { if free(*j) && !p.contains(j) { let mut q = p.clone(); q.push(*j); st.push((q, 0)); } }
                    }
                }
            }
            if best.is_empty() { break; }
            let mut x = 0.0;
            for (k, i) in best.iter().enumerate() {
                let h = self.half(*i, sym);
                if k > 0 { x += gap + h + 0.9 * (e[best[k - 1]].len() as f64 - 1.0) + if e[best[k - 1]].len() > 1 { 0.9 } else { 0.45 } * wide(&names(best[k - 1])).max(0.8); }
                pos[*i] = Some((x, base));
                boxes.push([x - h, base - 1.45, x + h, base + 1.45]);
                x += h;
                if k > 0 { let j = best[k - 1]; let w = wires.iter().find(|w| w.0 == j && w.1 == *i && !done.contains(*w)).copied().unwrap(); done.insert(w); port[*i][0] += 1; let a = pos[j].unwrap().0 + self.half(j, sym); pic.path("A", &[(a, base), (x - 2.0 * h, base)]); if matches!(self.node[*i], Node::Sum(_)) { pic.text(x - 2.0 * h - 0.45, base - 0.4, 0.85, "middle", &gain(sign(*i, w.2))); } }
            }
            let last = *best.last().unwrap();
            let end = x + gap + 0.8 + 0.4 * wide(&names(last));
            xend = xend.max(end);
            if e[last].is_empty() || outs.contains(&last) { pic.path("A", &[(x, base), (end, base)]); tails.insert(last, end); }
            lanes.push((base, 0.0, end));
            let mut far = (base, base);
            // Cabang: rantai simpul yang belum tergambar di antara dua simpul yang sudah ada
            loop {
                let mut pick: Option<(Vec<usize>, Option<usize>)> = None;
                let near = |i: usize| wires.iter().any(|w| w.0 == i && pos[w.1].is_some());
                let seeds: Vec<usize> = self.inputs.iter().map(|i| self.sig[i]).filter(|i| pos[*i].is_none() && near(*i)).chain((0..n).filter(|i| pos[*i].is_some())).chain(self.inputs.iter().map(|i| self.sig[i]).filter(|i| pos[*i].is_none() && !near(*i))).collect();
                'find: for want in [true, false] { for s in &seeds {
                    if !want && pos[*s].is_none() { continue; }
                    let mut st = vec![vec![*s]];
                    let mut found: Option<Vec<usize>> = None;
                    let mut count = 0;
                    while let Some(p) = st.pop() {
                        count += 1; if count > 20000 { break; }
                        let i = *p.last().unwrap();
                        let next: Vec<usize> = wires.iter().filter(|w| w.0 == i && !done.contains(*w)).map(|w| w.1).collect();
                        let mut dead = true;
                        for j in next { if pos[j].is_some() { if want { let mut q = p.clone(); q.push(j); let own = pos[*s].is_none(); if found.as_ref().is_none_or(|f| if own { f.len() > q.len() } else { f.len() < q.len() }) { found = Some(q); } } dead = false; } else if !p.contains(&j) { let mut q = p.clone(); q.push(j); st.push(q); dead = false; } }
                        if want && found.is_some() && pos[*s].is_none() && found.as_ref().unwrap().len() == 2 { break; }
                        if !want && dead && p.len() > 1 && found.as_ref().is_none_or(|f| f.len() < p.len()) { found = Some(p); }
                    }
                    if let Some(mut f) = found { let d = if want { f.pop() } else { None }; pick = Some((f, d)); break 'find; }
                } }
                let Some((ch, dst)) = pick else { break };
                let src = ch[0];
                let mid = &ch[1..];
                let need: f64 = mid.iter().map(|i| 2.0 * self.half(*i, sym) + gap * 0.8 + 0.5 * wide(&names(*i))).sum::<f64>();
                let from = pos[src];
                let to = dst.map(|d| pos[d].unwrap());
                let right = |i: usize, p: (f64, f64)| p.0 + self.half(i, sym);
                // Titik cabang di sebelah kanan sumber
                let tx = from.map(|p| { let k = tap[src]; if stem[src] != 0.0 { p.0 + 1.7 + 0.7 * k as f64 } else { right(src, p) + 0.5 + if matches!(self.node[src], Node::In) { 0.2 } else { 0.95 * wide(&names(src)) } + 0.75 * k as f64 } });
                let back = matches!((tx, to), (Some(a), Some(b)) if b.0 < a - 1e-9);
                let (x0, x1) = match (tx, to) { (Some(a), Some(b)) => (a.min(b.0), a.max(b.0)), (None, Some(b)) => (b.0 - need - gap - wide(&names(src)), b.0), (Some(a), None) => (a, (a + need + gap).max(xend)), _ => unreachable!() };
                if x1 - x0 < need + if mid.is_empty() { 0.0 } else { 0.6 } { fits = false; }
                // Lajur kosong: umpan balik di bawah, umpan maju dan gangguan di atas
                let ref_y = to.or(from).unwrap().1;
                // Masukan ke lajur bawah datang dari bawah agar tidak memotong jalur utama
                let mut dir = if back || from.is_none() && to.is_some_and(|p| p.1 > base + 1e-9) { 1.0 } else { -1.0 };
                if let Some(d) = dst { if matches!(self.node[d], Node::Sum(_)) && port[d][if dir > 0.0 { 2 } else { 1 }] > 0 && port[d][if dir > 0.0 { 1 } else { 2 }] == 0 { dir = -dir; } }
                let direct = from.is_none() && mid.is_empty();
                let step = (x1 - x0 - mid.iter().map(|i| 2.0 * self.half(*i, sym)).sum::<f64>()) / (mid.len() + 1) as f64;
                let go = if back { -1.0 } else { 1.0 };
                let foot = from.map(|p| p.1 + 0.9 * stem[src]);
                let near = if direct { 3.0 } else if mid.is_empty() { 3.4 } else { LANE - 0.8 };
                // Kotak baru pada lajur y
                let mine = |y: f64| { let mut c = if back { x1 } else { x0 }; mid.iter().map(|i| { let h = self.half(*i, sym); c += go * (step + h); let q = [c - h, y - 1.5, c + h, y + 1.5]; c += go * h; q }).collect::<Vec<_>>() };
                let hit = |p: &(f64, f64, f64), b: &[f64; 4]| p.0 > b[0] - 0.3 && p.0 < b[2] + 0.3 && p.1.min(p.2) < b[3] - 0.1 && p.1.max(p.2) > b[1] + 0.1;
                let stand = |y: f64| { let mut v = vec![]; if let (Some(a), Some(f)) = (tx, foot) { v.push((a, f, y)); } if let Some(p) = to { v.push((p.0, y, p.1)); } v };
                let clear = |y: f64| !lanes.iter().any(|l| (l.0 - y).abs() < if mid.is_empty() { 2.4 } else { 3.6 } && l.1 < x1 + 0.4 && l.2 > x0 - 0.4);
                // Ujung kabel tegak memang menyentuh simpulnya sendiri
                let own = |b: &[f64; 4]| to.is_some_and(|p| (b[0] + b[2] - 2.0 * p.0).abs() < 1e-6 && (b[1] + b[3] - 2.0 * p.1).abs() < 1e-6);
                let good = |y: f64| clear(y) && !stand(y).iter().any(|p| boxes.iter().any(|b| !own(b) && hit(p, b))) && !mine(y).iter().any(|b| posts.iter().any(|p| hit(p, b)));
                let y = [dir, -dir].iter().flat_map(|d| (0..30).map(move |k| ref_y + d * (near + 0.8 * k as f64))).filter(|y| good(*y)).min_by(|a, b| { let c = |y: f64| (y - ref_y).abs() + if (y - ref_y) * dir < 0.0 { 6.0 } else { 0.0 }; c(*a).total_cmp(&c(*b)) })
                    .or_else(|| (0..200).map(|k| ref_y + dir * (near + 0.8 * k as f64)).find(|y| clear(*y))).unwrap_or(ref_y + dir * near);
                posts.extend(stand(y));
                boxes.extend(mine(y));
                lanes.push((y, x0, x1));
                far = (far.0.min(y), far.1.max(y));
                let mut cur; // ujung kabel saat ini
                let mut line: Vec<(f64, f64)> = vec![];
                match tx { Some(a) => { let p = from.unwrap(); let f = foot.unwrap(); let x = if stem[src] != 0.0 { p.0 } else { a }; pic.o.push(format!("D {:.4} {:.4}", x, f)); tap[src] += 1; line.push((x, f)); line.push((a, f)); line.push((a, y)); cur = a; }
                    None => { let s = names(src); if direct { let x = to.unwrap().0; pos[src] = Some((x, y)); line.push((x, y)); cur = x; let up = y < to.unwrap().1; stem[src] = if up { 1.0 } else { -1.0 }; pic.text(x, if up { y - 0.35 } else { y + 1.05 }, 1.0, "middle", &s); } else { pos[src] = Some((x0, y)); line.push((x0, y)); cur = x0; pic.text(x0 - 0.3, y + 0.33, 1.0, "end", &s); } } }
                let mut prev = src;
                for i in mid {
                    let h = self.half(*i, sym);
                    let c = cur + go * (step + h);
                    let w = wires.iter().find(|w| w.0 == prev && w.1 == *i && !done.contains(*w)).copied().unwrap();
                    done.insert(w);
                    line.push((c - go * h, y));
                    pic.path("A", &line);
                    if matches!(self.node[*i], Node::Sum(_)) { pic.text(c - go * (h + 0.45), y - 0.4, 0.85, "middle", &gain(sign(*i, w.2))); }
                    pos[*i] = Some((c, y));
                    line = vec![(c + go * h, y)];
                    cur = c + go * h;
                    // Nama sinyal keluaran blok cabang
                    let s = names(*i);
                    if !s.is_empty() { pic.text(cur + go * 0.35, y - 0.4, 0.9, if back { "end" } else { "start" }, &s); }
                    // Cabang dari rantai mundur diambil di sisi keluarnya
                    if back { tap[*i] = 0; }
                    prev = *i;
                }
                match dst {
                    Some(d) => {
                        let w = wires.iter().find(|w| w.0 == prev && w.1 == d && !done.contains(*w)).copied().unwrap();
                        done.insert(w);
                        let p = to.unwrap();
                        let up = y < p.1;
                        let side = if up { 1 } else { 2 };
                        let k = port[d][side] as f64;
                        port[d][side] += 1;
                        let (dx, r) = (0.0 - 0.42 * k, self.half(d, sym).min(RAD));
                        let ry = (r * r - dx * dx).max(0.05).sqrt();
                        line.push((p.0 + dx, y));
                        line.push((p.0 + dx, if up { p.1 - ry } else { p.1 + ry }));
                        pic.path("A", &line);
                        if matches!(self.node[d], Node::Sum(_)) { pic.text(p.0 + dx + if k > 0.0 { -0.45 } else { 0.5 }, if up { p.1 - ry - 0.35 } else { p.1 + ry + 0.95 }, 0.85, "middle", &gain(sign(d, w.2))); }
                    }
                    None => { let l = *mid.last().unwrap(); let b = xend.max(cur + gap); line.push((b, y)); pic.path("A", &line); tails.insert(l, b); }
                }
            }
            base = far.1 + LANE + 1.5;
        }
        // Kotak, lingkaran, dan nama sinyal
        for i in 0..n {
            let Some((x, y)) = pos[i] else { continue };
            let s = names(i);
            match &self.node[i] {
                Node::In => { if !pic.o.iter().any(|q| q.starts_with('T') && q.ends_with(&format!(" {}", s))) { pic.text(x - 0.3, y + 0.33, 1.0, "end", &s); } }
                Node::Sum(_) => { pic.o.push(format!("C {:.4} {:.4} {}", x, y, RAD)); pic.see(x - RAD, y - RAD); pic.see(x + RAD, y + RAD); }
                Node::Block(t, _) => {
                    let h = self.half(i, sym);
                    let (a, b) = self.label(t, sym);
                    let one = b == "1";
                    let v = if one { 0.95 } else { 1.45 };
                    pic.o.push(format!("R {:.4} {:.4} {:.4} {:.4}", x - h, y - v, 2.0 * h, 2.0 * v));
                    pic.see(x - h, y - v); pic.see(x + h, y + v);
                    if one { pic.text(x, y + 0.35, 1.0, "middle", &a); } else { pic.text(x, y - 0.4, 1.0, "middle", &a); pic.path("L", &[(x - h + 0.35, y), (x + h - 0.35, y)]); pic.text(x, y + 1.05, 1.0, "middle", &b); }
                    if !t.name.is_empty() { pic.text(x, y - v - 0.3, 0.9, "middle", &format!("{}(s)", t.name)); }
                }
            }
            if !matches!(self.node[i], Node::In) && !s.is_empty() {
                let r = x + self.half(i, sym);
                if let Some(b) = tails.get(&i) { pic.text(b + 0.3, y + 0.33, 1.0, "start", &s); }
                else if lanes.iter().any(|l| l.0 == y && l.1 == 0.0) { pic.text(r + 0.3, y - 0.4, 0.9, "start", &s); }
            }
        }
        let mut o = vec![format!("B {:.4} {:.4} {:.4} {:.4}", pic.lo.0, pic.lo.1, pic.hi.0, pic.hi.1)];
        o.extend(pic.o);
        (o, fits)
    }
}
