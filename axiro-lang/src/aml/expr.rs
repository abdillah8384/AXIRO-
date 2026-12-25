//! Evaluasi ekspresi model menjadi matriks afin + atom nonlinear (relu, abs, kuadrat, produk).
//!
//! Setiap atom mendapat variabel bantu `t`. Bila `t` hanya dipakai secara cembung, epigraf
//! (`t >= f(e)`) sudah tepat; bila tidak, dipakai bentuk eksak lewat pasangan komplementaritas
//! (relu/abs) atau amplop McCormick (produk).

use std::collections::HashMap;

use std::sync::Arc;

use super::dsl::{Ast, Chain, Section, Stmt, VarDecl};
use super::funs::Fun;
use super::program::{Bilin, Def, Lin, Nl, Pair, Program, Psd, Row, Sq, INF};
use super::sets::{tuple, Key, Set, World};
use crate::tensor::Tensor;

#[derive(Clone, Debug)]
pub enum V {
    K(Tensor),
    A { r: usize, c: usize, d: Vec<Lin> },
    /// Himpunan dan domain model; disimpan di antara data dengan nama `#`
    W(Arc<World>),
}
pub const WORLD: &str = "#";

impl V {
    pub fn scalar(v: f64) -> V { V::K(Tensor::from_vec(1, 1, vec![v])) }
    fn shape(&self) -> (usize, usize) { match self { V::K(t) => (t.rows, t.cols), V::A { r, c, .. } => (*r, *c), V::W(_) => (0, 0) } }
    fn len(&self) -> usize { let (r, c) = self.shape(); r * c }
    fn at(&self, i: usize) -> Lin { match self { V::K(t) => Lin::konst(t.data[i]), V::A { d, .. } => d[i].clone(), V::W(_) => Lin::konst(0.0) } }
    pub fn lins(&self) -> Vec<Lin> { (0..self.len()).map(|i| self.at(i)).collect() }
    pub fn build(r: usize, c: usize, d: Vec<Lin>) -> V {
        if d.iter().all(|e| e.is_const()) { V::K(Tensor::from_vec(r, c, d.iter().map(|e| e.c).collect())) } else { V::A { r, c, d } }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind { Relu, Abs, Sq, Prod, Max, Fun(Fun) }

#[derive(Clone, Debug)]
pub struct Atom { t: usize, kind: Kind, a: Lin, b: Lin, /** pilihan lain untuk `max` */ more: Vec<Lin>, lower: bool }

/// Satu blok masalah dalam (level bawah) yang sudah berbentuk QP/LP cembung.
#[derive(Clone, Debug, Default)]
pub struct Lower {
    pub vars: Vec<usize>,
    pub rows: Vec<Row>,
    pub obj: Lin,
    pub quad: Vec<(f64, Lin)>,
    /// suku silang w * a(x) * b(y) pada tujuan level bawah (contoh: harga * permintaan)
    pub cross: Vec<(f64, Lin, Lin)>,
}

pub struct Ctx {
    pub p: Program,
    pub env: HashMap<String, V>,
    /// variabel level bawah (batasnya menjadi baris KKT)
    pub is_low: Vec<bool>,
    pub(super) atoms: Vec<Atom>,
    pub low_mode: bool,
    pub(super) world: Arc<World>,
    /// Label indeks yang sedang berjalan dan himpunan asalnya, per slot
    pub(super) loc: Vec<Key>,
    pub(super) root: Vec<Option<Arc<Set>>>,
    /// Label lengkap kombinasi yang sedang dikunjungi
    pub(super) cur: Vec<Key>,
    pub(super) curoot: Vec<Option<Arc<Set>>>,
    pub(super) buf: Vec<Key>,
    /// Kendala bantu (semi, pwl, `->`, `or`)
    side: Vec<Row>,
    /// Denda kendala lunak, ditambahkan ke fungsi tujuan
    pen: Lin,
    /// Kelonggaran kendala lunak: (nama, variabel, tanda)
    pub softs: Vec<(String, usize, f64)>,
    /// Asal tiap baris: (nomor baris model, nomor anggota, bagian, tanda)
    pub who: Vec<(usize, u32, u32, f64)>,
    /// Bila terisi, hanya kendala ini yang dipakai (pencarian konflik)
    pub only: Option<std::collections::HashSet<(usize, u32)>>,
    /// Kelonggaran bersama kendala matriks bila model tidak punya tujuan
    pub margin: Option<usize>,
    pub free_margin: bool,
    /// Semua kendala dilonggarkan dengan denda 1 (`repair`)
    pub elastic: bool,
}

/// Awalan pesan galat yang berarti "level bawah bukan QP cembung yang afin terhadap level atas".
pub const NOT_KKT: &str = "[non-KKT] ";

impl Ctx {
    pub fn new(captures: &HashMap<String, V>) -> Ctx {
        let world = match captures.get(WORLD) { Some(V::W(w)) => w.clone(), _ => Default::default() };
        Ctx { p: Program::default(), env: captures.clone(), is_low: Vec::new(), atoms: Vec::new(), low_mode: false, world, loc: vec![], root: vec![], cur: vec![], curoot: vec![], buf: vec![],
            side: vec![], pen: Lin::default(), softs: vec![], who: vec![], only: None, elastic: false, margin: None, free_margin: false }
    }

    pub fn new_var(&mut self, lo: f64, hi: f64, int: bool) -> usize {
        self.is_low.push(self.low_mode);
        self.p.add_var(lo, hi, int)
    }

    pub fn declare(&mut self, s: &Section, caps: &HashMap<String, V>) -> Result<(), String> {
        self.free_margin = s.obj.is_none() && !s.worst;
        let mut k = Ctx::new(caps);
        for v in &s.vars {
            let (r, c, lo, hi) = decl_info(&mut k, v)?;
            if v.semi && self.low_mode { return Err(format!("{}var {}: 'semi' tidak didukung di level bawah", NOT_KKT, v.name)); }
            let d = (0..r * c).map(|i| {
                if !v.semi { return Lin::var(self.new_var(lo[i], hi[i], v.int)); }
                // 0 atau di antara lo dan hi: lo*u <= x <= hi*u
                let x = self.new_var(lo[i].min(0.0), hi[i].max(0.0), v.int);
                let u = self.new_var(0.0, 1.0, true);
                self.side.push(Row { e: Lin { t: vec![(x, -1.0), (u, lo[i])], c: 0.0 }, eq: false });
                self.side.push(Row { e: Lin { t: vec![(x, 1.0), (u, -hi[i])], c: 0.0 }, eq: false });
                Lin::var(x)
            }).collect();
            let mut d: Vec<Lin> = d;
            if v.sym {
                if r != c { return Err(format!("var {}: 'symmetric' butuh matriks persegi, bukan {}x{}", v.name, r, c)); }
                // Segitiga bawah memakai variabel segitiga atas; kolom yang tidak terpakai dikunci
                for i in 0..r { for j in 0..i { let k = d[i * c + j].t[0].0; self.p.lo[k] = 0.0; self.p.hi[k] = 0.0; d[i * c + j] = d[j * c + i].clone(); } }
            }
            self.env.insert(v.name.clone(), V::A { r, c, d });
        }
        Ok(())
    }

    /// Kendala sebagai baris linear `e <= 0` / `e == 0`, urut sesuai penulisan.
    pub fn stmts(&mut self, s: &Section) -> Result<Vec<Row>, String> {
        let mut rows = Vec::new();
        for st in &s.stmts {
            match st {
                Stmt::Let { name, over: None, e, line } => { let v = self.eval(e).map_err(|m| tag(&format!("baris {}, {}", line, name), m))?; self.env.insert(name.clone(), v); }
                Stmt::Let { name, over: Some(o), e, line } => {
                    let d = self.world.doms[name].clone();
                    let slots = self.enter(o, &d);
                    let mut v = Vec::with_capacity(d.n);
                    for i in 0..d.n {
                        let k = d.key(i);
                        for (c, s) in &slots { self.loc[*s] = k[*c]; }
                        v.push(self.lin(e).map_err(|m| tag(&format!("baris {}, {}[{}]", line, name, tuple(&k)), m))?);
                    }
                    self.env.insert(name.clone(), V::build(d.n, 1, v));
                }
                Stmt::Con { line, over: None, .. } => { if self.only.as_ref().is_none_or(|o| o.contains(&(*line, 0))) { self.con(st, None, 0, &mut rows)?; } }
                Stmt::Con { line, over: Some(o), .. } => {
                    let d = self.world.cons[line].clone();
                    let slots = self.enter(o, &d);
                    for i in 0..d.n {
                        if self.only.as_ref().is_some_and(|o| !o.contains(&(*line, i as u32))) { continue; }
                        let k = d.key(i);
                        for (c, s) in &slots { self.loc[*s] = k[*c]; }
                        self.con(st, Some(&k), i as u32, &mut rows)?;
                    }
                }
            }
        }
        Ok(rows)
    }

    /// Satu kendala (atau satu anggota kendala berindeks) menjadi baris.
    fn con(&mut self, st: &Stmt, key: Option<&[Key]>, inst: u32, rows: &mut Vec<Row>) -> Result<(), String> {
        let Stmt::Con { label, line, first, rest, alts, when, soft, .. } = st else { return Ok(()) };
        let name = |k: Option<&[Key]>| match k { Some(k) => format!("{}[{}]", label, tuple(k)), None => label.clone() };
        let err = |m: String| tag(&format!("baris {}, kendala '{}'", line, name(key)), m);
        let base = rows.len();
        let mut sign = vec![];
        let mut out = self.chain(first, rest, key.is_some(), &mut sign).map_err(err)?;
        if !alts.is_empty() {
            if self.low_mode { return Err(err(format!("{}'or' tidak didukung di level bawah", NOT_KKT))); }
            let mut all = vec![out];
            for (f, r) in alts as &Vec<Chain> { all.push(self.chain(f, r, key.is_some(), &mut vec![]).map_err(err)?); }
            if all.iter().flatten().all(|r| r.e.is_const()) {
                // Semua sudah berupa angka: cukup satu pilihan yang terpenuhi
                let bad = |v: &Vec<Row>| v.iter().map(|r| if r.eq { r.e.c.abs() } else { r.e.c }).fold(0.0, f64::max);
                out = all.into_iter().min_by(|a, b| bad(a).total_cmp(&bad(b))).unwrap();
            } else {
                let mut one = Lin::konst(1.0);
                out = vec![];
                for a in all { let z = Lin::var(self.new_var(0.0, 1.0, true)); one = one.axpy(-1.0, &z); let r = self.gate(a, &z, 1.0); out.extend(r); }
                out.push(Row { e: one, eq: false });
            }
        }
        if let Some((e, v)) = when {
            let b = if key.is_some() { self.lin(e) } else { self.eval(e).and_then(|v| if v.len() == 1 { Ok(v.at(0)) } else { Err("syarat '->' harus satu variabel biner".into()) }) }.map_err(err)?;
            if b.is_const() { if (b.c - v).abs() > 0.5 { out.clear(); } }
            else {
                if self.low_mode { return Err(err(format!("{}'->' tidak didukung di level bawah", NOT_KKT))); }
                if !b.t.iter().all(|&(i, _)| self.p.int[i]) || { let (l, h) = b.range(&self.p.lo, &self.p.hi); l < -1e-9 || h > 1.0 + 1e-9 } { return Err(err("sisi kiri '->' harus variabel biner".into())); }
                out = self.gate(out, &b, *v);
            }
        }
        let w = match soft { Some(e) => Some(if key.is_some() { self.num(e) } else { self.eval(e).map(|v| if let V::K(t) = &v { t.data.first().copied() } else { None }) }.map_err(err)?.filter(|w| *w >= 0.0).ok_or_else(|| err("biaya 'soft' harus angka >= 0".into()))?), None if self.elastic => Some(1.0), None => None };
        if let Some(w) = w {
            let part = std::mem::take(&mut out);
            for (j, r) in part.into_iter().enumerate() {
                let sg = sign.get(j).copied().unwrap_or(1.0);
                if r.e.is_const() && !self.elastic { self.pen.c += w * if r.eq { r.e.c.abs() } else { r.e.c.max(0.0) }; continue; }
                let up = self.new_var(0.0, INF, false);
                self.softs.push((name(key), up, sg));
                let mut e = r.e.axpy(-1.0, &Lin::var(up));
                self.pen = self.pen.axpy(w, &Lin::var(up));
                if r.eq { let dn = self.new_var(0.0, INF, false); self.softs.push((name(key), dn, -sg)); e = e.axpy(1.0, &Lin::var(dn)); self.pen = self.pen.axpy(w, &Lin::var(dn)); }
                out.push(Row { e, eq: r.eq });
            }
        }
        for (i, _) in out.iter().enumerate() { self.who.push((*line, inst, i as u32, sign.get(i).copied().unwrap_or(1.0))); }
        rows.extend(out);
        debug_assert!(self.who.len() >= rows.len() - base);
        Ok(())
    }

    fn chain(&mut self, first: &Ast, rest: &[(&'static str, Ast)], scalar: bool, sign: &mut Vec<f64>) -> Result<Vec<Row>, String> {
        let mut out = vec![];
        if scalar && !rest.iter().any(|r| r.0 == "<<" || r.0 == ">>") {
            let mut l = first;
            for (op, r) in rest {
                let s = if *op == ">=" { -1.0 } else { 1.0 };
                let (mut t, mut c) = (vec![], 0.0);
                self.acc(l, s, &mut t, &mut c)?;
                self.acc(r, -s, &mut t, &mut c)?;
                out.push(Row { e: Lin::from_terms(t, c), eq: *op == "==" });
                sign.push(s);
                l = r;
            }
            return Ok(out);
        }
        let mut l = self.eval(first)?;
        for (op, e) in rest {
            let r = self.eval(e)?;
            let d = self.add(&l, &r, -1.0)?;
            let s = if *op == ">=" { -1.0 } else { 1.0 };
            if *op == "<<" || *op == ">>" { let q = self.definite(&d, if *op == ">>" { 1.0 } else { -1.0 })?; out.extend(q); l = r; continue; }
            for e in d.lins() { out.push(Row { e: if s < 0.0 { e.scale(-1.0) } else { e }, eq: *op == "==" }); sign.push(s); }
            l = r;
        }
        Ok(out)
    }

    /// s * M harus definit positif. Konstanta diperiksa langsung lewat nilai eigen terkecilnya.
    fn definite(&mut self, d: &V, s: f64) -> Result<Vec<Row>, String> {
        let (r, c) = d.shape();
        if r != c { return Err(format!("'<<' dan '>>' butuh matriks persegi, bukan {}x{}", r, c)); }
        if self.low_mode { return Err(format!("{}kendala matriks tidak didukung di level bawah", NOT_KKT)); }
        let l = d.lins();
        let size = 1.0 + l.iter().flat_map(|e| e.t.iter().map(|t| t.1.abs()).chain([e.c.abs()])).fold(0.0, f64::max);
        let mut e = vec![];
        for j in 0..c { for i in 0..=j {
            let (a, b) = (&l[i * c + j], &l[j * c + i]);
            let g = a.axpy(-1.0, b);
            if g.c.abs().max(g.t.iter().map(|t| t.1.abs()).fold(0.0, f64::max)) > 1e-8 * size { return Err(format!("matriks di '<<' atau '>>' tidak simetris pada unsur ({}, {}); pakai 'var P[n, n] symmetric' dan tulis pasangan transposenya", i + 1, j + 1)); }
            e.push(a.scale(0.5 * s).axpy(0.5 * s, b));
        } }
        if e.iter().all(|e| e.is_const()) {
            let mut u: Vec<f64> = e.iter().map(|e| e.c).collect();
            let mut k = 0;
            for j in 0..c { for i in 0..=j { if i != j { u[k] *= std::f64::consts::SQRT_2; } k += 1; } }
            return Ok(vec![Row { e: Lin::konst(-axiro_solver::psd::min_eig(&u, c)), eq: false }]);
        }
        // Tanda << dan >> bersifat tegas: tanpa tujuan, kelonggarannya dimaksimalkan
        let m = if self.free_margin { if self.margin.is_none() { self.margin = Some(self.new_var(0.0, 1.0, false)); } self.margin } else { None };
        let mut k = 0;
        for j in 0..c { k += j; match m { Some(v) => e[k] = e[k].axpy(-1.0, &Lin::var(v)), None => e[k].c -= 1e-8 * size.min(1e3) } k += 1; }
        self.p.psd.push(Psd { k: c, e });
        Ok(vec![])
    }

    /// Berlakukan baris hanya bila biner `b` bernilai `v`. M dihitung dari batas variabel; bila batasnya
    /// tak hingga dipakai pasangan komplementaritas, jadi tidak ada angka M yang ditebak.
    fn gate(&mut self, part: Vec<Row>, b: &Lin, v: f64) -> Vec<Row> {
        // off = 1 ketika kendala tidak berlaku
        let off = if v == 1.0 { Lin::konst(1.0).axpy(-1.0, b) } else { b.clone() };
        let on = Lin::konst(1.0).axpy(-1.0, &off);
        let mut out = vec![];
        for r in part {
            for e in if r.eq { vec![r.e.clone(), r.e.scale(-1.0)] } else { vec![r.e] } {
                let m = e.range(&self.p.lo, &self.p.hi).1;
                if m <= 0.0 { continue; }
                if m < 1e7 { out.push(Row { e: e.axpy(-m, &off), eq: false }); continue; }
                let s = Lin::var(self.new_var(0.0, INF, false));
                out.push(Row { e: e.axpy(-1.0, &s), eq: false });
                self.p.pairs.push(Pair { p: s, q: on.clone() });
            }
        }
        out
    }

    /// Fungsi tujuan, dinormalkan ke minimisasi.
    pub fn objective(&mut self, s: &Section) -> Result<Lin, String> {
        let pen = std::mem::take(&mut self.pen);
        if self.elastic { return Ok(pen); }
        let Some(o) = &s.obj else { return Ok(match self.margin { Some(m) => pen.axpy(-1.0, &Lin::var(m)), None => pen }) };
        let v = self.eval(o).map_err(|m| tag("fungsi tujuan", m))?;
        if v.len() != 1 { return Err(format!("fungsi tujuan harus skalar, bukan {}x{} (gunakan sum())", v.shape().0, v.shape().1)); }
        Ok(v.at(0).scale(if s.max { -1.0 } else { 1.0 }).axpy(1.0, &pen))
    }

    pub fn eval(&mut self, a: &Ast) -> Result<V, String> {
        match a {
            Ast::Num(_) | Ast::Id(_) | Ast::Neg(_) | Ast::Bin(..) | Ast::Call(..) | Ast::Block(_) => self.full(a),
            Ast::Index(x, _) if !matches!(**x, Ast::Id(_)) => self.full(a),
            _ => Ok(V::build(1, 1, vec![self.lin(a)?])),
        }
    }

    /// Evaluasi matriks (tanpa jalan pintas skalar).
    pub fn full(&mut self, a: &Ast) -> Result<V, String> {
        Ok(match a {
            Ast::Num(v) => V::scalar(*v),
            Ast::Id(n) => self.env.get(n).cloned().ok_or_else(|| self.unknown(n))?,
            Ast::Neg(x) => { let v = self.eval(x)?; scale(&v, -1.0) }
            Ast::Bin(op, x, y) => {
                let (l, r) = (self.eval(x)?, self.eval(y)?);
                match *op {
                    "+" => self.add(&l, &r, 1.0)?,
                    "-" => self.add(&l, &r, -1.0)?,
                    "*" => self.mul(&l, &r)?,
                    "@" => self.matmul(&l, &r)?,
                    "/" if !matches!(r, V::K(_)) && !self.low_mode => { let q = self.apply(Fun::Pow(-1.0), &r); self.mul(&l, &q)? }
                    "/" => match &r {
                        V::K(t) => {
                            if t.data.contains(&0.0) { return Err("pembagian dengan nol".into()); }
                            let inv = Tensor::from_vec(t.rows, t.cols, t.data.iter().map(|v| 1.0 / v).collect());
                            self.mul(&l, &V::K(inv))?
                        }
                        _ => return Err(format!("{}pembagian dengan variabel keputusan tidak didukung", NOT_KKT)),
                    },
                    "^" => match (&l, &r) {
                        (V::K(b), V::K(e)) if e.data.len() == 1 => V::K(map(b, |v| v.powf(e.data[0]))),
                        (_, V::K(e)) if e.data.len() == 1 && e.data[0] == 2.0 => {
                            let (rr, c) = l.shape();
                            V::build(rr, c, l.lins().into_iter().map(|e| self.atom(Kind::Sq, e, None)).collect())
                        }
                        (_, V::K(e)) if e.data.len() == 1 && e.data[0] == 1.0 => l.clone(),
                        _ if self.low_mode => return Err(format!("{}pangkat pada variabel di level bawah hanya mendukung ^2", NOT_KKT)),
                        (_, V::K(e)) if e.data.len() == 1 => self.apply(Fun::Pow(e.data[0]), &l),
                        _ => { let g = self.apply(Fun::Log, &l); let m = self.mul(&g, &r)?; self.apply(Fun::Exp, &m) }
                    },
                    _ => unreachable!(),
                }
            }
            Ast::Index(x, ix) => {
                let v = self.eval(x)?;
                let mut k = Vec::new();
                for i in ix {
                    match self.eval(i)? {
                        V::K(t) if t.data.len() == 1 && t.data[0] >= 0.0 => k.push(t.data[0] as usize),
                        _ => return Err("indeks harus angka konstan >= 0".into()),
                    }
                }
                let (r, c) = v.shape();
                let p = match k[..] {
                    [i] if r == 1 || c == 1 => i,
                    [i, j] if j < c => i * c + j,
                    _ => return Err(format!("indeks tidak cocok untuk ukuran {}x{}", r, c)),
                };
                if p >= r * c { return Err(format!("indeks di luar ukuran {}x{}", r, c)); }
                V::build(1, 1, vec![v.at(p)])
            }
            Ast::Call(f, args) if f == "min" || f == "max" => {
                let s = if f == "max" { 1.0 } else { -1.0 };
                let mut l = vec![];
                for x in args { l.extend(self.eval(x)?.lins()); }
                if l.is_empty() { return Err(format!("{}() atas data kosong", f)); }
                V::build(1, 1, vec![self.extreme(l, s > 0.0)])
            }
            Ast::Call(f, args) if matches!(f.as_str(), "sinh" | "cosh" | "sigmoid") => {
                let v = self.eval(&args[0])?;
                if let V::K(t) = &v { return Ok(V::K(map(t, |x| match f.as_str() { "sinh" => x.sinh(), "cosh" => x.cosh(), _ => 1.0 / (1.0 + (-x).exp()) }))); }
                if self.low_mode { return Err(format!("{}{}() tidak didukung di level bawah", NOT_KKT, f)); }
                if f == "sigmoid" { let h = self.apply(Fun::Tanh, &scale(&v, 0.5)); let h = scale(&h, 0.5); self.add(&h, &V::scalar(0.5), 1.0)? }
                else { let (a, b) = (self.apply(Fun::Exp, &v), self.apply(Fun::Exp, &scale(&v, -1.0))); let s = self.add(&a, &b, if f == "cosh" { 1.0 } else { -1.0 })?; scale(&s, 0.5) }
            }
            Ast::Call(f, args) if matches!(f.as_str(), "eye" | "zeros") => {
                let mut k = vec![];
                for x in args { match self.num(x)? { Some(v) if v >= 1.0 && v.fract() == 0.0 => k.push(v as usize), _ => return Err(format!("{}(): ukuran harus bilangan bulat positif", f)) } }
                let (r, c) = (k[0], *k.last().unwrap());
                let mut t = Tensor::zeros(r, c);
                if f == "eye" { for i in 0..r { t.data[i * c + i] = 1.0; } }
                V::K(t)
            }
            Ast::Call(f, args) if f == "trace" || f == "diag" => {
                let v = self.eval(&args[0])?;
                let (r, c) = v.shape();
                if f == "trace" { if r != c { return Err(format!("trace() butuh matriks persegi, bukan {}x{}", r, c)); } total(&V::build(r, 1, (0..r).map(|i| v.at(i * c + i)).collect()), 1.0) }
                else if r == 1 || c == 1 { let n = r * c; V::build(n, n, (0..n * n).map(|k| if k / n == k % n { v.at(k / n) } else { Lin::konst(0.0) }).collect()) }
                else { V::build(r.min(c), 1, (0..r.min(c)).map(|i| v.at(i * c + i)).collect()) }
            }
            Ast::Block(rows) => {
                let mut out: Vec<Vec<Lin>> = vec![];
                let mut width = None;
                for row in rows {
                    let mut p = vec![];
                    for x in row { p.push(self.eval(x)?); }
                    let h = p.iter().map(|v| v.shape().0).max().unwrap_or(0);
                    let mut lines = vec![vec![]; h];
                    for v in &p { let (r, c) = v.shape(); if r != h { return Err(format!("matriks balok: tinggi {} dan {} dalam satu baris", r, h)); } for i in 0..r { for j in 0..c { lines[i].push(v.at(i * c + j)); } } }
                    let w = lines.first().map(|l| l.len()).unwrap_or(0);
                    if *width.get_or_insert(w) != w { return Err(format!("matriks balok: lebar baris {} dan {}", width.unwrap(), w)); }
                    out.extend(lines);
                }
                V::build(out.len(), width.unwrap_or(0), out.into_iter().flatten().collect())
            }
            Ast::Call(f, args) if f == "pwl" => {
                let (x, V::K(a), V::K(b)) = (self.eval(&args[0])?, self.eval(&args[1])?, self.eval(&args[2])?) else { return Err("pwl(x, X, Y): X dan Y harus data".into()) };
                let (r, c) = x.shape();
                let mut d = vec![];
                for e in x.lins() { d.push(self.pwl(e, &a.data, &b.data)?); }
                V::build(r, c, d)
            }
            Ast::Call(f, args) => {
                let v = self.eval(&args[0])?;
                let (r, c) = v.shape();
                match f.as_str() {
                    "sum" => total(&v, 1.0),
                    "mean" => total(&v, 1.0 / v.len() as f64),
                    "T" => {
                        let mut d = Vec::with_capacity(r * c);
                        for j in 0..c { for i in 0..r { d.push(v.at(i * c + j)); } }
                        V::build(c, r, d)
                    }
                    "sumsq" => self.sumsq(&v, 1.0),
                    "mse" => {
                        let y = self.eval(&args[1])?;
                        let d = self.add(&v, &y, -1.0)?;
                        self.sumsq(&d, 1.0 / d.len() as f64)
                    }
                    "dot" => {
                        let y = self.eval(&args[1])?;
                        if v.len() != y.len() { return Err("dot(a, b): panjang harus sama".into()); }
                        let m = self.mul(&v, &y)?;
                        total(&m, 1.0)
                    }
                    "abs" | "norm1" | "relu" => {
                        let k = if f == "relu" { Kind::Relu } else { Kind::Abs };
                        let d = v.lins().into_iter().map(|e| self.atom(k, e, None)).collect();
                        let m = V::build(r, c, d);
                        if f == "norm1" { total(&m, 1.0) } else { m }
                    }
                    _ => match &v {
                        V::K(t) => V::K(map(t, |x| match f.as_str() { "exp" => x.exp(), "log" => x.ln(), "round" => x.round(), "floor" => x.floor(), "ceil" => x.ceil(), "sin" => x.sin(), "cos" => x.cos(), "tan" => x.tan(), "tanh" => x.tanh(), "atan" => x.atan(), "sign" => if x == 0.0 { 0.0 } else { x.signum() }, "asin" => x.asin(), "acos" => x.acos(), "sat" => x.clamp(-1.0, 1.0), _ => x.sqrt() })),
                        _ if !self.low_mode && Fun::of(f).is_some() => self.apply(Fun::of(f).unwrap(), &v),
                        _ => return Err(format!("{}{}() dari variabel keputusan hanya didukung bila variabelnya milik level atas dan dipakai di level bawah", NOT_KKT, f)),
                    },
                }
            }
            _ => return self.eval(a),
        })
    }

    /// Fungsi satu variabel per elemen.
    fn apply(&mut self, f: Fun, v: &V) -> V {
        let (r, c) = v.shape();
        let d = v.lins().into_iter().map(|e| self.curve(f, e)).collect();
        V::build(r, c, d)
    }
    pub fn curve(&mut self, f: Fun, e: Lin) -> Lin { self.atom(Kind::Fun(f), e, None) }

    pub fn square(&mut self, e: Lin) -> Lin { self.atom(Kind::Sq, e, None) }

    /// Nilai terbesar (atau terkecil) dari beberapa ekspresi.
    pub fn extreme(&mut self, mut l: Vec<Lin>, max: bool) -> Lin {
        let s = if max { 1.0 } else { -1.0 };
        for e in &mut l { *e = e.scale(s); }
        // Suku yang konstan cukup diwakili satu
        let k = l.iter().filter(|e| e.is_const()).map(|e| e.c).fold(f64::NEG_INFINITY, f64::max);
        l.retain(|e| !e.is_const());
        if k.is_finite() { l.push(Lin::konst(k)); }
        if l.is_empty() { return Lin::konst(0.0); }
        if l.len() == 1 { return l.remove(0).scale(s); }
        let r: Vec<(f64, f64)> = l.iter().map(|e| e.range(&self.p.lo, &self.p.hi)).collect();
        let lo = r.iter().map(|v| v.0).fold(f64::NEG_INFINITY, f64::max);
        let hi = r.iter().map(|v| v.1).fold(f64::NEG_INFINITY, f64::max);
        let t = self.new_var(lo, hi, false);
        self.atoms.push(Atom { t, kind: Kind::Max, a: Lin::default(), b: Lin::default(), more: l, lower: self.low_mode });
        Lin::var(t).scale(s)
    }

    /// Fungsi linear sepotong-sepotong lewat titik (X, Y), dengan biner per ruas.
    fn pwl(&mut self, x: Lin, a: &[f64], b: &[f64]) -> Result<Lin, String> {
        let n = a.len();
        if n < 2 || b.len() != n || a.windows(2).any(|w| w[1] <= w[0]) { return Err("pwl(x, X, Y): X harus naik dan sama panjang dengan Y (minimal 2 titik)".into()); }
        if x.is_const() {
            let v = x.c.clamp(a[0], a[n - 1]);
            let k = (1..n - 1).find(|k| v <= a[*k]).unwrap_or(n - 1);
            return Ok(Lin::konst(b[k - 1] + (b[k] - b[k - 1]) * (v - a[k - 1]) / (a[k] - a[k - 1])));
        }
        if self.low_mode { return Err(format!("{}pwl() tidak didukung di level bawah", NOT_KKT)); }
        let w: Vec<usize> = (0..n).map(|_| self.new_var(0.0, 1.0, false)).collect();
        let sum = |c: &dyn Fn(usize) -> f64, k: f64| Lin::from_terms(w.iter().enumerate().map(|(i, v)| (*v, c(i))).collect(), k);
        self.side.push(Row { e: sum(&|_| 1.0, -1.0), eq: true });
        self.side.push(Row { e: sum(&|i| a[i], 0.0).axpy(-1.0, &x), eq: true });
        if n > 2 {
            let z: Vec<usize> = (0..n - 1).map(|_| self.new_var(0.0, 1.0, true)).collect();
            self.side.push(Row { e: Lin::from_terms(z.iter().map(|v| (*v, 1.0)).collect(), -1.0), eq: true });
            for i in 0..n {
                let mut t = vec![(w[i], 1.0)];
                if i > 0 { t.push((z[i - 1], -1.0)); }
                if i < n - 1 { t.push((z[i], -1.0)); }
                self.side.push(Row { e: Lin::from_terms(t, 0.0), eq: false });
            }
        }
        Ok(sum(&|i| b[i], 0.0))
    }

    fn binary(&self, e: &Lin) -> bool { matches!(e.t[..], [(i, a)] if a == 1.0 && e.c == 0.0 && self.p.int[i] && self.p.lo[i] >= 0.0 && self.p.hi[i] <= 1.0) }

    fn sumsq(&mut self, v: &V, w: f64) -> V {
        let mut acc = Lin::konst(0.0);
        let mut t = Vec::new();
        for e in v.lins() {
            let a = self.atom(Kind::Sq, e, None);
            acc.c += w * a.c;
            t.extend(a.t.into_iter().map(|(i, x)| (i, w * x)));
        }
        V::build(1, 1, vec![Lin::from_terms(t, acc.c)])
    }

    fn atom(&mut self, kind: Kind, a: Lin, b: Option<Lin>) -> Lin {
        let b = b.unwrap_or_default();
        if a.is_const() && (kind != Kind::Prod || b.is_const()) {
            return Lin::konst(match kind { Kind::Relu => a.c.max(0.0), Kind::Abs => a.c.abs(), Kind::Sq => a.c * a.c, Kind::Prod => a.c * b.c, Kind::Max => a.c, Kind::Fun(f) => f.eval(a.c) });
        }
        // Kuadrat variabel biner adalah dirinya sendiri
        if kind == Kind::Sq { if let ([(i, k)], 0.0) = (&a.t[..], a.c) { if self.binary(&Lin::var(*i)) { return Lin { t: vec![(*i, k * k)], c: 0.0 }; } } }
        if kind == Kind::Prod && a.t == b.t && a.c == b.c { return self.atom(Kind::Sq, a, None); }
        let (l, h) = a.range(&self.p.lo, &self.p.hi);
        let (lo, hi) = match kind {
            Kind::Relu => (l.max(0.0), h.max(0.0)),
            Kind::Max => (l, h),
            Kind::Fun(f) => f.range(l, h),
            Kind::Abs | Kind::Sq => {
                let m = l.abs().max(h.abs());
                let z = if l <= 0.0 && h >= 0.0 { 0.0 } else { l.abs().min(h.abs()) };
                if kind == Kind::Abs { (z, m) } else { (z * z, m * m) }
            }
            Kind::Prod => {
                let (bl, bh) = b.range(&self.p.lo, &self.p.hi);
                let c = [l * bl, l * bh, h * bl, h * bh];
                if c.iter().any(|v| v.is_nan()) { (-INF, INF) } else { (c.iter().copied().fold(INF, f64::min), c.iter().copied().fold(-INF, f64::max)) }
            }
        };
        let t = self.new_var(lo, hi, false);
        self.atoms.push(Atom { t, kind, a, b, more: vec![], lower: self.low_mode });
        Lin::var(t)
    }

    fn add(&self, l: &V, r: &V, s: f64) -> Result<V, String> {
        if let (V::K(a), V::K(b)) = (l, r) {
            if (a.rows, a.cols) == (b.rows, b.cols) {
                return Ok(V::K(Tensor::from_vec(a.rows, a.cols, a.data.iter().zip(&b.data).map(|(x, y)| x + s * y).collect())));
            }
        }
        let ((r1, c1), (r2, c2)) = (l.shape(), r.shape());
        let (rr, cc) = broadcast((r1, c1), (r2, c2))?;
        let (sl, sr) = (l.len() == 1, r.len() == 1);
        Ok(V::build(rr, cc, (0..rr * cc).map(|i| l.at(if sl { 0 } else { i }).axpy(s, &r.at(if sr { 0 } else { i }))).collect()))
    }

    fn mul(&mut self, l: &V, r: &V) -> Result<V, String> {
        let (rr, cc) = broadcast(l.shape(), r.shape())?;
        let (sl, sr) = (l.len() == 1, r.len() == 1);
        let mut d = Vec::with_capacity(rr * cc);
        for i in 0..rr * cc {
            let (a, b) = (l.at(if sl { 0 } else { i }), r.at(if sr { 0 } else { i }));
            d.push(self.lin_mul(a, b));
        }
        Ok(V::build(rr, cc, d))
    }

    pub fn lin_mul(&mut self, a: Lin, b: Lin) -> Lin {
        if a.is_const() { return b.scale(a.c); }
        if b.is_const() { return a.scale(b.c); }
        if let Some(e) = self.signed_square(&a, &b).or_else(|| self.signed_square(&b, &a)) { return e; }
        self.atom(Kind::Prod, a, Some(b))
    }

    /// `x * abs(x)` dikenali sebagai satu fungsi mulus, tanpa biner dan tanpa perkalian dua variabel.
    fn signed_square(&mut self, x: &Lin, b: &Lin) -> Option<Lin> {
        let ([(t, k)], 0.0) = (&b.t[..], b.c) else { return None };
        if self.low_mode { return None; }
        // Atom baru ada di dekat ujung daftar; variabelnya terurut naik
        let i = self.atoms.binary_search_by_key(t, |a| a.t).ok()?;
        let a = &self.atoms[i];
        if a.kind != Kind::Abs || a.lower { return None; }
        let same = |s: f64| a.a.c == s * x.c && a.a.t.len() == x.t.len() && a.a.t.iter().zip(&x.t).all(|(p, q)| p.0 == q.0 && p.1 == s * q.1);
        if !(same(1.0) || same(-1.0)) { return None; }
        let (t, k) = (*t, *k);
        // Variabel |x| yang baru saja dibuat untuk perkalian ini tidak diperlukan lagi
        if i + 1 == self.atoms.len() && t + 1 == self.p.n() { self.atoms.pop(); self.p.lo.pop(); self.p.hi.pop(); self.p.int.pop(); self.is_low.pop(); }
        Some(self.curve(Fun::SSq, x.clone()).scale(k))
    }

    fn matmul(&mut self, l: &V, r: &V) -> Result<V, String> {
        let ((m, k), (k2, n)) = (l.shape(), r.shape());
        if k != k2 { return Err(format!("ukuran '@' tidak cocok: {}x{} @ {}x{}", m, k, k2, n)); }
        if let (V::K(a), V::K(b)) = (l, r) { return Ok(V::K(a.matmul(b))); }
        let mut d = Vec::with_capacity(m * n);
        for i in 0..m {
            for j in 0..n {
                let mut t = Vec::new();
                let mut c = 0.0;
                for q in 0..k {
                    let e = match (l, r) {
                        (V::K(a), V::A { d, .. }) => {
                            let s = a.data[i * k + q];
                            let e = &d[q * n + j];
                            c += s * e.c;
                            if s != 0.0 { t.extend(e.t.iter().map(|&(v, x)| (v, s * x))); }
                            continue;
                        }
                        _ => { let (a, b) = (l.at(i * k + q), r.at(q * n + j)); self.lin_mul(a, b) }
                    };
                    c += e.c;
                    t.extend(e.t);
                }
                d.push(Lin::from_terms(t, c));
            }
        }
        Ok(V::build(m, n, d))
    }

    /// Terjemahkan atom ke bentuk standar. `low` berisi objektif level bawah bila ada.
    /// `rows` = kendala level atas (atau satu-satunya level); `obj` diminimalkan.
    pub fn finalize(&mut self, mut rows: Vec<Row>, obj: Lin, low: Option<(Vec<Row>, Lin)>) -> Result<Option<Lower>, String> {
        rows.append(&mut self.side);
        let n = self.p.n();
        let mut exact = vec![false; n]; // butuh kesamaan t == f(e)
        let mut in_rows = vec![false; n]; // muncul di luar fungsi tujuan
        let atom_of: HashMap<usize, usize> = self.atoms.iter().enumerate().map(|(k, a)| (a.t, k)).collect();
        let is_up = |v: usize| atom_of.get(&v).map(|&k| !self.atoms[k].lower).unwrap_or(false);
        let is_lo = |v: usize| atom_of.get(&v).map(|&k| self.atoms[k].lower).unwrap_or(false);
        let mut scan = |rows: &[Row], obj: &Lin, mine: &dyn Fn(usize) -> bool| {
            for r in rows {
                for &(i, a) in &r.e.t { if mine(i) { in_rows[i] = true; if r.eq || a < 0.0 { exact[i] = true; } } }
            }
            for &(i, a) in &obj.t { if mine(i) && a < 0.0 { exact[i] = true; } }
        };
        scan(&rows, &obj, &is_up);
        if let Some((r, o)) = &low { scan(r, o, &is_lo); }
        for a in self.atoms.iter().rev() {
            let ex = exact[a.t];
            for (e, second) in [(&a.a, false), (&a.b, true)] {
                for &(i, c) in &e.t {
                    if atom_of.contains_key(&i) {
                        in_rows[i] = true;
                        if ex || second || a.kind != Kind::Relu || c < 0.0 { exact[i] = true; }
                    }
                }
            }
            for &(i, c) in a.more.iter().flat_map(|e| &e.t) { if atom_of.contains_key(&i) { in_rows[i] = true; if ex || c < 0.0 { exact[i] = true; } } }
        }

        // Level atas tidak boleh membaca variabel bantu milik level bawah.
        let reads_low = |e: &Lin| e.t.iter().any(|&(i, _)| is_lo(i));
        if low.is_some()
            && (rows.iter().any(|r| reads_low(&r.e)) || reads_low(&obj)
                || self.atoms.iter().any(|a| !a.lower && (reads_low(&a.a) || reads_low(&a.b) || a.more.iter().any(reads_low))))
        {
            return Err("level atas memakai variabel antara nonlinear dari level bawah; tulis ulang ekspresinya langsung di level atas".into());
        }

        let mut quad_of: HashMap<usize, Lin> = HashMap::new();
        let mut cross_of: HashMap<usize, (Lin, Lin)> = HashMap::new();
        let mut lrows: Vec<Row> = Vec::new();
        let mut urows = rows;
        for a in std::mem::take(&mut self.atoms) {
            let (t, ex) = (a.t, exact[a.t]);
            let tv = Lin::var(t);
            if a.lower && a.kind == Kind::Prod && !in_rows[t] {
                let plain = |e: &Lin, lowv: bool| e.t.iter().all(|&(i, _)| self.is_low[i] == lowv && !atom_of.contains_key(&i));
                let ab = if plain(&a.a, false) && plain(&a.b, true) { Some((a.a.clone(), a.b.clone())) }
                    else if plain(&a.b, false) && plain(&a.a, true) { Some((a.b.clone(), a.a.clone())) } else { None };
                if let Some(ab) = ab {
                    self.p.lo[t] = 0.0;
                    self.p.hi[t] = 0.0;
                    self.is_low[t] = false;
                    cross_of.insert(t, ab);
                    continue;
                }
            }
            if a.lower {
                if a.kind == Kind::Prod || ex || (a.kind == Kind::Sq && in_rows[t]) {
                    return Err(format!("{}level bawah memuat bentuk yang tidak cembung/linear terhadap variabelnya", NOT_KKT));
                }
                self.p.lo[t] = -INF;
                self.p.hi[t] = INF;
            }
            let dst = if a.lower { &mut lrows } else { &mut urows };
            match a.kind {
                Kind::Fun(f) => {
                    let x = self.operand(&a.a, dst);
                    let (l, h) = f.domain();
                    self.p.lo[x] = self.p.lo[x].max(l);
                    self.p.hi[x] = self.p.hi[x].min(h);
                    self.p.nls.push(Nl { t, f, x });
                    self.p.defs.push(Def::Fun(t, f, x));
                }
                Kind::Max if !ex => for e in &a.more { dst.push(Row { e: e.axpy(-1.0, &tv), eq: false }); },
                Kind::Max => {
                    // Tepat: t = max(m, e) = m + r, dengan r >= 0, r >= e - m, dan salah satunya nol
                    let mut m = a.more[0].clone();
                    let k = a.more.len();
                    for (j, e) in a.more.iter().enumerate().skip(1) {
                        let (l, h) = e.axpy(-1.0, &m).range(&self.p.lo, &self.p.hi);
                        let r = if j == k - 1 { tv.axpy(-1.0, &m) } else {
                            self.is_low.push(false);
                            let v = self.p.add_var(0.0, h.max(0.0), false);
                            Lin::var(v)
                        };
                        let q = r.axpy(1.0, &m).axpy(-1.0, e);
                        if l >= 0.0 { dst.push(Row { e: q, eq: true }); }
                        else if h <= 0.0 { dst.push(Row { e: r.clone(), eq: true }); }
                        else { self.p.pairs.push(Pair { p: r.clone(), q }); }
                        m = m.axpy(1.0, &r);
                    }
                }
                Kind::Relu | Kind::Abs => {
                    let abs = a.kind == Kind::Abs;
                    let q = tv.axpy(-1.0, &a.a); // t - e >= 0
                    let p = if abs { tv.axpy(1.0, &a.a) } else { tv.clone() }; // t + e >= 0 atau t >= 0
                    if ex {
                        let (l, h) = a.a.range(&self.p.lo, &self.p.hi);
                        if l >= 0.0 { dst.push(Row { e: q, eq: true }); continue; }
                        if h <= 0.0 { dst.push(Row { e: p, eq: true }); continue; }
                        if l.is_finite() && h.is_finite() {
                            // Selubung atas: garis dari (l, f(l)) ke (h, h)
                            let fl = if abs { -l } else { 0.0 };
                            let m = (h - fl) / (h - l);
                            let mut e = tv.axpy(-m, &a.a);
                            e.c -= fl - m * l;
                            dst.push(Row { e, eq: false });
                        }
                        self.p.pairs.push(Pair { p, q });
                    } else {
                        dst.push(Row { e: q.scale(-1.0), eq: false });
                        dst.push(Row { e: p.scale(-1.0), eq: false });
                    }
                }
                Kind::Sq if !ex && !in_rows[t] => {
                    // Langsung menjadi suku kuadrat fungsi tujuan
                    self.p.lo[t] = 0.0;
                    self.p.hi[t] = 0.0;
                    self.is_low[t] = false;
                    quad_of.insert(t, a.a);
                }
                Kind::Sq => {
                    self.p.socs.push(Sq { t: tv, e: a.a.clone() });
                    if ex {
                        let v = self.operand(&a.a, dst);
                        self.p.defs.push(Def::Mul(t, a.a.clone(), a.a.clone()));
                        self.p.bilins.push(Bilin { x: v, y: v, w: t, branch: true });
                    }
                }
                Kind::Prod if self.binary(&a.a) || self.binary(&a.b) => {
                    // Biner dikali ekspresi: bentuk linear yang tepat, tanpa relaksasi
                    let (b, y) = if self.binary(&a.a) { (&a.a, &a.b) } else { (&a.b, &a.a) };
                    let (l, h) = y.range(&self.p.lo, &self.p.hi);
                    self.p.defs.push(Def::Mul(t, b.clone(), y.clone()));
                    if l.is_finite() && h.is_finite() {
                        let d = tv.axpy(-1.0, y);
                        dst.push(Row { e: tv.axpy(-h, b), eq: false });
                        dst.push(Row { e: b.scale(l).axpy(-1.0, &tv), eq: false });
                        let mut e = d.axpy(-l, b); e.c += l;
                        dst.push(Row { e, eq: false });
                        let mut e = d.scale(-1.0).axpy(h, b); e.c -= h;
                        dst.push(Row { e, eq: false });
                    } else {
                        let x = self.operand(b, dst);
                        let y = self.operand(y, dst);
                        self.p.bilins.push(Bilin { x, y, w: t, branch: true });
                    }
                }
                Kind::Prod => {
                    let x = self.operand(&a.a, dst);
                    let y = self.operand(&a.b, dst);
                    self.p.defs.push(Def::Mul(t, a.a.clone(), a.b.clone()));
                    self.p.bilins.push(Bilin { x, y, w: t, branch: true });
                }
            }
        }
        let split = |o: Lin| {
            let (mut quad, mut cross) = (Vec::new(), Vec::new());
            let mut lin = Lin::konst(o.c);
            for (i, a) in o.t {
                if let Some(e) = quad_of.get(&i) { quad.push((a, e.clone())); }
                else if let Some((x, y)) = cross_of.get(&i) { cross.push((a, x.clone(), y.clone())); }
                else { lin.t.push((i, a)); }
            }
            (lin, quad, cross)
        };
        let (o, q, _) = split(obj);
        self.p.obj = o;
        self.p.quad = q;
        self.p.rows.extend(urows);
        Ok(low.map(|(r, o)| {
            let (obj, quad, cross) = split(o);
            lrows.extend(r);
            Lower { vars: (0..self.p.n()).filter(|&i| self.is_low[i]).collect(), rows: lrows, obj, quad, cross }
        }))
    }

    /// Nilai dan gradien ekspresi terhadap variabel non-atom pada titik `z` (panjang boleh < n).
    pub fn value_grad(&self, f: &Lin, z: &[f64]) -> (f64, Vec<f64>) {
        let mut v = z.to_vec();
        v.resize(self.p.n(), 0.0);
        for a in &self.atoms {
            let (x, y) = (a.a.eval(&v), a.b.eval(&v));
            v[a.t] = match a.kind { Kind::Relu => x.max(0.0), Kind::Abs => x.abs(), Kind::Sq => x * x, Kind::Prod => x * y, Kind::Max => a.more.iter().map(|e| e.eval(&v)).fold(-INF, f64::max), Kind::Fun(f) => f.eval(x) };
        }
        let mut g = vec![0.0; v.len()];
        for &(i, a) in &f.t { g[i] += a; }
        for a in self.atoms.iter().rev() {
            let s = g[a.t];
            if s == 0.0 { continue; }
            if a.kind == Kind::Max { let e = a.more.iter().max_by(|p, q| p.eval(&v).total_cmp(&q.eval(&v))).unwrap(); for &(i, c) in &e.t { g[i] += s * c; } continue; }
            let x = a.a.eval(&v);
            let d = match a.kind {
                Kind::Max => 0.0,
                Kind::Fun(f) => f.d(x),
                Kind::Relu => if x > 0.0 { 1.0 } else { 0.0 },
                Kind::Abs => if x == 0.0 { 0.0 } else { x.signum() },
                Kind::Sq => 2.0 * x,
                Kind::Prod => {
                    for &(i, c) in &a.b.t { g[i] += s * x * c; }
                    a.b.eval(&v)
                }
            };
            for &(i, c) in &a.a.t { g[i] += s * d * c; }
        }
        (f.eval(&v), g)
    }

    /// Variabel tunggal yang sama dengan ekspresi (dibuat bila perlu).
    fn operand(&mut self, e: &Lin, rows: &mut Vec<Row>) -> usize {
        if let ([(i, a)], c) = (&e.t[..], e.c) { if *a == 1.0 && c == 0.0 { return *i; } }
        let (l, h) = e.range(&self.p.lo, &self.p.hi);
        self.is_low.push(false);
        let v = self.p.add_var(l, h, false);
        self.p.defs.push(Def::Lin(v, e.clone()));
        rows.push(Row { e: Lin::var(v).axpy(-1.0, e), eq: true });
        v
    }
}

fn tag(l: &str, m: String) -> String { match m.strip_prefix(NOT_KKT) { Some(m) => format!("{}{}: {}", NOT_KKT, l, m), None => format!("{}: {}", l, m) } }

fn map(t: &Tensor, f: impl Fn(f64) -> f64) -> Tensor { Tensor::from_vec(t.rows, t.cols, t.data.iter().map(|&v| f(v)).collect()) }

fn scale(v: &V, s: f64) -> V {
    match v {
        V::K(t) => V::K(map(t, |x| x * s)),
        V::A { r, c, d } => V::A { r: *r, c: *c, d: d.iter().map(|e| e.scale(s)).collect() },
        V::W(w) => V::W(w.clone()),
    }
}

fn total(v: &V, w: f64) -> V {
    let mut t = Vec::new();
    let mut c = 0.0;
    for e in v.lins() { c += w * e.c; t.extend(e.t.into_iter().map(|(i, a)| (i, w * a))); }
    V::build(1, 1, vec![Lin::from_terms(t, c)])
}

fn broadcast(a: (usize, usize), b: (usize, usize)) -> Result<(usize, usize), String> {
    if a == b || b == (1, 1) { Ok(a) } else if a == (1, 1) { Ok(b) } else {
        Err(format!("ukuran tidak cocok: {}x{} dengan {}x{}", a.0, a.1, b.0, b.1))
    }
}

/// (baris, kolom, batas bawah, batas atas) dari satu deklarasi `var`.
pub fn decl_info(k: &mut Ctx, v: &VarDecl) -> Result<(usize, usize, Vec<f64>, Vec<f64>), String> {
    let err = |m: String| format!("baris {}, var {}: {}", v.line, v.name, m);
    if let (Some(d), Some(o)) = (k.world.doms.get(&v.name).cloned(), &v.over) {
        // Batas boleh memakai indeks variabel, mis. var P[g in G] in lo[g]..hi[g]
        let slots = k.enter(o, &d);
        let one = |k: &mut Ctx, a: &Option<Ast>, z: f64| -> Result<f64, String> { match a { Some(a) => k.num(a)?.ok_or_else(|| "batas harus data; tulis sebagai kendala bila bergantung variabel lain".to_string()), None => Ok(z) } };
        let (mut lo, mut hi) = (Vec::with_capacity(d.n), Vec::with_capacity(d.n));
        // Batas berupa data utuh berukuran sama dengan variabelnya
        let whole = |k: &Ctx, a: &Option<Ast>| match a { Some(Ast::Id(n)) => match k.env.get(n) { Some(V::K(t)) if t.data.len() == d.n && d.n > 1 => Some(t.data.clone()), _ => None }, _ => None };
        let (wl, wh) = (whole(k, &v.lo), whole(k, &v.hi));
        for i in 0..d.n {
            let key = d.key(i);
            for (c, s) in &slots { k.loc[*s] = key[*c]; }
            let at = |m: String| format!("baris {}, var {}[{}]: {}", v.line, v.name, tuple(&key), m);
            let l = match &wl { Some(w) => w[i], None => one(k, &v.lo, -INF).map_err(at)? };
            let h = match &wh { Some(w) => w[i], None => one(k, &v.hi, INF).map_err(at)? };
            if l.is_nan() || h.is_nan() || l > h { return Err(at(format!("batas bawah {} melebihi batas atas {}", l, h))); }
            lo.push(l);
            hi.push(h);
        }
        return Ok((d.n, 1, lo, hi));
    }
    let mut dims = vec![];
    for a in &v.shape {
        match k.eval(a).map_err(err)? {
            V::K(t) if t.data.len() == 1 && t.data[0] >= 1.0 && t.data[0].fract() == 0.0 => dims.push(t.data[0] as usize),
            _ => return Err(err("ukuran harus bilangan bulat positif".into())),
        }
    }
    let (r, c) = (dims.first().copied().unwrap_or(1), dims.get(1).copied().unwrap_or(1));
    let mut b = |a: &Option<Ast>, d: f64| -> Result<Vec<f64>, String> {
        let Some(a) = a else { return Ok(vec![d; r * c]) };
        let e = k.eval(a).map_err(|m| err(format!("{} (batas harus konstan; tulis sebagai kendala bila bergantung variabel lain)", m)))?;
        match e {
            V::K(t) if t.data.len() == 1 => Ok(vec![t.data[0]; r * c]),
            V::K(t) if (t.rows, t.cols) == (r, c) => Ok(t.data.into()),
            _ => Err(err("ukuran batas tidak cocok".into())),
        }
    };
    let (lo, hi) = (b(&v.lo, -INF)?, b(&v.hi, INF)?);
    if lo.iter().zip(&hi).any(|(l, h)| l.is_nan() || h.is_nan() || l > h) { return Err(err("batas bawah melebihi batas atas".into())); }
    Ok((r, c, lo, hi))
}
