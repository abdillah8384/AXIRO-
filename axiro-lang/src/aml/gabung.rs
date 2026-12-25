//! Kerja sama solver terpasang untuk model nonlinear (dengan atau tanpa bilangan bulat).
//!
//! 1. Solver MILP (HiGHS, Gurobi, ...) menyelesaikan relaksasi: tiap fungsi nonlinear diganti selubung
//!    linear yang sah, sehingga batas bawahnya berlaku untuk masalah asli.
//! 2. Solver NLP (Ipopt, Knitro, ...) menyelesaikan persamaan aslinya dengan pilihan bulat dikunci.
//! 3. Bila selisih keduanya masih besar, selang fungsi yang paling meleset dibelah dan diulang.
//!
//! AXIRO hanya menyusun masalahnya; kedua solver berjalan sebagai proses terpisah.
//!
//! Rujukan: Duran & Grossmann, Math. Program. 36 (1986); McCormick, Math. Program. 10 (1976);
//! Nagarajan dkk., "An adaptive, multivariate partitioning algorithm for global optimization of
//! nonconvex programs", J. Glob. Optim. 74 (2019).

use std::time::Instant;

use axiro_bridge::model::{Model, Row as R};
use axiro_bridge::{catalog::Entry, Status};
use axiro_solver::complement::mccormick_cuts;

use super::bnb::{Opts, Sol};
use super::funs::Fun;
use super::nlp;
use super::program::{Lin, Program, St, INF};

/// Peringkat terendah solver LP/MILP yang dipilih otomatis (CBC ke atas); yang lebih lambat hanya bila diminta.
pub const STRONG: u32 = 77;
const FREE: f64 = 1e30;

enum Kind { /** t = f(x) */ Fun(Fun), /** t = x * y */ Mul(usize), /** t >= e^2 */ Sq(Lin) }
struct Term { t: usize, x: usize, k: Kind, /** titik belah di dalam selang x, atau titik singgung untuk `Sq` */ at: Vec<f64> }

impl Term {
    /// Seberapa jauh titik z dari persamaan aslinya, relatif terhadap besarnya.
    fn miss(&self, z: &[f64]) -> f64 {
        let (v, one) = match &self.k { Kind::Fun(f) => (f.eval(z[self.x]), false), Kind::Mul(y) => (z[self.x] * z[*y], false), Kind::Sq(e) => (e.eval(z).powi(2), true) };
        if !v.is_finite() { return INF; }
        (if one { (v - z[self.t]).max(0.0) } else { (v - z[self.t]).abs() }) / (1.0 + v.abs())
    }
}

/// Pasangan solver yang tersedia: (MILP, NLP).
pub fn pair(p: &Program) -> Option<(&'static Entry, &'static Entry)> {
    if !p.psd.is_empty() { return None; }
    let r = |v: f64| R { lin: vec![(0, 1.0)], lo: -FREE, hi: v, ..Default::default() };
    let milp = Model { lo: vec![0.0], hi: vec![1.0], int: vec![true], rows: vec![r(1.0)], convex: true, ..Default::default() };
    let mut q = r(1.0);
    q.nl = Some(axiro_bridge::model::Ex::Fun("exp", Box::new(axiro_bridge::model::Ex::Var(0))));
    let nlp = Model { int: vec![false], rows: vec![q], convex: false, ..milp.clone() };
    Some((axiro_bridge::ranked(&milp).into_iter().find(|e| e.score >= STRONG)?, axiro_bridge::ranked(&nlp).into_iter().find(|e| !e.can.contains('G'))?))
}

struct Master { m: Model, n: usize }
impl Master {
    fn var(&mut self, lo: f64, hi: f64, int: bool) -> usize { self.m.lo.push(lo.max(-FREE)); self.m.hi.push(hi.min(FREE)); self.m.int.push(int); self.m.lo.len() - 1 }
    /// t'x <= b
    fn le(&mut self, t: Vec<(usize, f64)>, b: f64) { let e = Lin::from_terms(t, 0.0); self.m.rows.push(R { lin: e.t, lo: -FREE, hi: b, ..Default::default() }); }
    fn eq(&mut self, t: Vec<(usize, f64)>, b: f64) { let e = Lin::from_terms(t, 0.0); self.m.rows.push(R { lin: e.t, lo: b, hi: b, ..Default::default() }); }

    fn new(p: &Program, lo: &[f64], hi: &[f64], terms: &[Term], quad: &[(f64, usize)]) -> Option<Master> {
        let n = p.n();
        let cap = |v: &f64| v.clamp(-FREE, FREE);
        let mut obj = p.obj.t.clone();
        obj.extend(quad.iter().map(|&(w, t)| (t, w)));
        let mut s = Master { n, m: Model { lo: lo.iter().map(cap).collect(), hi: hi.iter().map(cap).collect(), int: p.int.clone(), obj: R { lin: obj, ..Default::default() }, convex: true, ..Default::default() } };
        for _ in quad { s.var(0.0, FREE, false); }
        for r in &p.rows { if r.eq { s.eq(r.e.t.clone(), -r.e.c) } else { s.le(r.e.t.clone(), -r.e.c) } }
        for q in &p.pairs {
            let (a, b) = (q.p.range(lo, hi).1.max(0.0), q.q.range(lo, hi).1.max(0.0));
            if a > 1e6 || b > 1e6 { return None; }
            let z = s.var(0.0, 1.0, true);
            for e in [&q.p, &q.q] { s.le(e.scale(-1.0).t, e.c); }
            let mut t = q.p.t.clone(); t.push((z, -a)); s.le(t, -q.p.c);
            let mut t = q.q.t.clone(); t.push((z, b)); s.le(t, b - q.q.c);
        }
        for t in terms { s.term(t, lo, hi); }
        Some(s)
    }

    fn term(&mut self, t: &Term, lo: &[f64], hi: &[f64]) {
        if let Kind::Sq(e) = &t.k {
            // t >= 2 a e - a^2
            for a in &t.at { let mut v: Vec<(usize, f64)> = e.t.iter().map(|&(i, c)| (i, 2.0 * a * c)).collect(); v.push((t.t, -1.0)); self.le(v, a * a - 2.0 * a * e.c); }
            return;
        }
        let (l, h) = (lo[t.x], hi[t.x]);
        let mut b = vec![l];
        b.extend(t.at.iter().copied().filter(|v| *v > l && *v < h));
        b.push(h);
        if b.len() == 2 { self.piece(t, l, h, lo, hi, (t.x, if let Kind::Mul(y) = t.k { y } else { 0 }, t.t), None); return; }
        // Selubung cembung tiap potongan, disatukan dengan satu biner per potongan
        let (mut one, mut sx, mut st, mut sy) = (vec![], vec![(t.x, -1.0)], vec![(t.t, -1.0)], vec![]);
        for w in b.windows(2) {
            let z = self.var(0.0, 1.0, true);
            let (x, v) = (self.var(-FREE, FREE, false), self.var(-FREE, FREE, false));
            self.le(vec![(x, 1.0), (z, -w[1])], 0.0);
            self.le(vec![(x, -1.0), (z, w[0])], 0.0);
            let mut y = 0;
            if let Kind::Mul(yy) = t.k {
                y = self.var(-FREE, FREE, false);
                self.le(vec![(y, 1.0), (z, -hi[yy])], 0.0);
                self.le(vec![(y, -1.0), (z, lo[yy])], 0.0);
                if sy.is_empty() { sy.push((yy, -1.0)); }
                sy.push((y, 1.0));
            }
            self.piece(t, w[0], w[1], lo, hi, (x, y, v), Some(z));
            one.push((z, 1.0)); sx.push((x, 1.0)); st.push((v, 1.0));
        }
        self.eq(one, 1.0); self.eq(sx, 0.0); self.eq(st, 0.0);
        if !sy.is_empty() { self.eq(sy, 0.0); }
    }

    /// Selubung pada satu potongan; ruas kanan dikalikan biner `z` bila ada.
    fn piece(&mut self, t: &Term, l: f64, h: f64, lo: &[f64], hi: &[f64], (x, y, v): (usize, usize, usize), z: Option<usize>) {
        let mut put = |mut c: Vec<(usize, f64)>, b: f64| match z { Some(z) => { c.push((z, -b)); self.le(c, 0.0) } None => self.le(c, b) };
        match &t.k {
            Kind::Fun(f) => for (m, c, low) in f.cuts(l, h) { if low { put(vec![(x, m), (v, -1.0)], -c) } else { put(vec![(x, -m), (v, 1.0)], c) } },
            Kind::Mul(yy) => for c in mccormick_cuts(x, y, v, l, h, lo[*yy], hi[*yy]) { put(c.coeffs, c.rhs) },
            Kind::Sq(_) => {}
        }
    }
}

/// Selesaikan bagian kontinu dengan pilihan bulat dari `z` dikunci.
fn polish(p: &Program, id: &str, z: &[f64], lo: &[f64], hi: &[f64], tl: f64) -> Option<(f64, Vec<f64>)> {
    let mut m = p.external();
    let n = p.n();
    let at = |i: usize| { let v = if z[i].is_finite() { z[i] } else { 0.0 }; v.clamp(lo[i], hi[i]) };
    let mut x: Vec<f64> = (0..n).map(at).collect();
    for i in 0..n { m.lo[i] = lo[i].max(-FREE); m.hi[i] = hi[i].min(FREE); if p.int[i] { x[i] = x[i].round(); m.lo[i] = x[i]; m.hi[i] = x[i]; } }
    nlp::forward(p, &mut x);
    for i in 0..n { if !x[i].is_finite() { x[i] = at(i); } }
    // Biner pasangan komplementaritas berada di belakang, urut menurut pasangannya
    let mut b = n;
    for q in &p.pairs { if b < m.lo.len() { let v = if q.p.eval(z) <= q.q.eval(z) { 0.0 } else { 1.0 }; m.lo[b] = v; m.hi[b] = v; x.push(v); b += 1; } }
    if m.lo.len() != x.len() { return None; }
    m.int.iter_mut().for_each(|v| *v = false);
    m.x0 = x.clone();
    let (s, keep) = m.reduce()?;
    if !keep.is_empty() {
        let r = axiro_bridge::solve(id, &s, tl).ok()?;
        if r.x.len() != keep.len() { return None; }
        for (k, &j) in keep.iter().enumerate() { x[j] = r.x[k]; }
    }
    x.truncate(n);
    for i in 0..n { x[i] = x[i].clamp(p.lo[i], p.hi[i]); if p.int[i] { x[i] = x[i].round(); } }
    (p.violation(&x) <= 1e-6).then(|| (p.eval_obj(&x), x))
}

/// `None` bila model ini tidak cocok untuk cara ini (pemanggil memakai mesin lain).
pub fn solve(p: &Program, o: &Opts, ids: (&str, &str)) -> Option<Sol> {
    let t0 = Instant::now();
    let left = || o.time_limit - t0.elapsed().as_secs_f64();
    let n = p.n();
    let (mut lo, mut hi) = (p.lo.clone(), p.hi.clone());
    let none = |st| Sol { st, obj: INF, bound: if st == St::Infeasible { INF } else { -INF }, x: vec![], nodes: 0 };
    if !nlp::tighten(p, &mut lo, &mut hi, 20) { return Some(none(St::Infeasible)); }
    let mut terms: Vec<Term> = vec![];
    for q in &p.nls { terms.push(Term { t: q.t, x: q.x, k: Kind::Fun(q.f), at: vec![] }); }
    for b in &p.bilins { if b.x == b.y { terms.push(Term { t: b.w, x: b.x, k: Kind::Fun(Fun::Pow(2.0)), at: vec![] }); } else { terms.push(Term { t: b.w, x: b.x, k: Kind::Mul(b.y), at: vec![] }); } }
    let spread = |e: &Lin| { let (l, h) = e.range(&lo, &hi); let (l, h) = (l.max(-1e4), h.min(1e4)); (0..=8).map(|k| l + (h - l) * k as f64 / 8.0).collect::<Vec<_>>() };
    for s in &p.socs { if let ([(t, 1.0)], 0.0) = (&s.t.t[..], s.t.c) { terms.push(Term { t: *t, x: 0, k: Kind::Sq(s.e.clone()), at: spread(&s.e) }); } else { return None; } }
    let mut quad = vec![];
    for (w, e) in &p.quad { let t = n + quad.len(); quad.push((*w, t)); terms.push(Term { t, x: 0, k: Kind::Sq(e.clone()), at: spread(e) }); }

    let (mut inc, mut best): (f64, Vec<f64>) = (INF, vec![]);
    let (mut lb, mut rounds, mut gap) = (-INF, 0usize, 0.9 * o.gap);
    let tol = |z: f64| 1e-6f64.max(o.gap * z.abs());
    let take = |r: Option<(f64, Vec<f64>)>, inc: &mut f64, best: &mut Vec<f64>| if let Some((v, x)) = r { if v < *inc { *inc = v; *best = x; } };
    if o.start.iter().any(|v| v.is_finite()) || !p.int.iter().any(|b| *b) {
        let s: Vec<f64> = (0..n).map(|i| o.start.get(i).copied().filter(|v| v.is_finite()).unwrap_or(if lo[i] > -1e20 && hi[i] < 1e20 { 0.5 * (lo[i] + hi[i]) } else { 0f64.clamp(lo[i], hi[i]) })).collect();
        take(polish(p, ids.1, &s, &lo, &hi, 0.3 * o.time_limit), &mut inc, &mut best);
    }
    let (mut last, mut stale) = (INF, 0);
    while left() > 1.0 {
        rounds += 1;
        let m = Master::new(p, &lo, &hi, &terms, &quad)?;
        // Sisakan waktu untuk tahap NLP selama belum ada solusi
        let r = match axiro_bridge::solve_gap(ids.0, &m.m, if best.is_empty() { 0.8 * left() } else { left() }, Some(gap)) { Ok(r) => r, Err(_) if !best.is_empty() => break, Err(_) => return None };
        match r.status {
            Status::Infeasible => { if best.is_empty() { return Some(none(St::Infeasible)); } lb = inc; break; }
            Status::Optimal | Status::Feasible => {}
            _ => { if best.is_empty() { return None; } break; }
        }
        debug_assert!(m.n == n && r.x.len() == m.m.n());
        let val: f64 = m.m.obj.lin.iter().map(|&(i, a)| a * r.x[i]).sum::<f64>();
        // Bila solver tidak menulis batasnya, pakai toleransi yang diminta sebagai jarak aman
        let b = r.bound.unwrap_or(if r.status == Status::Optimal { val - gap * val.abs() - 1e-6 } else { -INF });
        lb = lb.max(b.min(val) + p.obj.c);
        let z = &r.x;
        let miss: Vec<f64> = terms.iter().map(|t| t.miss(z)).collect();
        let worst = miss.iter().copied().fold(0.0, f64::max);
        if p.violation(&z[..n]) <= 1e-6 { take(Some((p.eval_obj(&z[..n]), z[..n].to_vec())), &mut inc, &mut best); }
        if left() > 0.5 { take(polish(p, ids.1, &z[..n], &lo, &hi, left()), &mut inc, &mut best); }
        if inc < INF && inc - lb <= tol(inc) { break; }
        if r.status == Status::Feasible { break; } // waktu MILP habis
        // Selisih berasal dari toleransi MILP, bukan dari selubung
        if worst <= 1e-7 || (inc < INF && inc - (val + p.obj.c) <= 0.5 * tol(inc)) { if gap < 1e-9 { break; } gap *= 0.1; if worst <= 1e-7 { continue; } }
        // Berhenti bila selisihnya tidak lagi mengecil; batas dan selisihnya tetap dilaporkan
        if inc < INF { if inc - lb > 0.9 * last { stale += 1; } else { stale = 0; last = inc - lb; } if stale >= 8 { break; } }
        // --- belah selang yang paling meleset ---
        let mut moved = false;
        for (t, v) in terms.iter_mut().zip(&miss) {
            if *v <= 1e-7 || *v < 0.05 * worst || t.at.len() >= 40 { continue; }
            if let Kind::Sq(e) = &t.k { let v = e.eval(z); t.at.push(v); if !best.is_empty() && !t.at.contains(&e.eval(&best)) { t.at.push(e.eval(&best)); } moved = true; continue; }
            let (l, h) = (lo[t.x], hi[t.x]);
            if !(l.is_finite() && h.is_finite()) || h - l < 1e-7 { continue; }
            t.at.sort_by(f64::total_cmp);
            let x = z[t.x];
            let a = t.at.iter().copied().filter(|q| *q <= x).fold(l, f64::max);
            let b = t.at.iter().copied().filter(|q| *q > x).fold(h, f64::min);
            if b - a < 1e-7 * (1.0 + a.abs()) { continue; }
            let w = b - a;
            match best.get(t.x).copied().filter(|v| *v >= a - 1e-9 && *v <= b + 1e-9) {
                // Potongan sempit di sekitar solusi terbaik, supaya selubungnya rapat tepat di sana
                Some(c) => for q in [c - w / 10.0, c + w / 10.0] { if q > a + 0.02 * w && q < b - 0.02 * w { t.at.push(q); } },
                None => t.at.push(x.clamp(a + 0.15 * w, b - 0.15 * w)),
            }
            moved = true;
        }
        if !moved { break; }
    }
    let lb = lb.min(inc);
    let st = if inc < INF { if inc - lb <= tol(inc) { St::Optimal } else { St::LocalOptimal } } else { St::Failed };
    Some(Sol { st, obj: inc, bound: lb, x: best, nodes: rounds })
}
