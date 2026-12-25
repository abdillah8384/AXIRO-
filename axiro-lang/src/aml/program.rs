//! Bentuk standar program matematika dan jembatannya ke mesin `axiro-solver`.
//!
//! ```text
//! min   c'z + c0 + Σ w_k (a_k'z + b_k)^2          (w_k >= 0)
//! s.t.  baris linear (<= 0 / == 0), l <= z <= u
//!       t >= e^2                                  (kerucut orde dua)
//!       p >= 0, q >= 0, p*q = 0                   (pasangan komplementaritas, tanpa Big-M)
//!       w = x*y                                   (bilinear, amplop McCormick AXIRO)
//!       z_i bilangan bulat
//! ```

use axiro_solver::complement::{mccormick_cuts, PairStatus};
use axiro_solver::ipm::{self, Cone, ConicQp, Settings};
use axiro_solver::route::Signature;
use axiro_solver::sparse::Csc;
use axiro_solver::{simplex, Problem, Status};

use super::funs::Fun;

pub const INF: f64 = f64::INFINITY;

/// Ekspresi afin jarang: Σ coef * z[idx] + c  (terurut menurut idx, tanpa duplikat).
#[derive(Clone, Debug, Default)]
pub struct Lin {
    pub t: Vec<(usize, f64)>,
    pub c: f64,
}

impl Lin {
    pub fn konst(c: f64) -> Self { Self { t: Vec::new(), c } }
    pub fn var(i: usize) -> Self { Self { t: vec![(i, 1.0)], c: 0.0 } }
    pub fn is_const(&self) -> bool { self.t.is_empty() }

    pub fn from_terms(mut t: Vec<(usize, f64)>, c: f64) -> Self {
        t.sort_unstable_by_key(|v| v.0);
        let mut out: Vec<(usize, f64)> = Vec::with_capacity(t.len());
        for (i, a) in t {
            match out.last_mut() {
                Some(l) if l.0 == i => l.1 += a,
                _ => out.push((i, a)),
            }
        }
        out.retain(|v| v.1 != 0.0);
        Self { t: out, c }
    }

    /// self + s * other
    pub fn axpy(&self, s: f64, o: &Lin) -> Lin {
        let (a, b) = (&self.t, &o.t);
        let mut t = Vec::with_capacity(a.len() + b.len());
        let (mut i, mut j) = (0, 0);
        while i < a.len() || j < b.len() {
            if j >= b.len() || (i < a.len() && a[i].0 < b[j].0) {
                t.push(a[i]);
                i += 1;
            } else if i >= a.len() || b[j].0 < a[i].0 {
                t.push((b[j].0, s * b[j].1));
                j += 1;
            } else {
                let v = a[i].1 + s * b[j].1;
                if v != 0.0 { t.push((a[i].0, v)); }
                i += 1;
                j += 1;
            }
        }
        Lin { t, c: self.c + s * o.c }
    }

    pub fn scale(&self, s: f64) -> Lin {
        if s == 0.0 { return Lin::konst(0.0); }
        Lin { t: self.t.iter().map(|&(i, a)| (i, a * s)).collect(), c: self.c * s }
    }

    pub fn eval(&self, z: &[f64]) -> f64 {
        self.t.iter().map(|&(i, a)| a * z[i]).sum::<f64>() + self.c
    }

    pub fn coef(&self, i: usize) -> f64 {
        self.t.binary_search_by_key(&i, |v| v.0).map(|k| self.t[k].1).unwrap_or(0.0)
    }

    /// Aritmetika interval atas kotak [lo, hi].
    pub fn range(&self, lo: &[f64], hi: &[f64]) -> (f64, f64) {
        let (mut l, mut h) = (self.c, self.c);
        for &(i, a) in &self.t {
            if a > 0.0 { l += a * lo[i]; h += a * hi[i]; } else { l += a * hi[i]; h += a * lo[i]; }
        }
        (l, h)
    }
}

#[derive(Clone, Debug)]
pub struct Row { pub e: Lin, pub eq: bool }

/// t >= e^2
#[derive(Clone, Debug)]
pub struct Sq { pub t: Lin, pub e: Lin }

/// p >= 0, q >= 0, p * q = 0
#[derive(Clone, Debug)]
pub struct Pair { pub p: Lin, pub q: Lin }

/// t = f(x)
#[derive(Clone, Debug)]
pub struct Nl { pub t: usize, pub f: Fun, pub x: usize }

/// Asal variabel antara, terurut menurut ketergantungannya.
#[derive(Clone, Debug)]
pub enum Def { Lin(usize, Lin), Mul(usize, Lin, Lin), Fun(usize, Fun, usize) }

/// Matriks simetris k x k (segitiga atas kolom demi kolom) harus semidefinit positif.
#[derive(Clone, Debug)]
pub struct Psd { pub k: usize, pub e: Vec<Lin> }

/// w = x*y. `branch=false` berarti hanya dipakai sebagai penguat relaksasi.
#[derive(Clone, Debug)]
pub struct Bilin { pub x: usize, pub y: usize, pub w: usize, pub branch: bool }

#[derive(Clone, Debug, Default)]
pub struct Program {
    pub lo: Vec<f64>,
    pub hi: Vec<f64>,
    pub int: Vec<bool>,
    pub obj: Lin,
    pub quad: Vec<(f64, Lin)>,
    pub rows: Vec<Row>,
    pub socs: Vec<Sq>,
    pub pairs: Vec<Pair>,
    pub bilins: Vec<Bilin>,
    pub nls: Vec<Nl>,
    pub defs: Vec<Def>,
    pub psd: Vec<Psd>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum St { Optimal, Feasible, LocalOptimal, Infeasible, Unbounded, Inaccurate, Failed }

impl St {
    pub fn name(self) -> &'static str {
        match self {
            St::Optimal => "optimal",
            St::Feasible => "feasible",
            St::LocalOptimal => "local_optimal",
            St::Infeasible => "infeasible",
            St::Unbounded => "unbounded",
            St::Inaccurate => "inaccurate",
            St::Failed => "failed",
        }
    }
}

/// `dual` mengikuti urutan baris `std_rows` (kesamaan dulu, lalu pertidaksamaan).
pub struct ConicSol { pub st: St, pub obj: f64, pub x: Vec<f64>, pub dual: Vec<f64> }

impl Psd {
    /// Segitiga atas pada titik z (unsur luar diagonal dikali akar 2).
    pub fn values(&self, z: &[f64]) -> Vec<f64> { let mut k = 0; let mut o = Vec::with_capacity(self.e.len()); for j in 0..self.k { for i in 0..=j { o.push(self.e[k].eval(z) * if i == j { 1.0 } else { std::f64::consts::SQRT_2 }); k += 1; } } o }
}

impl Program {
    pub fn n(&self) -> usize { self.lo.len() }

    pub fn add_var(&mut self, lo: f64, hi: f64, int: bool) -> usize {
        self.lo.push(lo);
        self.hi.push(hi);
        self.int.push(int);
        self.lo.len() - 1
    }

    pub fn eval_obj(&self, z: &[f64]) -> f64 {
        self.obj.eval(z) + self.quad.iter().map(|(w, e)| { let v = e.eval(z); w * v * v }).sum::<f64>()
    }

    pub fn is_discrete(&self) -> bool {
        !self.pairs.is_empty() || !self.nls.is_empty() || self.bilins.iter().any(|b| b.branch) || self.int.iter().any(|&b| b)
    }

    /// Pelanggaran maksimum seluruh kendala asli pada titik z (relatif terhadap skala baris).
    pub fn violation(&self, z: &[f64]) -> f64 {
        let mut v = 0.0f64;
        let sc = |e: &Lin| 1.0 + e.c.abs().max(e.t.iter().map(|&(i, a)| (a * z[i]).abs()).fold(0.0, f64::max));
        for i in 0..self.n() {
            let s = 1.0 + z[i].abs();
            v = v.max((self.lo[i] - z[i]) / s).max((z[i] - self.hi[i]) / s);
            if self.int[i] { v = v.max((z[i] - z[i].round()).abs()); }
        }
        for r in &self.rows {
            let e = r.e.eval(z) / sc(&r.e);
            v = v.max(if r.eq { e.abs() } else { e });
        }
        for s in &self.socs {
            let e = s.e.eval(z);
            v = v.max((e * e - s.t.eval(z)) / (1.0 + e * e));
        }
        for p in &self.pairs {
            let (a, b) = (p.p.eval(z), p.q.eval(z));
            v = v.max(-a / sc(&p.p)).max(-b / sc(&p.q)).max(a.min(b) / sc(&p.p).min(sc(&p.q)));
        }
        for b in self.bilins.iter().filter(|b| b.branch) {
            let w = z[b.x] * z[b.y];
            v = v.max((z[b.w] - w).abs() / (1.0 + w.abs()));
        }
        for n in &self.nls {
            let w = n.f.eval(z[n.x]);
            v = v.max(if w.is_finite() { (z[n.t] - w).abs() / (1.0 + w.abs()) } else { INF });
        }
        for c in &self.psd {
            let u = c.values(z);
            let s = 1.0 + u.iter().fold(0.0f64, |a, b| a.max(b.abs()));
            v = v.max(-axiro_solver::psd::min_eig(&u, c.k) / s);
        }
        v
    }

    /// Baris standar (e == 0, e <= 0) pada satu node; `None` bila langsung terbukti tak layak.
    pub fn std_rows(&self, lo: &[f64], hi: &[f64], st: &[PairStatus]) -> Option<(Vec<Lin>, Vec<Lin>)> {
        let n = self.n();
        let mut eq: Vec<Lin> = Vec::new(); // e == 0
        let mut le: Vec<Lin> = Vec::new(); // e <= 0
        for i in 0..n {
            if lo[i] > hi[i] + 1e-9 { return None; }
            if hi[i] - lo[i] <= 1e-11 {
                eq.push(Lin { t: vec![(i, 1.0)], c: -0.5 * (lo[i] + hi[i]) });
                continue;
            }
            if lo[i] > -1e20 { le.push(Lin { t: vec![(i, -1.0)], c: lo[i] }); }
            if hi[i] < 1e20 { le.push(Lin { t: vec![(i, 1.0)], c: -hi[i] }); }
        }
        for r in &self.rows {
            if r.e.is_const() {
                let bad_row = if r.eq { r.e.c.abs() > 1e-8 } else { r.e.c > 1e-8 };
                if bad_row { return None; }
                continue;
            }
            // Skala baris agar koefisien terbesar = 1
            let m = r.e.t.iter().map(|v| v.1.abs()).fold(0.0, f64::max);
            let e = r.e.scale(1.0 / m);
            if r.eq { eq.push(e) } else { le.push(e) }
        }
        for (k, p) in self.pairs.iter().enumerate() {
            let s = st.get(k).copied().unwrap_or(PairStatus::Active);
            for (e, fixed) in [(&p.p, s == PairStatus::PrimalZero), (&p.q, s == PairStatus::DualZero)] {
                if e.is_const() {
                    if (fixed && e.c.abs() > 1e-8) || e.c < -1e-8 { return None; }
                } else if fixed {
                    eq.push(e.clone());
                } else if !(e.t.len() == 1 && e.t[0].1 > 0.0 && e.c + e.t[0].1 * lo[e.t[0].0] >= 0.0) {
                    le.push(e.scale(-1.0));
                }
            }
        }
        for b in &self.bilins {
            let (xl, xh, yl, yh) = (lo[b.x], hi[b.x], lo[b.y], hi[b.y]);
            if !(xl.is_finite() && xh.is_finite() && yl.is_finite() && yh.is_finite()) { continue; }
            for cut in mccormick_cuts(b.x, b.y, b.w, xl, xh, yl, yh) {
                let e = Lin::from_terms(cut.coeffs, -cut.rhs);
                if !e.is_const() { le.push(e); }
            }
        }
        for n in &self.nls {
            for (m, c, low) in n.f.cuts(lo[n.x], hi[n.x]) {
                // t >= m x + c   atau   t <= m x + c
                let e = if low { Lin::from_terms(vec![(n.x, m), (n.t, -1.0)], c) } else { Lin::from_terms(vec![(n.x, -m), (n.t, 1.0)], -c) };
                le.push(e);
            }
        }
        Some((eq, le))
    }

    /// Relaksasi kerucut pada satu node: batas node, status pasangan, dan potongan McCormick.
    pub fn solve_relax(&self, lo: &[f64], hi: &[f64], st: &[PairStatus], tlim: f64) -> ConicSol {
        let n = self.n();
        let bad = |st| ConicSol { st, obj: INF, x: Vec::new(), dual: Vec::new() };
        let Some((eq, le)) = self.std_rows(lo, hi, st) else { return bad(St::Infeasible) };

        // A z + s = b, s dalam kerucut
        let m = eq.len() + le.len() + 3 * self.socs.len() + self.psd.iter().map(|c| c.e.len()).sum::<usize>();
        let mut tr = Vec::new();
        let mut b = Vec::with_capacity(m);
        let mut push = |e: &Lin, sgn: f64, rhs: f64, b: &mut Vec<f64>| {
            let r = b.len();
            for &(i, a) in &e.t { tr.push((r, i, sgn * a)); }
            b.push(rhs);
        };
        for e in &eq { push(e, 1.0, -e.c, &mut b); }
        for e in &le { push(e, 1.0, -e.c, &mut b); }
        for s in &self.socs {
            // || (2e, t-1) || <= t+1
            push(&s.t, -1.0, s.t.c + 1.0, &mut b);
            push(&s.t, -1.0, s.t.c - 1.0, &mut b);
            push(&s.e, -2.0, 2.0 * s.e.c, &mut b);
        }
        for c in &self.psd {
            let mut k = 0;
            for j in 0..c.k { for i in 0..=j { let w = if i == j { 1.0 } else { std::f64::consts::SQRT_2 }; push(&c.e[k], -w, w * c.e[k].c, &mut b); k += 1; } }
        }
        let mut cones = vec![Cone::Zero(eq.len()), Cone::Nonneg(le.len())];
        cones.resize(2 + self.socs.len(), Cone::Soc(3));
        cones.extend(self.psd.iter().map(|c| Cone::Psd(c.k)));

        let (p, q) = self.quad_form();
        let a = Csc::from_triplets(m, n, &tr);
        let set = Settings { tol: 1e-9, max_iter: 200, time_limit: tlim.max(0.05) };
        let s = ipm::solve(&ConicQp { p: &p, q: &q, a: &a, b: &b, cones: &cones }, &set);
        match s.status {
            Status::Optimal => ConicSol { st: St::Optimal, obj: self.eval_obj(&s.x), x: s.x, dual: s.z },
            Status::Infeasible => bad(St::Infeasible),
            Status::Unbounded => bad(St::Unbounded),
            _ => bad(St::Failed),
        }
    }

    /// Relaksasi satu node pohon. Bila linear, dual simplex dipakai (lebih cepat dan bertitik sudut);
    /// titik-dalam menjadi cadangan bila simplex mengalami masalah numerik.
    pub fn solve_node(&self, lo: &[f64], hi: &[f64], st: &[PairStatus], tlim: f64) -> ConicSol {
        if !self.quad.is_empty() || !self.socs.is_empty() || !self.psd.is_empty() || !self.is_discrete() { return self.solve_relax(lo, hi, st, tlim); }
        let bad = |st| ConicSol { st, obj: INF, x: Vec::new(), dual: Vec::new() };
        let n = self.n();
        let Some((eq, le)) = self.std_rows(lo, hi, st) else { return bad(St::Infeasible) };
        let (mut l, mut h) = (lo.to_vec(), hi.to_vec());
        for j in 0..n { if h[j] < l[j] { h[j] = l[j]; } }
        let (mut tr, mut b, mut iseq) = (Vec::new(), Vec::new(), Vec::new());
        for (e, k) in eq.iter().map(|e| (e, true)).chain(le.iter().map(|e| (e, false))) {
            // Batas variabel ditangani langsung oleh simplex
            if let [(i, a)] = e.t[..] {
                let v = -e.c / a;
                if k || a > 0.0 { h[i] = h[i].min(v); }
                if k || a < 0.0 { l[i] = l[i].max(v); }
                if l[i] > h[i] { if l[i] - h[i] > 1e-8 * (1.0 + v.abs()) { return bad(St::Infeasible); } l[i] = h[i]; }
                continue;
            }
            for &(i, a) in &e.t { tr.push((b.len(), i, a)); }
            b.push(-e.c);
            iseq.push(k);
        }
        let mut c = vec![0.0; n];
        for &(i, a) in &self.obj.t { c[i] = a; }
        let lp = simplex::Lp::new(c, Csc::from_triplets(b.len(), n, &tr), b, &iseq, &l, &h);
        let mut s = simplex::solve(&lp, None, &simplex::LpOpts { time_limit: tlim.max(0.05), ..Default::default() });
        match s.status {
            Status::Optimal => { s.x.truncate(n); ConicSol { st: St::Optimal, obj: self.eval_obj(&s.x), x: s.x, dual: Vec::new() } }
            Status::Infeasible => bad(St::Infeasible),
            Status::Unbounded => bad(St::Unbounded),
            _ => self.solve_relax(lo, hi, st, tlim),
        }
    }

    /// Program linear (boleh bulat) murni untuk `axiro-solver`; `None` bila ada unsur nonlinear.
    pub fn linear(&self) -> Option<Problem> {
        if !self.quad.is_empty() || !self.socs.is_empty() || !self.pairs.is_empty() || !self.bilins.is_empty() || !self.nls.is_empty() || !self.psd.is_empty() { return None; }
        let n = self.n();
        let (mut tr, mut b, mut eq) = (Vec::new(), Vec::new(), Vec::new());
        for r in &self.rows { for &(i, a) in &r.e.t { tr.push((b.len(), i, a)); } b.push(-r.e.c); eq.push(r.eq); }
        let mut c = vec![0.0; n];
        for &(i, a) in &self.obj.t { c[i] = a; }
        Some(Problem { c, a: Csc::from_triplets(b.len(), n, &tr), b, eq, lo: self.lo.clone(), hi: self.hi.clone(), int: self.int.clone() })
    }

    /// Program linear bilangan bulat yang setara bila satu-satunya unsur tak linear adalah pasangan
    /// "salah satunya nol" yang rentangnya terbatas: tiap pasangan memakai satu biner, dengan batas
    /// dari rentang variabelnya sendiri (bukan angka M tebakan).
    pub fn milp(&self) -> Option<Problem> {
        if self.pairs.is_empty() { return self.linear(); }
        let mut q = Program { lo: self.lo.clone(), hi: self.hi.clone(), int: self.int.clone(), obj: self.obj.clone(), quad: self.quad.clone(), rows: self.rows.clone(), socs: self.socs.clone(), pairs: vec![], bilins: self.bilins.clone(), nls: self.nls.clone(), psd: self.psd.clone(), defs: vec![] };
        if !q.quad.is_empty() || !q.socs.is_empty() || !q.bilins.is_empty() || !q.nls.is_empty() || !q.psd.is_empty() { return None; }
        for p in &self.pairs {
            let (a, b) = (p.p.range(&q.lo, &q.hi).1.max(0.0), p.q.range(&q.lo, &q.hi).1.max(0.0));
            if a > 1e5 || b > 1e5 { return None; }
            let z = q.add_var(0.0, 1.0, true);
            for e in [&p.p, &p.q] { q.rows.push(Row { e: e.scale(-1.0), eq: false }); }
            q.rows.push(Row { e: p.p.axpy(-a, &Lin::var(z)), eq: false });
            let mut e = p.q.axpy(b, &Lin::var(z));
            e.c -= b;
            q.rows.push(Row { e, eq: false });
        }
        q.linear()
    }

    /// Bentuk umum untuk solver luar (`axiro-bridge`).
    ///
    /// Pasangan komplementaritas (relu/abs) ditulis dengan variabel biner bila rentangnya hingga, sehingga
    /// solver MILP biasa pun dapat mengerjakannya; selain itu ditulis sebagai hasil kali tak cembung.
    pub fn external(&self) -> axiro_bridge::model::Model {
        use axiro_bridge::model::{Model, Row as R};
        use std::collections::BTreeMap;
        let cap = |v: f64| v.clamp(-1e30, 1e30);
        let mut m = Model { lo: self.lo.iter().map(|v| cap(*v)).collect(), hi: self.hi.iter().map(|v| cap(*v)).collect(), int: self.int.clone(), convex: true, c0: self.obj.c, ..Default::default() };
        let (mut lin, mut quad): (BTreeMap<usize, f64>, BTreeMap<(usize, usize), f64>) = (self.obj.t.iter().copied().collect(), BTreeMap::new());
        let square = |w: f64, e: &Lin, lin: &mut BTreeMap<usize, f64>, quad: &mut BTreeMap<(usize, usize), f64>| {
            for (k, &(i, a)) in e.t.iter().enumerate() { *lin.entry(i).or_default() += 2.0 * w * a * e.c; *quad.entry((i, i)).or_default() += w * a * a; for &(j, b) in &e.t[k + 1..] { *quad.entry((i.min(j), i.max(j))).or_default() += 2.0 * w * a * b; } }
            w * e.c * e.c
        };
        for (w, e) in &self.quad { m.c0 += square(*w, e, &mut lin, &mut quad); }
        let flat = |q: BTreeMap<(usize, usize), f64>| q.into_iter().filter(|v| v.1 != 0.0).map(|((i, j), a)| (i, j, a)).collect::<Vec<_>>();
        m.obj = R { lin: lin.into_iter().filter(|v| v.1 != 0.0).collect(), quad: flat(quad), ..Default::default() };
        for r in &self.rows { m.rows.push(R { lin: r.e.t.clone(), lo: if r.eq { -r.e.c } else { -1e30 }, hi: -r.e.c, ..Default::default() }); }
        for s in &self.socs {
            let (mut l, mut q) = (BTreeMap::new(), BTreeMap::new());
            let c = square(1.0, &s.e, &mut l, &mut q);
            for &(i, a) in &s.t.t { *l.entry(i).or_default() -= a; }
            m.rows.push(R { lin: l.into_iter().collect(), quad: flat(q), lo: -1e30, hi: s.t.c - c, ..Default::default() });
        }
        for p in &self.pairs {
            for e in [&p.p, &p.q] { if !e.is_const() { m.rows.push(R { lin: e.t.clone(), lo: -e.c, hi: 1e30, ..Default::default() }); } }
            let (mp, mq) = (p.p.range(&self.lo, &self.hi).1, p.q.range(&self.lo, &self.hi).1);
            if mp.is_finite() && mq.is_finite() {
                let b = m.lo.len();
                m.lo.push(0.0); m.hi.push(1.0); m.int.push(true);
                let mut l = p.p.t.clone(); l.push((b, -mp.max(0.0)));
                m.rows.push(R { lin: l, lo: -1e30, hi: -p.p.c, ..Default::default() });
                let mut l = p.q.t.clone(); l.push((b, mq.max(0.0)));
                m.rows.push(R { lin: l, lo: -1e30, hi: mq.max(0.0) - p.q.c, ..Default::default() });
            } else {
                m.convex = false;
                let (mut l, mut q): (BTreeMap<usize, f64>, BTreeMap<(usize, usize), f64>) = (BTreeMap::new(), BTreeMap::new());
                for &(i, a) in &p.p.t { *l.entry(i).or_default() += a * p.q.c; for &(j, b) in &p.q.t { *q.entry((i.min(j), i.max(j))).or_default() += a * b; } }
                for &(j, b) in &p.q.t { *l.entry(j).or_default() += b * p.p.c; }
                m.rows.push(R { lin: l.into_iter().collect(), quad: flat(q), lo: -1e30, hi: -p.p.c * p.q.c, ..Default::default() });
            }
        }
        for b in self.bilins.iter().filter(|b| b.branch) { m.convex = false; m.rows.push(R { lin: vec![(b.w, -1.0)], quad: vec![(b.x.min(b.y), b.x.max(b.y), 1.0)], ..Default::default() }); }
        for n in &self.nls {
            use axiro_bridge::model::Ex;
            m.convex = false;
            let x = Box::new(Ex::Var(n.x));
            let e = match n.f { Fun::SSq => Ex::Mul(x.clone(), Box::new(Ex::Fun("abs", x))), Fun::Pow(p) => Ex::Pow(x, Box::new(Ex::Num(p))), f => Ex::Fun(f.name(), x) };
            m.rows.push(R { lin: vec![(n.t, -1.0)], nl: Some(e), ..Default::default() });
        }
        m
    }

    pub fn signature(&self) -> Signature {
        let mut s = Signature { levels: 1, n: self.n(), m: self.rows.len(), quad: self.quad.len(), cones: self.socs.len(), nonlinear: self.nls.len(), psd: self.psd.len(), pairs: self.pairs.len(), bilinear: self.bilins.iter().filter(|b| b.branch).count(), cmin: INF, ..Default::default() };
        for i in 0..self.n() { if self.int[i] { s.n_int += 1; if self.lo[i] >= 0.0 && self.hi[i] <= 1.0 { s.n_bin += 1; } } }
        for r in &self.rows { s.nnz += r.e.t.len(); for t in &r.e.t { s.cmax = s.cmax.max(t.1.abs()); s.cmin = s.cmin.min(t.1.abs()); } }
        s
    }

    /// 1/2 z'Pz + q'z dari suku kuadrat (P segitiga atas, CSC).
    fn quad_form(&self) -> (Csc, Vec<f64>) {
        let n = self.n();
        let mut q = vec![0.0; n];
        for &(i, a) in &self.obj.t { q[i] += a; }
        if self.quad.is_empty() { return (Csc::zeros(n, n), q); }
        let mut pos = vec![usize::MAX; n];
        let mut act: Vec<usize> = Vec::new();
        for (_, e) in &self.quad {
            for &(i, _) in &e.t { if pos[i] == usize::MAX { pos[i] = 0; act.push(i); } }
        }
        act.sort_unstable();
        for (k, &i) in act.iter().enumerate() { pos[i] = k; }
        let k = act.len();
        let mut d = vec![0.0; k * k];
        for (w, e) in &self.quad {
            for (u, &(i, a)) in e.t.iter().enumerate() {
                q[i] += 2.0 * w * a * e.c;
                let row = pos[i] * k;
                let s = 2.0 * w * a;
                for &(j, bb) in &e.t[u..] { d[row + pos[j]] += s * bb; }
            }
        }
        let mut tr = Vec::new();
        for r in 0..k {
            for c in r..k {
                if d[r * k + c] != 0.0 { tr.push((act[r], act[c], d[r * k + c])); }
            }
        }
        (Csc::from_triplets(n, n, &tr), q)
    }
}
