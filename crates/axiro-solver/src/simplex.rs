//! Simplex terevisi untuk LP berbatas: dual simplex sebagai mesin utama, primal simplex untuk penyelesaian akhir.
//!
//! ```text
//! min c'x   s.t.  A x + s = b,  l <= (x, s) <= u
//! ```
//!
//! Rujukan: Lemke (1954); Harris, Math. Program. 5 (1973); Forrest & Goldfarb, Math. Program. 57 (1992);
//! Bland, Math. Oper. Res. 2 (1977); Maros, *Computational Techniques of the Simplex Method* (2003).

use crate::lu::Lu;
use crate::sparse::{norm_inf, Csc};
use crate::{Status, INF};
use std::time::Instant;

const PTOL: f64 = 1e-9; // kelayakan primal
const DTOL: f64 = 1e-9; // kelayakan dual
const PIV: f64 = 1e-7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum At { Basic, Lower, Upper, Free }

/// Basis yang dapat dipakai ulang untuk memulai LP tetangganya.
#[derive(Clone, Debug, Default)]
pub struct Basis { pub at: Vec<At> }

#[derive(Clone)]
pub struct Lp {
    pub m: usize,
    /// kolom struktural + m slack
    pub nt: usize,
    pub n: usize,
    pub a: Csc,
    at_r: Csc,
    pub b: Vec<f64>,
    pub c: Vec<f64>,
    pub lo: Vec<f64>,
    pub hi: Vec<f64>,
}

impl Lp {
    /// `eq[i]`: baris A x == b, selain itu A x <= b.
    pub fn new(c: Vec<f64>, a: Csc, b: Vec<f64>, eq: &[bool], lo: &[f64], hi: &[f64]) -> Lp {
        let (m, n) = (a.m, a.n);
        let mut c = c; c.resize(n + m, 0.0);
        let (mut l, mut h) = (lo.to_vec(), hi.to_vec());
        for e in eq { l.push(0.0); h.push(if *e { 0.0 } else { INF }); }
        let at_r = a.transpose();
        Lp { m, n, nt: n + m, a, at_r, b, c, lo: l, hi: h }
    }
    pub fn row(&self, i: usize) -> impl Iterator<Item = (usize, f64)> + '_ { self.at_r.col(i) }
    /// Tambahkan baris baru a'x <= b di bawah baris lama.
    pub fn add_rows(&mut self, rows: &[(Vec<(usize, f64)>, f64)]) {
        let mut t: Vec<(usize, usize, f64)> = Vec::with_capacity(self.a.nnz());
        for j in 0..self.n { for (r, v) in self.a.col(j) { t.push((r, j, v)); } }
        for (k, (r, rhs)) in rows.iter().enumerate() {
            for &(j, v) in r { t.push((self.m + k, j, v)); }
            self.b.push(*rhs); self.c.push(0.0); self.lo.push(0.0); self.hi.push(INF);
        }
        self.m += rows.len(); self.nt = self.n + self.m;
        self.a = Csc::from_triplets(self.m, self.n, &t);
        self.at_r = self.a.transpose();
    }
}

#[derive(Clone, Debug)]
pub struct LpSolution { pub status: Status, pub obj: f64, pub x: Vec<f64>, pub y: Vec<f64>, pub d: Vec<f64>, pub basis: Basis, pub iters: usize }

struct Core<'a> {
    lp: &'a Lp, lo: &'a [f64], hi: &'a [f64],
    c: Vec<f64>, head: Vec<usize>, at: Vec<At>, x: Vec<f64>, d: Vec<f64>, lu: Lu,
    iters: usize, max_iter: usize, t0: Instant, tlim: f64, cutoff: f64,
    w1: Vec<f64>, w2: Vec<f64>,
}

enum Out { Ok, Infeasible, Unbounded, Limit(Status), Trouble }

impl<'a> Core<'a> {
    fn nb_value(&self, j: usize) -> f64 { match self.at[j] { At::Lower => self.lo[j], At::Upper => self.hi[j], _ => 0.0 } }

    /// Faktorkan ulang basis lalu hitung ulang x dan d dari data asli.
    fn refactor(&mut self) -> bool {
        for _ in 0..4 {
            match Lu::factor(&self.lp.a, &self.head) {
                Ok(f) => { self.lu = f; self.recompute(); return true; }
                Err(fix) => for (p, r) in fix {
                    let out = self.head[p];
                    self.at[out] = self.rest(out);
                    self.head[p] = self.lp.n + r;
                    self.at[self.lp.n + r] = At::Basic;
                },
            }
        }
        false
    }
    fn rest(&self, j: usize) -> At {
        let (l, h) = (self.lo[j] > -1e20, self.hi[j] < 1e20);
        if l && h { if self.d[j] < 0.0 { At::Upper } else { At::Lower } } else if l { At::Lower } else if h { At::Upper } else { At::Free }
    }
    fn recompute(&mut self) { self.primal_values(); self.dual_values(); }
    fn primal_values(&mut self) {
        let (n, m) = (self.lp.n, self.lp.m);
        let mut r = self.lp.b.clone();
        for j in 0..self.lp.nt {
            if self.at[j] == At::Basic { continue; }
            let v = self.nb_value(j);
            self.x[j] = v;
            if v != 0.0 { if j < n { for (i, a) in self.lp.a.col(j) { r[i] -= a * v; } } else { r[j - n] -= v; } }
        }
        let mut xb = vec![0.0; m];
        self.lu.ftran(&mut r, &mut xb);
        for (p, &j) in self.head.iter().enumerate() { self.x[j] = xb[p]; }
    }
    fn dual_values(&mut self) {
        let m = self.lp.m;
        let mut cb: Vec<f64> = self.head.iter().map(|&j| self.c[j]).collect();
        let mut y = vec![0.0; m];
        self.lu.btran(&mut cb, &mut y);
        for j in 0..self.lp.nt { self.d[j] = if self.at[j] == At::Basic { 0.0 } else { self.price(j, &y) }; }
    }
    #[inline] fn price(&self, j: usize, y: &[f64]) -> f64 {
        if j < self.lp.n { let mut v = self.c[j]; for (i, a) in self.lp.a.col(j) { v -= a * y[i]; } v } else { self.c[j] - y[j - self.lp.n] }
    }
    fn column(&mut self, j: usize) -> Vec<f64> {
        self.w1.iter_mut().for_each(|v| *v = 0.0);
        if j < self.lp.n { for (i, a) in self.lp.a.col(j) { self.w1[i] = a; } } else { self.w1[j - self.lp.n] = 1.0; }
        let mut al = vec![0.0; self.lp.m];
        self.lu.ftran(&mut self.w1, &mut al);
        al
    }
    /// Baris r dari B^{-1}[A I]: daftar kolom nonbasis dan nilainya.
    fn row(&mut self, r: usize, out: &mut Vec<(usize, f64)>, acc: &mut [f64], touched: &mut Vec<usize>) {
        self.w1.iter_mut().for_each(|v| *v = 0.0);
        self.w1[r] = 1.0;
        let (w1, w2) = (&mut self.w1, &mut self.w2);
        self.lu.btran(w1, w2);
        out.clear();
        let nz = w2.iter().filter(|v| v.abs() > 1e-14).count();
        if nz * 4 < self.lp.m {
            touched.clear();
            for i in 0..self.lp.m {
                let v = w2[i];
                if v.abs() <= 1e-14 { continue; }
                for (j, a) in self.lp.at_r.col(i) { if acc[j] == 0.0 { touched.push(j); } acc[j] += a * v; if acc[j] == 0.0 { acc[j] = 1e-300; } }
            }
            for &j in touched.iter() { let v = acc[j]; acc[j] = 0.0; if v.abs() > 1e-11 && self.at[j] != At::Basic { out.push((j, v)); } }
        } else {
            for j in 0..self.lp.n { if self.at[j] == At::Basic { continue; } let mut v = 0.0; for (i, a) in self.lp.a.col(j) { v += a * w2[i]; } if v.abs() > 1e-11 { out.push((j, v)); } }
        }
        for i in 0..self.lp.m { let j = self.lp.n + i; if self.at[j] != At::Basic && w2[i].abs() > 1e-11 { out.push((j, w2[i])); } }
    }
    fn over(&mut self) -> Option<Out> {
        self.iters += 1;
        if self.iters > self.max_iter { return Some(Out::Limit(Status::IterLimit)); }
        if self.iters % 32 == 0 && self.t0.elapsed().as_secs_f64() > self.tlim { return Some(Out::Limit(Status::TimeLimit)); }
        None
    }

    /// Jadikan titik dual layak: pindahkan ke batas lain, atau geser biaya bila tidak punya batas lain.
    fn make_dual_feasible(&mut self) -> bool {
        let mut shifted = false;
        for j in 0..self.lp.nt {
            if self.at[j] == At::Basic || self.lo[j] == self.hi[j] { continue; }
            let d = self.d[j];
            let (l, h) = (self.lo[j] > -1e20, self.hi[j] < 1e20);
            let ok = match self.at[j] { At::Lower => d >= -DTOL, At::Upper => d <= DTOL, _ => d.abs() <= DTOL };
            if ok { continue; }
            if d > 0.0 && l { self.at[j] = At::Lower; } else if d < 0.0 && h { self.at[j] = At::Upper; }
            else { self.c[j] -= d; self.d[j] = 0.0; shifted = true; }
        }
        shifted
    }

    fn dual(&mut self) -> (Out, bool) {
        let m = self.lp.m;
        let mut shifted = self.make_dual_feasible();
        self.primal_values();
        let mut wt = vec![1.0f64; m]; // bobot Devex dual
        let (mut row, mut acc, mut touched) = (Vec::new(), vec![0.0; self.lp.n], Vec::new());
        let mut degen = 0usize;
        let mut fresh = true;
        let mut seed = 0x9E3779B97F4A7C15u64;
        loop {
            if let Some(o) = self.over() { return (o, shifted); }
            if self.lu.updates() >= 64 || (!fresh && self.lu.updates() > 0 && self.iters % 512 == 0) {
                if !self.refactor() { return (Out::Trouble, shifted); }
                shifted |= self.make_dual_feasible();
                self.primal_values();
                fresh = true;
            }
            // Nilai tujuan dual melampaui batas: node ini tidak berguna
            if self.cutoff < INF && !shifted && self.iters % 8 == 0 {
                let z: f64 = (0..self.lp.nt).map(|j| self.c[j] * self.x[j]).sum();
                if z > self.cutoff { return (Out::Limit(Status::Cutoff), shifted); }
            }
            // --- variabel keluar: pelanggaran terbesar berbobot ---
            let (mut r, mut bestv, mut del) = (usize::MAX, 0.0, 0.0);
            for p in 0..m {
                let j = self.head[p];
                let x = self.x[j];
                let t = PTOL * (1.0 + x.abs().min(1e3));
                let v = if x < self.lo[j] - t { x - self.lo[j] } else if x > self.hi[j] + t { x - self.hi[j] } else { continue };
                let s = v * v / wt[p];
                if s > bestv { bestv = s; r = p; del = v; }
            }
            if r == usize::MAX {
                if !fresh || self.lu.updates() > 0 { if !self.refactor() { return (Out::Trouble, shifted); } shifted |= self.make_dual_feasible(); self.primal_values(); fresh = true; if (0..m).any(|p| { let j = self.head[p]; let t = 1e-8 * (1.0 + self.x[j].abs().min(1e3)); self.x[j] < self.lo[j] - t || self.x[j] > self.hi[j] + t }) { continue; } }
                return (Out::Ok, shifted);
            }
            self.row(r, &mut row, &mut acc, &mut touched);
            // --- uji rasio dual dua lintasan (Harris) dengan pembalikan batas ---
            // del < 0: x_r naik ke batas bawah
            let sg = if del < 0.0 { -1.0 } else { 1.0 };
            let mut cand: Vec<(usize, f64, f64)> = Vec::new(); // kolom, alpha bertanda, rasio
            for &(j, al) in &row {
                if self.lo[j] == self.hi[j] { continue; }
                let a = sg * al;
                let ok = match self.at[j] { At::Lower => a > PIV * 0.01, At::Upper => a < -PIV * 0.01, At::Free => a.abs() > PIV * 0.01, At::Basic => false };
                if ok { cand.push((j, a, (self.d[j] / a).max(0.0))); }
            }
            if cand.is_empty() {
                if self.lu.updates() > 0 { if !self.refactor() { return (Out::Trouble, shifted); } shifted |= self.make_dual_feasible(); self.primal_values(); fresh = true; continue; }
                return (Out::Infeasible, shifted);
            }
            // Pembalikan batas: lewati titik patah selama kemiringan masih positif
            let mut slope = del.abs();
            let mut flips: Vec<usize> = Vec::new();
            let mut pick: Option<(usize, f64)> = None;
            cand.sort_unstable_by(|a, b| a.2.total_cmp(&b.2));
            let mut k = 0;
            while k < cand.len() {
                // Satu kelompok rasio yang hampir sama
                let lim = cand[k..].iter().map(|c| (self.d[c.0].abs() + DTOL) / c.1.abs()).fold(INF, f64::min).max(cand[k].2);
                let mut e = k;
                while e < cand.len() && cand[e].2 <= lim { e += 1; }
                let g = &cand[k..e];
                let (bj, ba, _) = *g.iter().max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())).unwrap();
                let mut drop = 0.0;
                for c in g { drop += c.1.abs() * (self.hi[c.0] - self.lo[c.0]); }
                if slope - drop > 0.0 && drop.is_finite() && e < cand.len() { slope -= drop; flips.extend(g.iter().map(|c| c.0)); k = e; continue; }
                pick = Some((bj, ba));
                break;
            }
            let (q, qa) = pick.unwrap_or_else(|| { let c = cand[cand.len() - 1]; (c.0, c.1) });
            flips.retain(|&j| j != q);
            if qa.abs() < PIV && self.lu.updates() > 0 { if !self.refactor() { return (Out::Trouble, shifted); } shifted |= self.make_dual_feasible(); self.primal_values(); fresh = true; continue; }
            if !flips.is_empty() {
                let mut rhs = vec![0.0; m];
                for &j in &flips {
                    let to = if self.at[j] == At::Lower { At::Upper } else { At::Lower };
                    self.at[j] = to;
                    let v = self.nb_value(j);
                    let dx = v - self.x[j];
                    self.x[j] = v;
                    if j < self.lp.n { for (i, a) in self.lp.a.col(j) { rhs[i] -= a * dx; } } else { rhs[j - self.lp.n] -= dx; }
                }
                let mut db = vec![0.0; m];
                self.lu.ftran(&mut rhs, &mut db);
                for p in 0..m { self.x[self.head[p]] += db[p]; }
            }
            let al = self.column(q);
            let ar = al[r];
            let rowa = sg * qa;
            if ar.abs() < 1e-11 || (ar - rowa).abs() > 1e-6 * (1.0 + ar.abs()) {
                if self.lu.updates() == 0 { return (Out::Trouble, shifted); }
                if !self.refactor() { return (Out::Trouble, shifted); }
                shifted |= self.make_dual_feasible(); self.primal_values(); fresh = true; continue;
            }
            let out = self.head[r];
            let bound = if del < 0.0 { self.lo[out] } else { self.hi[out] };
            let tp = (self.x[out] - bound) / ar;
            // --- pembaruan dual ---
            let mut td = self.d[q] / ar;
            // Jaga tanda langkah dual; pergeseran kecil dicatat sebagai geseran biaya
            if td * sg < 0.0 { self.c[q] -= self.d[q]; self.d[q] = 0.0; td = 0.0; shifted = true; }
            for &(j, a) in &row {
                if j == q { continue; }
                self.d[j] -= td * a;
                let d = self.d[j];
                let bad = self.lo[j] != self.hi[j] && match self.at[j] { At::Lower => d < -DTOL, At::Upper => d > DTOL, At::Free => d.abs() > DTOL, _ => false };
                if bad && !flips.contains(&j) { self.c[j] -= d; self.d[j] = 0.0; shifted = true; }
            }
            self.d[q] = 0.0; self.d[out] = -td;
            // Degenerasi panjang: ganggu biaya sedikit
            if td.abs() < 1e-12 { degen += 1 } else { degen = 0 }
            if degen > 60 {
                degen = 0; shifted = true;
                for j in 0..self.lp.nt { if self.at[j] == At::Basic || self.lo[j] == self.hi[j] { continue; }
                    seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
                    let e = (1.0 + self.c[j].abs()) * 1e-7 * (1.0 + (seed % 1000) as f64 / 1000.0);
                    match self.at[j] { At::Lower => { self.c[j] += e; self.d[j] += e; } At::Upper => { self.c[j] -= e; self.d[j] -= e; } _ => {} } }
            }
            // --- pembaruan primal ---
            for p in 0..m { if al[p] != 0.0 { self.x[self.head[p]] -= tp * al[p]; } }
            self.x[q] += tp;
            self.x[out] = bound;
            // --- bobot Devex ---
            let wr = wt[r].max(1.0);
            for p in 0..m { if p != r && al[p] != 0.0 { let t = al[p] / ar; wt[p] = wt[p].max(t * t * wr); } }
            wt[r] = (wr / (ar * ar)).max(1.0);
            if wt[r] > 1e12 { wt.iter_mut().for_each(|w| *w = 1.0); }
            self.at[out] = if del < 0.0 { At::Lower } else { At::Upper };
            self.at[q] = At::Basic;
            self.head[r] = q;
            self.lu.update(r, &al);
            fresh = false;
        }
    }

    /// Fase dua primal: titik awal sudah layak primal.
    fn primal(&mut self) -> Out {
        let m = self.lp.m;
        let mut wt = vec![1.0f64; self.lp.nt];
        let mut degen = 0usize;
        let (mut row, mut acc, mut touched) = (Vec::new(), vec![0.0; self.lp.n], Vec::new());
        loop {
            if let Some(o) = self.over() { return o; }
            if self.lu.updates() >= 64 && !self.refactor() { return Out::Trouble; }
            let bland = degen > 200;
            let (mut q, mut best) = (usize::MAX, 0.0);
            for j in 0..self.lp.nt {
                if self.at[j] == At::Basic || self.lo[j] == self.hi[j] { continue; }
                let d = self.d[j];
                let v = match self.at[j] { At::Lower => -d, At::Upper => d, _ => d.abs() };
                if v <= DTOL { continue; }
                if bland { q = j; break; }
                let s = v * v / wt[j];
                if s > best { best = s; q = j; }
            }
            if q == usize::MAX {
                if self.lu.updates() > 0 { if !self.refactor() { return Out::Trouble; } let bad = (0..self.lp.nt).any(|j| self.at[j] != At::Basic && self.lo[j] != self.hi[j] && match self.at[j] { At::Lower => self.d[j] < -1e-8, At::Upper => self.d[j] > 1e-8, _ => self.d[j].abs() > 1e-8 }); if bad { continue; } }
                return Out::Ok;
            }
            let dirn = if self.d[q] < 0.0 { 1.0 } else { -1.0 };
            let al = self.column(q);
            // Uji rasio Harris dua lintasan
            let mut tmax = INF;
            for p in 0..m {
                let a = dirn * al[p];
                if a.abs() < 1e-9 { continue; }
                let j = self.head[p];
                let room = if a > 0.0 { if self.lo[j] < -1e20 { continue; } self.x[j] - self.lo[j] } else { if self.hi[j] > 1e20 { continue; } self.hi[j] - self.x[j] };
                tmax = tmax.min((room.max(0.0) + PTOL) / a.abs());
            }
            let (mut r, mut big, mut step) = (usize::MAX, 0.0, INF);
            for p in 0..m {
                let a = dirn * al[p];
                if a.abs() < 1e-9 { continue; }
                let j = self.head[p];
                let room = if a > 0.0 { if self.lo[j] < -1e20 { continue; } self.x[j] - self.lo[j] } else { if self.hi[j] > 1e20 { continue; } self.hi[j] - self.x[j] };
                let t = room.max(0.0) / a.abs();
                if t <= tmax && (if bland { r == usize::MAX || self.head[r] > j } else { a.abs() > big }) { big = a.abs(); r = p; step = t; }
            }
            let range = self.hi[q] - self.lo[q];
            if range <= step && range < 1e20 {
                for p in 0..m { self.x[self.head[p]] -= dirn * range * al[p]; }
                self.at[q] = if self.at[q] == At::Lower { At::Upper } else { At::Lower };
                self.x[q] = self.nb_value(q);
                continue;
            }
            if r == usize::MAX { if self.lu.updates() > 0 { if !self.refactor() { return Out::Trouble; } continue; } return Out::Unbounded; }
            if big < PIV && self.lu.updates() > 0 { if !self.refactor() { return Out::Trouble; } degen += 1; continue; }
            if step < 1e-12 { degen += 1 } else { degen = 0 }
            let out = self.head[r];
            self.row(r, &mut row, &mut acc, &mut touched);
            let td = self.d[q] / al[r];
            let wq = wt[q].max(1.0);
            for &(j, a) in &row { if j != q { self.d[j] -= td * a; let t = a / al[r]; wt[j] = wt[j].max(t * t * wq); } }
            self.d[q] = 0.0; self.d[out] = -td;
            wt[out] = (wq / (al[r] * al[r])).max(1.0);
            for p in 0..m { self.x[self.head[p]] -= dirn * step * al[p]; }
            self.x[q] += dirn * step;
            let low = dirn * al[r] > 0.0;
            self.at[out] = if low { At::Lower } else { At::Upper };
            self.x[out] = self.nb_value(out);
            self.at[q] = At::Basic;
            self.head[r] = q;
            self.lu.update(r, &al);
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LpOpts { pub max_iter: usize, pub time_limit: f64, pub cutoff: f64 }
impl Default for LpOpts { fn default() -> Self { LpOpts { max_iter: 0, time_limit: INF, cutoff: INF } } }

pub fn solve(lp: &Lp, start: Option<&Basis>, o: &LpOpts) -> LpSolution { solve_bounds(lp, &lp.lo, &lp.hi, start, o) }

/// Selesaikan dengan batas yang menggantikan `lp.lo`/`lp.hi` (dipakai branch-and-bound).
pub fn solve_bounds(lp: &Lp, lo: &[f64], hi: &[f64], start: Option<&Basis>, o: &LpOpts) -> LpSolution {
    let (m, nt) = (lp.m, lp.nt);
    let none = |st, it| LpSolution { status: st, obj: if st == Status::Infeasible { INF } else { f64::NAN }, x: vec![], y: vec![], d: vec![], basis: Basis::default(), iters: it };
    if (0..nt).any(|j| lo[j] > hi[j] + 1e-9) { return none(Status::Infeasible, 0); }
    let max_iter = if o.max_iter > 0 { o.max_iter } else { 20_000 + 50 * (m + lp.n) };
    let t0 = Instant::now();
    let mut total = 0;
    for attempt in 0..2 {
        let mut k = Core {
            lp, lo, hi, c: lp.c.clone(), head: vec![], at: vec![At::Lower; nt], x: vec![0.0; nt], d: lp.c.clone(), lu: Lu::default(),
            iters: total, max_iter, t0, tlim: o.time_limit, cutoff: o.cutoff, w1: vec![0.0; m], w2: vec![0.0; m],
        };
        match start.filter(|_| attempt == 0) {
            Some(b) => { for j in 0..nt { k.at[j] = b.at.get(j).copied().unwrap_or(At::Basic); } }
            None => { for j in 0..nt { k.at[j] = if j < lp.n { k.rest(j) } else { At::Basic }; } }
        }
        for j in 0..nt { match k.at[j] { At::Basic => k.head.push(j), At::Lower if lo[j] <= -1e20 => k.at[j] = k.rest(j), At::Upper if hi[j] >= 1e20 => k.at[j] = k.rest(j), At::Free if lo[j] > -1e20 || hi[j] < 1e20 => k.at[j] = k.rest(j), _ => {} } }
        // Basis harus berukuran m
        while k.head.len() > m { let j = k.head.pop().unwrap(); k.at[j] = k.rest(j); }
        for i in 0..m { if k.head.len() == m { break; } let j = lp.n + i; if k.at[j] != At::Basic { k.at[j] = At::Basic; k.head.push(j); } }
        if !k.refactor() { continue; }
        let mut res = Out::Trouble;
        for _ in 0..6 {
            let (r, shifted) = k.dual();
            match r {
                Out::Ok => {
                    if !shifted { res = Out::Ok; break; }
                    // Kembalikan biaya asli lalu tuntaskan dengan primal
                    k.c.copy_from_slice(&lp.c);
                    k.dual_values();
                    match k.primal() { Out::Ok => { res = Out::Ok; if (0..m).all(|p| { let j = k.head[p]; let t = 1e-7 * (1.0 + k.x[j].abs()); k.x[j] >= lo[j] - t && k.x[j] <= hi[j] + t }) { break; } } r => { res = r; break; } }
                }
                r => { res = r; break; }
            }
        }
        total = k.iters;
        let status = match res { Out::Ok => Status::Optimal, Out::Infeasible => Status::Infeasible, Out::Unbounded => Status::Unbounded, Out::Limit(s) => s, Out::Trouble => { if attempt == 0 { continue } Status::Numerical } };
        if status != Status::Optimal { return none(status, total); }
        let mut cb: Vec<f64> = k.head.iter().map(|&j| lp.c[j]).collect();
        let mut y = vec![0.0; m];
        k.lu.btran(&mut cb, &mut y);
        let obj = (0..nt).map(|j| lp.c[j] * k.x[j]).sum();
        return LpSolution { status, obj, x: k.x, y, d: k.d, basis: Basis { at: k.at }, iters: total };
    }
    none(Status::Numerical, total)
}

/// Pelanggaran kelayakan, stasioneritas, dan komplementaritas sebuah solusi, dihitung dari data asli.
pub fn kkt_error(lp: &Lp, s: &LpSolution) -> f64 {
    let mut r = lp.b.iter().map(|v| -v).collect::<Vec<_>>();
    lp.a.mul_add(1.0, &s.x[..lp.n], &mut r);
    for i in 0..lp.m { r[i] += s.x[lp.n + i]; }
    let mut e = norm_inf(&r);
    let mut d = lp.c.clone();
    let mut aty = vec![0.0; lp.n];
    lp.a.tmul_add(1.0, &s.y, &mut aty);
    for j in 0..lp.n { d[j] -= aty[j]; }
    for i in 0..lp.m { d[lp.n + i] -= s.y[i]; }
    for j in 0..lp.nt {
        e = e.max(lp.lo[j] - s.x[j]).max(s.x[j] - lp.hi[j]);
        if d[j] > 0.0 { e = e.max(d[j].min(s.x[j] - lp.lo[j])); } else { e = e.max((-d[j]).min(lp.hi[j] - s.x[j])); }
    }
    e
}

/// Baris tableau untuk variabel basis `j`: koefisien seluruh kolom nonbasis (untuk potongan Gomory).
pub struct Tableau<'a> { lp: &'a Lp, lu: Lu, head: Vec<usize> }
impl<'a> Tableau<'a> {
    pub fn new(lp: &'a Lp, b: &Basis) -> Option<Tableau<'a>> {
        let head: Vec<usize> = (0..lp.nt).filter(|&j| b.at[j] == At::Basic).collect();
        if head.len() != lp.m { return None; }
        Some(Tableau { lp, lu: Lu::factor(&lp.a, &head).ok()?, head })
    }
    pub fn basic(&self) -> &[usize] { &self.head }
    /// Baris p dari B^{-1}: pengali baris asli.
    pub fn multipliers(&self, p: usize) -> Vec<f64> {
        let mut e = vec![0.0; self.lp.m]; e[p] = 1.0;
        let mut y = vec![0.0; self.lp.m];
        self.lu.btran(&mut e, &mut y);
        y
    }
}
