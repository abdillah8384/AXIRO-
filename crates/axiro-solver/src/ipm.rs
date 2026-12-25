//! Metode titik-dalam primal-dual (prediktor-korektor Mehrotra) untuk program kerucut kuadratik:
//!
//! ```text
//! min  1/2 x'Px + q'x    s.t.  A x + s = b,   s di {0}^z x R+^l x Q(m1) x Q(m2) x ...
//! ```
//!
//! Dirumuskan pada penyematan homogen sehingga ketidaklayakan primal dan dual menghasilkan sertifikat.
//!
//! Rujukan: Mehrotra, SIAM J. Optim. 2 (1992); Nesterov & Todd, SIAM J. Optim. 8 (1998);
//! Andersen & Ye, Math. Program. 84 (1999); Vandenberghe, "The CVXOPT linear and quadratic cone
//! program solvers" (2010); Ruiz, "A scaling algorithm to equilibrate..." (2001).

use crate::sparse::{dot, norm_inf, Csc, Ldl};
use crate::Status;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cone { Zero(usize), Nonneg(usize), Soc(usize), /** matriks simetris k x k semidefinit positif, bentuk [`crate::psd`] */ Psd(usize) }
impl Cone { pub fn dim(self) -> usize { match self { Cone::Zero(k) | Cone::Nonneg(k) | Cone::Soc(k) => k, Cone::Psd(k) => crate::psd::dim(k) } } }

/// `p`: segitiga atas dari P.
pub struct ConicQp<'a> { pub p: &'a Csc, pub q: &'a [f64], pub a: &'a Csc, pub b: &'a [f64], pub cones: &'a [Cone] }

#[derive(Clone, Copy, Debug)]
pub struct Settings { pub tol: f64, pub max_iter: usize, pub time_limit: f64 }
impl Default for Settings { fn default() -> Self { Settings { tol: 1e-9, max_iter: 150, time_limit: f64::INFINITY } } }

#[derive(Clone, Debug)]
pub struct Solution {
    pub status: Status,
    pub x: Vec<f64>,
    /// Pengali dual: P x + q + A'z = 0, z di kerucut dual.
    pub z: Vec<f64>,
    pub s: Vec<f64>,
    pub obj: f64,
    pub obj_dual: f64,
    pub res_primal: f64,
    pub res_dual: f64,
    pub iters: usize,
}

/// Skala Nesterov-Todd satu blok: W z = W^{-1} s = lambda.
enum Scale { Zero, Psd(crate::psd::Nt), Lp(Vec<f64>), Soc { eta: f64, w: Vec<f64> } }

fn soc_res(u: &[f64]) -> f64 { let n = u[1..].iter().map(|v| v * v).sum::<f64>().sqrt(); (u[0] - n) * (u[0] + n) }
/// Hasil kali Jordan u o v pada kerucut orde dua.
fn jprod(u: &[f64], v: &[f64], o: &mut [f64]) { o[0] = dot(u, v); for i in 1..u.len() { o[i] = u[0] * v[i] + v[0] * u[i]; } }
/// Selesaikan l o x = d.
fn jdiv(l: &[f64], d: &[f64], o: &mut [f64]) {
    let r = soc_res(l).max(1e-300);
    let ld = dot(&l[1..], &d[1..]);
    o[0] = (l[0] * d[0] - ld) / r;
    for i in 1..l.len() { o[i] = (d[i] - l[i] * o[0]) / l[0]; }
}
/// W u (atau W^{-1} u) untuk kerucut orde dua: W = eta * (2 v v' - J), dengan v'Jv = 1.
fn soc_w(eta: f64, w: &[f64], u: &[f64], o: &mut [f64], inv: bool) {
    // W = eta [ w0  w1' ; w1  I + w1 w1'/(1+w0) ], W^{-1} memakai -w1 dan 1/eta
    let sg = if inv { -1.0 } else { 1.0 };
    let e = if inv { 1.0 / eta } else { eta };
    let t = dot(&w[1..], &u[1..]);
    o[0] = e * (w[0] * u[0] + sg * t);
    let c = sg * u[0] + t / (1.0 + w[0]);
    for i in 1..u.len() { o[i] = e * (u[i] + c * w[i]); }
}

/// Langkah terpanjang agar u + a d tetap di kerucut.
fn max_step(c: Cone, u: &[f64], d: &[f64]) -> f64 {
    match c {
        Cone::Zero(_) => f64::INFINITY,
        Cone::Nonneg(_) => u.iter().zip(d).filter(|(_, d)| **d < 0.0).map(|(u, d)| -u / d).fold(f64::INFINITY, f64::min),
        Cone::Psd(k) => crate::psd::max_step(u, d, k),
        Cone::Soc(_) => {
            // akar positif terkecil dari res(u + a d) = 0
            let (a, b, c) = (d[0] * d[0] - dot(&d[1..], &d[1..]), u[0] * d[0] - dot(&u[1..], &d[1..]), soc_res(u).max(0.0));
            let lin = if d[0] < 0.0 { -u[0] / d[0] } else { f64::INFINITY };
            let disc = b * b - a * c;
            let r = if a.abs() < 1e-300 { if b < 0.0 { -c / (2.0 * b) } else { f64::INFINITY } }
                else if disc < 0.0 { f64::INFINITY }
                else {
                    let t = -(b + b.signum() * disc.sqrt());
                    let (r1, r2) = (t / a, if t != 0.0 { c / t } else { 0.0 });
                    [r1, r2].into_iter().filter(|r| *r > 0.0 || (*r == 0.0 && c == 0.0 && b < 0.0)).fold(f64::INFINITY, f64::min)
                };
            r.min(lin)
        }
    }
}

struct Work<'a> { cones: &'a [Cone], off: Vec<usize> }
impl Work<'_> {
    fn each(&self) -> impl Iterator<Item = (usize, Cone, std::ops::Range<usize>)> + '_ { self.cones.iter().enumerate().map(|(k, c)| (k, *c, self.off[k]..self.off[k] + c.dim())) }
    /// Geser ke bagian dalam kerucut.
    fn interior(&self, u: &mut [f64]) {
        for (_, c, r) in self.each() {
            let u = &mut u[r];
            match c {
                Cone::Zero(_) => {}
                Cone::Nonneg(_) => { let m = u.iter().copied().fold(f64::INFINITY, f64::min); if m < 1e-2 { let a = 1.0 - m; u.iter_mut().for_each(|v| *v += a); } }
                Cone::Psd(k) => { let m = crate::psd::min_eig(u, k); if m < 1e-2 { let mut e = 0; for j in 0..k { u[e] += 1.0 - m; e += j + 2; } } }
                Cone::Soc(_) => { let m = u[0] - u[1..].iter().map(|v| v * v).sum::<f64>().sqrt(); if m < 1e-2 { u[0] += 1.0 - m; } }
            }
        }
    }
}

struct Kkt { k: Csc, k0: Vec<f64>, n: usize, diag: Vec<usize>, blocks: Vec<Vec<usize>>, sign: Vec<f64>, f: Ldl, reg: f64 }
impl Kkt {
    fn new(p: &Csc, a: &Csc, w: &Work) -> Kkt {
        let (n, m) = (a.n, a.m);
        let mut t = Vec::with_capacity(p.nnz() + a.nnz() + n + m);
        for c in 0..n { for (r, v) in p.col(c) { t.push((r, c, v)); } t.push((c, c, 0.0)); for (r, v) in a.col(c) { t.push((c, n + r, v)); } }
        for (_, c, r) in w.each() {
            if let Cone::Soc(_) | Cone::Psd(_) = c { for j in r.clone() { for i in r.start..=j { t.push((n + i, n + j, 0.0)); } } } else { for j in r { t.push((n + j, n + j, 0.0)); } }
        }
        let k = Csc::from_triplets(n + m, n + m, &t);
        let diag: Vec<usize> = (0..n + m).map(|c| k.p[c + 1] - 1).collect();
        let blocks = w.each().map(|(_, c, r)| if let Cone::Soc(_) | Cone::Psd(_) = c {
            r.clone().flat_map(|j| { let e = k.p[n + j + 1]; let len = j - r.start + 1; e - len..e }).collect()
        } else { vec![] }).collect();
        let sign = (0..n + m).map(|i| if i < n { 1.0 } else { -1.0 }).collect();
        let f = Ldl::new(&k);
        Kkt { k0: k.x.clone(), k, n, diag, blocks, sign, f, reg: 1e-7 }
    }
    /// Isi blok -W'W lalu faktorkan.
    fn update(&mut self, w: &Work, sc: &[Scale]) -> bool {
        self.k.x.copy_from_slice(&self.k0);
        for (q, _, r) in w.each() {
            match &sc[q] {
                Scale::Zero => {}
                Scale::Lp(d) => for (j, v) in r.zip(d) { self.k.x[self.diag[self.n + j]] = -v * v; },
                Scale::Psd(t) => for (e, v) in t.gram().into_iter().enumerate() { self.k.x[self.blocks[q][e]] = -v; },
                Scale::Soc { eta, w } => {
                    // W'W = eta^2 (2 w w' - J)
                    let mut e = 0;
                    for j in 0..w.len() { for i in 0..=j {
                        let mut v = 2.0 * w[i] * w[j];
                        if i == j { v += if i == 0 { -1.0 } else { 1.0 }; }
                        self.k.x[self.blocks[q][e]] = -eta * eta * v; e += 1;
                    } }
                }
            }
        }
        for t in 0..4 {
            let r = self.reg * 100f64.powi(t);
            let mut kr = self.k.clone();
            for (c, &d) in self.diag.iter().enumerate() { kr.x[d] += self.sign[c] * r; }
            if self.f.factor(&kr, &self.sign, 0.5 * r) { return true; }
        }
        false
    }
    /// Selesaikan K u = b dengan penghalusan iteratif terhadap K tanpa regularisasi.
    fn solve(&mut self, b: &[f64], u: &mut [f64]) {
        u.copy_from_slice(b);
        self.f.solve(u);
        let nb = 1.0 + norm_inf(b);
        let mut last = f64::INFINITY;
        let mut r = vec![0.0; b.len()];
        let mut keep = u.to_vec();
        for _ in 0..12 {
            r.copy_from_slice(b);
            self.k.sym_mul_add(-1.0, u, &mut r);
            // Geseran sangat kecil menjaga sistem tetap berpangkat penuh bila P dan A sama-sama singular
            for i in 0..r.len() { r[i] -= 1e-10 * self.sign[i] * u[i]; }
            let e = norm_inf(&r);
            if !(e < last) { u.copy_from_slice(&keep); break; }
            if e <= 1e-14 * nb { break; }
            let slow = e > 0.5 * last;
            last = e;
            keep.copy_from_slice(u);
            if slow { break; }
            self.f.solve(&mut r);
            for (a, d) in u.iter_mut().zip(&r) { *a += d; }
        }
    }
}

/// Penyeimbangan Ruiz: P <- c D P D, A <- E A D. Baris satu kerucut orde dua berbagi skala.
fn equilibrate(p: &mut Csc, q: &mut [f64], a: &mut Csc, b: &mut [f64], w: &Work) -> (Vec<f64>, Vec<f64>, f64) {
    let (n, m) = (a.n, a.m);
    let (mut d, mut e, mut c) = (vec![1.0; n], vec![1.0; m], 1.0);
    let f = |v: f64| if v < 1e-6 { 1.0 } else { 1.0 / v.min(1e8).sqrt() };
    for _ in 0..12 {
        let (mut nc, mut nr) = (vec![0.0f64; n], vec![0.0f64; m]);
        for j in 0..n {
            for (r, v) in p.col(j) { let v = v.abs(); nc[j] = nc[j].max(v); nc[r] = nc[r].max(v); }
            for (r, v) in a.col(j) { let v = v.abs(); nc[j] = nc[j].max(v); nr[r] = nr[r].max(v); }
        }
        for (_, k, r) in w.each() { if let Cone::Soc(_) | Cone::Psd(_) = k { let v = nr[r.clone()].iter().copied().fold(0.0, f64::max); nr[r].iter_mut().for_each(|q| *q = v); } }
        let (dc, dr): (Vec<f64>, Vec<f64>) = (nc.into_iter().map(f).collect(), nr.into_iter().map(f).collect());
        let dev = dc.iter().chain(&dr).map(|v| (1.0 - v).abs()).fold(0.0, f64::max);
        for j in 0..n {
            for k in p.p[j]..p.p[j + 1] { p.x[k] *= dc[j] * dc[p.i[k]]; }
            for k in a.p[j]..a.p[j + 1] { a.x[k] *= dc[j] * dr[a.i[k]]; }
            q[j] *= dc[j]; d[j] *= dc[j];
        }
        for i in 0..m { b[i] *= dr[i]; e[i] *= dr[i]; }
        let mut np = vec![0.0f64; n];
        for j in 0..n { for (r, v) in p.col(j) { np[j] = np[j].max(v.abs()); np[r] = np[r].max(v.abs()); } }
        let g = (np.iter().sum::<f64>() / n.max(1) as f64).max(norm_inf(q));
        if g > 1e-12 { let g = 1.0 / g.clamp(1e-6, 1e8); p.x.iter_mut().for_each(|v| *v *= g); q.iter_mut().for_each(|v| *v *= g); c *= g; }
        if dev < 1e-2 { break; }
    }
    (d, e, c)
}

pub fn solve(pr: &ConicQp, set: &Settings) -> Solution {
    let t0 = Instant::now();
    let (n, m) = (pr.a.n, pr.a.m);
    assert_eq!(m, pr.cones.iter().map(|c| c.dim()).sum::<usize>(), "jumlah baris kerucut tidak cocok");
    let mut off = vec![];
    let mut k = 0;
    for c in pr.cones { off.push(k); k += c.dim(); }
    let w = Work { cones: pr.cones, off };
    let (mut p, mut q, mut a, mut b) = (pr.p.clone(), pr.q.to_vec(), pr.a.clone(), pr.b.to_vec());
    let (d, e, cs) = equilibrate(&mut p, &mut q, &mut a, &mut b, &w);
    let nu = pr.cones.iter().map(|c| match c { Cone::Zero(_) => 0, Cone::Nonneg(k) => *k, Cone::Soc(_) => 1, Cone::Psd(k) => *k }).sum::<usize>() as f64 + 1.0;

    let mut kkt = Kkt::new(&p, &a, &w);
    let unit = |c: Cone| match c { Cone::Zero(_) => Scale::Zero, Cone::Nonneg(k) => Scale::Lp(vec![1.0; k]), Cone::Psd(k) => Scale::Psd(crate::psd::Nt::unit(k)), Cone::Soc(k) => { let mut v = vec![0.0; k]; v[0] = 1.0; Scale::Soc { eta: 1.0, w: v } } };
    let mut sc: Vec<Scale> = pr.cones.iter().map(|c| unit(*c)).collect();
    let (mut x, mut z, mut s, mut tau, mut kap) = (vec![0.0; n], vec![0.0; m], vec![0.0; m], 1.0f64, 1.0f64);
    let nm = n + m;
    let mut rhs = vec![0.0; nm];
    let (mut u1, mut u2) = (vec![0.0; nm], vec![0.0; nm]);
    let mut bad = !kkt.update(&w, &sc);
    if !bad {
        // Titik awal: kuadrat terkecil lalu digeser ke dalam kerucut
        for j in 0..n { rhs[j] = -q[j]; }
        rhs[n..].copy_from_slice(&b);
        if p.nnz() == 0 {
            let mut r1 = rhs.clone(); r1[..n].iter_mut().for_each(|v| *v = 0.0);
            kkt.solve(&r1, &mut u1); x.copy_from_slice(&u1[..n]); for i in 0..m { s[i] = -u1[n + i]; }
            let mut r2 = rhs.clone(); r2[n..].iter_mut().for_each(|v| *v = 0.0);
            kkt.solve(&r2, &mut u1); z.copy_from_slice(&u1[n..]);
        } else { kkt.solve(&rhs, &mut u1); x.copy_from_slice(&u1[..n]); z.copy_from_slice(&u1[n..]); for i in 0..m { s[i] = -z[i]; } }
        for (_, c, r) in w.each() { if let Cone::Zero(_) = c { s[r].iter_mut().for_each(|v| *v = 0.0); } }
        if !(norm_inf(&x).max(norm_inf(&s)).max(norm_inf(&z)) < 1e6) { for v in [&mut x, &mut s, &mut z] { v.iter_mut().for_each(|q| *q = 0.0); } }
        w.interior(&mut s); w.interior(&mut z);
    }

    let pack = |st: Status, x: &[f64], z: &[f64], s: &[f64], t: f64, o: (f64, f64, f64, f64), it: usize| Solution {
        status: st, x: x.iter().zip(&d).map(|(v, d)| v * d / t).collect(), z: z.iter().zip(&e).map(|(v, e)| v * e / (cs * t)).collect(),
        s: s.iter().zip(&e).map(|(v, e)| v / (e * t)).collect(), obj: o.0, obj_dual: o.1, res_primal: o.2, res_dual: o.3, iters: it,
    };
    let (nb, nq) = (norm_inf(pr.b), norm_inf(pr.q));
    let mut best: Option<(f64, Solution)> = None;
    let mut lam = vec![0.0; m];
    let (mut stall, mut bprog) = (0, f64::INFINITY);
    let mut cert: (f64, Option<Solution>) = (f64::INFINITY, None);
    let mut it = 0;
    let mut end = Status::IterLimit;
    while !bad {
        // --- residu pada variabel homogen ---
        let mut px = vec![0.0; n]; p.sym_mul_add(1.0, &x, &mut px);
        let mut atz = vec![0.0; n]; a.tmul_add(1.0, &z, &mut atz);
        let mut ax = vec![0.0; m]; a.mul_add(1.0, &x, &mut ax);
        let (xpx, qx, bz) = (dot(&x, &px), dot(&q, &x), dot(&b, &z));
        let rx: Vec<f64> = (0..n).map(|j| px[j] + atz[j] + q[j] * tau).collect();
        let rz: Vec<f64> = (0..m).map(|i| ax[i] + s[i] - b[i] * tau).collect();
        let rt = qx + bz + xpx / tau + kap;

        // --- uji berhenti pada satuan asli ---
        let (po, du) = ((0.5 * xpx / tau + qx) / (tau * cs), (-0.5 * xpx / tau - bz) / (tau * cs));
        let un = |r: &[f64], e: &[f64], k: f64| r.iter().zip(e).fold(0.0f64, |a, (v, e)| a.max((v / e).abs())) / k;
        let (ep, ed) = (un(&rz, &e, tau), un(&rx, &d, tau * cs));
        let gp = (po - du).abs();
        let sp = 1.0f64.max(nb).max(un(&ax, &e, tau).min(1e3 * nb.max(1.0)));
        let sd = 1.0f64.max(nq).max(un(&atz, &d, tau * cs)).max(un(&px, &d, tau * cs));
        let (rp, rd, rg) = (ep / sp, ed / sd, gp / 1.0f64.max(po.abs().min(du.abs())));
        let err = rp.max(rd).max(rg);
        let o = (po, du, ep, ed);
        if err <= set.tol { return pack(Status::Optimal, &x, &z, &s, tau, o, it); }
        // Sertifikat ketidaklayakan, dinyatakan pada data asli
        let zs: Vec<f64> = z.iter().zip(&e).map(|(v, e)| v * e).collect();
        let xs: Vec<f64> = x.iter().zip(&d).map(|(v, d)| v * d).collect();
        let (bzo, qxo) = (dot(pr.b, &zs), dot(pr.q, &xs));
        let (mut ip, mut id) = (f64::INFINITY, f64::INFINITY);
        if bzo < 0.0 { let mut g = vec![0.0; n]; pr.a.tmul_add(1.0, &zs, &mut g); ip = norm_inf(&g) / -bzo; }
        if qxo < 0.0 {
            let mut g = vec![0.0; n]; pr.p.sym_mul_add(1.0, &xs, &mut g);
            let mut h: Vec<f64> = s.iter().zip(&e).map(|(v, e)| v / e).collect(); pr.a.mul_add(1.0, &xs, &mut h);
            id = norm_inf(&g).max(norm_inf(&h)) / -qxo;
        }
        let small = tau < 1e-2 * kap.max(1e-12) || tau < 1e-7;
        let inf = |st: Status| pack(st, &x, &z, &s, if st == Status::Infeasible { -bzo } else { -qxo }, if st == Status::Infeasible { (f64::INFINITY, f64::INFINITY, ep, ed) } else { (f64::NEG_INFINITY, f64::NEG_INFINITY, ep, ed) }, it);
        if small && ip <= 1e-8 { return inf(Status::Infeasible); }
        if small && id <= 1e-8 { return inf(Status::Unbounded); }
        if small && ip.min(id) <= 1e-6 && ip.min(id) < cert.0 { cert = (ip.min(id), Some(inf(if ip < id { Status::Infeasible } else { Status::Unbounded }))); }
        // Kemajuan: residu optimal atau salah satu sertifikat harus terus mengecil
        let prog = err.min(ip).min(id);
        if prog < 0.9 * bprog { bprog = prog; stall = 0; } else { stall += 1; }
        if err.is_finite() && best.as_ref().map_or(true, |b| err < b.0) { best = Some((err, pack(Status::Inaccurate, &x, &z, &s, tau, o, it))); }
        if it >= set.max_iter || stall > 15 { break; }
        if t0.elapsed().as_secs_f64() > set.time_limit { end = Status::TimeLimit; break; }
        it += 1;

        // --- skala Nesterov-Todd ---
        let mut lost = false;
        for (k, c, r) in w.each() {
            let (sv, zv) = (&s[r.clone()], &z[r.clone()]);
            sc[k] = match c {
                Cone::Zero(_) => Scale::Zero,
                Cone::Nonneg(_) => { for (i, g) in r.clone().enumerate() { lam[g] = (sv[i] * zv[i]).max(0.0).sqrt(); } Scale::Lp(sv.iter().zip(zv).map(|(s, z)| (s / z).sqrt()).collect()) }
                Cone::Psd(k) => match crate::psd::Nt::new(sv, zv, k) { Some(t) => Scale::Psd(t), None => { lost = true; break; } },
                Cone::Soc(k) => {
                    let (rs, rz) = (soc_res(sv).max(1e-300).sqrt(), soc_res(zv).max(1e-300).sqrt());
                    let g = ((1.0 + dot(sv, zv) / (rs * rz)) / 2.0).max(1e-300).sqrt();
                    let mut v: Vec<f64> = (0..k).map(|i| (sv[i] / rs + if i == 0 { 1.0 } else { -1.0 } * zv[i] / rz) / (2.0 * g)).collect();
                    v[0] = (1.0 + dot(&v[1..], &v[1..])).sqrt();
                    let eta = (rs / rz).sqrt();
                    soc_w(eta, &v, zv, &mut lam[r.clone()], false);
                    Scale::Soc { eta, w: v }
                }
            };
        }
        if lost || !kkt.update(&w, &sc) { bad = true; break; }
        let mu = (dot(&s, &z) + tau * kap) / nu;

        for j in 0..n { rhs[j] = -q[j]; }
        rhs[n..].copy_from_slice(&b);
        kkt.solve(&rhs, &mut u2);
        let g: Vec<f64> = (0..n).map(|j| 2.0 * px[j] / tau + q[j]).collect();
        let den = dot(&g, &u2[..n]) + dot(&b, &u2[n..]) - xpx / (tau * tau) - kap / tau;

        // Satu arah Newton; `ds` = sisi kanan komplementaritas dalam satuan s
        let mut dir = |sig: f64, ds: &[f64], dk: f64, kkt: &mut Kkt| {
            for j in 0..n { rhs[j] = -(1.0 - sig) * rx[j]; }
            for i in 0..m { rhs[n + i] = -(1.0 - sig) * rz[i] - ds[i]; }
            kkt.solve(&rhs, &mut u1);
            let dt = (-(1.0 - sig) * rt - dk / tau - dot(&g, &u1[..n]) - dot(&b, &u1[n..])) / den;
            let dx: Vec<f64> = (0..n).map(|j| u1[j] + dt * u2[j]).collect();
            let dz: Vec<f64> = (0..m).map(|i| u1[n + i] + dt * u2[n + i]).collect();
            // ds dari persamaan primal agar kelayakan tidak bergeser
            let mut dsv: Vec<f64> = (0..m).map(|i| -(1.0 - sig) * rz[i] + b[i] * dt).collect();
            a.mul_add(-1.0, &dx, &mut dsv);
            for (_, c, r) in w.each() { if let Cone::Zero(_) = c { dsv[r].iter_mut().for_each(|v| *v = 0.0); } }
            (dx, dz, dsv, dt, (dk - kap * dt) / tau)
        };
        let step = |dz: &[f64], ds: &[f64], dt: f64, dk: f64| {
            let mut al = f64::INFINITY;
            for (_, c, r) in w.each() { al = al.min(max_step(c, &s[r.clone()], &ds[r.clone()])).min(max_step(c, &z[r.clone()], &dz[r])); }
            if dt < 0.0 { al = al.min(-tau / dt); }
            if dk < 0.0 { al = al.min(-kap / dk); }
            al
        };
        // prediktor: komplementaritas -> 0
        let ds_a: Vec<f64> = s.iter().map(|v| -v).collect();
        let (_, dz, ds, dt, dk) = dir(0.0, &ds_a, -kap * tau, &mut kkt);
        let al = step(&dz, &ds, dt, dk).min(1.0);
        let sig = (1.0 - al).powi(3).clamp(1e-12, 1.0);
        // korektor orde dua
        let mut dsc = vec![0.0; m];
        for (k, c, r) in w.each() {
            let (l, dzv, dsv) = (&lam[r.clone()], &dz[r.clone()], &ds[r.clone()]);
            match (&sc[k], c) {
                (Scale::Lp(wd), _) => for (i, o) in dsc[r].iter_mut().enumerate() { *o = wd[i] * (-l[i] * l[i] + sig * mu - dsv[i] * dzv[i]) / l[i]; },
                (Scale::Psd(t), _) => t.corr(dsv, dzv, sig * mu, &mut dsc[r]),
                (Scale::Soc { eta, w }, Cone::Soc(k)) => {
                    let (mut a1, mut a2, mut t, mut r1, mut r2) = (vec![0.0; k], vec![0.0; k], vec![0.0; k], vec![0.0; k], vec![0.0; k]);
                    soc_w(*eta, w, dsv, &mut a1, true);
                    soc_w(*eta, w, dzv, &mut a2, false);
                    jprod(&a1, &a2, &mut t);
                    jprod(l, l, &mut r1);
                    for i in 0..k { r1[i] = -r1[i] - t[i]; }
                    r1[0] += sig * mu;
                    jdiv(l, &r1, &mut r2);
                    soc_w(*eta, w, &r2, &mut dsc[r], false);
                }
                _ => {}
            }
        }
        let (dx, dz, ds, dt, dk) = dir(sig, &dsc, -kap * tau + sig * mu - dt * dk, &mut kkt);
        let al = (0.99 * step(&dz, &ds, dt, dk)).min(1.0);
        if !(al > 1e-17) || dx.iter().any(|v| !v.is_finite()) { break; }
        for (v, d) in x.iter_mut().zip(&dx) { *v += al * d; }
        for (v, d) in z.iter_mut().zip(&dz) { *v += al * d; }
        for (v, d) in s.iter_mut().zip(&ds) { *v += al * d; }
        tau += al * dt; kap += al * dk;
        // Penyematan bersifat homogen: jaga skala agar tidak meluap
        let sm = tau.max(kap);
        if !(1e-4..=1e4).contains(&sm) { for v in x.iter_mut().chain(z.iter_mut()).chain(s.iter_mut()) { *v /= sm; } tau /= sm; kap /= sm; }
    }
    if let (Some(c), true) = (cert.1, best.as_ref().map_or(true, |b| b.0 > 1e-6)) { return c; }
    match best {
        // Kemajuan berhenti sebelum toleransi: laporkan optimal hanya bila residunya memang kecil
        Some((er, mut r)) => { r.status = if er <= 1e-6 { Status::Optimal } else if bad { Status::Numerical } else { end }; r.iters = it; r }
        None => Solution { status: Status::Numerical, x: vec![], z: vec![], s: vec![], obj: f64::NAN, obj_dual: f64::NAN, res_primal: f64::NAN, res_dual: f64::NAN, iters: it },
    }
}

#[cfg(test)]
mod psd_tests {
    use super::*;
    /// Nilai eigen terbesar sebagai SDP: min t, t I - A semidefinit positif.
    #[test]
    fn largest_eigenvalue_and_infeasible() {
        for k in 2..9usize {
            let mut r = 12345u64 + k as u64;
            let mut rnd = || { r ^= r << 13; r ^= r >> 7; r ^= r << 17; (r % 2000) as f64 / 1000.0 - 1.0 };
            let mut a = vec![0.0; k * k];
            for i in 0..k { for j in 0..=i { let v = rnd(); a[i * k + j] = v; a[j * k + i] = v; } }
            let want = crate::psd::eigh(&a, k).0.into_iter().fold(f64::NEG_INFINITY, f64::max);
            let d = crate::psd::dim(k);
            let (mut t, mut b) = (vec![], vec![0.0; d]);
            let neg: Vec<f64> = a.iter().map(|v| -v).collect();
            crate::psd::vec(&neg, k, &mut b);
            let mut e = 0; for j in 0..k { t.push((e, 0, -1.0)); e += j + 2; }
            let s = solve(&ConicQp { p: &Csc::zeros(1, 1), q: &[1.0], a: &Csc::from_triplets(d, 1, &t), b: &b, cones: &[Cone::Psd(k)] }, &Settings::default());
            assert_eq!(s.status, Status::Optimal, "k={k}");
            assert!((s.obj - want).abs() < 1e-7, "{} {}", s.obj, want);
            // t <= maks - 0.1 tidak layak
            t.push((d, 0, 1.0)); b.push(want - 0.1);
            let s = solve(&ConicQp { p: &Csc::zeros(1, 1), q: &[1.0], a: &Csc::from_triplets(d + 1, 1, &t), b: &b, cones: &[Cone::Psd(k), Cone::Nonneg(1)] }, &Settings::default());
            assert_eq!(s.status, Status::Infeasible, "k={k}");
        }
    }
}
