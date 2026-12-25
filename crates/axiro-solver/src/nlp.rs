//! Program nonlinear mulus: SQP dengan BFGS teredam dan fungsi merit l1; L-BFGS terproyeksi untuk masalah
//! yang hanya memiliki batas kotak. Hasilnya optimum lokal.
//!
//! Rujukan: Powell, "A fast algorithm for nonlinearly constrained optimization" (1978);
//! Han, J. Optim. Theory Appl. 22 (1977); Nocedal & Wright, *Numerical Optimization* bab 7 dan 18 (2006).

use crate::ipm::{self, Cone, ConicQp, Settings};
use crate::sparse::{dot, norm_inf, Csc};
use crate::{Status, INF};

pub struct Eval { pub f: f64, pub g: Vec<f64>, pub c: Vec<f64>, /** baris-per-baris m x n */ pub j: Vec<f64> }
pub struct Opts { pub tol: f64, pub max_iter: usize }
impl Default for Opts { fn default() -> Self { Opts { tol: 1e-8, max_iter: 300 } } }
#[derive(Debug, Clone)]
pub struct Solution { pub status: Status, pub x: Vec<f64>, pub f: f64, pub mult: Vec<f64>, pub kkt: f64, pub viol: f64, pub iters: usize }

fn viol(c: &[f64], eq: &[bool]) -> f64 { c.iter().zip(eq).fold(0.0, |v, (c, e)| v.max(if *e { c.abs() } else { *c })) }
fn l1(c: &[f64], eq: &[bool], mu: &[f64]) -> f64 { c.iter().zip(eq).zip(mu).map(|((c, e), m)| m * if *e { c.abs() } else { c.max(0.0) }).sum() }

/// min f(x)  s.t.  c_i(x) == 0 (eq) atau <= 0,  lo <= x <= hi.
/// `ev(x, turunan)`: bila `turunan` salah, `g` dan `j` boleh kosong. Nilai tak hingga ditolak pencarian garis.
pub fn sqp(ev: &dyn Fn(&[f64], bool) -> Eval, eq: &[bool], x0: &[f64], lo: &[f64], hi: &[f64], o: &Opts) -> Solution {
    let (n, m) = (x0.len(), eq.len());
    let mut x: Vec<f64> = (0..n).map(|i| x0[i].clamp(lo[i], hi[i])).collect();
    let mut e = ev(&x, true);
    let mut b = vec![0.0; n * n];
    for i in 0..n { b[i * n + i] = 1.0; }
    let mut lam = vec![0.0; m];
    let mut mu = vec![0.0f64; m];
    let mut first = true;
    let mut last = (INF, INF);
    let mut flat = 0;
    for it in 0..o.max_iter {
        if !e.f.is_finite() || e.g.iter().any(|v| !v.is_finite()) { return Solution { status: Status::Numerical, f: e.f, viol: viol(&e.c, eq), x, mult: lam, kkt: INF, iters: it }; }
        let Some((d, l, zb)) = qp(&b, &e, eq, &x, lo, hi, n, m) else { return Solution { status: Status::Numerical, f: e.f, viol: viol(&e.c, eq), x, mult: lam, kkt: INF, iters: it } };
        // Residu KKT di titik ini dengan pengali QP
        let mut gl = e.g.clone();
        for i in 0..m { for k in 0..n { gl[k] += l[i] * e.j[i * n + k]; } }
        for k in 0..n { gl[k] += zb[k]; }
        let sc = 1.0 + norm_inf(&l).max(norm_inf(&e.g));
        let comp = (0..m).filter(|&i| !eq[i]).fold(0.0f64, |a, i| a.max((l[i] * e.c[i]).abs()));
        let v = viol(&e.c, eq);
        let kkt = norm_inf(&gl).max(comp) / sc;
        let small = norm_inf(&d) <= 1e-12 * (1.0 + norm_inf(&x));
        let same = (e.f - last.0).abs() <= 1e-14 * (1.0 + e.f.abs()) && (v - last.1).abs() <= 1e-14;
        flat = if same { flat + 1 } else { 0 };
        last = (e.f, v);
        let good = kkt <= o.tol && v <= o.tol;
        if good || small || flat >= 5 {
            let st = if kkt <= 1e-5 && v <= 1e-6 { Status::Optimal } else if v > 1e-6 { Status::Infeasible } else { Status::Inaccurate };
            return Solution { status: st, f: e.f, x, mult: l, kkt, viol: v, iters: it };
        }
        for i in 0..m { mu[i] = (l[i].abs() * 1.1).max(0.5 * (mu[i] + l[i].abs())).max(1e-8); }
        lam = l;
        let phi0 = e.f + l1(&e.c, eq, &mu);
        let slope = dot(&e.g, &d) - l1(&e.c, eq, &mu);
        // Pencarian garis pada fungsi merit, dengan koreksi orde dua untuk menghindari efek Maratos
        let (mut a, mut hit) = (1.0, None);
        for t in 0..45 {
            let y: Vec<f64> = (0..n).map(|i| (x[i] + a * d[i]).clamp(lo[i], hi[i])).collect();
            let q = ev(&y, false);
            let ph = q.f + l1(&q.c, eq, &mu);
            if ph.is_finite() && ph <= phi0 + 1e-4 * a * slope.min(0.0) + 1e-15 * phi0.abs() { hit = Some(y); break; }
            if t == 0 && m > 0 && q.c.iter().all(|v| v.is_finite()) {
                let act: Vec<usize> = (0..m).filter(|&i| eq[i] || lam[i] > 1e-10).collect();
                if let Some(p) = least_norm(&e.j, &act, &q.c, n) {
                    let y: Vec<f64> = (0..n).map(|i| (x[i] + d[i] + p[i]).clamp(lo[i], hi[i])).collect();
                    let q = ev(&y, false);
                    let ph = q.f + l1(&q.c, eq, &mu);
                    if ph.is_finite() && ph <= phi0 + 1e-4 * slope.min(0.0) { hit = Some(y); break; }
                }
            }
            a *= 0.5;
        }
        let Some(y) = hit else {
            if !first { // mulai ulang hampiran Hessian sekali sebelum menyerah
                for v in b.iter_mut() { *v = 0.0; } for i in 0..n { b[i * n + i] = 1.0; } first = true; continue;
            }
            let st = if kkt <= 1e-5 && v <= 1e-6 { Status::Optimal } else { Status::Inaccurate };
            return Solution { status: st, f: e.f, x, mult: lam, kkt, viol: v, iters: it };
        };
        let en = ev(&y, true);
        // BFGS teredam (Powell) pada Lagrangian
        let s: Vec<f64> = (0..n).map(|i| y[i] - x[i]).collect();
        let mut q: Vec<f64> = (0..n).map(|k| en.g[k] - e.g[k] + (0..m).map(|i| lam[i] * (en.j[i * n + k] - e.j[i * n + k])).sum::<f64>()).collect();
        let sy = dot(&s, &q);
        if first && sy > 0.0 { let g = dot(&q, &q) / sy; if g.is_finite() && g > 1e-12 { for i in 0..n { b[i * n + i] = g; } } }
        first = false;
        let bs: Vec<f64> = (0..n).map(|i| dot(&b[i * n..(i + 1) * n], &s)).collect();
        let sbs = dot(&s, &bs);
        if sbs > 1e-300 {
            if sy < 0.2 * sbs { let t = 0.8 * sbs / (sbs - sy); for i in 0..n { q[i] = t * q[i] + (1.0 - t) * bs[i]; } }
            let sq = dot(&s, &q);
            if sq > 1e-300 { for i in 0..n { for k in 0..n { b[i * n + k] += q[i] * q[k] / sq - bs[i] * bs[k] / sbs; } } }
        }
        x = y;
        e = en;
    }
    let v = viol(&e.c, eq);
    Solution { status: Status::IterLimit, f: e.f, x, mult: lam, kkt: INF, viol: v, iters: o.max_iter }
}

/// Langkah normal terkecil p dengan J_act p = -c_act (kuadrat terkecil lewat persamaan normal teregularisasi).
fn least_norm(j: &[f64], act: &[usize], c: &[f64], n: usize) -> Option<Vec<f64>> {
    let k = act.len();
    if k == 0 || k > n { return None; }
    let mut a = vec![0.0; k * k];
    for r in 0..k { for q in 0..=r { let v = dot(&j[act[r] * n..(act[r] + 1) * n], &j[act[q] * n..(act[q] + 1) * n]); a[r * k + q] = v; } a[r * k + r] += 1e-12 * (1.0 + a[r * k + r]); }
    // Cholesky
    for r in 0..k { for q in 0..=r { let mut v = a[r * k + q]; for t in 0..q { v -= a[r * k + t] * a[q * k + t]; } if r == q { if v <= 0.0 { return None; } a[r * k + r] = v.sqrt(); } else { a[r * k + q] = v / a[q * k + q]; } } }
    let mut y: Vec<f64> = act.iter().map(|&i| -c[i]).collect();
    for r in 0..k { for t in 0..r { y[r] -= a[r * k + t] * y[t]; } y[r] /= a[r * k + r]; }
    for r in (0..k).rev() { for t in r + 1..k { y[r] -= a[t * k + r] * y[t]; } y[r] /= a[r * k + r]; }
    Some((0..n).map(|i| (0..k).map(|r| j[act[r] * n + i] * y[r]).sum()).collect())
}

/// Submasalah QP; bila linearisasi tidak layak, dipakai bentuk elastis.
fn qp(b: &[f64], e: &Eval, eq: &[bool], x: &[f64], lo: &[f64], hi: &[f64], n: usize, m: usize) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    for elastic in [false, true] {
        let ne = if elastic { m } else { 0 };
        let nv = n + ne;
        let mut pt = vec![];
        for c in 0..n { for r in 0..=c { let v = 0.5 * (b[r * n + c] + b[c * n + r]) + if r == c { 1e-10 } else { 0.0 }; if v != 0.0 { pt.push((r, c, v)); } } }
        let mut q = e.g.clone();
        let big = 1e4 * (1.0 + norm_inf(&e.g));
        q.resize(nv, big);
        let (mut t, mut rhs) = (vec![], vec![]);
        let mut map = vec![(0usize, 1.0f64); 0];
        let mut nz = 0;
        for pass in 0..2 {
            for i in 0..m {
                if elastic { // |J d + c| <= t (kesamaan) atau J d + c <= t
                    if pass == 0 { continue; }
                    let sides: &[f64] = if eq[i] { &[1.0, -1.0] } else { &[1.0] };
                    for &sg in sides { for k in 0..n { t.push((rhs.len(), k, sg * e.j[i * n + k])); } t.push((rhs.len(), n + i, -1.0)); rhs.push(-sg * e.c[i]); map.push((i, sg)); }
                } else if (pass == 0) == eq[i] { for k in 0..n { t.push((rhs.len(), k, e.j[i * n + k])); } rhs.push(-e.c[i]); map.push((i, 1.0)); }
            }
            if pass == 0 { nz = rhs.len(); }
        }
        let nc = rhs.len();
        let mut bm = vec![];
        for k in 0..n {
            if lo[k] > -1e20 { t.push((rhs.len(), k, -1.0)); rhs.push(x[k] - lo[k]); bm.push((k, -1.0)); }
            if hi[k] < 1e20 { t.push((rhs.len(), k, 1.0)); rhs.push(hi[k] - x[k]); bm.push((k, 1.0)); }
        }
        for i in 0..ne { t.push((rhs.len(), n + i, -1.0)); rhs.push(0.0); }
        let a = Csc::from_triplets(rhs.len(), nv, &t);
        let cones = [Cone::Zero(nz), Cone::Nonneg(rhs.len() - nz)];
        let s = ipm::solve(&ConicQp { p: &Csc::from_triplets(nv, nv, &pt), q: &q, a: &a, b: &rhs, cones: &cones }, &Settings { tol: 1e-10, max_iter: 100, ..Default::default() });
        if matches!(s.status, Status::Optimal) {
            let mut l = vec![0.0; m];
            for k in 0..nc { l[map[k].0] += map[k].1 * s.z[k]; }
            let mut zb = vec![0.0; n];
            for (k, (i, sg)) in bm.iter().enumerate() { zb[*i] += sg * s.z[nc + k]; }
            return Some((s.x[..n].to_vec(), l, zb));
        }
    }
    None
}

/// L-BFGS terproyeksi untuk min f(x), lo <= x <= hi. `ev` mengembalikan (f, gradien).
pub fn lbfgsb(ev: &dyn Fn(&[f64]) -> (f64, Vec<f64>), x0: &[f64], lo: &[f64], hi: &[f64], o: &Opts) -> Solution {
    const MEM: usize = 12;
    let n = x0.len();
    let mut x: Vec<f64> = (0..n).map(|i| x0[i].clamp(lo[i], hi[i])).collect();
    let (mut f, mut g) = ev(&x);
    let mut h: Vec<(Vec<f64>, Vec<f64>, f64)> = vec![];
    let pg = |x: &[f64], g: &[f64]| (0..n).fold(0.0f64, |a, i| a.max(((x[i] - g[i]).clamp(lo[i], hi[i]) - x[i]).abs()));
    let end = |st, x: Vec<f64>, f, r, it| Solution { status: st, x, f, mult: vec![], kkt: r, viol: 0.0, iters: it };
    for it in 0..o.max_iter * 20 {
        let r = pg(&x, &g);
        if !f.is_finite() { return end(Status::Numerical, x, f, r, it); }
        if r <= o.tol * (1.0 + f.abs()) { return end(Status::Optimal, x, f, r, it); }
        let free: Vec<bool> = (0..n).map(|i| !((x[i] <= lo[i] && g[i] > 0.0) || (x[i] >= hi[i] && g[i] < 0.0))).collect();
        let mut d: Vec<f64> = (0..n).map(|i| if free[i] { g[i] } else { 0.0 }).collect();
        let mut al = vec![0.0; h.len()];
        for (k, (s, y, rho)) in h.iter().enumerate().rev() { al[k] = rho * dot(s, &d); for i in 0..n { d[i] -= al[k] * y[i]; } }
        if let Some((s, y, _)) = h.last() { let c = dot(s, y) / dot(y, y); d.iter_mut().for_each(|v| *v *= c); }
        for (k, (s, y, rho)) in h.iter().enumerate() { let b = rho * dot(y, &d); for i in 0..n { d[i] += (al[k] - b) * s[i]; } }
        for i in 0..n { d[i] = if free[i] { -d[i] } else { 0.0 }; }
        if dot(&d, &g) >= -1e-300 { h.clear(); for i in 0..n { d[i] = if free[i] { -g[i] } else { 0.0 }; } }
        let mut a = if h.is_empty() { (1.0 / norm_inf(&d).max(1e-300)).min(1.0) } else { 1.0 };
        let mut hit = None;
        for _ in 0..60 {
            let y: Vec<f64> = (0..n).map(|i| (x[i] + a * d[i]).clamp(lo[i], hi[i])).collect();
            let dec: f64 = (0..n).map(|i| g[i] * (y[i] - x[i])).sum();
            let (v, gv) = ev(&y);
            if v.is_finite() && v <= f + 1e-4 * dec { hit = Some((y, v, gv)); break; }
            a *= 0.5;
        }
        let Some((y, v, gv)) = hit else { if !h.is_empty() { h.clear(); continue; } return end(if r < 1e-5 * (1.0 + f.abs()) { Status::Optimal } else { Status::Inaccurate }, x, f, r, it); };
        let s: Vec<f64> = (0..n).map(|i| y[i] - x[i]).collect();
        let q: Vec<f64> = (0..n).map(|i| gv[i] - g[i]).collect();
        let sy = dot(&s, &q);
        if sy > 1e-12 * dot(&q, &q).max(1e-300) { if h.len() == MEM { h.remove(0); } h.push((s, q, 1.0 / sy)); }
        x = y; f = v; g = gv;
    }
    let r = pg(&x, &g);
    end(Status::IterLimit, x, f, r, o.max_iter * 20)
}
