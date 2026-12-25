//! Primal-dual hybrid gradient dengan langkah adaptif, perataan, dan mulai-ulang untuk LP besar.
//!
//! Rujukan: Chambolle & Pock, J. Math. Imaging Vis. 40 (2011); Pock & Chambolle, ICCV (2011);
//! Applegate dkk., "Practical large-scale linear programming using PDHG", NeurIPS (2021).

use crate::sparse::{dot, norm_inf, Csc};
use crate::{Problem, Status, INF};
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
pub struct Opts { pub tol: f64, pub max_iter: usize, pub time_limit: f64 }
impl Default for Opts { fn default() -> Self { Opts { tol: 1e-6, max_iter: 2_000_000, time_limit: INF } } }
pub struct Solution { pub status: Status, pub obj: f64, pub obj_dual: f64, pub x: Vec<f64>, pub y: Vec<f64>, pub iters: usize, pub res_primal: f64, pub res_dual: f64 }

/// y = M' x untuk M tersusun per kolom; tiap keluaran mandiri sehingga mudah diparalelkan.
fn mult(m: &Csc, x: &[f64], y: &mut [f64]) {
    let f = |c: usize| { let mut t = 0.0; for k in m.p[c]..m.p[c + 1] { t += m.x[k] * x[m.i[k]]; } t };
    #[cfg(feature = "parallel")]
    if m.nnz() > 200_000 {
        use rayon::prelude::*;
        y.par_iter_mut().with_min_len(1024).enumerate().for_each(|(c, v)| *v = f(c));
        return;
    }
    for (c, v) in y.iter_mut().enumerate() { *v = f(c); }
}

struct Err { p: f64, d: f64, g: f64, po: f64, du: f64 }
impl Err { fn max(&self) -> f64 { self.p.max(self.d).max(self.g) } }

/// L(x, y) = c'x + y'(A x - b),  y >= 0 pada baris <=.
pub fn solve(pr: &Problem, o: &Opts) -> Solution {
    let t0 = Instant::now();
    let (n, m) = (pr.n(), pr.m());
    // Penyekalaan: beberapa putaran Ruiz lalu satu putaran Pock-Chambolle
    let mut a = pr.a.clone();
    let (mut dc, mut dr) = (vec![1.0; n], vec![1.0; m]);
    for it in 0..11 {
        let (mut nc, mut nr) = (vec![0.0f64; n], vec![0.0f64; m]);
        for j in 0..n { for (i, v) in a.col(j) { let v = v.abs(); if it < 10 { nc[j] = nc[j].max(v); nr[i] = nr[i].max(v); } else { nc[j] += v; nr[i] += v; } } }
        let g = |v: &f64| if *v > 0.0 { 1.0 / v.sqrt() } else { 1.0 };
        let (nc, nr): (Vec<f64>, Vec<f64>) = (nc.iter().map(g).collect(), nr.iter().map(g).collect());
        for j in 0..n { for k in a.p[j]..a.p[j + 1] { a.x[k] *= nc[j] * nr[a.i[k]]; } dc[j] *= nc[j]; }
        for i in 0..m { dr[i] *= nr[i]; }
    }
    let at = a.transpose(); // kolom = baris A
    let c: Vec<f64> = (0..n).map(|j| pr.c[j] * dc[j]).collect();
    let b: Vec<f64> = (0..m).map(|i| pr.b[i] * dr[i]).collect();
    let (lo, hi): (Vec<f64>, Vec<f64>) = (0..n).map(|j| (pr.lo[j] / dc[j], pr.hi[j] / dc[j])).unzip();

    let (nb, nc) = (norm_inf(&pr.b), norm_inf(&pr.c));
    let kkt = |x: &[f64], y: &[f64], ax: &[f64], aty: &[f64]| -> Err {
        let mut p = 0.0f64;
        for i in 0..m { let r = (ax[i] - b[i]) / dr[i]; p = p.max(if pr.eq[i] { r.abs() } else { r }); }
        let (mut d, mut du) = (0.0f64, -dot(&b, y));
        for j in 0..n {
            let r = c[j] + aty[j];
            if r > 0.0 { if lo[j] > -1e20 { du += r * lo[j]; } else { d = d.max(r / dc[j]); } } else if hi[j] < 1e20 { du += r * hi[j]; } else { d = d.max(-r / dc[j]); }
        }
        let po = dot(&c, x);
        Err { p: p / (1.0 + nb), d: d / (1.0 + nc), g: (po - du).abs() / (1.0 + po.abs() + du.abs()), po, du }
    };

    let mut x: Vec<f64> = (0..n).map(|j| 0.0f64.clamp(lo[j], hi[j])).collect();
    let mut y = vec![0.0; m];
    let (mut ax, mut aty) = (vec![0.0; m], vec![0.0; n]);
    mult(&at, &x, &mut ax);
    let n2 = |v: &[f64]| dot(v, v).sqrt();
    let mut omega = if n2(&c) > 1e-12 && n2(&b) > 1e-12 { n2(&c) / n2(&b) } else { 1.0 };
    let mut eta = 1.0 / a.x.iter().fold(1e-12f64, |m, v| m.max(v.abs()));
    // Jumlah berbobot sejak mulai-ulang terakhir
    let (mut sx, mut sy, mut sax, mut saty, mut sw) = (vec![0.0; n], vec![0.0; m], vec![0.0; m], vec![0.0; n], 0.0);
    let (mut x0, mut y0) = (x.clone(), y.clone());
    let (mut e_restart, mut e_last) = (INF, INF);
    let mut since = 0usize;
    let (mut xn, mut yn, mut axn, mut atyn) = (vec![0.0; n], vec![0.0; m], vec![0.0; m], vec![0.0; n]);
    let mut k = 0usize;
    let mut best: Option<(f64, Vec<f64>, Vec<f64>, Err)> = None;
    let mut status = Status::IterLimit;
    while k < o.max_iter {
        k += 1;
        // Satu langkah PDHG dengan ukuran langkah adaptif
        loop {
            let (tau, sig) = (eta / omega, eta * omega);
            for j in 0..n { xn[j] = (x[j] - tau * (c[j] + aty[j])).clamp(lo[j], hi[j]); }
            mult(&at, &xn, &mut axn);
            for i in 0..m { let v = y[i] + sig * (2.0 * axn[i] - ax[i] - b[i]); yn[i] = if pr.eq[i] { v } else { v.max(0.0) }; }
            mult(&a, &yn, &mut atyn);
            let (mut dx, mut dy, mut cr) = (0.0, 0.0, 0.0);
            for j in 0..n { let d = xn[j] - x[j]; dx += d * d; cr += d * (atyn[j] - aty[j]); }
            for i in 0..m { let d = yn[i] - y[i]; dy += d * d; }
            let lim = if cr.abs() > 0.0 { (omega * dx + dy / omega) / (2.0 * cr.abs()) } else { INF };
            let kf = (k + 1) as f64;
            let next = ((1.0 - kf.powf(-0.3)) * lim).min((1.0 + kf.powf(-0.6)) * eta);
            let ok = eta <= lim;
            if ok {
                sw += eta;
                for j in 0..n { sx[j] += eta * xn[j]; saty[j] += eta * atyn[j]; }
                for i in 0..m { sy[i] += eta * yn[i]; sax[i] += eta * axn[i]; }
                std::mem::swap(&mut x, &mut xn); std::mem::swap(&mut y, &mut yn); std::mem::swap(&mut ax, &mut axn); std::mem::swap(&mut aty, &mut atyn);
            }
            eta = next.max(1e-14);
            if ok { break; }
        }
        since += 1;
        if k % 64 != 0 { continue; }
        // --- periksa titik sekarang dan rata-ratanya ---
        let cur = kkt(&x, &y, &ax, &aty);
        let av = |v: &[f64]| v.iter().map(|q| q / sw).collect::<Vec<_>>();
        let (mx, my, max, maty) = (av(&sx), av(&sy), av(&sax), av(&saty));
        let avg = kkt(&mx, &my, &max, &maty);
        let use_avg = avg.max() < cur.max();
        let e = cur.max().min(avg.max());
        if best.as_ref().map_or(true, |b| e < b.0) { best = Some(if use_avg { (e, mx.clone(), my.clone(), avg) } else { (e, x.clone(), y.clone(), cur) }); }
        if e <= o.tol { status = Status::Optimal; break; }
        if t0.elapsed().as_secs_f64() > o.time_limit { status = Status::TimeLimit; break; }
        // --- mulai ulang ---
        if e <= 0.2 * e_restart || (e <= 0.8 * e_restart && e > e_last) || since as f64 >= 0.36 * k as f64 {
            if use_avg { x = mx; y = my; ax = max; aty = maty; }
            let (dx, dy) = (x.iter().zip(&x0).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt(), y.iter().zip(&y0).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt());
            if dx > 1e-10 && dy > 1e-10 { omega = (0.5 * (dy / dx).ln() + 0.5 * omega.ln()).exp().clamp(1e-8, 1e8); }
            x0.copy_from_slice(&x); y0.copy_from_slice(&y);
            for v in [&mut sx, &mut sy, &mut sax, &mut saty] { v.iter_mut().for_each(|q| *q = 0.0); }
            sw = 0.0; since = 0; e_restart = e; e_last = INF;
        } else { e_last = e; }
    }
    let (_, x, y, e) = best.unwrap_or((INF, x, y, Err { p: INF, d: INF, g: INF, po: f64::NAN, du: f64::NAN }));
    Solution { status, obj: e.po, obj_dual: e.du, x: x.iter().zip(&dc).map(|(v, d)| v * d).collect(), y: y.iter().zip(&dr).map(|(v, d)| v * d).collect(), iters: k, res_primal: e.p, res_dual: e.d }
}
