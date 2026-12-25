//! Bagian nonlinear mesin model: penyempitan batas (interval) dan pencarian lokal SQP.
//!
//! Pencarian lokal bekerja pada variabel asli saja; nilai antara (hasil kali, exp, sin, ...) dihitung maju
//! dan turunannya disapu mundur.

use axiro_solver::nlp::{sqp, Eval, Opts as SqpOpts};
use axiro_solver::Status;

use super::funs::Fun;
use super::program::{Def, Lin, Program, INF};

/// Hasil kali selang dengan aturan 0 * inf = 0.
fn times(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let m = |x: f64, y: f64| if x == 0.0 || y == 0.0 { 0.0 } else { x * y };
    let v = [m(a.0, b.0), m(a.0, b.1), m(a.1, b.0), m(a.1, b.1)];
    (v.iter().copied().fold(INF, f64::min), v.iter().copied().fold(-INF, f64::max))
}

fn cut(lo: &mut f64, hi: &mut f64, l: f64, h: f64, chg: &mut bool) -> bool {
    let pad = |v: f64| 1e-9 * (1.0 + v.abs());
    let w = (*hi - *lo).min(1e6).max(1e-6);
    if l.is_finite() && l - pad(l) > *lo + 1e-3 * w { *lo = l - pad(l); *chg = true; }
    if h.is_finite() && h + pad(h) < *hi - 1e-3 * w { *hi = h + pad(h); *chg = true; }
    *lo <= *hi + 1e-7 * (1.0 + lo.abs())
}

/// Persempit batas variabel dari kendala dan definisi nonlinear. `false` bila terbukti tak layak.
pub fn tighten(p: &Program, lo: &mut [f64], hi: &mut [f64], passes: usize) -> bool {
    for _ in 0..passes {
        let mut chg = false;
        for r in &p.rows {
            for sg in [1.0, -1.0] {
                if sg < 0.0 && !r.eq { continue; }
                // sg * e <= 0
                let (mut mn, mut inf, mut who) = (sg * r.e.c, 0, usize::MAX);
                for &(i, a) in &r.e.t { let a = sg * a; let v = if a > 0.0 { a * lo[i] } else { a * hi[i] }; if v == -INF || v.is_nan() { inf += 1; who = i; } else { mn += v; } }
                if inf == 0 && mn > 1e-6 * (1.0 + r.e.c.abs()) { return false; }
                if inf > 1 { continue; }
                for &(i, a) in &r.e.t {
                    if inf == 1 && i != who { continue; }
                    let a = sg * a;
                    let rest = if inf == 1 { mn } else { mn - if a > 0.0 { a * lo[i] } else { a * hi[i] } };
                    let mut v = -rest / a;
                    if p.int[i] { v = if a > 0.0 { (v + 1e-6).floor() } else { (v - 1e-6).ceil() }; }
                    let (l, h) = if a > 0.0 { (-INF, v) } else { (v, INF) };
                    if !cut(&mut lo[i], &mut hi[i], l, h, &mut chg) { return false; }
                }
            }
        }
        for b in &p.bilins {
            let (x, y) = ((lo[b.x], hi[b.x]), (lo[b.y], hi[b.y]));
            let w = if b.x == b.y { Fun::Pow(2.0).range(x.0, x.1) } else { times(x, y) };
            if !cut(&mut lo[b.w], &mut hi[b.w], w.0, w.1, &mut chg) { return false; }
            // x = w / y bila y tidak memuat nol
            for (u, v) in [(b.x, b.y), (b.y, b.x)] {
                if lo[v] > 1e-9 || hi[v] < -1e-9 { let q = times((lo[b.w], hi[b.w]), Fun::Pow(-1.0).range(lo[v], hi[v])); if b.x != b.y && !cut(&mut lo[u], &mut hi[u], q.0, q.1, &mut chg) { return false; } }
            }
            if b.x == b.y && hi[b.w].is_finite() { let r = hi[b.w].max(0.0).sqrt(); if !cut(&mut lo[b.x], &mut hi[b.x], -r, r, &mut chg) { return false; } }
        }
        for n in &p.nls {
            let d = n.f.domain();
            if !cut(&mut lo[n.x], &mut hi[n.x], d.0, d.1, &mut chg) { return false; }
            let r = n.f.range(lo[n.x], hi[n.x]);
            if !cut(&mut lo[n.t], &mut hi[n.t], r.0, r.1, &mut chg) { return false; }
            let (a, b) = (lo[n.t], hi[n.t]);
            let inv = match n.f {
                Fun::Exp => (if a > 0.0 { a.ln() } else { -INF }, if b > 0.0 { b.ln() } else { return false }),
                Fun::Log => (a.exp(), b.exp()),
                Fun::Sqrt => (a.max(0.0).powi(2), b * b),
                Fun::Tanh => (if a > -1.0 { a.atanh() } else { -INF }, if b < 1.0 { b.atanh() } else { INF }),
                Fun::SSq => { let r = |v: f64| if v.is_finite() { v.signum() * v.abs().sqrt() } else { v }; (r(a), r(b)) }
                Fun::Pow(q) if q > 0.0 && lo[n.x] >= 0.0 => (a.max(0.0).powf(1.0 / q), b.max(0.0).powf(1.0 / q)),
                Fun::Pow(q) if q < 0.0 && lo[n.x] > 0.0 => (if b.is_finite() { b.powf(1.0 / q) } else { 0.0 }, if a > 0.0 { a.powf(1.0 / q) } else { INF }),
                _ => (-INF, INF),
            };
            if !cut(&mut lo[n.x], &mut hi[n.x], inv.0, inv.1, &mut chg) { return false; }
        }
        if !chg { break; }
    }
    for i in 0..lo.len() { if lo[i] > hi[i] { let m = 0.5 * (lo[i] + hi[i]); lo[i] = m; hi[i] = m; } }
    true
}

/// Isi nilai antara dari variabel bebasnya.
pub fn forward(p: &Program, z: &mut [f64]) {
    for d in &p.defs { match d { Def::Lin(v, e) => z[*v] = e.eval(z), Def::Mul(w, x, y) => z[*w] = x.eval(z) * y.eval(z), Def::Fun(t, f, x) => z[*t] = f.eval(z[*x]) } }
}

/// Titik layak dan stasioner di sekitar `x0`: (nilai tujuan, titik lengkap).
pub fn local(p: &Program, x0: &[f64], lo: &[f64], hi: &[f64], iters: usize) -> Option<(f64, Vec<f64>)> {
    if !p.psd.is_empty() { return None; }
    let n = p.n();
    let mut def = vec![false; n];
    for d in &p.defs { def[match d { Def::Lin(v, _) | Def::Mul(v, ..) | Def::Fun(v, ..) => *v }] = true; }
    let free: Vec<usize> = (0..n).filter(|i| !def[*i]).collect();
    let twin = |r: &super::program::Row| r.eq && p.defs.iter().any(|d| matches!(d, Def::Lin(v, e) if r.e.coef(*v) == 1.0 && { let q = r.e.axpy(1.0, e).axpy(-1.0, &Lin::var(*v)); q.t.is_empty() && q.c.abs() < 1e-12 }));
    let mut z0 = x0.to_vec();
    let (mut l, mut h) = (lo.to_vec(), hi.to_vec());
    for i in 0..n { let v = if p.int[i] { x0[i].round() } else { x0[i] }; z0[i] = if v.is_finite() { v.clamp(l[i], h[i]) } else { 0f64.clamp(l[i], h[i]) }; if p.int[i] { l[i] = z0[i]; h[i] = z0[i]; } }
    forward(p, &mut z0);
    let (mut con, mut eq): (Vec<Lin>, Vec<bool>) = (vec![], vec![]);
    for r in &p.rows { if !twin(r) { con.push(r.e.clone()); eq.push(r.eq); } }
    for q in &p.pairs {
        let (a, b) = if q.p.eval(&z0).abs() <= q.q.eval(&z0).abs() { (&q.p, &q.q) } else { (&q.q, &q.p) };
        con.push(a.clone()); eq.push(true);
        con.push(b.scale(-1.0)); eq.push(false);
    }
    let nl = con.len();
    let nf = free.len();
    let m = nl + p.socs.len();
    eq.resize(m, false);
    if nf > 700 || m * nf > 4_000_000 { return None; }
    let sweep = |z: &[f64], g: &mut Vec<f64>| {
        for d in p.defs.iter().rev() {
            match d {
                Def::Lin(v, e) => { let s = std::mem::take(&mut g[*v]); if s != 0.0 { for &(i, a) in &e.t { g[i] += s * a; } } }
                Def::Mul(w, x, y) => { let s = std::mem::take(&mut g[*w]); if s != 0.0 { let (a, b) = (x.eval(z), y.eval(z)); for &(i, c) in &x.t { g[i] += s * b * c; } for &(i, c) in &y.t { g[i] += s * a * c; } } }
                Def::Fun(t, f, x) => { let s = std::mem::take(&mut g[*t]); if s != 0.0 { g[*x] += s * f.d(z[*x]); } }
            }
        }
    };
    let ev = |x: &[f64], der: bool| {
        let mut z = z0.clone();
        for (k, i) in free.iter().enumerate() { z[*i] = x[k]; }
        forward(p, &mut z);
        let mut e = Eval { f: p.eval_obj(&z), g: vec![], c: con.iter().map(|c| c.eval(&z)).chain(p.socs.iter().map(|s| { let v = s.e.eval(&z); v * v - s.t.eval(&z) })).collect(), j: vec![] };
        if e.f.is_nan() { e.f = INF; }
        for v in &mut e.c { if v.is_nan() { *v = INF; } }
        if der {
            let mut g = vec![0.0; n];
            for &(i, a) in &p.obj.t { g[i] += a; }
            for (w, q) in &p.quad { let v = 2.0 * w * q.eval(&z); for &(i, a) in &q.t { g[i] += v * a; } }
            sweep(&z, &mut g);
            e.g = free.iter().map(|i| g[*i]).collect();
            e.j = vec![0.0; m * nf];
            for k in 0..m {
                g.iter_mut().for_each(|v| *v = 0.0);
                if k < nl { for &(i, a) in &con[k].t { g[i] += a; } } else { let s = &p.socs[k - nl]; let v = 2.0 * s.e.eval(&z); for &(i, a) in &s.e.t { g[i] += v * a; } for &(i, a) in &s.t.t { g[i] -= a; } }
                sweep(&z, &mut g);
                for (q, i) in free.iter().enumerate() { e.j[k * nf + q] = g[*i]; }
            }
        }
        e
    };
    let pick = |v: &[f64]| free.iter().map(|i| v[*i]).collect::<Vec<_>>();
    let s = sqp(&ev, &eq, &pick(&z0), &pick(&l), &pick(&h), &SqpOpts { tol: 1e-8, max_iter: iters });
    if !matches!(s.status, Status::Optimal | Status::Inaccurate | Status::IterLimit) || !s.f.is_finite() { return None; }
    let mut z = z0.clone();
    for (k, i) in free.iter().enumerate() { z[*i] = s.x[k]; }
    forward(p, &mut z);
    if p.violation(&z) > 1e-6 { return None; }
    Some((p.eval_obj(&z), z))
}
