//! Optimasi bi-level.
//!
//! * `exact`    : level bawah LP/QP cembung -> KKT + branch-and-bound komplementaritas tanpa Big-M
//!                (presolve & aturan cabang dari crate `axiro-solver`) -> optimum global.
//! * `implicit` : level bawah QP cembung yang datanya bergantung nonlinear pada level atas
//!                (mis. hyperparameter `exp(lam) * sumsq(w)`) -> hypergradient lewat diferensiasi
//!                implisit KKT + BFGS terproyeksi multi-start -> optimum lokal.

use std::collections::HashMap;
use std::time::Instant;

use axiro_solver::complement::{presolve_complementarity, PairStatus};

use super::bnb::{self, Opts, Sol};
use super::dsl::{Section, Stmt};
use super::expr::{decl_info, Ctx, Lower, V, NOT_KKT};
use super::program::{Bilin, Lin, Pair, Program, Row, St, INF};
use crate::tensor::Tensor;

pub type Caps = HashMap<String, V>;
pub type Vals = Vec<(String, Tensor)>;

/// Ganti masalah level bawah dengan sistem KKT-nya di dalam `p`. Mengembalikan status awal pasangan.
pub fn add_kkt(p: &mut Program, low: &Lower) -> Result<Vec<PairStatus>, String> {
    if low.vars.iter().any(|&v| p.int[v]) {
        return Err("variabel integer di level bawah tidak didukung (KKT hanya berlaku untuk level bawah kontinu)".into());
    }
    let n0 = p.n();
    let mut is_low = vec![false; n0];
    low.vars.iter().for_each(|&v| is_low[v] = true);

    let mut rows = low.rows.clone();
    for &v in &low.vars {
        if p.lo[v] == p.hi[v] { rows.push(Row { e: Lin { t: vec![(v, 1.0)], c: -p.lo[v] }, eq: true }); continue; }
        if p.lo[v].is_finite() { rows.push(Row { e: Lin { t: vec![(v, -1.0)], c: p.lo[v] }, eq: false }); }
        if p.hi[v].is_finite() { rows.push(Row { e: Lin { t: vec![(v, 1.0)], c: -p.hi[v] }, eq: false }); }
    }

    // Kelayakan primal level bawah
    p.rows.extend(low.rows.iter().cloned());

    // Presolve AXIRO: hapus pasangan yang pasti tidak aktif berdasarkan batas interval
    let ineq: Vec<usize> = (0..rows.len()).filter(|&i| !rows[i].eq).collect();
    let ineq_rows: Vec<(&[(usize, f64)], f64)> = ineq.iter().map(|&i| (rows[i].e.t.as_slice(), rows[i].e.c)).collect();
    let stat = presolve_complementarity(&ineq_rows, &p.lo, &p.hi, 1e-7);

    // Pengali: lambda >= 0 untuk pertidaksamaan, nu bebas untuk kesamaan
    let lam: Vec<usize> = rows.iter().map(|r| p.add_var(if r.eq { -INF } else { 0.0 }, INF, false)).collect();
    for (k, &i) in ineq.iter().enumerate() { if stat[k] == PairStatus::DualZero { p.hi[lam[i]] = 0.0; } }

    // Stasioneritas
    let mut st: Vec<(Vec<(usize, f64)>, f64)> = vec![(Vec::new(), 0.0); n0];
    for &(j, c) in &low.obj.t { if is_low[j] { st[j].1 += c; } }
    for (w, e) in &low.quad {
        for &(j, a) in &e.t {
            if !is_low[j] { continue; }
            let s = 2.0 * w * a;
            st[j].0.extend(e.t.iter().map(|&(i, b)| (i, s * b)));
            st[j].1 += s * e.c;
        }
    }
    for (w, a, b) in &low.cross {
        for &(j, c) in &b.t { st[j].0.extend(a.t.iter().map(|&(i, x)| (i, w * c * x))); st[j].1 += w * c * a.c; }
    }
    for (i, r) in rows.iter().enumerate() {
        for &(j, a) in &r.e.t { if is_low[j] { st[j].0.push((lam[i], a)); } }
    }
    let mut stationary = Vec::new();
    for &j in &low.vars {
        let (t, c) = std::mem::take(&mut st[j]);
        stationary.push(Row { e: Lin::from_terms(t, c), eq: true });
    }

    // LP murni: batasi pengali lewat polihedron dual, lalu tambah potongan dualitas kuat (McCormick)
    if low.quad.is_empty() && low.cross.is_empty() && rows.len() <= 400 {
        tighten_duals(p, &rows, &lam, &stationary, &is_low);
        strong_duality(p, low, &rows, &lam, &is_low);
    }
    p.rows.extend(stationary);

    let mut pre = vec![PairStatus::Active; p.pairs.len()];
    for (k, &i) in ineq.iter().enumerate() {
        if stat[k] == PairStatus::DualZero { continue; } // lambda sudah dikunci 0
        p.pairs.push(Pair { p: rows[i].e.scale(-1.0), q: Lin::var(lam[i]) });
        pre.push(stat[k]);
    }
    Ok(pre)
}

/// Batas atas/bawah tiap pengali atas himpunan layak dual (valid untuk semua x).
fn tighten_duals(p: &mut Program, rows: &[Row], lam: &[usize], stationary: &[Row], is_low: &[bool]) {
    let base = lam[0];
    let m = lam.len();
    let mut d = Program::default();
    for &l in lam { d.add_var(p.lo[l], p.hi[l], false); }
    d.rows = stationary.iter().map(|r| Row { e: Lin { t: r.e.t.iter().map(|&(i, a)| (i - base, a)).collect(), c: r.e.c }, eq: true }).collect();
    let mut tries = 0;
    for k in 0..m {
        if d.hi[k] == d.lo[k] { continue; }
        let uses_x = rows[k].e.t.iter().any(|&(i, _)| !is_low[i]);
        if !uses_x { continue; }
        // Bila dua baris berlawanan arah di ruang y (mis. y >= 0 dan y <= cap), selalu ada pengali
        // optimal dengan salah satunya nol, jadi batas dihitung dengan pasangan lawannya dikunci 0.
        let mut hi = d.hi.clone();
        if !rows[k].eq {
            for j in 0..m { if j != k && !rows[j].eq && opposite(&rows[k].e, &rows[j].e, is_low) { hi[j] = 0.0; } }
        }
        for s in [-1.0, 1.0] {
            if s > 0.0 && !rows[k].eq { continue; }
            tries += 1;
            if tries > 400 { return; }
            d.obj = Lin { t: vec![(k, s)], c: 0.0 };
            let r = d.solve_relax(&d.lo, &hi, &[], 5.0);
            if r.st == St::Optimal {
                let v = r.x[k];
                let pad = 1e-6 * (1.0 + v.abs());
                if s < 0.0 { p.hi[lam[k]] = p.hi[lam[k]].min((v + pad).max(p.lo[lam[k]])); } else { p.lo[lam[k]] = p.lo[lam[k]].max(v - pad); }
            }
        }
    }
}

fn opposite(a: &Lin, b: &Lin, is_low: &[bool]) -> bool {
    let f = |e: &Lin| e.t.iter().copied().filter(|v| is_low[v.0]).collect::<Vec<_>>();
    let (a, b) = (f(a), f(b));
    if a.is_empty() || a.len() != b.len() || a.iter().zip(&b).any(|(p, q)| p.0 != q.0) { return false; }
    let r = b[0].1 / a[0].1;
    r < 0.0 && a.iter().zip(&b).all(|(p, q)| (q.1 - r * p.1).abs() <= 1e-12 * q.1.abs())
}

/// c'y = Σ λ_i h_i(x): kesamaan dualitas kuat; produk λ·x direlaksasi McCormick sebagai penguat batas.
fn strong_duality(p: &mut Program, low: &Lower, rows: &[Row], lam: &[usize], is_low: &[bool]) {
    let mut prods = Vec::new();
    let mut e = low.obj.clone();
    e.c = 0.0;
    e.t.retain(|&(i, _)| is_low[i]); // suku x murni sama di kedua sisi
    for (k, r) in rows.iter().enumerate() {
        if p.lo[lam[k]] == p.hi[lam[k]] { continue; }
        e = e.axpy(-r.e.c, &Lin::var(lam[k]));
        for &(i, a) in &r.e.t { if !is_low[i] { prods.push((i, lam[k], a)); } }
    }
    let fin = |v: usize| p.lo[v].is_finite() && p.hi[v].is_finite();
    if prods.len() > 2000 || !prods.iter().all(|&(i, l, _)| fin(i) && fin(l)) { return; }
    for (x, y, a) in prods {
        let c = [p.lo[x] * p.lo[y], p.lo[x] * p.hi[y], p.hi[x] * p.lo[y], p.hi[x] * p.hi[y]];
        let w = p.add_var(c.iter().copied().fold(INF, f64::min), c.iter().copied().fold(-INF, f64::max), false);
        p.bilins.push(Bilin { x, y, w, branch: false });
        e = e.axpy(-a, &Lin::var(w));
    }
    p.rows.push(Row { e, eq: true });
}

/// Ambil nilai variabel satu level dari vektor solusi.
pub fn values(ctx: &Ctx, s: &Section, z: &[f64]) -> Vals {
    s.vars.iter().map(|v| {
        let t = match &ctx.env[&v.name] {
            V::K(t) => t.clone(),
            V::A { r, c, d } => Tensor::from_vec(*r, *c, d.iter().map(|e| {
                let x = e.eval(z);
                if v.int { x.round() } else { x }
            }).collect()),
            V::W(_) => unreachable!(),
        };
        (v.name.clone(), t)
    }).collect()
}

pub fn fix(caps: &Caps, vals: &Vals) -> Caps {
    let mut c = caps.clone();
    for (n, t) in vals { c.insert(n.clone(), V::K(t.clone())); }
    c
}

/// Selesaikan satu level sebagai masalah biasa dengan level lain sudah konstan di `caps`.
pub fn solve_level(s: &Section, caps: &Caps, o: &Opts) -> Result<(Sol, Vals), String> {
    let mut c = Ctx::new(caps);
    c.declare(s, caps)?;
    let rows = c.stmts(s)?;
    let obj = c.objective(s)?;
    c.finalize(rows, obj, None)?;
    let r = bnb::solve(&c.p, &[], o)?;
    let v = if r.x.is_empty() { Vec::new() } else { values(&c, s, &r.x) };
    Ok((r, v))
}

pub fn exact(up: &Section, lo: &Section, caps: &Caps, o: &Opts) -> Result<(Sol, Vals), String> {
    let mut c = Ctx::new(caps);
    c.declare(up, caps)?;
    c.low_mode = true;
    c.declare(lo, caps)?;
    let lrows = c.stmts(lo)?;
    let lobj = c.objective(lo)?;
    c.low_mode = false;
    let urows = c.stmts(up)?;
    let uobj = c.objective(up)?;
    let low = c.finalize(urows, uobj, Some((lrows, lobj)))?.unwrap();
    let pre = add_kkt(&mut c.p, &low)?;
    let r = bnb::solve(&c.p, &pre, o)?;
    let mut v = Vec::new();
    if !r.x.is_empty() { v = values(&c, up, &r.x); v.extend(values(&c, lo, &r.x)); }
    Ok((r, v))
}

// ---------------------------------------------------------------------------------------------
// Hypergradient implisit
// ---------------------------------------------------------------------------------------------

struct Hyper<'a> { up: &'a Section, lo: &'a Section, caps: &'a Caps, shape: Vec<(String, usize, usize)>, solves: usize }

struct Inner { p: Program, ctx: Ctx, y: Vec<f64>, z: Vec<f64>, eq: Vec<Lin>, le: Vec<Lin> }

impl Hyper<'_> {
    fn vals(&self, x: &[f64]) -> Vals {
        let mut k = 0;
        self.shape.iter().map(|(n, r, c)| {
            let t = Tensor::from_vec(*r, *c, x[k..k + r * c].to_vec());
            k += r * c;
            (n.clone(), t)
        }).collect()
    }

    fn build(&self, x: &[f64]) -> Result<(Program, Ctx), String> {
        let caps = fix(self.caps, &self.vals(x));
        let mut c = Ctx::new(&caps);
        c.declare(self.lo, self.caps)?;
        let rows = c.stmts(self.lo)?;
        let obj = c.objective(self.lo)?;
        c.finalize(rows, obj, None)?;
        if c.p.is_discrete() || !c.p.socs.is_empty() {
            return Err("level bawah harus berupa LP/QP cembung dan kontinu untuk engine 'implicit'".into());
        }
        Ok((c.p.clone(), c))
    }

    fn inner(&mut self, x: &[f64]) -> Result<Option<Inner>, String> {
        let (p, ctx) = self.build(x)?;
        self.solves += 1;
        let s = p.solve_relax(&p.lo, &p.hi, &[], 60.0);
        if s.st != St::Optimal { return Ok(None); }
        let (eq, le) = p.std_rows(&p.lo, &p.hi, &[]).unwrap();
        Ok(Some(Inner { p, ctx, y: s.x, z: s.dual, eq, le }))
    }

    /// F(x, y) dengan y konstan
    fn upper_const(&self, x: &[f64], y: &Vals) -> Result<f64, String> {
        let mut c = Ctx::new(&fix(&fix(self.caps, &self.vals(x)), y));
        c.stmts(self.up)?;
        Ok(c.objective(self.up)?.c)
    }

    fn value(&mut self, x: &[f64]) -> Result<f64, String> {
        match self.inner(x)? {
            Some(i) => self.upper_const(x, &values(&i.ctx, self.lo, &i.y)),
            None => Ok(INF),
        }
    }

    fn grad(&mut self, x: &[f64]) -> Result<Option<(f64, Vec<f64>, Vals)>, String> {
        let Some(inn) = self.inner(x)? else { return Ok(None) };
        let yv = values(&inn.ctx, self.lo, &inn.y);
        let f = self.upper_const(x, &yv)?;
        // dF/dy (x konstan, y simbolik)
        let mut c = Ctx::new(&fix(self.caps, &self.vals(x)));
        c.declare(self.lo, self.caps)?;
        let ny0 = c.p.n();
        c.stmts(self.up)?;
        let obj = c.objective(self.up)?;
        let (_, gy) = c.value_grad(&obj, &inn.y[..ny0]);

        // Sistem adjoint pada himpunan aktif
        let n = inn.p.n();
        let act: Vec<usize> = (0..inn.le.len()).filter(|&k| inn.z[inn.eq.len() + k] > -inn.le[k].eval(&inn.y)).collect();
        let rows: Vec<&Lin> = inn.eq.iter().chain(act.iter().map(|&k| &inn.le[k])).collect();
        let m = rows.len();
        let sz = n + m;
        let mut k = vec![0.0; sz * sz];
        for (w, e) in &inn.p.quad { for &(i, a) in &e.t { for &(j, b) in &e.t { k[i * sz + j] += 2.0 * w * a * b; } } }
        for i in 0..n { k[i * sz + i] += 1e-10; }
        for (r, e) in rows.iter().enumerate() {
            for &(j, a) in &e.t { k[(n + r) * sz + j] = a; k[j * sz + n + r] = a; }
            k[(n + r) * sz + n + r] = -1e-10;
        }
        let mut v = vec![0.0; sz];
        v[..ny0].copy_from_slice(&gy[..ny0]);
        let ok = lu_solve(&mut k, &mut v);

        let resid = |p: &Program, eq: &[Lin], le: &[Lin]| -> Vec<f64> {
            let mut r = vec![0.0; sz];
            for &(i, a) in &p.obj.t { r[i] += a; }
            for (w, e) in &p.quad { let s = 2.0 * w * e.eval(&inn.y); for &(i, a) in &e.t { r[i] += s * a; } }
            let all = eq.iter().enumerate().chain(act.iter().map(|&k| (inn.eq.len() + k, &le[k])));
            for (q, (zi, e)) in all.enumerate() {
                for &(i, a) in &e.t { r[i] += inn.z[zi] * a; }
                r[n + q] = e.eval(&inn.y);
            }
            r
        };
        let mut g = vec![0.0; x.len()];
        for j in 0..x.len() {
            let h = 1e-5 * (1.0 + x[j].abs());
            let (mut a, mut b) = (x.to_vec(), x.to_vec());
            a[j] += h;
            b[j] -= h;
            let (pa, _) = self.build(&a)?;
            let (pb, _) = self.build(&b)?;
            let (ra, rb) = (pa.std_rows(&pa.lo, &pa.hi, &[]), pb.std_rows(&pb.lo, &pb.hi, &[]));
            let same = |r: &Option<(Vec<Lin>, Vec<Lin>)>| r.as_ref().map(|r| r.0.len() == inn.eq.len() && r.1.len() == inn.le.len()).unwrap_or(false);
            g[j] = if ok && same(&ra) && same(&rb) {
                let ((ea, la), (eb, lb)) = (ra.unwrap(), rb.unwrap());
                let (ua, ub) = (resid(&pa, &ea, &la), resid(&pb, &eb, &lb));
                let part = (self.upper_const(&a, &yv)? - self.upper_const(&b, &yv)?) / (2.0 * h);
                part - v.iter().zip(ua.iter().zip(&ub)).map(|(v, (p, q))| v * (p - q)).sum::<f64>() / (2.0 * h)
            } else {
                (self.value(&a)? - self.value(&b)?) / (2.0 * h)
            };
        }
        Ok(Some((f, g, yv)))
    }
}

/// Eliminasi Gauss dengan pivot parsial; solusi ditulis ke `b`.
fn lu_solve(a: &mut [f64], b: &mut [f64]) -> bool {
    let n = b.len();
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| a[i * n + c].abs().total_cmp(&a[j * n + c].abs())).unwrap();
        if a[p * n + c].abs() < 1e-14 { return false; }
        if p != c { for k in c..n { a.swap(c * n + k, p * n + k); } b.swap(c, p); }
        let (top, bot) = a.split_at_mut((c + 1) * n);
        let pr = &top[c * n..];
        for (i, row) in bot.chunks_exact_mut(n).enumerate() {
            let f = row[c] / pr[c];
            if f != 0.0 { for k in c..n { row[k] -= f * pr[k]; } b[c + 1 + i] -= f * b[c]; }
        }
    }
    for c in (0..n).rev() {
        let s: f64 = (c + 1..n).map(|k| a[c * n + k] * b[k]).sum();
        b[c] = (b[c] - s) / a[c * n + c];
    }
    b.iter().all(|v| v.is_finite())
}

pub fn implicit(up: &Section, lo: &Section, caps: &Caps, o: &Opts) -> Result<(Sol, Vals), String> {
    let t0 = Instant::now();
    if up.vars.iter().any(|v| v.int || v.semi) || lo.vars.iter().any(|v| v.int) {
        return Err("engine 'implicit' hanya untuk variabel kontinu".into());
    }
    if up.stmts.iter().any(|s| matches!(s, Stmt::Con { .. })) {
        return Err("bentuk ini memakai engine 'implicit', yang hanya menerima batas var (lo..hi) di level atas, bukan kendala".into());
    }
    let mut k = Ctx::new(caps);
    let (mut shape, mut l, mut h) = (Vec::new(), Vec::new(), Vec::new());
    for v in &up.vars {
        let (r, c, a, b) = decl_info(&mut k, v)?;
        shape.push((v.name.clone(), r, c));
        l.extend(a);
        h.extend(b);
    }
    let n = l.len();
    let mut hy = Hyper { up, lo, caps, shape, solves: 0 };
    let clamp = |x: &mut [f64]| for i in 0..n { x[i] = x[i].clamp(l[i], h[i]); };

    // Titik awal: tengah kotak + barisan Halton bila semua batas hingga
    let boxed = l.iter().chain(&h).all(|v| v.is_finite());
    const PR: [usize; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    let halton = |mut i: usize, b: usize| { let (mut f, mut r) = (1.0, 0.0); while i > 0 { f /= b as f64; r += f * (i % b) as f64; i /= b; } r };
    let mut starts: Vec<Vec<f64>> = vec![(0..n).map(|i| if l[i].is_finite() && h[i].is_finite() { 0.5 * (l[i] + h[i]) } else { 0.0f64.clamp(l[i], h[i]) }).collect()];
    if boxed { for s in 1..6 { starts.push((0..n).map(|i| l[i] + (h[i] - l[i]) * (halton(s + i / PR.len(), PR[i % PR.len()])).fract()).collect()); } }

    let mut best: (f64, Vec<f64>, Vals, f64) = (INF, vec![], vec![], INF);
    let mut iters = 0;
    for (si, s0) in starts.iter().enumerate() {
        if si > 0 && t0.elapsed().as_secs_f64() > o.time_limit { break; }
        let mut x = s0.clone();
        let Some((mut f, mut g, mut yv)) = hy.grad(&x)? else { continue };
        let mut hm = eye(n);
        let pg = |x: &[f64], g: &[f64]| (0..n).map(|i| ((x[i] - g[i]).clamp(l[i], h[i]) - x[i]).abs()).fold(0.0, f64::max);
        for _ in 0..100 {
            iters += 1;
            if pg(&x, &g) < 1e-7 * (1.0 + f.abs()) || t0.elapsed().as_secs_f64() > o.time_limit { break; }
            let free: Vec<bool> = (0..n).map(|i| !((x[i] <= l[i] && g[i] > 0.0) || (x[i] >= h[i] && g[i] < 0.0))).collect();
            let dir = |hm: &[f64]| -> Vec<f64> {
                (0..n).map(|i| if !free[i] { 0.0 } else { -(0..n).filter(|&j| free[j]).map(|j| hm[i * n + j] * g[j]).sum::<f64>() }).collect()
            };
            let mut d = dir(&hm);
            if d.iter().zip(&g).map(|(a, b)| a * b).sum::<f64>() >= -1e-16 { hm = eye(n); d = dir(&hm); }
            let mut a = 1.0;
            let mut hit = None;
            for _ in 0..30 {
                let mut y: Vec<f64> = x.iter().zip(&d).map(|(x, d)| x + a * d).collect();
                clamp(&mut y);
                let dec: f64 = (0..n).map(|i| g[i] * (y[i] - x[i])).sum();
                let v = hy.value(&y)?;
                if v <= f + 1e-4 * dec { hit = Some(y); break; }
                a *= 0.5;
            }
            let Some(y) = hit else { break };
            let Some((fy, gy, yy)) = hy.grad(&y)? else { break };
            let s: Vec<f64> = y.iter().zip(&x).map(|(a, b)| a - b).collect();
            let q: Vec<f64> = gy.iter().zip(&g).map(|(a, b)| a - b).collect();
            let sq: f64 = s.iter().zip(&q).map(|(a, b)| a * b).sum();
            if sq > 1e-14 { bfgs(&mut hm, &s, &q, sq); }
            let small = (f - fy).abs() <= 1e-13 * (1.0 + f.abs());
            x = y;
            f = fy;
            g = gy;
            yv = yy;
            if small { break; }
        }
        if f < best.0 { best = (f, x.clone(), yv, pg(&x, &g)); }
    }
    if best.1.is_empty() {
        return Ok((Sol { st: St::Infeasible, obj: INF, bound: -INF, x: vec![], nodes: iters }, vec![]));
    }
    let mut v = hy.vals(&best.1);
    v.extend(best.2);
    let st = if best.3 < 1e-3 * (1.0 + best.0.abs()) { St::LocalOptimal } else { St::Feasible };
    Ok((Sol { st, obj: best.0, bound: f64::NAN, x: best.1, nodes: iters }, v))
}

fn eye(n: usize) -> Vec<f64> { let mut m = vec![0.0; n * n]; for i in 0..n { m[i * n + i] = 1.0; } m }

fn bfgs(h: &mut [f64], s: &[f64], y: &[f64], sy: f64) {
    let n = s.len();
    let hy: Vec<f64> = (0..n).map(|i| (0..n).map(|j| h[i * n + j] * y[j]).sum()).collect();
    let yhy: f64 = y.iter().zip(&hy).map(|(a, b)| a * b).sum();
    for i in 0..n {
        for j in 0..n { h[i * n + j] += (1.0 + yhy / sy) * s[i] * s[j] / sy - (hy[i] * s[j] + s[i] * hy[j]) / sy; }
    }
}

pub fn solve(up: &Section, lo: &Section, caps: &Caps, o: &Opts, engine: &str) -> Result<(Sol, Vals, &'static str), String> {
    if engine != "implicit" {
        match exact(up, lo, caps, o) {
            Err(e) if e.starts_with(NOT_KKT) || e.contains(NOT_KKT) => {
                if engine == "exact" { return Err(e.replace(NOT_KKT, "")); }
            }
            r => return r.map(|(s, v)| (s, v, "bilevel-kkt-bnb")),
        }
    }
    implicit(up, lo, caps, o).map(|(s, v)| (s, v, "bilevel-implicit-bfgs")).map_err(|e| e.replace(NOT_KKT, ""))
}
