//! Simulasi loop tertutup, MPC linear dan nonlinear, dan kendali optimal nonlinear.
//!
//! Rujukan: Rawlings, Mayne & Diehl, *Model Predictive Control* (2017); Khalil, *Nonlinear Systems* (2002);
//! Åström & Wittenmark, *Adaptive Control* (1995).
use super::fuzzy::Fuzzy;
use super::lti::{self, add, blk, dlqr, sub, sym, z, Ss, R};
use super::sys::Sys;
use crate::linalg::{self as la, eye, mm};
use crate::symbolic::Code;
use crate::tensor::Tensor as M;
use axiro_solver::ipm::{self, Cone, ConicQp, Settings};
use axiro_solver::nlp::{sqp, Eval, Opts};
use axiro_solver::sparse::Csc;
use axiro_solver::Status;

/// Dinamika terkompilasi dengan Jacobiannya.
pub struct Dyn { pub f: Vec<Code>, pub h: Vec<Code>, fx: Vec<Code>, fu: Vec<Code>, pub n: usize, pub m: usize, pub ts: f64 }
impl Dyn {
    pub fn new(s: &Sys) -> R<Dyn> { Ok(Dyn { f: s.code(&s.f)?, h: s.code(&s.h)?, fx: s.code(&s.jac(&s.f, &s.x))?, fu: s.code(&s.jac(&s.f, &s.u))?, n: s.x.len(), m: s.u.len(), ts: s.ts }) }
    fn arg(&self, t: f64, x: &[f64], u: &[f64]) -> Vec<f64> { let mut a = x.to_vec(); a.extend(u); a.push(t); a }
    pub fn dx(&self, t: f64, x: &[f64], u: &[f64]) -> Vec<f64> { let a = self.arg(t, x, u); self.f.iter().map(|c| c.eval(&a)).collect() }
    pub fn out(&self, t: f64, x: &[f64], u: &[f64]) -> Vec<f64> { let a = self.arg(t, x, u); self.h.iter().map(|c| c.eval(&a)).collect() }
    /// Satu langkah (RK4 dengan `sub` bagian, atau peta diskret).
    pub fn step(&self, t: f64, x: &[f64], u: &[f64], dt: f64, sub: usize) -> Vec<f64> {
        if self.ts > 0.0 { return self.dx(t, x, u); }
        let h = dt / sub as f64;
        let mut x = x.to_vec();
        for k in 0..sub {
            let t = t + k as f64 * h;
            let ax = |a: f64, k: &[f64]| x.iter().zip(k).map(|(x, k)| x + a * k).collect::<Vec<_>>();
            let k1 = self.dx(t, &x, u);
            let k2 = self.dx(t + h / 2.0, &ax(h / 2.0, &k1), u);
            let k3 = self.dx(t + h / 2.0, &ax(h / 2.0, &k2), u);
            let k4 = self.dx(t + h, &ax(h, &k3), u);
            for i in 0..x.len() { x[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]); }
        }
        x
    }
    /// Langkah beserta turunannya terhadap x dan u.
    pub fn sens(&self, t: f64, x: &[f64], u: &[f64], dt: f64, sub: usize) -> (Vec<f64>, M, M) {
        let (n, m) = (self.n, self.m);
        let j = |t: f64, x: &[f64]| { let a = self.arg(t, x, u); (M::from_vec(n, n, self.fx.iter().map(|c| c.eval(&a)).collect()), M::from_vec(n, m, self.fu.iter().map(|c| c.eval(&a)).collect())) };
        if self.ts > 0.0 { let (a, b) = j(t, x); return (self.dx(t, x, u), a, b); }
        let h = dt / sub as f64;
        let mut x = x.to_vec();
        let (mut a, mut b) = (eye(n), z(n, m));
        for k in 0..sub {
            let t = t + k as f64 * h;
            let mut ks: Vec<(Vec<f64>, M, M)> = vec![];
            for (c, tt) in [(0.0, 0.0), (h / 2.0, h / 2.0), (h / 2.0, h / 2.0), (h, h)] {
                let (xx, aa, bb) = match ks.last() { None => (x.clone(), a.clone(), b.clone()), Some(q) => (x.iter().zip(&q.0).map(|(x, k)| x + c * k).collect(), la::axpby(&a, 1.0, &q.1, c), la::axpby(&b, 1.0, &q.2, c)) };
                let (ja, jb) = j(t + tt, &xx);
                ks.push((self.dx(t + tt, &xx, u), mm(&ja, &aa), add(&mm(&ja, &bb), &jb)));
            }
            for (q, w) in ks.iter().zip([1.0, 2.0, 2.0, 1.0]) { let w = h / 6.0 * w; for i in 0..n { x[i] += w * q.0[i]; } a = la::axpby(&a, 1.0, &q.1, w); b = la::axpby(&b, 1.0, &q.2, w); }
        }
        (x, a, b)
    }
}

/// Batas dan bobot MPC; vektor kosong = tidak dibatasi.
#[derive(Clone, Debug, Default)]
pub struct Limits { pub umin: Vec<f64>, pub umax: Vec<f64>, pub dumax: Vec<f64>, pub ymin: Vec<f64>, pub ymax: Vec<f64>, pub xmin: Vec<f64>, pub xmax: Vec<f64>, pub soft: f64, pub xend: Vec<f64> }

#[derive(Clone, Debug)]
pub struct Mpc { pub g: Ss, pub q: M, pub r: M, pub qf: M, pub n: usize, pub lim: Limits, /** bobot pada keluaran, bukan keadaan */ pub on_y: bool }
impl Mpc {
    pub fn new(g: Ss, q: M, r: M, qf: Option<M>, n: usize, lim: Limits, on_y: bool) -> R<Mpc> {
        if g.ts == 0.0 { return Err("MPC butuh model diskret; berikan \"Ts\" atau pakai c2d".into()); }
        let k = if on_y { g.p() } else { g.n() };
        if q.rows != k || q.cols != k { return Err(format!("Q harus {}x{}", k, k)); }
        if r.rows != g.m() || r.cols != g.m() { return Err(format!("R harus {}x{}", g.m(), g.m())); }
        let qx = if on_y { mm(&lti::t(&g.c), &mm(&q, &g.c)) } else { q.clone() };
        // Bobot akhir dari Riccati menjamin kestabilan ketika batas tidak aktif
        let qf = match qf { Some(m) => m, None => dlqr(&g.a, &g.b, &add(&qx, &lti::sc(&eye(g.n()), 1e-9 * (1.0 + lti::maxabs(&qx)))), &r).map(|k| k.1).unwrap_or(qx) };
        if qf.rows != g.n() { return Err(format!("Qf harus {}x{}", g.n(), g.n())); }
        let ck = |v: &Vec<f64>, k: usize, s: &str| if v.is_empty() || v.len() == k { Ok(()) } else { Err(format!("{} butuh {} nilai, bukan {}", s, k, v.len())) };
        for (v, k, s) in [(&lim.umin, g.m(), "u_min"), (&lim.umax, g.m(), "u_max"), (&lim.dumax, g.m(), "du_max"), (&lim.ymin, g.p(), "y_min"), (&lim.ymax, g.p(), "y_max"), (&lim.xmin, g.n(), "x_min"), (&lim.xmax, g.n(), "x_max")] { ck(v, k, s)?; }
        Ok(Mpc { g, q, r, qf, n, lim, on_y })
    }
    /// Keadaan dan masukan tunak untuk sasaran keluaran `r`.
    pub fn target(&self, r: &[f64]) -> R<(Vec<f64>, Vec<f64>)> {
        let (n, m, p) = (self.g.n(), self.g.m(), self.g.p());
        if r.is_empty() || r.iter().all(|v| *v == 0.0) { return Ok((vec![0.0; n], vec![0.0; m])); }
        if r.len() == n && r.len() != p { return Ok((r.to_vec(), vec![0.0; m])); }
        if r.len() != p { return Err(format!("sasaran punya {} nilai, seharusnya {} keluaran", r.len(), p)); }
        let k = blk(&[&[&sub(&self.g.a, &eye(n)), &self.g.b], &[&self.g.c, &self.g.d]]);
        let s = mm(&la::pinv(&k)?, &blk(&[&[&z(n, 1)], &[&M::from_vec(p, 1, r.to_vec())]]));
        Ok((s.data[..n].to_vec(), s.data[n..].to_vec()))
    }
    /// Barisan masukan optimal; baris = langkah.
    pub fn plan(&self, x0: &[f64], r: &[f64], last: &[f64]) -> R<(M, f64)> {
        let (n, m, p, nn) = (self.g.n(), self.g.m(), self.g.p(), self.n);
        if x0.len() != n { return Err(format!("x punya {} nilai, seharusnya {}", x0.len(), n)); }
        let (xs, us) = self.target(r)?;
        // variabel: x1..xN, u0..uN-1, e (kelonggaran batas keadaan)
        let l = &self.lim;
        let state = !(l.ymin.is_empty() && l.ymax.is_empty() && l.xmin.is_empty() && l.xmax.is_empty());
        let ne = if l.soft > 0.0 && state { 1 } else { 0 };
        let nv = nn * (n + m) + ne;
        let (xi, ui) = (|k: usize, i: usize| (k - 1) * n + i, |k: usize, i: usize| nn * n + k * m + i);
        let (mut pt, mut q) = (vec![], vec![0.0; nv]);
        let qx = if self.on_y { mm(&lti::t(&self.g.c), &mm(&self.q, &self.g.c)) } else { self.q.clone() };
        for k in 1..=nn { let w = sym(if k == nn { &self.qf } else { &qx }); for i in 0..n { for j in 0..n { let v = w.data[i * n + j]; if i <= j && v != 0.0 { pt.push((xi(k, i), xi(k, j), 2.0 * v)); } q[xi(k, i)] -= 2.0 * v * xs[j]; } } }
        let rs = sym(&self.r);
        for k in 0..nn { for i in 0..m { for j in 0..m { let v = rs.data[i * m + j]; if i <= j && v != 0.0 { pt.push((ui(k, i), ui(k, j), 2.0 * v)); } q[ui(k, i)] -= 2.0 * v * us[j]; } } }
        if ne > 0 { pt.push((nv - 1, nv - 1, 1e-6)); q[nv - 1] = l.soft; }
        let (mut a, mut b): (Vec<(usize, usize, f64)>, Vec<f64>) = (vec![], vec![]);
        for k in 0..nn { for i in 0..n {
            let r = b.len();
            a.push((r, xi(k + 1, i), 1.0));
            let mut c = 0.0;
            for j in 0..n { let v = self.g.a.data[i * n + j]; if v != 0.0 { if k == 0 { c += v * x0[j]; } else { a.push((r, xi(k, j), -v)); } } }
            for j in 0..m { let v = self.g.b.data[i * m + j]; if v != 0.0 { a.push((r, ui(k, j), -v)); } }
            b.push(c);
        } }
        let neq = b.len();
        // a'z <= b
        let mut le = |t: Vec<(usize, f64)>, v: f64, soft: bool| if v.is_finite() { let r = b.len(); for (j, c) in t { a.push((r, j, c)); } if soft && ne > 0 { a.push((r, nv - 1, -1.0)); } b.push(v); };
        for k in 0..nn { for i in 0..m {
            if let Some(v) = l.umax.get(i) { le(vec![(ui(k, i), 1.0)], *v, false); }
            if let Some(v) = l.umin.get(i) { le(vec![(ui(k, i), -1.0)], -v, false); }
            if let Some(v) = l.dumax.get(i) { let prev = last.get(i).copied().unwrap_or(0.0); for s in [1.0, -1.0] { if k == 0 { le(vec![(ui(0, i), s)], v + s * prev, false); } else { le(vec![(ui(k, i), s), (ui(k - 1, i), -s)], *v, false); } } }
        } }
        for k in 1..=nn {
            for i in 0..n { if let Some(v) = l.xmax.get(i) { le(vec![(xi(k, i), 1.0)], *v, true); } if let Some(v) = l.xmin.get(i) { le(vec![(xi(k, i), -1.0)], -v, true); } }
            for i in 0..p { let row = |s: f64| (0..n).map(|j| (xi(k, j), s * self.g.c.data[i * n + j])).filter(|v| v.1 != 0.0).collect::<Vec<_>>(); if let Some(v) = l.ymax.get(i) { le(row(1.0), *v, true); } if let Some(v) = l.ymin.get(i) { le(row(-1.0), -v, true); } }
        }
        if ne > 0 { le(vec![(nv - 1, -1.0)], 0.0, false); }
        let nr = b.len();
        let s = ipm::solve(&ConicQp { p: &Csc::from_triplets(nv, nv, &pt), q: &q, a: &Csc::from_triplets(nr, nv, &a), b: &b, cones: &[Cone::Zero(neq), Cone::Nonneg(nr - neq)] }, &Settings { tol: 1e-8, ..Default::default() });
        match s.status {
            Status::Optimal => {}
            Status::Infeasible => return Err("MPC tidak layak pada keadaan ini: batas x atau y tidak dapat dipenuhi. Tambahkan \"soft\", 1e4 agar batas itu boleh dilanggar sedikit".into()),
            st => return Err(format!("MPC gagal ({:?})", st)),
        }
        let mut u = s.x[nn * n..nn * (n + m)].to_vec();
        for (k, v) in u.iter_mut().enumerate() { let i = k % m; if let Some(h) = l.umax.get(i) { *v = v.min(*h); } if let Some(h) = l.umin.get(i) { *v = v.max(*h); } }
        Ok((M::from_vec(nn, m, u), s.obj))
    }
}

/// Kendali optimal nonlinear: min sum (x-xr)'Q(x-xr) + (u-ur)'R(u-ur) + akhir, lewat tembakan tunggal dan SQP.
pub struct Nmpc { pub d: Dyn, pub q: M, pub r: M, pub qf: M, pub n: usize, pub dt: f64, pub sub: usize, pub lim: Limits }
pub struct Traj { pub x: M, pub u: M, pub cost: f64, /** kendala terpenuhi */ pub ok: bool, /** syarat optimal terpenuhi */ pub best: bool }
impl Nmpc {
    /// iLQR dengan batas masukan (Li & Todorov 2004; Tassa, Mansard & Todorov 2014); batas keadaan dan keadaan
    /// akhir lewat Lagrangian diperluas. Hasil: (u, biaya, pelanggaran, selesai).
    fn riccati(&self, t0: f64, x0: &[f64], xr: &[f64], ur: &[f64], g: &[f64], lo: &[f64], hi: &[f64], iters: usize) -> Option<(Vec<f64>, f64, f64, bool)> {
        let (n, m, nn) = (self.d.n, self.d.m, self.n);
        let l = &self.lim;
        let (q, r, qf) = (sym(&self.q), sym(&self.r), sym(&self.qf));
        // Kendala tiap langkah: (keadaan, tanda, batas); di langkah akhir ditambah kesamaan
        let path: Vec<(usize, f64, f64)> = l.xmax.iter().enumerate().map(|(i, b)| (i, 1.0, *b)).chain(l.xmin.iter().enumerate().map(|(i, b)| (i, -1.0, *b))).filter(|c| c.2.is_finite()).collect();
        let (np, ne) = (path.len(), l.xend.len());
        let nc = np * nn + ne;
        let (mut lam, mut rho) = (vec![0.0; nc], if nc > 0 { 10.0 } else { 0.0 });
        let val = |xs: &[f64], k: usize, j: usize| { let c = &path[j]; c.1 * (xs[k * n + c.0] - c.2) };
        let viol = |xs: &[f64]| { let mut w = 0.0f64; for k in 1..=nn { for j in 0..np { w = w.max(val(xs, k, j)); } } for i in 0..ne { w = w.max((xs[nn * n + i] - l.xend[i]).abs()); } w };
        let form = |w: &M, e: &[f64]| (0..e.len()).map(|i| e[i] * (0..e.len()).map(|j| w.data[i * e.len() + j] * e[j]).sum::<f64>()).sum::<f64>();
        let cost = |xs: &[f64], u: &[f64]| { let mut f = 0.0; for k in 0..nn { f += form(&r, &(0..m).map(|i| u[k * m + i] - ur[i]).collect::<Vec<_>>()); f += form(if k + 1 == nn { &qf } else { &q }, &(0..n).map(|i| xs[(k + 1) * n + i] - xr[i]).collect::<Vec<_>>()); } f };
        let aug = |xs: &[f64], u: &[f64], lam: &[f64], rho: f64| { let mut f = cost(xs, u); if nc > 0 { for k in 1..=nn { for j in 0..np { let y = lam[(k - 1) * np + j]; f += ((y + rho * val(xs, k, j)).max(0.0).powi(2) - y * y) / (2.0 * rho); } } for i in 0..ne { let c = xs[nn * n + i] - l.xend[i]; f += lam[np * nn + i] * c + 0.5 * rho * c * c; } } if f.is_finite() { f } else { f64::INFINITY } };
        let mut u: Vec<f64> = g.iter().enumerate().map(|(k, v)| v.clamp(lo[k], hi[k])).collect();
        let mut xs = x0.to_vec();
        for k in 0..nn { let x = self.d.step(t0 + k as f64 * self.dt, &xs[k * n..], &u[k * m..(k + 1) * m], self.dt, self.sub); xs.extend(x); }
        let mut f = aug(&xs, &u, &lam, rho);
        if !f.is_finite() { return None; }
        let mut done = false;
        let mut left = iters.max(20) * if nc > 0 { 4 } else { 1 };
        for _ in 0..30 {
            let mut reg = 0.0f64;
            done = false;
            let mut fresh = true;
            let mut ab: Vec<(M, M)> = vec![];
            while left > 0 {
                left -= 1;
                if fresh { ab = (0..nn).map(|k| { let s = self.d.sens(t0 + k as f64 * self.dt, &xs[k * n..(k + 1) * n], &u[k * m..(k + 1) * m], self.dt, self.sub); (s.1, s.2) }).collect(); fresh = false; }
                // Sapuan mundur
                let (mut vx, mut vxx) = (vec![0.0; n], z(n, n));
                let (mut kf, mut kk) = (vec![0.0; nn * m], vec![z(m, n); nn]);
                let (mut bad, mut dv, mut size) = (false, 0.0, 0.0f64);
                for k in (0..nn).rev() {
                    let w = if k + 1 == nn { &qf } else { &q };
                    for i in 0..n { for j in 0..n { vx[i] += 2.0 * w.data[i * n + j] * (xs[(k + 1) * n + j] - xr[j]); vxx.data[i * n + j] += 2.0 * w.data[i * n + j]; } }
                    for j in 0..np { let y = lam[k * np + j] + rho * val(&xs, k + 1, j); if y > 0.0 { let i = path[j].0; vx[i] += path[j].1 * y; vxx.data[i * n + i] += rho; } }
                    if k + 1 == nn { for i in 0..ne { vx[i] += lam[np * nn + i] + rho * (xs[nn * n + i] - l.xend[i]); vxx.data[i * n + i] += rho; } }
                    let (a, b) = &ab[k];
                    let (at, bt) = (lti::t(a), lti::t(b));
                    let v = M::from_vec(n, 1, vx.clone());
                    let qx = mm(&at, &v).data;
                    let mut qu = mm(&bt, &v).data;
                    for i in 0..m { for j in 0..m { qu[i] += 2.0 * r.data[i * m + j] * (u[k * m + j] - ur[j]); } }
                    let va = mm(&vxx, a);
                    let qxx = mm(&at, &va);
                    let qux = mm(&bt, &va);
                    let mut quu = mm(&bt, &mm(&vxx, b));
                    for i in 0..m * m { quu.data[i] += 2.0 * r.data[i]; }
                    let mut h = quu.clone();
                    for i in 0..m { h.data[i * m + i] += reg; }
                    // QP kotak: Newton terproyeksi
                    let (dl, dh): (Vec<f64>, Vec<f64>) = (0..m).map(|i| (lo[k * m + i] - u[k * m + i], hi[k * m + i] - u[k * m + i])).unzip();
                    let mut d = vec![0.0; m];
                    let mut free = vec![true; m];
                    let grad = |d: &[f64]| (0..m).map(|i| qu[i] + (0..m).map(|j| h.data[i * m + j] * d[j]).sum::<f64>()).collect::<Vec<_>>();
                    let obj = |d: &[f64]| (0..m).map(|i| d[i] * (qu[i] + 0.5 * (0..m).map(|j| h.data[i * m + j] * d[j]).sum::<f64>())).sum::<f64>();
                    let mut hf = None;
                    for _ in 0..30 {
                        let g = grad(&d);
                        let fr: Vec<bool> = (0..m).map(|i| !((d[i] <= dl[i] && g[i] > 0.0) || (d[i] >= dh[i] && g[i] < 0.0))).collect();
                        let id: Vec<usize> = (0..m).filter(|i| fr[*i]).collect();
                        free = fr;
                        if id.is_empty() { hf = None; break; }
                        let s = M::from_vec(id.len(), id.len(), id.iter().flat_map(|i| id.iter().map(|j| h.data[i * m + j]).collect::<Vec<_>>()).collect());
                        if la::chol(&s).is_err() { bad = true; break; }
                        let Ok(inv) = la::solve(&s, &eye(id.len())) else { bad = true; break };
                        let p: Vec<f64> = (0..id.len()).map(|a| -(0..id.len()).map(|b| inv.data[a * id.len() + b] * g[id[b]]).sum::<f64>()).collect();
                        hf = Some((id.clone(), inv));
                        if p.iter().all(|v| v.abs() < 1e-12) { break; }
                        let (o0, mut al, mut moved) = (obj(&d), 1.0, false);
                        while al > 1e-8 { let mut e = d.clone(); for (a, i) in id.iter().enumerate() { e[*i] = (d[*i] + al * p[a]).clamp(dl[*i], dh[*i]); } if obj(&e) < o0 { d = e; moved = true; break; } al *= 0.5; }
                        if !moved { break; }
                    }
                    if bad { break; }
                    let _ = &free;
                    if let Some((id, inv)) = &hf { let c = id.len(); for a in 0..c { for j in 0..n { kk[k].data[id[a] * n + j] = -(0..c).map(|b| inv.data[a * c + b] * qux.data[id[b] * n + j]).sum::<f64>(); } } }
                    let (kt, dm) = (lti::t(&kk[k]), M::from_vec(m, 1, d.clone()));
                    let quud = mm(&quu, &dm).data;
                    dv += (0..m).map(|i| d[i] * (qu[i] + 0.5 * quud[i])).sum::<f64>();
                    let t = M::from_vec(m, 1, (0..m).map(|i| quud[i] + qu[i]).collect());
                    let (g1, g2) = (mm(&kt, &t).data, mm(&lti::t(&qux), &dm).data);
                    vx = (0..n).map(|i| qx[i] + g1[i] + g2[i]).collect();
                    let (m1, m2, m3) = (mm(&kt, &mm(&quu, &kk[k])), mm(&kt, &qux), mm(&lti::t(&qux), &kk[k]));
                    vxx = sym(&M::from_vec(n, n, (0..n * n).map(|i| qxx.data[i] + m1.data[i] + m2.data[i] + m3.data[i]).collect()));
                    for i in 0..m { kf[k * m + i] = d[i]; size = size.max(d[i].abs() / (1.0 + u[k * m + i].abs())); }
                }
                if bad { reg = (reg * 5.0).max(1e-6); if reg > 1e12 { break; } continue; }
                if size < 1e-7 && reg < 1e-3 { done = true; break; }
                // Sapuan maju
                let (mut al, mut ok) = (1.0, false);
                while al > 1e-6 {
                    let (mut x1, mut u1) = (x0.to_vec(), vec![0.0; nn * m]);
                    for k in 0..nn {
                        for i in 0..m { u1[k * m + i] = (u[k * m + i] + al * kf[k * m + i] + (0..n).map(|j| kk[k].data[i * n + j] * (x1[k * n + j] - xs[k * n + j])).sum::<f64>()).clamp(lo[k * m + i], hi[k * m + i]); }
                        let x = self.d.step(t0 + k as f64 * self.dt, &x1[k * n..], &u1[k * m..(k + 1) * m], self.dt, self.sub);
                        x1.extend(x);
                    }
                    let f1 = aug(&x1, &u1, &lam, rho);
                    if f1 <= f + 1e-4 * al * dv && f1 < f { let small = f - f1 < 1e-11 * (1.0 + f.abs()); xs = x1; u = u1; f = f1; ok = true; fresh = true; if small && reg < 1e-3 { done = true; } break; }
                    al *= 0.5;
                }
                if done { break; }
                if ok { reg = if al > 0.4 { if reg > 1e-6 { reg / 5.0 } else { 0.0 } } else { reg }; }
                else { if dv.abs() < 1e-9 * (1.0 + f.abs()) { done = true; break; } reg = (reg * 5.0).max(1e-6); if reg > 1e12 { break; } }
            }
            let w = viol(&xs);
            if nc == 0 || w < 1e-7 || left == 0 { break; }
            for k in 1..=nn { for j in 0..np { let y = &mut lam[(k - 1) * np + j]; *y = (*y + rho * val(&xs, k, j)).max(0.0); } }
            for i in 0..ne { lam[np * nn + i] += rho * (xs[nn * n + i] - l.xend[i]); }
            rho = (rho * 4.0).min(1e7);
            f = aug(&xs, &u, &lam, rho);
        }
        let w = viol(&xs);
        let c = cost(&xs, &u);
        Some((u, c, w, done))
    }
    pub fn plan(&self, t0: f64, x0: &[f64], xr: &[f64], ur: &[f64], last: Option<&[f64]>, guess: Option<&[f64]>, iters: usize) -> R<Traj> {
        let (n, m, nn) = (self.d.n, self.d.m, self.n);
        if x0.len() != n || xr.len() != n { return Err(format!("x0 dan sasaran harus berisi {} nilai", n)); }
        let l = &self.lim;
        let (lo, hi): (Vec<f64>, Vec<f64>) = (0..nn * m).map(|k| (l.umin.get(k % m).copied().unwrap_or(-1e20), l.umax.get(k % m).copied().unwrap_or(1e20))).unzip();
        let roll = |u: &[f64]| { let mut x = x0.to_vec(); let mut o = x.clone(); for k in 0..nn { x = self.d.step(t0 + k as f64 * self.dt, &x, &u[k * m..(k + 1) * m], self.dt, self.sub); o.extend(&x); } o };
        let quad = |w: &M, e: &[f64]| (0..e.len()).map(|i| e[i] * (0..e.len()).map(|j| w.data[i * e.len() + j] * e[j]).sum::<f64>()).sum::<f64>();
        let path = [(&l.xmax, 1.0), (&l.xmin, -1.0)];
        let np: usize = path.iter().map(|p| p.0.len()).sum::<usize>() * nn;
        let nd = if l.dumax.is_empty() { 0 } else { 2 * m * nn };
        let nt = l.xend.len();
        let mut eq = vec![false; np + nd];
        eq.extend(vec![true; nt]);
        let ev = |u: &[f64], der: bool| {
            let xs = roll(u);
            let mut e = Eval { f: 0.0, g: vec![], c: vec![], j: vec![] };
            for k in 0..=nn { let d: Vec<f64> = (0..n).map(|i| xs[k * n + i] - xr[i]).collect(); if k > 0 { e.f += quad(if k == nn { &self.qf } else { &self.q }, &d); } }
            for k in 0..nn { let d: Vec<f64> = (0..m).map(|i| u[k * m + i] - ur[i]).collect(); e.f += quad(&self.r, &d); }
            for k in 1..=nn { for (b, s) in path { for i in 0..b.len() { e.c.push(s * (xs[k * n + i] - b[i])); } } }
            if nd > 0 { for k in 0..nn { for i in 0..m { let p = if k > 0 { u[(k - 1) * m + i] } else { last.map(|l| l[i]).unwrap_or(u[i]) }; let d = u[k * m + i] - p; e.c.push(d - l.dumax[i]); e.c.push(-d - l.dumax[i]); } } }
            for i in 0..nt { e.c.push(xs[nn * n + i] - l.xend[i]); }
            if !e.f.is_finite() { e.f = f64::INFINITY; }
            if der {
                let nu = nn * m;
                let mut jx = vec![z(n, nu)];
                let mut s = z(n, nu);
                for k in 0..nn {
                    let (_, a, b) = self.d.sens(t0 + k as f64 * self.dt, &xs[k * n..(k + 1) * n], &u[k * m..(k + 1) * m], self.dt, self.sub);
                    s = mm(&a, &s);
                    for i in 0..n { for j in 0..m { s.data[i * nu + k * m + j] += b.data[i * m + j]; } }
                    jx.push(s.clone());
                }
                e.g = vec![0.0; nu];
                for k in 1..=nn { let w = sym(if k == nn { &self.qf } else { &self.q }); let d = M::from_vec(n, 1, (0..n).map(|i| xs[k * n + i] - xr[i]).collect()); let g = mm(&lti::t(&jx[k]), &mm(&w, &d)); for i in 0..nu { e.g[i] += 2.0 * g.data[i]; } }
                let rs = sym(&self.r);
                for k in 0..nn { for i in 0..m { e.g[k * m + i] += 2.0 * (0..m).map(|j| rs.data[i * m + j] * (u[k * m + j] - ur[j])).sum::<f64>(); } }
                for k in 1..=nn { for (b, s) in path { for i in 0..b.len() { e.j.extend(jx[k].data[i * nu..(i + 1) * nu].iter().map(|v| s * v)); } } }
                if nd > 0 { for k in 0..nn { for i in 0..m { for s in [1.0, -1.0] { let mut r = vec![0.0; nu]; r[k * m + i] += s; if k > 0 { r[(k - 1) * m + i] -= s; } else if last.is_none() { r[i] = 0.0; } e.j.extend(r); } } } }
                for i in 0..nt { e.j.extend(&jx[nn].data[i * nu..(i + 1) * nu]); }
            }
            e
        };
        let g: Vec<f64> = guess.map(|g| g.to_vec()).unwrap_or_else(|| (0..nn * m).map(|k| ur[k % m]).collect());
        // Umpan balik di sepanjang lintasan membuat sistem yang tak stabil tetap terhitung dengan baik
        if nd == 0 {
            if let Some((u, f, viol, done)) = self.riccati(t0, x0, xr, ur, &g, &lo, &hi, iters) { if viol < 1e-6 && done { return Ok(Traj { x: M::from_vec(nn + 1, n, roll(&u)), u: M::from_vec(nn, m, u), cost: f, ok: true, best: true }); } }
        }
        let s = sqp(&ev, &eq, &g, &lo, &hi, &Opts { tol: 1e-7, max_iter: iters });
        if !s.f.is_finite() { return Err("kendali optimal: lintasan awal tidak terdefinisi; beri tebakan masukan lain atau perpendek langkah".into()); }
        Ok(Traj { x: M::from_vec(nn + 1, n, roll(&s.x)), u: M::from_vec(nn, m, s.x), cost: s.f, ok: s.viol < 1e-5, best: s.viol < 1e-5 && s.kkt < 1e-3 })
    }
}

pub struct Pid { pub kp: f64, pub ki: f64, pub kd: f64, pub tf: f64, pub lo: f64, pub hi: f64 }

/// Kendali yang bisa dipakai di `simulate_closed`.
pub enum Ctl {
    /// u = us - K (x - xs)
    State(M),
    /// Kendali dinamis dengan masukan e = r - y
    Dynamic(Ss, Vec<f64>),
    Mpc(Mpc, Vec<f64>),
    Nmpc(Nmpc, Option<Vec<f64>>),
    Pid(Vec<Pid>, Vec<(f64, f64, f64)>),
    /// Rumus u dari x, r, dan t
    Law(Vec<Code>),
    /// Fuzzy dengan masukan e dan de
    Fuzzy(Fuzzy, Vec<f64>, f64, f64, f64),
    /// Adaptif acuan model: u = Kx x + Kr r
    Mrac { am: M, bm: M, gam: f64, pb: M, xm: Vec<f64>, kx: M, kr: M },
    /// Pengali umpan balik terjadwal menurut satu keadaan
    Schedule(usize, Vec<(f64, M)>),
    Net(super::ident::Net),
}

pub struct Out { pub t: Vec<f64>, pub x: Vec<f64>, pub y: Vec<f64>, pub u: Vec<f64> }
pub struct Plan<'a> { pub x0: Vec<f64>, pub r: &'a dyn Fn(f64) -> Vec<f64>, pub d: Option<&'a dyn Fn(f64) -> Vec<f64>>, pub tend: f64, pub dt: f64, pub xs: Vec<f64>, pub us: Vec<f64>, pub lim: Limits }

pub fn closed(d: &Dyn, c: &mut Ctl, p: &Plan) -> R<Out> {
    let (n, m) = (d.n, d.m);
    if p.x0.len() != n { return Err(format!("x0 punya {} nilai, seharusnya {}", p.x0.len(), n)); }
    let dt = if d.ts > 0.0 { d.ts } else { p.dt };
    if !(dt > 0.0 && p.tend > 0.0) || p.tend / dt > 5e6 { return Err("waktu simulasi atau langkah tidak wajar".into()); }
    let steps = (p.tend / dt).round() as usize;
    let mut x = p.x0.clone();
    let mut o = Out { t: vec![], x: vec![], y: vec![], u: vec![] };
    let mut last = p.us.clone();
    let mut nu = m;
    if let Some(f) = p.d { nu = m - f(0.0).len(); }
    last.resize(nu, 0.0);
    for k in 0..=steps {
        let t = k as f64 * dt;
        let w = p.d.map(|f| f(t)).unwrap_or_default();
        let full = |u: &[f64]| { let mut v = u.to_vec(); v.extend(&w); v };
        let y = d.out(t, &x, &full(&last));
        let r = (p.r)(t);
        let e = |y: &[f64]| -> R<Vec<f64>> { if r.len() != y.len() && !r.is_empty() { return Err(format!("acuan punya {} nilai, seharusnya {} keluaran", r.len(), y.len())); } Ok(y.iter().enumerate().map(|(i, y)| r.get(i).unwrap_or(&0.0) - y).collect()) };
        let mut u: Vec<f64> = match c {
            Ctl::State(kk) => { if kk.cols != n { return Err(format!("K punya {} kolom, seharusnya {} keadaan", kk.cols, n)); } (0..kk.rows).map(|i| p.us.get(i).unwrap_or(&0.0) - (0..n).map(|j| kk.data[i * n + j] * (x[j] - p.xs.get(j).unwrap_or(&0.0))).sum::<f64>()).collect() }
            Ctl::Dynamic(g, s) => {
                let e = M::from_vec(y.len(), 1, e(&y)?);
                if g.m() != e.rows { return Err(format!("pengendali punya {} masukan, seharusnya {} keluaran sistem", g.m(), e.rows)); }
                let sv = M::from_vec(s.len(), 1, s.clone());
                let u = add(&mm(&g.c, &sv), &mm(&g.d, &e));
                *s = add(&mm(&g.a, &sv), &mm(&g.b, &e)).data.into();
                u.data.iter().enumerate().map(|(i, u)| u + p.us.get(i).unwrap_or(&0.0)).collect()
            }
            Ctl::Mpc(q, l) => { let u = q.plan(&x, &r, l)?.0.data[..nu].to_vec(); *l = u.clone(); u }
            Ctl::Nmpc(q, g) => {
                let mut xr = if r.len() == n { r.clone() } else { p.xs.clone() };
                if xr.is_empty() { xr = vec![0.0; n]; }
                if xr.len() != n { return Err(format!("sasaran NMPC harus {} keadaan: isi \"r\" atau \"xs\"", n)); }
                let tr = q.plan(t, &x, &xr, &p.us, Some(&last), g.as_deref(), 40)?;
                // Geser rencana satu langkah sebagai tebakan berikutnya
                let mut s = tr.u.data[m..].to_vec();
                s.extend(&tr.u.data[tr.u.data.len() - m..]);
                let u = tr.u.data[..m].to_vec();
                *g = Some(s);
                u
            }
            Ctl::Pid(g, s) => { let e = e(&y)?; if e.len() != g.len() { return Err(format!("{} PID untuk {} keluaran", g.len(), e.len())); } g.iter().zip(s).zip(e).map(|((g, s), e)| pid(g, s, e, dt, k == 0)).collect() }
            Ctl::Law(f) => { let mut a = x.clone(); a.extend(&r); a.push(t); f.iter().map(|c| c.eval(&a)).collect() }
            Ctl::Fuzzy(f, s, ke, kd, ku) => { let e = e(&y)?; let de: Vec<f64> = e.iter().enumerate().map(|(i, e)| if k == 0 { 0.0 } else { (e - s[i]) / dt }).collect(); let v: Vec<f64> = e.iter().map(|v| v * *ke).chain(de.iter().map(|v| v * *kd)).collect(); *s = e; f.eval(&v[..f.inputs.len().min(v.len())])?.iter().enumerate().map(|(i, u)| u * *ku + p.us.get(i).unwrap_or(&0.0)).collect() }
            Ctl::Mrac { am, bm, gam, pb, xm, kx, kr } => {
                let q = r.len();
                if bm.cols != q { return Err(format!("acuan harus berisi {} nilai", bm.cols)); }
                let (xv, rv) = (M::from_vec(n, 1, x.clone()), M::from_vec(q, 1, r.clone()));
                let u = add(&mm(kx, &xv), &mm(kr, &rv)).data;
                // e = x - xm;  dKx = -gam B'P e x'
                let ev = M::from_vec(n, 1, x.iter().zip(&*xm).map(|(a, b)| a - b).collect());
                let g = mm(&lti::t(pb), &ev);
                *kx = la::axpby(kx, 1.0, &mm(&g, &lti::t(&xv)), -*gam * dt);
                *kr = la::axpby(kr, 1.0, &mm(&g, &lti::t(&rv)), -*gam * dt);
                let gm = Ss { a: am.clone(), b: bm.clone(), c: eye(n), d: z(n, q), ts: 0.0 }.c2d(dt, "zoh")?;
                *xm = add(&mm(&gm.a, &M::from_vec(n, 1, xm.clone())), &mm(&gm.b, &rv)).data.into();
                u.into()
            }
            Ctl::Schedule(i, tab) => {
                let v = x[*i];
                let j = tab.iter().position(|q| q.0 >= v).unwrap_or(tab.len() - 1);
                let kk = if j == 0 || tab[j].0 <= v { tab[j].1.clone() } else { let (a, b) = (&tab[j - 1], &tab[j]); let s = (v - a.0) / (b.0 - a.0); la::axpby(&a.1, 1.0 - s, &b.1, s) };
                (0..kk.rows).map(|i| p.us.get(i).unwrap_or(&0.0) - (0..n).map(|j| kk.data[i * n + j] * (x[j] - p.xs.get(j).unwrap_or(&0.0))).sum::<f64>()).collect()
            }
            Ctl::Net(f) => { let mut a = x.clone(); a.extend(&r); f.eval(&a)? }
        };
        if u.len() != nu { return Err(format!("pengendali memberi {} masukan, sistem butuh {}", u.len(), nu)); }
        for i in 0..nu {
            if let Some(q) = p.lim.dumax.get(i) { u[i] = u[i].clamp(last[i] - q, last[i] + q); }
            if let Some(h) = p.lim.umax.get(i) { u[i] = u[i].min(*h); }
            if let Some(h) = p.lim.umin.get(i) { u[i] = u[i].max(*h); }
        }
        let v = full(&u);
        o.t.push(t); o.x.extend(&x); o.y.extend(d.out(t, &x, &v)); o.u.extend(&u);
        last = u;
        if k < steps { x = d.step(t, &x, &v, dt, 8); }
        if x.iter().any(|v| !v.is_finite() || v.abs() > 1e12) { return Err(format!("simulasi meledak pada t = {:.4}; loop tertutup tidak stabil", t)); }
    }
    Ok(o)
}

/// PID dengan turunan tersaring dan anti-windup.
pub fn pid(g: &Pid, s: &mut (f64, f64, f64), e: f64, dt: f64, first: bool) -> f64 {
    let (i, e0, d0) = *s;
    let d = if first { 0.0 } else { let a = g.tf / (g.tf + dt); a * d0 + (1.0 - a) * (e - e0) / dt };
    let raw = g.kp * e + g.ki * (i + e * dt) + g.kd * d;
    let u = raw.clamp(g.lo, g.hi);
    *s = (if raw == u || (raw - u) * e < 0.0 { i + e * dt } else { i }, e, d);
    u
}
