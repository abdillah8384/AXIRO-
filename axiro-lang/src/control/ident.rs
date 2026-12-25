//! Identifikasi sistem, penaksiran keadaan, jaringan saraf, dan belajar dari data.
//!
//! Rujukan: Ljung, *System Identification* (1999); Van Overschee & De Moor, Automatica 30 (1994);
//! Julier & Uhlmann (2004); Marquardt (1963); Bradtke, Ydstie & Barto, ACC (1994) untuk iterasi kebijakan LQR.
use super::lti::{add, blk, cut, sc, sub, sym, t, z, Ss, R};
use super::run::Dyn;
use crate::linalg::{self as la, eye, mm, solve};
use crate::tensor::Tensor as M;

pub fn fit(y: &[f64], e: &[f64]) -> f64 { let m = y.iter().sum::<f64>() / y.len() as f64; let a: f64 = y.iter().zip(e).map(|(y, e)| (y - e).powi(2)).sum(); let b: f64 = y.iter().map(|y| (y - m).powi(2)).sum(); 100.0 * (1.0 - (a / b.max(1e-300)).sqrt()) }
fn lsq(a: &M, b: &M) -> R<M> { let (q, r) = la::qr(a); if (0..a.cols).any(|i| r.data[i * r.cols + i].abs() < 1e-12 * r.data[0].abs()) { return Ok(mm(&la::pinv(a)?, b)); } solve(&r, &mm(&t(&q), b)) }

/// A(q) y = B(q) u + C(q) e. `nk` = tundaan masukan. Hasil: (a, b, c, simpangan residu)
pub fn armax(y: &[f64], u: &M, na: usize, nb: usize, nc: usize, nk: usize) -> R<(Vec<f64>, M, Vec<f64>, f64)> {
    let (nn, m) = (y.len(), u.cols);
    if u.rows != nn { return Err("jumlah sampel y dan u harus sama".into()); }
    let s = na.max(nb + nk).max(nc);
    let np = na + nb * m + nc;
    if nn < s + 2 * np { return Err(format!("data terlalu sedikit: {} sampel untuk {} parameter", nn, np)); }
    let mut e = vec![0.0; nn];
    let mut th = z(np, 1);
    // Orde panjang ARX dulu bila ada bagian C
    if nc > 0 { let k = (3 * s).max(10).min(nn / (4 * (1 + m))); let (a, b, _, _) = armax(y, u, k, k, 0, nk)?; e = resid(y, u, &a, &b, &[], nk); }
    let mut sd = f64::INFINITY;
    for it in 0..if nc > 0 { 60 } else { 1 } {
        let mut f = z(nn - s, np);
        for k in s..nn { let r = (k - s) * np; for i in 0..na { f.data[r + i] = -y[k - 1 - i]; } for j in 0..m { for i in 0..nb { f.data[r + na + j * nb + i] = u.data[(k - nk - i) * m + j]; } } for i in 0..nc { f.data[r + na + nb * m + i] = e[k - 1 - i]; } }
        let q = lsq(&f, &M::from_vec(nn - s, 1, y[s..].to_vec()))?;
        let split = |q: &M| (q.data[..na].to_vec(), M::from_vec(m, nb, q.data[na..na + nb * m].to_vec()), q.data[na + nb * m..].to_vec());
        let (a, b, c) = split(&q);
        let en = resid(y, u, &a, &b, &c, nk);
        let v = (en[s..].iter().map(|v| v * v).sum::<f64>() / (nn - s) as f64).sqrt();
        if !v.is_finite() || (it > 3 && v >= sd * (1.0 - 1e-9)) { break; }
        sd = v; e = en; th = q;
    }
    Ok((th.data[..na].to_vec(), M::from_vec(m, nb, th.data[na..na + nb * m].to_vec()), th.data[na + nb * m..].to_vec(), sd))
}
fn resid(y: &[f64], u: &M, a: &[f64], b: &M, c: &[f64], nk: usize) -> Vec<f64> {
    let m = u.cols;
    let mut e = vec![0.0; y.len()];
    for k in a.len().max(b.cols + nk).max(c.len())..y.len() { e[k] = y[k] + a.iter().enumerate().map(|(i, a)| a * y[k - 1 - i]).sum::<f64>() - (0..m).flat_map(|j| (0..b.cols).map(move |i| (i, j))).map(|(i, j)| b.data[j * b.cols + i] * u.data[(k - nk - i) * m + j]).sum::<f64>() - c.iter().enumerate().map(|(i, c)| c * e[k - 1 - i]).sum::<f64>(); }
    e
}
/// Model ARX/ARMAX sebagai sistem keadaan (keluaran tunggal, masukan boleh banyak).
pub fn arx_ss(a: &[f64], b: &M, nk: usize, ts: f64) -> Ss {
    // Bentuk teramati: y(k) = -a y + b u
    let (m, n) = (b.rows, a.len().max(b.cols + nk).max(1));
    let (mut am, mut bm, mut c, mut d) = (z(n, n), z(n, m), z(1, n), z(1, m));
    let ai = |i: usize| a.get(i).copied().unwrap_or(0.0);
    let bi = |j: usize, i: usize| if i >= nk && i - nk < b.cols { b.data[j * b.cols + i - nk] } else { 0.0 };
    for i in 0..n { am.data[i * n] = -ai(i); if i + 1 < n { am.data[i * n + i + 1] = 1.0; } for j in 0..m { bm.data[i * m + j] = bi(j, i + 1) - ai(i) * bi(j, 0); } }
    c.data[0] = 1.0;
    for j in 0..m { d.data[j] = bi(j, 0); }
    Ss { a: am, b: bm, c, d, ts }
}

/// Subruang (keluarga N4SID/MOESP) untuk MIMO. Hasil: model, nilai singular, keadaan awal.
pub fn subspace(y: &M, u: &M, n: usize, ts: f64, feed: bool) -> R<(Ss, Vec<f64>, Vec<f64>)> {
    let (nn, p, m) = (y.rows, y.cols, u.cols);
    if u.rows != nn { return Err("jumlah sampel y dan u harus sama".into()); }
    let i = (2 * n).max(8).min(nn / (4 * (p + m)).max(1)).max(n + 1);
    let cols = nn + 1 - 2 * i.min(nn / 2);
    if nn < 2 * i + 2 * i * (m + p) { return Err(format!("data terlalu sedikit untuk orde {}: butuh sekitar {} sampel", n, 2 * i + 2 * i * (m + p))); }
    let hank = |d: &M, from: usize| { let w = d.cols; let mut h = z(i * w, cols); for r in 0..i { for c in 0..cols { for k in 0..w { h.data[(r * w + k) * cols + c] = d.data[(from + r + c) * w + k]; } } } h };
    let (up, uf, yp, yf) = (hank(u, 0), hank(u, i), hank(y, 0), hank(y, i));
    let s = 1.0 / (cols as f64).sqrt();
    // LQ dari [Uf; Up; Yp; Yf]
    let all = sc(&blk(&[&[&uf], &[&up], &[&yp], &[&yf]]), s);
    let (_, r) = la::qr(&t(&all));
    let l = t(&r);
    let (a, b) = (i * m, i * (m + p));
    let tot = a + b;
    // Yf | Wp setelah Uf dibuang
    let l32 = cut(&l, tot, tot + i * p, a, tot);
    let (uu, sv, _) = la::svd(&l32)?;
    if sv.len() < n || !(sv[n - 1] > 1e-12 * sv[0]) { return Err(format!("data hanya mendukung orde lebih kecil dari {}", n)); }
    let mut g = cut(&uu, 0, i * p, 0, n);
    for r in 0..i * p { for c in 0..n { g.data[r * n + c] *= sv[c].sqrt(); } }
    let c = cut(&g, 0, p, 0, n);
    let am = lsq(&cut(&g, 0, (i - 1) * p, 0, n), &cut(&g, p, i * p, 0, n))?;
    // B, D, x0 dari kuadrat terkecil pada simulasi
    let q = n + n * m + if feed { p * m } else { 0 };
    let mut f = z(nn * p, q);
    let mut pw = eye(n);
    let mut st: Vec<M> = vec![z(n, n); m]; // sum A^(k-1-j) u_j(j) sebagai pemetaan dari kolom B
    for k in 0..nn {
        let cx = mm(&c, &pw);
        for r in 0..p {
            let row = (k * p + r) * q;
            f.data[row..row + n].copy_from_slice(&cx.data[r * n..(r + 1) * n]);
            for j in 0..m { let v = mm(&c, &st[j]); for e in 0..n { f.data[row + n + j * n + e] = v.data[r * n + e]; } if feed { f.data[row + n + n * m + r * m + j] = u.data[k * m + j]; } }
        }
        pw = mm(&am, &pw);
        for j in 0..m { let mut v = mm(&am, &st[j]); for e in 0..n { v.data[e * n + e] += u.data[k * m + j]; } st[j] = v; }
    }
    let th = lsq(&f, &M::from_vec(nn * p, 1, y.data.clone().into()))?;
    let mut bm = z(n, m);
    for j in 0..m { for e in 0..n { bm.data[e * m + j] = th.data[n + j * n + e]; } }
    let d = if feed { M::from_vec(p, m, th.data[n + n * m..].to_vec()) } else { z(p, m) };
    Ok((Ss { a: am, b: bm, c, d, ts }, sv, th.data[..n].to_vec()))
}

/// Levenberg-Marquardt: res(theta) -> residu.
pub fn lm(res: &dyn Fn(&[f64]) -> Option<Vec<f64>>, x0: &[f64], iters: usize) -> R<(Vec<f64>, f64, Vec<f64>)> {
    let n = x0.len();
    let mut x = x0.to_vec();
    let mut r = res(&x).ok_or("model tidak terdefinisi pada tebakan awal")?;
    let ss = |r: &[f64]| r.iter().map(|v| v * v).sum::<f64>();
    let mut f = ss(&r);
    let mut mu = 1e-3;
    let mut h = z(n, n);
    for _ in 0..iters {
        let mut j = z(r.len(), n);
        for k in 0..n { let d = 1e-6 * (1.0 + x[k].abs()); let mut a = x.clone(); a[k] += d; let mut b = x.clone(); b[k] -= d; match (res(&a), res(&b)) { (Some(p), Some(q)) => for i in 0..r.len() { j.data[i * n + k] = (p[i] - q[i]) / (2.0 * d); }, _ => return Err("model meledak di sekitar tebakan awal".into()) } }
        h = mm(&t(&j), &j);
        let g = mm(&t(&j), &M::from_vec(r.len(), 1, r.clone()));
        let mut moved = false;
        for _ in 0..12 {
            let mut a = h.clone();
            for k in 0..n { a.data[k * n + k] += mu * (h.data[k * n + k] + 1e-12); }
            let Ok(d) = solve(&a, &g) else { mu *= 10.0; continue };
            let y: Vec<f64> = x.iter().zip(&d.data).map(|(a, b)| a - b).collect();
            if let Some(q) = res(&y) { let v = ss(&q); if v.is_finite() && v < f { let rel = (f - v) / f.max(1e-300); x = y; r = q; f = v; mu = (mu * 0.2).max(1e-15); moved = rel > 1e-12; break; } }
            mu *= 5.0;
        }
        if !moved { break; }
    }
    let dof = (r.len() as f64 - n as f64).max(1.0);
    let cov = la::pinv(&h)?;
    let se = (0..n).map(|k| (cov.data[k * n + k].max(0.0) * f / dof).sqrt()).collect();
    Ok((x, (f / r.len() as f64).sqrt(), se))
}

pub struct Est { pub x: M, pub p: M, pub y: M }
/// Filter Kalman diperluas (`ukf = false`) atau tanpa jejak (`ukf = true`).
pub fn filter(d: &Dyn, hx: &dyn Fn(&[f64], &[f64], f64) -> M, y: &M, u: &M, q: &M, r: &M, x0: &[f64], p0: &M, dt: f64, ukf: bool) -> R<Est> {
    let (n, p) = (d.n, d.h.len());
    if y.cols != p || u.cols != d.m || u.rows != y.rows { return Err(format!("y harus N x {} dan u harus N x {}", p, d.m)); }
    if (q.rows, r.rows, p0.rows, x0.len()) != (n, p, n, n) { return Err(format!("Q dan P0 harus {}x{}, R harus {}x{}, x0 berisi {} nilai", n, n, p, p, n)); }
    let (mut x, mut pp) = (x0.to_vec(), p0.clone());
    let (mut xs, mut ps, mut ys) = (vec![], vec![], vec![]);
    let cv = |v: &[f64]| M::from_vec(v.len(), 1, v.to_vec());
    for k in 0..y.rows {
        let tk = k as f64 * dt;
        let uk = &u.data[k * d.m..(k + 1) * d.m];
        let yk = &y.data[k * p..(k + 1) * p];
        let sig = |x: &[f64], pm: &M| -> R<(Vec<Vec<f64>>, Vec<f64>)> {
            let ka = 1.0f64.max(3.0 - n as f64);
            let c = n as f64 + ka;
            let l = la::chol(&add(&sc(&sym(pm), c), &sc(&eye(n), 1e-12))).map_err(|_| "UKF: kovarians kehilangan kepositifan; perbesar Q".to_string())?;
            let mut s = vec![x.to_vec()];
            for j in 0..n { for sg in [1.0, -1.0] { s.push((0..n).map(|i| x[i] + sg * l.data[i * n + j]).collect()); } }
            let mut w = vec![ka / c];
            w.resize(2 * n + 1, 0.5 / c);
            Ok((s, w))
        };
        // koreksi
        let (yh, s, pxy) = if ukf {
            let (sp, w) = sig(&x, &pp)?;
            let ho: Vec<Vec<f64>> = sp.iter().map(|s| d.out(tk, s, uk)).collect();
            let yh: Vec<f64> = (0..p).map(|i| ho.iter().zip(&w).map(|(h, w)| w * h[i]).sum()).collect();
            let (mut s, mut c) = (r.clone(), z(n, p));
            for ((h, x1), w) in ho.iter().zip(&sp).zip(&w) { for i in 0..p { for j in 0..p { s.data[i * p + j] += w * (h[i] - yh[i]) * (h[j] - yh[j]); } } for i in 0..n { for j in 0..p { c.data[i * p + j] += w * (x1[i] - x[i]) * (h[j] - yh[j]); } } }
            (yh, s, c)
        } else { let h = hx(&x, uk, tk); let c = mm(&pp, &t(&h)); (d.out(tk, &x, uk), add(&mm(&h, &c), r), c) };
        let kk = t(&solve(&t(&s), &t(&pxy))?);
        let e = cv(&yk.iter().zip(&yh).map(|(a, b)| a - b).collect::<Vec<_>>());
        for (v, d) in x.iter_mut().zip(mm(&kk, &e).data) { *v += d; }
        pp = sym(&sub(&pp, &mm(&kk, &mm(&s, &t(&kk)))));
        xs.extend(&x); ps.extend((0..n).map(|i| pp.data[i * n + i].max(0.0).sqrt())); ys.extend(d.out(tk, &x, uk));
        // prediksi
        if ukf {
            let (sp, w) = sig(&x, &pp)?;
            let fo: Vec<Vec<f64>> = sp.iter().map(|s| d.step(tk, s, uk, dt, 4)).collect();
            x = (0..n).map(|i| fo.iter().zip(&w).map(|(h, w)| w * h[i]).sum()).collect();
            pp = q.clone();
            for (h, w) in fo.iter().zip(&w) { for i in 0..n { for j in 0..n { pp.data[i * n + j] += w * (h[i] - x[i]) * (h[j] - x[j]); } } }
        } else { let (x1, a, _) = d.sens(tk, &x, uk, dt, 4); x = x1; pp = add(&mm(&a, &mm(&pp, &t(&a))), q); }
        if x.iter().any(|v| !v.is_finite()) { return Err(format!("filter meledak pada sampel {}", k)); }
    }
    Ok(Est { x: M::from_vec(y.rows, n, xs), p: M::from_vec(y.rows, n, ps), y: M::from_vec(y.rows, p, ys) })
}

/// Jaringan saraf satu lapis tersembunyi (tanh) dengan penskalaan masukan dan keluaran.
#[derive(Clone, Debug)]
pub struct Net { pub ni: usize, pub nh: usize, pub no: usize, pub w: Vec<f64>, pub ix: Vec<(f64, f64)>, pub oy: Vec<(f64, f64)> }
impl Net {
    fn raw(&self, w: &[f64], x: &[f64]) -> Vec<f64> { let (a, b) = (self.ni + 1, self.nh + 1); let h: Vec<f64> = (0..self.nh).map(|j| ((0..self.ni).map(|i| w[j * a + i] * x[i]).sum::<f64>() + w[j * a + self.ni]).tanh()).collect(); let o = self.nh * a; (0..self.no).map(|k| (0..self.nh).map(|j| w[o + k * b + j] * h[j]).sum::<f64>() + w[o + k * b + self.nh]).collect() }
    pub fn eval(&self, x: &[f64]) -> R<Vec<f64>> { if x.len() != self.ni { return Err(format!("jaringan butuh {} masukan, diberikan {}", self.ni, x.len())); } let x: Vec<f64> = x.iter().zip(&self.ix).map(|(x, s)| (x - s.0) / s.1).collect(); Ok(self.raw(&self.w, &x).iter().zip(&self.oy).map(|(y, s)| y * s.1 + s.0).collect()) }
    /// Latih dengan Levenberg-Marquardt; Jacobian analitik.
    pub fn train(x: &M, y: &M, nh: usize, iters: usize, seed: u64) -> R<(Net, f64)> {
        if x.rows != y.rows { return Err("jumlah baris x dan y harus sama".into()); }
        let (ni, no, nn) = (x.cols, y.cols, x.rows);
        let np = nh * (ni + 1) + no * (nh + 1);
        if np > 1500 { return Err("jaringan terlalu besar untuk pelatih ini (maksimal 1500 bobot)".into()); }
        let stat = |m: &M| (0..m.cols).map(|j| { let c = (0..m.rows).map(|i| m.data[i * m.cols + j]); let a = c.clone().sum::<f64>() / m.rows as f64; let s = (c.map(|v| (v - a).powi(2)).sum::<f64>() / m.rows as f64).sqrt(); (a, if s > 1e-12 { s } else { 1.0 }) }).collect::<Vec<_>>();
        let mut net = Net { ni, nh, no, w: vec![], ix: stat(x), oy: stat(y) };
        let xs: Vec<Vec<f64>> = (0..nn).map(|i| (0..ni).map(|j| (x.data[i * ni + j] - net.ix[j].0) / net.ix[j].1).collect()).collect();
        let ys: Vec<f64> = (0..nn * no).map(|k| (y.data[k] - net.oy[k % no].0) / net.oy[k % no].1).collect();
        let mut best: Option<(f64, Vec<f64>)> = None;
        for run in 0..3u64 {
            let mut s = seed.wrapping_add(run + 1).wrapping_mul(0x9E3779B97F4A7C15) | 1;
            let mut w: Vec<f64> = (0..np).map(|_| { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ((s % 20001) as f64 / 1e4 - 1.0) * 0.8 }).collect();
            let cost = |w: &[f64]| xs.iter().enumerate().map(|(i, x)| net.raw(w, x).iter().enumerate().map(|(k, o)| (o - ys[i * no + k]).powi(2)).sum::<f64>()).sum::<f64>();
            let mut f = cost(&w);
            let mut mu = 1e-2;
            for _ in 0..iters {
                let (mut h, mut g) = (z(np, np), z(np, 1));
                let (a, b) = (ni + 1, nh + 1);
                let o = nh * a;
                for (i, x) in xs.iter().enumerate() {
                    let hd: Vec<f64> = (0..nh).map(|j| ((0..ni).map(|q| w[j * a + q] * x[q]).sum::<f64>() + w[j * a + ni]).tanh()).collect();
                    for k in 0..no {
                        let mut r = vec![0.0; np];
                        let mut out = w[o + k * b + nh];
                        for j in 0..nh { let v = w[o + k * b + j]; out += v * hd[j]; let d = v * (1.0 - hd[j] * hd[j]); for q in 0..ni { r[j * a + q] = d * x[q]; } r[j * a + ni] = d; r[o + k * b + j] = hd[j]; }
                        r[o + k * b + nh] = 1.0;
                        let e = out - ys[i * no + k];
                        for p in 0..np { if r[p] == 0.0 { continue; } g.data[p] += r[p] * e; for q in 0..=p { h.data[p * np + q] += r[p] * r[q]; } }
                    }
                }
                for p in 0..np { for q in p + 1..np { h.data[p * np + q] = h.data[q * np + p]; } }
                let mut moved = false;
                for _ in 0..8 {
                    let mut m = h.clone();
                    for p in 0..np { m.data[p * np + p] += mu; }
                    if let Ok(d) = solve(&m, &g) { let y: Vec<f64> = w.iter().zip(&d.data).map(|(a, b)| a - b).collect(); let v = cost(&y); if v < f { moved = (f - v) > 1e-9 * f; w = y; f = v; mu = (mu * 0.3).max(1e-12); break; } }
                    mu *= 4.0;
                }
                if !moved { break; }
            }
            if best.as_ref().is_none_or(|b| f < b.0) { best = Some((f, w)); }
        }
        let (f, w) = best.unwrap();
        net.w = w;
        Ok((net, (f / (nn * no) as f64).sqrt()))
    }
}

/// LQR tanpa model: iterasi kebijakan dari data (x, u, x+) sistem diskret.
pub fn lqr_learn(x: &M, u: &M, xn: &M, q: &M, r: &M, k0: &M, iters: usize) -> R<(M, M, usize)> {
    let (n, m, nn) = (x.cols, u.cols, x.rows);
    let w = n + m;
    let nq = w * (w + 1) / 2;
    if nn < nq { return Err(format!("butuh minimal {} sampel, tersedia {}", nq, nn)); }
    let quad = |v: &[f64]| { let mut o = Vec::with_capacity(nq); for i in 0..w { for j in i..w { o.push(v[i] * v[j] * if i == j { 1.0 } else { 2.0 }); } } o };
    let mut k = k0.clone();
    for it in 0..iters {
        let (mut f, mut c) = (vec![], vec![]);
        for i in 0..nn {
            let (xi, ui, x1) = (&x.data[i * n..(i + 1) * n], &u.data[i * m..(i + 1) * m], &xn.data[i * n..(i + 1) * n]);
            let u1: Vec<f64> = (0..m).map(|a| -(0..n).map(|b| k.data[a * n + b] * x1[b]).sum::<f64>()).collect();
            let (a, b) = (quad(&[xi, ui].concat()), quad(&[x1, &u1[..]].concat()));
            f.extend(a.iter().zip(&b).map(|(a, b)| a - b));
            let e = |w: &M, v: &[f64]| (0..v.len()).map(|i| v[i] * (0..v.len()).map(|j| w.data[i * v.len() + j] * v[j]).sum::<f64>()).sum::<f64>();
            c.push(e(q, xi) + e(r, ui));
        }
        let th = lsq(&M::from_vec(nn, nq, f), &M::from_vec(nn, 1, c))?;
        let mut h = z(w, w);
        let mut e = 0;
        for i in 0..w { for j in i..w { h.data[i * w + j] = th.data[e]; h.data[j * w + i] = th.data[e]; e += 1; } }
        let kn = solve(&cut(&h, n, w, n, w), &cut(&h, n, w, 0, n)).map_err(|_| "data kurang kaya: beri masukan acak agar semua arah tereksitasi".to_string())?;
        let d = super::lti::maxabs(&sub(&kn, &k));
        k = kn;
        if !d.is_finite() || d > 1e8 { return Err("iterasi kebijakan menyimpang; K awal harus menstabilkan sistem".into()); }
        if d < 1e-10 * (1.0 + super::lti::maxabs(&k)) { let hh = add(&cut(&h, 0, n, 0, n), &sc(&mm(&cut(&h, 0, n, n, w), &k), -1.0)); return Ok((k, sym(&hh), it + 1)); }
    }
    Err("iterasi kebijakan belum konvergen".into())
}
